"""Codex 인증을 CLI에 맡기고 요청마다 별도의 임시 실행을 종료한다."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llm_gateway._windows_process import LAUNCH_ERROR as _WINDOWS_LAUNCH_ERROR
from llm_gateway.protocol import GatewayError, PreparedChat

_MAX_OUTPUT_BYTES = 4 * 1024 * 1024
_CHILD_ENVIRONMENT: tuple[str, ...] = (
    "HOME",
    "PATH",
    "CODEX_HOME",
    "TMPDIR",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
)
_WINDOWS_CHILD_ENVIRONMENT = (
    "APPDATA",
    "HOMEDRIVE",
    "HOMEPATH",
    "LOCALAPPDATA",
    "PATHEXT",
    "SYSTEMDRIVE",
    "SYSTEMROOT",
    "TEMP",
    "TMP",
    "USERPROFILE",
    "WINDIR",
)


@dataclass(frozen=True)
class CodexResult:
    text: str
    usage: dict[str, int] | None
    model: str | None = None


class _FallbackModelError(GatewayError):
    """CLI가 명시한 모델 접근·사용량 제한에만 다음 모델을 시도한다."""


def _cli_failure(event: dict[str, Any], model: str | None) -> GatewayError:
    codes: set[str] = set()
    statuses: set[int] = set()
    messages: list[str] = []
    pending = [(event, 0)]
    while pending:
        value, depth = pending.pop()
        for key in ("code", "type"):
            supplied = value.get(key)
            if isinstance(supplied, str):
                codes.add(supplied.lower())
        for key in ("status", "status_code", "http_status_code"):
            supplied = value.get(key)
            if type(supplied) is int:
                statuses.add(supplied)
        for key in ("message", "error"):
            supplied = value.get(key)
            if isinstance(supplied, str):
                messages.append(supplied.lower())
                if depth < 8:
                    try:
                        decoded = json.loads(supplied)
                    except (ValueError, RecursionError):
                        continue
                    if isinstance(decoded, dict):
                        pending.append((decoded, depth + 1))
            elif isinstance(supplied, dict) and depth < 8:
                pending.append((supplied, depth + 1))
    failure = GatewayError(
        502, "codex_failed",
        "Codex 모델 호출에 실패했습니다. CLI 로그인과 모델 접근을 확인해 주세요.",
    )
    if (
        401 in statuses or any(status >= 500 for status in statuses)
        or codes & {
            "unauthorized", "authentication_error", "authentication_failed",
            "invalid_api_key", "invalid_token", "token_expired",
            "network_error", "connection_error", "api_connection_error",
            "request_timeout", "timeout", "service_unavailable",
        }
        or any(re.search(
            r"(?:\bunauthorized\b|invalid api key|not logged in|"
            r"authentication (?:failed|required)|connection (?:error|failed)|"
            r"network error|timed out)", message,
        ) for message in messages)
    ):
        return failure
    if (
        429 in statuses
        or codes & {
            "rate_limit_exceeded", "rate_limit_error", "rate_limit",
            "usage_limit_reached", "usage_limit_exceeded", "usage_limit",
            "quota_exceeded", "insufficient_quota",
        }
        or any(re.search(
            r"(?:you['’]ve hit your usage limit|"
            r"(?:usage|rate) limit (?:has been )?(?:reached|exceeded)|"
            r"too many requests)", message,
        ) for message in messages)
    ):
        return _FallbackModelError(
            502, "codex_usage_limit",
            "설정된 Codex 모델의 사용량 한도에 도달했습니다. "
            "사용량 초기화 또는 모델 설정을 확인해 주세요.",
        )
    unsupported = False
    if model is not None:
        target = "['\"`]?" + re.escape(model.lower()) + "['\"`]?"
        unsupported = any(re.search(
            rf"(?:{target}\s+model|\bmodel\s+{target})\s+(?:is\s+)?"
            r"(?:not supported|not found|not available|does not exist)"
            rf"|(?:do not|don't) have access to (?:the )?(?:model )?{target}"
            rf"|access denied (?:to|for) (?:the )?(?:model )?{target}",
            message,
        ) for message in messages)
    if (
        codes & {
            "model_not_found", "model_not_supported", "unsupported_model",
            "model_access_denied", "model_permission_denied",
            "insufficient_model_access", "model_not_available",
        }
        or unsupported
    ):
        return _FallbackModelError(
            502, "codex_model_unavailable",
            "설정된 Codex 모델을 사용할 수 없습니다. 모델 지원과 접근 권한을 확인해 주세요.",
        )
    return failure


async def _read_output(stream: asyncio.StreamReader) -> bytes:
    result = bytearray()
    while chunk := await stream.read(65536):
        result.extend(chunk)
        if len(result) > _MAX_OUTPUT_BYTES:
            raise GatewayError(502, "codex_output_too_large", "Codex 응답 상한을 초과했습니다.")
    return bytes(result)


def _windows_command(command: list[str]) -> list[str]:
    binary = shutil.which(command[0])
    if binary is None or Path(binary).suffix.lower() != ".exe":
        raise FileNotFoundError("Windows requires a native Codex executable")
    # A Windows venv executable may be a shim that launches another Python.
    return [
        sys._base_executable,  # type: ignore[attr-defined]
        "-I",
        "-S",
        str(Path(__file__).with_name("_windows_process.py")),
        os.path.abspath(binary),
        *command[1:],
    ]


async def _stop_process(process: asyncio.subprocess.Process) -> None:
    if sys.platform == "win32":
        # Windows closes the supervisor's last job handle and terminates its tree.
        try:
            process.kill()
        except ProcessLookupError:
            pass
        await process.wait()
        return

    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        await process.wait()
        return
    try:
        await asyncio.wait_for(process.wait(), timeout=2)
    except TimeoutError:
        pass
    # Leader가 종료돼도 같은 group의 helper는 남을 수 있다.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    await process.wait()


def _result(output: bytes, *, model: str | None = None) -> CodexResult:
    text: str | None = None
    usage: dict[str, int] | None = None
    completed = False
    failures: list[GatewayError] = []
    for line in output.splitlines():
        try:
            event = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            raise GatewayError(
                502, "invalid_codex_output", "Codex 이벤트 형식이 올바르지 않습니다."
            ) from None
        if not isinstance(event, dict):
            raise GatewayError(
                502, "invalid_codex_output", "Codex 이벤트 형식이 올바르지 않습니다."
            )
        kind = event.get("type")
        if kind == "item.completed":
            item = event.get("item", {})
            if not isinstance(item, dict):
                raise GatewayError(
                    502, "invalid_codex_output", "Codex 이벤트 형식이 올바르지 않습니다."
                )
            if item.get("type") == "agent_message":
                text = item.get("text")
            elif item.get("type") not in {"error", "reasoning"}:
                raise GatewayError(
                    502, "unexpected_codex_tool", "Gateway에서 도구 실행을 허용하지 않습니다."
                )
        elif kind == "turn.failed" or kind == "error":
            failures.append(_cli_failure(event, model))
        elif kind == "turn.completed":
            completed = True
            supplied = event.get("usage")
            if isinstance(supplied, dict) and all(
                type(supplied.get(key)) is int and supplied[key] >= 0
                for key in ("input_tokens", "output_tokens")
            ):
                usage = {key: value for key, value in supplied.items() if type(value) is int}
    if failures:
        # 뒤따른 인증·불명확한 실패를 앞선 retryable 오류로 덮지 않는다.
        raise next(
            (failure for failure in failures if not isinstance(failure, _FallbackModelError)),
            failures[-1],
        )
    if not completed or not isinstance(text, str) or not text:
        raise GatewayError(
            502, "incomplete_codex_output", "Codex 실행 완료 응답을 확인하지 못했습니다."
        )
    return CodexResult(text=text, usage=usage, model=model)


class CodexRunner:
    def __init__(
        self,
        *,
        binary: str,
        model: str,
        effort: str,
        timeout_seconds: float,
        fallback_models: tuple[str, ...] = (),
    ) -> None:
        self.binary, self.model, self.effort = binary, model, effort
        self.timeout_seconds = timeout_seconds
        self.fallback_models = fallback_models

    def command(
        self, directory: Path, schema: Path, *, model: str | None = None,
        effort: str | None = None, verbosity: str | None = None,
    ) -> list[str]:
        command = [
            self.binary,
            "--ask-for-approval",
            "never",
            "exec",
            "--ignore-user-config",
            "--ephemeral",
            "--skip-git-repo-check",
            "--sandbox",
            "read-only",
            "--json",
            "--model",
            self.model if model is None else model,
            "--cd",
            str(directory),
            "--output-schema",
            str(schema),
        ]
        overrides: dict[str, Any] = {
            "model_reasoning_effort": effort or self.effort,
            "model_instructions_file": str(Path(__file__).with_name("instructions.md")),
            "features.shell_tool": False,
            "features.shell_snapshot": False,
            "features.multi_agent": False,
            "features.apps": False,
            "features.browser_use": False,
            "features.plugins": False,
            "features.image_generation": False,
            "features.hooks": False,
            "features.goals": False,
            "features.computer_use": False,
            "tools.view_image": False,
            "web_search": "disabled",
            "project_doc_max_bytes": 0,
            "skills.max_context_tokens": 1,
        }
        if verbosity is not None:
            overrides["model_verbosity"] = verbosity
        for name, value in overrides.items():
            command.extend(("-c", name + "=" + json.dumps(value)))
        return [*command, "-"]

    async def __call__(self, prepared: PreparedChat) -> CodexResult:
        priorities = (self.model, *self.fallback_models)
        try:
            async with asyncio.timeout(self.timeout_seconds):
                for index, model in enumerate(priorities):
                    try:
                        return await self._attempt(prepared, model=model)
                    except _FallbackModelError:
                        if index == len(priorities) - 1:
                            raise
        except TimeoutError:
            raise GatewayError(
                504, "codex_timeout", "Codex 모델 응답 시간이 초과됐습니다."
            ) from None
        raise AssertionError("model priority must include the primary model")

    async def _attempt(self, prepared: PreparedChat, *, model: str) -> CodexResult:
        with tempfile.TemporaryDirectory(prefix="semantic-query-codex-") as temporary:
            directory = Path(temporary)
            schema = directory / "output.json"
            schema.write_text(json.dumps(prepared.output_schema), encoding="utf-8")
            command = self.command(
                directory, schema, model=model, effort=prepared.reasoning_effort,
                verbosity=prepared.verbosity,
            )
            allowed_environment = _CHILD_ENVIRONMENT
            options: dict[str, Any] = {"start_new_session": True}
            if sys.platform == "win32":
                allowed_environment += _WINDOWS_CHILD_ENVIRONMENT
                options = {"creationflags": subprocess.CREATE_NO_WINDOW}
            environment = {
                name: os.environ[name] for name in allowed_environment if name in os.environ
            }
            try:
                if sys.platform == "win32":
                    command = await asyncio.to_thread(_windows_command, command)
                process = await asyncio.create_subprocess_exec(
                    *command,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    env=environment,
                    **options,
                )
            except OSError:
                raise GatewayError(
                    503, "codex_unavailable", "Codex 실행 파일을 시작하지 못했습니다."
                ) from None
            assert process.stdin is not None
            assert process.stdout is not None
            assert process.stderr is not None
            prompt_failed = False

            async def send_prompt() -> None:
                nonlocal prompt_failed
                assert process.stdin is not None
                try:
                    process.stdin.write(prepared.prompt.encode("utf-8"))
                    await process.stdin.drain()
                except (BrokenPipeError, ConnectionResetError):
                    # 조기 거절한 CLI의 stdout 오류 증거도 회수해 분류한다.
                    prompt_failed = True
                finally:
                    process.stdin.close()

            output_task = asyncio.create_task(_read_output(process.stdout))
            tasks = [
                asyncio.create_task(send_prompt()),
                output_task,
                asyncio.create_task(_read_output(process.stderr)),
                asyncio.create_task(process.wait()),
            ]
            try:
                await asyncio.gather(*tasks)
                output = output_task.result()
                if (
                    sys.platform == "win32"
                    and not output
                    and process.returncode == _WINDOWS_LAUNCH_ERROR
                ):
                    raise GatewayError(
                        503, "codex_unavailable", "Codex 실행 파일을 시작하지 못했습니다."
                    )
                result = _result(output, model=model)
                if prompt_failed:
                    raise GatewayError(
                        502, "codex_failed", "Codex 요청 전달이 중단됐습니다.",
                    )
                if process.returncode != 0:
                    raise GatewayError(
                        502,
                        "codex_failed",
                        "Codex 모델 호출에 실패했습니다. CLI 로그인과 모델 접근을 확인해 주세요.",
                    )
                return result
            except (BrokenPipeError, ConnectionResetError):
                raise GatewayError(502, "codex_failed", "Codex 요청 전달이 중단됐습니다.") from None
            finally:

                async def close() -> None:
                    try:
                        await _stop_process(process)
                    finally:
                        for task in tasks:
                            task.cancel()
                        await asyncio.gather(*tasks, return_exceptions=True)

                cleanup = asyncio.create_task(close())
                cancelled = False
                # HTTP timeout과 CLI timeout이 겹쳐도 종료·회수는 마친다.
                while not cleanup.done():
                    try:
                        await asyncio.shield(cleanup)
                    except asyncio.CancelledError:
                        cancelled = True
                cleanup.result()
                if cancelled:
                    raise asyncio.CancelledError
