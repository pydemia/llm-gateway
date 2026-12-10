"""Gateway의 로컬 인증·자원 종료를 실제 모델 호출 없이 확인한다."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from openai import AsyncAzureOpenAI, AsyncOpenAI

from llm_gateway.app import GatewaySettings, create_app
from llm_gateway.protocol import GatewayError, prepare_chat
from llm_gateway.runner import CodexResult, CodexRunner, _result, _stop_process

_KEY = "local-test-only-credential-123456789"
_MODEL = "test-codex-model"
_BODY = {"model": _MODEL, "messages": [{"role": "user", "content": "hello"}]}
posix_only = pytest.mark.skipif(os.name == "nt", reason="requires POSIX subprocess semantics")


def _settings(**kwargs: object) -> GatewaySettings:
    return GatewaySettings(model=_MODEL, effort="ultra", api_key=_KEY, **kwargs)


def _backend() -> AsyncMock:
    return AsyncMock(
        return_value=CodexResult(
            text=json.dumps({"content": "안녕하세요", "tool_calls": []}),
            usage=None,
        )
    )


def test_example_gateway_key_must_be_replaced() -> None:
    with pytest.raises(ValueError):
        GatewaySettings(
            model=_MODEL, effort="ultra",
            api_key="replace-with-a-random-key-at-least-24-chars",
        )


async def test_local_authenticated_chat_and_actual_model_metadata() -> None:
    backend = _backend()
    app = create_app(_settings(), backend=backend)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://127.0.0.1",
        headers={"Authorization": "Bearer " + _KEY},
    ) as client:
        response = await client.post("/v1/chat/completions", json=_BODY)
        assert response.status_code == 200
        assert response.json()["choices"][0]["message"]["content"] == "안녕하세요"
        assert response.json()["model"] == _MODEL
        assert "usage" not in response.json()
        assert response.headers["Cache-Control"] == "no-store"
        ready = (await client.get("/health/ready")).json()
        assert ready["effort"] == "ultra"
        assert ready["model_priority"] == [_MODEL]
        assert ready["azure_deployment"] is None
        assert ready["embeddings"] is False
        assert (await client.get("/v1/models")).json()["data"][0]["id"] == _MODEL
    backend.assert_awaited_once()


async def test_openai_and_azure_openai_sdks_use_the_same_local_backend() -> None:
    backend = _backend()
    app = create_app(_settings(azure_deployment="local-codex-mock"), backend=backend)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app)) as client:
        openai = AsyncOpenAI(
            api_key=_KEY, base_url="http://127.0.0.1/v1", http_client=client,
            max_retries=0,
        )
        azure = AsyncAzureOpenAI(
            api_key=_KEY, azure_endpoint="http://127.0.0.1",
            azure_deployment="local-codex-mock", api_version="2024-10-21",
            http_client=client, max_retries=0,
        )
        regular = await openai.chat.completions.create(
            model=_MODEL, messages=[{"role": "user", "content": "hello"}],
        )
        deployed = await azure.chat.completions.create(
            model="local-codex-mock", messages=[{"role": "user", "content": "hello"}],
        )
    assert regular.choices[0].message.content == "안녕하세요"
    assert deployed.choices[0].message.content == "안녕하세요"
    assert regular.model == deployed.model == _MODEL
    assert backend.await_count == 2


async def test_azure_deployment_and_key_must_match_configuration() -> None:
    backend = _backend()
    app = create_app(_settings(azure_deployment="local-codex-mock"), backend=backend)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1",
    ) as client:
        path = "/openai/deployments/local-codex-mock/chat/completions"
        assert (await client.post(path, json={**_BODY, "model": "local-codex-mock"},
                                  headers={"api-key": "wrong"})).status_code == 401
        assert (await client.post(path.replace("local-codex-mock", "other"),
                                  json={**_BODY, "model": "other"},
                                  headers={"api-key": _KEY})).status_code == 404
        assert (await client.post(path, json=_BODY,
                                  headers={"api-key": _KEY})).status_code == 400
        assert (await client.post("/v1/chat/completions", json=_BODY,
                                  headers={"api-key": _KEY})).status_code == 401
    backend.assert_not_awaited()


@pytest.mark.parametrize("deployment", ["", "../other", "has space", "한글"])
def test_invalid_azure_deployment_configuration_is_rejected(deployment: str) -> None:
    with pytest.raises(ValueError):
        _settings(azure_deployment=deployment)


async def test_failure_log_contains_only_safe_code_and_request_id(caplog) -> None:
    backend = AsyncMock(side_effect=GatewayError(
        502, "invalid_model_output", "모델 출력 형식이 올바르지 않습니다.",
    ))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(_settings(), backend=backend)),
        base_url="http://127.0.0.1",
        headers={"Authorization": "Bearer " + _KEY},
    ) as client:
        response = await client.post("/v1/chat/completions", json={
            **_BODY, "messages": [{"role": "user", "content": "private query text"}],
        })
    assert response.status_code == 502
    assert "code=invalid_model_output" in caplog.text
    assert response.json()["request_id"] in caplog.text
    assert "private query text" not in caplog.text
    assert _KEY not in caplog.text


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer wrong"}])
async def test_missing_or_wrong_gateway_key_is_rejected(headers: dict[str, str]) -> None:
    backend = _backend()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(_settings(), backend=backend)),
        base_url="http://127.0.0.1",
        headers=headers,
    ) as client:
        assert (await client.post("/v1/chat/completions", json=_BODY)).status_code == 401
    backend.assert_not_awaited()


@pytest.mark.parametrize(
    "peer,origin",
    [
        ("192.0.2.1", None),
        ("testclient", None),
        ("127.0.0.1", "http://127.0.0.1:5173"),
    ],
)
async def test_remote_and_browser_requests_are_rejected(peer: str, origin: str | None) -> None:
    backend = _backend()
    headers = {"Authorization": "Bearer " + _KEY}
    if origin:
        headers["Origin"] = origin
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(
            app=create_app(_settings(), backend=backend),
            client=(peer, 50000),
        ),
        base_url="http://127.0.0.1",
        headers=headers,
    ) as client:
        assert (await client.post("/v1/chat/completions", json=_BODY)).status_code == 403
    backend.assert_not_awaited()


async def test_codex_gateway_rejects_embeddings() -> None:
    backend = _backend()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(_settings(), backend=backend)),
        base_url="http://127.0.0.1",
        headers={"Authorization": "Bearer " + _KEY},
    ) as client:
        response = await client.post("/v1/embeddings", json={})
        assert response.status_code == 501
        assert response.json()["error"]["code"] == "unsupported_endpoint"
    backend.assert_not_awaited()


@pytest.mark.parametrize(
    "body,status", [(b"not json", 400), (b"[]", 400), (b"x" * (2 * 1024 * 1024 + 1), 413)],
    ids=["invalid-json", "not-object", "oversized"],
)
async def test_invalid_and_oversized_body_never_reaches_codex(body: bytes, status: int) -> None:
    backend = _backend()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(_settings(), backend=backend)),
        base_url="http://127.0.0.1",
        headers={"Authorization": "Bearer " + _KEY},
    ) as client:
        assert (await client.post("/v1/chat/completions", content=body)).status_code == status
    backend.assert_not_awaited()


async def test_gateway_timeout_cancels_the_backend() -> None:
    cancelled = asyncio.Event()

    async def backend(_prepared: object) -> CodexResult:
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()
        raise AssertionError("unreachable")

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(
            app=create_app(
                _settings(timeout_seconds=0.02),
                backend=backend,
            )
        ),
        base_url="http://127.0.0.1",
        headers={"Authorization": "Bearer " + _KEY},
    ) as client:
        response = await client.post("/v1/chat/completions", json=_BODY)
    assert response.status_code == 504
    assert cancelled.is_set()


@pytest.mark.parametrize(
    "event",
    [
        {"type": "turn.failed", "error": {"message": "private upstream detail"}},
        {"type": "item.completed", "item": {"type": "command_execution"}},
        {"type": "item.completed", "item": []},
        {"type": "turn.completed"},
    ],
)
def test_codex_failure_or_incomplete_output_is_not_success(event: dict[str, object]) -> None:
    with pytest.raises(GatewayError) as captured:
        _result(json.dumps(event).encode())
    assert "private upstream detail" not in captured.value.message


@pytest.mark.parametrize("cancel", [False, True])
@posix_only
async def test_subprocess_is_reaped_on_timeout_or_cancellation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cancel: bool,
) -> None:
    binary = tmp_path / "fake-codex"
    binary.write_text("#!/usr/bin/env python3\nimport time\ntime.sleep(120)\n")
    binary.chmod(0o700)
    processes: list[asyncio.subprocess.Process] = []
    spawn = asyncio.create_subprocess_exec
    reading = asyncio.Event()
    from llm_gateway import runner as module

    read = module._read_output

    async def record(*args: object, **kwargs: object) -> asyncio.subprocess.Process:
        assert "LOCAL_CODEX_GATEWAY_API_KEY" not in kwargs["env"]
        process = await spawn(*args, **kwargs)
        processes.append(process)
        return process

    async def observe(stream: asyncio.StreamReader) -> bytes:
        reading.set()
        return await read(stream)

    monkeypatch.setenv("LOCAL_CODEX_GATEWAY_API_KEY", "do-not-pass-to-codex")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", record)
    monkeypatch.setattr(module, "_read_output", observe)
    runner = CodexRunner(
        binary=str(binary),
        model=_MODEL,
        effort="ultra",
        timeout_seconds=120 if cancel else 0.02,
    )
    prepared = prepare_chat(_BODY, model=_MODEL, effort="ultra")
    task = asyncio.create_task(runner(prepared))
    await asyncio.wait_for(reading.wait(), timeout=5)
    if cancel:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        with pytest.raises(GatewayError) as captured:
            await task
        assert captured.value.status_code == 504
    assert len(processes) == 1
    assert processes[0].returncode is not None
    with pytest.raises(ProcessLookupError):
        os.kill(processes[0].pid, 0)
    args = runner.command(tmp_path, tmp_path / "output.json")
    assert "--ephemeral" in args
    assert "--ignore-user-config" in args
    assert args[args.index("--sandbox") + 1] == "read-only"
    assert 'model_reasoning_effort="ultra"' in args
    assert "features.shell_tool=false" in args
    assert "features.goals=false" in args
    assert "features.computer_use=false" in args


@posix_only
async def test_exited_leader_does_not_skip_process_group_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import signal

    process = Mock(pid=12345, returncode=0, wait=AsyncMock(return_value=0))
    killpg = Mock()
    monkeypatch.setattr(os, "killpg", killpg)
    await _stop_process(process)
    assert [call.args for call in killpg.call_args_list] == [
        (12345, signal.SIGTERM),
        (12345, signal.SIGKILL),
    ]


@posix_only
async def test_repeated_cancellation_cannot_interrupt_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_gateway import runner as module

    binary = tmp_path / "fake-codex"
    binary.write_text("#!/usr/bin/env python3\nimport time\ntime.sleep(120)\n")
    binary.chmod(0o700)
    cleanup_started, cleanup_release = asyncio.Event(), asyncio.Event()
    read_started = asyncio.Event()
    stopped: list[asyncio.subprocess.Process] = []
    stop, read = module._stop_process, module._read_output

    async def delayed_stop(process: asyncio.subprocess.Process) -> None:
        cleanup_started.set()
        await cleanup_release.wait()
        await stop(process)
        stopped.append(process)

    async def observe(stream: asyncio.StreamReader) -> bytes:
        read_started.set()
        return await read(stream)

    monkeypatch.setattr(module, "_stop_process", delayed_stop)
    monkeypatch.setattr(module, "_read_output", observe)
    runner = CodexRunner(binary=str(binary), model=_MODEL, effort="ultra", timeout_seconds=120)
    task = asyncio.create_task(runner(prepare_chat(_BODY, model=_MODEL, effort="ultra")))
    await asyncio.wait_for(read_started.wait(), timeout=5)
    task.cancel()
    await asyncio.wait_for(cleanup_started.wait(), timeout=5)
    task.cancel()
    cleanup_release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=5)
    assert len(stopped) == 1
    assert stopped[0].returncode is not None


def _cli_error(code: str, *, status: int = 400) -> bytes:
    return json.dumps({
        "type": "error",
        "message": json.dumps({
            "type": "error", "status": status,
            "error": {"type": code, "message": "private provider detail"},
        }),
    }).encode()


def _success(model: str, *, content: str = "응답") -> CodexResult:
    return _result(b"\n".join([
        json.dumps({"type": "item.completed", "item": {
            "type": "agent_message",
            "text": json.dumps({"content": content, "tool_calls": []}),
        }}).encode(),
        json.dumps({"type": "turn.completed", "usage": {
            "input_tokens": 13, "output_tokens": 4,
        }}).encode(),
    ]), model=model)


async def test_configured_priority_is_attempted_in_order_and_returns_actual_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = ("gpt-5.6-terra", "gpt-5.6-sol", "gpt-5.6-luna")
    runner = CodexRunner(
        binary="synthetic-codex", model=models[0], fallback_models=models[1:],
        effort="medium", timeout_seconds=120,
    )
    attempted = []

    async def attempt(_prepared: object, *, model: str) -> CodexResult:
        attempted.append(model)
        if len(attempted) <= 2:
            return _result(_cli_error("model_not_supported"), model=model)
        return _success(model)

    monkeypatch.setattr(runner, "_attempt", attempt)
    result = await runner(prepare_chat(
        {**_BODY, "model": models[0]}, model=models[0], effort="medium",
    ))
    assert attempted == list(models)
    assert result.model == models[-1]
    assert result.usage == {"input_tokens": 13, "output_tokens": 4}
    assert json.loads(result.text)["content"] == "응답"
    for model in models:
        args = runner.command(Path("/synthetic"), Path("/synthetic/schema.json"), model=model)
        assert args[args.index("--model") + 1] == model
        assert 'model_reasoning_effort="medium"' in args


@pytest.mark.parametrize("event", [
    {"type": "error", "message": json.dumps({
        "type": "error", "status": 400, "error": {
            "type": "invalid_request_error",
            "message": "The 'test-codex-model' model is not supported "
                       "when using Codex with a ChatGPT account.",
        },
    })},
    {"type": "turn.failed", "error": {"code": "model_access_denied"}},
    {"type": "error", "message": "You've hit your usage limit. Try again later."},
    {"type": "turn.failed", "error": {"type": "rate_limit_exceeded"}},
    {"type": "error", "message": json.dumps({"status": 429, "error": {}})},
    {"type": "error", "error": {"code": "usage_limit_reached"}},
])
async def test_only_trusted_model_and_usage_errors_allow_the_next_model(
    monkeypatch: pytest.MonkeyPatch, event: dict[str, object],
) -> None:
    runner = CodexRunner(
        binary="synthetic", model=_MODEL, effort="medium", timeout_seconds=120,
        fallback_models=("fallback",),
    )
    attempted = []

    async def attempt(_prepared: object, *, model: str) -> CodexResult:
        attempted.append(model)
        return (_result(json.dumps(event).encode(), model=model)
                if model == _MODEL else _success(model))

    monkeypatch.setattr(runner, "_attempt", attempt)
    result = await runner(prepare_chat(_BODY, model=_MODEL, effort="medium"))
    assert attempted == [_MODEL, "fallback"] and result.model == "fallback"


@pytest.mark.parametrize("output,expected_code", [
    (_cli_error("invalid_api_key", status=401), "codex_failed"),
    (_cli_error("model_not_supported", status=401), "codex_failed"),
    (_cli_error("rate_limit_exceeded", status=503), "codex_failed"),
    (_cli_error("api_connection_error"), "codex_failed"),
    (_cli_error("invalid_request_error"), "codex_failed"),
    (b"private output, not JSON", "invalid_codex_output"),
    (json.dumps({"type": "error", "message":
        "Schema for test-codex-model has a property that was not found."}).encode(),
     "codex_failed"),
    (json.dumps({"type": "error", "message":
        "Model test-codex-model request timed out."}).encode(), "codex_failed"),
    (json.dumps({"type": "item.completed", "item": {
        "type": "command_execution",
    }}).encode(), "unexpected_codex_tool"),
])
async def test_non_eligible_failures_stop_without_fallback(
    monkeypatch: pytest.MonkeyPatch, output: bytes, expected_code: str,
) -> None:
    runner = CodexRunner(
        binary="synthetic", model=_MODEL, effort="medium", timeout_seconds=120,
        fallback_models=("fallback",),
    )
    attempted = []

    async def attempt(_prepared: object, *, model: str) -> CodexResult:
        attempted.append(model)
        return _result(output, model=model)

    monkeypatch.setattr(runner, "_attempt", attempt)
    with pytest.raises(GatewayError) as captured:
        await runner(prepare_chat(_BODY, model=_MODEL, effort="medium"))
    assert captured.value.code == expected_code
    assert "private" not in captured.value.message
    assert attempted == [_MODEL]


async def test_agent_message_cannot_request_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = CodexRunner(
        binary="synthetic", model=_MODEL, effort="medium", timeout_seconds=120,
        fallback_models=("fallback",),
    )
    attempt = AsyncMock(return_value=_success(_MODEL, content="You've hit your usage limit."))
    monkeypatch.setattr(runner, "_attempt", attempt)
    result = await runner(prepare_chat(_BODY, model=_MODEL, effort="medium"))
    assert result.model == _MODEL
    attempt.assert_awaited_once()


async def test_exhausted_priority_keeps_the_last_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = CodexRunner(
        binary="synthetic", model=_MODEL, effort="medium", timeout_seconds=120,
        fallback_models=("fallback",),
    )
    attempted = []

    async def attempt(_prepared: object, *, model: str) -> CodexResult:
        attempted.append(model)
        return _result(_cli_error("usage_limit_reached"), model=model)

    monkeypatch.setattr(runner, "_attempt", attempt)
    with pytest.raises(GatewayError) as captured:
        await runner(prepare_chat(_BODY, model=_MODEL, effort="medium"))
    assert attempted == [_MODEL, "fallback"]
    assert captured.value.code == "codex_usage_limit"


async def test_authentication_failure_after_model_failure_blocks_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = CodexRunner(
        binary="synthetic", model=_MODEL, effort="medium", timeout_seconds=120,
        fallback_models=("fallback",),
    )
    output = _cli_error("model_not_supported") + b"\n" + _cli_error("invalid_api_key", status=401)
    attempt = AsyncMock(side_effect=lambda *args, **kwargs: _result(output, model=_MODEL))
    monkeypatch.setattr(runner, "_attempt", attempt)
    with pytest.raises(GatewayError) as captured:
        await runner(prepare_chat(_BODY, model=_MODEL, effort="medium"))
    assert captured.value.code == "codex_failed"
    attempt.assert_awaited_once()


async def test_fallback_timeout_is_a_single_request_budget_and_stops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = CodexRunner(
        binary="synthetic", model=_MODEL, effort="medium", timeout_seconds=0.02,
        fallback_models=("fallback", "last"),
    )
    attempted = []
    stopped = asyncio.Event()

    async def attempt(_prepared: object, *, model: str) -> CodexResult:
        attempted.append(model)
        if model == _MODEL:
            return _result(_cli_error("model_not_supported"), model=model)
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()
        raise AssertionError("unreachable")

    monkeypatch.setattr(runner, "_attempt", attempt)
    with pytest.raises(GatewayError) as captured:
        await runner(prepare_chat(_BODY, model=_MODEL, effort="medium"))
    assert captured.value.status_code == 504
    assert attempted == [_MODEL, "fallback"] and stopped.is_set()


async def test_http_completion_reports_the_actual_fallback_model() -> None:
    backend = AsyncMock(return_value=_success("fallback"))
    app = create_app(_settings(fallback_models=("fallback",)), backend=backend)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1",
        headers={"Authorization": "Bearer " + _KEY},
    ) as client:
        assert (await client.get("/health/ready")).json()["model_priority"] == [_MODEL, "fallback"]
        response = await client.post("/v1/chat/completions", json=_BODY)
    assert response.status_code == 200 and response.json()["model"] == "fallback"


def test_environment_preserves_model_priority(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCAL_CODEX_GATEWAY_MODEL", "gpt-5.6-terra")
    monkeypatch.setenv("LOCAL_CODEX_GATEWAY_EFFORT", "medium")
    monkeypatch.setenv("LOCAL_CODEX_GATEWAY_API_KEY", _KEY)
    monkeypatch.setenv("LOCAL_CODEX_GATEWAY_FALLBACK_MODELS", '["gpt-5.6-sol", "gpt-5.6-luna"]')
    settings = GatewaySettings.from_environment()
    assert settings.model == "gpt-5.6-terra"
    assert settings.fallback_models == ("gpt-5.6-sol", "gpt-5.6-luna")
    assert settings.effort == "medium"


@pytest.mark.parametrize("value", [
    "private invalid JSON", "null", "{}", '[""]', "[7]", f'["{_MODEL}"]', '["x", "x"]',
])
def test_invalid_fallback_environment_is_rejected_without_echoing_input(
    monkeypatch: pytest.MonkeyPatch, value: str,
) -> None:
    monkeypatch.setenv("LOCAL_CODEX_GATEWAY_MODEL", _MODEL)
    monkeypatch.setenv("LOCAL_CODEX_GATEWAY_EFFORT", "medium")
    monkeypatch.setenv("LOCAL_CODEX_GATEWAY_API_KEY", _KEY)
    monkeypatch.setenv("LOCAL_CODEX_GATEWAY_FALLBACK_MODELS", value)
    with pytest.raises(ValueError) as captured:
        GatewaySettings.from_environment()
    assert "private" not in str(captured.value)


@posix_only
async def test_nonzero_cli_exit_is_classified_before_trying_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    failure = _cli_error("model_not_supported").decode()
    success = json.dumps({"type": "item.completed", "item": {
        "type": "agent_message",
        "text": json.dumps({"content": "후순위 응답", "tool_calls": []}),
    }})
    done = json.dumps({"type": "turn.completed", "usage": {
        "input_tokens": 13, "output_tokens": 4,
    }})
    binary = tmp_path / "fake-codex"
    binary.write_text(
        "#!/usr/bin/env python3\nimport sys\nsys.stdin.read()\n"
        "model = sys.argv[sys.argv.index('--model') + 1]\n"
        f"if model == {_MODEL!r}:\n    print({failure!r})\n    sys.exit(1)\n"
        f"print({success!r})\nprint({done!r})\n",
    )
    binary.chmod(0o700)
    spawn = asyncio.create_subprocess_exec
    processes = []
    directories = []

    async def record(*args: object, **kwargs: object) -> asyncio.subprocess.Process:
        directories.append(Path(args[args.index("--cd") + 1]))
        process = await spawn(*args, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", record)
    runner = CodexRunner(
        binary=str(binary), model=_MODEL, effort="medium", timeout_seconds=5,
        fallback_models=("fallback",),
    )
    result = await runner(prepare_chat(_BODY, model=_MODEL, effort="medium"))
    assert result.model == "fallback" and json.loads(result.text)["content"] == "후순위 응답"
    assert [process.returncode for process in processes] == [1, 0]
    assert len(set(directories)) == 2 and not any(path.exists() for path in directories)


async def test_tool_argument_validation_does_not_retry_a_successful_cli_call() -> None:
    output = json.dumps({"content": None, "tool_calls": [{
        "name": "lookup", "arguments": {"phrase": 7},
    }]})
    backend = AsyncMock(return_value=CodexResult(output, None, _MODEL))
    body = {**_BODY, "tools": [{"type": "function", "function": {
        "name": "lookup", "parameters": {
            "type": "object", "properties": {"phrase": {"type": "string"}},
            "required": ["phrase"], "additionalProperties": False,
        },
    }}]}
    app = create_app(_settings(fallback_models=("fallback",)), backend=backend)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1",
        headers={"Authorization": "Bearer " + _KEY},
    ) as client:
        response = await client.post("/v1/chat/completions", json=body)
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "invalid_model_output"
    backend.assert_awaited_once()


@pytest.mark.parametrize("early_output,error_code", [
    (_cli_error("model_not_supported").decode(), None),
    (_cli_error("invalid_request_error").decode(), "codex_failed"),
    ("private invalid output", "invalid_codex_output"),
    ('{"type":"thread.started","id":"synthetic"}', "incomplete_codex_output"),
    ("completed", "codex_failed"),
])
@posix_only
async def test_early_stdin_close_requires_explicit_cli_failure_for_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    early_output: str, error_code: str | None,
) -> None:
    success = json.dumps({"type": "item.completed", "item": {
        "type": "agent_message",
        "text": json.dumps({"content": "후순위 응답", "tool_calls": []}),
    }})
    done = '{"type":"turn.completed"}'
    completed = success + "\n" + done
    output = completed if early_output == "completed" else early_output
    binary = tmp_path / "fake-codex"
    binary.write_text(
        "#!/usr/bin/env python3\nimport sys\n"
        "model = sys.argv[sys.argv.index('--model') + 1]\n"
        f"if model == {_MODEL!r}:\n    print({output!r},flush=True)\n"
        f"    sys.exit({0 if early_output == 'completed' else 1})\n"
        f"sys.stdin.read()\nprint({completed!r})\n",
    )
    binary.chmod(0o700)
    spawn = asyncio.create_subprocess_exec
    attempted = []
    processes = []
    transport_failed = asyncio.Event()

    async def record(*args: object, **kwargs: object) -> asyncio.subprocess.Process:
        attempted.append(args[args.index("--model") + 1])
        process = await spawn(*args, **kwargs)
        processes.append(process)
        assert process.stdin is not None
        drain = process.stdin.drain

        async def observed_drain() -> None:
            try:
                await drain()
            except (BrokenPipeError, ConnectionResetError):
                transport_failed.set()
                raise

        monkeypatch.setattr(process.stdin, "drain", observed_drain)
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", record)
    runner = CodexRunner(
        binary=str(binary), model=_MODEL, effort="medium", timeout_seconds=5,
        fallback_models=("fallback",),
    )
    prepared = prepare_chat({
        "model": _MODEL, "messages": [{"role": "user", "content": "x" * 300000}],
    }, model=_MODEL, effort="medium")
    if error_code is None:
        result = await runner(prepared)
        assert result.model == "fallback"
        assert attempted == [_MODEL, "fallback"]
    else:
        with pytest.raises(GatewayError) as captured:
            await runner(prepared)
        assert captured.value.code == error_code
        assert "private" not in captured.value.message
        assert attempted == [_MODEL]
    assert transport_failed.is_set()
    assert all(process.returncode is not None for process in processes)
