"""로컬 전용 인증과 OpenAI 호환 HTTP 연결."""

from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import json
import logging
import math
import os
import re
import secrets
import shutil
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from llm_gateway.keys import KeyRegistryError, active_key
from llm_gateway.protocol import (
    GatewayError,
    PreparedChat,
    completion,
    prepare_chat,
)
from llm_gateway.response_routes import responses_router
from llm_gateway.runner import CodexResult, CodexRunner

_MAX_REQUEST_BYTES = 2 * 1024 * 1024
_STANDARD_PATHS = ("/v1/responses", "/v1/embeddings", "/v1/models")
Backend = Callable[[PreparedChat], Awaitable[CodexResult]]
logger = logging.getLogger(__name__)


def _key_db_from_environment() -> Path | None:
    value = os.environ.get("LLM_GATEWAY_KEY_DB")
    if value is None:
        return None
    if not value.strip():
        raise ValueError("LLM_GATEWAY_KEY_DB에는 키 데이터베이스 경로가 필요합니다.")
    return Path(value)


def _validate_api_key(api_key: str) -> None:
    if (
        len(api_key) < 24
        or not api_key.isascii()
        or api_key == "replace-with-a-random-key-at-least-24-chars"
    ):
        raise ValueError("Gateway 전용 ASCII API key가 24자 이상이어야 합니다.")


@dataclass(frozen=True)
class GatewaySettings:
    model: str
    effort: str
    api_key: str = field(default="", repr=False)
    binary: str = "codex"
    timeout_seconds: float = 120
    fallback_models: tuple[str, ...] = ()
    azure_deployment: str | None = None
    key_db: Path | None = None
    response_db: Path | None = None
    trust_proxy_owner: bool = False

    def __post_init__(self) -> None:
        if not self.model.strip() or self.effort not in {
            "low",
            "medium",
            "high",
            "xhigh",
            "max",
            "ultra",
        }:
            raise ValueError("Gateway의 model과 effort를 명시해야 합니다.")
        if self.key_db is None:
            _validate_api_key(self.api_key)
        if not math.isfinite(self.timeout_seconds) or not 0 < self.timeout_seconds <= 900:
            raise ValueError("Gateway timeout은 0초 초과 900초 이하여야 합니다.")
        if (
            not isinstance(self.fallback_models, tuple)
            or any(not isinstance(model, str) or not model.strip()
                   for model in self.fallback_models)
            or len({self.model, *self.fallback_models}) != len(self.fallback_models) + 1
        ):
            raise ValueError("Gateway fallback 모델은 중복 없는 모델 이름이어야 합니다.")
        if self.azure_deployment is not None and re.fullmatch(
            r"[A-Za-z0-9._-]{1,64}", self.azure_deployment,
        ) is None:
            raise ValueError("Azure deployment 이름이 올바르지 않습니다.")

    @classmethod
    def from_environment(cls) -> GatewaySettings:
        try:
            fallback_models = json.loads(
                os.environ.get("LOCAL_CODEX_GATEWAY_FALLBACK_MODELS", "[]"),
            )
        except (ValueError, RecursionError):
            raise ValueError("Gateway fallback 모델 설정은 JSON 배열이어야 합니다.") from None
        if not isinstance(fallback_models, list):
            raise ValueError("Gateway fallback 모델 설정은 JSON 배열이어야 합니다.")
        key_db = _key_db_from_environment()
        return cls(
            model=os.environ.get("LOCAL_CODEX_GATEWAY_MODEL", ""),
            effort=os.environ.get("LOCAL_CODEX_GATEWAY_EFFORT", ""),
            api_key=os.environ.get("LOCAL_CODEX_GATEWAY_API_KEY", "") if key_db is None else "",
            key_db=key_db,
            response_db=(
                Path(os.environ["LLM_GATEWAY_RESPONSE_DB"])
                if os.environ.get("LLM_GATEWAY_RESPONSE_DB") else None
            ),
            trust_proxy_owner=os.environ.get("LLM_GATEWAY_TRUST_PROXY_OWNER") == "1",
            binary=os.environ.get("LOCAL_CODEX_GATEWAY_BINARY", "codex"),
            timeout_seconds=float(os.environ.get("LOCAL_CODEX_GATEWAY_TIMEOUT", "120")),
            fallback_models=tuple(fallback_models),
            azure_deployment=os.environ.get("LOCAL_CODEX_GATEWAY_AZURE_DEPLOYMENT") or None,
        )


def _error(error: GatewayError, request_id: str, *, standard: bool = False) -> JSONResponse:
    if error.status_code >= 500:
        logger.warning(
            "Local Codex Gateway failed: request_id=%s status=%s code=%s",
            request_id, error.status_code, error.code,
        )
    return JSONResponse(
        status_code=error.status_code,
        content={
            "error": {
                "type": (
                    "server_error" if error.status_code >= 500
                    else "rate_limit_error" if error.status_code == 429
                    else "invalid_request_error"
                ),
                "code": "invalid_api_key" if standard and error.status_code == 401 else error.code,
                "message": error.message,
                "param": error.param,
            },
            **({} if standard else {"request_id": request_id}),
        },
        headers={"X-Request-ID": request_id, "Cache-Control": "no-store"},
    )


async def _watch_disconnect(request: Request) -> None:
    while True:
        message = await request.receive()
        if message["type"] == "http.disconnect":
            return


async def _request_object(request: Request) -> dict[str, Any]:
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > _MAX_REQUEST_BYTES:
            raise GatewayError(413, "request_too_large", "Gateway 요청 상한을 초과했습니다.")
    try:
        payload = json.loads(body)
        # Escaped surrogate code points and non-finite values cannot go to the model or JSON wire.
        json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (ValueError, UnicodeDecodeError, RecursionError):
        raise GatewayError(400, "invalid_json", "JSON 요청이 필요합니다.") from None
    if not isinstance(payload, dict):
        raise GatewayError(400, "invalid_request", "JSON object 요청이 필요합니다.")
    return payload


async def _authorized(supplied: str, api_key: str, key_db: Path | None) -> bool:
    if not supplied.startswith("Bearer "):
        return False
    token = supplied.removeprefix("Bearer ")
    if not token or not token.isascii():
        return False
    if key_db is None:
        return secrets.compare_digest(token, api_key)
    try:
        return await asyncio.to_thread(active_key, key_db, token)
    except KeyRegistryError:
        raise GatewayError(
            503, "key_registry_unavailable", "Gateway 인증 저장소를 사용할 수 없습니다.",
        ) from None


def _authenticated_app(title: str, api_key: str, key_db: Path | None) -> FastAPI:
    app = FastAPI(title=title, docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def local_authentication(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        request_id = "local_" + uuid4().hex
        try:
            try:
                local = (
                    request.client is not None
                    and ipaddress.ip_address(
                        request.client.host,
                    ).is_loopback
                )
            except ValueError:
                local = False
            if not local:
                raise GatewayError(403, "loopback_only", "로컬 연결만 허용합니다.")
            if request.headers.get("origin") is not None:
                raise GatewayError(403, "server_only", "브라우저 직접 호출은 허용하지 않습니다.")
            azure_request = request.url.path.startswith("/openai/deployments/")
            supplied = request.headers.get("authorization", "")
            if azure_request and not supplied:
                supplied = "Bearer " + request.headers.get("api-key", "")
            if not await _authorized(supplied, api_key, key_db):
                raise GatewayError(401, "unauthorized", "Gateway 인증이 필요합니다.")
            request.state.key_owner = hashlib.sha256(supplied.encode("ascii")).hexdigest()
            response = await call_next(request)
            response.headers["Cache-Control"] = "no-store"
            response.headers.setdefault("X-Request-ID", request_id)
            return response
        except GatewayError as error:
            return _error(error, request_id, standard=request.url.path.startswith(_STANDARD_PATHS))

    @app.exception_handler(GatewayError)
    async def gateway_error(request: Request, error: GatewayError) -> Response:
        return _error(error, "local_" + uuid4().hex,
                      standard=request.url.path.startswith(_STANDARD_PATHS))

    return app


def _public_models_from_environment() -> list[str]:
    message = "LLM_GATEWAY_PUBLIC_MODELS에는 중복 없는 모델 이름의 JSON 배열이 필요합니다."
    segment = r"[A-Za-z0-9][A-Za-z0-9._:-]*"
    try:
        models = json.loads(os.environ.get("LLM_GATEWAY_PUBLIC_MODELS", ""))
    except (ValueError, RecursionError):
        raise ValueError(message) from None
    if (
        not isinstance(models, list)
        or not models
        or any(
            not isinstance(model, str)
            or not re.fullmatch(rf"{segment}(/{segment})*", model)
            for model in models
        )
        or len(set(models)) != len(models)
    ):
        raise ValueError(message)
    return models


def create_key_authority_app() -> FastAPI:
    """Authenticate reverse-proxy subrequests without starting an inference backend."""
    key_db = _key_db_from_environment()
    if key_db is None:
        raise ValueError("키 인증 서버에는 LLM_GATEWAY_KEY_DB 설정이 필요합니다.")
    model_ids = _public_models_from_environment()
    app = _authenticated_app("pydemia LLM Gateway – Key authority", "", key_db)

    @app.get("/check", status_code=204)
    async def check(request: Request) -> Response:
        return Response(status_code=204, headers={"X-Gateway-Owner": request.state.key_owner})

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {"id": model, "object": "model", "created": 0, "owned_by": "pydemia"}
                for model in model_ids
            ],
        }

    return app


def create_embeddings_app() -> FastAPI:
    """Serve the named embedding model with registry or legacy file authentication."""
    key_db = _key_db_from_environment()
    key = ""
    if key_db is None:
        key_path = os.environ.get("LLM_GATEWAY_EMBEDDINGS_API_KEY_FILE")
        if not key_path:
            raise ValueError("Set LLM_GATEWAY_EMBEDDINGS_API_KEY_FILE to the team key file.")
        key = Path(key_path).read_text(encoding="ascii").strip()
        _validate_api_key(key)
    from llm_gateway.e5 import embedding_router

    app = _authenticated_app("pydemia LLM Gateway – Embeddings", key, key_db)
    app.include_router(embedding_router())
    return app


def create_app(
    settings: GatewaySettings | None = None,
    *,
    backend: Backend | None = None,
) -> FastAPI:
    selected = settings or GatewaySettings.from_environment()
    if backend is None:
        if shutil.which(selected.binary) is None:
            raise ValueError("LOCAL_CODEX_GATEWAY_BINARY를 확인해 주세요.")
        backend = CodexRunner(
            binary=selected.binary,
            model=selected.model,
            effort=selected.effort,
            timeout_seconds=selected.timeout_seconds,
            fallback_models=selected.fallback_models,
        )
    run = backend
    app = _authenticated_app("Local Codex test gateway", selected.api_key, selected.key_db)

    @app.get("/health/ready")
    async def readiness() -> dict[str, Any]:
        return {
            "status": "ready",
            "model": selected.model,
            "effort": selected.effort,
            "model_priority": [selected.model, *selected.fallback_models],
            "azure_deployment": selected.azure_deployment,
            "scope": "local-test-only",
            "embeddings": False,
        }

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": selected.model, "object": "model", "owned_by": "local-codex-test"}],
        }

    slots = asyncio.Semaphore(2)

    async def infer(prepared: PreparedChat) -> CodexResult:
        if slots.locked():
            raise GatewayError(429, "rate_limit_exceeded", "Codex가 사용 중입니다.")
        async with slots:
            try:
                async with asyncio.timeout(selected.timeout_seconds):
                    return await run(prepared)
            except TimeoutError:
                raise GatewayError(
                    504, "codex_timeout", "Codex 모델 응답 시간이 초과됐습니다."
                ) from None

    async def run_codex(request: Request, prepared: PreparedChat) -> CodexResult:
        task = asyncio.create_task(infer(prepared))
        disconnected = asyncio.create_task(_watch_disconnect(request))
        try:
            await asyncio.wait((task, disconnected), return_when=asyncio.FIRST_COMPLETED)
            if not task.done():
                raise GatewayError(499, "client_disconnected", "호출 연결이 종료됐습니다.")
            return await task
        finally:
            task.cancel()
            disconnected.cancel()
            await asyncio.gather(task, disconnected, return_exceptions=True)

    async def complete_chat(request: Request, *, client_model: str) -> dict[str, Any]:
        payload = await _request_object(request)
        if payload.get("model") != client_model:
            raise GatewayError(400, "invalid_request_error", "설정된 모델만 사용할 수 있습니다.")
        prepared = prepare_chat(
            {**payload, "model": selected.model}, model=selected.model, effort=selected.effort,
        )
        result = await run_codex(request, prepared)
        return completion(
            prepared, result.text,
            model=selected.model if result.model is None else result.model,
            usage=result.usage,
        )

    @app.post("/v1/chat/completions")
    async def chat(request: Request) -> dict[str, Any]:
        return await complete_chat(request, client_model=selected.model)

    @app.post("/openai/deployments/{deployment}/chat/completions")
    async def azure_chat(request: Request, deployment: str) -> dict[str, Any]:
        if selected.azure_deployment is None or deployment != selected.azure_deployment:
            raise GatewayError(404, "unknown_deployment", "설정된 Azure deployment가 아닙니다.")
        return await complete_chat(request, client_model=deployment)

    app.include_router(responses_router(
        model=selected.model, effort=selected.effort, database=selected.response_db,
        trust_proxy_owner=selected.trust_proxy_owner, read_object=_request_object,
        run_foreground=run_codex, infer=infer,
    ))

    @app.post("/v1/embeddings")
    async def unsupported() -> None:
        raise GatewayError(
            501, "unsupported_endpoint", "임베딩은 별도의 임베딩 Gateway에서 제공합니다."
        )

    return app
