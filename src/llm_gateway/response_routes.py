"""HTTP lifecycle for generic Responses and the Jobs summary workflow."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from llm_gateway.background import BackgroundResponses
from llm_gateway.protocol import GatewayError, PreparedChat
from llm_gateway.response_store import (
    ResponseStore,
    as_input_items,
    canonical_input_items,
    page_input_items,
)
from llm_gateway.responses import (
    completed_response,
    failed_response_event,
    prepare_response,
    response_events,
    response_snapshot,
    start_response_events,
)
from llm_gateway.runner import CodexResult

Document = dict[str, Any]
logger = logging.getLogger(__name__)


def _query(request: Request, allowed: set[str]) -> dict[str, str]:
    result = dict(request.query_params)
    for key in result:
        if key not in allowed or len(request.query_params.getlist(key)) != 1:
            raise GatewayError(400, "unsupported_parameter", "지원하지 않는 쿼리입니다.", param=key)
    return result


def _int_param(params: dict[str, str], name: str, default: int) -> int:
    if name not in params:
        return default
    try:
        return int(params[name])
    except ValueError:
        raise GatewayError(
            400, "invalid_request_error", "정수를 지정해 주세요.", param=name
        ) from None


def _bool_param(params: dict[str, str], name: str, default: bool) -> bool:
    if name not in params:
        return default
    if params[name] not in ("true", "false"):
        raise GatewayError(400, "invalid_request_error", "boolean을 지정해 주세요.", param=name)
    return params[name] == "true"


async def _stream_events(
    initial: Document,
    finish: Callable[[], Awaitable[Document]],
    *,
    after: int = -1,
    obfuscate: bool = True,
) -> AsyncIterator[str]:
    for index, frame in enumerate(start_response_events(initial)):
        if index > after:
            yield frame
    try:
        result = await finish()
    except GatewayError as error:
        if after < 2:
            code = "rate_limit_exceeded" if error.status_code == 429 else "server_error"
            yield failed_response_event(
                initial, sequence_number=2, message=error.message, code=code
            )
        return
    if result["status"] in ("failed", "cancelled"):
        if after < 2:
            kind = "response.failed" if result["status"] == "failed" else "response.incomplete"
            event = {"type": kind, "sequence_number": 2, "response": result}
            yield f"event: {kind}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"
        return
    for frame in response_events(
        result, starting_after=max(1, after), include_obfuscation=obfuscate
    ):
        yield frame


def responses_router(
    *,
    model: str,
    effort: str,
    database: Path | None,
    trust_proxy_owner: bool,
    read_object: Callable[[Request], Awaitable[Document]],
    run_foreground: Callable[[Request, PreparedChat], Awaitable[CodexResult]],
    infer: Callable[[PreparedChat], Awaitable[CodexResult]],
) -> APIRouter:
    store = ResponseStore(database)
    jobs = BackgroundResponses(max_active=16, concurrency=2)

    async def prune() -> None:
        while True:
            await asyncio.sleep(3600)
            try:
                await asyncio.to_thread(store.prune_expired)
            except GatewayError:
                logger.warning("Scheduled Responses retention cleanup will retry.")

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        cleaner = asyncio.create_task(prune())
        try:
            yield
        finally:
            cleaner.cancel()
            await asyncio.gather(cleaner, return_exceptions=True)
            await jobs.close()

    router = APIRouter(lifespan=lifespan)

    def key_owner(request: Request) -> str:
        if not trust_proxy_owner:
            if "x-gateway-owner" in request.headers:
                raise GatewayError(
                    403, "permission_denied", "프록시 소유자 전달이 설정되지 않았습니다."
                )
            return str(request.state.key_owner)
        # Authenticated private origin. nginx overwrites this header on every request.
        owner = request.headers.get("x-gateway-owner", "")
        if not re.fullmatch("[a-f0-9]{64}", owner):
            raise GatewayError(
                403, "permission_denied", "게이트웨이 키 소유자를 확인할 수 없습니다."
            )
        return owner

    async def save(owner: str, response: Document, items: list[Document]) -> None:
        await asyncio.to_thread(store.save, owner, response, items)

    @router.post("/v1/responses")
    async def create(request: Request) -> Response:
        owner = key_owner(request)
        body = await read_object(request)
        for flag in ("store", "background"):
            if body.get(flag) is not None and type(body[flag]) is not bool:
                raise GatewayError(
                    400, "invalid_request_error", "boolean을 지정해 주세요.", param=flag
                )
        background = body.get("background") is True
        persist = body.get("store") is not False
        if background and not persist:
            raise GatewayError(
                400, "invalid_request_error", "백그라운드 응답은 저장해야 합니다.", param="store"
            )
        current = as_input_items(body["input"]) if body.get("input") not in (None, []) else []
        payload = dict(body)
        previous = payload.pop("previous_response_id", None)
        if previous is not None:
            if not isinstance(previous, str) or not previous:
                raise GatewayError(
                    400,
                    "invalid_request_error",
                    "이전 응답 ID가 필요합니다.",
                    param="previous_response_id",
                )
            history = await asyncio.to_thread(store.history, owner, previous)
            current = history + current
            if len(json.dumps(current, ensure_ascii=False)) > 2 * 1024 * 1024:
                raise GatewayError(
                    400, "context_length_exceeded", "대화 길이 상한을 초과했습니다.", param="input"
                )
            payload["input"] = current
        prepared = prepare_response(payload, model=model, effort=effort)
        items = canonical_input_items(current) if persist else []
        initial = response_snapshot(
            body,
            prepared,
            model=model,
            created_at=int(time.time()),
            response_id="resp_" + uuid4().hex,
            status="queued" if background else "in_progress",
        )

        async def generate() -> Document:
            result = (
                await infer(prepared)
                if background or body.get("stream")
                else await run_foreground(request, prepared)
            )
            return completed_response(
                body,
                prepared,
                result,
                model=model,
                created_at=initial["created_at"],
                response_id=initial["id"],
            )

        async def foreground() -> Document:
            result = await generate()
            if persist:
                await save(owner, result, items)
            return result

        finish = foreground
        if background:
            queued = jobs.submit(owner, initial, items, generate, save)
            if not body.get("stream"):
                return JSONResponse(queued)
            watch = jobs.watch(owner, initial["id"])
            assert watch is not None

            async def wait_job() -> Document:
                return await watch

            finish = wait_job
        if body.get("stream"):
            options = body.get("stream_options") or {}
            return StreamingResponse(
                _stream_events(initial, finish, obfuscate=options.get("include_obfuscation", True)),
                media_type="text/event-stream",
            )
        return JSONResponse(await finish())

    @router.get("/v1/responses/{response_id}")
    async def retrieve(request: Request, response_id: str) -> Response:
        owner = key_owner(request)
        params = _query(request, {"stream", "starting_after", "include_obfuscation"})
        stream = _bool_param(params, "stream", False)
        after = _int_param(params, "starting_after", -1)
        obfuscate = _bool_param(params, "include_obfuscation", True)
        if "starting_after" in params and (not stream or after < 0):
            raise GatewayError(
                400,
                "invalid_request_error",
                "스트림 이벤트 번호가 필요합니다.",
                param="starting_after",
            )
        current = jobs.get(owner, response_id)
        if current is None:
            current = await asyncio.to_thread(store.get, owner, response_id)
        if not stream:
            return JSONResponse(current)
        watch = jobs.watch(owner, response_id)

        async def saved_or_running() -> Document:
            if watch is not None:
                return await watch
            return await asyncio.to_thread(store.get, owner, response_id)

        return StreamingResponse(
            _stream_events(current, saved_or_running, after=after, obfuscate=obfuscate),
            media_type="text/event-stream",
        )

    @router.delete("/v1/responses/{response_id}")
    async def delete(request: Request, response_id: str) -> Document:
        owner = key_owner(request)
        if jobs.discard_unsaved(owner, response_id):
            return {"id": response_id, "object": "response.deleted", "deleted": True}
        if jobs.get(owner, response_id) is not None:
            raise GatewayError(409, "conflict", "실행 중인 응답을 먼저 취소해 주세요.")
        return await asyncio.to_thread(store.delete, owner, response_id)

    @router.post("/v1/responses/{response_id}/cancel")
    async def cancel(request: Request, response_id: str) -> Document:
        owner = key_owner(request)
        result = await jobs.cancel(owner, response_id)
        if result is not None:
            return result
        result = await asyncio.to_thread(store.get, owner, response_id)
        if not result.get("background"):
            raise GatewayError(
                400,
                "invalid_request_error",
                "백그라운드 응답만 취소할 수 있습니다.",
                param="response_id",
            )
        return result

    @router.get("/v1/responses/{response_id}/input_items")
    async def inputs(request: Request, response_id: str) -> Document:
        owner = key_owner(request)
        params = _query(request, {"limit", "order", "after"})
        limit = _int_param(params, "limit", 20)
        after, order = params.get("after"), params.get("order", "desc")
        active_items = jobs.input_items(owner, response_id)
        if active_items is not None:
            return page_input_items(active_items, limit=limit, after=after, order=order)
        return await asyncio.to_thread(
            store.list_input_items,
            owner,
            response_id,
            limit=limit,
            after=after,
            order=order,
        )

    @router.post("/workflows/jobs/summarize")
    async def summarize(request: Request) -> Document:
        payload = await read_object(request)
        text = payload.get("text")
        if set(payload) != {"text"} or not isinstance(text, str) or not text.strip():
            raise GatewayError(
                400, "invalid_request_error", "공고 본문을 text로 보내 주세요.", param="text"
            )
        body = {
            "model": model,
            "input": text,
            "store": False,
            "instructions": "공고 본문에 명시된 직무와 지원 요건을 한국어 한 문장으로 요약하세요.",
        }
        prepared = prepare_response(body, model=model, effort=effort)
        created = int(time.time())
        result = await run_foreground(request, prepared)
        response = completed_response(body, prepared, result, model=model, created_at=created)
        summary = "".join(
            part["text"]
            for item in response["output"]
            for part in item.get("content", [])
            if part["type"] == "output_text"
        )
        return {"model": response["model"], "summary": summary}

    return router
