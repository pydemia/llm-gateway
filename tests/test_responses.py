"""Exercise the Responses wire format through the official async SDK."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock

import httpx
import pytest
from openai import AsyncOpenAI, BadRequestError, InternalServerError
from openai.types.responses import Response
from pydantic import BaseModel

from llm_gateway.app import GatewaySettings, create_app
from llm_gateway.runner import CodexResult

_KEY = "local-test-only-credential-123456789"
_MODEL = "test-codex-model"


def _client(backend: AsyncMock, *, timeout: float = 120) -> AsyncOpenAI:
    settings = GatewaySettings(
        model=_MODEL, effort="medium", api_key=_KEY, timeout_seconds=timeout,
        fallback_models=("fallback",),
    )
    app = create_app(settings, backend=backend)
    return AsyncOpenAI(
        api_key=_KEY, base_url="http://127.0.0.1/v1", max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.ASGITransport(app=app)),
        _strict_response_validation=True,
    )


def _text_result() -> CodexResult:
    return CodexResult(
        json.dumps({"content": "답변\n두 번째 줄", "tool_calls": []}), model="fallback",
        usage={"input_tokens": 12, "output_tokens": 5, "cached_input_tokens": 7,
               "reasoning_output_tokens": 2},
    )


async def test_responses_sdk_text_and_stateless_history() -> None:
    backend = AsyncMock(return_value=_text_result())
    async with _client(backend) as client:
        response = await client.responses.create(
            model=_MODEL, instructions="간단히 답하세요", input="첫 질문", store=False,
            reasoning={"effort": "medium"}, metadata={"test": "first"},
        )
        assert isinstance(response, Response)
        assert response.id.startswith("resp_")
        assert response.model == "fallback" and response.status == "completed"
        assert response.output_text == "답변\n두 번째 줄"
        assert response.metadata == {"test": "first"}
        assert response.usage.total_tokens == 17
        assert response.usage.input_tokens_details.cached_tokens == 7
        assert response.usage.output_tokens_details.reasoning_tokens == 2
        first_prompt = json.loads(backend.await_args.args[0].prompt.split("\n\n", 1)[1])
        assert first_prompt["messages"] == [
            {"role": "developer", "content": "간단히 답하세요"},
            {"role": "user", "content": "첫 질문"},
        ]
        await client.responses.create(model=_MODEL, input=[
            {"role": "user", "content": "첫 질문"},
            *response.output,
            {"role": "user", "content": [{"type": "input_text", "text": "다음 질문"}]},
        ])
        history = json.loads(backend.await_args.args[0].prompt.split("\n\n", 1)[1])["messages"]
        assert history[1:] == [
            {"role": "assistant", "content": [{"type": "text", "text": response.output_text}]},
            {"role": "user", "content": [{"type": "text", "text": "다음 질문"}]},
        ]


async def test_responses_sdk_stream_assembles_final_response() -> None:
    backend = AsyncMock(return_value=_text_result())
    async with _client(backend) as client, client.responses.stream(
        model=_MODEL, input="테스트",
    ) as stream:
        events = [event async for event in stream]
        response = await stream.get_final_response()
    assert [event.sequence_number for event in events] == list(range(len(events)))
    assert [event.type for event in events] == [
        "response.created", "response.in_progress", "response.output_item.added",
        "response.content_part.added", "response.output_text.delta", "response.output_text.done",
        "response.content_part.done", "response.output_item.done", "response.completed",
    ]
    assert events[0].response.id == response.id
    assert events[0].response.output == [] and events[0].response.usage is None
    assert events[4].delta == response.output_text == "답변\n두 번째 줄"
    assert response.output[0].id == events[4].item_id and response.usage.total_tokens == 17
    backend.assert_awaited_once()


class StructuredAnswer(BaseModel):
    answer: str


async def test_sdk_parse_uses_native_json_schema() -> None:
    backend = AsyncMock(return_value=CodexResult('{"answer":"yes"}', None))
    async with _client(backend) as client:
        response = await client.responses.parse(
            model=_MODEL, input="Answer yes.", text_format=StructuredAnswer,
        )
    assert backend.await_args.args[0].native_response
    assert response.output_parsed == StructuredAnswer(answer="yes")
    assert response.usage is None


async def test_streaming_functions_and_resubmitted_parallel_call_results() -> None:
    result = {"content": None, "tool_calls": [
        {"name": "lookup", "arguments": {"key": value}} for value in ("a", "b")
    ]}
    backend = AsyncMock(side_effect=[CodexResult(json.dumps(result), None), _text_result()])
    tool = {"type": "function", "name": "lookup", "parameters": {
        "type": "object", "properties": {"key": {"type": "string"}},
        "required": ["key"], "additionalProperties": False,
    }, "strict": True}
    async with _client(backend) as client:
        async with client.responses.stream(
            model=_MODEL, input="look these up", tools=[tool],
            tool_choice={"type": "function", "name": "lookup"},
        ) as stream:
            events = [event async for event in stream]
            response = await stream.get_final_response()
        calls = response.output
        assert len(calls) == 2 and calls[0].call_id != calls[1].call_id
        assert [e.delta for e in events if e.type == "response.function_call_arguments.delta"] == [
            call.arguments for call in calls
        ]
        await client.responses.create(model=_MODEL, input=[
            {"role": "user", "content": "look these up"}, *calls,
            *[{"type": "function_call_output", "call_id": call.call_id, "output": "found"}
              for call in calls],
        ])
    history = json.loads(backend.await_args.args[0].prompt.split("\n\n", 1)[1])["messages"]
    assert len(history[1]["tool_calls"]) == 2
    assert [msg["tool_call_id"] for msg in history[2:]] == [call.call_id for call in calls]


@pytest.mark.parametrize("overrides", [
    {"model": "wrong"}, {"input": []}, {"input": [{"role": "user", "content": [
        {"type": "input_image", "image_url": "file:test"},
    ]}]}, {"previous_response_id": "resp_example"}, {"conversation": "conv_example"},
    {"store": True}, {"background": True}, {"stream": 1}, {"reasoning": {"effort": "high"}},
    {"tools": [{"type": "web_search"}]}, {"max_output_tokens": 20},
    {"input": [{"type": "function_call_output", "call_id": "unknown", "output": "a"}]},
    {"input": [{"type": "message", "role": ["user"], "content": "x"}]},
    {"input": [{"role": "user", "content": [{"type": "output_text", "text": "no"}]}]},
])
async def test_invalid_requests_fail_before_model_invocation(overrides: dict) -> None:
    backend = AsyncMock()
    async with _client(backend) as client:
        with pytest.raises(BadRequestError) as caught:
            await client.responses.create(model=_MODEL, input="text", extra_body=overrides)
    assert caught.value.code == "invalid_request_error"
    backend.assert_not_awaited()


async def test_stream_errors_return_http_status_and_cancel_runner() -> None:
    stopped = asyncio.Event()

    async def hang(_):
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    backend = AsyncMock(side_effect=hang)
    async with _client(backend, timeout=0.02) as client:
        with pytest.raises(InternalServerError) as caught:
            await client.responses.create(model=_MODEL, input="text", stream=True)
    assert caught.value.status_code == 504 and caught.value.code == "codex_timeout"
    assert stopped.is_set()


async def test_client_disconnect_during_generation_cancels_backend() -> None:
    started, stopped = asyncio.Event(), asyncio.Event()

    async def backend(_):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    settings = GatewaySettings(model=_MODEL, effort="medium", api_key=_KEY)
    app = create_app(settings, backend=backend)
    path = "/v1/responses"
    request = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
        "path": path, "raw_path": path.encode(), "scheme": "http", "query_string": b"",
        "root_path": "", "client": ("127.0.0.1", 12345), "server": ("127.0.0.1", 80),
        "headers": [(b"authorization", ("Bearer " + _KEY).encode())],
    }
    incoming = asyncio.Queue()
    await incoming.put({"type": "http.request", "body": json.dumps({
        "model": _MODEL, "input": "hello", "stream": True,
    }).encode(), "more_body": False})
    async with asyncio.timeout(3):
        task = asyncio.create_task(app(request, incoming.get, AsyncMock()))
        await started.wait()
        await incoming.put({"type": "http.disconnect"})
        await stopped.wait()
        await task
