"""Exercise the Responses wire format through the official async SDK."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
from openai import AsyncOpenAI, BadRequestError, NotFoundError
from openai.types.responses import Response, ResponseStreamEvent
from pydantic import BaseModel, TypeAdapter

from llm_gateway import response_store
from llm_gateway.app import GatewaySettings, create_app
from llm_gateway.protocol import GatewayError
from llm_gateway.responses import completed_response, prepare_response, response_events
from llm_gateway.runner import CodexResult

_KEY = "local-test-only-credential-123456789"
_MODEL = "test-codex-model"


@pytest.fixture(autouse=True)
def _temporary_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(response_store, "_default_path", lambda: tmp_path / "responses.sqlite3")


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
               "cache_write_tokens": 1, "reasoning_output_tokens": 2},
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
        assert response.output[0].content[0].parsed is not None
        await client.responses.parse(
            model=_MODEL, input=[*response.output, {"role": "user", "content": "Again"}],
            text_format=StructuredAnswer,
        )
    assert "parsed" not in backend.await_args.args[0].prompt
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


@pytest.mark.parametrize(("overrides", "param"), [
    ({"input": []}, "input"), ({"input": [{"role": "user", "content": [
        {"type": "input_image", "image_url": "file:test"},
    ]}]}, "input"), ({"stream": 1}, "stream"),
    ({"reasoning": {"effort": "impossible"}}, "reasoning.effort"),
    ({"tools": [{"type": "web_search"}]}, "tools"),
    ({"max_output_tokens": 20}, "max_output_tokens"),
    ({"input": [{"type": "function_call_output", "call_id": "unknown", "output": "a"}]}, "input"),
    ({"input": [{"type": "message", "role": ["user"], "content": "x"}]}, "input"),
    ({"input": [{"role": "user", "content": [{"type": "output_text", "text": "no"}]}]}, "input"),
    ({"text": {"verbosity": "extra"}}, "text.verbosity"), ({"temperature": 0.2}, "temperature"),
    ({"top_logprobs": True}, "top_logprobs"), ({"max_tool_calls": 0}, "max_tool_calls"),
    ({"stream_options": {"include_obfuscation": False}}, "stream_options"),
    ({"tool_choice": {"type": "allowed_tools", "mode": "required", "tools": []}}, "tool_choice"),
])
async def test_invalid_requests_fail_before_model_invocation(overrides: dict, param: str) -> None:
    backend = AsyncMock()
    async with _client(backend) as client:
        with pytest.raises(BadRequestError) as caught:
            await client.responses.create(model=_MODEL, input="text", extra_body=overrides)
    assert caught.value.type == "invalid_request_error" and caught.value.param == param
    assert caught.value.code
    backend.assert_not_awaited()


async def test_unknown_model_has_standard_error_fields() -> None:
    backend = AsyncMock()
    async with _client(backend) as client:
        with pytest.raises(NotFoundError) as caught:
            await client.responses.create(model="wrong", input="text")
    assert caught.value.code == "model_not_found" and caught.value.param == "model"
    backend.assert_not_awaited()


async def test_stream_errors_emit_failure_event_and_cancel_runner() -> None:
    stopped = asyncio.Event()

    async def hang(_):
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    backend = AsyncMock(side_effect=hang)
    async with _client(backend, timeout=0.02) as client:
        stream = await client.responses.create(model=_MODEL, input="text", stream=True)
        events = [event async for event in stream]
    assert [e.type for e in events] == [
        "response.created", "response.in_progress", "response.failed",
    ]
    assert events[-1].response.status == "failed"
    assert events[-1].response.error.code == "server_error"
    assert events[-1].response.id == events[0].response.id
    assert stopped.is_set()


async def test_native_settings_and_nullable_request_fields() -> None:
    backend = AsyncMock(return_value=_text_result())
    async with _client(backend) as client:
        response = await client.responses.create(
            model=_MODEL, input="say yes", reasoning={"effort": "high"}, text={"verbosity": "low"},
            parallel_tool_calls=None, temperature=None, max_output_tokens=None,
            max_tool_calls=1, top_logprobs=0, top_p=None,
        )
    prepared = backend.await_args.args[0]
    assert (prepared.verbosity, prepared.reasoning_effort) == ("low", "high")
    assert response.text.verbosity == "low" and response.text.format.type == "text"
    assert response.reasoning.effort == "high" and response.max_tool_calls == 1
    assert response.parallel_tool_calls and response.temperature is response.top_p is None


async def test_instructions_only_and_assistant_phase_replay() -> None:
    backend = AsyncMock(return_value=_text_result())
    async with _client(backend) as client:
        await client.responses.create(model=_MODEL, input=[], instructions="Say hello")
        assert json.loads(backend.await_args.args[0].prompt.split("\n\n")[1])["messages"] == [
            {"role": "developer", "content": "Say hello"},
        ]
        await client.responses.create(model=_MODEL, input=[
            {"role": "assistant", "phase": "commentary", "content": "Working on the answer."},
            {"role": "user", "content": "Continue"},
        ])
    assert json.loads(backend.await_args.args[0].prompt.split("\n\n")[1])["messages"][0][
        "phase"
    ] == "commentary"


async def test_parameters_optional_allowed_functions_and_strict_final_answer() -> None:
    backend = AsyncMock(side_effect=[
        CodexResult('{"content":null,"tool_calls":[{"name":"clock","arguments":{}}]}', None),
        CodexResult('{"content":{"answer":"now"},"tool_calls":[]}', None),
    ])
    tools = [{"type": "function", "name": name} for name in ("clock", "unused")]
    choice = {"type": "allowed_tools", "mode": "auto",
              "tools": [{"type": "function", "name": "clock"}]}
    text = {"format": {"type": "json_schema", "name": "Answer", "strict": True,
                       "schema": {"type": "object", "properties": {"answer": {"type": "string"}},
                                  "required": ["answer"], "additionalProperties": False}}}
    async with _client(backend) as client:
        response = await client.responses.create(
            model=_MODEL, input="What time is it?", tools=tools, tool_choice=choice, text=text,
        )
        call = response.output[0]
        assert call.name == "clock" and call.arguments == "{}"
        assert len(response.tools) == 2 and response.tool_choice.type == "allowed_tools"
        assert "unused" not in backend.await_args.args[0].prompt
        response = await client.responses.create(
            model=_MODEL, tools=tools, tool_choice=choice, text=text, input=[
                {**call.to_dict(), "parsed_arguments": {}},
                {"type": "function_call_output", "call_id": call.call_id, "output": "now"},
            ],
        )
    assert json.loads(response.output_text) == {"answer": "now"}


def test_missing_usage_details_stay_unknown_and_invalid_usage_is_rejected() -> None:
    body = {"model": _MODEL, "input": "hi"}
    prepared = prepare_response(body, model=_MODEL, effort="high")
    counts = {"input_tokens": 2, "cached_input_tokens": 1, "output_tokens": 1}
    raw = completed_response(body, prepared, CodexResult(_text_result().text, counts),
                             model=_MODEL, created_at=1)
    assert Response.model_validate(raw, strict=True).usage is None
    with pytest.raises(GatewayError, match="token"):
        completed_response(body, prepared, CodexResult(_text_result().text, {
            **counts, "reasoning_output_tokens": 2,
        }), model=_MODEL, created_at=1)


@pytest.mark.parametrize("obfuscate", [True, False])
def test_stream_deltas_validate_and_concatenate(obfuscate: bool) -> None:
    body = {"model": _MODEL, "input": "hi"}
    content = "한🙂\n" * 130
    raw = completed_response(body, prepare_response(body, model=_MODEL, effort="medium"),
                             CodexResult(json.dumps({"content": content, "tool_calls": []}), None),
                             model=_MODEL, created_at=1)
    validator = TypeAdapter(ResponseStreamEvent)
    events = []
    for frame in response_events(raw, starting_after=1, include_obfuscation=obfuscate):
        payload = json.loads(frame.split("data: ", 1)[1])
        event = validator.validate_python(payload, strict=True)
        assert event.type == frame.splitlines()[0].removeprefix("event: ")
        if event.type == "response.output_text.delta":
            assert bool(payload.get("obfuscation")) == obfuscate
        events.append(event)
    assert [e.sequence_number for e in events] == list(range(2, 2 + len(events)))
    deltas = [e.delta for e in events if e.type == "response.output_text.delta"]
    assert len(deltas) > 1 and "".join(deltas) == content


def _stream_request() -> tuple[dict, asyncio.Queue]:
    path = "/v1/responses"
    request = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
        "path": path, "raw_path": path.encode(), "scheme": "http", "query_string": b"",
        "root_path": "", "client": ("127.0.0.1", 12345), "server": ("127.0.0.1", 80),
        "headers": [(b"authorization", ("Bearer " + _KEY).encode())],
    }
    incoming: asyncio.Queue = asyncio.Queue()
    incoming.put_nowait({"type": "http.request", "body": json.dumps({
        "model": _MODEL, "input": "hello", "stream": True, "store": False,
    }).encode(), "more_body": False})
    return request, incoming


async def test_stream_starts_before_backend_result_is_available() -> None:
    finish = asyncio.Event()

    async def backend(_):
        await finish.wait()
        return _text_result()

    settings = GatewaySettings(model=_MODEL, effort="medium", api_key=_KEY)
    app = create_app(settings, backend=backend)
    request, incoming = _stream_request()
    outgoing: asyncio.Queue = asyncio.Queue()
    async with asyncio.timeout(3):
        task = asyncio.create_task(app(request, incoming.get, outgoing.put))
        try:
            assert (await outgoing.get())["status"] == 200
            frames = b""
            while b"event: response.in_progress\n" not in frames:
                frames += (await outgoing.get())["body"]
            assert b"event: response.created\n" in frames
        finally:
            finish.set()
            await task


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
    request, incoming = _stream_request()
    async with asyncio.timeout(3):
        task = asyncio.create_task(app(request, incoming.get, AsyncMock()))
        await started.wait()
        await incoming.put({"type": "http.disconnect"})
        await stopped.wait()
        await task
