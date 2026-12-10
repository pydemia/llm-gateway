"""Adapt stateless OpenAI Responses requests to the gateway's validated Codex protocol."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any, NoReturn
from uuid import uuid4

from llm_gateway.protocol import GatewayError, PreparedChat, completion, prepare_chat
from llm_gateway.runner import CodexResult


def _invalid(message: str) -> NoReturn:
    raise GatewayError(400, "invalid_request_error", message)


def _message_content(content: Any, *, assistant: bool = False) -> str | list[dict[str, str]]:
    if isinstance(content, str):
        return content
    if not isinstance(content, list) or not content:
        _invalid("input 메시지에는 텍스트가 필요합니다.")
    parts = []
    for part in content:
        if not isinstance(part, dict) or not isinstance(part.get("text"), str):
            _invalid("텍스트 input만 지원합니다.")
        input_text = part.get("type") == "input_text" and set(part) == {"type", "text"}
        output_text = (
            assistant and part.get("type") == "output_text"
            and not (set(part) - {"type", "text", "annotations", "logprobs"})
            and part.get("annotations") in (None, []) and part.get("logprobs") in (None, [])
        )
        if not (input_text or output_text):
            _invalid("텍스트 input과 이전 assistant의 output_text만 지원합니다.")
        parts.append({"type": "text", "text": part["text"]})
    return parts


def _input_messages(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, str):
        return [{"role": "user", "content": value}]
    if not isinstance(value, list) or not value:
        _invalid("input에는 문자열 또는 한 개 이상의 항목이 필요합니다.")
    messages: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, dict):
            _invalid("input 항목 형식이 올바르지 않습니다.")
        # SDK model dumps can include optional null fields on prior output items.
        item = {k: v for k, v in item.items() if v is not None}
        kind = item.get("type", "message")
        if item.get("status", "completed") != "completed" or (
            "id" in item and not isinstance(item["id"], str)
        ):
            _invalid("완료된 input 항목만 사용할 수 있습니다.")
        if kind == "message":
            role = item.get("role")
            if (set(item) - {"type", "id", "status", "role", "content"}
                    or role not in ("system", "developer", "user", "assistant")):
                _invalid("input 메시지 형식이 올바르지 않습니다.")
            content = _message_content(item.get("content"), assistant=role == "assistant")
            messages.append({"role": role, "content": content})
        elif kind == "function_call":
            if set(item) - {"type", "id", "status", "call_id", "name", "arguments"}:
                _invalid("지원하지 않는 function_call 속성이 있습니다.")
            call = {"type": "function", "id": item.get("call_id"), "function": {
                "name": item.get("name"), "arguments": item.get("arguments"),
            }}
            if messages and "tool_calls" in messages[-1]:
                messages[-1]["tool_calls"].append(call)
            else:
                messages.append({"role": "assistant", "content": None, "tool_calls": [call]})
        elif kind == "function_call_output":
            if set(item) - {"type", "id", "status", "call_id", "output"}:
                _invalid("지원하지 않는 function_call_output 속성이 있습니다.")
            messages.append({
                "role": "tool", "tool_call_id": item.get("call_id"),
                "content": _message_content(item.get("output")),
            })
        else:
            _invalid("지원하지 않는 input 항목입니다.")
    return messages


def prepare_response(body: dict[str, Any], *, model: str, effort: str) -> PreparedChat:
    allowed = {
        "model", "input", "instructions", "stream", "reasoning", "text", "tools",
        "tool_choice", "parallel_tool_calls", "metadata", "store", "background",
        "previous_response_id", "conversation", "include", "truncation",
    }
    if set(body) - allowed:
        _invalid("지원하지 않는 Responses 요청 필드가 있습니다.")
    if type(body.get("stream", False)) is not bool:
        _invalid("stream은 boolean이어야 합니다.")
    if body.get("store", False) is not False or body.get("background", False) is not False:
        _invalid("이 Gateway는 store=false와 background=false만 지원합니다.")
    if body.get("previous_response_id") is not None or body.get("conversation") is not None:
        _invalid("이전 대화는 input에 포함해 주세요.")
    if body.get("include") not in (None, []) or body.get("truncation") not in (None, "disabled"):
        _invalid("추가 출력 필드 또는 자동 truncation은 지원하지 않습니다.")
    metadata = body.get("metadata")
    if metadata is not None and (
        not isinstance(metadata, dict) or len(metadata) > 16 or any(
            len(k) > 64 or not isinstance(v, str) or len(v) > 512 for k, v in metadata.items()
        )
    ):
        _invalid("metadata 형식이 올바르지 않습니다.")

    messages = _input_messages(body.get("input"))
    instructions = body.get("instructions")
    if instructions is not None:
        if not isinstance(instructions, str):
            _invalid("instructions는 문자열이어야 합니다.")
        messages.insert(0, {"role": "developer", "content": instructions})
    chat: dict[str, Any] = {"model": body.get("model"), "messages": messages}
    reasoning = body.get("reasoning")
    if reasoning is not None:
        if not isinstance(reasoning, dict) or set(reasoning) - {"effort"}:
            _invalid("reasoning에는 고정된 effort만 지정할 수 있습니다.")
        if reasoning.get("effort") is not None:
            chat["reasoning_effort"] = reasoning["effort"]

    text = body.get("text")
    if text is not None:
        if not isinstance(text, dict) or set(text) - {"format"}:
            _invalid("text에는 format만 지정할 수 있습니다.")
        fmt = text.get("format", {"type": "text"})
        if not isinstance(fmt, dict):
            _invalid("text.format은 JSON object여야 합니다.")
        chat["response_format"] = (
            {"type": "json_schema", "json_schema": {k: v for k, v in fmt.items() if k != "type"}}
            if fmt.get("type") == "json_schema" else fmt
        )

    tools = body.get("tools", [])
    if not isinstance(tools, list) or any(
        not isinstance(tool, dict) or tool.get("type") != "function" for tool in tools
    ):
        _invalid("function tool만 지원합니다.")
    chat["tools"] = [
        {"type": "function", "function": {k: v for k, v in tool.items() if k != "type"}}
        for tool in tools
    ]
    if "tool_choice" in body:
        choice = body["tool_choice"]
        if isinstance(choice, dict):
            if set(choice) != {"type", "name"} or choice["type"] != "function":
                _invalid("function tool_choice 형식이 올바르지 않습니다.")
            choice = {"type": "function", "function": {"name": choice["name"]}}
        chat["tool_choice"] = choice
    if "parallel_tool_calls" in body:
        chat["parallel_tool_calls"] = body["parallel_tool_calls"]
    return prepare_chat(chat, model=model, effort=effort)


def completed_response(
    body: dict[str, Any], prepared: PreparedChat, result: CodexResult, *, model: str,
    created_at: int,
) -> dict[str, Any]:
    chat = completion(prepared, result.text, model=result.model or model, usage=result.usage)
    message = chat["choices"][0]["message"]
    output = []
    if message["content"] is not None:
        output.append({
            "id": "msg_" + uuid4().hex, "type": "message", "status": "completed",
            "role": "assistant", "content": [
                {"type": "output_text", "text": message["content"], "annotations": []},
            ],
        })
    for call in message.get("tool_calls", []):
        output.append({
            "id": "fc_" + uuid4().hex, "type": "function_call", "status": "completed",
            "call_id": call["id"], **call["function"],
        })
    usage = None
    if result.usage is not None:
        counts = result.usage
        reasoning = counts.get("reasoning_output_tokens", 0)
        cache_write = counts.get("cache_write_tokens", 0)
        if (
            type(reasoning) is not int or not 0 <= reasoning <= counts["output_tokens"]
            or type(cache_write) is not int or not 0 <= cache_write <= counts["input_tokens"]
        ):
            raise GatewayError(
                502, "invalid_model_output", "모델의 token 사용량이 올바르지 않습니다.",
            )
        usage = {
            "input_tokens": counts["input_tokens"], "output_tokens": counts["output_tokens"],
            "total_tokens": chat["usage"]["total_tokens"],
            "input_tokens_details": {"cached_tokens": counts.get("cached_input_tokens", 0),
                                     "cache_write_tokens": cache_write},
            "output_tokens_details": {"reasoning_tokens": reasoning},
        }
    return {
        "id": "resp_" + uuid4().hex, "object": "response", "status": "completed",
        "created_at": created_at, "completed_at": chat["created"], "model": chat["model"],
        "error": None, "incomplete_details": None, "output": output, "usage": usage,
        "instructions": body.get("instructions"), "metadata": body.get("metadata") or {},
        "tools": body.get("tools", []), "tool_choice": body.get("tool_choice", "auto"),
        "parallel_tool_calls": prepared.parallel_tool_calls, "store": False,
        "reasoning": body.get("reasoning"),
        "text": body.get("text") or {"format": {"type": "text"}},
        "previous_response_id": None, "background": False, "truncation": "disabled",
    }


def _events(response: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    initial = {**response, "output": [], "status": "in_progress", "usage": None,
               "completed_at": None}
    yield "response.created", {"response": initial}
    yield "response.in_progress", {"response": initial}
    for index, item in enumerate(response["output"]):
        location = {"output_index": index, "item_id": item["id"]}
        is_message = item["type"] == "message"
        empty: dict[str, Any] = {"content": []} if is_message else {"arguments": ""}
        yield "response.output_item.added", {
            "output_index": index, "item": {**item, **empty, "status": "in_progress"},
        }
        if is_message:
            content = item["content"][0]
            location["content_index"] = 0
            yield "response.content_part.added", {**location, "part": {**content, "text": ""}}
            yield "response.output_text.delta", {
                **location, "delta": content["text"], "logprobs": [],
            }
            yield "response.output_text.done", {**location, "text": content["text"], "logprobs": []}
            yield "response.content_part.done", {**location, "part": content}
        else:
            yield "response.function_call_arguments.delta", {**location, "delta": item["arguments"]}
            yield "response.function_call_arguments.done", {
                **location, "name": item["name"], "arguments": item["arguments"],
            }
        yield "response.output_item.done", {"output_index": index, "item": item}
    yield "response.completed", {"response": response}


def response_events(response: dict[str, Any]) -> Iterator[str]:
    """Replay the completed Codex result using typed Responses SSE events."""
    for index, (kind, payload) in enumerate(_events(response)):
        event = {"type": kind, "sequence_number": index, **payload}
        yield f"event: {kind}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"
