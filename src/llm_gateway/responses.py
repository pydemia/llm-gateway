"""Translate OpenAI Responses text and function calls to the Codex generation protocol."""

from __future__ import annotations

import json
import re
import secrets
from collections.abc import Iterator
from dataclasses import replace
from typing import Any, NoReturn
from uuid import uuid4

from llm_gateway.protocol import GatewayError, PreparedChat, completion, prepare_chat
from llm_gateway.runner import CodexResult

_REASONING_EFFORTS = ("low", "medium", "high", "xhigh", "max")


def _invalid(message: str, param: str = "input", code: str = "invalid_value") -> NoReturn:
    raise GatewayError(400, code, message, param=param)


def _message_content(content: Any, *, assistant: bool = False) -> str | list[dict[str, str]]:
    if isinstance(content, str):
        return content
    if not isinstance(content, list) or not content:
        _invalid("input 메시지에는 텍스트가 필요합니다.")
    parts = []
    for part in content:
        if not isinstance(part, dict) or not isinstance(part.get("text"), str):
            _invalid("텍스트 input만 지원합니다.")
        if assistant and part.get("type") == "output_text":
            part = {k: v for k, v in part.items() if k != "parsed"}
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
            if (set(item) - {"type", "id", "status", "role", "content", "phase"}
                    or role not in ("system", "developer", "user", "assistant")):
                _invalid("input 메시지 형식이 올바르지 않습니다.")
            content = _message_content(item.get("content"), assistant=role == "assistant")
            messages.append({"role": role, "content": content})
            if "phase" in item:
                messages[-1]["phase"] = item["phase"]
        elif kind == "function_call":
            item.pop("parsed_arguments", None)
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
        "previous_response_id", "conversation", "include", "truncation", "stream_options",
        "max_tool_calls", "top_logprobs",
    }
    # Optional nullable settings have the same meaning as an omitted override.
    nullable = {
        "instructions", "stream", "reasoning", "parallel_tool_calls", "metadata", "store",
        "background", "previous_response_id", "conversation", "include", "truncation",
        "stream_options", "max_output_tokens", "max_tool_calls", "top_logprobs", "temperature",
        "top_p", "prompt", "prompt_cache_key", "prompt_cache_retention", "prompt_cache_options",
        "safety_identifier", "service_tier", "access_programs", "context_management", "moderation",
    }
    body = {k: v for k, v in body.items() if v is not None or k not in nullable}
    unsupported = sorted(set(body) - allowed)
    if unsupported:
        _invalid("이 모델에서 지원하지 않는 요청 필드입니다.", unsupported[0],
                 "unsupported_parameter")
    if not body.get("model"):
        _invalid("model을 지정해 주세요.", "model", "missing_required_parameter")
    if body["model"] != model:
        raise GatewayError(404, "model_not_found", "요청한 모델을 사용할 수 없습니다.",
                           param="model")
    if type(body.get("stream", False)) is not bool:
        _invalid("stream은 boolean이어야 합니다.", "stream")
    stream_options = body.get("stream_options", {})
    if "stream_options" in body and (
        not body.get("stream") or not isinstance(stream_options, dict)
        or set(stream_options) - {"include_obfuscation"}
        or type(stream_options.get("include_obfuscation", True)) is not bool
    ):
        _invalid("stream_options에는 스트리밍 시 include_obfuscation을 지정할 수 있습니다.",
                 "stream_options")
    # Lifecycle and conversation history are resolved by the HTTP handler.
    if body.get("previous_response_id") is not None or body.get("conversation") is not None:
        param = "conversation" if body.get("conversation") is not None else "previous_response_id"
        _invalid("대화 참조를 해석할 수 없습니다.", param, "unsupported_parameter")
    if body.get("include") not in (None, []):
        _invalid("추가 출력 필드는 제공할 수 없습니다.", "include", "unsupported_value")
    if body.get("truncation") not in (None, "disabled"):
        _invalid("자동 truncation은 지원하지 않습니다.", "truncation", "unsupported_value")
    if "top_logprobs" in body and (
        type(body["top_logprobs"]) is not int or body["top_logprobs"] != 0
    ):
        _invalid("토큰 로그 확률은 지원하지 않습니다.", "top_logprobs", "unsupported_value")
    # This limit applies only to hosted built-in tools. All accepted tools are client functions.
    if "max_tool_calls" in body and (
        type(body["max_tool_calls"]) is not int or body["max_tool_calls"] < 1
    ):
        _invalid("max_tool_calls는 양의 정수여야 합니다.", "max_tool_calls")
    if type(body.get("parallel_tool_calls", True)) is not bool:
        _invalid("parallel_tool_calls는 boolean이어야 합니다.", "parallel_tool_calls")
    metadata = body.get("metadata")
    if metadata is not None and (
        not isinstance(metadata, dict) or len(metadata) > 16 or any(
            len(k) > 64 or not isinstance(v, str) or len(v) > 512 for k, v in metadata.items()
        )
    ):
        _invalid("metadata 형식이 올바르지 않습니다.", "metadata")

    instructions = body.get("instructions")
    if instructions is not None and not isinstance(instructions, str):
        _invalid("instructions는 문자열이어야 합니다.", "instructions")
    if "input" not in body and not instructions:
        _invalid("input 또는 instructions가 필요합니다.", "input", "missing_required_parameter")
    messages = [] if instructions and (
        "input" not in body or body["input"] == []
    ) else _input_messages(body.get("input"))
    if instructions is not None:
        messages.insert(0, {"role": "developer", "content": instructions})
    chat: dict[str, Any] = {"model": body.get("model"), "messages": messages}
    reasoning = body.get("reasoning")
    if reasoning is not None:
        if not isinstance(reasoning, dict):
            _invalid("reasoning은 JSON object여야 합니다.", "reasoning")
        extra = sorted(k for k, v in reasoning.items() if k != "effort" and v is not None)
        if extra:
            _invalid("지원하지 않는 reasoning 설정입니다.", "reasoning." + extra[0],
                     "unsupported_parameter")
        if reasoning.get("effort") is not None and reasoning["effort"] not in _REASONING_EFFORTS:
            _invalid("이 모델에서 지원하지 않는 reasoning effort입니다.", "reasoning.effort",
                     "unsupported_value")

    text = body.get("text")
    if text is not None:
        if not isinstance(text, dict) or set(text) - {"format", "verbosity"}:
            _invalid("text에는 format과 verbosity를 지정할 수 있습니다.", "text")
        if text.get("verbosity") not in (None, "low", "medium", "high"):
            _invalid("verbosity가 올바르지 않습니다.", "text.verbosity")
        fmt = text.get("format", {"type": "text"})
        if not isinstance(fmt, dict):
            _invalid("text.format은 JSON object여야 합니다.", "text.format")
        if fmt.get("type") == "json_schema":
            if (
                not isinstance(fmt.get("name"), str)
                or re.fullmatch(r"[A-Za-z0-9_-]{1,64}", fmt["name"]) is None
            ):
                _invalid("JSON schema의 name이 올바르지 않습니다.", "text.format.name")
            spec = {k: v for k, v in fmt.items() if k != "type"}
            if spec.get("strict") is None:
                spec.pop("strict", None)
            chat["response_format"] = {"type": "json_schema", "json_schema": spec}
        else:
            chat["response_format"] = fmt

    tools = body.get("tools", [])
    if not isinstance(tools, list) or any(
        not isinstance(tool, dict) or tool.get("type") != "function" for tool in tools
    ):
        _invalid("function tool만 지원합니다.", "tools", "unsupported_value")
    functions: list[dict[str, Any]] = []
    for tool in tools:
        function = {k: v for k, v in tool.items() if k != "type" and v is not None}
        function.setdefault("parameters", {"type": "object", "properties": {},
                                          "additionalProperties": False})
        functions.append({"type": "function", "function": function})
    chat["tools"] = functions
    allowed_names: frozenset[str] | None = None
    if "tool_choice" in body:
        choice = body["tool_choice"]
        if isinstance(choice, dict):
            if choice.get("type") == "allowed_tools":
                options = choice.get("tools")
                if (set(choice) != {"type", "mode", "tools"}
                        or choice.get("mode") not in ("auto", "required")
                        or not isinstance(options, list) or not options or any(
                            not isinstance(t, dict) or set(t) != {"type", "name"}
                            or t["type"] != "function" or not isinstance(t["name"], str)
                            for t in options)):
                    _invalid("allowed_tools 형식이 올바르지 않습니다.", "tool_choice")
                names = {t["name"] for t in options}
                available = [t["function"].get("name") for t in functions]
                if len(names) != len(options) or any(name not in available for name in names):
                    _invalid("allowed_tools에서 제공된 함수를 선택하세요.", "tool_choice.tools")
                # Keep all definitions for schema validation while limiting generation.
                allowed_names = frozenset(names)
                choice = choice["mode"]
            elif set(choice) == {"type", "name"} and choice["type"] == "function":
                choice = {"type": "function", "function": {"name": choice["name"]}}
            else:
                _invalid("function tool_choice 형식이 올바르지 않습니다.", "tool_choice")
        chat["tool_choice"] = choice
    if "parallel_tool_calls" in body:
        chat["parallel_tool_calls"] = body["parallel_tool_calls"]
    try:
        prepared = prepare_chat(chat, model=model, effort=effort, allowed_names=allowed_names,
                                responses=True)
    except GatewayError as error:
        aliases = {"messages": "input", "response_format": "text.format"}
        error.param = aliases.get(error.param or "", error.param)
        raise
    return replace(prepared, verbosity=(text or {}).get("verbosity"),
                   reasoning_effort=(reasoning or {}).get("effort") or effort)


def response_snapshot(
    body: dict[str, Any], prepared: PreparedChat, *, model: str, created_at: int,
    response_id: str, status: str,
) -> dict[str, Any]:
    text_config = {"format": {"type": "text"}, **(body.get("text") or {})}
    return {
        "id": response_id, "object": "response", "created_at": created_at, "model": model,
        "status": status, "completed_at": None, "error": None, "incomplete_details": None,
        "output": [], "usage": None, "instructions": body.get("instructions"),
        "metadata": body.get("metadata") or {}, "tools": body.get("tools", []),
        "tool_choice": body.get("tool_choice", "auto"),
        "parallel_tool_calls": prepared.parallel_tool_calls,
        "store": body.get("store") is not False,
        "reasoning": ({"effort": prepared.reasoning_effort}
                      if prepared.reasoning_effort in _REASONING_EFFORTS else None),
        "text": text_config, "previous_response_id": body.get("previous_response_id"),
        "background": body.get("background") is True, "truncation": "disabled",
        "temperature": None, "top_p": None, "top_logprobs": body.get("top_logprobs") or 0,
        "max_output_tokens": None, "max_tool_calls": body.get("max_tool_calls"),
        "service_tier": None,
    }


def completed_response(
    body: dict[str, Any], prepared: PreparedChat, result: CodexResult, *, model: str,
    created_at: int, response_id: str | None = None,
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
        limits = {"reasoning_output_tokens": counts["output_tokens"],
                  "cached_input_tokens": counts["input_tokens"],
                  "cache_write_tokens": counts["input_tokens"]}
        for key, limit in limits.items():
            if key in counts and (type(counts[key]) is not int or not 0 <= counts[key] <= limit):
                raise GatewayError(
                    502, "invalid_model_output", "모델의 token 사용량이 올바르지 않습니다.",
                )
        # The public SDK requires every detail when usage is present. Some Codex CLI versions
        # omit cache writes or reasoning counts. Unknown counts must not be reported as zero.
        if limits.keys() <= counts.keys():
            usage = {
                "input_tokens": counts["input_tokens"], "output_tokens": counts["output_tokens"],
                "total_tokens": chat["usage"]["total_tokens"],
                "input_tokens_details": {"cached_tokens": counts["cached_input_tokens"],
                                         "cache_write_tokens": counts["cache_write_tokens"]},
                "output_tokens_details": {"reasoning_tokens": counts["reasoning_output_tokens"]},
            }
    snapshot = response_snapshot(body, prepared, model=chat["model"], created_at=created_at,
                                 response_id=response_id or "resp_" + uuid4().hex,
                                 status="completed")
    return {**snapshot, "output": output, "usage": usage, "completed_at": chat["created"]}


def _output_events(response: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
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
            for offset in range(0, len(content["text"]), 128):
                yield "response.output_text.delta", {
                    **location, "delta": content["text"][offset:offset + 128], "logprobs": [],
                }
            yield "response.output_text.done", {**location, "text": content["text"], "logprobs": []}
            yield "response.content_part.done", {**location, "part": content}
        else:
            for offset in range(0, len(item["arguments"]), 128):
                yield "response.function_call_arguments.delta", {
                    **location, "delta": item["arguments"][offset:offset + 128],
                }
            yield "response.function_call_arguments.done", {
                **location, "name": item["name"], "arguments": item["arguments"],
            }
        yield "response.output_item.done", {"output_index": index, "item": item}
    yield "response.completed", {"response": response}


def _frame(kind: str, index: int, payload: dict[str, Any], *, obfuscate: bool = False) -> str:
    event = {"type": kind, "sequence_number": index, **payload}
    if obfuscate and kind.endswith(".delta"):
        event["obfuscation"] = ""
        size = len(json.dumps(event, ensure_ascii=False).encode())
        padding = 32 + (-size - 32) % 128
        event["obfuscation"] = secrets.token_urlsafe(padding)[:padding]
    return f"event: {kind}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"


def start_response_events(snapshot: dict[str, Any]) -> Iterator[str]:
    initial = {**snapshot, "output": [], "status": "in_progress", "usage": None,
               "completed_at": None, "error": None}
    for index, kind in enumerate(("response.created", "response.in_progress")):
        yield _frame(kind, index, {"response": initial})


def failed_response_event(
    snapshot: dict[str, Any], *, sequence_number: int, message: str, code: str = "server_error",
) -> str:
    failed = {**snapshot, "status": "failed", "error": {"code": code, "message": message}}
    return _frame("response.failed", sequence_number, {"response": failed})


def response_events(
    response: dict[str, Any], *, starting_after: int = -1, include_obfuscation: bool = True,
) -> Iterator[str]:
    """Encode a completed response, continuing after an optional SSE sequence number."""
    if starting_after < 1:
        for index, frame in enumerate(start_response_events(response)):
            if index > starting_after:
                yield frame
    for index, (kind, payload) in enumerate(_output_events(response), start=2):
        if index > starting_after:
            yield _frame(kind, index, payload, obfuscate=include_obfuscation)
