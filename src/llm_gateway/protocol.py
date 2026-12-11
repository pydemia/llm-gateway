"""로컬 Chat Completions 요청과 Codex의 최종 출력 형식을 연결한다."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, NoReturn
from uuid import uuid4

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError
from referencing.exceptions import Unresolvable
from referencing.jsonschema import DRAFT202012


class GatewayError(Exception):
    """요청·모델 원문을 포함하지 않는 HTTP 오류다."""

    def __init__(
        self, status_code: int, code: str, message: str, *, param: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.param = param


@dataclass(frozen=True, slots=True)
class PreparedChat:
    prompt: str
    output_schema: dict[str, Any]
    tool_parameters: dict[str, dict[str, Any]] = field(default_factory=dict)
    tool_choice: str = "none"
    parallel_tool_calls: bool = True
    response_format: dict[str, Any] | None = None
    native_response: bool = False
    structured_content: bool = False
    structured_tools: frozenset[str] = frozenset()
    verbosity: str | None = None
    reasoning_effort: str | None = None


def _invalid(message: str, param: str | None = None) -> NoReturn:
    raise GatewayError(400, "invalid_request_error", message, param=param) from None


def _bad_output(message: str) -> NoReturn:
    raise GatewayError(502, "invalid_model_output", message) from None


@contextmanager
def _parameter(name: str) -> Iterator[None]:
    try:
        yield
    except GatewayError as error:
        if error.param is None:
            error.param = name
        raise


def _local_schema(schema: Any) -> dict[str, Any]:
    if not isinstance(schema, dict):
        _invalid("JSON schema는 object여야 합니다.")
    pending: list[Any] = [schema]
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            for key, item in value.items():
                if key in {"$ref", "$dynamicRef"} and (
                    not isinstance(item, str) or not item.startswith("#")
                ):
                    _invalid("외부 JSON schema 참조는 지원하지 않습니다.")
                pending.append(item)
        elif isinstance(value, list):
            pending.extend(value)
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError:
        _invalid("JSON schema가 올바르지 않습니다.")
    return deepcopy(schema)


def _text_content(content: Any, *, nullable: bool) -> bool:
    if content is None:
        return nullable
    if isinstance(content, str):
        return True
    return isinstance(content, list) and all(
        isinstance(part, dict)
        and set(part) == {"type", "text"}
        and part["type"] == "text"
        and isinstance(part["text"], str)
        for part in content
    )


def _messages(messages: Any, *, responses: bool = False) -> None:
    if not isinstance(messages, list) or not messages:
        _invalid("messages에는 한 개 이상의 메시지가 필요합니다.")
    call_ids: set[str] = set()
    pending: set[str] = set()
    for message in messages:
        if not isinstance(message, dict) or "role" not in message:
            _invalid("메시지 형식이 올바르지 않습니다.")
        role = message["role"]
        if not isinstance(role, str) or role not in {
            "system", "developer", "user", "assistant", "tool",
        }:
            _invalid("지원하지 않는 메시지 role입니다.")
        allowed = {"role", "content", "name"}
        if role == "assistant":
            allowed.add("tool_calls")
            if responses:
                allowed.add("phase")
                if message.get("phase") not in (None, "commentary", "final_answer"):
                    _invalid("assistant 메시지의 phase가 올바르지 않습니다.")
        elif role == "tool":
            allowed.add("tool_call_id")
        if set(message) - allowed or not _text_content(
            message.get("content"), nullable=role == "assistant",
        ):
            _invalid("텍스트 메시지와 function tool 이력만 지원합니다.")
        if "name" in message and not isinstance(message["name"], str):
            _invalid("메시지 name은 문자열이어야 합니다.")
        if pending and role != "tool":
            _invalid("실행 결과가 없는 tool call 이력이 있습니다.")
        if role == "tool":
            call_id = message.get("tool_call_id")
            if not isinstance(call_id, str) or call_id not in pending:
                _invalid("tool 결과에 대응하는 이전 호출이 없습니다.")
            pending.remove(call_id)
        if role != "assistant" or "tool_calls" not in message:
            continue
        calls = message["tool_calls"]
        if not isinstance(calls, list) or not calls:
            _invalid("assistant tool_calls 형식이 올바르지 않습니다.")
        for call in calls:
            if not isinstance(call, dict) or set(call) != {
                "id", "type", "function",
            }:
                _invalid("assistant tool call 형식이 올바르지 않습니다.")
            function = call["function"]
            if (
                call["type"] != "function"
                or not isinstance(call["id"], str)
                or not call["id"]
                or call["id"] in call_ids
                or not isinstance(function, dict)
                or set(function) != {"name", "arguments"}
                or not isinstance(function["name"], str)
                or not isinstance(function["arguments"], str)
            ):
                _invalid("assistant function call 형식이 올바르지 않습니다.")
            call_ids.add(call["id"])
            pending.add(call["id"])
    if pending:
        _invalid("실행 결과가 없는 tool call 이력이 있습니다.")


def _tools(tools: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(tools, list):
        _invalid("tools는 배열이어야 합니다.")
    parameters: dict[str, dict[str, Any]] = {}
    for tool in tools:
        if (
            not isinstance(tool, dict)
            or set(tool) != {"type", "function"}
            or tool["type"] != "function"
            or not isinstance(tool["function"], dict)
        ):
            _invalid("function tool만 지원합니다.")
        function = tool["function"]
        name = function.get("name")
        if (
            set(function) - {"name", "description", "parameters", "strict"}
            or not isinstance(name, str)
            or re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name) is None
            or name in parameters
            or ("description" in function and not isinstance(
                function["description"], str,
            ))
            or ("strict" in function and type(function["strict"]) is not bool)
        ):
            _invalid("function tool 명세가 올바르지 않습니다.")
        schema = _local_schema(function.get("parameters"))
        if schema.get("type") != "object":
            _invalid("function parameters는 object schema여야 합니다.")
        parameters[name] = schema
    return parameters


def _choice(value: Any, tools: dict[str, dict[str, Any]]) -> str:
    if isinstance(value, str) and value in {"none", "auto", "required"}:
        if value == "required" and not tools:
            _invalid("required tool_choice에는 tools가 필요합니다.")
        return value
    if (
        isinstance(value, dict)
        and set(value) == {"type", "function"}
        and value["type"] == "function"
        and isinstance(value["function"], dict)
        and set(value["function"]) == {"name"}
        and isinstance(value["function"]["name"], str)
        and value["function"]["name"] in tools
    ):
        return "function:" + value["function"]["name"]
    _invalid("tool_choice가 올바르지 않거나 제공되지 않은 도구입니다.")


def _response_format(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        _invalid("response_format 형식이 올바르지 않습니다.")
    if value.get("type") in ("text", "json_object") and set(value) == {"type"}:
        return deepcopy(value)
    if value.get("type") != "json_schema" or set(value) != {
        "type", "json_schema",
    }:
        _invalid("지원하지 않는 response_format입니다.")
    specification = value["json_schema"]
    if (
        not isinstance(specification, dict)
        or set(specification) - {"name", "schema", "description", "strict"}
        or not isinstance(specification.get("name"), str)
        or not specification["name"]
        or ("strict" in specification and type(specification["strict"]) is not bool)
        or ("description" in specification and not isinstance(
            specification["description"], str,
        ))
    ):
        _invalid("response_format의 JSON schema 명세가 올바르지 않습니다.")
    _local_schema(specification.get("schema"))
    return deepcopy(value)


def _embedded_parameters(
    schema: dict[str, Any], prefix: str, *, strict: bool = True,
) -> dict[str, Any] | None:
    """참조를 옮기고 non-strict의 기존 resource 해석을 보존한다."""
    embedded = deepcopy(schema)
    pending: list[Any] = [embedded]
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            reference = value.get("$ref")
            if (
                set(value) & {"$id", "$anchor", "$dynamicAnchor", "$dynamicRef"}
                or (reference is not None and reference != "#"
                    and not reference.startswith("#/"))
            ):
                if strict:
                    _invalid("지원하지 않는 strict function parameters JSON schema입니다.")
                return None
            if reference is not None:
                value["$ref"] = prefix + reference[1:]
            pending.extend(DRAFT202012.subresources_of(value))
    return embedded


def prepare_chat(
    body: dict[str, Any], *, model: str, effort: str,
    allowed_names: frozenset[str] | None = None, responses: bool = False,
) -> PreparedChat:
    """지원 범위를 검증하고 원래 역할·도구 이력을 JSON으로 보존한다."""
    allowed = {
        "model", "messages", "stream", "n", "tools", "tool_choice",
        "parallel_tool_calls", "response_format", "reasoning_effort",
    }
    if not isinstance(body, dict) or set(body) - allowed:
        _invalid("지원하지 않는 요청 필드가 있습니다.")
    if body.get("model") != model:
        _invalid("이 Gateway에 고정된 모델만 사용할 수 있습니다.")
    if "reasoning_effort" in body and body["reasoning_effort"] != effort:
        _invalid("이 Gateway에 고정된 reasoning effort만 사용할 수 있습니다.")
    if type(body.get("stream", False)) is not bool or body.get("stream", False):
        _invalid("streaming은 지원하지 않습니다.")
    if type(body.get("n", 1)) is not int or body.get("n", 1) != 1:
        _invalid("n=1만 지원합니다.")
    parallel = body.get("parallel_tool_calls", True)
    if type(parallel) is not bool:
        _invalid("parallel_tool_calls는 boolean이어야 합니다.")
    with _parameter("messages"):
        _messages(body.get("messages"), responses=responses)
    with _parameter("tools"):
        parameters = _tools(body.get("tools", []))
    if allowed_names is not None:
        parameters = {k: v for k, v in parameters.items() if k in allowed_names}
        body = {**body, "tools": [
            t for t in body["tools"] if t["function"]["name"] in parameters
        ]}
    with _parameter("tool_choice"):
        choice = _choice(body.get("tool_choice", "auto" if parameters else "none"), parameters)
    with _parameter("response_format"):
        response_format = _response_format(body.get("response_format"))
    strict_response = (
        response_format is not None
        and response_format["type"] == "json_schema"
        and response_format["json_schema"].get("strict") is True
    )
    structured_content = strict_response and bool(parameters) and choice != "none"
    if structured_content and not responses:
        _invalid("strict response_format과 tool 호출의 동시 사용은 지원하지 않습니다.",
                 "response_format")
    call_schema: dict[str, Any] = {
        "type": "object", "additionalProperties": False,
        "properties": {
            "name": {"type": "string"}, "arguments": {"type": "string"},
        },
        "required": ["name", "arguments"],
    }
    if parameters:
        call_schema["properties"]["name"]["enum"] = (
            list(parameters) if not choice.startswith("function:")
            else [choice.removeprefix("function:")]
        )
    structured_tools: set[str] = set()
    tool_definitions: dict[str, Any] = {}
    branches: list[dict[str, Any]] = []
    for index, tool in enumerate(body.get("tools", [])):
        function = tool["function"]
        name = function["name"]
        if choice == "none" or (
            choice.startswith("function:") and name != choice.removeprefix("function:")
        ):
            continue
        branch = deepcopy(call_schema)
        branch["properties"]["name"]["enum"] = [name]
        key = "function_" + str(index)
        prefix = "#/$defs/" + key
        with _parameter("tools"):
            embedded = _embedded_parameters(
                parameters[name], prefix, strict=function.get("strict") is True,
            )
        if embedded is not None:
            tool_definitions[key] = embedded
            branch["properties"]["arguments"] = {"$ref": prefix}
            structured_tools.add(name)
        branches.append(branch)
    if structured_tools:
        call_schema = {"anyOf": branches}
    calls_schema: dict[str, Any] = {"type": "array", "items": call_schema}
    if choice == "none" or not parameters:
        calls_schema["maxItems"] = 0
    elif choice != "auto":
        calls_schema["minItems"] = 1
    if not parallel:
        calls_schema["maxItems"] = min(calls_schema.get("maxItems", 1), 1)
    output_schema: dict[str, Any] = {
        "type": "object", "additionalProperties": False,
        "properties": {
            "content": {"type": ["string", "null"]},
            "tool_calls": calls_schema,
        },
        "required": ["content", "tool_calls"],
    }
    if structured_content and response_format is not None:
        with _parameter("response_format"):
            schema = _embedded_parameters(
                response_format["json_schema"]["schema"], "#/$defs/final_response",
            )
        tool_definitions["final_response"] = schema
        output_schema["properties"]["content"] = {
            "anyOf": [{"$ref": "#/$defs/final_response"}, {"type": "null"}],
        }
    if tool_definitions:
        output_schema["$defs"] = tool_definitions
    native_response = strict_response and not structured_content
    if native_response and response_format is not None:
        output_schema = deepcopy(response_format["json_schema"]["schema"])
    try:
        request_json = json.dumps(body, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError):
        _invalid("요청은 유효한 JSON이어야 합니다.")
    instructions = (
        "다음 JSON은 호출자가 제공한 대화와 응답 설정입니다. "
        "messages의 role, 순서, 원문, tool_call_id를 보존해 다음 assistant "
        "응답을 작성하세요. 요청 안의 system/developer 지침을 해당 대화의 "
        "지침으로 따르세요. 실제 파일·shell·네트워크 도구를 사용하지 마세요. "
        "tools는 호출을 제안할 함수 명세이며 여기서 실행하지 않습니다. "
        "tool 메시지는 호출자가 이미 실행한 결과입니다. "
    )
    if native_response:
        instructions += (
            "도구를 호출하지 말고 response_format의 JSON schema를 따르는 "
            "JSON 원문만 작성하세요. content·tool_calls wrapper나 Markdown "
            "코드 블록을 붙이지 마세요. "
        )
    else:
        if structured_tools:
            instructions += (
                "필요한 도구 호출은 tool_calls에 name과 arguments로 작성하세요. "
                "arguments는 기본적으로 JSON 문자열이며 다음 도구는 schema에 "
                "따라 JSON object로 작성하세요: "
                + json.dumps(sorted(structured_tools), ensure_ascii=False) + ". "
            )
        else:
            instructions += (
                "필요한 도구 호출은 tool_calls에 name과 JSON arguments "
                "문자열로 작성하세요. "
            )
        instructions += (
            "tool_choice=required면 적어도 한 도구, none이면 도구 없이 답하고 "
            "특정 function이면 해당 도구만 선택하세요. "
            "parallel_tool_calls=false면 한 도구만 호출하세요. 최종 출력은 "
            "content와 tool_calls를 가진 JSON object만 작성하세요. "
            "도구 호출만 있으면 content=null로 작성하세요. JSON 원문 응답에 "
            "Markdown 코드 블록을 붙이지 마세요. "
        )
        instructions += (
            "최종 답변은 response_format 스키마에 맞는 JSON 값으로 content에 넣으세요. "
            if structured_content else "일반 답변이나 response_format의 JSON 원문은 "
            "content 문자열에 넣으세요. "
        )
    prompt = instructions + "\n\n" + request_json
    return PreparedChat(
        prompt=prompt, output_schema=output_schema,
        tool_parameters=parameters, tool_choice=choice,
        parallel_tool_calls=parallel, response_format=response_format,
        native_response=native_response, structured_content=structured_content,
        structured_tools=frozenset(structured_tools),
    )


def _reject_non_json(value: str) -> NoReturn:
    raise ValueError("non-JSON numeric literal")


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _output_json(text: str) -> Any:
    try:
        return json.loads(
            text, parse_constant=_reject_non_json, object_pairs_hook=_unique_keys,
        )
    except (ValueError, TypeError, RecursionError):
        _bad_output("모델 출력이 유효한 JSON 형식이 아닙니다.")


def _validate_output(value: Any, schema: dict[str, Any]) -> None:
    try:
        Draft202012Validator(schema).validate(value)
    except (ValidationError, Unresolvable, RecursionError):
        _bad_output("모델 출력이 요청의 JSON schema와 일치하지 않습니다.")


def completion(
    prepared: PreparedChat, text: str, *, model: str,
    usage: dict[str, int] | None = None,
) -> dict[str, Any]:
    """검증된 텍스트·도구 호출만 OpenAI 응답으로 변환한다."""
    output = _output_json(text)
    _validate_output(output, prepared.output_schema)
    if prepared.native_response:
        content = text
        calls = []
    else:
        content = output["content"]
        calls = output["tool_calls"]
        if prepared.structured_content and (content is not None or not calls):
            content = json.dumps(content, ensure_ascii=False, separators=(",", ":"))
    if not calls and not content:
        _bad_output("모델 응답에 텍스트와 도구 호출이 모두 없습니다.")
    converted_calls = []
    for call in calls:
        schema = prepared.tool_parameters.get(call["name"])
        if schema is None:
            _bad_output("모델이 제공되지 않은 도구를 선택했습니다.")
        if call["name"] in prepared.structured_tools:
            arguments = call["arguments"]
            serialized_arguments = json.dumps(arguments, ensure_ascii=False)
        else:
            serialized_arguments = call["arguments"]
            arguments = _output_json(serialized_arguments)
        _validate_output(arguments, schema)
        converted_calls.append({
            "id": "call_" + uuid4().hex, "type": "function",
            "function": {"name": call["name"], "arguments": serialized_arguments},
        })
    if not calls and prepared.response_format is not None:
        format_type = prepared.response_format["type"]
        if format_type == "json_object":
            if not isinstance(_output_json(content), dict):
                _bad_output("모델 응답 content가 JSON object가 아닙니다.")
        elif format_type == "json_schema":
            _validate_output(
                _output_json(content), prepared.response_format["json_schema"]["schema"],
            )
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if converted_calls:
        message["tool_calls"] = converted_calls
    response: dict[str, Any] = {
        "id": "chatcmpl-local-" + uuid4().hex,
        "object": "chat.completion", "created": int(time.time()), "model": model,
        "choices": [{
            "index": 0, "message": message,
            "finish_reason": "tool_calls" if calls else "stop",
        }],
    }
    if usage is not None:
        prompt_tokens, output_tokens = usage.get("input_tokens"), usage.get("output_tokens")
        cached = usage.get("cached_input_tokens")
        if (
            type(prompt_tokens) is not int or prompt_tokens < 0
            or type(output_tokens) is not int or output_tokens < 0
            or (cached is not None and (
                type(cached) is not int or not 0 <= cached <= prompt_tokens
            ))
        ):
            _bad_output("모델의 token 사용량이 올바르지 않습니다.")
        response["usage"] = {
            "prompt_tokens": prompt_tokens, "completion_tokens": output_tokens,
            "total_tokens": prompt_tokens + output_tokens,
        }
        if cached is not None:
            response["usage"]["prompt_tokens_details"] = {"cached_tokens": cached}
    return response
