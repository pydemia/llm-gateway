"""실제 모델 없이 로컬 Gateway의 메시지·도구 호출 전달 규칙을 검사한다."""

from __future__ import annotations

import json
from copy import deepcopy
from typing import Any, Literal

import httpx
import pytest
from jsonschema import Draft202012Validator
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain_core.tools import tool as langchain_tool
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from llm_gateway.protocol import (
    GatewayError,
    completion,
    prepare_chat,
)

MODEL = "gpt-6.1-sol"
EFFORT = "ultra"


def request(**overrides):
    return {
        "model": MODEL,
        "messages": [{"role": "user", "content": "고객 명단을 알려 주세요."}],
        **overrides,
    }


def tool(name="lookup_values"):
    return {
        "type": "function",
        "function": {
            "name": name, "description": "저장된 값을 확인합니다.",
            "parameters": {
                "type": "object", "additionalProperties": False,
                "properties": {"phrase": {"type": "string"}},
                "required": ["phrase"],
            },
        },
    }


def prepared(**overrides):
    return prepare_chat(request(**overrides), model=MODEL, effort=EFFORT)


def result(content=None, calls=()):
    return json.dumps({"content": content, "tool_calls": list(calls)}, ensure_ascii=False)


def test_plain_json_response_keeps_the_original_content_and_real_usage():
    content = '{"entry_ids":[],"reason":"정의 없음"}'
    answer = completion(
        prepared(), result(content), model=MODEL,
        usage={"input_tokens": 41, "cached_input_tokens": 12, "output_tokens": 9},
    )
    assert answer["model"] == MODEL
    assert answer["object"] == "chat.completion"
    assert answer["choices"] == [{
        "index": 0,
        "message": {"role": "assistant", "content": content},
        "finish_reason": "stop",
    }]
    assert answer["usage"] == {
        "prompt_tokens": 41, "completion_tokens": 9, "total_tokens": 50,
        "prompt_tokens_details": {"cached_tokens": 12},
    }


def test_usage_is_not_fabricated_when_codex_did_not_report_it():
    answer = completion(prepared(), result("응답"), model=MODEL)
    assert "usage" not in answer


def test_tool_history_roles_ids_and_original_schema_are_preserved():
    messages = [
        {"role": "system", "content": "명시된 규칙만 따릅니다."},
        {"role": "developer", "content": "최소한의 계획을 만듭니다."},
        {"role": "user", "content": [{"type": "text", "text": "재무 임원"}]},
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": "call_existing", "type": "function",
            "function": {"name": "lookup_values", "arguments": '{"phrase":"재무"}'},
        }]},
        {"role": "tool", "tool_call_id": "call_existing", "content": '["재무"]'},
    ]
    body = request(messages=messages, tools=[tool()], tool_choice="required")
    original = deepcopy(body)
    chat = prepare_chat(body, model=MODEL, effort=EFFORT)
    supplied = json.loads(chat.prompt.split("\n\n", 1)[1])
    assert supplied == original
    assert body == original
    assert supplied["messages"][-1]["tool_call_id"] == "call_existing"
    Draft202012Validator.check_schema(chat.output_schema)


def test_tool_calls_are_returned_to_the_host_with_json_string_arguments():
    arguments = '{"phrase": "재무"}'
    chat = prepared(tools=[tool()], tool_choice="required")
    answer = completion(chat, result(calls=[{
        "name": "lookup_values", "arguments": json.loads(arguments),
    }]), model=MODEL)
    choice = answer["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    call = choice["message"]["tool_calls"][0]
    assert call["id"].startswith("call_")
    assert call["type"] == "function"
    assert call["function"] == {"name": "lookup_values", "arguments": arguments}


def test_query_plan_output_tool_preserves_the_open_decision_schema():
    specification = tool("QueryPlanDecision")
    specification["function"]["parameters"] = {
        "type": "object", "additionalProperties": False,
        "properties": {"decision": {"type": "object", "additionalProperties": True}},
        "required": ["decision"],
    }
    arguments = {"decision": {
        "kind": "unsupported", "reason": "허용된 테이블이 없습니다.",
    }}
    answer = completion(prepared(tools=[specification], tool_choice="required"), result(
        calls=[{"name": "QueryPlanDecision", "arguments": arguments}],
    ), model=MODEL)
    assert json.loads(answer["choices"][0]["message"]["tool_calls"][0]["function"][
        "arguments"
    ]) == arguments


@pytest.mark.parametrize("options", [
    {"model": "different-model"}, {"reasoning_effort": "high"},
    {"stream": True}, {"stream": None}, {"n": 2}, {"n": True},
    {"temperature": 0}, {"max_tokens": 200}, {"unknown-private-value": "private"},
    {"parallel_tool_calls": None}, {"tool_choice": "required"},
    {"tool_choice": "any"}, {"tools": None}, {"messages": []},
    {"messages": [{"role": [], "content": "private"}]},
    {"messages": [{"role": "user", "content": [{
        "type": "image_url", "image_url": {"url": "https://private.example/a"},
    }]}]},
    {"messages": [{"role": "user", "content": "private", "extra": True}]},
    {"response_format": {"type": []}},
    {"response_format": {"type": "json_schema", "json_schema": {"name": "x"}}},
])
def test_unsupported_requests_fail_before_model_execution_without_exposing_input(options):
    with pytest.raises(GatewayError) as captured:
        prepared(**options)
    assert captured.value.status_code == 400
    assert captured.value.code == "invalid_request_error"
    assert "private" not in str(captured.value)


@pytest.mark.parametrize("messages", [
    [{"role": "tool", "tool_call_id": "unknown", "content": "private"}],
    [{"role": "assistant", "content": None, "tool_calls": [{
        "id": "pending", "type": "function",
        "function": {"name": "lookup_values", "arguments": "{}"},
    }]}],
    [{"role": "assistant", "content": None, "tool_calls": [{
        "id": "pending", "type": "function",
        "function": {"name": "lookup_values", "arguments": "{}"},
    }]}, {"role": "user", "content": "private"}],
])
def test_tool_results_must_match_the_original_pending_call(messages):
    with pytest.raises(GatewayError) as captured:
        prepared(messages=messages)
    assert captured.value.status_code == 400


@pytest.mark.parametrize("text", [
    "private model reply", '```json\n{"content":"private","tool_calls":[]}\n```',
    '{"content":"private","content":"duplicate","tool_calls":[]}',
    '{"content": NaN,"tool_calls":[]}',
    '{"content":"private","tool_calls":[],"extra":true}',
    '{"content":null,"tool_calls":[]}', '{"content":"private"}',
])
def test_malformed_model_outputs_are_not_retried_or_exposed(text):
    with pytest.raises(GatewayError) as captured:
        completion(prepared(), text, model=MODEL)
    assert captured.value.status_code == 502
    assert captured.value.code == "invalid_model_output"
    assert "private" not in str(captured.value)
    assert captured.value.__cause__ is None


@pytest.mark.parametrize("arguments", [
    "private", "[]", "{}", [], {}, {"phrase": 12}, {"phrase": "a", "extra": 1},
    '{"phrase":"private","phrase":"duplicate"}',
])
def test_function_arguments_must_pass_the_original_tool_schema(arguments):
    with pytest.raises(GatewayError) as captured:
        completion(prepared(tools=[tool()]), result(calls=[{
            "name": "lookup_values", "arguments": arguments,
        }]), model=MODEL)
    assert captured.value.status_code == 502
    assert "private" not in str(captured.value)


@pytest.mark.parametrize("choice,calls", [
    ("none", [{"name": "lookup_values", "arguments": {"phrase": "a"}}]),
    ("required", []),
    ({"type": "function", "function": {"name": "lookup_values"}}, [
        {"name": "QueryPlanDecision", "arguments": {"phrase": "a"}},
    ]),
])
def test_model_must_respect_tool_choice(choice, calls):
    with pytest.raises(GatewayError) as captured:
        completion(prepared(
            tools=[tool(), tool("QueryPlanDecision")], tool_choice=choice,
        ), result("private", calls), model=MODEL)
    assert captured.value.status_code == 502


def test_forced_function_can_have_the_same_name_as_a_choice_keyword():
    chat = prepared(
        tools=[tool("none"), tool()],
        tool_choice={"type": "function", "function": {"name": "none"}},
    )
    answer = completion(chat, result(calls=[{
        "name": "none", "arguments": {"phrase": "a"},
    }]), model=MODEL)
    assert answer["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "none"


def test_parallel_false_rejects_multiple_calls():
    with pytest.raises(GatewayError) as captured:
        completion(prepared(tools=[tool()], parallel_tool_calls=False), result(calls=[
            {"name": "lookup_values", "arguments": {"phrase": "a"}},
            {"name": "lookup_values", "arguments": {"phrase": "b"}},
        ]), model=MODEL)
    assert captured.value.status_code == 502


def test_auto_allows_a_text_response_and_multiple_tool_calls_have_distinct_ids():
    chat = prepared(tools=[tool()], tool_choice="auto")
    assert completion(chat, result("응답"), model=MODEL)["choices"][0]["finish_reason"] == "stop"
    answer = completion(chat, result(calls=[
        {"name": "lookup_values", "arguments": {"phrase": "a"}},
        {"name": "lookup_values", "arguments": {"phrase": "b"}},
    ]), model=MODEL)
    ids = [call["id"] for call in answer["choices"][0]["message"]["tool_calls"]]
    assert len(set(ids)) == 2


def test_response_json_schema_is_enforced_on_content():
    chat = prepared(response_format={"type": "json_schema", "json_schema": {
        "name": "Answer", "strict": True,
        "schema": {
            "type": "object", "properties": {"value": {"type": "integer"}},
            "required": ["value"], "additionalProperties": False,
        },
    }})
    answer = completion(chat, '{"value": 7}', model=MODEL)
    assert answer["choices"][0]["message"]["content"] == '{"value": 7}'
    with pytest.raises(GatewayError) as captured:
        completion(chat, '{"value":"private"}', model=MODEL)
    assert captured.value.status_code == 502


def test_json_object_response_format_rejects_arrays():
    chat = prepared(response_format={"type": "json_object"})
    with pytest.raises(GatewayError):
        completion(chat, result("[]"), model=MODEL)


def test_local_schema_refs_work_but_external_refs_are_not_loaded():
    specification = tool()
    schema = specification["function"]["parameters"]
    schema["$defs"] = {"phrase": {"type": "string"}}
    schema["properties"]["phrase"] = {"$ref": "#/$defs/phrase"}
    answer = completion(prepared(tools=[specification]), result(calls=[{
        "name": "lookup_values", "arguments": {"phrase": "a"},
    }]), model=MODEL)
    assert answer["choices"][0]["finish_reason"] == "tool_calls"
    schema["properties"]["phrase"] = {"$ref": "https://private.example/schema"}
    with pytest.raises(GatewayError) as captured:
        prepared(tools=[specification])
    assert captured.value.status_code == 400
    assert "private" not in str(captured.value)


@pytest.mark.parametrize("usage", [
    {"input_tokens": 1}, {"input_tokens": -1, "output_tokens": 2},
    {"input_tokens": 2, "output_tokens": True},
    {"input_tokens": 2, "output_tokens": 1, "cached_input_tokens": 3},
])
def test_invalid_usage_is_not_reported_as_success(usage):
    with pytest.raises(GatewayError) as captured:
        completion(prepared(), result("응답"), model=MODEL, usage=usage)
    assert captured.value.status_code == 502


@pytest.mark.asyncio
async def test_real_langchain_agent_can_use_lookup_and_structured_output():
    class QueryPlanDecision(BaseModel):
        decision: dict[str, Any]

    lookups: list[str] = []
    wire: list[dict[str, Any]] = []

    @langchain_tool(description="주어진 명칭이 실제 저장된 값인지 확인합니다.")
    async def lookup_values(phrase: str) -> dict[str, Any]:
        lookups.append(phrase)
        return {"values": [phrase]}

    def transport(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        wire.append(body)
        assert request.url.path == "/v1/chat/completions"
        chat = prepare_chat(body, model=MODEL, effort=EFFORT)
        if any(message["role"] == "tool" for message in body["messages"]):
            output = result(calls=[{
                "name": "QueryPlanDecision",
                "arguments": {"decision": {"kind": "unsupported", "reason": "범위 밖"}},
            }])
        else:
            output = result(calls=[{
                "name": "lookup_values", "arguments": {"phrase": "재무"},
            }])
        return httpx.Response(200, json=completion(chat, output, model=MODEL))

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        model = ChatOpenAI(
            model=MODEL, api_key="synthetic-local-key", base_url="http://local.test/v1",
            http_async_client=client, max_retries=0, use_responses_api=False,
        )
        graph = create_agent(
            model=model, tools=[lookup_values],
            response_format=ToolStrategy(QueryPlanDecision, handle_errors=False),
        )
        output = await graph.ainvoke({"messages": [{
            "role": "user", "content": "재무 명칭을 먼저 확인해 주세요.",
        }]})
    assert lookups == ["재무"] and len(wire) == 2
    assert wire[0]["tool_choice"] == "required"
    assert output["structured_response"].decision == {
        "kind": "unsupported", "reason": "범위 밖",
    }
    assistant = next(m for m in wire[1]["messages"] if m["role"] == "assistant")
    tool_message = next(m for m in wire[1]["messages"] if m["role"] == "tool")
    assert assistant["tool_calls"][0]["id"] == tool_message["tool_call_id"]


@pytest.mark.parametrize("options", [
    {}, {"tool_choice": "auto"}, {"tools": [tool()], "tool_choice": "none"},
])
def test_strict_json_schema_reaches_native_generation_without_a_content_wrapper(options):
    schema = {
        "type": "object", "additionalProperties": False,
        "$defs": {"entry": {"type": "string", "enum": ["customer", "invoice"]}},
        "properties": {"entry": {"$ref": "#/$defs/entry"}},
        "required": ["entry"],
    }
    body = request(response_format={"type": "json_schema", "json_schema": {
        "name": "Selection", "strict": True, "schema": schema,
    }}, **options)
    original = deepcopy(body)
    chat = prepare_chat(body, model=MODEL, effort=EFFORT)
    assert chat.output_schema == schema
    assert body == original
    assert "content 문자열" not in chat.prompt.split("\n\n", 1)[0]
    validator = Draft202012Validator(chat.output_schema)
    assert validator.is_valid({"entry": "customer"})
    assert not validator.is_valid({"entry": "unlisted"})
    output = '{"entry": "customer"}'
    answer = completion(chat, output, model=MODEL)
    assert answer["choices"][0] == {
        "index": 0,
        "message": {"role": "assistant", "content": output},
        "finish_reason": "stop",
    }
    with pytest.raises(GatewayError) as captured:
        completion(chat, '{"entry":"unlisted"}', model=MODEL)
    assert captured.value.code == "invalid_model_output"


@pytest.mark.parametrize("strict", [False, None])
def test_non_strict_response_schema_keeps_the_existing_content_wrapper(strict):
    specification = {
        "name": "Answer", "schema": {"type": "object"},
    }
    if strict is not None:
        specification["strict"] = strict
    chat = prepared(response_format={
        "type": "json_schema", "json_schema": specification,
    })
    assert "content" in chat.output_schema["properties"]
    assert completion(chat, result("{}"), model=MODEL)["choices"][0]["message"]["content"] == "{}"


@pytest.mark.parametrize("strict", [True, False, None])
def test_tool_parameters_constrain_native_arguments_but_return_json_strings(strict):
    specification = tool()
    if strict is not None:
        specification["function"]["strict"] = strict
    schema = specification["function"]["parameters"]
    schema["properties"]["phrase"]["enum"] = ["재무", "법무"]
    original = deepcopy(specification)
    chat = prepared(tools=[specification], tool_choice="required")
    output = {"content": None, "tool_calls": [{
        "name": "lookup_values", "arguments": {"phrase": "재무"},
    }]}
    validator = Draft202012Validator(chat.output_schema)
    assert validator.is_valid(output)
    invalid = deepcopy(output)
    invalid["tool_calls"][0]["arguments"]["phrase"] = "unlisted"
    assert not validator.is_valid(invalid)
    invalid["tool_calls"][0]["arguments"] = '{"phrase":"재무"}'
    assert not validator.is_valid(invalid)
    answer = completion(chat, json.dumps(output), model=MODEL)
    call = answer["choices"][0]["message"]["tool_calls"][0]
    assert json.loads(call["function"]["arguments"]) == {"phrase": "재무"}
    assert specification == original


@pytest.mark.parametrize("strict", [True, False])
def test_native_and_legacy_tools_keep_separate_argument_formats_and_ref_roots(strict):
    strict_tools = []
    for name, phrase in [("first", "재무"), ("second", "법무")]:
        specification = tool(name)
        specification["function"]["strict"] = strict
        schema = specification["function"]["parameters"]
        schema["$defs"] = {"phrase": {"type": "string", "enum": [phrase]}}
        schema["properties"]["phrase"] = {"$ref": "#/$defs/phrase"}
        strict_tools.append(specification)
    legacy_tool = tool("loose")
    legacy_tool["function"]["parameters"]["$id"] = "urn:legacy:parameters"
    chat = prepared(tools=[*strict_tools, legacy_tool], tool_choice="required")
    output = {"content": None, "tool_calls": [
        {"name": "first", "arguments": {"phrase": "재무"}},
        {"name": "second", "arguments": {"phrase": "법무"}},
        {"name": "loose", "arguments": '{"phrase":"any"}'},
    ]}
    assert Draft202012Validator(chat.output_schema).is_valid(output)
    answer = completion(chat, json.dumps(output), model=MODEL)
    calls = answer["choices"][0]["message"]["tool_calls"]
    assert [json.loads(call["function"]["arguments"])["phrase"] for call in calls] == [
        "재무", "법무", "any",
    ]
    output["tool_calls"][0]["arguments"]["phrase"] = "법무"
    assert not Draft202012Validator(chat.output_schema).is_valid(output)


def test_native_strict_response_still_validates_against_the_original_schema():
    chat = prepared(response_format={"type": "json_schema", "json_schema": {
        "name": "Answer", "strict": True,
        "schema": {
            "type": "object", "properties": {"kind": {"enum": ["allowed"]}},
            "required": ["kind"], "additionalProperties": False,
        },
    }})
    chat.output_schema.clear()
    with pytest.raises(GatewayError) as captured:
        completion(chat, '{"kind":"private"}', model=MODEL)
    assert captured.value.status_code == 502
    assert "private" not in str(captured.value)


@pytest.mark.parametrize("strict", [True, False, None])
def test_tool_embedding_keeps_literal_refs_and_recursive_local_refs(strict):
    specification = tool()
    if strict is not None:
        specification["function"]["strict"] = strict
    schema = specification["function"]["parameters"]
    schema["properties"]["metadata"] = {"enum": [{"$ref": "#/literal"}]}
    schema["properties"]["next"] = {"anyOf": [{"type": "null"}, {"$ref": "#"}]}
    arguments = {"phrase": "재무", "metadata": {"$ref": "#/literal"}, "next": {
        "phrase": "법무", "next": None,
    }}
    chat = prepared(tools=[specification], tool_choice="required")
    output = {"content": None, "tool_calls": [{
        "name": "lookup_values", "arguments": arguments,
    }]}
    assert Draft202012Validator(chat.output_schema).is_valid(output)
    answer = completion(chat, json.dumps(output), model=MODEL)
    assert json.loads(answer["choices"][0]["message"]["tool_calls"][0]["function"][
        "arguments"
    ]) == arguments


@pytest.mark.parametrize("resource", ["anchor", "id", "dynamic"])
@pytest.mark.parametrize("non_strict", [False, None])
def test_unsupported_strict_tool_resource_scopes_fail_before_generation(resource, non_strict):
    specification = tool()
    specification["function"]["strict"] = True
    schema = specification["function"]["parameters"]
    if resource == "anchor":
        schema["$defs"] = {"phrase": {"$anchor": "phrase", "type": "string"}}
        schema["properties"]["phrase"] = {"$ref": "#phrase"}
    elif resource == "id":
        schema["$id"] = "urn:local-test:parameters"
    else:
        schema["$defs"] = {"phrase": {"$dynamicAnchor": "phrase", "type": "string"}}
        schema["properties"]["phrase"] = {"$dynamicRef": "#phrase"}
    with pytest.raises(GatewayError) as captured:
        prepared(tools=[specification], tool_choice="required")
    assert captured.value.status_code == 400
    assert captured.value.code == "invalid_request_error"
    assert "strict" in str(captured.value)
    if non_strict is None:
        specification["function"].pop("strict")
    else:
        specification["function"]["strict"] = non_strict
    chat = prepared(tools=[specification], tool_choice="required")
    assert not chat.structured_tools
    arguments = '{"phrase":"재무"}'
    answer = completion(chat, result(calls=[{
        "name": "lookup_values", "arguments": arguments,
    }]), model=MODEL)
    assert answer["choices"][0]["message"]["tool_calls"][0]["function"][
        "arguments"
    ] == arguments
    with pytest.raises(GatewayError):
        completion(chat, result(calls=[{
            "name": "lookup_values", "arguments": '{"phrase":1}',
        }]), model=MODEL)


@pytest.mark.parametrize("text", [
    '{"kind":"allowed","kind":"private"}', '{"kind":NaN}',
    '{"kind":"private"}', '```json\n{"kind":"allowed"}\n```',
])
def test_native_strict_response_rejects_bad_json_without_exposing_output(text):
    chat = prepared(response_format={"type": "json_schema", "json_schema": {
        "name": "Answer", "strict": True,
        "schema": {"type": "object", "properties": {"kind": {"enum": ["allowed"]}}},
    }})
    with pytest.raises(GatewayError) as captured:
        completion(chat, text, model=MODEL)
    assert captured.value.status_code == 502
    assert captured.value.code == "invalid_model_output"
    assert "private" not in str(captured.value)
    assert captured.value.__cause__ is None


@pytest.mark.parametrize("strict", [True, False, None])
def test_native_tool_arguments_still_pass_the_separate_original_parameters_schema(strict):
    specification = tool()
    if strict is not None:
        specification["function"]["strict"] = strict
    specification["function"]["parameters"]["properties"]["phrase"]["enum"] = ["재무"]
    chat = prepared(tools=[specification], tool_choice="required")
    chat.output_schema["$defs"]["function_0"]["properties"]["phrase"].pop("enum")
    with pytest.raises(GatewayError) as captured:
        completion(chat, result(calls=[{
            "name": "lookup_values", "arguments": {"phrase": "private"},
        }]), model=MODEL)
    assert captured.value.status_code == 502
    assert "private" not in str(captured.value)


@pytest.mark.asyncio
async def test_langchain_native_strict_enum_round_trip_uses_the_business_schema():
    class Selection(BaseModel):
        entry_ids: list[Literal["customer", "invoice"]]

    wire: list[dict[str, Any]] = []

    def transport(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        wire.append(body)
        chat = prepare_chat(body, model=MODEL, effort=EFFORT)
        validator = Draft202012Validator(chat.output_schema)
        assert validator.is_valid({"entry_ids": ["customer"]})
        assert not validator.is_valid({"entry_ids": ["unlisted"]})
        output = '{"entry_ids":["customer"]}'
        return httpx.Response(200, json=completion(chat, output, model=MODEL))

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        model = ChatOpenAI(
            model=MODEL, api_key="synthetic-local-key", base_url="http://local.test/v1",
            http_async_client=client, max_retries=0, use_responses_api=False,
        )
        selection = await model.with_structured_output(
            Selection, method="json_schema", strict=True,
        ).ainvoke("고객 정의를 선택해 주세요.")
    assert selection.entry_ids == ["customer"]
    assert len(wire) == 1
    assert wire[0]["response_format"]["json_schema"]["strict"] is True


@pytest.mark.parametrize("options", [
    {}, {"tool_choice": "auto"}, {"tool_choice": "required"},
    {"tool_choice": {"type": "function", "function": {"name": "lookup_values"}}},
])
def test_strict_response_with_callable_tools_is_rejected_before_generation(options):
    response_format = {"type": "json_schema", "json_schema": {
        "name": "Selection", "strict": True, "schema": {"type": "object"},
    }}
    with pytest.raises(GatewayError) as captured:
        prepared(tools=[tool()], response_format=response_format, **options)
    assert captured.value.status_code == 400
    assert captured.value.code == "invalid_request_error"
    assert "strict" in str(captured.value)
    response_format["json_schema"]["strict"] = False
    chat = prepared(tools=[tool()], response_format=response_format, **options)
    assert "content" in chat.output_schema["properties"]


def test_disabled_strict_tools_do_not_block_a_native_strict_response():
    specification = tool()
    specification["function"]["strict"] = True
    specification["function"]["parameters"]["$id"] = "urn:unused-function:parameters"
    schema = {"type": "object", "properties": {"value": {"enum": ["allowed"]}}}
    chat = prepared(
        tools=[specification], tool_choice="none",
        response_format={"type": "json_schema", "json_schema": {
            "name": "Selection", "strict": True, "schema": schema,
        }},
    )
    assert chat.output_schema == schema
    assert completion(chat, '{"value":"allowed"}', model=MODEL)["choices"][0][
        "message"
    ]["content"] == '{"value":"allowed"}'


def test_open_tool_arguments_generate_json_objects_without_nested_json_escaping():
    specification = tool("QueryPlanDecision")
    schema = {
        "type": "object", "additionalProperties": False,
        "properties": {"decision": {"type": "object", "additionalProperties": True}},
        "required": ["decision"],
    }
    specification["function"]["parameters"] = schema
    original = deepcopy(specification)
    chat = prepared(tools=[specification], tool_choice="required")
    arguments = {"decision": {"kind": "arbitrary", "custom": {
        "quoted": 'a "quoted" value\nwith a newline', "path": r"C:\example\file",
        "nested": [True, None, 7, {"open_field": "자유로운 값"}],
    }}}
    output = {"content": None, "tool_calls": [{
        "name": "QueryPlanDecision", "arguments": arguments,
    }]}
    validator = Draft202012Validator(chat.output_schema)
    assert validator.is_valid(output)
    malformed = deepcopy(output)
    malformed["tool_calls"][0]["arguments"] = '{"decision":{"quoted":"a "value""}}'
    assert not validator.is_valid(malformed)
    with pytest.raises(GatewayError):
        completion(chat, json.dumps(malformed), model=MODEL)
    answer = completion(chat, json.dumps(output), model=MODEL)
    encoded = answer["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
    assert isinstance(encoded, str) and json.loads(encoded) == arguments
    assert specification == original
    assert chat.output_schema["$defs"]["function_0"]["properties"][
        "decision"
    ]["additionalProperties"] is True
