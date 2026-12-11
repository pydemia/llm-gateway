"""Exercise state and Jobs routing through the same ASGI entry point used by nginx."""

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest

from llm_gateway.app import GatewaySettings, create_app
from llm_gateway.runner import CodexResult

MODEL = "gpt-test"
HEADERS = {"Authorization": "Bearer synthetic-origin-key-only-12345", "X-Gateway-Owner": "a" * 64}
OTHER = {**HEADERS, "X-Gateway-Owner": "b" * 64}


def client(tmp_path: Path, backend: AsyncMock) -> httpx.AsyncClient:
    settings = GatewaySettings(
        model=MODEL,
        effort="low",
        api_key="synthetic-origin-key-only-12345",
        trust_proxy_owner=True,
        response_db=tmp_path / "responses.sqlite3",
    )
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(settings, backend=backend)),
        base_url="http://127.0.0.1",
        headers=HEADERS,
    )


def result() -> CodexResult:
    return CodexResult(json.dumps({"content": "a reply", "tool_calls": []}), None, model=MODEL)


@pytest.mark.asyncio
async def test_follow_up_scope_input_items_and_explicit_delete(tmp_path: Path) -> None:
    backend = AsyncMock(return_value=result())
    async with client(tmp_path, backend) as c:
        invalid = await c.post(
            "/v1/responses",
            headers={"X-Gateway-Owner": "invalid"},
            json={"model": MODEL, "input": "hello"},
        )
        assert invalid.status_code == 403
        response = await c.post(
            "/v1/responses",
            json={
                "model": MODEL,
                "input": "first request",
                "instructions": "first turn only",
            },
        )
        assert response.status_code == 200 and response.json()["store"] is True
        url = "/v1/responses/" + response.json()["id"]
        assert (await c.get(url)).json() == response.json()
        for verb, path in [
            ("GET", url),
            ("DELETE", url),
            ("GET", url + "/input_items"),
            ("POST", url + "/cancel"),
        ]:
            assert (await c.request(verb, path, headers=OTHER)).status_code == 404
        body = {"model": MODEL, "previous_response_id": response.json()["id"], "input": "second"}
        assert (await c.post("/v1/responses", json=body, headers=OTHER)).status_code == 400
        second = (await c.post("/v1/responses", json=body)).json()
        prompt = backend.await_args.args[0].prompt
        assert "first turn only" not in prompt and "first request" in prompt and "second" in prompt
        page = (await c.get(f"/v1/responses/{second['id']}/input_items?order=asc&limit=1")).json()
        assert page["has_more"] and page["data"][0]["content"][0]["text"] == "first request"
        assert (await c.delete(url)).json()["deleted"] is True
        assert (await c.get(url)).status_code == 404
        response = await c.post(
            "/v1/responses", json={"model": MODEL, "input": "x", "store": False}
        )
        assert (await c.get("/v1/responses/" + response.json()["id"])).status_code == 404


@pytest.mark.asyncio
async def test_background_cancel_and_project_summary(tmp_path: Path) -> None:
    async def long_result(_prepared):
        await asyncio.Event().wait()

    backend = AsyncMock(side_effect=long_result)
    async with client(tmp_path, backend) as c:
        queued = await c.post(
            "/v1/responses", json={"model": MODEL, "input": "x", "background": True}
        )
        assert queued.json()["status"] == "queued"
        url = "/v1/responses/" + queued.json()["id"]
        assert (await c.get(url + "/input_items")).json()["data"][0]["content"][0]["text"] == "x"
        assert (await c.post(url + "/cancel", headers=OTHER)).status_code == 404
        assert (await c.post(url + "/cancel")).json()["status"] == "cancelled"
        assert (await c.get(url)).json()["status"] == "cancelled"
        backend.side_effect = None
        backend.return_value = result()
        summary = await c.post("/workflows/jobs/summarize", json={"text": "sample vacancy"})
        assert summary.json() == {"model": MODEL, "summary": "a reply"}
        assert "한국어 한 문장" in backend.await_args.args[0].prompt
