"""Exercise the embedding API contract without downloading the model in CI."""

import base64
from pathlib import Path

import httpx
import pytest

from llm_gateway.app import create_embeddings_app

pytest.importorskip("onnxruntime")
from llm_gateway import e5  # noqa: E402

KEY = "embedding-only-test-key-with-sufficient-length"


async def test_embedding_scope_and_order(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    key_file = tmp_path / "team-key"
    key_file.write_text(KEY, encoding="ascii")
    monkeypatch.setenv("LLM_GATEWAY_EMBEDDINGS_API_KEY_FILE", str(key_file))
    calls = []

    def encode(texts, context):
        calls.append((list(texts), context))
        vectors = e5.np.zeros((len(texts), e5.DIMENSIONS), dtype=e5.np.float32)
        vectors[:, 0 if context == "query" else 1] = 1
        return vectors, len(texts) * 4

    monkeypatch.setattr(e5, "_encode", encode)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_embeddings_app()), base_url="http://127.0.0.1",
    ) as client:
        path = "/v1/embeddings"
        assert (await client.get("/v1/models")).status_code == 401
        client.headers["Authorization"] = f"Bearer {KEY}"
        assert (await client.get("/v1/models")).json()["data"][0]["id"] == e5.MODEL
        assert (await client.post("/v1/responses", json={})).status_code == 404
        assert (await client.post("/v1/chat/completions", json={})).status_code == 404
        payload = {"model": e5.MODEL, "input": ["문서", "query: 질문", "passage: 본문"]}
        response = await client.post(path, json=payload)
        assert response.status_code == 200
        data = response.json()
        assert calls == [(["질문"], "query"), (["문서", "본문"], "passage")]
        assert [row["index"] for row in data["data"]] == [0, 1, 2]
        assert [row["embedding"][:2] for row in data["data"]] == [[0, 1], [1, 0], [0, 1]]
        assert data["usage"] == {"prompt_tokens": 12, "total_tokens": 12}
        response = await client.post(path, json={
            **payload, "input": "질문", "input_type": "query", "encoding_format": "base64",
        })
        vector = base64.b64decode(response.json()["data"][0]["embedding"])
        assert len(vector) == 384 * 4
        assert calls[-1] == (["질문"], "query")
        for extra, status in [
            ({"model": "unknown"}, 404), ({"dimensions": 128}, 400), ({"input": []}, 400),
            ({"input": ["a"] * 33}, 400), ({"input": "a" * e5.MAX_BODY_BYTES}, 413),
        ]:
            assert (await client.post(path, json={**payload, **extra})).status_code == status
