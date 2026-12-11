"""Exercise the embedding API contract without downloading the model in CI."""

import asyncio
import base64
from pathlib import Path

import httpx
import pytest
import pytest_asyncio

from llm_gateway.app import create_embeddings_app

pytest.importorskip("onnxruntime")
from llm_gateway import e5  # noqa: E402

KEY = "embedding-only-test-key-with-sufficient-length"
STANDARD = "/v1/embeddings"
WORKFLOW = "/workflows/jobs/embeddings"


@pytest_asyncio.fixture
async def client(monkeypatch, tmp_path: Path):
    key_file = tmp_path / "team-key"
    key_file.write_text(KEY, encoding="ascii")
    monkeypatch.setenv("LLM_GATEWAY_EMBEDDINGS_API_KEY_FILE", str(key_file))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_embeddings_app()), base_url="http://127.0.0.1",
        headers={"Authorization": f"Bearer {KEY}"},
    ) as client:
        yield client


@pytest.fixture
def tokenizer_and_inputs(monkeypatch):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    vocab = ["<s>", "<pad>", "</s>", "<unk>", "a", "b", "query:", "passage:", "공고", "ID:"]
    tokenizer = Tokenizer(models.WordLevel({word: i for i, word in enumerate(vocab)}, "<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 2)],
    )
    tokenizer.enable_truncation(max_length=e5.MAX_TOKENS)
    rows = []

    class Session:
        def run(self, names, feed):
            ids, mask = feed["input_ids"], feed["attention_mask"]
            rows.extend(row[m.astype(bool)].tolist() for row, m in zip(ids, mask, strict=True))
            hidden = e5.np.zeros((*ids.shape, e5.DIMENSIONS), dtype=e5.np.float32)
            hidden[:, :, 0] = 1
            hidden[:, :, 1] = ids
            return (hidden,)

    monkeypatch.setattr(e5, "_model", lambda: (tokenizer, Session()))
    return tokenizer, rows


async def test_embedding_scope_and_order(client, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def encode(texts, context):
        calls.append((list(texts), context))
        vectors = e5.np.zeros((len(texts), e5.DIMENSIONS), dtype=e5.np.float32)
        vectors[:, 0 if context == "query" else 1] = 1
        return vectors, len(texts) * 4

    monkeypatch.setattr(e5, "_encode", encode)
    path = WORKFLOW
    del client.headers["Authorization"]
    assert (await client.get("/v1/models")).status_code == 401
    for endpoint in (STANDARD, WORKFLOW):
        assert (await client.post(endpoint, json={})).status_code == 401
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


async def test_raw_text_matches_model_ready_ids_and_base64(client, tokenizer_and_inputs):
    tokenizer, seen = tokenizer_and_inputs
    texts = ["공고 ID: 1\n\n상세 정보", "query: a", "passage: b", " "]
    ids = [tokenizer.encode(text).ids for text in texts]
    response = await client.post(STANDARD, json={
        "model": e5.MODEL, "input": texts, "dimensions": 384, "user": "test-user",
    })
    assert response.status_code == 200
    result = response.json()
    assert sorted(seen) == sorted(ids)
    assert result["object"] == "list"
    assert result["model"] == e5.MODEL
    assert [item["index"] for item in result["data"]] == list(range(len(texts)))
    assert all(item["object"] == "embedding" for item in result["data"])
    total = sum(map(len, ids))
    assert result["usage"] == {"prompt_tokens": total, "total_tokens": total}

    response = await client.post(STANDARD, json={
        "model": e5.MODEL, "input": ids, "encoding_format": "base64",
    })
    assert response.status_code == 200
    assert response.json()["usage"] == result["usage"]
    for binary, floats in zip(response.json()["data"], result["data"], strict=True):
        raw = base64.b64decode(binary["embedding"], validate=True)
        assert len(raw) == e5.DIMENSIONS * 4
        assert e5.np.frombuffer(raw, dtype="<f4").tolist() == floats["embedding"]
    for value in [texts[0], ids[0]]:
        response = await client.post(STANDARD, json={"model": e5.MODEL, "input": value})
        assert response.json()["data"] == result["data"][:1]


@pytest.mark.parametrize(("extra", "parameter", "status"), [
    ({"input_type": "query"}, "input_type", 400),
    ({"bogus": "x"}, "bogus", 400),
    ({"dimensions": 42}, "dimensions", 400),
    ({"dimensions": True}, "dimensions", 400),
    ({"encoding_format": "bytes"}, "encoding_format", 400),
    ({"user": 2}, "user", 400),
    ({"model": "unknown"}, "model", 404),
    ({"input": ""}, "input", 400),
    ({"input": []}, "input", 400),
    ({"input": [[], [1]]}, "input", 400),
    ({"input": ["a", [1]]}, "input", 400),
    ({"input": [1, True]}, "input", 400),
    ({"input": [[1, 2.0]]}, "input", 400),
    ({"input": [-1]}, "input", 400),
    ({"input": [10]}, "input", 400),
    ({"input": ["a"] * 33}, "input", 400),
])
async def test_standard_invalid_input(client, tokenizer_and_inputs, extra, parameter, status):
    response = await client.post(STANDARD, json={"model": e5.MODEL, "input": "a", **extra})
    assert response.status_code == status
    error = response.json()["error"]
    assert error["param"] == parameter
    assert error["type"] == "invalid_request_error"
    assert not tokenizer_and_inputs[1]


@pytest.mark.parametrize(("body", "status"), [
    (b"{", 400),
    (b"[]", 400),
    (br'{"model":"multilingual-e5-small","input":"\ud800"}', 400),
    (br'{"model":"multilingual-e5-small","\ud800":1}', 400),
    (b" " * (e5.MAX_BODY_BYTES + 1), 413),
], ids=["malformed", "non-object", "invalid-text", "invalid-field", "oversize"])
async def test_standard_request_body_errors(client, tokenizer_and_inputs, body, status):
    response = await client.post(STANDARD, content=body)
    assert response.status_code == status
    assert response.json()["error"]["type"] == "invalid_request_error"


async def test_context_window_and_jobs_preprocessing(client, tokenizer_and_inputs):
    tokenizer, seen = tokenizer_and_inputs
    for value in ("a " * 510, [4] * 512):
        response = await client.post(STANDARD, json={"model": e5.MODEL, "input": value})
        assert response.status_code == 200
        assert response.json()["usage"]["total_tokens"] == 512
    seen.clear()
    for value in (["b", "a " * 511], [[4] * 513], [4] * 513):
        response = await client.post(STANDARD, json={"model": e5.MODEL, "input": value})
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "context_length_exceeded"
    assert not seen

    document = "공고 ID: 1\n공고 제목: a\n\n본문\n출처 제공 AI 요약\nb"
    response = await client.post(WORKFLOW, json={
        "model": e5.MODEL, "input": [document, "query: " + "a " * 511],
    })
    assert response.status_code == 200
    assert seen == [
        tokenizer.encode("query: " + "a " * 511).ids,
        tokenizer.encode("passage: 공고 제목: a\nb\n본문").ids,
    ]


async def test_shared_inference_slot(client, tokenizer_and_inputs):
    started = asyncio.Event()
    release = asyncio.Event()

    async def delayed_body():
        started.set()
        await release.wait()
        yield b'{"model":"multilingual-e5-small","input":"a"}'

    first = asyncio.create_task(client.post(WORKFLOW, content=delayed_body()))
    try:
        await asyncio.wait_for(started.wait(), timeout=3)
        second = await client.post(STANDARD, json={"model": e5.MODEL, "input": "a"})
        assert second.status_code == 429
        assert second.headers["retry-after"] == "1"
    finally:
        release.set()
        assert (await first).status_code == 200
