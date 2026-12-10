"""OpenAI-compatible multilingual E5 embeddings using the pinned jobs encoder."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import shutil
import tempfile
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.request import urlopen

import numpy as np
import numpy.typing as npt
import onnxruntime as ort  # type: ignore[import-untyped]
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect
from tokenizers import Tokenizer

MODEL = "multilingual-e5-small"
REVISION = "761b726dd34fb83930e26aab4e9ac3899aa1fa78"
_BASE_URL = f"https://huggingface.co/Xenova/{MODEL}/resolve/{REVISION}"
DIMENSIONS = 384
MAX_TOKENS = 512
MAX_BATCH = 32
MAX_BODY_BYTES = 256 * 1024
_BODY_TIMEOUT_SECONDS = 10
_PREFIXES = {"query": "query: ", "passage": "passage: "}
logger = logging.getLogger(__name__)

Batches = dict[str, list[tuple[int, str]]]


def _download(root: Path, name: str, remote: str) -> None:
    target = root / name
    if target.is_file():
        return
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as temporary:
        path = Path(temporary.name)
    try:
        with urlopen(f"{_BASE_URL}/{remote}", timeout=30) as response, path.open("wb") as file:
            shutil.copyfileobj(response, file)
        path.replace(target)
    finally:
        path.unlink(missing_ok=True)


@lru_cache(maxsize=1)
def _model() -> tuple[Tokenizer, ort.InferenceSession]:
    default = Path.home() / ".cache" / "jobs-lightrag" / REVISION
    root = Path(os.environ.get("JOBS_EMBEDDING_DIR", str(default))).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    _download(root, "model_fp16.onnx", "onnx/model_fp16.onnx")
    _download(root, "tokenizer.json", "tokenizer.json")
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=MAX_TOKENS)
    tokenizer.no_padding()
    options = ort.SessionOptions()
    options.intra_op_num_threads = min(6, os.cpu_count() or 1)
    options.inter_op_num_threads = 1
    providers = [
        provider
        for provider in ("CUDAExecutionProvider", "CPUExecutionProvider")
        if provider in ort.get_available_providers()
    ]
    session = ort.InferenceSession(str(root / "model_fp16.onnx"), options, providers=providers)
    return tokenizer, session


def _search_text(text: str) -> str:
    # Preserve the jobs encoder's handling of whole-job documents.
    if not text.startswith("공고 ID:"):
        return text
    header, _, body = text.partition("\n\n")
    fields = ("공고 제목:", "모집 회사:", "직무:", "세부 직무:", "경력 구분:", "고용 형태:")
    header = "\n".join(line for line in header.splitlines() if line.startswith(fields))
    detail, _, summary = body.partition("출처 제공 AI 요약\n")
    return "\n".join((header, summary.strip(), detail.strip()))


def _encode(
    texts: Sequence[str], context: str,
) -> tuple[npt.NDArray[np.float32], int]:
    tokenizer, session = _model()
    rows = tokenizer.encode_batch([_PREFIXES[context] + _search_text(text) for text in texts])
    vectors = np.empty((len(rows), DIMENSIONS), dtype=np.float32)
    ordered = sorted(range(len(rows)), key=lambda index: len(rows[index].ids))
    for start in range(0, len(ordered), 16):
        batch = ordered[start:start + 16]
        width = max(len(rows[index].ids) for index in batch)
        ids = np.full((len(batch), width), 1, dtype=np.int64)  # XLM-R padding ID.
        mask = np.zeros_like(ids)
        for row, index in enumerate(batch):
            token_ids = rows[index].ids
            ids[row, :len(token_ids)] = token_ids
            mask[row, :len(token_ids)] = 1
        hidden, = session.run(
            None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)},
        )
        pooled = np.einsum("btd,bt->bd", hidden, mask.astype(np.float32))
        vectors[batch] = pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
    return vectors, sum(len(row.ids) for row in rows)


class _EmbeddingError(Exception):
    def __init__(
        self, status: int, message: str, *,
        code: str | None = None, param: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.param = param

    def response(self) -> JSONResponse:
        headers = {"Retry-After": "1"} if self.status == 429 else {}
        return JSONResponse(
            {"error": {
                "message": str(self),
                "type": "server_error" if self.status >= 500 else "invalid_request_error",
                "param": self.param,
                "code": self.code,
            }},
            status_code=self.status,
            headers=headers,
        )


async def _read_payload(request: Request) -> dict[str, Any]:
    body = bytearray()
    try:
        async with asyncio.timeout(_BODY_TIMEOUT_SECONDS):
            async for chunk in request.stream():
                if len(body) + len(chunk) > MAX_BODY_BYTES:
                    raise _EmbeddingError(
                        413, "Request body exceeds 256 KiB.", code="request_too_large",
                    )
                body.extend(chunk)
    except TimeoutError:
        raise _EmbeddingError(408, "Timed out while receiving the request body.") from None
    except ClientDisconnect:
        raise _EmbeddingError(400, "The request body was incomplete.") from None
    try:
        payload = json.loads(body)
    except (ValueError, RecursionError):
        raise _EmbeddingError(400, "Request body must contain valid JSON.") from None
    if not isinstance(payload, dict):
        raise _EmbeddingError(400, "Request body must be a JSON object.")
    return payload


def _parse_payload(payload: dict[str, Any]) -> tuple[Batches, str]:
    model = payload.get("model")
    if not isinstance(model, str) or not model:
        raise _EmbeddingError(400, "Specify the embedding model name.", param="model")
    if model != MODEL:
        raise _EmbeddingError(
            404, "Embedding model not found.", code="model_not_found", param="model",
        )
    default_context = payload.get("input_type", "passage")
    if not isinstance(default_context, str) or default_context not in _PREFIXES:
        raise _EmbeddingError(400, "input_type must be query or passage.", param="input_type")
    encoding = payload.get("encoding_format", "float")
    if not isinstance(encoding, str) or encoding not in ("float", "base64"):
        raise _EmbeddingError(
            400, "encoding_format must be float or base64.", param="encoding_format",
        )
    dimensions = payload.get("dimensions", DIMENSIONS)
    if type(dimensions) is not int or dimensions != DIMENSIONS:
        raise _EmbeddingError(400, "The model supports 384 dimensions.", param="dimensions")

    inputs = payload.get("input")
    if isinstance(inputs, str):
        inputs = [inputs]
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= MAX_BATCH:
        raise _EmbeddingError(
            400, "input must be a string or an array of 1 to 32 strings.", param="input",
        )

    batches: Batches = {context: [] for context in _PREFIXES}
    for index, text in enumerate(inputs):
        if not isinstance(text, str) or not text.strip():
            raise _EmbeddingError(400, "Each input must be a non-empty string.", param="input")
        # The JSON decoder accepts escaped lone surrogates, which the tokenizer rejects.
        try:
            text.encode("utf-8")
        except UnicodeEncodeError:
            raise _EmbeddingError(400, "Each input must be valid Unicode.", param="input") from None
        context = default_context
        for explicit_context, prefix in _PREFIXES.items():
            marker = prefix.rstrip()
            if text.startswith(marker):
                context = explicit_context
                text = text.removeprefix(marker).removeprefix(" ")
                break
        if not text.strip():
            raise _EmbeddingError(
                400, "Each input must contain text after its prefix.", param="input",
            )
        batches[context].append((index, text))
    return batches, encoding


def _embed(batches: Batches, encoding: str) -> dict[str, Any]:
    data: list[dict[str, Any] | None] = [None] * sum(map(len, batches.values()))
    token_count = 0
    for context, items in batches.items():
        if not items:
            continue
        indexes, texts = zip(*items, strict=True)
        vectors, tokens = _encode(texts, context)
        token_count += tokens
        for index, vector in zip(indexes, vectors, strict=True):
            values: str | list[float]
            if encoding == "base64":
                binary = vector.astype("<f4", copy=False).tobytes()
                values = base64.b64encode(binary).decode("ascii")
            else:
                values = vector.tolist()
            data[index] = {"object": "embedding", "index": index, "embedding": values}
    return {
        "object": "list",
        "data": data,
        "model": MODEL,
        "usage": {"prompt_tokens": token_count, "total_tokens": token_count},
    }


def model_info() -> dict[str, str | int]:
    return {"id": MODEL, "object": "model", "created": 0, "owned_by": "intfloat"}


def embedding_router() -> APIRouter:
    """Create embedding routes for an app providing authentication."""
    active: asyncio.Task[JSONResponse] | None = None

    @asynccontextmanager
    async def lifespan(_app: Any) -> AsyncIterator[None]:
        await run_in_threadpool(_model)
        yield

    router = APIRouter(lifespan=lifespan)

    async def handle_embedding(request: Request) -> JSONResponse:
        try:
            batches, encoding = _parse_payload(await _read_payload(request))
            return JSONResponse(await run_in_threadpool(_embed, batches, encoding))
        except _EmbeddingError as exc:
            return exc.response()
        except Exception as exc:
            logger.error("Embedding inference failed (%s)", type(exc).__name__)
            return _EmbeddingError(500, "Embedding inference failed.").response()

    @router.post("/v1/embeddings")
    async def embeddings(request: Request) -> JSONResponse:
        nonlocal active
        if active is not None and not active.done():
            return _EmbeddingError(
                429, "The embedding model is busy. Retry shortly.", code="rate_limit_exceeded",
            ).response()
        # Keep the slot until the inference thread finishes, even if the caller disconnects.
        active = asyncio.create_task(handle_embedding(request))
        return await asyncio.shield(active)

    @router.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {"object": "list", "data": [model_info()]}

    @router.get("/health/ready")
    async def readiness() -> dict[str, str]:
        return {"status": "ready", "model": MODEL}

    return router
