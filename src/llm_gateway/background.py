"""Manage background Responses on the event loop of one gateway process."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from llm_gateway.protocol import GatewayError

_Response = dict[str, Any]
_Inputs = list[dict[str, Any]]
_Generate = Callable[[], Awaitable[_Response]]
_Save = Callable[[str, _Response, _Inputs], Awaitable[None]]
_Key = tuple[str, str]
_UNSAVED_TTL = 60
logger = logging.getLogger(__name__)


@dataclass
class _Record:
    response: _Response
    inputs: _Inputs


@dataclass
class _Job:
    record: _Record
    generation: asyncio.Task[_Response]
    finished: asyncio.Task[_Response]

    def request_cancel(self) -> None:
        # Repeated cancellation must let the runner finish cleaning up its subprocess.
        if not self.generation.done() and not self.generation.cancelling():
            self.generation.cancel()


def _failure(response: _Response, message: str, code: str = "server_error") -> _Response:
    return {
        **response, "status": "failed", "error": {"code": code, "message": message},
        "output": [], "usage": None, "completed_at": None,
    }


class BackgroundResponses:
    """Keep pending jobs in memory, handing terminal responses to their owner's store."""

    def __init__(self, *, max_active: int = 32, concurrency: int = 2) -> None:
        if concurrency < 1 or max_active < 1:
            raise ValueError("Background response limits must be positive.")
        self._capacity = max_active
        self._slots = asyncio.Semaphore(concurrency)
        self._jobs: dict[_Key, _Job] = {}
        self._unsaved: dict[_Key, tuple[asyncio.TimerHandle, _Record]] = {}
        self._closed = False

    def submit(
        self, owner: str, initial: _Response, input_items: _Inputs,
        generate: _Generate, save: _Save,
    ) -> _Response:
        """Schedule generation without tying it to the HTTP request's lifetime."""
        if self._closed:
            raise GatewayError(503, "unavailable", "Gateway가 종료 중입니다.")
        if len(self._jobs) >= self._capacity:
            raise GatewayError(
                429, "rate_limit_exceeded", "백그라운드 응답 대기열이 가득 찼습니다.",
            )
        key = (owner, initial["id"])
        if key in self._jobs or key in self._unsaved:
            raise ValueError("Duplicate background response ID.")
        queued = {
            **initial, "status": "queued", "store": True, "background": True,
            "error": None, "usage": None, "completed_at": None, "output": [],
        }
        record = _Record(queued, input_items)
        generation = asyncio.create_task(self._generate(record, generate))
        finished = asyncio.create_task(self._finish(key, record, generation, save))
        self._jobs[key] = _Job(record, generation, finished)
        return queued

    async def _generate(self, record: _Record, generate: _Generate) -> _Response:
        # Register the job before invoking a backend even under an eager task factory.
        await asyncio.sleep(0)
        async with self._slots:
            record.response = {**record.response, "status": "in_progress"}
            return await generate()

    async def _finish(
        self, key: _Key, record: _Record, generation: asyncio.Task[_Response], save: _Save,
    ) -> _Response:
        try:
            result = await generation
            if generation.cancelling():
                raise asyncio.CancelledError
            final = {
                **result, "id": key[1], "created_at": record.response["created_at"],
                "background": True, "store": True,
            }
        except asyncio.CancelledError:
            final = {**record.response, "status": "cancelled"}
        except GatewayError as exc:
            code = "rate_limit_exceeded" if exc.status_code == 429 else "server_error"
            final = _failure(record.response, exc.message, code)
        except Exception:
            # Backend exceptions can contain prompts, credentials, and local paths.
            logger.warning("Background generation failed: response_id=%s", key[1])
            final = _failure(record.response, "백그라운드 응답 생성에 실패했습니다.")

        if final["status"] == "cancelled":
            record.response = final
        try:
            await save(key[0], final, record.inputs)
            record.response = final
        except Exception:
            logger.warning("Background persistence failed: response_id=%s", key[1])
            record.response = _failure(final, "백그라운드 응답을 저장할 수 없습니다.")
            # Allow clients to observe a failed save even when the store is unavailable.
            if len(self._unsaved) >= self._capacity:
                self.discard_unsaved(*next(iter(self._unsaved)))
            expiry = asyncio.get_running_loop().call_later(
                _UNSAVED_TTL, self.discard_unsaved, *key,
            )
            self._unsaved[key] = (expiry, record)
        finally:
            del self._jobs[key]
        return record.response

    def _record(self, owner: str, response_id: str) -> _Record | None:
        key = (owner, response_id)
        job = self._jobs.get(key)
        if job:
            return job.record
        entry = self._unsaved.get(key)
        return entry[1] if entry else None

    def get(self, owner: str, response_id: str) -> _Response | None:
        """Look up the current snapshot. On a miss, the caller checks durable storage."""
        record = self._record(owner, response_id)
        return record.response if record else None

    def input_items(self, owner: str, response_id: str) -> _Inputs | None:
        record = self._record(owner, response_id)
        return record.inputs if record else None

    def watch(self, owner: str, response_id: str) -> Awaitable[_Response] | None:
        """Capture this job before returning a streaming response to a client."""
        key = (owner, response_id)
        job = self._jobs.get(key)
        if job:
            return asyncio.shield(job.finished)
        entry = self._unsaved.get(key)
        if entry is None:
            return None
        finished: asyncio.Future[_Response] = asyncio.get_running_loop().create_future()
        finished.set_result(entry[1].response)
        return finished

    async def wait(self, owner: str, response_id: str) -> _Response | None:
        result = self.watch(owner, response_id)
        return await result if result is not None else None

    async def cancel(self, owner: str, response_id: str) -> _Response | None:
        job = self._jobs.get((owner, response_id))
        if job is None:
            return self.get(owner, response_id)
        job.request_cancel()
        return await asyncio.shield(job.finished)

    def discard_unsaved(self, owner: str, response_id: str) -> bool:
        """Delete a terminal response retained after a failed write."""
        entry = self._unsaved.pop((owner, response_id), None)
        if entry is None:
            return False
        entry[0].cancel()
        return True

    async def close(self) -> None:
        self._closed = True
        jobs = list(self._jobs.values())
        for job in jobs:
            job.request_cancel()
        await asyncio.gather(*(asyncio.shield(job.finished) for job in jobs))
