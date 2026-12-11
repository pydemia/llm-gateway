import asyncio
from unittest.mock import AsyncMock

import pytest

from llm_gateway.background import BackgroundResponses
from llm_gateway.protocol import GatewayError

OWNER = "key-fingerprint"
OTHER = "another-fingerprint"
INPUTS = [{"type": "message", "role": "user", "content": "test"}]


def initial(response_id: str) -> dict:
    return {"id": response_id, "object": "response", "created_at": 17, "metadata": {"x": "1"}}


async def test_queue_is_bounded_and_waiters_cannot_cancel_shared_generation():
    jobs = BackgroundResponses(max_active=2, concurrency=1)
    running, release, storing, commit = (asyncio.Event() for _ in range(4))
    saved = []

    async def generate():
        running.set()
        await release.wait()
        return {**initial("different"), "created_at": 33, "status": "completed", "output": []}

    async def save(owner, response, inputs):
        storing.set()
        await commit.wait()
        saved.append((owner, response, inputs))

    first = jobs.submit(OWNER, initial("resp_A"), INPUTS, generate, save)
    second_generate = AsyncMock(side_effect=generate)
    second = jobs.submit(OTHER, initial("resp_B"), [], second_generate, save)
    assert (first["status"], second["status"]) == ("queued", "queued")
    with pytest.raises(GatewayError) as err:
        jobs.submit(OWNER, initial("resp_C"), INPUTS, generate, save)
    assert err.value.status_code == 429
    a = jobs.watch(OWNER, "resp_A")
    b = jobs.watch(OTHER, "resp_B")
    await running.wait()
    assert first["status"] == "queued"
    assert jobs.get(OWNER, "resp_A")["status"] == "in_progress"
    assert jobs.get(OTHER, "resp_B")["status"] == "queued"
    second_generate.assert_not_called()
    assert jobs.input_items(OWNER, "resp_A") == INPUTS
    assert jobs.input_items(OTHER, "resp_A") is None
    assert jobs.get(OTHER, "resp_A") is None
    assert jobs.watch(OTHER, "resp_A") is None
    assert await jobs.wait(OTHER, "resp_A") is None
    assert await jobs.cancel(OTHER, "resp_A") is None

    disconnected = asyncio.create_task(jobs.wait(OWNER, "resp_A"))
    await asyncio.sleep(0)
    disconnected.cancel()
    with pytest.raises(asyncio.CancelledError):
        await disconnected
    release.set()
    await storing.wait()
    assert jobs.get(OWNER, "resp_A")["status"] == "in_progress"
    assert not jobs.discard_unsaved(OWNER, "resp_A")
    commit.set()
    results = await asyncio.gather(a, b)
    assert results[0]["id"] == "resp_A" and results[1]["id"] == "resp_B"
    assert all(r["created_at"] == 17 and r["background"] and r["store"] for r in results)
    assert (OWNER, results[0], INPUTS) in saved
    assert (OTHER, results[1], []) in saved
    assert jobs.get(OWNER, "resp_A") is None
    assert jobs.input_items(OTHER, "resp_B") is None


async def test_cancel_before_runner_starts_and_while_saving():
    jobs = BackgroundResponses()
    storing, commit = asyncio.Event(), asyncio.Event()

    async def save(*_args):
        storing.set()
        await commit.wait()

    generate = AsyncMock()
    jobs.submit(OWNER, initial("resp_A"), INPUTS, generate, save)
    # Start cancel in this turn, before the event loop can execute the queued generator.
    async def inspect_then_commit():
        await storing.wait()
        assert jobs.get(OWNER, "resp_A")["status"] == "cancelled"
        assert jobs.input_items(OWNER, "resp_A") == INPUTS
        assert not jobs.discard_unsaved(OWNER, "resp_A")
        commit.set()
        return await jobs.cancel(OWNER, "resp_A")

    observer = asyncio.create_task(inspect_then_commit())
    result = await jobs.cancel(OWNER, "resp_A")
    assert result == await observer
    assert result["status"] == "cancelled" and result["error"] is None
    generate.assert_not_called()
    assert await jobs.cancel(OWNER, "resp_A") is None


async def test_shutdown_cancels_running_and_queued_jobs_exactly_once():
    jobs = BackgroundResponses(concurrency=1)
    running, stopping, cleanup = (asyncio.Event() for _ in range(3))

    async def generate():
        running.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopping.set()
            await cleanup.wait()

    queued = AsyncMock()
    save = AsyncMock()
    jobs.submit(OWNER, initial("resp_A"), INPUTS, generate, save)
    jobs.submit(OWNER, initial("resp_B"), [], queued, save)
    await running.wait()
    shutdown = asyncio.create_task(jobs.close())
    await stopping.wait()
    again = asyncio.create_task(jobs.cancel(OWNER, "resp_A"))
    await asyncio.sleep(0)
    assert not shutdown.done() and not again.done()
    with pytest.raises(GatewayError) as err:
        jobs.submit(OWNER, initial("resp_C"), [], queued, save)
    assert err.value.status_code == 503
    cleanup.set()
    await shutdown
    assert (await again)["status"] == "cancelled"
    assert {c.args[1]["id"] for c in save.await_args_list} == {"resp_A", "resp_B"}
    assert all(c.args[1]["status"] == "cancelled" for c in save.await_args_list)
    queued.assert_not_called()
    await jobs.close()


@pytest.mark.parametrize(("exception", "code"), [
    (GatewayError(429, "backend_limit", "Retry later."), "rate_limit_exceeded"),
    (GatewayError(504, "codex_timeout", "Timeout."), "server_error"),
    (RuntimeError("sensitive exception text"), "server_error"),
])
async def test_generation_failures_are_persisted_without_leaking_backend_details(
    exception, code, caplog,
):
    jobs = BackgroundResponses()
    save = AsyncMock()
    jobs.submit(OWNER, initial("resp_A"), INPUTS, AsyncMock(side_effect=exception), save)
    final = await jobs.wait(OWNER, "resp_A")
    assert final["status"] == "failed" and final["error"]["code"] == code
    assert final["error"]["message"] and final["output"] == [] and final["usage"] is None
    assert "sensitive exception text" not in str(final) + caplog.text
    save.assert_awaited_once_with(OWNER, final, INPUTS)


async def test_failed_store_is_observable_owner_scoped_bounded_and_deletable(monkeypatch):
    jobs = BackgroundResponses(max_active=1)
    generate = AsyncMock(return_value={**initial("resp_A"), "status": "completed"})
    save = AsyncMock(side_effect=OSError("sensitive filesystem path"))
    for name in ["resp_A", "resp_B"]:
        jobs.submit(OWNER, initial(name), INPUTS, generate, save)
        assert (await jobs.wait(OWNER, name))["status"] == "failed"
        assert jobs.get(OWNER, name)["status"] == "failed"
        assert jobs.input_items(OWNER, name) == INPUTS
        assert not jobs.discard_unsaved(OTHER, name)
    assert jobs.get(OWNER, "resp_A") is None
    assert jobs.discard_unsaved(OWNER, "resp_B")
    assert await jobs.wait(OWNER, "resp_B") is None
    monkeypatch.setattr("llm_gateway.background._UNSAVED_TTL", 0)
    jobs.submit(OWNER, initial("resp_C"), INPUTS, generate, save)
    assert (await jobs.wait(OWNER, "resp_C"))["status"] == "failed"
    await asyncio.sleep(0)
    assert jobs.get(OWNER, "resp_C") is None
