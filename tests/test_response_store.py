"""Exercise persistent Responses isolation, conversation snapshots and pagination."""

import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from llm_gateway.protocol import GatewayError
from llm_gateway.response_store import ResponseStore, as_input_items


def _response(response_id: str, **fields: Any) -> dict[str, Any]:
    return {
        "id": response_id, "created_at": int(time.time()), "store": True, "output": [{
            "id": f"msg_{response_id}", "type": "message", "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "reply", "annotations": []}],
        }], **fields,
    }


def test_turn_snapshots_survive_restarts_and_ancestor_deletion(tmp_path: Path) -> None:
    database = tmp_path / "private" / "responses.sqlite3"
    store = ResponseStore(database)
    root = _response("resp_root", instructions="only on first turn")
    store.save("owner-a", root, [
        {"role": "developer", "content": "persist this"},
        *as_input_items("first"),
    ])
    first_input = store.list_input_items("owner-a", "resp_root", order="asc")["data"]
    assert first_input[0]["content"] == [{"type": "input_text", "text": "persist this"}]
    assert first_input[1]["role"] == "user"
    assert len({item["id"] for item in first_input}) == 2
    history = store.history("owner-a", "resp_root")
    assert history == first_input + root["output"]
    assert store.get("owner-a", "resp_root") == root

    child = _response("resp_child", previous_response_id="resp_root")
    store.save("owner-a", child, history + as_input_items("next"))
    restarted = ResponseStore(database)
    assert restarted.get("owner-a", "resp_child") == child
    assert restarted.delete("owner-a", "resp_root") == {
        "object": "response.deleted", "id": "resp_root", "deleted": True,
    }
    with pytest.raises(GatewayError) as exc:
        restarted.get("owner-a", "resp_root")
    assert exc.value.status_code == 404 and exc.value.param == "response_id"
    continued = restarted.history("owner-a", "resp_child")
    assert continued[:len(history)] == history
    assert continued[-2]["content"] == [{"type": "input_text", "text": "next"}]
    assert continued[-1:] == child["output"]
    if os.name == "posix":
        assert database.stat().st_mode & 0o077 == 0


def test_owner_and_missing_id_are_indistinguishable(tmp_path: Path) -> None:
    store = ResponseStore(tmp_path / "responses.sqlite3")
    root = _response("resp_one")
    store.save("creator", root, as_input_items("private"))
    for method in (store.get, store.history, store.delete, store.list_input_items):
        with pytest.raises(GatewayError) as wrong_owner:
            method("stranger", "resp_one")
        with pytest.raises(GatewayError) as missing:
            method("creator", "unknown")
        assert vars(wrong_owner.value) == vars(missing.value)
        if method == store.history:
            assert wrong_owner.value.status_code == 400
            assert wrong_owner.value.param == "previous_response_id"
        else:
            assert wrong_owner.value.status_code == 404
    assert store.get("creator", "resp_one") == root


def test_store_false_has_no_side_effects_and_retention_ends_at_30_days(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "response.sqlite3"
    store = ResponseStore(path)
    start = 1_800_000_000
    monkeypatch.setattr(time, "time", lambda: start)
    store.save("a", _response("ephemeral", store=False), as_input_items("unretained"))
    assert not path.exists()
    store.save("a", _response("expiring"), as_input_items("retained"))
    expiry = start + 30 * 24 * 60 * 60
    monkeypatch.setattr(time, "time", lambda: expiry - 1)
    assert store.get("a", "expiring")["id"] == "expiring"
    monkeypatch.setattr(time, "time", lambda: expiry)
    for method in (store.get, store.history, store.list_input_items, store.delete):
        with pytest.raises(GatewayError):
            method("a", "expiring")
    assert store.prune_expired() == 1
    assert store.prune_expired() == 0
    store.save("a", _response("new"), as_input_items("kept"))
    monkeypatch.setattr(time, "time", lambda: expiry + 30 * 24 * 60 * 60)
    store.save("a", _response("newer"), as_input_items("kept"))
    assert store.prune_expired() == 0


def test_input_item_pages_and_tool_and_assistant_shapes(tmp_path: Path) -> None:
    store = ResponseStore(tmp_path / "responses.sqlite3")
    store.save("a", _response("r"), [
        {"role": "user", "content": "start", "id": "known"},
        {"role": "assistant", "content": "message", "id": "known"},
        {"type": "function_call", "name": "lookup", "arguments": "{}", "call_id": "call_1"},
        {"type": "function_call_output", "call_id": "call_1", "output": "42"},
    ])
    full = store.list_input_items("a", "r", order="asc")["data"]
    assert full[0]["id"] == "known" and full[1]["id"] != "known"
    assert len({row["id"] for row in full}) == 4
    assert full[1]["content"] == [{"type": "output_text", "text": "message", "annotations": []}]
    assert full[2]["id"].startswith("fc_") and full[3]["id"].startswith("fco_")
    assert full[2]["call_id"] == full[3]["call_id"] == "call_1"
    for order, rows in [("asc", full), ("desc", list(reversed(full)))]:
        first = store.list_input_items("a", "r", limit=2, order=order)
        assert first == {
            "object": "list", "data": rows[:2], "first_id": rows[0]["id"],
            "last_id": rows[1]["id"], "has_more": True,
        }
        last = store.list_input_items("a", "r", limit=2, order=order, after=first["last_id"])
        assert last["data"] == rows[2:] and last["has_more"] is False
        empty = store.list_input_items("a", "r", order=order, after=last["last_id"])
        assert empty == {"object": "list", "data": [], "first_id": None, "last_id": None,
                         "has_more": False}
    assert store.list_input_items("a", "r")["data"] == list(reversed(full))
    for kwargs in [{"order": "random"}, {"limit": 101}, {"limit": 0}, {"after": "unknown"}]:
        with pytest.raises(GatewayError) as exc:
            store.list_input_items("a", "r", **kwargs)
        assert exc.value.status_code == 400 and exc.value.param == next(iter(kwargs))


def test_concurrent_workers_publish_independent_complete_snapshots(tmp_path: Path) -> None:
    database = tmp_path / "concurrent" / "responses.sqlite3"

    def publish(i: int) -> None:
        store = ResponseStore(database)
        turn = _response(f"resp_{i}")
        store.save("owner", turn, as_input_items(str(i)))
        history = store.history("owner", turn["id"])
        assert history[0]["content"][0]["text"] == str(i)
        assert history[1:] == turn["output"]

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(publish, range(32)))


def test_conflicting_publish_preserves_first_response_and_input(tmp_path: Path) -> None:
    store = ResponseStore(tmp_path / "atomic.sqlite3")
    response = _response("same_id", metadata={"turn": "first"})
    store.save("owner", response, as_input_items("first"))
    with pytest.raises(GatewayError):
        store.save("owner", {**response, "metadata": {"turn": "conflict"}}, as_input_items("bad"))
    assert store.get("owner", "same_id") == response
    assert store.history("owner", "same_id")[0]["content"][0]["text"] == "first"
