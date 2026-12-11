"""Store Responses and the effective input for each turn in an owner-scoped SQLite database."""

from __future__ import annotations

import json
import os
import sqlite3
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

from llm_gateway.protocol import GatewayError

_RETENTION_SECONDS = 30 * 24 * 60 * 60


def _default_path() -> Path:
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
        return base / "Pydemia" / "llm-gateway" / "responses.sqlite3"
    base = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state")
    return base / "llm-gateway" / "responses.sqlite3"


def as_input_items(value: Any) -> list[dict[str, Any]]:
    """Wrap shorthand text before appending it to an existing turn's history."""
    if isinstance(value, str):
        return [{"role": "user", "content": value}]
    if not isinstance(value, list) or not value or not all(isinstance(i, dict) for i in value):
        raise GatewayError(400, "invalid_request_error", "input 항목 형식이 올바르지 않습니다.",
                           param="input")
    return value


def canonical_input_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert validated request items into the item objects returned by input_items."""
    result = []
    ids: set[str] = set()
    for raw in items:
        item = {key: value for key, value in raw.items() if value is not None}
        kind = item.setdefault("type", "message")
        if kind == "function_call":
            item.pop("parsed_arguments", None)
        item.setdefault("status", "completed")
        if not item.get("id") or item["id"] in ids:
            prefix = {"message": "msg", "function_call": "fc", "function_call_output": "fco"}
            item["id"] = f"{prefix.get(kind, 'item')}_{uuid4().hex}"
        ids.add(item["id"])
        if kind == "message":
            content = item["content"]
            if isinstance(content, str):
                content = [{"type": "input_text", "text": content}]
            if item["role"] == "assistant":
                content = [
                    {**{k: v for k, v in part.items() if k != "parsed"},
                     "type": "output_text", "annotations": []}
                    if part["type"] in ("input_text", "output_text") else part for part in content
                ]
            item["content"] = content
        result.append(item)
    return result


def page_input_items(
    items: list[dict[str, Any]], *, after: str | None = None, limit: int = 20, order: str = "desc",
) -> dict[str, Any]:
    """Paginate canonical input items without changing the stored chronological order."""
    if type(limit) is not int or not 1 <= limit <= 100:
        raise GatewayError(400, "invalid_request_error", "limit 범위는 1~100입니다.",
                           param="limit")
    if order not in ("asc", "desc"):
        raise GatewayError(400, "invalid_request_error", "order는 asc 또는 desc여야 합니다.",
                           param="order")
    if order == "desc":
        items = list(reversed(items))
    start = 0
    if after is not None:
        for index, item in enumerate(items):
            if item["id"] == after:
                start = index + 1
                break
        else:
            raise GatewayError(400, "invalid_request_error", "after 항목을 찾을 수 없습니다.",
                               param="after")
    page = items[start:start + limit]
    return {
        "object": "list", "data": page, "has_more": start + limit < len(items),
        "first_id": page[0]["id"] if page else None, "last_id": page[-1]["id"] if page else None,
    }


def _not_found(param: str) -> GatewayError:
    if param == "previous_response_id":
        return GatewayError(400, "previous_response_not_found", "이전 응답을 찾을 수 없습니다.",
                            param=param)
    return GatewayError(404, "response_not_found", "응답을 찾을 수 없습니다.", param=param)


class ResponseStore:
    """Each operation opens its own connection, including when called from a worker thread."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path if path is not None else _default_path()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        try:
            # On Windows the database inherits the current user's private profile directory ACL.
            self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            if not self.path.exists():
                self.path.touch(mode=0o600, exist_ok=True)
            with closing(sqlite3.connect(self.path, timeout=10)) as conn:
                conn.execute("PRAGMA secure_delete = ON")
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS responses ("
                    "owner TEXT NOT NULL, id TEXT NOT NULL, expires_at INTEGER NOT NULL, "
                    "response TEXT NOT NULL, inputs TEXT NOT NULL, PRIMARY KEY (owner, id))"
                )
                conn.execute("CREATE INDEX IF NOT EXISTS responses_expiry ON responses(expires_at)")
                with conn:
                    yield conn
        except (OSError, sqlite3.Error) as error:
            raise GatewayError(503, "response_store_unavailable",
                               "응답 저장소를 사용할 수 없습니다.") from error

    def prune_expired(self) -> int:
        """Remove expired responses, including their input snapshots."""
        with self._connect() as conn:
            return conn.execute("DELETE FROM responses WHERE expires_at <= ?",
                                (int(time.time()),)).rowcount

    def save(self, owner: str, response: dict[str, Any], input_items: list[dict[str, Any]]) -> None:
        """Publish a completed turn with its input snapshot in the same transaction."""
        if response.get("store") is False:
            return
        inputs = json.dumps(canonical_input_items(input_items), separators=(",", ":"))
        output = json.dumps(response, separators=(",", ":"))
        expires_at = response["created_at"] + _RETENTION_SECONDS
        with self._connect() as conn:
            conn.execute("DELETE FROM responses WHERE expires_at <= ?", (int(time.time()),))
            conn.execute(
                "INSERT INTO responses (owner, id, expires_at, response, inputs) "
                "VALUES (?, ?, ?, ?, ?)", (owner, response["id"], expires_at, output, inputs),
            )

    def _read(self, owner: str, response_id: str, param: str) -> tuple[str, str]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT response, inputs FROM responses "
                "WHERE owner = ? AND id = ? AND expires_at > ?",
                (owner, response_id, int(time.time())),
            ).fetchone()
        if row is None:
            raise _not_found(param)
        return row[0], row[1]

    def get(self, owner: str, response_id: str) -> dict[str, Any]:
        response, _ = self._read(owner, response_id, "response_id")
        return cast(dict[str, Any], json.loads(response))

    def history(self, owner: str, response_id: str) -> list[dict[str, Any]]:
        """Replay input and output items only. Top-level instructions apply to a single turn."""
        response, inputs = self._read(owner, response_id, "previous_response_id")
        return [*json.loads(inputs), *json.loads(response)["output"]]

    def delete(self, owner: str, response_id: str) -> dict[str, Any]:
        with self._connect() as conn:
            deleted = conn.execute(
                "DELETE FROM responses WHERE owner = ? AND id = ? AND expires_at > ?",
                (owner, response_id, int(time.time())),
            ).rowcount
        if not deleted:
            raise _not_found("response_id")
        return {"id": response_id, "object": "response.deleted", "deleted": True}

    def list_input_items(
        self, owner: str, response_id: str, *, after: str | None = None,
        limit: int = 20, order: str = "desc",
    ) -> dict[str, Any]:
        _, inputs = self._read(owner, response_id, "response_id")
        return page_input_items(json.loads(inputs), after=after, limit=limit, order=order)
