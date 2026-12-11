"""Exercise the HTTP gateways and public key authority against a disposable registry."""

import json
import sys
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi import FastAPI

from llm_gateway import __main__, app, keys
from llm_gateway.runner import CodexResult

_LEGACY = "legacy-test-credential-for-gateway"
_READY = "/health/ready"


def _issue(db: Path, name: str, *, expires: datetime | None = None) -> str:
    out = db.with_name(name + ".key")
    expiry = ["--no-expiry"] if expires is None else ["--expires-at", expires.isoformat()]
    assert keys.main([
        "--db", str(db), "issue", "--name", name, *expiry, "--out", str(out),
    ]) == 0
    return out.read_text(encoding="ascii").strip()


def _bearer(token: str) -> dict[str, str]:
    return {"Authorization": "Bearer " + token}


def _client(gateway: FastAPI, host: str = "127.0.0.1") -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=gateway, client=(host, 12345)),
        base_url="http://127.0.0.1",
    )


@pytest.mark.parametrize("service", ["codex", "embeddings"])
async def test_registry_is_exclusive_and_changes_take_effect_live(
    service: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    db = tmp_path / "private.sqlite"
    monkeypatch.setenv("LLM_GATEWAY_KEY_DB", str(db))
    if service == "codex":
        monkeypatch.setenv("LOCAL_CODEX_GATEWAY_MODEL", "test-model")
        monkeypatch.setenv("LOCAL_CODEX_GATEWAY_EFFORT", "medium")
        monkeypatch.setenv("LOCAL_CODEX_GATEWAY_API_KEY", _LEGACY)
        gateway = app.create_app(backend=AsyncMock())
    else:
        pytest.importorskip("onnxruntime")
        legacy = tmp_path / "legacy.key"
        legacy.write_text(_LEGACY, encoding="ascii")
        monkeypatch.setenv("LLM_GATEWAY_EMBEDDINGS_API_KEY_FILE", str(legacy))
        gateway = app.create_embeddings_app()

    async with _client(gateway) as client:
        missing = await client.get(_READY, headers=_bearer(_LEGACY))
        assert missing.status_code == 503
        assert missing.json()["error"]["code"] == "key_registry_unavailable"
        assert missing.headers["Cache-Control"] == "no-store"
        assert not db.exists()

        first = _issue(db, "first")
        assert (await client.get(_READY, headers=_bearer(first))).status_code == 200
        assert (await client.get(_READY, headers=_bearer(_LEGACY))).status_code == 401
        second = _issue(db, "second")
        assert (await client.get(_READY, headers=_bearer(second))).status_code == 200
        assert keys.main(["--db", str(db), "revoke", "--name", "first"]) == 0
        revoked = await client.get(_READY, headers=_bearer(first))
        assert revoked.status_code == 401
        assert revoked.json()["error"]["code"] == "unauthorized"
        assert (await client.get(_READY, headers=_bearer(second))).status_code == 200

        db.write_bytes(b"not a database")
        corrupt = await client.get(_READY, headers=_bearer(second))
        assert corrupt.status_code == 503
        assert (await client.get(_READY, headers=_bearer(_LEGACY))).status_code == 503
        for private in (_LEGACY, first, second, db.name):
            assert private not in missing.text + revoked.text + corrupt.text + caplog.text


async def test_each_lookup_checks_expiry_off_the_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    db = tmp_path / "keys.sqlite"
    now = datetime.now(UTC)
    expiry = now + timedelta(hours=1)
    token = _issue(db, "temporary", expires=expiry)
    loop_thread = threading.get_ident()

    def lookup(database: Path, candidate: str) -> bool:
        assert threading.get_ident() != loop_thread
        return keys.active_key(database, candidate, now=now)

    monkeypatch.setattr(app, "active_key", lookup)
    settings = app.GatewaySettings(model="test", effort="medium", key_db=db)
    async with _client(app.create_app(settings, backend=AsyncMock())) as client:
        assert (await client.get(_READY, headers=_bearer(token))).status_code == 200
        now = expiry
        assert (await client.get(_READY, headers=_bearer(token))).status_code == 401


async def test_registry_preserves_origin_loopback_and_azure_header_rules(tmp_path: Path) -> None:
    db = tmp_path / "keys.sqlite"
    token = _issue(db, "active")
    settings = app.GatewaySettings(
        model="test", effort="medium", api_key=_LEGACY, key_db=db, azure_deployment="local",
    )
    backend = AsyncMock(return_value=CodexResult('{"content":"ok","tool_calls":[]}', None))
    gateway = app.create_app(settings, backend=backend)
    async with _client(gateway, "192.0.2.1") as remote:
        assert (await remote.get(_READY, headers=_bearer(token))).status_code == 403
    async with _client(gateway, "::1") as client:
        browser = {**_bearer(token), "Origin": "https://example.org"}
        assert (await client.get(_READY, headers=browser)).status_code == 403
        azure = {"api-key": token}
        for headers in ({}, azure, {"Authorization": token}, _bearer(_LEGACY)):
            assert (await client.get(_READY, headers=headers)).status_code == 401
        path = "/openai/deployments/local/chat/completions"
        body = {"model": "local", "messages": [{"role": "user", "content": "hello"}]}
        conflict = {**azure, **_bearer(_LEGACY)}
        assert (await client.post(path, headers=conflict, json=body)).status_code == 401
        for headers in (azure, _bearer(token)):
            assert (await client.post(path, headers=headers, json=body)).status_code == 200
    assert backend.await_count == 2


def test_blank_registry_path_cannot_enable_legacy_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_GATEWAY_KEY_DB", " ")
    monkeypatch.setenv("LOCAL_CODEX_GATEWAY_API_KEY", _LEGACY)
    with pytest.raises(ValueError, match="LLM_GATEWAY_KEY_DB"):
        app.GatewaySettings.from_environment()
    with pytest.raises(ValueError, match="LLM_GATEWAY_KEY_DB"):
        app.create_embeddings_app()


async def test_authority_shares_all_models_and_checks_each_key_live(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    db = tmp_path / "keys.sqlite"
    models = ["gpt-6.1-terra", "multilingual-e5-small"]
    monkeypatch.setenv("LLM_GATEWAY_KEY_DB", str(db))
    monkeypatch.setenv("LLM_GATEWAY_PUBLIC_MODELS", json.dumps(models))
    monkeypatch.setenv("LOCAL_CODEX_GATEWAY_API_KEY", _LEGACY)
    monkeypatch.setitem(sys.modules, "llm_gateway.e5", None)
    monkeypatch.setattr(app, "CodexRunner", Mock(side_effect=AssertionError("Unexpected runner")))
    gateway = app.create_key_authority_app()
    async with gateway.router.lifespan_context(gateway), _client(gateway) as client:
        assert (await client.get("/check", headers=_bearer(_LEGACY))).status_code == 503
        first = _issue(db, "first")
        second = _issue(db, "second")
        for token in (first, second):
            result = await client.get("/check", headers=_bearer(token))
            assert result.status_code == 204 and result.content == b""
            listing = await client.get("/v1/models", headers=_bearer(token))
            assert listing.status_code == 200 and listing.json()["object"] == "list"
            assert [model["id"] for model in listing.json()["data"]] == models
            assert listing.headers["Cache-Control"] == "no-store"

        expired = _issue(db, "expired", expires=datetime.now(UTC) - timedelta(days=1))
        assert keys.main(["--db", str(db), "revoke", "--name", "first"]) == 0
        for path in ("/check", "/v1/models"):
            for headers in ({}, _bearer(_LEGACY), _bearer(first), _bearer(expired)):
                assert (await client.get(path, headers=headers)).status_code == 401
        assert (await client.get("/check", headers=_bearer(second))).status_code == 204
        browser = {**_bearer(second), "Origin": "https://example.org"}
        assert (await client.get("/check", headers=browser)).status_code == 403
        for path in ("/v1/responses", "/v1/embeddings", "/v1/chat/completions"):
            assert (await client.post(path, headers=_bearer(second))).status_code == 404
    async with _client(gateway, "192.0.2.1") as remote:
        assert (await remote.get("/check", headers=_bearer(second))).status_code == 403


def test_authority_requires_registry_even_with_legacy_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_GATEWAY_KEY_DB", raising=False)
    monkeypatch.setenv("LOCAL_CODEX_GATEWAY_API_KEY", _LEGACY)
    monkeypatch.setenv("LLM_GATEWAY_PUBLIC_MODELS", '["model"]')
    with pytest.raises(ValueError, match="LLM_GATEWAY_KEY_DB"):
        app.create_key_authority_app()


@pytest.mark.parametrize("value", [
    "", "{", "null", "{}", "[]", "[[]]", "[1]", '[""]', '["a","a"]', '["a b"]', '["../a"]',
])
def test_authority_rejects_invalid_model_list(
    value: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_GATEWAY_KEY_DB", str(tmp_path / "keys.sqlite"))
    monkeypatch.setenv("LLM_GATEWAY_PUBLIC_MODELS", value)
    with pytest.raises(ValueError, match="LLM_GATEWAY_PUBLIC_MODELS"):
        app.create_key_authority_app()


def test_authority_cli_is_loopback_only_and_exclusive(monkeypatch: pytest.MonkeyPatch) -> None:
    run = Mock()
    monkeypatch.setattr(__main__.uvicorn, "run", run)
    monkeypatch.setattr(sys, "argv", ["llm-gateway", "--key-authority", "--port", "18081"])
    __main__.main()
    run.assert_called_once_with(
        "llm_gateway.app:create_key_authority_app", factory=True, host="127.0.0.1",
        port=18081, access_log=False, proxy_headers=False,
    )
    monkeypatch.setattr(sys, "argv", ["llm-gateway", "--key-authority", "--embeddings-only"])
    with pytest.raises(SystemExit, match="2"):
        __main__.main()
    run.assert_called_once()
