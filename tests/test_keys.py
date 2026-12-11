"""Exercise the registry using temporary credentials and databases."""

import hashlib
import os
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Barrier

import pytest

from llm_gateway.keys import KeyRegistryError, active_key, main


def test_import_and_issue_have_independent_expiry_and_revocation(tmp_path, capsys):
    db = tmp_path / "registry #1.sqlite"
    args = ["--db", str(db)]
    legacy = "synthetic legacy token /"  # 24 ASCII characters
    source = tmp_path / "old.key"
    source.write_bytes(legacy.encode("ascii") + b"\r\n")
    assert main([*args, "import-key", "--name", "legacy", "--from-file", str(source),
                 "--expires-at", "2026-12-18T23:59:59.123456+09:00"]) == 0
    target = tmp_path / "new.key"
    assert main([*args, "issue", "--name", "new", "--no-expiry", "--out", str(target)]) == 0
    new = target.read_text(encoding="ascii").strip()
    assert new != legacy
    assert len(new) >= 32
    boundary = datetime(2026, 12, 18, 14, 59, 59, 123456, tzinfo=UTC)
    assert active_key(db, legacy, now=boundary - timedelta(microseconds=1))
    assert not active_key(db, legacy, now=boundary)
    assert not active_key(db, legacy, now=boundary + timedelta(microseconds=1))
    assert active_key(db, new, now=boundary)
    assert not active_key(db, "키" * 30)
    assert not active_key(db, "x" * 30)
    assert main([*args, "revoke", "--name", "legacy"]) == 0
    assert main([*args, "revoke", "--name", "legacy"]) == 0
    assert not active_key(db, legacy, now=boundary - timedelta(microseconds=1))
    assert active_key(db, new, now=boundary)
    assert capsys.readouterr() == ("", "")
    assert main([*args, "list"]) == 0
    assert capsys.readouterr() == (
        "name\texpires_at\tstatus\nlegacy\t2026-12-18T14:59:59.123456+00:00\trevoked\n"
        "new\t-\tactive\n", "",
    )
    with closing(sqlite3.connect(db)) as connection:
        assert {r[0] for r in connection.execute("SELECT digest FROM api_keys")} == {
            hashlib.sha256(token.encode()).digest() for token in (legacy, new)
        }
    assert all(token.encode() not in db.read_bytes() for token in (legacy, new))
    if os.name == "posix":
        assert all(path.stat().st_mode & 0o077 == 0 for path in (target, db))


def test_registry_read_and_revoke_do_not_create_or_repair_databases(tmp_path):
    path = tmp_path / "missing.sqlite"
    with pytest.raises(KeyRegistryError):
        active_key(path, "short")
    assert main(["--db", str(path), "list"]) != 0
    assert main(["--db", str(path), "revoke", "--name", "unknown"]) != 0
    assert not path.exists()
    for data in (b"", b"not a sqlite registry"):
        path.write_bytes(data)
        with pytest.raises(KeyRegistryError):
            active_key(path, "x" * 32)
        assert path.read_bytes() == data
    with pytest.raises(KeyRegistryError):
        active_key(tmp_path, "x" * 32)


def test_unrelated_sqlite_database_remains_intact(tmp_path):
    db = tmp_path / "existing.db"
    with closing(sqlite3.connect(db)) as connection:
        connection.execute("CREATE TABLE other_table (name TEXT)")
    before = db.read_bytes()
    target = tmp_path / "result.key"
    assert main(["--db", str(db), "issue", "--name", "test", "--no-expiry",
                 "--out", str(target)]) != 0
    assert not target.exists()
    assert db.read_bytes() == before


def test_duplicate_digest_name_and_output_path(tmp_path, capsys):
    db = tmp_path / "registry.sqlite"
    source = tmp_path / "synthetic.key"
    args = ["--db", str(db)]
    source.write_text("x" * 32, encoding="ascii")
    assert main([*args, "import-key", "--name", "a", "--from-file", str(source),
                 "--expires-at", "2000-01-01T00:00:00Z"]) == 0
    assert main([*args, "import-key", "--name", "b", "--from-file", str(source),
                 "--no-expiry"]) != 0
    other = tmp_path / "other.key"
    assert main([*args, "issue", "--name", "a", "--no-expiry", "--out", str(other)]) != 0
    assert not other.exists()
    assert main([*args, "issue", "--name", "b", "--no-expiry", "--out", str(source)]) != 0
    assert source.read_text(encoding="ascii") == "x" * 32
    assert main([*args, "revoke", "--name", "b"]) != 0
    assert main([*args, "list"]) == 0
    output, errors = capsys.readouterr()
    assert output.splitlines()[1:] == ["a\t2000-01-01T00:00:00+00:00\texpired"]
    assert "x" * 32 not in output + errors


@pytest.mark.parametrize("same_name", [True, False])
def test_concurrent_issue(tmp_path, same_name):
    db = tmp_path / "registry.sqlite"
    start = Barrier(2)

    def issue(index):
        name = "shared-name" if same_name else str(index)
        out = tmp_path / (f"{index}.key" if same_name else "shared.key")
        start.wait(timeout=5)
        return main(["--db", str(db), "issue", "--name", name, "--no-expiry",
                     "--out", str(out)])

    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(issue, range(2))) == [0, 1]
    (output,) = tmp_path.glob("*.key")
    assert active_key(db, output.read_text(encoding="ascii").strip())
    with closing(sqlite3.connect(db)) as connection:
        assert connection.execute("SELECT COUNT(*) FROM api_keys").fetchone() == (1,)


@pytest.mark.parametrize(("token", "expiry"), [
    (b"short", "2027-01-01T00:00:00Z"),
    (b"\xff" * 40, "2027-01-01T00:00:00Z"),
    (b"replace-with-a-random-key-at-least-24-chars", "2027-01-01T00:00:00Z"),
    (b"y" * 30, "2027-01-01T00:00:00"),
    (b"z" * 30, "not a timestamp"),
])
def test_invalid_import_fails_without_disclosing_input(tmp_path, capsys, token, expiry):
    path = tmp_path / "key"
    db = tmp_path / "keys.db"
    path.write_bytes(token + b"\n")
    assert main(["--db", str(db), "import-key", "--name", "test", "--from-file",
                 str(path), "--expires-at", expiry]) != 0
    captured = capsys.readouterr()
    assert token not in (captured.out + captured.err).encode()
    assert not db.exists()


def test_direct_file_cli_and_module_entrypoint(tmp_path):
    script = Path(__file__).resolve().parents[1] / "src" / "llm_gateway" / "keys.py"
    db = tmp_path / "keys.sqlite"
    out = tmp_path / "issued.key"
    issue = subprocess.run([sys.executable, "-I", "-S", str(script), "--db", str(db),
                            "issue", "--name", "client", "--no-expiry", "--out", str(out)],
                           capture_output=True, text=True, check=True)
    assert issue.stdout == issue.stderr == ""
    listing = subprocess.run([sys.executable, "-m", "llm_gateway.keys", "--db", str(db), "list"],
                             capture_output=True, text=True, check=True)
    assert listing.stdout == "name\texpires_at\tstatus\nclient\t-\tactive\n"


def test_partial_secret_output_rolls_back_registration(tmp_path, monkeypatch):
    args = ["--db", str(tmp_path / "keys.db")]
    source = tmp_path / "existing.key"
    source.write_text("existing-synthetic-token" * 2, encoding="ascii")
    assert main([*args, "import-key", "--name", "old", "--from-file", str(source),
                 "--no-expiry"]) == 0
    out = tmp_path / "issue.key"
    command = [*args, "issue", "--name", "new", "--no-expiry", "--out", str(out)]

    def fail_fsync(fd):
        raise OSError("disk failure")

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", fail_fsync)
        assert main(command) != 0
    assert not out.exists()
    assert main(command) == 0


def test_argument_error_does_not_echo_accidental_credentials(capsys):
    secret = "accidental-synthetic-token" * 2
    with pytest.raises(SystemExit):
        main(["--db", "unused", "list", secret])
    assert secret not in capsys.readouterr().err
