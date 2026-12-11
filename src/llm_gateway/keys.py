"""SQLite-backed gateway credentials and their local administration CLI."""

from __future__ import annotations

import argparse
import hashlib
import os
import secrets
import sqlite3
import sys
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import NoReturn

_SCHEMA = """
CREATE TABLE api_keys (
    name TEXT PRIMARY KEY NOT NULL,
    digest BLOB NOT NULL UNIQUE CHECK (typeof(digest) = 'blob' AND length(digest) = 32),
    expires_at TEXT,
    revoked INTEGER NOT NULL DEFAULT 0 CHECK (revoked IN (0, 1))
)
"""
_REGISTRY_ID = 0x4C474B31  # LGK1
_PLACEHOLDER = "replace-with-a-random-key-at-least-24-chars"


class KeyRegistryError(Exception):
    """A registry operation failed. Messages are safe to display to operators."""


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        # argparse can echo an unexpected argument that contains a credential.
        super().error("Invalid command arguments. Use --help for usage.")


def _utc(value: datetime) -> datetime:
    if value.utcoffset() is None:
        raise KeyRegistryError("A timestamp must include a UTC offset.")
    try:
        return value.astimezone(UTC)
    except (ValueError, OverflowError):
        raise KeyRegistryError("Invalid timestamp.") from None


def _parse_time(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value)
    except (ValueError, TypeError):
        raise KeyRegistryError("Invalid ISO timestamp.") from None
    return _utc(parsed)


def _valid_token(token: str) -> bool:
    return len(token) >= 24 and token.isascii() and token != _PLACEHOLDER


def _status(revoked: int, expires_at: str | None, now: datetime) -> str:
    if revoked not in (0, 1):
        raise KeyRegistryError("Invalid registry entry.")
    expiry = None if expires_at is None else _parse_time(expires_at)
    if revoked:
        return "revoked"
    if expiry is not None and now >= expiry:
        return "expired"
    return "active"


@contextmanager
def _connection(database: Path, mode: str) -> Iterator[sqlite3.Connection]:
    try:
        if mode == "create":
            try:
                fd = os.open(database, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            except FileExistsError:
                pass
            else:
                os.close(fd)
        uri = database.absolute().as_uri() + ("?mode=ro" if mode == "ro" else "?mode=rw")
        with closing(sqlite3.connect(uri, uri=True)) as connection, connection:
            if mode != "ro":
                connection.execute("BEGIN IMMEDIATE")
            registry_id = connection.execute("PRAGMA application_id").fetchone()[0]
            if registry_id != _REGISTRY_ID:
                if (
                    mode != "create" or registry_id != 0
                    or connection.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
                ):
                    raise KeyRegistryError("Invalid key registry.")
                connection.execute(_SCHEMA)
                connection.execute(f"PRAGMA application_id = {_REGISTRY_ID}")
            yield connection
    except sqlite3.IntegrityError:
        raise KeyRegistryError("The key or its name is already registered.") from None
    except (OSError, sqlite3.Error):
        raise KeyRegistryError("Could not access the key registry or key file.") from None


def active_key(database: Path, token: str, *, now: datetime | None = None) -> bool:
    """Check the current registry using a fresh read-only connection."""
    digest = hashlib.sha256(token.encode("ascii")).digest() if _valid_token(token) else None
    with _connection(database, "ro") as connection:
        row = connection.execute(
            "SELECT revoked, expires_at FROM api_keys WHERE digest = ?", (digest,),
        ).fetchone()
        instant = datetime.now(UTC) if now is None else _utc(now)
        return row is not None and _status(row[0], row[1], instant) == "active"


def _register(
    database: Path, name: str, expires_at: str | None, token: str, out: Path | None = None,
) -> None:
    if not (name and name == name.strip() and name.isprintable() and len(name) <= 128):
        raise KeyRegistryError("Use a printable key name of 1 to 128 characters.")
    if not _valid_token(token):
        raise KeyRegistryError("A key must contain at least 24 ASCII characters.")
    expiry = None if expires_at is None else _parse_time(expires_at).isoformat()
    digest = hashlib.sha256(token.encode("ascii")).digest()
    created_output = False
    try:
        with _connection(database, "create") as connection:
            connection.execute(
                "INSERT INTO api_keys (name, digest, expires_at) VALUES (?, ?, ?)",
                (name, digest, expiry),
            )
            if out is not None:
                try:
                    fd = os.open(out, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                except FileExistsError:
                    raise KeyRegistryError("The output file already exists.") from None
                created_output = True
                with os.fdopen(fd, "wb") as stream:
                    stream.write(token.encode("ascii") + b"\n")
                    stream.flush()
                    os.fsync(stream.fileno())
    except BaseException:
        if created_output and out is not None:
            out.unlink(missing_ok=True)
        raise


def _admin(args: argparse.Namespace) -> None:
    if args.command == "issue":
        _register(args.db, args.name, args.expires_at, secrets.token_urlsafe(32), args.out)
    elif args.command == "import-key":
        try:
            token = args.from_file.read_text(encoding="ascii").strip()
        except (UnicodeError, OSError):
            raise KeyRegistryError("Could not read an ASCII key from the input file.") from None
        _register(args.db, args.name, args.expires_at, token)
    elif args.command == "revoke":
        with _connection(args.db, "rw") as connection:
            result = connection.execute(
                "UPDATE api_keys SET revoked = 1 WHERE name = ?", (args.name,),
            )
            if result.rowcount != 1:
                raise KeyRegistryError("Unknown key name.")
    else:
        with _connection(args.db, "ro") as connection:
            rows = connection.execute(
                "SELECT name, expires_at, revoked FROM api_keys ORDER BY name",
            )
            now = datetime.now(UTC)
            print("name\texpires_at\tstatus")
            for name, expiry, revoked in rows:
                print(name, expiry or "-", _status(revoked, expiry, now), sep="\t")


def main(argv: Sequence[str] | None = None) -> int:
    parser = _ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True, type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("issue", "import-key"):
        action = commands.add_parser(command)
        action.add_argument("--name", required=True)
        expiry = action.add_mutually_exclusive_group(required=True)
        expiry.add_argument("--expires-at", metavar="ISO_TIMESTAMP")
        expiry.add_argument("--no-expiry", action="store_true")
        action.add_argument(
            "--out" if command == "issue" else "--from-file", type=Path, required=True,
        )
    commands.add_parser("list")
    commands.add_parser("revoke").add_argument("--name", required=True)
    args = parser.parse_args(argv)
    try:
        _admin(args)
    except KeyRegistryError as error:
        print(str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
