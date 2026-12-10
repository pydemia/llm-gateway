"""Exercise the Windows runner with native processes and inherited pipes."""

from __future__ import annotations

import asyncio
import ctypes
import json
import sys
from ctypes import wintypes
from pathlib import Path

import pytest

from llm_gateway.protocol import GatewayError, prepare_chat
from llm_gateway.runner import CodexRunner

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="requires Windows Job Objects")

_MODEL = "test-codex-model"


def _assert_process_stopped(pid: int) -> None:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    open_process = kernel32.OpenProcess
    open_process.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    open_process.restype = wintypes.HANDLE
    wait_for_exit = kernel32.WaitForSingleObject
    wait_for_exit.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    wait_for_exit.restype = wintypes.DWORD
    close_handle = kernel32.CloseHandle
    close_handle.argtypes = [wintypes.HANDLE]
    close_handle.restype = wintypes.BOOL

    handle = open_process(0x00100000, False, pid)  # SYNCHRONIZE
    if not handle:
        assert ctypes.get_last_error() == 87  # ERROR_INVALID_PARAMETER: PID no longer exists
        return
    try:
        assert wait_for_exit(handle, 2000) == 0  # WAIT_OBJECT_0
    finally:
        close_handle(handle)


@pytest.mark.parametrize("outcome", ["completed", "timeout", "cancelled"])
async def test_windows_runner_cleans_up_child_processes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str,
) -> None:
    native_python = sys._base_executable
    pids = tmp_path / "pids.json"
    binary_script = tmp_path / "fake_codex.py"
    binary_script.write_text(
        """
import json
import os
import subprocess
import sys
import time
from pathlib import Path

pids, outcome = Path(sys.argv[1]), sys.argv[2]
assert all(os.environ.get(name) for name in ('SYSTEMROOT', 'USERPROFILE', 'APPDATA', 'TEMP'))
assert 'LOCAL_CODEX_GATEWAY_API_KEY' not in os.environ
assert 'OPENAI_API_KEY' not in os.environ
assert sys.stdin.read()
child = subprocess.Popen(
    [sys.executable, '-c', 'import time; time.sleep(120)'],
    stdin=subprocess.DEVNULL, stdout=sys.stdout, stderr=sys.stderr,
)
pid_staging = pids.with_suffix('.tmp')
pid_staging.write_text(json.dumps([os.getpid(), child.pid]), encoding='utf-8')
pid_staging.replace(pids)
if outcome == 'completed':
    print(json.dumps({'type': 'item.completed', 'item': {
        'type': 'agent_message', 'text': 'native fixture response',
    }}))
    print(json.dumps({'type': 'turn.completed'}))
else:
    time.sleep(120)
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("LOCAL_CODEX_GATEWAY_API_KEY", "test-only")
    monkeypatch.setenv("OPENAI_API_KEY", "test-only")
    runner = CodexRunner(
        binary=native_python, model=_MODEL, effort="low",
        timeout_seconds=3 if outcome == "timeout" else 10,
    )
    monkeypatch.setattr(runner, "command", lambda *_args, **_kwargs: [
        native_python, "-I", str(binary_script), str(pids), outcome,
    ])

    prepared = prepare_chat(
        {"model": _MODEL, "messages": [{"role": "user", "content": "hello"}]},
        model=_MODEL, effort="low",
    )
    if outcome == "completed":
        assert (await runner(prepared)).text == "native fixture response"
    elif outcome == "timeout":
        with pytest.raises(GatewayError) as captured:
            await runner(prepared)
        assert captured.value.code == "codex_timeout"
    else:
        task = asyncio.create_task(runner(prepared))
        try:
            # The external fixture publishes readiness by renaming this file.
            async with asyncio.timeout(5):
                while not pids.exists():  # noqa: ASYNC110
                    await asyncio.sleep(0.02)
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    for pid in json.loads(pids.read_text(encoding="utf-8")):
        await asyncio.to_thread(_assert_process_stopped, pid)
