"""A sandbox command is bounded in-process.

A `sandbox_shell` call such as `(server &) ; sleep 1.5; probe` can outlive its timeout:
the SDK's `_stream_process` kills the process group at the deadline only while `sh` is alive
(`if proc.returncode is None`); once `sh` exits, a backgrounded child still holding stdout keeps the
reader waiting for an EOF that never comes. A `timeout -k 5 N sh -c` wrapper alone does not help there
(GNU `timeout` returns as soon as `sh` does), so `LocalSandbox` keeps its own deadline that kills the
group whatever `sh`'s state, and the host path's `DockerSandbox` commands carry the `timeout` wrapper so
the in-container processes `docker exec` leaves behind are reaped too.
"""

from __future__ import annotations

import asyncio
import os
import shlex
import time
from pathlib import Path
from typing import Any

import pytest
from strands.sandbox.docker import DockerSandbox
from strands.sandbox.errors import SandboxTimeoutError
from strands.sandbox.types import ExecutionResult, StreamChunk

from autonomous_agent.roles import sandbox as sandbox_module
from autonomous_agent.roles.sandbox import (
    CONTAINER_TIMEOUT_GRACE_S,
    BuildLockedSandbox,
    LocalSandbox,
    container_bounded_command,
)


async def _collect(stream: Any) -> list[Any]:
    return [chunk async for chunk in stream]


def _gone(pid: int, within_s: float = 3.0) -> bool:
    deadline = time.monotonic() + within_s
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


def test_a_backgrounded_child_cannot_outlive_the_timeout(tmp_path: Path) -> None:
    pidfile = tmp_path / "child.pid"
    # The child is bounded at 20 s, so the test ends either way; it holds stdout after `sh` exits.
    command = f"(sh -c 'echo $$ > {pidfile}; exec sleep 20' &) ; echo hi"
    local = LocalSandbox(str(tmp_path))
    chunks: list[Any] = []

    async def run() -> None:
        async for chunk in local.execute_streaming(command, timeout=2):
            chunks.append(chunk)

    started = time.monotonic()
    with pytest.raises(SandboxTimeoutError):
        asyncio.run(run())
    elapsed = time.monotonic() - started
    assert elapsed < 8, f"the call outlived its 2 s timeout: {elapsed:.1f} s"
    assert any(isinstance(c, StreamChunk) and "hi" in c.data for c in chunks)
    assert _gone(int(pidfile.read_text().strip())), "the stray child is killed with the group"


def test_no_timeout_runs_unwrapped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, list[str], float | None]] = []
    real = sandbox_module._stream_process

    async def spy(program: str, args: list[str], **kwargs: Any) -> Any:
        calls.append((program, list(args), kwargs.get("timeout")))
        async for chunk in real(program, args, **kwargs):
            yield chunk

    monkeypatch.setattr(sandbox_module, "_stream_process", spy)
    local = LocalSandbox(str(tmp_path))
    out = asyncio.run(_collect(local.execute_streaming("echo hi")))
    result = out[-1]
    assert isinstance(result, ExecutionResult) and result.exit_code == 0 and "hi" in result.stdout
    assert calls == [("sh", ["-c", f"cd {shlex.quote(str(tmp_path))} && echo hi"], None)]
    # A fast bounded call ends normally, with its exit code and output.
    bounded = asyncio.run(_collect(local.execute_streaming("echo bye; exit 3", timeout=5)))
    assert isinstance(bounded[-1], ExecutionResult) and bounded[-1].exit_code == 3
    assert "bye" in bounded[-1].stdout


class _CapturingDocker(DockerSandbox):
    """A `DockerSandbox` that records the command instead of running `docker exec`."""

    def __init__(self) -> None:
        super().__init__("aa-test-container", working_dir="/workspace")
        self.seen: list[tuple[str, float | None]] = []

    async def execute_streaming(  # type: ignore[override]
        self, command: str, *, timeout: float | None = None, **kwargs: Any
    ) -> Any:
        self.seen.append((command, timeout))
        yield ExecutionResult(exit_code=0, stdout="", stderr="")


def test_exit_criteria_sandbox_timeout_wrapper(tmp_path: Path) -> None:
    # --- 1. the wrapper: `timeout -k 5 <int> sh -c <quoted>`, None unwrapped -------------------------
    assert container_bounded_command("echo 'a b'", None) == "echo 'a b'"
    wrapped = container_bounded_command("echo 'a b'", 89.2)
    quoted = shlex.quote("echo 'a b'")
    assert wrapped == f"timeout -k 5 {90 + CONTAINER_TIMEOUT_GRACE_S} sh -c {quoted}"
    assert shlex.split(wrapped)[-1] == "echo 'a b'"

    # --- 2. the Docker path through the build-locked wrapper carries it ----------------------------
    docker = _CapturingDocker()
    locked = BuildLockedSandbox(docker, lock_path=None, ledger=None, role="d")
    asyncio.run(_collect(locked.execute_streaming("make probe", timeout=90)))
    asyncio.run(_collect(locked.execute_streaming("make probe")))
    assert docker.seen == [
        (f"timeout -k 5 {90 + CONTAINER_TIMEOUT_GRACE_S} sh -c 'make probe'", 90),
        ("make probe", None),
    ]

    # --- 3. no double wrapping: a local inner bounds itself, the command reaches it as given ------------
    class _Recording(LocalSandbox):
        def __init__(self, working_dir: str) -> None:
            super().__init__(working_dir=working_dir)
            self.commands: list[str] = []

        async def execute_streaming(self, command: str, **kwargs: Any) -> Any:  # type: ignore[override]
            self.commands.append(command)
            async for chunk in super().execute_streaming(command, **kwargs):
                yield chunk

    inner = _Recording(str(tmp_path))
    locked_local = BuildLockedSandbox(inner, lock_path=None, ledger=None, role="d")
    asyncio.run(_collect(locked_local.execute_streaming("echo hi", timeout=5)))
    assert inner.commands == ["echo hi"]
