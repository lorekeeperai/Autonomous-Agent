"""Sandbox file writes stay under the kernel's argument limit.

A `sandbox_file_editor` edit of a file near that limit would fail with
`OSError - [Errno 7] Argument list too long: 'docker'`: the SDK writes a
file as one base64 heredoc command and every product shell runs a command as one argument, which Linux
caps at `MAX_ARG_STRLEN` (131,072 bytes). `ChunkedWrite` keeps every command under it.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.roles.sandbox import (
    WRITE_CHUNK_CHARS,
    BuildLockedSandbox,
    ChunkedWrite,
    LocalSandbox,
)

MAX_ARG_STRLEN = 131_072


class _Recording(LocalSandbox):
    """`LocalSandbox` that records every command it runs (the real shell executes it)."""

    def __init__(self, working_dir: str) -> None:
        super().__init__(working_dir=working_dir)
        self.commands: list[str] = []

    async def execute_streaming(self, command: str, **kwargs: Any):  # type: ignore[override]
        self.commands.append(command)
        async for chunk in super().execute_streaming(command, **kwargs):
            yield chunk


def test_exit_criteria_sandbox_chunked_write(tmp_path: Path) -> None:
    assert issubclass(LocalSandbox, ChunkedWrite) and issubclass(BuildLockedSandbox, ChunkedWrite)
    assert WRITE_CHUNK_CHARS == 60_000
    content = os.urandom(400_000)

    # --- 1. a large write through the AgentCore shell round-trips, every command under the limit -----
    local = _Recording(str(tmp_path))
    target = tmp_path / "deep" / "big.bin"
    asyncio.run(local.write_file(str(target), content))
    assert target.read_bytes() == content
    assert len(local.commands) > 2
    assert max(len(c.encode()) for c in local.commands) < MAX_ARG_STRLEN
    assert not (tmp_path / "deep" / "big.bin.aa-b64").exists(), "the temporary is removed"

    # --- 2. the same through the build-locked wrapper every Developer-family agent holds -------------
    inner = _Recording(str(tmp_path))
    locked = BuildLockedSandbox(inner, lock_path=tmp_path / ".aa-build.lock", ledger=None, role="d")
    second = tmp_path / "handler.test.js"
    asyncio.run(locked.write_file(str(second), content))
    assert second.read_bytes() == content
    assert max(len(c.encode()) for c in inner.commands) < MAX_ARG_STRLEN

    # --- 3. a small write is the SDK's single command (after one `[ -d ]` probe) -------------
    small = _Recording(str(tmp_path))
    asyncio.run(small.write_file(str(tmp_path / "s.txt"), b"hello\n"))
    assert (tmp_path / "s.txt").read_bytes() == b"hello\n"
    assert len(small.commands) == 2 and small.commands[0].startswith("[ -d ")

    # --- 4. a failing write raises OSError naming the path and leaves no temporary -------------------
    blocked = tmp_path / "ro"
    blocked.mkdir()
    blocked.chmod(0o500)
    try:
        with pytest.raises(OSError, match="ro/x.bin"):
            asyncio.run(_Recording(str(tmp_path)).write_file(str(blocked / "x.bin"), content))
        assert not (blocked / "x.bin.aa-b64").exists()
    finally:
        blocked.chmod(0o700)
