"""Chunked write uses a unique temp file.

Two `sandbox_file_editor` writes of one large file in one turn (parallel tool use) must not share a
temporary: with a fixed `<path>.aa-b64` the first write's final `base64 -d … && rm -f` deletes it
before the second decodes, so the second result reads `base64: …aa-b64: No such file`, and
appended chunks of the two writes can mix. Each call has its own `<path>.aa-b64.<uuid4 hex>`, and
writes of one path are serialised.
"""

from __future__ import annotations

import asyncio
import os
import re
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.roles.sandbox import WRITE_CHUNK_CHARS, BuildLockedSandbox, LocalSandbox

_TEMP = re.compile(r"\.aa-b64(?:\.[0-9a-f]{32})?")


class _Recording(LocalSandbox):
    """`LocalSandbox` that records every command and yields to the loop before each one, so two
    concurrent writes interleave their steps exactly as parallel tool calls do."""

    def __init__(self, working_dir: str) -> None:
        super().__init__(working_dir=working_dir)
        self.commands: list[str] = []

    async def execute_streaming(self, command: str, **kwargs: Any) -> AsyncGenerator[Any]:  # type: ignore[override]
        self.commands.append(command)
        await asyncio.sleep(0)
        async for chunk in super().execute_streaming(command, **kwargs):
            yield chunk


def _temps(commands: list[str]) -> set[str]:
    return {m.group(0) for c in commands for m in _TEMP.finditer(c)}


def test_two_concurrent_writes_use_distinct_temps(tmp_path: Path) -> None:
    first, second = os.urandom(200_000), os.urandom(200_000)
    assert len(first) * 4 // 3 > WRITE_CHUNK_CHARS
    sandbox = _Recording(str(tmp_path))
    target = tmp_path / "pkg" / "big.test.js"

    async def both() -> list[BaseException | None]:
        return list(
            await asyncio.gather(
                sandbox.write_file(str(target), first),
                sandbox.write_file(str(target), second),
                return_exceptions=True,
            )
        )

    results = asyncio.run(both())
    assert results == [None, None], results  # no "aa-b64: No such file"
    assert target.read_bytes() in (first, second), "one payload intact, not a mix"
    temps = _temps(sandbox.commands)
    assert len(temps) == 2 and all(len(t) > len(".aa-b64") for t in temps), temps
    assert not list(target.parent.glob("*.aa-b64*")), "every temporary is removed"


def test_exit_criteria_chunked_write_unique_temp(tmp_path: Path) -> None:
    content = os.urandom(150_000)

    # --- 1. sequential writes of one path: a fresh temporary per call -------------------------------
    sandbox = _Recording(str(tmp_path))
    target = tmp_path / "a.bin"
    asyncio.run(sandbox.write_file(str(target), content))
    first = _temps(sandbox.commands)
    sandbox.commands.clear()
    asyncio.run(sandbox.write_file(str(target), content))
    second = _temps(sandbox.commands)
    assert len(first) == 1 and len(second) == 1 and first != second
    assert target.read_bytes() == content

    # --- 2. concurrent writes through the build-locked wrapper (the Developer's sandbox) -----------
    inner = _Recording(str(tmp_path))
    locked = BuildLockedSandbox(inner, lock_path=tmp_path / ".aa-build.lock", ledger=None, role="d")
    other = os.urandom(150_000)
    shared = tmp_path / "shared.bin"

    async def both() -> list[BaseException | None]:
        return list(
            await asyncio.gather(
                locked.write_file(str(shared), content),
                locked.write_file(str(shared), other),
                return_exceptions=True,
            )
        )

    assert asyncio.run(both()) == [None, None]
    assert shared.read_bytes() in (content, other)

    # --- 3. a failing step removes the call's temporary --------------------------------------------
    blocked = tmp_path / "ro"
    blocked.mkdir()
    blocked.chmod(0o500)
    try:
        with pytest.raises(OSError, match="ro/x.bin"):
            asyncio.run(_Recording(str(tmp_path)).write_file(str(blocked / "x.bin"), content))
        assert not list(blocked.glob("*.aa-b64*"))
    finally:
        blocked.chmod(0o700)

    # --- 4. an exception raised by execute itself still removes the temporary ----------------------
    class _Boom(_Recording):
        calls = 0

        async def execute_streaming(self, command: str, **kwargs: Any) -> AsyncGenerator[Any]:  # type: ignore[override]
            type(self).calls += 1
            if type(self).calls == 2:  # the first chunk append
                raise RuntimeError("transport lost")
            async for chunk in super().execute_streaming(command, **kwargs):
                yield chunk

    boom = _Boom(str(tmp_path))
    lost = tmp_path / "lost.bin"
    with pytest.raises(RuntimeError, match="transport lost"):
        asyncio.run(boom.write_file(str(lost), content))
    assert not list(tmp_path.glob("lost.bin.aa-b64*"))
