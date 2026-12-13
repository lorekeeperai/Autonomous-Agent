"""A build or test call ended by the clamped limit tells the model that its
`timeout` was clamped and from what - not only that it timed out. A call that timed out at the limit
it asked for keeps the SDK's text.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

import pytest
from strands.sandbox.errors import SandboxTimeoutError
from strands.sandbox.posix_shell import PosixShellSandbox
from strands.sandbox.types import ExecutionResult, StreamChunk

from autonomous_agent.config import INTEGRATION_LABEL
from autonomous_agent.roles.sandbox import BuildLockedSandbox, ClampedTimeoutError
from autonomous_agent.toolchain import NODE
from tests.unit.test_build_lock import _ledger

BUILD = "cd scratch/repo-a && npm test"


class _Hangs(PosixShellSandbox):
    """An inner sandbox whose every call runs into its deadline."""

    def __init__(self) -> None:
        self.working_dir = "/workspace"

    async def execute_streaming(  # type: ignore[override]
        self,
        command: str,
        *,
        timeout: float | None = None,
        cwd: str | None = None,
        env: Any = None,
        **kw: Any,
    ) -> AsyncGenerator[StreamChunk | ExecutionResult]:
        raise SandboxTimeoutError(timeout)
        yield  # pragma: no cover - makes this an async generator


def _call(tmp_path: Path, command: str, timeout: int) -> Any:
    wrapper = BuildLockedSandbox(
        _Hangs(),
        lock_path=None,
        ledger=_ledger(tmp_path, INTEGRATION_LABEL),
        role=INTEGRATION_LABEL,
        toolchain=NODE,
        max_timeout_s=3600.0,
        build_call_max_s=1200.0,
    )
    tool = next(t for t in wrapper.get_tools() if t.tool_name == "sandbox_shell")
    return asyncio.run(tool._tool_func(command=command, tool_context=None, timeout=timeout))


def test_the_timeout_text_names_the_clamp_and_the_asked_limit(tmp_path: Path) -> None:
    with pytest.raises(SandboxTimeoutError) as caught:
        _call(tmp_path, BUILD, 3100)
    assert isinstance(caught.value, ClampedTimeoutError)
    text = str(caught.value)
    assert text.startswith("Execution timed out after 1200 seconds")
    assert "clamped from the 3100 s asked for" in text
    assert "one build or test call is limited to 1200 s" in text
    assert (caught.value.asked_s, caught.value.limit_s) == (3100, 1200)
    assert len(text.split()) <= 45


def test_a_call_within_the_limit_keeps_the_plain_text(tmp_path: Path) -> None:
    for command, timeout in ((BUILD, 600), ("sleep 5000", 3100)):
        with pytest.raises(SandboxTimeoutError) as caught:
            _call(tmp_path, command, timeout)
        assert not isinstance(caught.value, ClampedTimeoutError)
        assert "clamped" not in str(caught.value)
