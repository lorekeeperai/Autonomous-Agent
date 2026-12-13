"""One build or test call of the integration pass is limited by a setting well under
the pass's shell window; a larger requested `timeout` is clamped, the result says so
(`timeout_clamped_from`) and the trace holds one `shell_timeout`/`clamped` event. A call that is no
build, a Developer child's limit and the pass's window are not affected.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

import pytest
from strands.sandbox.posix_shell import PosixShellSandbox
from strands.sandbox.types import ExecutionResult, StreamChunk

from autonomous_agent.config import (
    DEFAULT_CHILD_SHELL_TIMEOUT_S,
    DEFAULT_INTEGRATION_CALL_MAX_S,
    DEFAULT_INTEGRATION_SHELL_TIMEOUT_S,
    INTEGRATION_CALL_MAX_ENV,
    INTEGRATION_LABEL,
    Settings,
)
from autonomous_agent.ledger import read_trace
from autonomous_agent.roles.sandbox import (
    PHASE_CLAMPED,
    TIMEOUT_CLAMPED_KEY,
    TRACE_NODE_SHELL_TIMEOUT,
    BuildLockedSandbox,
)
from autonomous_agent.toolchain import NODE
from tests.unit.test_build_lock import _ledger

BUILD = "cd scratch/repo-a && npm test"


class _Inner(PosixShellSandbox):
    def __init__(self) -> None:
        self.working_dir = "/workspace"
        self.timeouts: list[float | None] = []

    async def execute_streaming(  # type: ignore[override]
        self,
        command: str,
        *,
        timeout: float | None = None,
        cwd: str | None = None,
        env: Any = None,
        **kw: Any,
    ) -> AsyncGenerator[StreamChunk | ExecutionResult]:
        self.timeouts.append(timeout)
        yield ExecutionResult(stdout="ran", stderr="", exit_code=0)


def _wrapper(inner: _Inner, ledger: Any, **kw: Any) -> BuildLockedSandbox:
    return BuildLockedSandbox(
        inner, lock_path=None, ledger=ledger, role=INTEGRATION_LABEL, toolchain=NODE, **kw
    )


async def _shell(wrapper: BuildLockedSandbox, command: str, timeout: int) -> dict[str, Any]:
    tool = next(t for t in wrapper.get_tools() if t.tool_name == "sandbox_shell")
    function = tool._tool_func  # type: ignore[attr-defined]
    result: dict[str, Any] = await function(command=command, tool_context=None, timeout=timeout)
    return result


def test_a_larger_request_is_clamped_and_the_result_says_so(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, INTEGRATION_LABEL)
    inner = _Inner()
    wrapper = _wrapper(inner, ledger, max_timeout_s=3600.0, build_call_max_s=1200.0)

    async def scenario() -> list[dict[str, Any]]:
        return [
            await _shell(wrapper, BUILD, 3100),  # over the limit: clamped
            await _shell(wrapper, BUILD, 600),  # under it: not clamped
            await _shell(wrapper, "sleep 5; ls", 3100),  # no build: the window alone
        ]

    over, under, plain = asyncio.run(scenario())
    assert inner.timeouts == [1200.0, 600, 3100]
    assert over[TIMEOUT_CLAMPED_KEY] == 3100
    payload = json.loads(over["content"][0]["text"])
    # The shell compaction reads a payload of exactly these two keys: the note is a line of `error`.
    assert set(payload) == {"output", "error"} and payload["output"] == "ran"
    assert "timeout clamped from 3100 s to 1200 s" in payload["error"]
    for result in (under, plain):
        assert TIMEOUT_CLAMPED_KEY not in result
        assert json.loads(result["content"][0]["text"]) == {"output": "ran", "error": ""}
    (event,) = [e for e in read_trace(ledger) if e["node"] == TRACE_NODE_SHELL_TIMEOUT]
    assert event["phase"] == PHASE_CLAMPED and event["role"] == INTEGRATION_LABEL
    assert event[TIMEOUT_CLAMPED_KEY] == 3100 and event["timeout_s"] == 1200
    assert event["command"] == BUILD
    shell = next(t for t in wrapper.get_tools() if t.tool_name == "sandbox_shell")
    assert "one build or test call is limited to 1200 s" in str(shell.tool_spec["description"])


def test_a_childs_limit_and_the_window_are_unchanged(tmp_path: Path) -> None:
    """A wrapper built with no call limit - a child's, with its 900 s cap - clamps to its cap
    and says nothing; the pass's window still bounds a call that is no build."""
    inner = _Inner()
    child = _wrapper(inner, None, max_timeout_s=float(DEFAULT_CHILD_SHELL_TIMEOUT_S))

    async def scenario() -> dict[str, Any]:
        return await _shell(child, BUILD, 3100)

    result = asyncio.run(scenario())
    assert inner.timeouts == [DEFAULT_CHILD_SHELL_TIMEOUT_S]
    assert TIMEOUT_CLAMPED_KEY not in result
    shell = next(t for t in child.get_tools() if t.tool_name == "sandbox_shell")
    assert "one build or test call" not in str(shell.tool_spec["description"])


def test_the_setting_and_its_wiring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from autonomous_agent.ledger import new_run
    from autonomous_agent.roles import factory
    from autonomous_agent.roles.factory import build_roles
    from tests.unit.test_roles import _docker_sandbox, _refuse_to_build_a_container, _settings

    def settings(**env: str) -> Settings:
        return Settings.from_env(
            {"LOREKEEPER_PYTHON": "/x", "AA_CONFIG": str(tmp_path / "absent.toml"), **env}
        )

    assert INTEGRATION_CALL_MAX_ENV == "AA_INTEGRATION_CALL_MAX_S"
    assert DEFAULT_INTEGRATION_CALL_MAX_S == 1200 < DEFAULT_INTEGRATION_SHELL_TIMEOUT_S
    assert settings().integration_call_max_s == 1200
    assert settings(AA_INTEGRATION_CALL_MAX_S="900").integration_call_max_s == 900
    toml = tmp_path / "aa.toml"
    toml.write_text('lorekeeper_python = "/x"\nintegration_call_max_s = 1500\n', encoding="utf-8")
    assert settings(AA_CONFIG=str(toml)).integration_call_max_s == 1500
    with pytest.raises(ValueError, match="AA_INTEGRATION_CALL_MAX_S"):
        settings(AA_INTEGRATION_CALL_MAX_S="0")
    toml.write_text('lorekeeper_python = "/x"\nintegration_call_max_s = true\n', encoding="utf-8")
    with pytest.raises(ValueError, match="integration_call_max_s in the config file"):
        settings(AA_CONFIG=str(toml))

    monkeypatch.setattr(factory, "build_sandbox", _refuse_to_build_a_container)
    wired = _settings(tmp_path, AA_IMPLEMENT_CODE="1", AA_INTEGRATION_CALL_MAX_S="700")
    roles = build_roles(
        wired, lorekeeper_tools=[], ledger=new_run(wired, "w1"), sandbox=_docker_sandbox()
    )
    assert roles.integration is not None
    assert roles.integration.sandbox.build_call_max_s == 700
    assert roles.integration.sandbox.max_timeout_s == DEFAULT_INTEGRATION_SHELL_TIMEOUT_S
    child = roles.developer_factory("S-1", writes_under=["a/src"]).sandbox
    assert child.build_call_max_s is None
    assert child.max_timeout_s == DEFAULT_CHILD_SHELL_TIMEOUT_S
