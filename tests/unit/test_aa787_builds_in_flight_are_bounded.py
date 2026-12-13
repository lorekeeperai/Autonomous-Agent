"""A bound on the builds and test runs in flight at once across repository keys.

The keyed build lock lets builds of different repositories run together. A slot is one more byte
range of the lock file, taken after the keys and released with them, so the bound holds across the
sandboxes of one process and across processes alike. The tests use a fake inner sandbox that holds
each command on an `asyncio.Event`, so overlap is observed, not timed.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

import pytest
from strands.sandbox.posix_shell import PosixShellSandbox
from strands.sandbox.types import ExecutionResult, StreamChunk

from autonomous_agent.config import (
    BUILD_LOCK_FILE,
    MAX_CONCURRENT_BUILDS_ENV,
    Settings,
    default_max_concurrent_builds,
)
from autonomous_agent.roles import sandbox as sandbox_module
from autonomous_agent.roles.sandbox import PHASE_RELEASED, PHASE_WAITED, locked_sandbox
from autonomous_agent.toolchain import NODE
from tests.unit.test_build_lock import _events, _ledger

ROLE = "developer[integration]"
SETTLE_TURNS = 40


class _Inner(PosixShellSandbox):
    """Counts the commands running at once; each runs until `release` is set."""

    def __init__(self) -> None:
        self.working_dir = "/workspace"
        self.running = 0
        self.peak = 0
        self.started: list[str] = []
        self.release = asyncio.Event()

    async def execute_streaming(  # type: ignore[override]
        self,
        command: str,
        *,
        timeout: float | None = None,
        cwd: str | None = None,
        env: Any = None,
        **kw: Any,
    ) -> AsyncGenerator[StreamChunk | ExecutionResult]:
        self.started.append(command)
        self.running += 1
        self.peak = max(self.peak, self.running)
        await asyncio.wait_for(self.release.wait(), timeout=10)
        self.running -= 1
        yield ExecutionResult(stdout="ok", stderr="", exit_code=0)


async def _drain(sandbox: Any, command: str) -> None:
    async for _ in sandbox.execute_streaming(command):
        pass


async def _settle() -> None:
    for _ in range(SETTLE_TURNS):
        await asyncio.to_thread(lambda: None)


def _command(index: int) -> str:
    return f"cd scratch/repo-{index} && npm test"


def test_more_builds_than_the_bound_run_at_most_the_bound_at_a_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Five repositories' suites started in one turn under a bound of two: two run, three wait holding
    their keys; when the first two end the rest run, and the events carry the slot wait and the bound.
    """
    monkeypatch.setattr(sandbox_module, "SLOT_POLL_S", 0.01)
    ledger = _ledger(tmp_path, ROLE)

    async def scenario() -> _Inner:
        inner = _Inner()
        # One wrapper per call, as separate agents (and separate processes) hold separate handles.
        tasks = [
            asyncio.create_task(
                _drain(
                    locked_sandbox(
                        inner,
                        ledger=ledger,
                        role=ROLE,
                        lock_path=tmp_path / BUILD_LOCK_FILE,
                        toolchain=NODE,
                        max_builds=2,
                    ),
                    _command(index),
                )
            )
            for index in range(5)
        ]
        await _settle()
        assert inner.running == 2, inner.started
        assert inner.peak == 2
        inner.release.set()
        await asyncio.gather(*tasks)
        return inner

    inner = asyncio.run(scenario())
    assert len(inner.started) == 5
    assert inner.peak == 2
    released = _events(ledger, PHASE_RELEASED)
    assert len(released) == 5
    assert all(event["max_builds"] == 2 for event in released)
    assert sorted(event["slot_waited_s"] > 0 for event in released) == [
        False,
        False,
        True,
        True,
        True,
    ]
    # A wait for a slot is a `waited` event too, with no key wait on it.
    waited = _events(ledger, PHASE_WAITED)
    assert len(waited) == 3
    assert all(event["waited_s"] == 0 and event["slot_waited_s"] > 0 for event in waited)


def test_one_build_alone_is_unchanged(tmp_path: Path) -> None:
    """One build under a bound takes a free slot at once: no wait, no `waited` event; a wrapper built
    with no bound records neither field."""
    ledger = _ledger(tmp_path, ROLE)

    async def scenario(max_builds: int | None) -> None:
        inner = _Inner()
        inner.release.set()
        wrapper = locked_sandbox(
            inner,
            ledger=ledger,
            role=ROLE,
            lock_path=tmp_path / BUILD_LOCK_FILE,
            toolchain=NODE,
            max_builds=max_builds,
        )
        await _drain(wrapper, _command(0))
        await _drain(wrapper, "ls")

    asyncio.run(scenario(1))
    asyncio.run(scenario(None))
    bounded, unbounded = _events(ledger, PHASE_RELEASED)
    assert bounded["slot_waited_s"] == 0 and bounded["max_builds"] == 1
    assert "slot_waited_s" not in unbounded and "max_builds" not in unbounded
    assert _events(ledger, PHASE_WAITED) == []


def test_a_whole_tree_build_takes_a_slot_on_its_own_handle(tmp_path: Path) -> None:
    """The whole-tree range covers the slot bytes; the holder's own slot is not a wait on itself."""
    ledger = _ledger(tmp_path, ROLE)

    async def scenario() -> None:
        inner = _Inner()
        inner.release.set()
        wrapper = locked_sandbox(
            inner,
            ledger=ledger,
            role=ROLE,
            lock_path=tmp_path / BUILD_LOCK_FILE,
            toolchain=NODE,
            max_builds=1,
        )
        await asyncio.wait_for(_drain(wrapper, "cd scratch && npm test"), timeout=5)

    asyncio.run(scenario())
    (event,) = _events(ledger, PHASE_RELEASED)
    assert event["key"] == "*" and event["slot_waited_s"] == 0


def test_the_setting_is_derived_from_the_cores_and_validated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def settings(**env: str) -> Settings:
        return Settings.from_env(
            {"LOREKEEPER_PYTHON": "/x", "AA_CONFIG": str(tmp_path / "absent.toml"), **env}
        )

    assert MAX_CONCURRENT_BUILDS_ENV == "AA_MAX_CONCURRENT_BUILDS"
    # The formula: half the cores this process may run on, at least 1.
    assert [default_max_concurrent_builds(cores) for cores in (1, 2, 3, 8, 16)] == [1, 1, 1, 4, 8]
    assert default_max_concurrent_builds() >= 1
    assert settings().max_concurrent_builds == default_max_concurrent_builds()
    assert settings(AA_MAX_CONCURRENT_BUILDS="3").max_concurrent_builds == 3
    toml = tmp_path / "aa.toml"
    toml.write_text('lorekeeper_python = "/x"\nmax_concurrent_builds = 6\n', encoding="utf-8")
    assert settings(AA_CONFIG=str(toml)).max_concurrent_builds == 6
    assert settings(AA_CONFIG=str(toml), AA_MAX_CONCURRENT_BUILDS="2").max_concurrent_builds == 2
    with pytest.raises(ValueError, match="AA_MAX_CONCURRENT_BUILDS"):
        settings(AA_MAX_CONCURRENT_BUILDS="0")
    toml.write_text('lorekeeper_python = "/x"\nmax_concurrent_builds = true\n', encoding="utf-8")
    with pytest.raises(ValueError, match="max_concurrent_builds in the config file"):
        settings(AA_CONFIG=str(toml))


def test_every_developer_family_agent_shares_the_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autonomous_agent.ledger import new_run
    from autonomous_agent.roles import factory
    from autonomous_agent.roles.factory import build_roles
    from tests.unit.test_roles import _docker_sandbox, _refuse_to_build_a_container, _settings

    monkeypatch.setattr(factory, "build_sandbox", _refuse_to_build_a_container)
    settings = _settings(tmp_path, AA_IMPLEMENT_CODE="1", AA_MAX_CONCURRENT_BUILDS="3")
    roles = build_roles(
        settings, lorekeeper_tools=[], ledger=new_run(settings, "w1"), sandbox=_docker_sandbox()
    )
    assert roles.integration is not None
    assert roles.integration.sandbox.max_builds == 3
    assert roles.developer_factory("S-1", writes_under=["a/src"]).sandbox.max_builds == 3
