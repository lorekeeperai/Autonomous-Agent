"""Parallel integration across repositories.

The integration pass is told to start the suites of independent repositories in one turn, one shell
call each, and to report each under `IntegrationReport.by_repository`; Strands' concurrent tool executor
runs one turn's calls together, the keyed build lock still serialises one repository's builds, and the
pass's sandbox gates its build commands at `developer_concurrency` (`build_width`). The timing tests use
a fake inner sandbox that records start/end order and holds each command on an `asyncio.Event`, so
overlap is observed, not timed.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

from strands.sandbox.posix_shell import PosixShellSandbox
from strands.sandbox.types import ExecutionResult, StreamChunk

from autonomous_agent.config import BUILD_LOCK_FILE, INTEGRATION_LABEL
from autonomous_agent.contracts import IntegrationReport, RepositoryResult
from autonomous_agent.roles.factory import integration_brief
from autonomous_agent.roles.sandbox import locked_sandbox
from autonomous_agent.toolchain import MAVEN, NODE

SENTENCE = (
    "When the tree holds several repositories, start the suites of independent repositories together "
    "— one shell call per repository in the same turn — and report each under `by_repository`."
)
#: How many loop turns a command waiting on a lock or a slot is given to (wrongly) start: the keyed
#: lock is taken in a thread, so each turn is a `to_thread` round trip, not a sleep.
SETTLE_TURNS = 40


class _Inner(PosixShellSandbox):
    """Records the order commands start and end; a command runs until `release` is set, or - when
    `rendezvous` is given - until that many commands are running at once."""

    def __init__(self, rendezvous: int | None = None) -> None:
        self.working_dir = "/workspace"
        self.log: list[tuple[str, str]] = []
        self.running = 0
        self.peak = 0
        self.rendezvous = rendezvous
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
        self.log.append(("start", command))
        self.running += 1
        self.peak = max(self.peak, self.running)
        if self.rendezvous is not None and self.running >= self.rendezvous:
            self.release.set()
        await asyncio.wait_for(self.release.wait(), timeout=10)
        self.running -= 1
        self.log.append(("end", command))
        yield ExecutionResult(stdout=f"ran {command}", stderr="", exit_code=0)


async def _drain(sandbox: Any, command: str) -> None:
    async for _ in sandbox.execute_streaming(command):
        pass


async def _settle() -> None:
    for _ in range(SETTLE_TURNS):
        await asyncio.to_thread(lambda: None)


def _sandbox(tmp_path: Path, inner: _Inner, width: int | None) -> Any:
    return locked_sandbox(
        inner,
        ledger=None,
        role=INTEGRATION_LABEL,
        lock_path=tmp_path / BUILD_LOCK_FILE,
        toolchain=NODE,
        build_width=width,
    )


async def _serial_pair(tmp_path: Path, first: str, second: str, width: int | None) -> _Inner:
    """Start `first`, wait until it runs, start `second`, give it room to (wrongly) start, release."""
    inner = _Inner()
    sandbox = _sandbox(tmp_path, inner, width)
    one = asyncio.create_task(_drain(sandbox, first))
    while not inner.log:
        await asyncio.to_thread(lambda: None)
    two = asyncio.create_task(_drain(sandbox, second))
    await _settle()
    assert inner.running == 1, inner.log
    inner.release.set()
    await asyncio.gather(one, two)
    return inner


def test_by_repository_is_optional_and_round_trips() -> None:
    older: dict[str, Any] = {
        "build_ok": True,
        "tests_passed": 3,
        "tests_failed": 0,
        "status_markdown": "ok",
    }
    assert IntegrationReport.model_validate(older).by_repository == {}
    assert IntegrationReport.model_validate({**older, "by_repository": None}).by_repository == {}
    report = IntegrationReport(
        build_ok=True,
        tests_passed=3,
        tests_failed=0,
        status_markdown="ok",
        by_repository={
            "central-ledger": RepositoryResult(build_ok=True, tests_passed=12),
            "scratch/ml-api-adapter": RepositoryResult(
                build_ok=False, tests_passed=4, tests_failed=1, failures=["a::b::c"]
            ),
        },
    )
    again = IntegrationReport.model_validate_json(report.model_dump_json())
    assert again == report
    assert again.by_repository["scratch/ml-api-adapter"].failures == ["a::b::c"]
    assert RepositoryResult(build_ok=True).tests_failed == 0
    schema = IntegrationReport.model_json_schema()
    assert "by_repository" not in schema.get("required", [])
    assert schema["properties"]["by_repository"].get("description")


def test_brief_tells_the_pass_to_run_repositories_together() -> None:
    for toolchain in (MAVEN, NODE):
        assert SENTENCE in integration_brief(toolchain=toolchain), toolchain.name


def test_two_repositories_build_concurrently(tmp_path: Path) -> None:
    async def scenario() -> _Inner:
        inner = _Inner(rendezvous=2)
        sandbox = _sandbox(tmp_path, inner, 2)
        await asyncio.gather(
            _drain(sandbox, "cd scratch/a && npm test"),
            _drain(sandbox, "cd scratch/b && npm test"),
        )
        return inner

    inner = asyncio.run(scenario())
    assert inner.peak == 2, inner.log
    assert [phase for phase, _ in inner.log[:2]] == ["start", "start"]


def test_one_repository_stays_serial(tmp_path: Path) -> None:
    inner = asyncio.run(
        _serial_pair(tmp_path, "cd scratch/a && npm test", "cd scratch/a && npm run lint", None)
    )
    assert inner.peak == 1
    assert [phase for phase, _ in inner.log] == ["start", "end", "start", "end"]


def test_width_one_serialises_everything(tmp_path: Path) -> None:
    inner = asyncio.run(
        _serial_pair(tmp_path, "cd scratch/a && npm test", "cd scratch/b && npm test", 1)
    )
    assert inner.peak == 1
    assert [phase for phase, _ in inner.log] == ["start", "end", "start", "end"]

    # A command that builds nothing is never gated: it runs beside a held build at width 1.
    async def ungated() -> _Inner:
        inner = _Inner(rendezvous=2)
        sandbox = _sandbox(tmp_path, inner, 1)
        await asyncio.gather(
            _drain(sandbox, "cd scratch/a && npm test"), _drain(sandbox, "cat package.json")
        )
        return inner

    assert asyncio.run(ungated()).peak == 2
