"""Under `agent_backend = "agentcore"` the
Developer-child and researcher widths are unbounded - every ready child and every research job starts at
once - while the configured caps are parsed and validated and the `docker` backend keeps them.

What is driven here is the contract `nodes/dev_pool.py` builds on:
`config.UNBOUNDED`, the two `Settings` properties, `config.width_label`, `dispatcher.concurrency_gate` /
`dispatcher.Unbounded`, the gates a `ContainerDispatcher` builds per kind, and `research_dispatch.dispatch`
over an unbounded gate - whose record carries the word `unbounded`, never a number.

**Every runner and researcher here is a stand-in**: constructing a `ContainerDispatcher` touches no process,
and the researchers are coroutines that count themselves in and out of a shared tally, so "every job in
flight at once" is a measurement, not a reading of the source. No docker, no model, no network.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.agent_protocol import KIND_CHILD, KIND_PREFLIGHT, KIND_RESEARCHER, KIND_ROLE
from autonomous_agent.config import (
    AGENT_BACKEND_ENV,
    BACKEND_AGENTCORE,
    BACKEND_DOCKER,
    MAX_CONCURRENT_DEVELOPERS_ENV,
    MAX_CONCURRENT_RESEARCHERS_ENV,
    UNBOUNDED,
    Settings,
    width_label,
)
from autonomous_agent.dispatcher import ContainerDispatcher, Unbounded, concurrency_gate
from autonomous_agent.grounding.research import (
    PHASE_DISPATCH,
    RESEARCH_KEY,
    RESEARCH_NODE,
    ResearchDigest,
)
from autonomous_agent.grounding.research_dispatch import dispatch
from autonomous_agent.ledger import RunLedger, new_run

pytestmark = pytest.mark.unit


# --- the harness --------------------------------------------------------------------------------


def _env(tmp_path: Path, **extra: str) -> dict[str, str]:
    """Both configuration sources pinned, so the checkout's own `autonomous_agent.toml` decides nothing."""
    return {
        "LOREKEEPER_PYTHON": "/tmp/py",
        "AA_CONFIG": str(tmp_path / "absent.toml"),
        "AA_RUNS_DIR": str(tmp_path / "runs"),
        "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
        "AA_AUTHORITY_MODEL": "a-model",
        "AA_IMPLEMENTER_MODEL": "i-model",
        **extra,
    }


def _settings(tmp_path: Path, backend: str, **extra: str) -> Settings:
    return Settings.from_env(_env(tmp_path, **{AGENT_BACKEND_ENV: backend}, **extra))


class NeverRunner:
    """`dispatcher.Runner`'s shape; fails loudly if anything is launched - nothing here launches."""

    async def start(self, argv: Sequence[str]) -> Any:
        raise AssertionError(f"no process may start in this test: {argv!r}")

    def output(self, argv: Sequence[str]) -> tuple[int, str]:
        raise AssertionError(f"no process may run in this test: {argv!r}")


class Tally:
    """How many stand-in researchers are in flight right now, and the most there ever were."""

    def __init__(self) -> None:
        self.live = 0
        self.peak = 0
        self.release = asyncio.Event()


class Result:
    """Just enough of `AgentResult`: the forced structured output."""

    def __init__(self, digest: ResearchDigest) -> None:
        self.structured_output = digest


class Researcher:
    """A researcher that enters the tally, waits until every job it was told to expect is in flight
    (or until it is released), and returns a digest; `event_loop_metrics` is what the harvest reads.
    """

    def __init__(self, job: int, tally: Tally, expect: int) -> None:
        self.job = job
        self.tally = tally
        self.expect = expect
        self.event_loop_metrics = type("Metrics", (), {"accumulated_usage": None})()

    async def invoke_async(self, prompt: Any = None, **kwargs: Any) -> Any:
        self.tally.live += 1
        self.tally.peak = max(self.tally.peak, self.tally.live)
        try:
            if self.tally.live >= self.expect:
                self.tally.release.set()
            # Hold the slot until `expect` researchers are in flight at once, or 0.2 s, whichever is
            # first: a gate narrower than `expect` never reaches it, and the timeout lets its jobs finish.
            try:
                await asyncio.wait_for(self.tally.release.wait(), 0.2)
            except TimeoutError:
                pass
            return Result(
                ResearchDigest(
                    query=f"query {self.job}",
                    components=[f"svc-{self.job}@master::a.b.C{self.job}#1:00"],
                    services=[f"svc-{self.job}"],
                    notes="",
                )
            )
        finally:
            self.tally.live -= 1


def _lab(tally: Tally, expect: int) -> Any:
    def build(job: int, attempt: int) -> Researcher:
        return Researcher(job, tally, expect)

    return build


def _trace(ledger: RunLedger) -> list[dict[str, Any]]:
    path = Path(ledger["run_dir"]) / "trace.jsonl"
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


# --- the tests -----------------------------------------------------------------------------------


def test_settings_do_not_apply_the_caps_under_agentcore(tmp_path: Path) -> None:
    """The widths are scoped settings: under agentcore the project file's scope
    keys are the defaults - unbounded children, 8 researchers - and a cap the
    operator names applies there as it does on docker."""
    caps = {MAX_CONCURRENT_DEVELOPERS_ENV: "2", MAX_CONCURRENT_RESEARCHERS_ENV: "3"}

    unset = _settings(tmp_path, BACKEND_AGENTCORE)
    assert unset.max_concurrent_developers == 0
    assert unset.developer_concurrency is None
    assert unset.researcher_concurrency == unset.max_concurrent_researchers == 8

    agentcore = _settings(tmp_path, BACKEND_AGENTCORE, **caps)
    assert agentcore.max_concurrent_developers == 2
    assert agentcore.max_concurrent_researchers == 3
    assert agentcore.developer_concurrency == 2
    assert agentcore.researcher_concurrency == 3

    docker = _settings(tmp_path, BACKEND_DOCKER, **caps)
    assert docker.max_concurrent_developers == 2
    assert docker.max_concurrent_researchers == 3
    assert docker.developer_concurrency == 2
    assert docker.researcher_concurrency == 3

    # `0` children at once is the unbounded width on both backends; a negative number and
    # `0` researchers are refused - a cap of zero researchers is no pool, not a smaller one.
    for backend in (BACKEND_AGENTCORE, BACKEND_DOCKER):
        assert (
            _settings(
                tmp_path, backend, **{MAX_CONCURRENT_DEVELOPERS_ENV: "0"}
            ).developer_concurrency
            is None
        )
        with pytest.raises(ValueError, match=MAX_CONCURRENT_DEVELOPERS_ENV):
            _settings(tmp_path, backend, **{MAX_CONCURRENT_DEVELOPERS_ENV: "-1"})
        with pytest.raises(ValueError, match=MAX_CONCURRENT_RESEARCHERS_ENV):
            _settings(tmp_path, backend, **{MAX_CONCURRENT_RESEARCHERS_ENV: "0"})
        # ... and so is a bool through the config file, which would otherwise read as a cap of one.
        for key in ("max_concurrent_developers", "max_concurrent_researchers"):
            config = tmp_path / f"{backend}-{key}.toml"
            # Under agentcore the project file scopes both keys, so the operator writes them in
            # their own `[agentcore]` table (a global key is masked there).
            table = "[agentcore]\n" if backend == BACKEND_AGENTCORE else ""
            config.write_text(f"{table}{key} = true\n", encoding="utf-8")
            with pytest.raises(ValueError, match=key):
                Settings.from_env(
                    _env(tmp_path, **{AGENT_BACKEND_ENV: backend, "AA_CONFIG": str(config)})
                )


def test_width_label_names_the_unbounded_width() -> None:
    assert UNBOUNDED == "unbounded"
    assert width_label(None) == UNBOUNDED
    assert width_label(10) == 10
    assert isinstance(width_label(10), int)


async def test_concurrency_gate_is_a_semaphore_or_admits_everyone() -> None:
    """`concurrency_gate(2)` admits two and holds a third until a release; `concurrency_gate(None)`
    admits fifty at once."""
    bounded = concurrency_gate(2)
    assert isinstance(bounded, asyncio.Semaphore)
    inside: list[int] = []
    hold = asyncio.Event()

    async def enter(n: int) -> None:
        async with bounded:
            inside.append(n)
            await hold.wait()

    first_two = [asyncio.ensure_future(enter(n)) for n in (1, 2)]
    for _ in range(3):
        await asyncio.sleep(0)
    assert sorted(inside) == [1, 2]
    third = asyncio.ensure_future(enter(3))
    for _ in range(3):
        await asyncio.sleep(0)
    assert sorted(inside) == [1, 2], "the third entrant waits for a slot"
    hold.set()  # releases 1 and 2, which frees a slot for 3
    await asyncio.wait_for(asyncio.gather(*first_two, third), 1.0)
    assert sorted(inside) == [1, 2, 3]

    unbounded = concurrency_gate(None)
    assert isinstance(unbounded, Unbounded)
    admitted: list[int] = []
    gate_open = asyncio.Event()

    async def enter_unbounded(n: int) -> None:
        async with unbounded:
            admitted.append(n)
            await gate_open.wait()

    entrants = [asyncio.ensure_future(enter_unbounded(n)) for n in range(50)]
    for _ in range(3):
        await asyncio.sleep(0)
    assert sorted(admitted) == list(range(50)), "every entrant is inside at once"
    gate_open.set()
    await asyncio.wait_for(asyncio.gather(*entrants), 1.0)


def test_dispatcher_builds_unbounded_gates_under_agentcore(tmp_path: Path) -> None:
    """Under agentcore the child gate admits everyone and the researcher gate is `Semaphore(8)`;
    the role (and preflight) gates stay one at a time; under docker every kind keeps
    its `Semaphore(cap)`."""
    caps = {MAX_CONCURRENT_DEVELOPERS_ENV: "2", MAX_CONCURRENT_RESEARCHERS_ENV: "3"}

    # The project file's scope keys, no cap named by the operator.
    agentcore = _settings(tmp_path / "ac", BACKEND_AGENTCORE)
    d = ContainerDispatcher(
        agentcore, new_run(agentcore, "run-ac"), runtime="docker", runner=NeverRunner()
    )
    assert isinstance(d._semaphores[KIND_CHILD], Unbounded)
    assert isinstance(d._semaphores[KIND_RESEARCHER], asyncio.Semaphore)
    assert d._semaphores[KIND_RESEARCHER]._value == 8
    assert isinstance(d._semaphores[KIND_ROLE], asyncio.Semaphore)
    assert d._semaphores[KIND_ROLE]._value == 1
    assert isinstance(d._semaphores[KIND_PREFLIGHT], asyncio.Semaphore)

    docker = _settings(tmp_path / "dk", BACKEND_DOCKER, **caps)
    d = ContainerDispatcher(
        docker, new_run(docker, "run-dk"), runtime="docker", runner=NeverRunner()
    )
    assert isinstance(d._semaphores[KIND_CHILD], asyncio.Semaphore)
    assert d._semaphores[KIND_CHILD]._value == 2
    assert isinstance(d._semaphores[KIND_RESEARCHER], asyncio.Semaphore)
    assert d._semaphores[KIND_RESEARCHER]._value == 3
    assert isinstance(d._semaphores[KIND_ROLE], asyncio.Semaphore)
    assert d._semaphores[KIND_ROLE]._value == 1


async def test_research_dispatch_records_unbounded_cap(tmp_path: Path) -> None:
    """Twelve jobs over `Unbounded()` with `cap=None`: all twelve are in flight at once (more than the
    default cap of ten), and the record, the ledger stash and the `dispatch` event read `"unbounded"`;
    the same twelve over `Semaphore(2)`, `cap=2` peak at two and read 2."""
    settings = _settings(tmp_path, BACKEND_AGENTCORE)
    ledger = new_run(settings, "r-unbounded")
    queries = [f"What reaches component {i} upstream?" for i in range(1, 13)]
    tally = Tally()

    record = await dispatch(
        queries,
        _lab(tally, expect=12),
        semaphore=Unbounded(),
        retries=0,
        timeout=5,
        ledger=ledger,
        dispatch_number=1,
        cap=None,
    )

    assert tally.peak == 12, "every job in flight at once"
    assert record.cap == UNBOUNDED
    assert record.as_dict()["cap"] == UNBOUNDED
    assert [job.status for job in record.jobs] == ["done"] * 12
    stashed = ledger[RESEARCH_KEY]
    assert isinstance(stashed, list) and stashed[0]["cap"] == UNBOUNDED
    opened = [
        e
        for e in _trace(ledger)
        if e.get("node") == RESEARCH_NODE and e.get("phase") == PHASE_DISPATCH
    ]
    assert len(opened) == 1 and opened[0]["cap"] == UNBOUNDED
    assert not any(isinstance(e.get("cap"), int) for e in opened), "a word, never a number"

    # Over `Semaphore(2)` the tally releases at two in flight, and the peak is measured at two.
    bounded_tally = Tally()
    bounded = await dispatch(
        queries,
        _lab(bounded_tally, expect=2),
        semaphore=asyncio.Semaphore(2),
        retries=0,
        timeout=5,
        ledger=None,
        dispatch_number=2,
        cap=2,
    )
    assert bounded_tally.peak == 2
    assert bounded.cap == 2 and bounded.as_dict()["cap"] == 2
