"""A scored partial at the limit.

At the limit the dispatcher starts nothing new (the integration floor stays reserved), the remaining
stories are `not run: budget`, `task_gate` accepts that fan-out as `partial` (a failure partial is still
refused), the integration pass's task names what is missing, `status.md` gets `## Partial` and
`complete: no (partial)`, and `HALT.md` is written only when nothing after the Architect ran. Fake
clocks only; no model, no container, no paid run.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from strands.multiagent import GraphBuilder
from strands.multiagent.base import Status

from autonomous_agent import budget as budget_module
from autonomous_agent import cli
from autonomous_agent.budget import BUDGET, RunBudget
from autonomous_agent.config import Settings
from autonomous_agent.grounding.research_dispatch import EXECUTION_BUDGET_KEY
from autonomous_agent.ledger import RunLedger, new_run, read_trace
from autonomous_agent.nodes.base import node_result
from autonomous_agent.nodes.design_gate import DESIGN_KEY
from autonomous_agent.nodes.dev_pool import (
    COMPLETE_KEY,
    FAN_OUT_KEY,
    PARTIAL_KEY,
    DevPool,
    note_partial,
)
from autonomous_agent.nodes.integration import INTEGRATION_NODE, IntegrationNode
from autonomous_agent.nodes.req_gate import REQUIREMENTS_KEY
from autonomous_agent.nodes.task_gate import build_task_gate
from autonomous_agent.nodes.terminal import (
    HALT_REASON_KEY,
    PARTIAL_FAN_OUT,
    PARTIAL_HEADING,
    SHAPE_HEADING,
    build_run_report,
)
from autonomous_agent.shape import SHAPE
from tests.unit.test_design_gate import design as design_of
from tests.unit.test_design_gate import story as story_of
from tests.unit.test_dev_pool_node import Pool, plan_for
from tests.unit.test_task_gate import plan as plan_of
from tests.unit.test_task_gate import task as task_of

T0 = 1_790_000_000.0


@pytest.fixture(autouse=True)
def _registry_restored() -> Any:
    before = dict(budget_module._REGISTRY)
    yield
    budget_module._REGISTRY.clear()
    budget_module._REGISTRY.update(before)


def _settings(tmp_path: Path, **env: str) -> Settings:
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_AUTHORITY_MODEL": "a",
            "AA_IMPLEMENTER_MODEL": "i",
            "AA_SEGMENT_AUTHORING": "0",
            **env,
        }
    )


def _ledger(tmp_path: Path, run_id: str = "partial-run") -> RunLedger:
    run_dir = tmp_path / "runs" / run_id
    (run_dir / "workspace").mkdir(parents=True, exist_ok=True)
    artifacts = tmp_path / "artifacts" / run_id
    artifacts.mkdir(parents=True, exist_ok=True)
    return {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "workspace": str(run_dir / "workspace"),
        "artifacts_dir": str(artifacts),
        "started_at": T0,
    }


class ClockPool(Pool):
    """`Pool` whose child advances the fake wall clock by its story's cost when it returns."""

    def __init__(self, clock: dict[str, float], cost: dict[str, float], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.clock = clock
        self.cost = cost

    def __call__(self, story: str, writes_under: Any = None) -> Any:
        child = super().__call__(story, writes_under)
        inner = child.invoke_async

        async def timed(prompt: Any = None, *, invocation_state: Any = None, **kw: Any) -> Any:
            out = await inner(prompt, invocation_state=invocation_state, **kw)
            self.clock["now"] += self.cost.get(story, 0.0)
            return out

        child.invoke_async = timed  # type: ignore[method-assign]
        return child


def _fake_budget(settings: Settings, ledger: RunLedger, clock: dict[str, float]) -> RunBudget:
    run = RunBudget(settings, ledger, wall=lambda: clock["now"])
    budget_module._REGISTRY[str(ledger["run_id"])] = run
    return run


def _chain() -> Any:
    return design_of(
        story_of("S1"),
        story_of("S2", depends_on=["S1"]),
        story_of("S3", depends_on=["S2"]),
    )


def _fan_out(result: Any) -> dict[str, Any]:
    text = str(result.results["developer"].get_agent_results()[0])
    payload = json.JSONDecoder().raw_decode(text, text.index("{"))[0]
    return dict(payload[FAN_OUT_KEY])


def _budget_settings(tmp_path: Path) -> Settings:
    settings = _settings(tmp_path, AA_EXECUTION_TIMEOUT="3000", AA_EXECUTION_CEILING="4000")
    return dataclasses.replace(settings, story_floor_s=0, integration_floor_s=900)


async def test_budget_spent_starts_nothing_new_and_reserves_the_floor(tmp_path: Path) -> None:
    settings = _budget_settings(tmp_path)
    ledger = _ledger(tmp_path)
    ledger[DESIGN_KEY] = _chain().model_dump(mode="json")
    clock = {"now": T0}
    run = _fake_budget(settings, ledger, clock)
    # S1 leaves 800 s of 3,000: below the 900 s integration floor, so S2 and S3 are never started.
    pool = ClockPool(
        clock, {"S1": 2200.0}, plans={sid: plan_for(sid) for sid in ("S1", "S2", "S3")}
    )
    result = await DevPool(pool, ledger, settings=settings).invoke_async("go")

    assert pool.built == ["S1"], "nothing new starts once the floor is reached"
    record = _fan_out(result)
    assert record["budget_stopped"] is True and record["stopped"] is False
    assert record["not_run_budget"] == ["S2", "S3"]
    assert record["missing"] == ["S2", "S3"] and record["complete"] is False
    assert "the run's budget was spent: S2, S3 not started" in record["findings"]
    assert "S2: not run: budget" in record["findings"]
    assert ledger[PARTIAL_KEY] == {"stories": ["S2", "S3"], "why": "budget"}
    assert ledger[COMPLETE_KEY] is False
    # The floor is reserved for the integration pass: 2,200 elapsed + 900, within the 4,000 ceiling.
    assert run.limit_s == 3100 and ledger[EXECUTION_BUDGET_KEY] == 3100
    budget_events = [e for e in read_trace(ledger) if e.get("node") == BUDGET]
    assert budget_events[-1]["reason"] == "integration floor"

    # Exactly at the floor is not below it: every story runs, nothing is partial.
    other = _ledger(tmp_path, "full-run")
    other[DESIGN_KEY] = _chain().model_dump(mode="json")
    clock2 = {"now": T0}
    _fake_budget(settings, other, clock2)
    pool2 = ClockPool(
        clock2, {"S1": 1000.0, "S2": 1100.0}, plans={s: plan_for(s) for s in ("S1", "S2", "S3")}
    )
    full = await DevPool(pool2, other, settings=settings).invoke_async("go")
    assert pool2.built == ["S1", "S2", "S3"]
    assert _fan_out(full)["budget_stopped"] is False and PARTIAL_KEY not in other


def _gate_ledger(tmp_path: Path) -> tuple[RunLedger, Settings]:
    settings = Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)})
    led = new_run(settings, "r1")
    led["requirement_ids"] = ["R-1", "R-2"]
    led["story_ids"] = ["S1", "S2", "S3"]
    led[DESIGN_KEY] = design_of(
        story_of("S1", reqs=["R-1"]),
        story_of("S2", reqs=["R-2"]),
        story_of("S3", reqs=["R-2"]),
    ).model_dump(mode="json")
    return led, settings


def _wrapper(record: dict[str, Any]) -> str:
    surviving = plan_of(task_of("S1/1", reqs=["R-1"], stories=["S1"]))
    return json.dumps({"plan": json.loads(surviving.model_dump_json()), FAN_OUT_KEY: record})


def _record(**overrides: Any) -> dict[str, Any]:
    record: dict[str, Any] = {
        "assigned": ["S1", "S2", "S3"],
        "declared": 3,
        "wave": ["S1"],
        "tail": ["S2", "S3"],
        "produced": ["S1"],
        "missing": ["S2", "S3"],
        "complete": False,
        "stopped": False,
        "budget_stopped": True,
        "not_run_budget": ["S2", "S3"],
        "findings": ["the run's budget was spent: S2, S3 not started"],
    }
    record.update(overrides)
    return record


def test_task_gate_accepts_a_budget_partial_and_still_refuses_a_failure_partial(
    tmp_path: Path,
) -> None:
    led, settings = _gate_ledger(tmp_path)
    accepted = build_task_gate(led, settings).func(_wrapper(_record()), led)
    assert HALT_REASON_KEY not in accepted, accepted
    assert accepted["tasks"] == ["S1/1"]
    assert (Path(led["run_dir"]) / "tasks.md").exists()
    partial = [e for e in read_trace(led) if e["node"] == "task_gate" and e["phase"] == "partial"]
    assert len(partial) == 1 and partial[0]["stories"] == ["S2", "S3"]
    assert partial[0]["finding"].startswith("partial: ")

    # A failure: S2 failed, so the stop is not the budget's and the refusal stands.
    led2, _ = _gate_ledger(tmp_path / "two")
    failed = _record(
        budget_stopped=False,
        not_run_budget=[],
        stopped=True,
        findings=["S2: RuntimeError: the provider hung up"],
    )
    refused = build_task_gate(led2, settings).func(_wrapper(failed), led2)
    assert refused[HALT_REASON_KEY] == PARTIAL_FAN_OUT

    # A budget stop that also lost a story to a failure is not a budget partial either.
    led3, _ = _gate_ledger(tmp_path / "three")
    mixed = _record(not_run_budget=["S3"], findings=["S2: RuntimeError: boom"])
    assert build_task_gate(led3, settings).func(_wrapper(mixed), led3)[HALT_REASON_KEY] == (
        PARTIAL_FAN_OUT
    )


class RecordingRole:
    """The integration role stand-in: remembers its task, answers a report."""

    def __init__(self) -> None:
        self.seen: Any = None

    async def invoke_async(self, task: Any, invocation_state: Any = None, **kwargs: Any) -> Any:
        self.seen = task
        return node_result(
            INTEGRATION_NODE,
            {"build_ok": True, "tests_passed": 1, "tests_failed": 0, "failures": []},
        )


def _text_of(task: Any) -> str:
    if isinstance(task, str):
        return task
    return "\n".join(b.get("text", "") for b in task if isinstance(b, dict))


async def test_integration_task_names_the_partial(tmp_path: Path) -> None:
    led: RunLedger = {"run_id": "x", "run_dir": str(tmp_path)}
    note_partial(led, stories=["S2", "S3"], why="budget")
    note_partial(
        led,
        landing={
            "story": "S4",
            "error": "error: patch failed: a.py:3\nerror: a.py: patch does not apply\nmore",
        },
    )
    role = RecordingRole()
    await IntegrationNode(role, led).invoke_async("build it")
    text = _text_of(role.seen)
    assert (
        "This run is partial: stories S2, S3 were not built (budget); build and test what landed, "
        "and report them as missing." in text
    )
    assert (
        "Story S4's patch did not apply: error: patch failed: a.py:3; error: a.py: patch does not "
        "apply" in text
    )
    assert "more" not in text.split("did not apply:")[1]

    plain = RecordingRole()
    await IntegrationNode(plain, {"run_id": "y", "run_dir": str(tmp_path)}).invoke_async("go")
    assert plain.seen == "go", "no partial, no block: the task is handed on unchanged"


def _report_ledger(tmp_path: Path, run_id: str = "r1") -> RunLedger:
    settings = Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)})
    led = new_run(settings, run_id)
    led["requirement_ids"] = ["R1"]
    led[REQUIREMENTS_KEY] = [{"id": "R1", "statement": "s", "acceptance_criteria": ["R1.1 so"]}]
    return led


async def test_status_md_renders_partial(tmp_path: Path) -> None:
    led = _report_ledger(tmp_path)
    await build_run_report(led).invoke_async("{}", led)
    status = (Path(led["run_dir"]) / "status.md").read_text(encoding="utf-8")
    assert PARTIAL_HEADING not in status and "complete: no (partial)" not in status

    led2 = _report_ledger(tmp_path / "two", "r2")
    led2[SHAPE] = {"depth": 3, "p0_count": 1, "p0_files": 2, "findings": []}
    note_partial(led2, stories=["S2", "S3"], why="budget")
    note_partial(led2, landing={"story": "S4", "error": "error: patch failed: a.py:3"})
    await build_run_report(led2).invoke_async("{}", led2)
    status = (Path(led2["run_dir"]) / "status.md").read_text(encoding="utf-8")
    assert PARTIAL_HEADING == "## Partial"
    assert status.index(SHAPE_HEADING) < status.index(PARTIAL_HEADING)
    assert "complete: no (partial)" in status
    section = status[status.index(PARTIAL_HEADING) :]
    assert "- S2: not built (budget)" in section and "- S3: not built (budget)" in section
    assert "- S4: the patch did not apply — error: patch failed: a.py:3" in section


class _FailedGraph:
    """A graph that ran `executed` and then stopped at its execution limit (FAILED, 0 failed nodes);
    `report` runs `run_report` inside the invocation as the real graph would."""

    def __init__(self, executed: list[str], *, report: bool = False) -> None:
        self.executed = executed
        self.report = report

    async def invoke_async(self, prompt: Any, invocation_state: Any = None) -> Any:
        if self.report:
            build_run_report(invocation_state).func("{}", invocation_state)
        return SimpleNamespace(
            status=Status.FAILED,
            results={},
            execution_order=[SimpleNamespace(node_id=n) for n in self.executed],
            failed_nodes=0,
            execution_time=7,
        )


_PRELUDE = ["business", "req_gate", "architect_design"]


async def test_halt_only_when_nothing_after_the_architect_ran(tmp_path: Path) -> None:
    # Nothing after the Architect: the halt stands.
    led = _report_ledger(tmp_path / "a", "a")
    with pytest.raises(cli.RunNotCompleted):
        await cli._drive_or_halt(_FailedGraph(_PRELUDE), "p", led, lambda i: "1")
    assert (Path(led["run_dir"]) / "HALT.md").exists()
    assert not (Path(led["run_dir"]) / "status.md").exists()

    # The fan-out and the integration pass ran, `run_report` did not: a scored partial, no halt.
    led2 = _report_ledger(tmp_path / "b", "b")
    executed = [*_PRELUDE, "design_gate", "developer", "task_gate", INTEGRATION_NODE]
    await cli._drive_or_halt(_FailedGraph(executed), "p", led2, lambda i: "1")
    run_dir = Path(led2["run_dir"])
    assert not (run_dir / "HALT.md").exists()
    status = (run_dir / "status.md").read_text(encoding="utf-8")
    assert "complete: no (partial)" in status and PARTIAL_HEADING in status
    assert led2[COMPLETE_KEY] is False
    events = [e for e in read_trace(led2) if e.get("node") == "pipeline"]
    assert events[-1]["phase"] == "partial" and events[-1]["status_by"] == "pipeline"

    # `run_report` ran inside this attempt and the graph still said FAILED: not a halt either.
    led3 = _report_ledger(tmp_path / "c", "c")
    note_partial(led3, stories=["S2"], why="budget")
    await cli._drive_or_halt(
        _FailedGraph([*executed, "run_report"], report=True), "p", led3, lambda i: "1"
    )
    assert not (Path(led3["run_dir"]) / "HALT.md").exists()
    assert led3[COMPLETE_KEY] is False
    last = [e for e in read_trace(led3) if e.get("node") == "pipeline"][-1]
    assert last["phase"] == "partial" and last["status_by"] == "run_report"


async def test_fake_clock_graph_runs_out_and_ends_complete_false(tmp_path: Path) -> None:
    settings = _budget_settings(tmp_path)
    ledger = _report_ledger(tmp_path, "graph-run")
    ledger["started_at"] = T0
    ledger["requirement_ids"] = ["R-1"]
    ledger["story_ids"] = ["S1", "S2", "S3"]
    ledger[DESIGN_KEY] = _chain().model_dump(mode="json")
    clock = {"now": T0}
    _fake_budget(settings, ledger, clock)
    pool = ClockPool(clock, {"S1": 2500.0}, plans={s: plan_for(s) for s in ("S1", "S2", "S3")})
    role = RecordingRole()

    builder = GraphBuilder()
    builder.add_node(DevPool(pool, ledger, settings=settings), "developer")
    builder.add_node(build_task_gate(ledger, settings), "task_gate")
    builder.add_node(IntegrationNode(role, ledger), INTEGRATION_NODE)
    builder.add_node(build_run_report(ledger), "run_report")
    builder.add_edge("developer", "task_gate")
    builder.add_edge("task_gate", INTEGRATION_NODE)
    builder.add_edge(INTEGRATION_NODE, "run_report")
    builder.set_entry_point("developer")
    graph = builder.build()

    await cli._drive_or_halt(graph, "build it", ledger, lambda i: "1")

    run_dir = Path(ledger["run_dir"])
    assert pool.built == ["S1"]
    assert not (run_dir / "HALT.md").exists()
    assert "were not built (budget)" in _text_of(role.seen), "the integration pass ran, told"
    status = (run_dir / "status.md").read_text(encoding="utf-8")
    assert PARTIAL_HEADING in status and "complete: no (partial)" in status
    assert ledger[COMPLETE_KEY] is False
    assert ledger[PARTIAL_KEY]["stories"] == ["S2", "S3"]
