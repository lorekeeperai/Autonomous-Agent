"""Requirement-id prefix tolerance.

`Requirement.id` is a free string: one run numbers `1`…, another `R1`…, and the children of one
fan-out need not agree — one cites a bare id (`8.5`), another `R8.5`. These tests pin the resolver
keying both sides without the leading `R`, the check's purpose surviving it, and the recorded halt
replaying green.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from autonomous_agent.contracts import TaskPlan, resolve_requirement_id
from autonomous_agent.nodes.task_gate import TaskTraceError, validate_task_traceability
from tests.harness.recorded_runs import pinned_run
from tests.unit.test_task_gate import plan, task

R_IDS = [f"R{n}" for n in range(1, 10)]
BARE_IDS = [str(n) for n in range(1, 10)]

#: The run whose merged plan was refused over the prefix, and the arm-X run directory inside it.
PINNED_RUN = "smoketest-rewards-programme-v2-22092026T1617"
PINNED_AA_RUN = "aa-runs/rewards-programme-v2-x-1"

ROOT = Path(__file__).resolve().parents[2]
STEERING = ROOT / "autonomous_agent/guidance/steering/engineering-implementation-guidelines.md"
DOCS = (ROOT / "docs/gotchas.md", ROOT / "docs/architecture.md", ROOT / "docs/operator-guide.md")


def test_a_bare_citation_resolves_against_a_prefixed_id() -> None:
    """The halt's case: the Developer wrote `8.5`, the RequirementSet wrote `R8`."""
    assert resolve_requirement_id("8.5", R_IDS) == "R8"
    assert resolve_requirement_id("6.1", R_IDS) == "R6"
    assert resolve_requirement_id("8", R_IDS) == "R8"


def test_a_prefixed_citation_resolves_against_a_bare_id() -> None:
    """The other direction, and the *known* id's spelling is what comes back."""
    assert resolve_requirement_id("R8.5", BARE_IDS) == "8"
    assert resolve_requirement_id("R3", BARE_IDS) == "3"
    assert resolve_requirement_id("r2", R_IDS) == "R2"
    assert resolve_requirement_id("R2", ["r2"]) == "r2"


def test_only_a_leading_r_before_a_digit_is_a_prefix() -> None:
    """Edge — `R-9` and `RX` are ids in their own right, not `R` plus a number."""
    assert resolve_requirement_id("R-9", ["R-1"]) is None
    assert resolve_requirement_id("R-1", ["R-1"]) == "R-1"
    assert resolve_requirement_id("RX", ["X"]) is None
    assert resolve_requirement_id("RX.1", ["RX"]) == "RX"


def test_unknown_citations_stay_unknown_and_the_most_specific_id_still_wins() -> None:
    """The half that must not be loosened: a citation tracing to nothing is still `None`."""
    assert resolve_requirement_id("9.1", ["1", "2", "3"]) is None
    assert resolve_requirement_id("12.1", R_IDS) is None
    assert resolve_requirement_id("R12", R_IDS) is None
    assert resolve_requirement_id("", R_IDS) is None
    assert resolve_requirement_id("  ", R_IDS) is None
    assert resolve_requirement_id("1.4", []) is None
    assert resolve_requirement_id("R1.4.2", ["1", "1.4"]) == "1.4"
    assert resolve_requirement_id("1.4.2", ["R1", "R1.4"]) == "R1.4"


def test_task_gate_accepts_mixed_spellings_and_still_refuses_a_missing_requirement() -> None:
    """Through the gate's own check: ten children need not agree on the prefix."""
    mixed = plan(task("S-1/1", reqs=["R8.5", "R1"]), task("S-9/1", reqs=["8.5", "2.1"]))
    validate_task_traceability(mixed, ["R1", "R2", "R8"], [])
    with pytest.raises(
        TaskTraceError, match=r"cites unknown requirement 12\.1 \(no requirement 12\)"
    ):
        validate_task_traceability(plan(task("S-1/1", reqs=["12.1"])), R_IDS, [])


def _recorded_rejected_plan() -> tuple[TaskPlan, list[str], list[str]]:
    run = pinned_run(PINNED_RUN)
    rejected = json.loads(run.artifact(f"{PINNED_AA_RUN}/tasks.rejected.json").read_text())
    requirements = json.loads(run.artifact(f"{PINNED_AA_RUN}/requirements.json").read_text())
    design = json.loads(run.artifact(f"{PINNED_AA_RUN}/design.json").read_text())
    return (
        TaskPlan.model_validate(rejected),
        [r["id"] for r in requirements["requirements"]],
        [s["id"] for s in design["stories"]],
    )


def test_the_22_09_2026_rejected_plan_replays_green() -> None:
    """The recorded halt as a test. Skips when the run is not on this box."""
    rejected, requirement_ids, story_ids = _recorded_rejected_plan()
    assert requirement_ids == R_IDS, "the pinned run numbered its requirements R1…R9"
    bare = [rid for t in rejected.tasks for rid in t.requirement_ids if not rid.startswith("R")]
    assert bare, "the pinned plan carries bare citations, or this test discriminates nothing"
    assert len(rejected.tasks) == 69
    validate_task_traceability(rejected, requirement_ids, story_ids)


def test_exit_criteria_requirement_id_prefix_tolerance() -> None:
    """The resolver, the gate's check, the steering example, the documents and the recorded halt."""
    assert resolve_requirement_id("8.5", R_IDS) == "R8"
    assert resolve_requirement_id("R8.5", BARE_IDS) == "8"
    assert resolve_requirement_id("r2", R_IDS) == "R2"
    assert resolve_requirement_id("R-9", ["R-1"]) is None
    assert resolve_requirement_id("12.1", R_IDS) is None
    assert resolve_requirement_id("", R_IDS) is None
    assert resolve_requirement_id("R1.4.2", ["1", "1.4"]) == "1.4"
    # The pin: `R1` against bare ids is the same requirement.
    assert resolve_requirement_id("R1", ["1", "2", "3"]) == "1"
    validate_task_traceability(
        plan(task("a", reqs=["8.5"]), task("b", reqs=["R8.5"] + R_IDS)), R_IDS, []
    )
    with pytest.raises(TaskTraceError, match=r"\(no requirement 12\)"):
        validate_task_traceability(plan(task("a", reqs=["12.1"])), R_IDS, [])
    # The steering example names both spellings; the three docs carry the bracket.
    assert "`R1.2, R3.1`" in STEERING.read_text()
    for doc in DOCS:
        if doc.name == "operator-guide.md":
            continue
        text = " ".join(doc.read_text().split())
        assert "leading `R`" in text and "`8.5` traces to `R8`" in text, doc
    # Last, because it skips off the box and the assertions above must run everywhere.
    rejected, requirement_ids, story_ids = _recorded_rejected_plan()
    validate_task_traceability(rejected, requirement_ids, story_ids)
