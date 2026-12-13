"""End-to-end test of the Developer fan-out.

One test, one claim:
`WAVE_LIMIT == DEFAULT_MAX_CONCURRENT_DEVELOPERS`; the graph built with `fan_out_developers` on has the
same node ids as without;
merging two single-story `TaskPlan`s yields a plan whose task ids are prefixed by their owning story
and that `task_gate.validate_task_traceability` accepts. The detailed mechanics live in
`tests/unit/test_dev_pool.py`; this file holds only the summary claim.

`WAVE_LIMIT` is the default of `Settings.max_concurrent_developers`, and a `Settings` resolved with no
cap in the environment carries that number to the dispatcher.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autonomous_agent.config import DEFAULT_MAX_CONCURRENT_DEVELOPERS, Settings, role_label
from autonomous_agent.contracts import BlastRadius, GuidanceRecord, Task, TaskPlan
from autonomous_agent.graph import RoleNodes, build_graph
from autonomous_agent.ledger import new_run
from autonomous_agent.nodes.base import FunctionNode
from autonomous_agent.nodes.dev_pool import WAVE_LIMIT, merge_task_plans
from autonomous_agent.nodes.task_gate import validate_task_traceability

# ---------------------------------------------------------------------------
# Minimal fixtures — the shapes of test_task_gate / test_dev_pool
# ---------------------------------------------------------------------------

_GUIDANCE = GuidanceRecord(
    queries=["task list conventions"],
    fallback_used=True,
    fallback_file="autonomous_agent/guidance/steering/task-guidelines.md",
    summary="no organisational guidance was indexed; followed the checked-in guidelines",
)

_BLAST_RADIUS = BlastRadius(summary="purely additive: no existing component is changed")


def _task(tid: str, req: str = "R-1", story: str | None = None) -> Task:
    return Task(
        id=tid,
        title=f"do {tid}",
        requirement_ids=[req],
        story_ids=[story] if story is not None else [],
        steps=["step"],
        depends_on=[],
    )


def _plan(*tasks: Task) -> TaskPlan:
    return TaskPlan(
        markdown="# Tasks\n\n- [ ] 1.\n",
        tasks=list(tasks),
        guidance=_GUIDANCE,
        blast_radius=_BLAST_RADIUS,
    )


# ---------------------------------------------------------------------------
# Graph helpers — same pattern as test_exit_criteria_specification_pipeline.py
# ---------------------------------------------------------------------------


def _settings(tmp_path: Path, *, fan_out: bool) -> Settings:
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_IMPLEMENT_CODE": "0",
            "AA_FAN_OUT_DEVELOPERS": "1" if fan_out else "0",
        }
    )


def _stub(name: str) -> FunctionNode:
    return FunctionNode(lambda task, state: {"node": name}, name=name)


def _developer_factory() -> Any:
    return lambda story, **_: _stub(role_label("developer", story))


def _graph(tmp_path: Path, *, fan_out: bool) -> Any:
    settings = _settings(tmp_path, fan_out=fan_out)
    roles = RoleNodes(
        business=_stub("business"),
        architect_design=_stub("architect_design"),
        developer=_stub("developer"),
        integration=None,
        developer_factory=_developer_factory() if fan_out else None,
    )
    return build_graph(roles, new_run(settings, "exit-criteria-fan-out"), settings)


# ---------------------------------------------------------------------------
# The exit-criteria test
# ---------------------------------------------------------------------------


def test_exit_criteria_fan_out_limit_shape_and_merge(tmp_path: Path) -> None:
    """WAVE_LIMIT is 10 and is the setting's default, the fan-out graph has the same node ids as the
    single-developer graph, and merging two single-story plans produces story-prefixed task ids that
    the gate accepts.
    """

    # 1. WAVE_LIMIT is 10, and it is the default of `max_concurrent_developers` rather than the bound
    #    itself: a `Settings` with no cap in the environment resolves to the same number.
    assert WAVE_LIMIT == DEFAULT_MAX_CONCURRENT_DEVELOPERS == 10, (
        f"expected WAVE_LIMIT == DEFAULT_MAX_CONCURRENT_DEVELOPERS == 10, "
        f"got {WAVE_LIMIT} and {DEFAULT_MAX_CONCURRENT_DEVELOPERS}"
    )
    assert _settings(tmp_path / "cap", fan_out=True).max_concurrent_developers == WAVE_LIMIT

    # 2. The fan-out graph has the same node ids as the non-fan-out graph.
    single = _graph(tmp_path / "single", fan_out=False)
    fan_out = _graph(tmp_path / "fan-out", fan_out=True)
    assert set(fan_out.nodes) == set(single.nodes), (
        f"fan-out node ids differ from single-developer ids\n"
        f"  fan-out only: {sorted(set(fan_out.nodes) - set(single.nodes))}\n"
        f"  single only:  {sorted(set(single.nodes) - set(fan_out.nodes))}"
    )

    # 3. Merging two single-story plans:
    #    - task ids are prefixed by the owning story ("S1/1", "S2/1")
    #    - validate_task_traceability accepts the merged plan
    plan_s1 = _plan(_task("1", req="R-1", story="S1"))
    plan_s2 = _plan(_task("1", req="R-2", story="S2"))
    result = merge_task_plans({"S1": plan_s1, "S2": plan_s2}, ["S1", "S2"])

    merged_ids = [t.id for t in result.plan.tasks]
    assert "S1/1" in merged_ids, f"expected 'S1/1' in merged task ids; got {merged_ids}"
    assert "S2/1" in merged_ids, f"expected 'S2/1' in merged task ids; got {merged_ids}"

    # Every id must be prefixed by a story — bare "1" must not survive.
    unprefixed = [tid for tid in merged_ids if "/" not in tid]
    assert not unprefixed, f"task ids not prefixed by story: {unprefixed}"

    # The gate accepts the merged plan (raises TaskTraceError on failure).
    validate_task_traceability(result.plan, ["R-1", "R-2"], ["S1", "S2"])
