"""Every reader of a story's write paths resolves an unprefixed path on a members root.

A path without a repository prefix on a multi-repository workspace (`<start>/` + `scratch/<repo>/`)
is the start repository's (`scope.write_surface`). Its readers: the scope findings, the consumers
lookup's own-surfaces set, the design gate's reach record, the single-surface check and the task
gate's plan reach. One test per reader, on a synthetic members root; a workspace that is one
repository reads by its directories.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autonomous_agent.config import Settings
from autonomous_agent.contracts import BlastRadius, Design, UserStory
from autonomous_agent.grounding.consumers import (
    CONSUMERS_PHASE,
    REACH_CONSUMER_UNADDRESSED,
    SINGLE_SURFACE_DESIGN,
)
from autonomous_agent.grounding.prefetch import PREFETCH_KEY
from autonomous_agent.grounding.reach import REACH_PHASE
from autonomous_agent.ledger import RunLedger, new_run, read_trace
from autonomous_agent.nodes.design_gate import DESIGN_KEY, build_design_gate
from autonomous_agent.nodes.req_gate import REQUIREMENTS_KEY
from autonomous_agent.nodes.scope import workspace_design_surfaces
from autonomous_agent.nodes.task_gate import _record_plan_reach
from tests.unit.test_design_gate import GUIDANCE
from tests.unit.test_task_gate import plan as make_plan
from tests.unit.test_task_gate import task as make_task

#: What `search_code` answers: one component of the start repository, one of another surface.
HITS = "alpha-service@main::handlers.emit#1\nbeta-reports@main::handlers.onPaid#2\n"
#: A fetched page that names the start repository's space among the affected services.
PREFETCH = {
    "pages": [
        {
            "space_id": "beta-reports@main",
            "direction": "upstream",
            "state": "fetched",
            "page": "blast_radius/beta-reports@main.upstream.md",
            "affected_services": ["alpha-service@main"],
        }
    ]
}


def _members_root(root: Path) -> Path:
    (root / "alpha-service" / ".git").mkdir(parents=True)
    (root / "alpha-service" / "src").mkdir()
    (root / "alpha-service" / "src" / "a.js").write_text("paid_event", encoding="utf-8")
    (root / "scratch" / "beta-reports" / ".git").mkdir(parents=True)
    return root


def _single_repository(root: Path) -> Path:
    (root / ".git").mkdir(parents=True)
    (root / "src").mkdir()
    (root / "src" / "a.js").write_text("paid_event", encoding="utf-8")
    return root


def _design() -> Design:
    # The start repository's story spells its paths relative to the repository.
    story: dict[str, Any] = {
        "id": "S-1",
        "requirement_ids": ["R1"],
        "title": "t",
        "description": "d",
        "test_plan": ["one"],
        "measurable_done": "done",
        "writes_under": ["src/", "test/"],
        "emits": ["paid_event"],
    }
    return Design(
        markdown="# d",
        stories=[UserStory(**story)],
        guidance=GUIDANCE,
        blast_radius=BlastRadius(summary="purely additive"),
    )


def _ledger(tmp_path: Path, workspace: Path) -> RunLedger:
    settings = Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path / "runs")})
    led = new_run(settings, "r1")
    led["requirement_ids"] = ["R1"]
    led[REQUIREMENTS_KEY] = [{"id": "R1", "statement": "s", "acceptance_criteria": ["R1.1 so"]}]
    led["workspace"] = str(workspace)
    led[PREFETCH_KEY] = PREFETCH
    return led


async def _gated(tmp_path: Path, workspace: Path) -> list[dict[str, Any]]:
    led = _ledger(tmp_path, workspace)
    gate = build_design_gate(led, search_caller=lambda _t: HITS)
    await gate.invoke_async(_design().model_dump_json(), led)
    return read_trace(led)


def _event(trace: list[dict[str, Any]], phase: str, role: str) -> dict[str, Any]:
    return next(
        e
        for e in trace
        if e["node"] == "blast_radius" and e.get("phase") == phase and e.get("role") == role
    )


def test_the_resolver_reads_the_workspace(tmp_path: Path) -> None:
    members = _members_root(tmp_path / "trial")
    assert sorted(workspace_design_surfaces(_design(), str(members))) == ["alpha-service"]
    single = _single_repository(tmp_path / "one")
    assert sorted(workspace_design_surfaces(_design(), str(single))) == ["src", "test"]
    assert sorted(workspace_design_surfaces(_design(), None)) == ["src", "test"]


async def test_the_consumers_own_surfaces_hold_the_start_repository(tmp_path: Path) -> None:
    event = _event(
        await _gated(tmp_path, _members_root(tmp_path / "trial")),
        CONSUMERS_PHASE,
        "architect_design",
    )
    # The start repository's own component is a hit inside the design, never a consumer of it.
    assert sorted(event["consumers"]) == ["beta-reports"]
    assert event["inside_hits"] == 1
    unaddressed = [f for f in event["findings"] if f["kind"] == REACH_CONSUMER_UNADDRESSED]
    assert len(unaddressed) == 1 and unaddressed[0]["text"].startswith("beta-reports ")


async def test_the_single_surface_check_sees_one_repository(tmp_path: Path) -> None:
    event = _event(
        await _gated(tmp_path, _members_root(tmp_path / "trial")),
        CONSUMERS_PHASE,
        "architect_design",
    )
    # Two directories of one repository are one surface; the consumer beside it makes the finding.
    single = [f for f in event["findings"] if f["kind"] == SINGLE_SURFACE_DESIGN]
    assert len(single) == 1
    assert single[0]["text"].startswith("every story sits on alpha-service;")


async def test_the_design_reach_record_covers_the_start_repository(tmp_path: Path) -> None:
    reach = _event(
        await _gated(tmp_path, _members_root(tmp_path / "trial")), REACH_PHASE, "architect_design"
    )
    assert [r["service"] for r in reach["covered"]] == ["alpha-service@main"]
    assert [r["service"] for r in reach["unaddressed"]] == ["beta-reports"]


def test_the_plan_reach_covers_the_start_repository(tmp_path: Path) -> None:
    led = _ledger(tmp_path, _members_root(tmp_path / "trial"))
    led[DESIGN_KEY] = _design().model_dump(mode="json")
    _record_plan_reach(led, make_plan(make_task("T-1", stories=["S-1"], reqs=["R1"])))
    reach = _event(read_trace(led), REACH_PHASE, "developer")
    assert [r["service"] for r in reach["covered"]] == ["alpha-service@main"]
    assert reach["unaddressed"] == []


async def test_a_single_repository_workspace_reads_as_before(tmp_path: Path) -> None:
    trace = await _gated(tmp_path, _single_repository(tmp_path / "one"))
    event = _event(trace, CONSUMERS_PHASE, "architect_design")
    # `src` and `test` are the repository's modules: both spaces are outside them, two surfaces.
    assert sorted(event["consumers"]) == ["alpha-service", "beta-reports"]
    assert [f for f in event["findings"] if f["kind"] == SINGLE_SURFACE_DESIGN] == []
    reach = _event(trace, REACH_PHASE, "architect_design")
    assert reach["covered"] == []
