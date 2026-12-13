"""The reach check: every service the pre-fetched pages name as affected — and every consumer surface
the names lookup found, the third direction — is covered by the design, dismissed by name in its
summary, or unaddressed (a finding); a changed component outside every fetched page is the
pre-fetch's gap. The task gate repeats the check on the merged plan. Findings, never refusals.
"""

from __future__ import annotations

from typing import Any

from autonomous_agent.grounding.reach import (
    CHANGED_OUTSIDE_PAGES,
    FROM_CONSUMERS,
    REACH_UNADDRESSED,
    dismissed_in,
    reach_line,
    reach_record,
)

STASH: dict[str, Any] = {
    "seeds": ["alpha-service@main"],
    "pages": [
        {
            "space_id": "alpha-service@main",
            "direction": "upstream",
            "state": "fetched",
            "page": "blast_radius/alpha-service@main.upstream.md",
            "affected_services": ["beta-ui@main", "gamma-events@main", "delta-svc@main"],
            "truncated": False,
        },
        {
            "space_id": "alpha-service@main",
            "direction": "downstream",
            "state": "fetched",
            "page": "blast_radius/alpha-service@main.downstream.md",
            "affected_services": ["epsilon@main"],
            "truncated": False,
        },
    ],
    "affected": ["beta-ui@main", "delta-svc@main", "epsilon@main", "gamma-events@main"],
}


def test_reach_record_classifies_covered_dismissed_unaddressed_and_changed_outside_pages() -> None:
    record = reach_record(
        STASH,
        named_surfaces={"alpha-service", "beta-ui", "scratch/epsilon/src"},
        summary="delta-svc only reads the public route and is unaffected; nothing else outside alpha-service",
        changed=["alpha-service@main::a.b#1", "zeta@main::x.y#2"],
    )
    assert record.affected == 4
    assert [r["service"] for r in record.covered] == ["beta-ui@main", "epsilon@main"]
    assert record.covered[0]["source"] == "blast_radius/alpha-service@main.upstream.md"
    assert [r["service"] for r in record.dismissed] == ["delta-svc@main"]
    assert [r["service"] for r in record.unaddressed] == ["gamma-events@main"]
    assert record.changed_outside_pages == ["zeta@main::x.y#2"]
    kinds = [f["kind"] for f in record.findings]
    assert kinds == [REACH_UNADDRESSED, CHANGED_OUTSIDE_PAGES]
    assert (
        "gamma-events@main" in record.findings[0]["text"]
        and "1 service(s)" in record.findings[0]["text"]
    )
    assert "zeta@main::x.y#2" in record.findings[1]["text"]
    # Everything covered: no finding; no pages: nothing reached and nothing "outside".
    clean = reach_record(
        STASH,
        named_surfaces={"beta-ui", "gamma-events", "delta-svc", "epsilon"},
        summary="",
        changed=["alpha-service@main::x"],
    )
    assert clean.unaddressed == [] and clean.changed_outside_pages == [] and clean.findings == []
    empty = reach_record(None, named_surfaces=set(), summary="", changed=["zeta@main::x"])
    assert empty.affected == 0 and empty.changed_outside_pages == [] and empty.findings == []
    assert dismissed_in("Delta-Svc is read-only here", ["delta-svc@main", "beta-ui@main"]) == {
        "delta-svc@main"
    }


def test_consumers_are_the_third_direction() -> None:
    consumers = {"reporting-events-processor": ["transfer_out"], "beta-ui": ["transfer_out"]}
    record = reach_record(
        STASH, named_surfaces={"alpha-service"}, summary="", changed=[], consumers=consumers
    )
    sources = {r["service"]: r["source"] for r in record.unaddressed}
    assert sources["reporting-events-processor"] == FROM_CONSUMERS
    assert sources["beta-ui@main"].startswith(
        "blast_radius/"
    ), "a page's naming wins over the consumers'"
    assert record.affected == 5
    assert "reporting-events-processor (consumers)" in record.findings[0]["text"]


def test_reach_line_renders_counts_or_not_recorded() -> None:
    record = reach_record(STASH, named_surfaces={"beta-ui"}, summary="delta-svc", changed=[])
    assert reach_line(record.as_dict()) == "affected 4 · covered 1 · dismissed 1 · unaddressed 2"
    assert reach_line(None) == "not recorded"


# --- the gates -------------------------------------------------------------------------------------

import json
from pathlib import Path

from autonomous_agent.config import Settings
from autonomous_agent.contracts import (
    BlastRadius,
    Design,
    Impact,
    UserStory,
)
from autonomous_agent.grounding.prefetch import PREFETCH_KEY
from autonomous_agent.grounding.reach import CONSUMERS_KEY, REACH_KEY, REACH_PHASE
from autonomous_agent.ledger import RunLedger, new_run, read_trace
from autonomous_agent.nodes.design_gate import DESIGN_KEY, build_design_gate
from autonomous_agent.nodes.req_gate import REQUIREMENTS_KEY
from autonomous_agent.nodes.shared_pages import SHARED_PATHS
from autonomous_agent.nodes.task_gate import build_task_gate
from autonomous_agent.nodes.terminal import build_run_report
from tests.unit.test_design_gate import GUIDANCE as DESIGN_GUIDANCE
from tests.unit.test_task_gate import plan as make_plan
from tests.unit.test_task_gate import task as make_task


def _ledger(tmp_path: Path) -> tuple[RunLedger, Settings]:
    settings = Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)})
    led = new_run(settings, "r1")
    led["requirement_ids"] = ["R-1"]
    led[REQUIREMENTS_KEY] = [{"id": "R-1", "statement": "s", "acceptance_criteria": ["R-1.1 so"]}]
    led[PREFETCH_KEY] = STASH
    return led, settings


def _story(sid: str, **overrides: Any) -> UserStory:
    base: dict[str, Any] = {
        "id": sid,
        "requirement_ids": ["R-1"],
        "title": "t",
        "description": "d",
        "test_plan": ["one"],
        "measurable_done": "done",
    }
    return UserStory(**{**base, **overrides})


async def test_design_gate_records_reach_and_status_renders_the_lines(tmp_path: Path) -> None:
    led, _settings = _ledger(tmp_path)
    radius = BlastRadius(
        changed=["alpha-service@main::a.b#1", "zeta@main::x.y#2"],
        traced=["alpha-service@main::a.b#1", "zeta@main::x.y#2"],
        impacts=[
            Impact(
                component="beta-ui@main::s.H#1",
                service="beta-ui@main",
                files=["s.tsx"],
                effect="renders the field",
                repaired_by="S-1",
            )
        ],
        summary="delta-svc only reads the public route and is unaffected",
    )
    design = Design(
        markdown="# d",
        stories=[
            _story("S-1", writes_under=["alpha-service/src/"]),
            _story("S-2", writes_under=["scratch/epsilon/"], emits=["transfer_out"]),
        ],
        guidance=DESIGN_GUIDANCE,
        blast_radius=radius,
    )

    def caller(identifier: str) -> str:
        return "reporting-events-processor@main::handlers.onTransferOut#2\n"

    await build_design_gate(led, search_caller=caller, emits_lookup_max=5).invoke_async(
        design.model_dump_json(), led
    )
    events = [
        e for e in read_trace(led) if e["node"] == "blast_radius" and e.get("phase") == REACH_PHASE
    ]
    assert len(events) == 1 and events[0]["role"] == "architect_design"
    reach = events[0]
    assert reach["affected"] == 5, reach
    assert sorted(r["service"] for r in reach["covered"]) == ["beta-ui@main", "epsilon@main"]
    assert [r["service"] for r in reach["dismissed"]] == ["delta-svc@main"]
    assert sorted(r["service"] for r in reach["unaddressed"]) == [
        "gamma-events@main",
        "reporting-events-processor",
    ]
    assert reach["changed_outside_pages"] == ["zeta@main::x.y#2"]
    assert [f["kind"] for f in reach["findings"]] == [REACH_UNADDRESSED, CHANGED_OUTSIDE_PAGES]
    assert led[REACH_KEY]["architect_design"]["affected"] == 5
    assert led[CONSUMERS_KEY] == {"reporting-events-processor": ["transfer_out"]}
    exit_event = next(
        e for e in read_trace(led) if e["node"] == "design_gate" and e.get("phase") == "exit"
    )
    assert exit_event["reach_findings"] == [REACH_UNADDRESSED, CHANGED_OUTSIDE_PAGES]
    page = (Path(led["shared"]) / SHARED_PATHS.blast_radius).read_text(encoding="utf-8")
    assert (
        "## Reach" in page
        and "| gamma-events@main | blast_radius/alpha-service@main.upstream.md | unaddressed |"
        in page
    )
    assert "| reporting-events-processor | consumers | unaddressed |" in page
    assert "Changed outside every fetched page: `zeta@main::x.y#2`" in page
    await build_run_report(led).invoke_async("{}", led)
    status = (Path(led["run_dir"]) / "status.md").read_text(encoding="utf-8")
    section = status[status.index("## Blast radius") : status.index("## Research")]
    assert (
        "**Reach (architect_design):** affected 5 · covered 2 · dismissed 1 · unaddressed 2 — unaddressed: gamma-events@main, reporting-events-processor"
        in section
    )
    assert "changed outside every fetched page: `zeta@main::x.y#2`" in section


async def test_task_gate_repeats_the_check_on_the_merged_plan(tmp_path: Path) -> None:
    led, settings = _ledger(tmp_path)
    led["story_ids"] = ["S-1"]
    led[DESIGN_KEY] = Design(
        markdown="# d",
        stories=[_story("S-1", writes_under=["alpha-service/src/"])],
        guidance=DESIGN_GUIDANCE,
        blast_radius=BlastRadius(summary="additive"),
    ).model_dump(mode="json")
    led[CONSUMERS_KEY] = {"reporting-events-processor": ["transfer_out"]}
    subject = make_plan(make_task("T-1", stories=["S-1"]))
    subject = subject.model_copy(
        update={
            "blast_radius": BlastRadius(
                changed=["alpha-service@main::a.b#1"],
                traced=["alpha-service@main::a.b#1"],
                impacts=[
                    Impact(
                        component="beta-ui@main::s.H#1",
                        service="beta-ui@main",
                        files=["s.tsx"],
                        effect="renders",
                        repaired_by="T-1",
                    )
                ],
                summary="gamma-events and delta-svc read nothing this plan changes",
            )
        }
    )
    await build_task_gate(led, settings).invoke_async(subject.model_dump_json(), led)
    events = [
        e for e in read_trace(led) if e["node"] == "blast_radius" and e.get("phase") == REACH_PHASE
    ]
    assert len(events) == 1 and events[0]["role"] == "developer"
    reach = events[0]
    assert [r["service"] for r in reach["covered"]] == ["beta-ui@main"]
    assert sorted(r["service"] for r in reach["dismissed"]) == [
        "delta-svc@main",
        "gamma-events@main",
    ]
    assert sorted(r["service"] for r in reach["unaddressed"]) == [
        "epsilon@main",
        "reporting-events-processor",
    ]
    assert led[REACH_KEY]["developer"]["affected"] == 5
    # A run without the pre-fetch: no stash, no event, nothing refused.
    older, settings2 = _ledger(tmp_path / "older")
    del older[PREFETCH_KEY]
    older["story_ids"] = ["S-1"]
    await build_task_gate(older, settings2).invoke_async(
        make_plan(make_task("T-1", stories=["S-1"])).model_dump_json(), older
    )
    assert [
        e
        for e in read_trace(older)
        if e["node"] == "blast_radius" and e.get("phase") == REACH_PHASE
    ] == []
    assert (
        json.loads((Path(older["run_dir"]) / "tasks.json").read_text(encoding="utf-8"))["tasks"][0][
            "id"
        ]
        == "T-1"
    )
