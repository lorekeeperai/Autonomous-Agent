"""The design gate fetches the blast-radius pages of every truncated seed a story writes.

The pre-fetch stops at `AA_BLAST_RADIUS_PREFETCH_MAX` seeds before anyone knows what the design
touches. These tests assert the late fetch: only the cut seeds a story **writes**, through the
pre-fetch's own writer (the cache, the markers), recorded as `late_fetched` on the `blast_radius`
events and read by the reach record.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autonomous_agent.contracts import BlastRadius, Design, UserStory
from autonomous_agent.grounding import space_blast_radius as sbr
from autonomous_agent.grounding.prefetch import (
    PREFETCH_KEY,
    PREFETCH_NODE,
    late_fetch_written_seeds,
    prefetch_blast_radius,
    prefetch_lines,
)
from autonomous_agent.grounding.reach import REACH_KEY, REACH_PHASE, reach_record
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.design_gate import build_design_gate
from autonomous_agent.nodes.req_gate import build_req_gate
from tests.unit.test_design_gate import GUIDANCE
from tests.unit.test_prefetch import REPOSITORIES, _Caller, _ledger
from tests.unit.test_scope import requirement, requirement_set

SEEDS = ["alpha-service@main", "beta-ui@main", "gamma-events@main", "ops-console@main"]


def _events(led: Any, node: str, phase: str | None = None) -> list[dict[str, Any]]:
    return [
        e
        for e in read_trace(led)
        if e.get("node") == node and (phase is None or e.get("phase") == phase)
    ]


def test_only_the_truncated_seeds_the_design_writes_are_fetched(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    caller = _Caller()
    prefetch_blast_radius(led, SEEDS, caller, cap=1)
    assert led[PREFETCH_KEY]["truncated_seeds"] == SEEDS[1:]
    before = len(caller.calls)

    # The design writes two surfaces: one cut seed, and one the pre-fetch already holds.
    fetched = late_fetch_written_seeds(led, ["gamma-events", "alpha-service", "elsewhere"], caller)
    assert fetched == ["gamma-events@main"]
    assert caller.calls[before:] == [(fetched[0], d) for d in sbr.DIRECTIONS]
    root = Path(led["shared"])
    for direction in sbr.DIRECTIONS:
        assert sbr.page_path(root, "gamma-events@main", direction).is_file()
        assert not sbr.page_path(root, "beta-ui@main", direction).exists()

    stash = led[PREFETCH_KEY]
    assert stash["late_fetched"] == ["gamma-events@main"]
    assert stash["truncated_seeds"] == SEEDS[1:], "the pre-fetch's own record is kept"
    late_pages = [p for p in stash["pages"] if p["space_id"] == "gamma-events@main"]
    assert [p["state"] for p in late_pages] == ["fetched", "fetched"]
    # One page event each, by the same node, marked late; one `blast_radius` event naming the seeds.
    page_events = [e for e in _events(led, PREFETCH_NODE) if e.get("late")]
    assert [(e["space_id"], e["role"]) for e in page_events] == [
        ("gamma-events@main", "architect_design")
    ] * 2
    (event,) = _events(led, "blast_radius", "late_fetch")
    assert event["late_fetched"] == ["gamma-events@main"]
    assert (event["pages"], event["errors"]) == (2, 0)

    # The hand-off does not call it unfetched; the still-cut seeds stay named.
    block = "\n".join(prefetch_lines(stash))
    cut_line = next(line for line in block.splitlines() if line.startswith("Seeds past the cap"))
    assert "gamma-events@main" not in cut_line and "beta-ui@main" in cut_line

    # Bounded and idempotent: a second gate run fetches nothing and records nothing more.
    assert late_fetch_written_seeds(led, ["gamma-events"], caller) == []
    assert len(caller.calls) == before + 2
    assert len(_events(led, "blast_radius", "late_fetch")) == 1


def test_nothing_to_fetch_leaves_no_event_and_never_raises(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    caller = _Caller()
    assert late_fetch_written_seeds(led, ["gamma-events"], caller) == [], "no stash"
    prefetch_blast_radius(led, SEEDS, caller, cap=1)
    before = len(caller.calls)
    assert late_fetch_written_seeds(led, ["alpha-service"], caller) == [], "writes no cut seed"
    assert late_fetch_written_seeds(led, ["gamma-events"], None) == [], "no caller"

    def broken(space_id: str, direction: str) -> str:
        raise RuntimeError("store down")

    assert late_fetch_written_seeds(led, ["gamma-events"], broken) == []
    assert len(caller.calls) == before
    # A seed whose pages failed is not called fetched: it stays named as cut and can be asked again.
    stash = led[PREFETCH_KEY]
    assert not stash.get("late_fetched")
    assert all(p["space_id"] != "gamma-events@main" for p in stash["pages"])
    assert late_fetch_written_seeds(led, ["gamma-events"], caller) == ["gamma-events@main"]


def test_the_reach_record_reads_the_late_pages(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    caller = _Caller()
    prefetch_blast_radius(led, ["alpha-service@main", "ops-console@main"], caller, cap=1)
    changed = ["ops-console@main::views.Panel#1"]
    before = reach_record(led[PREFETCH_KEY], ["ops-console"], "", changed)
    assert before.changed_outside_pages == changed and before.late_fetched == []
    late_fetch_written_seeds(led, ["ops-console"], caller)
    after = reach_record(led[PREFETCH_KEY], ["ops-console"], "", changed)
    assert after.changed_outside_pages == []
    assert after.late_fetched == ["ops-console@main"]
    assert after.as_dict()["late_fetched"] == ["ops-console@main"]


async def test_the_design_gate_fetches_late_and_says_so_on_the_reach_event(tmp_path: Path) -> None:
    led = _ledger(tmp_path)  # workspace = alpha-service
    rs = requirement_set(
        requirement("R1", existing_surfaces=["beta-ui@main::screens.History"]),
        requirement(
            "R2",
            existing_surfaces=["gamma-events@main::topics.out", "ops-console@main::views.Panel"],
        ),
    )
    caller = _Caller()
    await build_req_gate(
        led, blast_caller=caller, repositories=lambda: REPOSITORIES, prefetch_max=2
    ).invoke_async(rs.model_dump_json(), led)
    assert led[PREFETCH_KEY]["truncated_seeds"] == ["gamma-events@main", "ops-console@main"]

    story = UserStory.model_validate(
        {
            "id": "S-1",
            "requirement_ids": ["R1", "R2"],
            "title": "t",
            "description": "d",
            "test_plan": ["one"],
            "measurable_done": "done",
            "writes_under": ["alpha-service/src/", "ops-console/src/views/"],
        }
    )
    design = Design(
        markdown="# d",
        stories=[story],
        guidance=GUIDANCE,
        blast_radius=BlastRadius(
            changed=["alpha-service@main::a.b#1", "ops-console@main::views.Panel#1"],
            traced=["alpha-service@main::a.b#1", "ops-console@main::views.Panel#1"],
            impacts=[],
            summary="alpha-service and ops-console; beta-ui and gamma-events are untouched",
        ),
    )
    before = len(caller.calls)
    await build_design_gate(led, blast_caller=caller).invoke_async(design.model_dump_json(), led)
    assert caller.calls[before:] == [("ops-console@main", d) for d in sbr.DIRECTIONS]
    (late,) = _events(led, "blast_radius", "late_fetch")
    assert late["late_fetched"] == ["ops-console@main"]
    reach = next(
        e for e in _events(led, "blast_radius", REACH_PHASE) if e["role"] == "architect_design"
    )
    assert reach["late_fetched"] == ["ops-console@main"]
    assert reach["changed_outside_pages"] == []
    assert led[REACH_KEY]["architect_design"]["late_fetched"] == ["ops-console@main"]


async def test_a_gate_without_the_caller_is_the_gate_as_it_was(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    rs = requirement_set(requirement("R1", existing_surfaces=["ops-console@main::views.Panel"]))
    caller = _Caller()
    await build_req_gate(
        led, blast_caller=caller, repositories=lambda: REPOSITORIES, prefetch_max=1
    ).invoke_async(rs.model_dump_json(), led)
    story = UserStory.model_validate(
        {
            "id": "S-1",
            "requirement_ids": ["R1"],
            "title": "t",
            "description": "d",
            "test_plan": ["one"],
            "measurable_done": "done",
            "writes_under": ["ops-console/src/"],
        }
    )
    design = Design(
        markdown="# d",
        stories=[story],
        guidance=GUIDANCE,
        blast_radius=BlastRadius(
            changed=["ops-console@main::views.Panel#1"],
            traced=["ops-console@main::views.Panel#1"],
            impacts=[],
            summary="ops-console only",
        ),
    )
    await build_design_gate(led).invoke_async(design.model_dump_json(), led)
    assert _events(led, "blast_radius", "late_fetch") == []
    reach = next(
        e for e in _events(led, "blast_radius", REACH_PHASE) if e["role"] == "architect_design"
    )
    assert reach["late_fetched"] == []
    assert reach["changed_outside_pages"] == ["ops-console@main::views.Panel#1"]
