"""The pre-fetched blast radius and the reach check, end to end.

1. On a fixture set with two surfaces and a fake caller the pre-fetch writes the start repository's and
   the surfaces' pages both ways under the tool's names, records one event per page and the `done`
   summary; a later `blast_radius_of` reads `cached`; the cap truncates with a finding; an unknown name
   is `unresolved`.
2. The Architect's note, the researchers' preamble and the children's note carry the pages block; both
   role prompts carry the two sentences within 25 lines; `design/blast_radius.md` carries
   `## Pre-fetched pages`.
3. The design gate's `reach` event classifies covered / dismissed / unaddressed and
   `changed_outside_pages` with the consumers lookup as the third direction; the task gate repeats it;
   `status.md` carries the reach lines.
4. `flow_facts.collect` carries `x.blast_radius.prefetch` and `x.blast_radius.reach`.
5. The docs carry the dated passages (`docs/operator-guide.md` the setting, the events, the findings).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from autonomous_agent.contracts import BlastRadius, Design, Impact, UserStory
from autonomous_agent.grounding import space_blast_radius as sbr
from autonomous_agent.grounding.prefetch import (
    PREFETCH_KEY,
    PREFETCH_NODE,
    PREFETCH_TRUNCATED,
    UNRESOLVED,
    prefetch_block,
)
from autonomous_agent.grounding.reach import CHANGED_OUTSIDE_PAGES, REACH_PHASE, REACH_UNADDRESSED
from autonomous_agent.grounding.research_dispatch import research_prompt
from autonomous_agent.harness import flow_facts
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.base import payload_of
from autonomous_agent.nodes.design_gate import DESIGN_KEY, build_design_gate
from autonomous_agent.nodes.dev_pool import _story_note
from autonomous_agent.nodes.req_gate import build_req_gate
from autonomous_agent.nodes.shared_pages import SHARED_PATHS
from autonomous_agent.nodes.task_gate import build_task_gate
from autonomous_agent.nodes.terminal import build_run_report
from autonomous_agent.roles.factory import load_prompt
from tests.harness.test_flow_facts import synthetic_run
from tests.unit.test_design_gate import GUIDANCE as DESIGN_GUIDANCE
from tests.unit.test_prefetch import REPOSITORIES, _Caller, _ledger
from tests.unit.test_scope import requirement, requirement_set
from tests.unit.test_task_gate import plan as make_plan
from tests.unit.test_task_gate import task as make_task

ROOT = Path(__file__).resolve().parents[2]
HEADING = "## Blast radius — a mandatory step"


def _doc(relative: str) -> str:
    return " ".join((ROOT / relative).read_text(encoding="utf-8").split())


def _section(text: str) -> str:
    start = text.index(HEADING)
    after = text[start + len(HEADING) :]
    following = re.search(r"^## ", after, flags=re.MULTILINE)
    return HEADING + (after if following is None else after[: following.start()])


def _story(sid: str, **overrides: object) -> UserStory:
    base: dict[str, object] = {
        "id": sid,
        "requirement_ids": ["R1"],
        "title": "t",
        "description": "d",
        "test_plan": ["one"],
        "measurable_done": "done",
    }
    return UserStory.model_validate({**base, **overrides})


async def test_exit_criteria_prefetched_blast_radius(tmp_path: Path) -> None:
    # --- 1. the pre-fetch -------------------------------------------------------------------------------
    led = _ledger(tmp_path)  # workspace = alpha-service
    rs = requirement_set(
        requirement("R1", existing_surfaces=["beta-ui@main::screens.History"]),
        requirement(
            "R2", existing_surfaces=["gamma-events@main::topics.transfer_out", "nope-svc@main::x"]
        ),
    )
    caller = _Caller(errors={"gamma-events@main"})
    result = await build_req_gate(
        led, blast_caller=caller, repositories=lambda: REPOSITORIES, prefetch_max=2
    ).invoke_async(rs.model_dump_json(), led)
    stash = led[PREFETCH_KEY]
    assert stash["seeds"] == [
        "alpha-service@main",
        "beta-ui@main",
    ], "criterion 1: the start repository first"
    assert stash["truncated_seeds"] == ["gamma-events@main"] and stash["unresolved"] == ["nope-svc"]
    kinds = {f["kind"] for f in stash["findings"]}
    assert {PREFETCH_TRUNCATED, UNRESOLVED} <= kinds, "criterion 1"
    root = Path(led["shared"])
    for space in stash["seeds"]:
        for direction in sbr.DIRECTIONS:
            assert sbr.page_path(root, space, direction).is_file(), (
                "criterion 1",
                space,
                direction,
            )
    events = [e for e in read_trace(led) if e["node"] == PREFETCH_NODE]
    assert [e["phase"] for e in events] == ["fetched"] * 4 + ["done"], "criterion 1"
    tool = sbr.build_blast_radius_tool(root, caller, ledger=led, role="architect_design")
    before = len(caller.calls)
    assert (
        "1 cached, 0 fetched" in tool(["beta-ui@main"], "downstream")
        and len(caller.calls) == before
    ), "criterion 1: the cache hit"

    # --- 2. the hand-off ---------------------------------------------------------------------------------
    architect_note = payload_of(result.results["req_gate"])
    assert "Blast radius pages already fetched for this run" in architect_note, "criterion 2"
    assert research_prompt(1, 1, "q", preamble=prefetch_block(stash)).startswith(
        "Blast radius pages already fetched"
    ), "criterion 2"
    radius = BlastRadius(
        changed=["alpha-service@main::a.b#1", "omega@main::z#1"],
        traced=["alpha-service@main::a.b#1", "omega@main::z#1"],
        impacts=[
            Impact(
                component="beta-ui@main::s.H#1",
                service="beta-ui@main",
                files=["s.tsx"],
                effect="renders",
                repaired_by="S-1",
            )
        ],
        summary="purely about alpha-service; nothing else",
    )
    design = Design(
        markdown="# d",
        stories=[
            _story(
                "S-1",
                requirement_ids=["R1", "R2"],
                writes_under=["alpha-service/src/"],
                emits=["transfer_out"],
            )
        ],
        guidance=DESIGN_GUIDANCE,
        blast_radius=radius,
    )
    result = await build_design_gate(
        led, search_caller=lambda _i: "reporting-events-processor@main::h#1\n", emits_lookup_max=4
    ).invoke_async(design.model_dump_json(), led)
    children_note = payload_of(result.results["design_gate"])
    assert "Blast radius pages already fetched for this run" in children_note, "criterion 2"
    assert "Blast radius pages already fetched" in _story_note(
        design.stories[0], design, ["R1"], prefetch=stash
    ), "criterion 2"
    for role in ("architect_design", "developer"):
        section = _section(load_prompt(role))
        assert "pages are pre-fetched and named in your input" in " ".join(
            section.split()
        ), f"criterion 2: {role}"
        assert len(section.strip().splitlines()) <= 25, f"criterion 2: {role}"
    page = (root / SHARED_PATHS.blast_radius).read_text(encoding="utf-8")
    assert (
        page.startswith("# Blast radius\n\n## Pre-fetched pages\n") and "## Reach" in page
    ), "criterion 2"

    # --- 3. the reach check ------------------------------------------------------------------------------
    reach = next(
        e
        for e in read_trace(led)
        if e["node"] == "blast_radius"
        and e.get("phase") == REACH_PHASE
        and e["role"] == "architect_design"
    )
    assert [r["service"] for r in reach["covered"]] == ["beta-ui@main"], "criterion 3"
    unaddressed = {r["service"]: r["source"] for r in reach["unaddressed"]}
    assert unaddressed == {
        "gamma-events@main": "blast_radius/alpha-service@main.upstream.md",
        "reporting-events-processor": "consumers",
    }, "criterion 3"
    assert reach["changed_outside_pages"] == ["omega@main::z#1"], "criterion 3"
    assert {f["kind"] for f in reach["findings"]} == {
        REACH_UNADDRESSED,
        CHANGED_OUTSIDE_PAGES,
    }, "criterion 3"
    led["story_ids"] = ["S-1"]
    led[DESIGN_KEY] = design.model_dump(mode="json")
    settings = __import__("autonomous_agent.config", fromlist=["Settings"]).Settings.from_env(
        {"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)}
    )
    plan = make_plan(make_task("T-1", stories=["S-1"], reqs=["R1", "R2"])).model_copy(
        update={
            "blast_radius": BlastRadius(
                changed=["alpha-service@main::a.b#1"],
                traced=["alpha-service@main::a.b#1"],
                impacts=[],
                summary="gamma-events reads nothing this plan changes",
            )
        }
    )
    led["requirement_ids"] = ["R1", "R2"]
    await build_task_gate(led, settings).invoke_async(plan.model_dump_json(), led)
    plan_reach = next(
        e
        for e in read_trace(led)
        if e["node"] == "blast_radius"
        and e.get("phase") == REACH_PHASE
        and e["role"] == "developer"
    )
    assert [r["service"] for r in plan_reach["dismissed"]] == [
        "gamma-events@main"
    ], "criterion 3: the plan's summary dismisses"
    await build_run_report(led).invoke_async("{}", led)
    status = (Path(led["run_dir"]) / "status.md").read_text(encoding="utf-8")
    assert (
        "**Reach (architect_design):** affected 3 · covered 1 · dismissed 0 · unaddressed 2"
        in status
    ), "criterion 3"
    assert "**Reach (developer):**" in status, "criterion 3"

    # --- 4. the record -----------------------------------------------------------------------------------
    run = synthetic_run(tmp_path / "facts")
    trace = run / "aa-runs" / "demo-task-x-1" / "trace.jsonl"
    with trace.open("a", encoding="utf-8") as fh:
        for event in read_trace(led):
            if event["node"] in (PREFETCH_NODE, "blast_radius"):
                fh.write(json.dumps(event) + "\n")
    x = flow_facts.collect(run)["x"]
    assert x["blast_radius"]["prefetch"]["seeds"] == 2 and x["blast_radius"]["prefetch"][
        "page_states"
    ] == {"fetched": 4}, "criterion 4"
    assert (
        x["blast_radius"]["reach"]["architect_design"]["counts"]["unaddressed"] == 2
    ), "criterion 4"

    # --- 5. the docs -------------------------------------------------------------------------------------
    assert "## Feature: Pre-fetched blast radius and the reach check" in _doc(
        ".sdd/DESIGN.md"
    ), "criterion 5"
