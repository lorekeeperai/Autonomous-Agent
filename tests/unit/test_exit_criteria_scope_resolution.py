"""Scope resolution against the estate, end to end.

1. A recorded `requirements.json` / `design.json` without the fields loads; a set with terms renders the
   table on `requirements.md`, the page and the hand-off verdict.
2. The prompts carry the scope sentences; the no-imperative guard and the corpus-noun deny list pass.
3. The stubbed pipeline on a fixture set records the `scope` events with the findings and `status.md`'s
   `## Scope`; a design reaching the excluded surface yields `scope_excluded_touched`.
4. `consumers_by_name` with a fake caller keeps outside hits, drops inside hits and honours the cap; the
   gate writes `consumers.md`, the `consumers` event, `reach_consumer_unaddressed` and
   `single_surface_design` on a one-surface design; without a caller the event says `skipped`.
5. `flow_facts.collect` carries `x.scope` and `x.consumers`; the overreach sweep is registered.
6. The docs carry the passages; `docs/operator-guide.md` names the feature, the fields, the findings.
"""

from __future__ import annotations

import json
from pathlib import Path

from autonomous_agent.contracts import Design, Requirement, UserStory
from autonomous_agent.grounding.consumers import (
    CONSUMERS_PHASE,
    REACH_CONSUMER_UNADDRESSED,
    SINGLE_SURFACE_DESIGN,
    SKIPPED_NO_CALLER,
    consumers_by_name,
)
from autonomous_agent.harness import flow_facts
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.design_gate import build_design_gate
from autonomous_agent.nodes.render import render_requirements
from autonomous_agent.nodes.req_gate import _verdict, build_req_gate
from autonomous_agent.nodes.scope import (
    SCOPE_EXCLUDED_TOUCHED,
    SCOPE_EXCLUDED_WITH_SURFACE,
    SCOPE_KEY,
    SCOPE_TERM_MISSING,
    SCOPE_UNLOOKED,
    SCOPE_UNRESOLVED,
)
from autonomous_agent.nodes.shared_pages import SHARED_PATHS, requirement_page
from autonomous_agent.nodes.terminal import SCOPE_HEADING, build_run_report
from autonomous_agent.roles.factory import BUSINESS_RESEARCH_PROMPT, load_prompt
from tests.harness import test_scope_record  # noqa: F401 - registers the overreach sweep
from tests.harness.recorded_runs import SWEEP_INVENTORY
from tests.harness.test_flow_facts import synthetic_run
from tests.harness.test_pathway_rule import CORPUS_NOUNS, NO_IMPERATIVE
from tests.unit.test_consumers import RESULTS, _caller
from tests.unit.test_scope import _collapsed, _ledger, requirement, requirement_set, term

ROOT = Path(__file__).resolve().parents[2]


def _doc(relative: str) -> str:
    return _collapsed((ROOT / relative).read_text(encoding="utf-8"))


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


async def test_exit_criteria_scope_resolution(tmp_path: Path) -> None:
    # --- 1. the fields are optional; the table is printed once per place -----------------------------
    bare = requirement("R9").model_dump(mode="json")
    del bare["scope_terms"]
    assert Requirement.model_validate(bare).scope_terms == [], "criterion 1"
    story = _story("S-9").model_dump(mode="json")
    del story["emits"]
    assert UserStory.model_validate(story).emits == [], "criterion 1"
    rs = requirement_set(
        requirement(
            "R1",
            assumption="the hub reporting stack has no notion of a return and is out of scope",
            scope_terms=[
                term(),  # excluded with evidence (ops-console)
                term(term="its history", kind="surface", resolution="undecided", evidence=[]),
                term(
                    term="a message",
                    kind="channel",
                    resolution="excluded",
                    evidence=[],
                    reason="assumed",
                ),
                term(
                    term="the payer",
                    kind="actor",
                    resolution="in_scope",
                    evidence=["alpha-service@main::a#1"],
                ),
            ],
        )
    )
    assert "| the operator's staff | actor | excluded | ops-console@main |" in render_requirements(
        rs
    )
    assert "## Scope terms" in requirement_page(rs.requirements[0]), "criterion 1"
    assert "excluded with evidence: the operator's staff" in _verdict(rs), "criterion 1"
    assert rs.guidance is not None
    guidance = rs.guidance

    # --- 2. the prompts, the guard and the deny list ----------------------------------------------
    business = load_prompt("business")
    assert (
        "## Scope terms" in business
        and "look it up in the estate before resolving it" in _collapsed(business)
    )
    assert "Asked to resolve a term of the ask" in _collapsed(load_prompt(BUSINESS_RESEARCH_PROMPT))
    architect = load_prompt("architect_design")
    assert "is a decision you inherit knowingly" in _collapsed(architect) and "`emits`" in architect
    section = business[
        business.index("## Scope terms") : business.index("## A constraint on scope")
    ]
    for name, text in (
        ("business", section),
        ("architect", architect),
        ("research", load_prompt(BUSINESS_RESEARCH_PROMPT)),
    ):
        hit = NO_IMPERATIVE.search(
            _collapsed(
                text if name != "architect" else text[text.index("A page's scope terms") :][:400]
            )
        )
        assert hit is None, f"criterion 2: {name}: {hit.group(0)!r}"
        hits = [n for n in CORPUS_NOUNS if n.lower() in text.lower() and n != "ts-travel"]
        assert not hits, f"criterion 2: {name} names {hits}"

    # --- 3. the stubbed pipeline records the scope events and renders the section -------------------
    led = _ledger(tmp_path)
    await build_req_gate(led).invoke_async(rs.model_dump_json(), led)
    req_event = next(
        e for e in read_trace(led) if e["node"] == "req_gate" and e.get("phase") == "scope"
    )
    kinds = {f["kind"] for f in req_event["findings"]}
    assert {
        SCOPE_EXCLUDED_WITH_SURFACE,
        SCOPE_UNRESOLVED,
        SCOPE_UNLOOKED,
        SCOPE_TERM_MISSING,
    } <= kinds, "criterion 3"
    assert led[SCOPE_KEY]["terms"][0]["assumption"].startswith(
        "the hub reporting stack"
    ), "criterion 3"
    design = Design(
        markdown="# d",
        stories=[
            _story("S-1", writes_under=["alpha-service/src/"], emits=["transfer_out"]),
            _story("S-2", writes_under=["scratch/ops-console/src/"]),
        ],
        guidance=guidance,
        blast_radius={"summary": "purely additive"},  # type: ignore[arg-type]
    )
    calls: list[str] = []
    await build_design_gate(led, search_caller=_caller(calls), emits_lookup_max=3).invoke_async(
        design.model_dump_json(), led
    )
    design_event = next(
        e for e in read_trace(led) if e["node"] == "design_gate" and e.get("phase") == "scope"
    )
    assert SCOPE_EXCLUDED_TOUCHED in {f["kind"] for f in design_event["findings"]}, "criterion 3"
    await build_run_report(led).invoke_async("{}", led)
    status = (Path(led["run_dir"]) / "status.md").read_text(encoding="utf-8")
    assert (
        status.index("## Guidance") < status.index(SCOPE_HEADING) < status.index("## Blast radius")
    ), "criterion 3"
    assert SCOPE_EXCLUDED_WITH_SURFACE in status and SCOPE_EXCLUDED_TOUCHED in status, "criterion 3"

    # --- 4. consumers by name: the function, the page, the event, the findings, `skipped` -----------
    # The cap is per story - both identifiers are one story's here.
    report = consumers_by_name(
        [("transfer_out", "S-1"), ("ReturnLapsed", "S-1")],
        _caller([]),
        own_surfaces={"alpha-service"},
        cap=1,
    )
    assert report.looked_up == 1 and report.truncated == ["ReturnLapsed"], "criterion 4: the cap"
    assert (
        set(report.consumers) == {"ops-console", "reporting-events-processor"}
        and report.inside_hits == 1
    )
    consumers_event = next(
        e
        for e in read_trace(led)
        if e["node"] == "blast_radius" and e.get("phase") == CONSUMERS_PHASE
    )
    assert calls == ["transfer_out"] and consumers_event["looked_up"] == 1, "criterion 4"
    assert REACH_CONSUMER_UNADDRESSED in {
        f["kind"] for f in consumers_event["findings"]
    }, "criterion 4"
    assert (
        Path(led["run_dir"]) / "shared" / SHARED_PATHS.design_consumers
    ).is_file(), "criterion 4: the page"
    # One surface + others named → single_surface_design; no caller → skipped.
    one = _ledger(tmp_path / "one")
    await build_req_gate(one).invoke_async(rs.model_dump_json(), one)
    narrow = Design(
        markdown="# d",
        stories=[_story("S-1", writes_under=["alpha-service/src/"], emits=["transfer_out"])],
        guidance=guidance,
        blast_radius={"summary": "purely additive"},  # type: ignore[arg-type]
    )
    await build_design_gate(one, search_caller=_caller([]), emits_lookup_max=3).invoke_async(
        narrow.model_dump_json(), one
    )
    event = next(
        e
        for e in read_trace(one)
        if e["node"] == "blast_radius" and e.get("phase") == CONSUMERS_PHASE
    )
    single = [f for f in event["findings"] if f["kind"] == SINGLE_SURFACE_DESIGN]
    assert (
        single
        and "the hub reporting stack" in single[0]["text"]
        and "ops-console" in single[0]["text"]
    ), "criterion 4"
    quiet = _ledger(tmp_path / "quiet")
    quiet["requirement_ids"] = ["R1"]
    await build_design_gate(quiet).invoke_async(narrow.model_dump_json(), quiet)
    skipped = next(
        e
        for e in read_trace(quiet)
        if e["node"] == "blast_radius" and e.get("phase") == CONSUMERS_PHASE
    )
    assert skipped["skipped"] == SKIPPED_NO_CALLER, "criterion 4"
    assert RESULTS, "the fake results drive criterion 4"

    # --- 5. the record and the sweep ----------------------------------------------------------------
    run = synthetic_run(tmp_path / "facts")
    trace = run / "aa-runs" / "demo-task-x-1" / "trace.jsonl"
    with trace.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {"node": "req_gate", "phase": "scope", "terms": 1, "counts": {}, "findings": []}
            )
            + "\n"
        )
        fh.write(
            json.dumps(
                {
                    "node": "blast_radius",
                    "phase": "consumers",
                    "identifiers": 0,
                    "looked_up": 0,
                    "truncated": [],
                    "consumers": {},
                    "findings": [],
                }
            )
            + "\n"
        )
    x = flow_facts.collect(run)["x"]
    assert x["scope"]["terms"] == 1 and x["consumers"]["identifiers"] == 0, "criterion 5"
    registered = [
        k
        for k, kinds in SWEEP_INVENTORY.items()
        if k.endswith("test_recorded_journals_measure_overreach")
    ]
    assert registered and all(
        set(SWEEP_INVENTORY[k]) == {"journals"} for k in registered
    ), "criterion 5"

    # --- 6. the docs --------------------------------------------------------------------------------
    design_doc = _doc(".sdd/DESIGN.md")
    assert "## Feature: Scope resolution against the estate" in design_doc, "criterion 6"
    assert "Names, not edges" in design_doc, "criterion 6: the Decision"
