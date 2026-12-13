"""Scope resolution against the estate.

A Business agent that resolves the ask's plain words
("staff", "history", "a message") once, and records the resolution as an `assumption` that excludes a part of
the estate, hands the exclusion to every later stage. The remedy is a structured, looked-up record of
the ask's actors, surfaces and channels (`Requirement.scope_terms`), printed where the next agent reads, and
gates that record narrowing as findings — never refusals, never an order to touch more.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.contracts import GuidanceRecord, Requirement, RequirementSet, ScopeTerm
from autonomous_agent.nodes.render import render_requirements
from autonomous_agent.nodes.req_gate import _verdict
from autonomous_agent.nodes.shared_pages import requirement_page
from autonomous_agent.roles.factory import BUSINESS_RESEARCH_PROMPT, load_prompt
from tests.unit.test_req_gate import GUIDANCE

HEADING = "## Blast radius — a mandatory step"


def _collapsed(text: str) -> str:
    return " ".join(text.split())


def _section(text: str) -> str:
    start = text.index(HEADING)
    after = text[start + len(HEADING) :]
    following = re.search(r"^## ", after, flags=re.MULTILINE)
    return HEADING + (after if following is None else after[: following.start()])


def term(**overrides: Any) -> ScopeTerm:
    base: dict[str, Any] = {
        "term": "the operator's staff",
        "kind": "actor",
        "resolution": "excluded",
        "evidence": ["ops-console@main"],
        "reason": "a screen the operator's staff read; the ask keeps to the bank's own view",
    }
    return ScopeTerm(**{**base, **overrides})


def requirement(rid: str = "R1", **overrides: Any) -> Requirement:
    base: dict[str, Any] = {
        "id": rid,
        "statement": "As a payer I want a payment returned so that a mistake is undone.",
        "input": "a payment id, an amount, a reason",
        "logic": "within seven days; never more than the payment",
        "measurable_output": "a return record with its state",
        "acceptance_criteria": ["WHEN a return is asked THE service SHALL record it"],
        "existing_surfaces": ["alpha-service@main::modules.api.handlers.postReturn#1"],
        "assumption": "the receiving bank answers through its backend",
    }
    return Requirement(**{**base, **overrides})


def requirement_set(*reqs: Requirement) -> RequirementSet:
    return RequirementSet(
        status="validated",
        requirements=list(reqs) or [requirement()],
        markdown="# Overview\n",
        guidance=GuidanceRecord.model_validate(GUIDANCE),
    )


# --- the field ------------------------------------------------------------------------------------


def test_scope_terms_are_optional_and_recorded_sets_load() -> None:
    plain = requirement()
    assert plain.scope_terms == []
    # The shape a recorded `requirements.json` has (no key) and the nullable shape Strands sends.
    data = plain.model_dump(mode="json")
    del data["scope_terms"]
    assert Requirement.model_validate(data).scope_terms == []
    assert Requirement.model_validate({**data, "scope_terms": None}).scope_terms == []
    with_terms = requirement(scope_terms=[term(), term(term="its history", kind="surface")])
    again = Requirement.model_validate_json(with_terms.model_dump_json())
    assert [t.term for t in again.scope_terms] == ["the operator's staff", "its history"]
    assert again.scope_terms[0].resolution == "excluded"
    # Bounds are findings, not refusals: an oversize term still loads.
    long = term(term="x" * 200, reason="y" * 500, evidence=["a@m", "b@m", "c@m", "d@m"])
    assert len(long.term) == 200
    with pytest.raises(ValueError):
        term(kind="place")
    with pytest.raises(ValueError):
        term(resolution="maybe")


# --- the prompts ----------------------------------------------------------------------------------


def test_the_business_prompt_lists_and_looks_up_scope_terms() -> None:
    text = _collapsed(load_prompt("business"))
    assert "## Scope terms" in text
    for phrase in (
        "every actor, surface and channel the ask names in plain words",
        "look it up in the estate before resolving it",
        "`search_spaces`",
        "`get_space_overview`",
        "`search_docs`",
        "`search_code`",
        "the estate's own vocabulary",
        "`in_scope` unless the ask excludes it",
        "an `excluded` resolution carries the evidence you looked at and the reason",
        "`scope_terms` is the structured record of what was looked up",
        # the two abstract examples
        "a role that several services show a screen to",
        "a message bus or a shared table",
    ):
        assert phrase in text, phrase
    assert "| `scope_terms` |" in text, "the field table names the field"


def test_the_researchers_and_the_architect_are_told() -> None:
    research = load_prompt(BUSINESS_RESEARCH_PROMPT)
    assert len(research.strip().splitlines()) <= 30
    collapsed = _collapsed(research)
    assert "Asked to resolve a term of the ask" in collapsed
    assert "space or component ids and one sentence" in collapsed
    architect = load_prompt("architect_design")
    collapsed = _collapsed(architect)
    assert (
        "an `excluded` term with estate evidence is a decision you inherit knowingly" in collapsed
    )
    assert "if your design touches its surface anyway, say so in the Overview" in collapsed
    assert len(_section(architect).strip().splitlines()) <= 25


# --- the pages ------------------------------------------------------------------------------------


def test_the_terms_table_is_printed_on_the_document_the_page_and_the_verdict() -> None:
    r1 = requirement(
        scope_terms=[
            term(),
            term(
                term="a message",
                kind="channel",
                resolution="in_scope",
                evidence=["bus-events@main::topics.transfer_out"],
                reason="the bus every notifier reads",
            ),
        ]
    )
    r2 = requirement("R2")
    rs = requirement_set(r1, r2)

    document = render_requirements(rs)
    assert "**Scope terms:**" in document
    assert "| Term | Kind | Resolution | Evidence | Reason |" in document
    assert "| the operator's staff | actor | excluded | ops-console@main |" in document
    r2_section = document.split("### Requirement R2")[1]
    assert "**Scope terms:**" not in r2_section, "no table when a requirement has no term"

    page = requirement_page(r1)
    assert page.index("## Assumption") < page.index("## Scope terms")
    assert "| a message | channel | in_scope | bus-events@main::topics.transfer_out |" in page
    bare = requirement_page(r2)
    assert bare.rstrip().endswith("## Scope terms\n\nnone")

    verdict = _verdict(rs)
    assert verdict.startswith("validated R1–R2 (2 requirements)")
    assert "2 scope terms, 1 excluded with evidence: the operator's staff" in verdict
    assert "scope terms" not in _verdict(requirement_set(r2))


# --- the record -----------------------------------------------------------------------------------

from autonomous_agent.config import Settings
from autonomous_agent.contracts import (
    BlastRadius,
    IntegrationPoint,
    UserStory,
)
from autonomous_agent.ledger import (
    RunLedger,
    new_run,
    read_trace,
    write_prompt_document,
)
from autonomous_agent.nodes.design_gate import build_design_gate
from autonomous_agent.nodes.req_gate import REQUIREMENTS_KEY, build_req_gate
from autonomous_agent.nodes.scope import (
    SCOPE_EXCLUDED_TOUCHED,
    SCOPE_EXCLUDED_WITH_SURFACE,
    SCOPE_IN_SCOPE_UNTOUCHED,
    SCOPE_KEY,
    SCOPE_TERM_MISSING,
    SCOPE_TERM_OVERSIZE,
    SCOPE_UNLOOKED,
    SCOPE_UNRESOLVED,
    design_scope_findings,
    scope_record,
    story_surfaces,
    surface_of,
)
from autonomous_agent.nodes.terminal import SCOPE_HEADING, build_run_report
from tests.unit.test_design_gate import GUIDANCE as DESIGN_GUIDANCE

ASK = (
    "Let a payment be returned. Both banks' staff get a message when a return is asked for; the "
    "operator's staff see each return beside its original payment in its history."
)


def _ledger(tmp_path: Path) -> RunLedger:
    settings = Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)})
    led = new_run(settings, "r1")
    write_prompt_document(led, ASK, source="cli", reference="t")
    return led


def _four_term_set() -> RequirementSet:
    r1 = requirement(
        "R1",
        scope_terms=[
            term(),  # excluded with evidence
            term(term="its history", kind="surface", resolution="undecided", evidence=[]),
            term(
                term="a message",
                kind="channel",
                resolution="excluded",
                evidence=[],
                reason="assumed",
            ),
            term(term="x" * 70, kind="data", resolution="in_scope", evidence=["beta-ui@main"]),
        ],
    )
    r2 = requirement(
        "R2",
        scope_terms=[
            term(
                term="the payer",
                kind="actor",
                resolution="in_scope",
                evidence=["alpha-service@main::modules.api.handlers.postReturn#1"],
            )
        ],
    )
    return requirement_set(r1, r2)


def test_scope_record_counts_and_names_the_five_findings() -> None:
    record = scope_record(_four_term_set(), ASK)
    assert record.counts["by_kind"] == {"actor": 2, "surface": 1, "channel": 1, "data": 1}
    assert record.counts["by_resolution"] == {"excluded": 2, "undecided": 1, "in_scope": 2}
    kinds = [f.kind for f in record.findings]
    assert kinds.count(SCOPE_EXCLUDED_WITH_SURFACE) == 1
    assert kinds.count(SCOPE_UNRESOLVED) == 1
    assert kinds.count(SCOPE_UNLOOKED) == 1
    assert kinds.count(SCOPE_TERM_OVERSIZE) == 1
    # "banks" is in the ask and in no term; "staff" and "history" and "message" are terms.
    missing = [f for f in record.findings if f.kind == SCOPE_TERM_MISSING]
    assert len(missing) == 1 and "heuristic" in missing[0].text.lower()
    assert "staff" not in missing[0].text and "history" not in missing[0].text
    excluded = next(f for f in record.findings if f.kind == SCOPE_EXCLUDED_WITH_SURFACE)
    assert "ops-console@main" in excluded.text and "R1" in excluded.text
    # Pure and total: an empty set and an empty ask record nothing and raise nothing.
    empty = scope_record(requirement_set(requirement("R9")), "")
    assert empty.terms == [] and empty.findings == []
    assert record.as_dict()["findings"][0]["kind"] == SCOPE_EXCLUDED_WITH_SURFACE


def test_surface_of_reads_ids_paths_and_services() -> None:
    assert surface_of("alpha-service@main::modules.api.handlers.postReturn#1") == "alpha-service"
    assert surface_of("ops-console@main") == "ops-console"
    assert surface_of("scratch/beta-ui/src/App.tsx") == "beta-ui"
    assert surface_of("alpha-service/modules/api/handlers.js") == "alpha-service"
    assert surface_of("ts-station-service/src/main/java/") == "ts-station-service"
    assert surface_of("reporting hub") == "reporting hub"
    assert surface_of("") == ""
    story = UserStory(
        id="S-1",
        requirement_ids=["R1"],
        title="t",
        description="d",
        integration_points=[
            IntegrationPoint(
                service="gamma-events",
                api="POST /x",
                direction="push",
                evidence="gamma-events@main::a.b#1",
            )
        ],
        test_plan=["one"],
        measurable_done="done",
        writes_under=["scratch/beta-ui/src/", "alpha-service/modules/"],
    )
    assert story_surfaces(story) == {"alpha-service", "beta-ui", "gamma-events"}


async def test_req_gate_records_the_scope_event_and_status_renders_the_section(
    tmp_path: Path,
) -> None:
    led = _ledger(tmp_path)
    rs = _four_term_set()
    await build_req_gate(led).invoke_async(rs.model_dump_json(), led)
    events = [e for e in read_trace(led) if e["node"] == "req_gate" and e.get("phase") == "scope"]
    assert len(events) == 1
    event = events[0]
    assert event["terms"] == 5 and event["counts"]["by_resolution"]["excluded"] == 2
    assert sorted({f["kind"] for f in event["findings"]}) == sorted(
        {
            SCOPE_EXCLUDED_WITH_SURFACE,
            SCOPE_UNRESOLVED,
            SCOPE_UNLOOKED,
            SCOPE_TERM_OVERSIZE,
            SCOPE_TERM_MISSING,
        }
    )
    assert led[SCOPE_KEY]["terms"][0]["term"] == "the operator's staff"
    # The exit event is still the last req_gate event.
    assert [e["phase"] for e in read_trace(led) if e["node"] == "req_gate"][-1] == "exit"
    await build_run_report(led).invoke_async("{}", led)
    status = (Path(led["run_dir"]) / "status.md").read_text(encoding="utf-8")
    assert (
        status.index("## Guidance") < status.index(SCOPE_HEADING) < status.index("## Blast radius")
    )
    section = status[status.index(SCOPE_HEADING) : status.index("## Blast radius")]
    assert "| the operator's staff | actor | excluded | ops-console@main |" in section
    assert SCOPE_EXCLUDED_WITH_SURFACE in section and SCOPE_TERM_MISSING in section
    # A run without the event says so, and the heading set is constant.
    bare = _ledger(tmp_path / "bare")
    await build_run_report(bare).invoke_async("{}", bare)
    bare_status = (Path(bare["run_dir"]) / "status.md").read_text(encoding="utf-8")
    assert f"{SCOPE_HEADING}\n\nnone recorded" in bare_status


def _design(*stories: UserStory) -> Any:
    from autonomous_agent.contracts import Design

    return Design(
        markdown="# d",
        stories=list(stories),
        guidance=DESIGN_GUIDANCE,
        blast_radius=BlastRadius(summary="purely additive"),
    )


def _story(sid: str, **overrides: Any) -> UserStory:
    base: dict[str, Any] = {
        "id": sid,
        "requirement_ids": ["R1"],
        "title": "t",
        "description": "d",
        "test_plan": ["one"],
        "measurable_done": "done",
    }
    return UserStory(**{**base, **overrides})


async def test_design_gate_cross_checks_the_terms_and_the_note_names_the_surfaces(
    tmp_path: Path,
) -> None:
    led = _ledger(tmp_path)
    rs = requirement_set(
        requirement(
            "R1",
            scope_terms=[
                term(),  # excluded: ops-console
                term(
                    term="the payer",
                    kind="actor",
                    resolution="in_scope",
                    evidence=["alpha-service@main::a#1"],
                ),
                term(
                    term="a message",
                    kind="channel",
                    resolution="in_scope",
                    evidence=["bus-events@main"],
                ),
            ],
        )
    )
    await build_req_gate(led).invoke_async(rs.model_dump_json(), led)
    # S-1 stays inside alpha-service; S-2 writes into the excluded ops-console; nobody names bus-events.
    design = _design(
        _story("S-1", writes_under=["alpha-service/src/"]),
        _story("S-2", writes_under=["scratch/ops-console/src/"]),
    )
    result = await build_design_gate(led).invoke_async(design.model_dump_json(), led)
    events = [
        e for e in read_trace(led) if e["node"] == "design_gate" and e.get("phase") == "scope"
    ]
    assert len(events) == 1
    kinds = sorted(f["kind"] for f in events[0]["findings"])
    assert kinds == [SCOPE_EXCLUDED_TOUCHED, SCOPE_IN_SCOPE_UNTOUCHED]
    touched = next(f for f in events[0]["findings"] if f["kind"] == SCOPE_EXCLUDED_TOUCHED)
    assert "ops-console" in touched["text"] and "S-2" in touched["text"]
    untouched = next(f for f in events[0]["findings"] if f["kind"] == SCOPE_IN_SCOPE_UNTOUCHED)
    assert "bus-events" in untouched["text"]
    assert events[0]["surfaces"] == ["alpha-service", "ops-console"]
    # The children's note names the in-scope surfaces in one line.
    from autonomous_agent.nodes.base import payload_of

    note = payload_of(result.results["design_gate"])
    assert "in scope by the Business Agent's lookups: alpha-service, bus-events" in note
    # Pure form: the same findings from the stashed record and the design.
    findings = design_scope_findings(led[SCOPE_KEY], design)
    assert sorted(f.kind for f in findings) == kinds
    # Without a stash (a run recorded before the field) the gate records nothing and refuses nothing.
    older = _ledger(tmp_path / "older")
    older["requirement_ids"] = ["R1"]
    older[REQUIREMENTS_KEY] = []
    await build_design_gate(older).invoke_async(design.model_dump_json(), older)
    assert [
        e for e in read_trace(older) if e["node"] == "design_gate" and e.get("phase") == "scope"
    ] == []


# --- a single-surface design is a declared choice; the guards --------------------------------------

from autonomous_agent.grounding.consumers import (
    CONSUMERS_PHASE,
    SINGLE_SURFACE_DESIGN,
)
from tests.harness.test_pathway_rule import CORPUS_NOUNS, NO_IMPERATIVE


async def test_single_surface_design_is_a_finding_not_a_refusal(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    rs = requirement_set(
        requirement(
            "R1",
            assumption="the hub reporting stack has no notion of a return and is out of scope",
            scope_terms=[
                term(term="the operator's staff", evidence=["ops-console@main"]),
                term(
                    term="a message",
                    kind="channel",
                    resolution="in_scope",
                    evidence=["bus-events@main"],
                ),
            ],
        )
    )
    await build_req_gate(led).invoke_async(rs.model_dump_json(), led)
    # Every story stays inside alpha-service while the terms name ops-console and bus-events.
    design = _design(
        _story("S-1", writes_under=["alpha-service/src/a/"], emits=["transfer_out"]),
        _story("S-2", writes_under=["alpha-service/src/b/"]),
    )

    def caller(identifier: str) -> str:
        return "reporting-events-processor@main::handlers.onTransferOut#2\n"

    result = await build_design_gate(led, search_caller=caller, emits_lookup_max=5).invoke_async(
        design.model_dump_json(), led
    )
    event = next(
        e
        for e in read_trace(led)
        if e["node"] == "blast_radius" and e.get("phase") == CONSUMERS_PHASE
    )
    single = [f for f in event["findings"] if f["kind"] == SINGLE_SURFACE_DESIGN]
    assert len(single) == 1
    text = single[0]["text"]
    assert "alpha-service" in text and "bus-events" in text and "reporting-events-processor" in text
    assert (
        "the hub reporting stack has no notion of a return" in text
    ), "the Business assumption is quoted"
    assert "ops-console" in text, "the excluded surface is named"
    # A finding: the design was accepted and handed over.
    from autonomous_agent.nodes.base import payload_of

    assert payload_of(result.results["design_gate"]).startswith("# Hand-off from design_gate")
    exit_event = next(
        e for e in read_trace(led) if e["node"] == "design_gate" and e.get("phase") == "exit"
    )
    assert SINGLE_SURFACE_DESIGN in exit_event["consumers_findings"]
    # Two surfaces in the design, or nothing else named: no finding.
    wide = _ledger(tmp_path / "wide")
    await build_req_gate(wide).invoke_async(rs.model_dump_json(), wide)
    two = _design(
        _story("S-1", writes_under=["alpha-service/"]),
        _story("S-2", writes_under=["scratch/bus-events/"]),
    )
    await build_design_gate(wide, search_caller=lambda _i: "", emits_lookup_max=5).invoke_async(
        two.model_dump_json(), wide
    )
    event = next(
        e
        for e in read_trace(wide)
        if e["node"] == "blast_radius" and e.get("phase") == CONSUMERS_PHASE
    )
    assert not [f for f in event["findings"] if f["kind"] == SINGLE_SURFACE_DESIGN]


def test_no_new_sentence_orders_a_change_and_no_corpus_noun_is_shipped() -> None:
    business = load_prompt("business")
    section = business[
        business.index("## Scope terms") : business.index("## A constraint on scope")
    ]
    architect = load_prompt("architect_design")
    sentence = architect[
        architect.index("A page's scope terms") : architect.index("say so in the Overview") + 25
    ]
    research = load_prompt(BUSINESS_RESEARCH_PROMPT)
    for name, text in (
        ("business", section),
        ("architect", sentence),
        ("business_research", research),
    ):
        hit = NO_IMPERATIVE.search(_collapsed(text))
        assert hit is None, f"{name}: {hit.group(0)!r}"
        hits = [n for n in CORPUS_NOUNS if n.lower() in text.lower() and n != "ts-travel"]
        assert not hits, f"{name} names {hits}"
