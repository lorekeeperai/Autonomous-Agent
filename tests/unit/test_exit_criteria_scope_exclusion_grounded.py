"""Scope exclusion grounded in the ask, end to end.

One pass over recorded shapes, end to end through the product's own pieces: the local Business
answer (`email notification` excluded on an assumption, the estate's notification route as evidence, the
ask's "one message") is re-asked exactly once by a real Strands agent whose provider is scripted, while
both sides' `card` exclusions (quoted from the ask) are not; the second answer is accepted; `req_gate`'s
record carries the re-asked term and the assumed exclusion; the Architect's page lists it; `design_gate`
records the stated and observed decisions; the facts dump reads them back.
"""

from __future__ import annotations

import json
from pathlib import Path

from strands import Agent

from autonomous_agent.contracts import RequirementSet, ScopeDecision
from autonomous_agent.harness import flow_facts
from autonomous_agent.ledger import RUN_INPUT_DOCUMENT, prompt_document
from autonomous_agent.nodes.req_gate import shared_pages
from autonomous_agent.nodes.scope import (
    ASSUMED_EXCLUSIONS_PAGE,
    SCOPE_ASSUMED_EXCLUSION,
    assumed_exclusion_event,
    scope_record,
)
from autonomous_agent.nodes.segments import assemble_design
from autonomous_agent.scope_basis import ScopeBasisHook, exclusion_issues
from tests.harness.test_flow_facts import synthetic_run
from tests.unit.test_scope_basis import ASK, card, requirement_set, term
from tests.unit.test_segment_description_cap import ScriptedModel
from tests.unit.test_segments import design_sketch, story
from tests.unit.test_task_gate import _ledger

#: A card exclusion, with the basis it states.
AGENTCORE_CARD = card(term="card", basis_quote="never by card")


def test_exit_criteria_scope_exclusion_grounded(tmp_path: Path) -> None:
    # (1) the pure check: local email exclusion is an issue; both card exclusions are clean.
    local = RequirementSet.model_validate(requirement_set(term(), card()))
    assert [i.term for i in exclusion_issues(local.requirements, ASK)] == ["email notification"]
    agentcore = RequirementSet.model_validate(requirement_set(AGENTCORE_CARD))
    assert exclusion_issues(agentcore.requirements, ASK) == []

    # (2) a real agent: exactly one re-ask, the second answer accepted with the record on it.
    led, _settings = _ledger(tmp_path / "run")
    (Path(led["run_dir"]) / RUN_INPUT_DOCUMENT).write_text(
        prompt_document(led, ASK), encoding="utf-8"
    )
    model = ScriptedModel(
        [
            ("RequirementSet", requirement_set(term(), card())),
            ("RequirementSet", requirement_set(term(), card())),
        ]
    )
    agent = Agent(
        model=model,
        structured_output_model=RequirementSet,
        hooks=[ScopeBasisHook("business", led)],
        callback_handler=None,
    )
    answered = agent(ASK).structured_output
    assert isinstance(answered, RequirementSet) and len(model.calls) == 2
    assert answered.scope_reasked == ["R8 email notification"]

    # (3) req_gate's record and the Architect's page.
    record = scope_record(answered, ASK)
    assert record.reasked_terms == ["R8 email notification"]
    assert SCOPE_ASSUMED_EXCLUSION in [f.kind for f in record.findings]
    pages = dict(shared_pages(answered))
    assert "email notification" in pages[ASSUMED_EXCLUSIONS_PAGE]

    # (4) design_gate: the Architect reverses it, a story reaches the notification service.
    s6 = story("S1").model_copy(update={"writes_under": ["ts-notification-service/src/main/java/"]})
    design = assemble_design(design_sketch("S1"), [[s6]]).model_copy(
        update={
            "scope_decisions": [
                ScopeDecision(term="email notification", decision="reversed", reason="one message")
            ]
        }
    )
    event = assumed_exclusion_event(record.as_dict(), design)
    assert event is not None
    [row] = event["decisions"]
    assert (row["stated"], row["observed"], row["reasked"]) == ("reversed", "reversed", True)

    # (5) the facts dump reads it back.
    run = synthetic_run(tmp_path / "dump")
    trace = run / "aa-runs" / "demo-task-x-1" / "trace.jsonl"
    with trace.open("a", encoding="utf-8") as fh:
        for e in (
            {
                "node": "req_gate",
                "phase": "scope",
                "terms": len(record.terms),
                "counts": record.counts,
                "reasked_terms": record.reasked_terms,
                "basis": [],
                "findings": [f.as_dict() for f in record.findings],
            },
            event,
        ):
            fh.write(json.dumps(e) + "\n")
    scope = flow_facts.collect(run)["x"]["scope"]
    assert scope["reasked_terms"] == ["R8 email notification"]
    assert scope["assumed_exclusions"][0]["observed"] == "reversed"
