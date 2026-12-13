"""Requirements stay the size of the ask.

`ask_clauses` splits the ask into its statements and measures criteria per clause; inside a Business
run `RequirementSet` refuses the first answer above the threshold once and accepts the second; the
requirements gate records the ratio and leaves a finding standing when the second answer is still above.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from strands import Agent

from autonomous_agent import ask_clauses
from autonomous_agent.ask_clauses import ASK_RATIO_PHASE, clauses, criteria_count, ratio
from autonomous_agent.config import CRITERIA_PER_CLAUSE_MAX_ENV, Settings
from autonomous_agent.contracts import RequirementSet
from autonomous_agent.ledger import RUN_INPUT_DOCUMENT, new_run, prompt_document, read_trace
from autonomous_agent.nodes.base import payload_of
from autonomous_agent.nodes.req_gate import build_req_gate, gate_status
from autonomous_agent.scope_basis import SCOPE_BASIS_STATE, ScopeBasisHook, ScopeBasisState
from autonomous_agent.standing import standing_findings
from tests.unit.test_req_gate import _state
from tests.unit.test_segment_description_cap import ScriptedModel, _tool_results

#: Two sentences and a done-when sentence of two parts: four clauses.
ASK = (
    "Let a customer move an order to another delivery day. The price difference is charged to the "
    "account. Done when: the order moves or nothing changes; one message states the new day."
)
SUPPORTED = [
    "the order moves to the chosen day",
    "the price difference is charged to the account",
    "the order moves or nothing changes",
    "one message states the new day",
]
INVENTED = [
    "the move completes within 200 ms",
    "an audit record is written for every move",
    "the customer can undo the move for 24 hours",
    "a dashboard shows the moves per day",
    "moves are rate limited per customer",
    "a moved order is flagged in the weekly report",
    "the customer receives a second message a day before delivery",
    "the move is refused on a public holiday",
    "a courier can decline the new day",
    "the warehouse confirms the move within an hour",
    "a moved order keeps its loyalty points",
    "a move is logged with the device it came from",
]
SURFACE = "orders@main::route:POST:/api/v1/orders/move"


def requirement_set(criteria: list[str], **over: Any) -> dict[str, Any]:
    requirement = {
        "id": "R1",
        "statement": "A customer moves an order to another delivery day.",
        "input": "the order and the day",
        "logic": "move, then charge",
        "measurable_output": "one message",
        "acceptance_criteria": list(criteria),
        "existing_surfaces": [SURFACE],
    }
    return {
        "status": "validated",
        "requirements": [requirement | over],
        "markdown": "# Requirements",
        "guidance": {
            "sources": ["wiki@main::Product Standards"],
            "fallback_used": False,
            "queries": ["requirement template"],
            "summary": "input / logic / measurable output",
        },
    }


OVER = requirement_set(SUPPORTED + INVENTED)
WITHIN = requirement_set(SUPPORTED)


@pytest.fixture(autouse=True)
def _default_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(CRITERIA_PER_CLAUSE_MAX_ENV, "3.0")


@pytest.fixture
def armed() -> Any:
    state = ScopeBasisState(ask=ASK)
    token = SCOPE_BASIS_STATE.set(state)
    yield state
    SCOPE_BASIS_STATE.reset(token)


# --- clauses and ratio ---------------------------------------------------------------------------


def test_clauses_are_the_sentences_and_the_parts_of_a_done_when_sentence() -> None:
    assert clauses(ASK) == [
        "Let a customer move an order to another delivery day",
        "The price difference is charged to the account",
        "the order moves or nothing changes",
        "one message states the new day",
    ]


def test_a_semicolon_outside_a_done_when_sentence_does_not_split() -> None:
    assert clauses("Charge the account; never the card. Send one message.") == [
        "Charge the account; never the card",
        "Send one message",
    ]


def test_lines_bullets_and_decimals_are_read_as_written() -> None:
    ask = (
        "# Order moves\n\n- Move the order, e.g. to the next day.\n- Keep the fee at 2.5 percent\n"
    )
    assert clauses(ask) == [
        "Move the order, e.g. to the next day",
        "Keep the fee at 2.5 percent",
    ]


def test_an_empty_ask_has_no_clauses_and_a_ratio_of_zero() -> None:
    loaded = RequirementSet.model_validate(OVER)
    assert clauses("") == [] and clauses("  \n") == []
    assert ratio(loaded, "") == 0.0


def test_the_ratio_is_criteria_over_clauses() -> None:
    loaded = RequirementSet.model_validate(OVER)
    assert criteria_count(loaded) == 16
    assert ratio(loaded, ASK) == 16 / 4
    assert ratio(RequirementSet.model_validate(WITHIN), ASK) == 1.0


def test_a_criterion_marked_assumed_counts_like_any_other() -> None:
    marked = requirement_set(SUPPORTED + [f"Assumed: {c}" for c in INVENTED])
    assert ratio(RequirementSet.model_validate(marked), ASK) == 16 / 4


# --- the validator -------------------------------------------------------------------------------


def test_outside_a_business_run_the_validator_never_refuses() -> None:
    assert SCOPE_BASIS_STATE.get() is None
    loaded = RequirementSet.model_validate(OVER)
    assert loaded.ask_ratio_reasked is False


def test_the_first_answer_above_the_threshold_is_refused_once(armed: ScopeBasisState) -> None:
    with pytest.raises(ValidationError) as caught:
        RequirementSet.model_validate(OVER)
    message = str(caught.value)
    assert "4.00" in message and "3.0" in message
    assert "16 acceptance criteria" in message and "4 clauses" in message
    assert "drop" in message and "`Assumed:`" in message
    assert "keep every criterion a clause does support" in message
    assert ask_clauses.state_of(armed).rejections == 1


def test_the_second_answer_is_accepted_whatever_its_ratio(armed: ScopeBasisState) -> None:
    with pytest.raises(ValidationError):
        RequirementSet.model_validate(OVER)
    second = RequirementSet.model_validate(OVER)
    assert second.ask_ratio_reasked is True
    third = RequirementSet.model_validate(OVER)
    assert third.ask_ratio_reasked is True
    assert ask_clauses.state_of(armed).rejections == 1


def test_an_answer_within_the_threshold_is_never_refused(armed: ScopeBasisState) -> None:
    loaded = RequirementSet.model_validate(WITHIN)
    assert loaded.ask_ratio_reasked is False
    assert ask_clauses.state_of(armed).rejections == 0


def test_about_two_criteria_per_clause_are_not_re_asked_at_the_default(
    armed: ScopeBasisState,
) -> None:
    from autonomous_agent import project_config

    assert project_config.default("criteria_per_clause_max") == 3.0
    sound = requirement_set(SUPPORTED + INVENTED[:5])
    loaded = RequirementSet.model_validate(sound)
    assert ratio(loaded, ASK) == 9 / 4
    assert loaded.ask_ratio_reasked is False
    assert ask_clauses.state_of(armed).rejections == 0


def test_a_threshold_of_zero_switches_the_check_off(
    armed: ScopeBasisState, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(CRITERIA_PER_CLAUSE_MAX_ENV, "0")
    loaded = RequirementSet.model_validate(OVER)
    assert loaded.ask_ratio_reasked is False
    assert ask_clauses.state_of(armed).rejections == 0


def test_a_blocked_set_and_an_empty_ask_are_never_refused(armed: ScopeBasisState) -> None:
    blocked = {"status": "blocked", "blocked_reason": "irreconcilable", "requirements": []}
    assert RequirementSet.model_validate(blocked).status == "blocked"
    armed.ask = ""
    assert RequirementSet.model_validate(OVER).ask_ratio_reasked is False
    assert ask_clauses.state_of(armed).rejections == 0


def test_the_model_cannot_claim_the_reask_itself(armed: ScopeBasisState) -> None:
    loaded = RequirementSet.model_validate(WITHIN | {"ask_ratio_reasked": True})
    assert loaded.ask_ratio_reasked is False
    assert "ask_ratio_reasked" not in json.dumps(RequirementSet.model_json_schema())


def test_the_check_removes_nothing_from_the_set(armed: ScopeBasisState) -> None:
    """Recall: surfaces, scope terms and criteria of the accepted answer are the role's own."""
    term = {
        "term": "card payment",
        "kind": "channel",
        "resolution": "in_scope",
        "evidence": [SURFACE],
        "reason": "the route charges the account",
    }
    over = requirement_set(SUPPORTED + INVENTED, scope_terms=[term])
    with pytest.raises(ValidationError) as caught:
        RequirementSet.model_validate(over)
    assert "existing surface" in str(caught.value) and "scope term" in str(caught.value)
    accepted = RequirementSet.model_validate(over)
    [requirement] = accepted.requirements
    assert requirement.existing_surfaces == [SURFACE]
    assert [t.term for t in requirement.scope_terms] == ["card payment"]
    assert requirement.acceptance_criteria == SUPPORTED + INVENTED


# --- the same conversation -----------------------------------------------------------------------


def _ledger(tmp_path: Path, ask: str = ASK) -> Any:
    led = new_run(
        Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)}), "r1"
    )
    if ask:
        (Path(led["run_dir"]) / RUN_INPUT_DOCUMENT).write_text(
            prompt_document(led, ask), encoding="utf-8"
        )
    return led


def test_the_role_is_asked_once_in_the_same_conversation(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    model = ScriptedModel([("RequirementSet", OVER), ("RequirementSet", OVER)])
    agent = Agent(
        model=model,
        structured_output_model=RequirementSet,
        hooks=[ScopeBasisHook("business", led)],
        callback_handler=None,
    )
    # The invocation text is not the ask: the ask is read from the run's prompt document.
    out = agent("Write the requirements.").structured_output

    assert isinstance(out, RequirementSet) and out.ask_ratio_reasked is True
    assert len(model.calls) == 2
    refusal = _tool_results(model.calls[1]["messages"][-1])
    assert refusal and refusal[0]["status"] == "error"
    assert "4.00" in str(refusal[0]["content"])
    assert SCOPE_BASIS_STATE.get() is None


def test_a_lean_answer_costs_one_call(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    model = ScriptedModel([("RequirementSet", WITHIN)])
    agent = Agent(
        model=model,
        structured_output_model=RequirementSet,
        hooks=[ScopeBasisHook("business", led)],
        callback_handler=None,
    )
    out = agent("Write the requirements.").structured_output
    assert isinstance(out, RequirementSet) and out.ask_ratio_reasked is False
    assert len(model.calls) == 1


# --- the gate ------------------------------------------------------------------------------------


def _ratio_events(led: Any) -> list[dict[str, Any]]:
    return [e for e in read_trace(led) if e.get("phase") == ASK_RATIO_PHASE]


async def test_the_gate_records_the_ratio_of_a_lean_set(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    result = await build_req_gate(led).invoke_async(json.dumps(WITHIN), led)

    assert _ratio_events(led) == [
        {
            "node": "req_gate",
            "phase": ASK_RATIO_PHASE,
            "clauses": 4,
            "criteria": 4,
            "ratio": 1.0,
            "reasked": False,
        }
    ]
    assert not [f for f in standing_findings(led) if f["kind"] == ASK_RATIO_PHASE]
    assert gate_status(_state(payload_of(result.results["req_gate"]))) == "validated"
    assert [e for e in read_trace(led) if e["node"] == "req_gate"][-1]["phase"] == "exit"


async def test_a_second_answer_still_above_is_recorded_and_left_standing(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    answered = OVER | {"ask_ratio_reasked": True}
    result = await build_req_gate(led).invoke_async(json.dumps(answered), led)

    [event] = _ratio_events(led)
    assert event == {
        "node": "req_gate",
        "phase": ASK_RATIO_PHASE,
        "clauses": 4,
        "criteria": 16,
        "ratio": 4.0,
        "reasked": True,
    }
    [finding] = [f for f in standing_findings(led) if f["kind"] == ASK_RATIO_PHASE]
    assert finding["node"] == "req_gate"
    assert "4.0" in finding["text"] and "3.0" in finding["text"]
    assert (
        gate_status(_state(payload_of(result.results["req_gate"]))) == "validated"
    ), "a finding is not a refusal"


async def test_a_reasked_answer_back_within_the_threshold_leaves_no_finding(
    tmp_path: Path,
) -> None:
    led = _ledger(tmp_path)
    await build_req_gate(led).invoke_async(json.dumps(WITHIN | {"ask_ratio_reasked": True}), led)
    [event] = _ratio_events(led)
    assert event["reasked"] is True and event["ratio"] == 1.0
    assert not [f for f in standing_findings(led) if f["kind"] == ASK_RATIO_PHASE]


async def test_the_gate_states_the_threshold_it_was_built_with(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    gate = build_req_gate(led, criteria_per_clause_max=0.0)
    await gate.invoke_async(json.dumps(OVER | {"ask_ratio_reasked": True}), led)
    [event] = _ratio_events(led)
    assert event["ratio"] == 4.0
    assert not [f for f in standing_findings(led) if f["kind"] == ASK_RATIO_PHASE], "0 is off"


async def test_without_a_prompt_document_the_gate_records_no_clauses_and_never_raises(
    tmp_path: Path,
) -> None:
    led = _ledger(tmp_path, ask="")
    result = await build_req_gate(led).invoke_async(json.dumps(OVER), led)
    [event] = _ratio_events(led)
    assert event["clauses"] == 0 and event["criteria"] == 16 and event["ratio"] == 0.0
    assert gate_status(_state(payload_of(result.results["req_gate"]))) == "validated"


async def test_a_blocked_set_records_no_ratio(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    blocked = {"status": "blocked", "blocked_reason": "irreconcilable", "requirements": []}
    await build_req_gate(led).invoke_async(json.dumps(blocked), led)
    assert _ratio_events(led) == []
