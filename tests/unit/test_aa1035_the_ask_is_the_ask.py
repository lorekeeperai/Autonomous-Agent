"""The ask is the ask.

Criteria per clause is measured over the text the operator gave: the run's seed record, else the ask
section of the prompt document, else the invocation text. The document's own framing and a setup
section a caller appended to the ask are never clauses.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from strands import Agent

from autonomous_agent import ask_clauses
from autonomous_agent.ask_clauses import ASK_RATIO_PHASE, bare_ask, clauses, document_ask, run_ask
from autonomous_agent.config import CRITERIA_PER_CLAUSE_MAX_ENV, Settings
from autonomous_agent.contracts import RequirementSet
from autonomous_agent.ledger import RUN_INPUT_DOCUMENT, new_run, prompt_document, read_trace
from autonomous_agent.nodes.req_gate import build_req_gate
from autonomous_agent.nodes.scope import ask_text
from autonomous_agent.scope_basis import SCOPE_BASIS_STATE, ScopeBasisHook, exclusion_issues
from tests.unit.test_aa1025_requirements_stay_the_size_of_the_ask import SURFACE
from tests.unit.test_scope_basis import ASK as BASIS_ASK
from tests.unit.test_scope_basis import card, term
from tests.unit.test_scope_basis import requirement_set as basis_set
from tests.unit.test_segment_description_cap import ScriptedModel, _tool_results

#: Ten sentences and a done-when sentence of two parts: twelve clauses.
ASK = (
    "Let a customer move an order to another delivery day. The customer picks the day from a list. "
    "A day in the past is refused. A day more than thirty days ahead is refused. "
    "The price difference is charged to the account. A lower price is refunded to the account. "
    "The warehouse is told of the new day. The courier is told of the new day. "
    "The old delivery slot is released. A move is possible once per order. "
    "Done when: the order moves or nothing changes; one message states the new day."
)
#: What a caller appends to the ask: a rule, then sentences about the environment.
SETUP = (
    "\n\n---\n"
    "Working environment. You are in a checkout of the repository `orders`, one of 3 repositories. "
    "Each is a separate repository.\n\n"
    "The other repositories are available read-only. Clone one to read it. Never push.\n\n"
    "- `billing-service`\n- `orders`\n- `warehouse`\n"
)


def _criteria(count: int) -> dict[str, Any]:
    requirement = {
        "id": "R1",
        "statement": "A customer moves an order to another delivery day.",
        "input": "the order and the day",
        "logic": "move, then charge",
        "measurable_output": "one message",
        "acceptance_criteria": [f"criterion {n} holds for the moved order" for n in range(count)],
        "existing_surfaces": [SURFACE],
    }
    return {
        "status": "validated",
        "requirements": [requirement],
        "markdown": "# Requirements",
        "guidance": {
            "sources": ["wiki@main::Product Standards"],
            "fallback_used": False,
            "queries": ["requirement template"],
            "summary": "input / logic / measurable output",
        },
    }


def _thirty_criteria() -> dict[str, Any]:
    return _criteria(30)


@pytest.fixture(autouse=True)
def _default_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(CRITERIA_PER_CLAUSE_MAX_ENV, "3.0")


def _run(
    tmp_path: Path,
    *,
    ask: str = ASK,
    appended: str = SETUP,
    seed: bool = True,
    document: bool = True,
    declared: bool = True,
) -> Any:
    led = new_run(
        Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)}), "r1"
    )
    run_dir = Path(led["run_dir"])
    prompt = ask + appended
    if seed:
        (run_dir / "seed.json").write_text(
            json.dumps({"prompt": prompt, "source": "cli", "reference": "r1"}), encoding="utf-8"
        )
    if document:
        (run_dir / RUN_INPUT_DOCUMENT).write_text(
            prompt_document(led, prompt, source="cli", appended=appended if declared else ""),
            encoding="utf-8",
        )
    return led


def _ratio_events(led: Any) -> list[dict[str, Any]]:
    return [e for e in read_trace(led) if e.get("phase") == ASK_RATIO_PHASE]


# --- the text that is counted --------------------------------------------------------------------


def test_the_ask_alone_has_twelve_clauses_and_the_rendered_prompt_many_more(tmp_path: Path) -> None:
    led = _run(tmp_path)
    assert len(clauses(ASK)) == 12
    assert len(clauses(ask_text(led))) > 12, "the prompt between the markers carries the setup"


def test_the_seed_record_is_read_first_and_holds_the_operators_text(tmp_path: Path) -> None:
    led = _run(tmp_path, appended="", document=False)
    assert run_ask(led["run_dir"]) == ASK


def test_a_setup_section_the_document_declares_is_not_the_ask(tmp_path: Path) -> None:
    led = _run(tmp_path)
    assert clauses(run_ask(led["run_dir"])) == clauses(ASK)


def test_a_seed_record_with_an_appended_setup_and_no_document_is_cut_at_the_rule(
    tmp_path: Path,
) -> None:
    led = _run(tmp_path, document=False)
    assert clauses(run_ask(led["run_dir"])) == clauses(ASK)


def test_a_document_that_says_all_of_it_is_the_ask_keeps_the_seed_whole(tmp_path: Path) -> None:
    sectioned = "Move the order.\n\n---\nCharge the account.\n"
    led = _run(tmp_path, ask=sectioned, appended="")
    assert clauses(run_ask(led["run_dir"])) == ["Move the order", "Charge the account"]


def test_without_a_seed_record_the_document_is_stripped_to_its_ask_section(tmp_path: Path) -> None:
    led = _run(tmp_path, seed=False)
    assert clauses(run_ask(led["run_dir"])) == clauses(ASK)
    whole = _run(tmp_path / "other", seed=False, appended="")
    assert run_ask(whole["run_dir"]).strip() == ASK


def test_the_documents_headings_table_and_provenance_are_never_clauses(tmp_path: Path) -> None:
    led = _run(tmp_path)
    text = (Path(led["run_dir"]) / RUN_INPUT_DOCUMENT).read_text(encoding="utf-8")
    assert len(clauses(text)) > 40, "the whole document read as an ask"
    assert document_ask(text).strip() == ASK
    assert clauses(bare_ask(text)) == clauses(ASK)
    assert document_ask(ASK) is None


def test_without_seed_and_document_the_text_given_is_the_ask_as_before(tmp_path: Path) -> None:
    led = _run(tmp_path, seed=False, document=False)
    assert run_ask(led["run_dir"]) == ""
    assert run_ask(led["run_dir"], ASK) == ASK
    assert bare_ask(ASK) == ASK
    assert bare_ask("") == "" and bare_ask(None) == ""  # type: ignore[arg-type]


def test_an_unreadable_record_never_raises(tmp_path: Path) -> None:
    led = _run(tmp_path, seed=False)
    run_dir = Path(led["run_dir"])
    (run_dir / "seed.json").write_text("{not json", encoding="utf-8")
    assert clauses(run_ask(run_dir)) == clauses(ASK)
    (run_dir / "seed.json").write_text(json.dumps({"prompt": 7}), encoding="utf-8")
    assert clauses(run_ask(run_dir)) == clauses(ASK)
    assert run_ask(None) == "" and run_ask(tmp_path / "absent") == ""


# --- the gate ------------------------------------------------------------------------------------


async def test_the_gate_counts_twelve_clauses_under_a_document_with_a_setup(tmp_path: Path) -> None:
    led = _run(tmp_path)
    await build_req_gate(led).invoke_async(json.dumps(_thirty_criteria()), led)
    [event] = _ratio_events(led)
    assert event["clauses"] == 12 and event["criteria"] == 30 and event["ratio"] == 2.5


# --- the validator -------------------------------------------------------------------------------


def test_thirty_criteria_for_twelve_clauses_are_not_re_asked_at_the_default_threshold(
    tmp_path: Path,
) -> None:
    from autonomous_agent import project_config

    assert project_config.default("criteria_per_clause_max") == 3.0
    led = _run(tmp_path)
    model = ScriptedModel([("RequirementSet", _thirty_criteria())])
    agent = Agent(
        model=model,
        structured_output_model=RequirementSet,
        hooks=[ScopeBasisHook("business", led)],
        callback_handler=None,
    )
    out = agent("Write the requirements.").structured_output

    assert isinstance(out, RequirementSet) and out.ask_ratio_reasked is False
    assert len(model.calls) == 1, "about two criteria per clause is a sound set"


def test_four_criteria_per_clause_are_re_asked_once_at_the_default_threshold(
    tmp_path: Path,
) -> None:
    led = _run(tmp_path)
    answer = _criteria(48)
    model = ScriptedModel([("RequirementSet", answer), ("RequirementSet", answer)])
    agent = Agent(
        model=model,
        structured_output_model=RequirementSet,
        hooks=[ScopeBasisHook("business", led)],
        callback_handler=None,
    )
    out = agent("Write the requirements.").structured_output

    assert isinstance(out, RequirementSet) and out.ask_ratio_reasked is True
    assert len(model.calls) == 2, "one re-ask, the second answer accepted"
    refusal = str(_tool_results(model.calls[1]["messages"][-1])[0]["content"])
    assert "48 acceptance criteria" in refusal and "12 clauses" in refusal and "4.00" in refusal
    assert SCOPE_BASIS_STATE.get() is None


def test_an_armed_state_holding_the_whole_document_counts_the_ask_only(tmp_path: Path) -> None:
    led = _run(tmp_path)
    text = (Path(led["run_dir"]) / RUN_INPUT_DOCUMENT).read_text(encoding="utf-8")
    from autonomous_agent.scope_basis import arm, disarm

    state, token = arm(text)
    try:
        with pytest.raises(ValueError, match="12 clauses"):
            RequirementSet.model_validate(_criteria(48))
        assert ask_clauses.state_of(state).rejections == 1
    finally:
        disarm(token)


# --- the scope-basis check -----------------------------------------------------------------------


def test_the_scope_basis_state_is_armed_with_the_text_it_always_was(tmp_path: Path) -> None:
    led = _run(tmp_path)
    seen: list[str] = []

    class Watching(ScopeBasisHook):
        def _before(self, event: Any) -> None:
            super()._before(event)
            state = SCOPE_BASIS_STATE.get()
            seen.append(state.ask if state else "")

    answer = _criteria(48)
    model = ScriptedModel([("RequirementSet", answer), ("RequirementSet", answer)])
    Agent(
        model=model,
        structured_output_model=RequirementSet,
        hooks=[Watching("business", led)],
        callback_handler=None,
    )("Write the requirements.")
    assert seen == [ask_text(led)] and SETUP.strip() in seen[0]


def test_the_scope_basis_verdicts_read_the_whole_prompt(tmp_path: Path) -> None:
    led = _run(tmp_path, ask=BASIS_ASK)
    loaded = RequirementSet.model_validate(basis_set(term(), card()))
    whole = exclusion_issues(loaded.requirements, ask_text(led))
    assert [i.kind for i in whole] == [
        i.kind for i in exclusion_issues(loaded.requirements, BASIS_ASK)
    ]
    assert whole, "the fixture's assumed exclusion is still found"
