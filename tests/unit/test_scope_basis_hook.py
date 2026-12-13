"""The hook arms the exclusion-basis check inside the Business run, and the re-ask really happens in the
agent's own conversation.

The claim is about the SDK path: a scripted provider streams canned `toolUse` chunks through a **real**
`strands.Agent` whose `structured_output_model` is `RequirementSet`, so the injected
`StructuredOutputTool` validates each answer and hands the refusal back to the model as a tool result.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from strands import Agent

from autonomous_agent.contracts import RequirementSet
from autonomous_agent.ledger import RUN_INPUT_DOCUMENT, prompt_document, read_trace
from autonomous_agent.scope_basis import SCOPE_BASIS_STATE, SCOPE_REASK_PHASE, ScopeBasisHook
from tests.unit.test_scope_basis import ASK, card, requirement_set, term
from tests.unit.test_segment_description_cap import ScriptedModel, _tool_results
from tests.unit.test_task_gate import _ledger


def _with_prompt(tmp_path: Path) -> Any:
    led, _settings = _ledger(tmp_path)
    (Path(led["run_dir"]) / RUN_INPUT_DOCUMENT).write_text(
        prompt_document(led, ASK), encoding="utf-8"
    )
    return led


def _agent(model: ScriptedModel, led: Any) -> Agent:
    return Agent(
        model=model,
        structured_output_model=RequirementSet,
        hooks=[ScopeBasisHook("business", led)],
        callback_handler=None,
    )


def _events(led: Any) -> list[dict[str, Any]]:
    return [e for e in read_trace(led) if e.get("phase") == SCOPE_REASK_PHASE]


def test_an_assumed_exclusion_is_re_asked_once_in_the_same_conversation(tmp_path: Path) -> None:
    """The same answer twice: one refusal, the second answer accepted with the record on it."""
    led = _with_prompt(tmp_path)
    model = ScriptedModel(
        [
            ("RequirementSet", requirement_set(term(), card())),
            ("RequirementSet", requirement_set(term(), card())),
        ]
    )
    result = _agent(model, led)(ASK)

    out = result.structured_output
    assert isinstance(out, RequirementSet)
    assert out.scope_reasked == ["R8 email notification"]
    assert len(out.scope_unresolved_basis) == 1
    assert len(model.calls) == 2
    refusal = _tool_results(model.calls[1]["messages"][-1])
    assert refusal and refusal[0]["status"] == "error"
    assert "email notification" in str(refusal[0]["content"])
    [event] = _events(led)
    assert event["node"] == "business" and event["role"] == "business"
    assert event["reasked"] == ["R8 email notification"] and event["unresolved"] == 1
    assert SCOPE_BASIS_STATE.get() is None  # disarmed after the run


def test_an_include_answer_after_the_reask_leaves_nothing_unresolved(tmp_path: Path) -> None:
    led = _with_prompt(tmp_path)
    included = term(resolution="in_scope", basis=None, reason="the notification route sends it")
    model = ScriptedModel(
        [
            ("RequirementSet", requirement_set(term())),
            ("RequirementSet", requirement_set(included)),
        ]
    )
    out = _agent(model, led)(ASK).structured_output
    assert out.scope_reasked == ["R8 email notification"] and out.scope_unresolved_basis == []
    assert _events(led)[0]["unresolved"] == 0


def test_a_grounded_answer_costs_one_call_and_records_nothing(tmp_path: Path) -> None:
    led = _with_prompt(tmp_path)
    model = ScriptedModel([("RequirementSet", requirement_set(card()))])
    out = _agent(model, led)(ASK).structured_output
    assert len(model.calls) == 1 and out.scope_reasked == []
    assert _events(led) == []


def test_without_a_prompt_document_the_ask_comes_from_the_invocation(tmp_path: Path) -> None:
    """A role container that cannot read `prompt.md` still judges against what the agent was given."""
    led, _settings = _ledger(tmp_path)
    model = ScriptedModel(
        [
            ("RequirementSet", requirement_set(term())),
            ("RequirementSet", requirement_set(term())),
        ]
    )
    out = _agent(model, led)(f"Original task:\n{ASK}").structured_output
    assert out.scope_reasked == ["R8 email notification"]


def test_the_factory_wires_the_hook_on_the_business_agent_only() -> None:
    from autonomous_agent.roles import factory

    source = Path(factory.__file__).read_text(encoding="utf-8")
    assert source.count("ScopeBasisHook(") == 1
    start = source.index("ScopeBasisHook(")
    assert '"business"' in source[start : start + 60]
