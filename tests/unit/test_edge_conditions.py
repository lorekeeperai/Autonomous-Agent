"""The three gates' edge predicates, at unit level: exhaustive, mutually exclusive, and total.

Every gate in this pipeline is spelled as a set of predicates over the gate node's own payload, and
two properties have to hold for each set:

- **Exactly one predicate is true**, for every payload the gate can be handed. A gap leaves the graph
  with an empty ready set, which Strands reports as `COMPLETED` — a run that stopped mid-pipeline and
  said it finished. An overlap runs two successors on one decision.
- **No predicate raises, ever.** `strands.multiagent.graph.GraphEdge.should_traverse` has no
  exception handling and neither does `_is_node_ready_with_conditions`, its only caller, so an
  exception out of a condition aborts the whole graph at `Status.FAILED` — no `escalate` node, no
  `HALT.md`, no explanation — at precisely the moment a human is needed. That is why `gate_status`,
  `design_gate._halt_reason` and `task_gate._halt_reason` all answer with a status instead of
  propagating a parse failure, and why the two inputs exercised hardest below are a payload that
  cannot be parsed at all and a `state` that holds no result for the gate.

`tests/integration/test_graph_routing.py` is the end-to-end companion: it drives real runs and asserts
on the documents they produce. This file feeds crafted states straight to the predicates, which is the
only way to reach inputs a healthy graph never presents — and those are exactly the inputs a
never-raise guarantee is about.
"""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest
from strands.multiagent.base import NodeResult, Status

from autonomous_agent.nodes.base import node_result
from autonomous_agent.nodes.design_gate import design_ready, design_rejected
from autonomous_agent.nodes.req_gate import (
    requirements_blocked,
    requirements_unreadable,
    requirements_validated,
)
from autonomous_agent.nodes.task_gate import tasks_ready, tasks_rejected
from autonomous_agent.nodes.terminal import (
    DESIGN_REJECTED,
    MALFORMED_PAYLOAD,
    NOTHING_IMPLEMENTED,
    TASKS_REJECTED,
)

Predicate = Callable[..., bool]


def state_of(node_id: str, payload: Any) -> SimpleNamespace:
    """A `GraphState` stand-in holding the exact result shape the Graph stores for a node.

    The Graph wraps a `MultiAgentBase` node's `MultiAgentResult` in an outer `NodeResult`, so a fake
    holding a bare string would exercise an extraction path production never takes — and
    `payload_of`, which every gate's parser reaches through, is the code that unwraps it.
    """
    inner = node_result(node_id, payload)
    return SimpleNamespace(results={node_id: NodeResult(result=inner, status=Status.COMPLETED)})


def empty_state() -> SimpleNamespace:
    """A state carrying no result for any node.

    Unreachable through the Graph today — `_is_node_ready_with_conditions` only evaluates an edge
    whose `from_node` is in the completed batch, so the gate has always produced its result first.
    It is exercised anyway because "never raises" is the guarantee, not "never raises on the inputs
    we currently reach": a future entry point, a node reset on revisit, or a rehydrated checkpoint
    would all present it, and the cost of being wrong is a graph that dies with no `HALT.md`.
    """
    return SimpleNamespace(results={})


def traversable(state: Any, predicates: list[tuple[str, Predicate]]) -> list[str]:
    """The names of the predicates that are true for `state`, calling every one of them.

    Every predicate is called even after one has answered true, deliberately: this is where the
    never-raise property is actually asserted, and short-circuiting would stop testing the ones that
    a healthy payload never needs.
    """
    return [name for name, predicate in predicates if predicate(state, invocation_state={})]


REQ_GATE: list[tuple[str, Predicate]] = [
    ("requirements_validated", requirements_validated),
    ("requirements_blocked", requirements_blocked),
    ("requirements_unreadable", requirements_unreadable),
]
DESIGN_GATE: list[tuple[str, Predicate]] = [
    ("design_ready", design_ready),
    ("design_rejected", design_rejected),
]
TASK_GATE: list[tuple[str, Predicate]] = [
    ("tasks_ready", tasks_ready),
    ("tasks_rejected", tasks_rejected),
]


# --- req_gate: three exits, because "unreadable" is a third answer -----------------------------

_VALIDATED_PAYLOAD: dict[str, Any] = {
    "status": "validated",
    "requirements": [
        {
            "id": "R1",
            "statement": "s",
            "input": "i",
            "logic": "l",
            "measurable_output": "m",
            "acceptance_criteria": ["a"],
        }
    ],
    "markdown": "# Requirements Document\n",
    "guidance": {
        "queries": ["search_spaces standards"],
        "sources": ["docs@main::CONTRIBUTING"],
        "fallback_used": False,
        "summary": "house template",
    },
}
_BLOCKED_PAYLOAD: dict[str, Any] = {
    "status": "blocked",
    "blocked_reason": "two requirements contradict",
    "requirements": [],
}


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        (_VALIDATED_PAYLOAD, "requirements_validated"),
        (_BLOCKED_PAYLOAD, "requirements_blocked"),
        # Prose instead of an artifact: what a live Business Agent produces when structured output
        # falls back to a message.
        ("I could not settle the second requirement, so here is what I think.", None),
        # Shaped like a RequirementSet and invalid — `status` is not one of the two Literal values —
        # so pydantic raises where "no artifact found" would not. Both must answer, not raise.
        ({"status": "ok"}, None),
        # A validated set with no requirements, which the contract refuses.
        ({"status": "validated", "requirements": []}, None),
        # The gate's own refusal payload. It carries neither `status` nor `requirements`, which is
        # what keeps the three exits exhaustive: it can only route on `requirements_unreadable`.
        ({"halt_reason": MALFORMED_PAYLOAD, "detail": "could not read a RequirementSet"}, None),
        # Not JSON at all, and not prose either: an empty payload.
        ("", None),
    ],
    ids=[
        "validated",
        "blocked",
        "prose",
        "shaped but invalid",
        "validated with no requirements",
        "the gate's own refusal",
        "empty",
    ],
)
def test_exactly_one_req_gate_predicate_answers_for_any_payload(
    payload: Any, expected: str | None
) -> None:
    """Three exits, exhaustive and mutually exclusive — and none of them raises.

    `RequirementSet.status` is a two-value `Literal`, so the third exit exists purely for the
    payloads below that are not a `RequirementSet` at all. `expected=None` means
    `requirements_unreadable`: it is spelled that way so each row reads as "and this is another thing
    that must reach a human rather than abort the graph".
    """
    fired = traversable(state_of("req_gate", payload), REQ_GATE)
    assert fired == [expected or "requirements_unreadable"]


# --- design_gate and task_gate: a predicate and its negation ------------------------------------

_DESIGN_PAYLOAD: dict[str, Any] = {
    "markdown": "# Design Document\n",
    "stories": [
        {
            "id": "S1",
            "requirement_ids": ["R1"],
            "title": "t",
            "description": "d",
            "test_plan": ["assert the count"],
            "measurable_done": "200 with a count",
        }
    ],
    "guidance": {
        "queries": ["search_spaces design guidelines"],
        "fallback_used": True,
        "fallback_file": "autonomous_agent/guidance/steering/engineering-design-guidelines.md",
        "summary": "used the steering file",
    },
}


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        (_DESIGN_PAYLOAD, "design_ready"),
        ({"halt_reason": DESIGN_REJECTED, "detail": "no story covers R2"}, "design_rejected"),
        ("The design needs another story, I think.", "design_rejected"),
        ("", "design_rejected"),
    ],
    ids=["an accepted design", "the gate's own refusal", "prose", "empty"],
)
def test_exactly_one_design_gate_predicate_answers_for_any_payload(
    payload: Any, expected: str
) -> None:
    """Two exits written as a predicate and its literal negation, so the pair cannot drift.

    Exhaustive and mutually exclusive by construction rather than by inspection: `design_rejected` is
    `not design_ready(...)`. What still has to be asserted is that neither *raises* — a payload the
    gate cannot read must count as rejected and reach `escalate`, which is why `_halt_reason` catches
    broadly instead of letting a decode error out of an edge condition.
    """
    assert traversable(state_of("design_gate", payload), DESIGN_GATE) == [expected]


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        (
            {"tasks": ["T1"], "implemented": False, "test_command": None, "unverified": {}},
            "tasks_ready",
        ),
        (
            {
                "tasks": ["T1"],
                "implemented": True,
                "test_command": "pytest -q",
                "unverified": {"app/ghost.py": "not a file inside the run workspace"},
            },
            "tasks_ready",
        ),
        (
            {"halt_reason": TASKS_REJECTED, "detail": "task T1 cites unknown requirement R9"},
            "tasks_rejected",
        ),
        (
            {"halt_reason": NOTHING_IMPLEMENTED, "detail": "no claimed path checks out"},
            "tasks_rejected",
        ),
        ("Here is the plan I would suggest, in prose.", "tasks_rejected"),
        ("", "tasks_rejected"),
    ],
    ids=[
        "an accepted plan-only plan",
        "an accepted plan with a partial finding",
        "refused as unacceptable",
        "refused as nothing implemented",
        "prose",
        "empty",
    ],
)
def test_exactly_one_task_gate_predicate_answers_for_any_payload(
    payload: Any, expected: str
) -> None:
    """The last gate before the run ends, so a payload it cannot read must not reach the Executer.

    Both refusal reasons leave on the same edge — `tasks_rejected` — and `escalate` tells them apart
    by the `halt_reason` key, so the routing needs one bit while the human still gets the specific
    reason. A partial path finding is deliberately in the *accepted* rows: findings travel in the
    payload and are reported, and only "nothing verified at all" is a halt.
    """
    assert traversable(state_of("task_gate", payload), TASK_GATE) == [expected]


# --- a state that holds no result for the gate --------------------------------------------------


@pytest.mark.parametrize(
    ("predicates", "expected"),
    [(DESIGN_GATE, "design_rejected"), (TASK_GATE, "tasks_rejected")],
    ids=["design_gate", "task_gate"],
)
def test_a_gate_with_no_result_yet_refuses_instead_of_raising(
    predicates: list[tuple[str, Predicate]], expected: str
) -> None:
    """The defensive input, and the one where raising would cost the most.

    A predicate that raised here would abort the graph at `Status.FAILED` with no `escalate` and no
    `HALT.md`, and it would do so *while deciding where to go next* — so the run would end with a
    complete set of artifacts on disk and nothing saying what happened to it. Both gates answer
    "rejected", which is the safe side of the only choice available: the run reaches a human.
    """
    assert traversable(empty_state(), predicates) == [expected]


def test_req_gate_with_no_result_yet_refuses_instead_of_raising() -> None:
    """The same guarantee as the test above, for `req_gate`.

    `gate_status` catches `ValueError`, the `KeyError` `latest_payload` raises when the node has no
    result, and the `AttributeError` it raises when the state has no `results` at all — so none of
    `req_gate`'s three predicates propagates one, like `design_gate` and `task_gate`.

    Kept even though `Graph._is_node_ready_with_conditions` only evaluates an edge whose `from_node`
    has just completed, so this state is not reachable through Strands today: the cost of being wrong
    about that is the entire run ending at `Status.FAILED` with a full set of artifacts on disk and
    nothing saying what happened to it.
    """
    assert traversable(empty_state(), REQ_GATE) == ["requirements_unreadable"]
