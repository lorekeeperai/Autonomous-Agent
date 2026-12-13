"""The second look at a finished design is on the records.

Its call has its own phase in the design profile (`x.profile.design.phases.reach_reask`), its
finding kinds (`reach_open`, `reach_not_needed`) are in the `left_out` event's counts, and the
dump carries the scope evidence issues' kinds and verdicts and the second look's whole `error`
text. Synthetic names only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autonomous_agent.harness import flow_facts, second_look_facts
from autonomous_agent.nodes import left_out, reach_reask
from autonomous_agent.nodes.scope import Finding
from tests.harness.test_aa856_design_profile import T0, _call, _tool, _trace, _x_dir

ROLE = "architect_design"


def _reach(at: float, **fields: Any) -> dict[str, Any]:
    return {
        "node": "architect_design",
        "phase": "reach_reask",
        "asked": True,
        "taken": True,
        "call_s": 30.0,
        "at": T0 + at,
        **fields,
    }


def _design(tmp_path: Path, *more: dict[str, Any]) -> dict[str, Any]:
    trace = [*_trace()[:-1], *more]
    return flow_facts.design_profile(_x_dir(tmp_path, trace))


# --- the design profile ------------------------------------------------------------------------


def test_the_second_looks_calls_are_a_phase_of_their_own(tmp_path: Path) -> None:
    design = _design(
        tmp_path,
        # The role looks one part up, then answers.
        _call(ROLE, 215, out=40, read=100, write=10),
        _tool(ROLE, 216, "get_component", 100),
        _call(ROLE, 240, out=500, read=110, write=20, s=20.0),
        _tool(ROLE, 240, "ReachAnswer", 53, s=0.0),
        _reach(240),
    )
    phases = design["phases"]
    assert "sketch_reask" not in phases and "after_sketch" not in phases
    assert second_look_facts.DESIGN_REACH_REASK == "reach_reask"
    assert (phases["reach_reask"]["calls"], phases["reach_reask"]["output_tokens"]) == (2, 540)
    assert phases["reach_reask"]["tools"]["by_tool"]["get_component"]["calls"] == 1
    assert phases["reach_reask"]["span_s"] == 30.0, "its own call window, not the segments' time"
    assert list(phases)[-3:] == ["reach_reask", "detail_segments", "researchers"]
    assert phases["scope_evidence"]["calls"] == 2, "the rounds before it keep their calls"


def test_a_failed_second_look_is_still_its_own_phase(tmp_path: Path) -> None:
    design = _design(
        tmp_path,
        _call(ROLE, 228, out=300, read=110, write=20, s=12.0),  # no output tool: the call failed
        _reach(228.5, taken=False, error="the answer was refused", call_s=12.6),
    )
    assert design["phases"]["reach_reask"]["calls"] == 1
    assert "after_sketch" not in design["phases"]


def test_a_look_that_made_no_call_takes_no_call_of_another_phase(tmp_path: Path) -> None:
    before = _design(tmp_path / "a")["phases"]
    # The event of a look that asked nothing, and of one whose call never reached the model.
    quiet = _design(
        tmp_path / "b",
        {"node": "architect_design", "phase": "reach_reask", "asked": False, "at": T0 + 400},
    )["phases"]
    failed = _design(tmp_path / "c", _reach(400, taken=False, error="x", call_s=0.2))["phases"]
    for phases in (quiet, failed):
        assert list(phases) == list(before)
        assert {n: p["calls"] for n, p in phases.items()} == {
            n: p["calls"] for n, p in before.items()
        }


# --- the left-out event ------------------------------------------------------------------------


def test_the_left_out_counts_hold_the_second_looks_kinds() -> None:
    assert left_out.REACH_KINDS == (reach_reask.REACH_OPEN, reach_reask.REACH_NOT_NEEDED)
    event = left_out.left_out_event(
        [
            Finding(reach_reask.REACH_OPEN, "mail-service mentions ledger.settled"),
            Finding(reach_reask.REACH_OPEN, "slot-service mentions ledger.settled"),
            Finding(reach_reask.REACH_NOT_NEEDED, "audit-service only reads"),
        ]
    )
    assert event["counts"]["reach_open"] == 2 and event["counts"]["reach_not_needed"] == 1
    assert sum(event["counts"].values()) == len(event["findings"]) == 3
    none = left_out.left_out_event([])["counts"]
    assert none["reach_open"] == 0 and none["reach_not_needed"] == 0, "0 says checked, none"
    assert list(none)[: len(left_out.KINDS)] == list(left_out.KINDS), "the earlier kinds first"


# --- the dump ----------------------------------------------------------------------------------


EVIDENCE = {
    "node": "architect_design",
    "phase": "scope_reask",
    "round": 3,
    "kind": "evidence",
    "issues": [
        {"kind": "reused_unsupported", "surface": "mail-service", "term": "a message"}
        | {"verdict": "outside_surface"},
        {"kind": "decided_without_story", "surface": "audit-service", "term": "its history"},
    ],
    "taken": True,
    "left": [],
    "open": [],
    "answers": [{"surface": "mail-service", "answered": "not_needed"}],
}


def test_the_dump_carries_the_evidence_issues_kinds_and_verdicts() -> None:
    facts = flow_facts._evidence_facts(EVIDENCE)
    assert facts["issues"] == 2, "the count stays where it was"
    assert facts["issue_kinds"] == [
        {"surface": "mail-service", "kind": "reused_unsupported", "verdict": "outside_surface"},
        {"surface": "audit-service", "kind": "decided_without_story", "verdict": None},
    ]
    assert facts["verdicts"] == {"outside_surface": 1}


def test_an_older_evidence_event_reads_not_applicable_with_the_reason() -> None:
    old = {**EVIDENCE, "issues": [{"surface": "mail-service", "term": "a message"}]}
    facts = flow_facts._evidence_facts(old)
    assert facts["issue_kinds"] == {"not_applicable": second_look_facts.NO_ISSUE_KINDS}
    unjudged = {**EVIDENCE, "issues": [EVIDENCE["issues"][1]]}  # type: ignore[index]
    assert flow_facts._evidence_facts(unjudged)["verdicts"] == {
        "not_applicable": second_look_facts.NO_VERDICTS
    }


def test_the_dump_carries_the_second_looks_whole_error_and_its_new_keys() -> None:
    error = "EventLoopException: " + "the model returned an error for the request; " * 20
    event = _reach(
        10,
        taken=False,
        error=error,
        bound=24,
        cut_parts=["slot-service"],
        dismissed_asked=1,
        workspace_read=False,
        space_filtered=True,
        lookup_record=True,
        issues=[{"part": "mail-service", "consumes": ["ledger.settled"], "dismissed": True}],
    )
    gate = {"node": "blast_radius", "phase": "consumers", "role_lookup": {"found": True}}
    facts = flow_facts._reach_reask_facts([event, gate])
    assert len(error) > 600 and facts["error"] == " ".join(error.split())
    assert facts["bound"] == 24 and facts["cut_parts"] == ["slot-service"]
    assert facts["dismissed_asked"] == 1 and facts["workspace_read"] is False
    assert facts["space_filtered"] is True and facts["lookup_record"] is True
    assert facts["dismissed"] == ["mail-service"]
    assert facts["gate_lookup"] == {"found": True}
    older = flow_facts._reach_reask_facts(
        [_reach(10), {"node": "blast_radius", "phase": "consumers"}]
    )
    assert older["gate_lookup"] == {"not_applicable": second_look_facts.NO_ROLE_LOOKUP}
    assert "error" not in older
