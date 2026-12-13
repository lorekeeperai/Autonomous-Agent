"""The dump and the design profile carry the follow-up ask, the scope terms, what a round changed,
and the unchecked and dropped-behaviour records.

The one ask after the scope rounds (`architect_design`/`scope_followup`) has its own block in the
dump and its own phase in `x.profile.design`. The readers are
`autonomous_agent/harness/scope_followup_facts.py`; `flow_facts` only calls them: `x.scope.followup`,
`x.scope.terms`, `changed` / `beside_entries` / `dropped_behaviour` on each scope round's block,
`unchecked` on the evidence round's, and the phase `scope_followup`. A trace without the events
reads `not_applicable` with the reason. Synthetic names only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autonomous_agent.harness import flow_facts, scope_followup_facts
from autonomous_agent.harness.scope_followup_facts import (
    DESIGN_SCOPE_FOLLOWUP,
    TERMS_LISTED_MAX,
    followup_facts,
    round_extras,
    terms_facts,
)
from tests.harness.test_aa856_design_profile import T0, _call, _tool, _trace, _x_dir

ROLE = "architect_design"


def _followup(at: float, **fields: Any) -> dict[str, Any]:
    return {
        "node": "architect_design",
        "phase": "scope_followup",
        "asked": True,
        "taken": True,
        "issues": [
            {"surface": "slot-service", "term": "seat", "state": "open"},
            {"surface": "mail-service", "term": "a message", "state": "unchecked"},
        ],
        "not_asked": [{"surface": "yard-service", "term": "a gate", "state": "unchecked"}],
        "answers": [
            {"surface": "slot-service", "answered": "story", "stories": ["S-9"]},
            {"surface": "mail-service", "answered": "left_open", "reason": "the desk mails"},
        ],
        "resolved": {"by_story": 1, "left_open": 1, "unanswered": 0, "not_asked": 1},
        "open": ["mail-service"],
        "added_stories": ["S-9"],
        "refused_stories": [{"story": "S-8", "why": "it writes none of the surfaces"}],
        "call_s": 19.0,
        "at": T0 + at,
        **fields,
    }


def _design(tmp_path: Path, *more: dict[str, Any]) -> dict[str, Any]:
    # The recorded order: the sketch and its rounds, the follow-up, then the detail segments.
    trace = _trace()
    cut = next(i for i, e in enumerate(trace) if str(e.get("role", "")).endswith("[segment-1]"))
    return flow_facts.design_profile(_x_dir(tmp_path, [*trace[:cut], *more, *trace[cut:-1]]))


# --- the design profile ------------------------------------------------------------------------


def test_the_follow_ups_calls_are_a_phase_of_their_own(tmp_path: Path) -> None:
    design = _design(
        tmp_path,
        # A fresh conversation: the role looks one surface up, then answers with the additions.
        _call(ROLE, 165, out=40, read=100, write=900, s=3.0),
        _tool(ROLE, 166, "get_component", 120),
        _call(ROLE, 179, out=600, read=1000, write=60, s=12.0),
        _tool(ROLE, 179, "ScopeFollowup", 53, s=0.0),
        _followup(179.5),
    )
    phases = design["phases"]
    assert DESIGN_SCOPE_FOLLOWUP == "scope_followup"
    assert "sketch_reask" not in phases and "after_sketch" not in phases
    assert (phases["scope_followup"]["calls"], phases["scope_followup"]["output_tokens"]) == (
        2,
        640,
    )
    assert phases["scope_followup"]["cache_write_tokens"] == 960
    assert phases["scope_followup"]["tools"]["by_tool"]["get_component"]["calls"] == 1
    assert phases["scope_followup"]["span_s"] == 19.0
    assert phases["scope_evidence"]["calls"] == 2, "the rounds before it keep their calls"
    assert list(phases).index("scope_followup") == list(phases).index("scope_evidence") + 1


def test_a_failed_follow_up_is_still_its_own_phase(tmp_path: Path) -> None:
    design = _design(
        tmp_path,
        _call(ROLE, 172, out=300, read=110, write=20, s=11.0),  # no output tool: the call failed
        _followup(172.5, taken=False, error="the answer was refused", call_s=11.6),
    )
    assert design["phases"]["scope_followup"]["calls"] == 1
    assert "after_sketch" not in design["phases"]


def test_a_follow_up_that_asked_nothing_takes_no_call(tmp_path: Path) -> None:
    before = _design(tmp_path / "a")["phases"]
    quiet = _design(
        tmp_path / "b",
        {"node": "architect_design", "phase": "scope_followup", "asked": False, "at": T0 + 161},
    )["phases"]
    assert list(quiet) == list(before) and "scope_followup" not in quiet
    assert {n: p["calls"] for n, p in quiet.items()} == {n: p["calls"] for n, p in before.items()}


def test_the_marker_reuses_the_second_looks_window_and_leaves_no_reach_mark() -> None:
    turns: list[dict[str, Any]] = [
        {"call": {"at": T0 + 160}, "scope": {"round": 3}},
        {"call": {"at": T0 + 166}},
        {"call": {"at": T0 + 179}},
    ]
    assert scope_followup_facts.mark_followup_turns(turns, _followup(179.5), "at") == 2
    assert [t.get("followup") for t in turns] == [None, True, True]
    assert all("reach" not in t and "reach_start" not in t for t in turns)


# --- the dump ----------------------------------------------------------------------------------


def test_the_dump_carries_the_follow_up() -> None:
    facts = followup_facts([{"node": "x"}, _followup(179.5)])
    assert facts["asked"] is True and facts["taken"] is True
    assert facts["issues"] == [
        {"surface": "slot-service", "term": "seat", "state": "open"},
        {"surface": "mail-service", "term": "a message", "state": "unchecked"},
    ]
    assert facts["states"] == {"open": 1, "unchecked": 1}
    assert facts["not_asked"] == [
        {"surface": "yard-service", "term": "a gate", "state": "unchecked"}
    ]
    assert facts["answers"][1] == {
        "surface": "mail-service",
        "answered": "left_open",
        "reason": "the desk mails",
    }
    assert facts["resolved"] == {"by_story": 1, "left_open": 1, "unanswered": 0, "not_asked": 1}
    assert facts["added_stories"] == ["S-9"]
    assert facts["refused_stories"] == [{"story": "S-8", "why": "it writes none of the surfaces"}]
    assert facts["call_s"] == 19.0 and facts["error"] is None and facts["open"] == ["mail-service"]
    assert facts["sketches"] is None, "an event written before AA-914 names no files"
    kept = {"before": "scope_rounds/round-followup-before.json", "after": None}
    assert followup_facts([_followup(1, sketches=kept)])["sketches"] == kept


def test_a_failed_follow_up_keeps_its_whole_error() -> None:
    error = "the answer   was refused: " + "x" * 400
    facts = followup_facts([_followup(1, taken=False, error=error, answers=[])])
    assert facts["taken"] is False and facts["error"] == " ".join(error.split())


def test_a_follow_up_that_asked_nothing_says_so() -> None:
    quiet = {"node": "architect_design", "phase": "scope_followup", "asked": False}
    facts = followup_facts([{**quiet, "issues": [], "not_asked": []}])
    assert facts["asked"] is False and facts["issues"] == [] and facts["call_s"] is None


def test_an_older_trace_reads_not_applicable_with_the_reason() -> None:
    assert followup_facts([{"node": "architect_design", "phase": "scope_reask"}]) == {
        "not_applicable": scope_followup_facts.NO_FOLLOWUP
    }
    assert terms_facts([]) == {"not_applicable": scope_followup_facts.NO_TERMS}
    old = round_extras({"node": "architect_design", "phase": "scope_reask", "taken": True})
    assert old["changed"] == {"not_applicable": scope_followup_facts.NO_CHANGED}
    assert old["beside_entries"] == {"not_applicable": scope_followup_facts.NO_CHANGED}
    assert old["dropped_behaviour"] == {"not_applicable": scope_followup_facts.NO_BEHAVIOUR}
    assert old["sketches"] == {"not_applicable": scope_followup_facts.NO_SKETCHES}
    assert "unchecked" not in old, "only the evidence round carries it"
    evidence = round_extras({"phase": "scope_reask", "kind": "evidence"})
    assert evidence["unchecked"] == {"not_applicable": scope_followup_facts.NO_UNCHECKED}


def _terms(count: int) -> dict[str, Any]:
    return {
        "node": "architect_design",
        "phase": "scope_terms",
        "start_repo": "desk-service",
        "count": count,
        "terms": [
            {
                "term": f"term {n}",
                "requirement": "R1",
                "kind": "actor",
                "resolution": "in_scope",
                "ask_phrase": "the seat is released again " * 20,
                "evidence": [f"part{n:02d}-service holds it", "another line"],
            }
            for n in range(count)
        ],
    }


def test_the_dump_carries_the_scope_terms_cut_to_a_bound() -> None:
    facts = terms_facts([_terms(3)])
    assert (facts["count"], facts["start_repo"], len(facts["terms"])) == (3, "desk-service", 3)
    first = facts["terms"][0]
    assert first["term"] == "term 0" and first["resolution"] == "in_scope"
    assert first["evidence"] == 2, "the entries are counted, not copied"
    assert len(first["ask_phrase"]) <= scope_followup_facts.TERMS_PHRASE_CHARS + 30
    assert facts["resolutions"] == {"in_scope": 3} and "truncated_here" not in facts
    many = terms_facts([_terms(TERMS_LISTED_MAX + 5)])
    assert many["count"] == TERMS_LISTED_MAX + 5 and len(many["terms"]) == TERMS_LISTED_MAX
    assert many["truncated_here"] == f"terms {TERMS_LISTED_MAX} of {TERMS_LISTED_MAX + 5}"
    assert many["resolutions"] == {"in_scope": TERMS_LISTED_MAX + 5}, "counted over every term"


CHANGED = {
    "stories_added": ["S-7"],
    "stories_changed": [{"id": "S-1", "fields": ["intent"]}],
    "decisions_added": 1,
    "decisions_changed": 0,
    "beside_entries": ["blast_radius", "markdown"],
}
ROUND = {
    "node": "architect_design",
    "phase": "scope_reask",
    "round": 1,
    "issues": [{"kind": "unwritten_undecided", "surface": "slot-service", "term": "seat"}],
    "taken": True,
    "left": [],
    "changed": CHANGED,
    "dropped_behaviour": [{"id": "S-3", "into": ["S-1"], "requirement_ids": ["R4"]}],
    "sketches": {
        "before": "scope_rounds/round-1-before.json",
        "after": "scope_rounds/round-1-after.json",
    },
}


def test_a_scope_rounds_block_says_what_the_answer_changed() -> None:
    facts = flow_facts._reask_facts(ROUND)
    assert facts is not None
    assert facts["changed"] == CHANGED
    assert facts["beside_entries"] == ["blast_radius", "markdown"]
    assert facts["dropped_behaviour"] == ROUND["dropped_behaviour"]
    assert facts["sketches"] == ROUND["sketches"]
    assert "unchecked" not in facts
    evidence = flow_facts._evidence_facts(
        {**ROUND, "round": 3, "kind": "evidence", "unchecked": ["mail-service"], "open": []}
    )
    assert evidence["unchecked"] == ["mail-service"]
    assert evidence["dropped_behaviour"] == ROUND["dropped_behaviour"]


def test_the_scope_block_holds_the_follow_up_and_the_terms() -> None:
    gate = {"node": "design_gate", "phase": "scope", "findings": []}
    scope = flow_facts._scope([gate, _terms(2), ROUND, _followup(179.5)])
    assert scope is not None
    assert scope["followup"]["added_stories"] == ["S-9"]
    assert scope["scope_terms"]["count"] == 2
    assert scope["design_reask"]["changed"] == CHANGED
    older = flow_facts._scope([gate])
    assert older is not None
    assert older["followup"] == {"not_applicable": scope_followup_facts.NO_FOLLOWUP}
    assert older["scope_terms"] == {"not_applicable": scope_followup_facts.NO_TERMS}
