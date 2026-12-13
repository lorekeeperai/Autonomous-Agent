"""Scope records: an event fits its budget, the ask says which surfaces it does not ask and holds
its own length bound, and the scope terms are on an event.

* `fit_scope_event` cuts the unbounded lists of a `scope_reask` event over the trace's event
  budget from the end - `left` first, it repeats `open` - and says what it kept
  (`truncated_here`, `cut`);
* the extra ask's `(+n more)` line says those surfaces are **not asked**;
* `evidence_prompt` holds `EVIDENCE_PROMPT_MAX_CHARS` itself, by shortening the quotes and then
  the lines - never by dropping a surface or the fixed text;
* the terms a scope rule reads - term, resolution, the ask's phrase, the evidence - and the
  workspace's start repository are on one `architect_design`/`scope_terms` event per sketch, and
  `stash_of` rebuilds the record a rule is replayed on.

Synthetic names only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autonomous_agent.activity import MAX_EVENT_BYTES
from autonomous_agent.contracts import ScopeDecision
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes import scope_evidence
from autonomous_agent.nodes.scope import SCOPE_KEY, SCOPE_REASK_PHASE
from autonomous_agent.nodes.scope_evidence import (
    DECIDED_WITHOUT_STORY,
    EVIDENCE_PROMPT_MAX_CHARS,
    OUTCOME_UNSTATED,
    OUTSIDE_SURFACE,
    SCOPE_EVIDENCE_ISSUES_MAX,
    SCOPE_TERMS_PHASE,
    EvidenceIssue,
    StoreLookup,
    evidence_prompt,
    fit_scope_event,
    judge,
    scope_terms_event,
    stash_of,
)
from autonomous_agent.nodes.segments import ARCHITECT_NODE, DESIGN_SEGMENTS, author_in_segments
from tests.unit.test_aa853_reused_decision_is_looked_up import Store
from tests.unit.test_aa882_not_needed_answers_only_a_citation_outside_its_surface import (
    HELD,
    INSIDE,
    STASH,
    _sketch,
)
from tests.unit.test_scope_reads_writes import LEDGER, SLOT, _term, stash
from tests.unit.test_segments import StubAgent, _story_details, design_sketch, skeleton
from tests.unit.test_task_gate import _ledger


def _size(event: Any) -> int:
    return len(json.dumps(event).encode())


# --- (1) an event fits its budget -----------------------------------------------------------------


def _wide_event(surfaces: int) -> dict[str, Any]:
    issues = [
        {"kind": DECIDED_WITHOUT_STORY, "surface": f"part{n:03d}-service", "term": f"term {n}"}
        for n in range(surfaces)
    ]
    return {
        "node": ARCHITECT_NODE,
        "phase": SCOPE_REASK_PHASE,
        "round": 1,
        "issues": issues,
        "taken": True,
        "left": list(issues),
        "resolved": {"by_story": 0, "by_decision": 0, "left": surfaces},
        "open": [i["surface"] for i in issues[:8]],
    }


def test_an_event_within_its_budget_is_not_touched() -> None:
    event = _wide_event(5)
    assert fit_scope_event(event, MAX_EVENT_BYTES) is event


def test_an_event_over_its_budget_is_cut_and_says_what_it_kept() -> None:
    event = _wide_event(80)
    assert _size(event) > MAX_EVENT_BYTES
    fitted = fit_scope_event(event, 6000)
    assert _size(fitted) <= 6000
    # `left` goes first: the answer's own lists say the same; then the issues, from the end.
    assert fitted["left"] == [] or len(fitted["left"]) < len(fitted["issues"])
    assert fitted["issues"] == event["issues"][: len(fitted["issues"])]
    assert fitted["cut"]["left"] == [len(fitted["left"]), 80]
    assert fitted["cut"]["issues"] == [len(fitted["issues"]), 80]
    assert "cut to 6000 bytes" in fitted["truncated_here"]
    assert f"issues {len(fitted['issues'])} of 80" in fitted["truncated_here"]
    # What a reader counts and names stays whole: the counts, the open surfaces, the identity.
    for key in ("node", "phase", "round", "taken", "resolved", "open"):
        assert fitted[key] == event[key], key
    # Every list holds only its own entries: no marker stands among them.
    assert all(isinstance(i, dict) for i in fitted["issues"] + fitted["left"])
    assert len(event["issues"]) == 80, "the event handed in is not changed"


def test_the_details_are_shortened_before_an_answer_is_dropped() -> None:
    answers = [
        {"surface": f"part{n:02d}-service", "term": "t", "answered": "none", "detail": "d" * 400}
        for n in range(8)
    ]
    event = {**_wide_event(8), "round": 3, "kind": "evidence", "answers": answers}
    fitted = fit_scope_event(event, 2600)
    assert _size(fitted) <= 2600
    assert len(fitted["answers"]) == 8, "every answer is kept"
    assert all(len(a["detail"]) < 100 for a in fitted["answers"])
    assert "cut" not in fitted or "answers" not in fitted["cut"]


def test_an_event_that_cannot_fit_keeps_its_identity_and_never_raises() -> None:
    fitted = fit_scope_event(_wide_event(80), 200)
    assert fitted["phase"] == SCOPE_REASK_PHASE and fitted["issues"] == []
    weird = {"x": object()}
    assert fit_scope_event(weird, 10) is weird, "an event this cannot measure is left alone"


async def test_a_round_with_many_surfaces_is_written_within_the_budget(tmp_path: Path) -> None:
    terms = [_term("account", "in_scope", LEDGER)] + [
        _term(f"term {n:03d}", "in_scope", f"part{n:03d}-service@main::route:GET:/x")
        for n in range(70)
    ]
    led, _ = _ledger(tmp_path)
    led[SCOPE_KEY] = stash(*terms)
    sketch = design_sketch("S1").model_copy(
        update={
            "stories": [skeleton("S1").model_copy(update={"writes_under": ["ledger-service/"]})]
        }
    )
    agent = StubAgent([sketch, sketch, sketch, sketch, _story_details("S1")])
    await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led)
    lines = (Path(led["run_dir"]) / "trace.jsonl").read_text().splitlines()
    rounds = [json.loads(ln) for ln in lines if f'"{SCOPE_REASK_PHASE}"' in ln]
    assert rounds and rounds[0]["resolved"]["left"] == 70
    for line in lines:
        if f'"{SCOPE_REASK_PHASE}"' in line or f'"{SCOPE_TERMS_PHASE}"' in line:
            assert len(line.encode()) <= MAX_EVENT_BYTES, json.loads(line)["phase"]
            assert "args_omitted" not in line
    assert rounds[0]["cut"]["left"][1] == 70 and "truncated_here" in rounds[0]


# --- (2) + (3) the ask ---------------------------------------------------------------------------


def _issues(count: int, *, name: int = 20, quote: int = 400, verdicts: Any = ("",)) -> list[Any]:
    return [
        EvidenceIssue(
            DECIDED_WITHOUT_STORY,
            f"part{n:02d}-" + "s" * name,
            "a term " + "w" * name,
            "n" * quote,
            "d" * quote,
            verdicts[n % len(verdicts)],
        )
        for n in range(count)
    ]


def test_the_more_line_says_those_surfaces_are_not_asked() -> None:
    prompt = evidence_prompt(_issues(SCOPE_EVIDENCE_ISSUES_MAX + 3))
    [line] = [ln for ln in prompt.splitlines() if ln.startswith("- (+")]
    assert line.startswith("- (+3 more)") and "not asked" in line
    assert "- (+" not in evidence_prompt(_issues(SCOPE_EVIDENCE_ISSUES_MAX))


def test_the_ask_holds_its_bound_itself() -> None:
    both = (OUTCOME_UNSTATED, OUTSIDE_SURFACE)
    for name in (20, 150, 400, 1500):
        issues = _issues(SCOPE_EVIDENCE_ISSUES_MAX + 2, name=name, verdicts=both)
        prompt = evidence_prompt(issues)
        assert len(prompt) <= EVIDENCE_PROMPT_MAX_CHARS, (name, len(prompt))
        # Never by dropping a surface or the fixed text.
        asked = [ln for ln in prompt.splitlines() if ln.startswith("- part")]
        assert len(asked) == SCOPE_EVIDENCE_ISSUES_MAX, name
        assert "For each, one of two:" in prompt and "This is asked once." in prompt
        assert scope_evidence.OUTSIDE_SURFACE_PARAGRAPH in prompt
        assert "- (+2 more)" in prompt


def test_an_ask_within_its_bound_reads_as_it_did() -> None:
    [issue] = _issues(1, quote=30)
    prompt = evidence_prompt([issue])
    assert f"- {issue.surface} ('{issue.term}'; the ask: \"{'n' * 30}\"): {'d' * 30}" in prompt
    # The quotes are cut at 80 and 160 characters.
    long = evidence_prompt(_issues(1))
    assert f'"{"n" * 80}…(+320 more chars)"' in long and f'{"d" * 160}…(+240 more chars)' in long


# --- (4) the terms and the start repository on an event -------------------------------------------


def test_the_terms_event_carries_what_a_scope_rule_reads() -> None:
    event = scope_terms_event(ARCHITECT_NODE, STASH, "ledger-service")
    assert event["node"] == ARCHITECT_NODE and event["phase"] == SCOPE_TERMS_PHASE
    assert event["start_repo"] == "ledger-service" and event["count"] == 2
    assert event["terms"] == [
        {
            "term": "account",
            "requirement": "R1",
            "kind": "surface",
            "resolution": "in_scope",
            "ask_phrase": "",
            "evidence": [LEDGER],
        },
        {
            "term": "seat",
            "requirement": "R1",
            "kind": "surface",
            "resolution": "in_scope",
            "ask_phrase": "the seat is released again",
            "evidence": [SLOT],
        },
    ]
    assert "truncated_here" not in event
    assert scope_terms_event(ARCHITECT_NODE, None, None) is None, "no terms, no event"
    assert scope_terms_event(ARCHITECT_NODE, {"terms": "?"}, None) is None


def test_a_rule_replayed_on_the_event_reads_as_on_the_record() -> None:
    event = json.loads(json.dumps(scope_terms_event(ARCHITECT_NODE, STASH, None)))
    rebuilt = stash_of([{"phase": "other"}, event])
    writes = [["ledger-service/src/"]]
    for record in (STASH, rebuilt):
        [standing] = judge(record, writes, [INSIDE], None, None, None, StoreLookup(HELD))
        assert (standing.surface, standing.answered, standing.verdict, standing.needed) == (
            "slot-service",
            "none",
            "outcome_unserved",
            "the seat is released again",
        )
    assert scope_evidence.ask_words(rebuilt, "seat") == scope_evidence.ask_words(STASH, "seat")
    assert stash_of([]) == {"terms": []}


def test_the_terms_event_stays_within_the_budget() -> None:
    terms = [
        {
            **_term(
                f"term {n:03d}",
                "in_scope",
                *[f"part{n:03d}-service@main::path.{k}" + "x" * 300 for k in range(6)],
            ),
            "ask_phrase": "the ask says " + "y" * 600,
        }
        for n in range(120)
    ]
    event = scope_terms_event(ARCHITECT_NODE, stash(*terms), None)
    assert event is not None and _size(event) <= MAX_EVENT_BYTES - 256
    assert event["count"] == 120 and len(event["terms"]) < 120
    assert f"terms {len(event['terms'])} of 120" in event["truncated_here"]
    first = event["terms"][0]
    assert first["term"] == "term 000" and first["evidence"][0].startswith("part000-service@main::")
    # A cut evidence entry still names its surface, which is what a rule reads.
    assert scope_evidence.surface_of(first["evidence"][0]) == "part000-service"


async def test_every_sketch_records_its_terms_once(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    answer = ScopeDecision(term="seat", decision="kept", reason="seats stay")  # type: ignore[arg-type]
    agent = StubAgent([_sketch([INSIDE]), _sketch([answer]), _story_details("S1")])
    await author_in_segments(
        agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led, scope_lookup=Store(SLOT)
    )
    trace = read_trace(led)
    [event] = [e for e in trace if e.get("phase") == SCOPE_TERMS_PHASE]
    assert [t["term"] for t in event["terms"]] == ["account", "seat"]
    assert event["start_repo"] is None, "one repository: the workspace is its own start"
    first_round = next(i for i, e in enumerate(trace) if e.get("phase") == SCOPE_REASK_PHASE)
    assert trace.index(event) < first_round, "before the rounds it explains"
    # A ledger without a scope record writes none.
    (tmp_path / "bare").mkdir()
    led2, _ = _ledger(tmp_path / "bare")
    plain = StubAgent([design_sketch("S1"), _story_details("S1")])
    await author_in_segments(plain, DESIGN_SEGMENTS, "brief", size=1, ledger=led2)
    assert [e for e in read_trace(led2) if e.get("phase") == SCOPE_TERMS_PHASE] == []
