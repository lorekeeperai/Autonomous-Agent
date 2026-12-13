"""The second look's event fits its budget and its calls are attributed without a stamp.

The `reach_reask` event is cut to the trace's event budget the way a scope round's event is: the
answers' reasons are shortened first, then `consumes` and `components` are bounded per part
(`consumes_of` keeps the count), then the lists of names lose their last entries - never
`resolved`, `open`, `added_stories` nor the event's identity - and `truncated_here` says what was
done.

The event says how many model calls the look made (`model_calls`) and the profile marks that many
as the look's, whether or not the call events or the event carry a stamp. Synthetic names only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autonomous_agent.activity import MAX_EVENT_BYTES, log_audit_event
from autonomous_agent.harness import flow_facts, second_look_facts
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes import reach_reask
from autonomous_agent.nodes.reach_reask import (
    REACH_EVENT_BUDGET_BYTES,
    REACH_REASK_MAX,
    REACH_REASK_PHASE,
    ReachAnswer,
    ReachDecision,
    asked,
    findings,
    fit_reach_event,
)
from tests.harness.test_aa856_design_profile import T0, _call, _tool, _trace, _x_dir
from tests.unit.test_scope_reads_writes import _story, design
from tests.unit.test_segments import StubAgent
from tests.unit.test_task_gate import _ledger

ROLE = "architect_design"
REASON = "it only reads the settled event through the existing listener and changes nothing " * 3


def _part(n: int) -> str:
    return f"consumer-service-number-{n:02d}"


def _event(parts: int = REACH_REASK_MAX, identifiers: int = 12) -> dict[str, Any]:
    names = [_part(n) for n in range(parts)]
    return {
        "node": "architect_design",
        "phase": REACH_REASK_PHASE,
        "asked": True,
        "issues": [
            {
                "part": name,
                "consumes": [f"ledger.events.SettledNotice{i:02d}" for i in range(identifiers)],
                "components": [
                    f"{name}@main::consumer.listener.SettledListener.on#1:{i:06d}" for i in range(2)
                ],
                "also": "blast_radius page",
                "dismissed": True,
            }
            for name in names
        ],
        "named": parts + 30,
        "cut": 30,
        "bound": REACH_REASK_MAX,
        "cut_parts": [f"cut-service-number-{n:02d}" for n in range(30)],
        "taken": True,
        "answers": [
            {"part": name, "answered": "not_needed", "reason": REASON[:200]} for name in names
        ],
        "resolved": {"by_story": 0, "by_component": 0, "not_needed": parts - 2, "left": 2},
        "open": names[-2:],
        "added_stories": ["S9"],
        "refused_stories": [],
        "call_s": 28.5,
        "model_calls": 2,
    }


def _size(event: dict[str, Any]) -> int:
    return len(json.dumps(event).encode())


def test_an_event_within_the_budget_is_written_as_it_is() -> None:
    small = _event(parts=3, identifiers=2)
    assert _size(small) <= REACH_EVENT_BUDGET_BYTES
    assert fit_reach_event(small, REACH_EVENT_BUDGET_BYTES) is small


def test_a_full_look_is_cut_to_the_budget_reasons_first() -> None:
    whole = _event()
    assert _size(whole) > MAX_EVENT_BYTES, "24 parts pass the budget"
    # Just over: the reasons alone bring it back, nothing else is touched.
    near = fit_reach_event(whole, _size(whole) - 500)
    assert near["issues"] == whole["issues"] and near["cut_parts"] == whole["cut_parts"]
    assert all(len(a["reason"]) < 100 for a in near["answers"])
    assert near["truncated_here"].endswith("reasons shortened")
    # To the event budget: bounded per part; sixteen parts keep every row.
    sixteen = fit_reach_event(_event(parts=16), REACH_EVENT_BUDGET_BYTES)
    assert _size(sixteen) <= REACH_EVENT_BUDGET_BYTES and "lists_cut" not in sixteen
    assert len(sixteen["issues"]) == len(sixteen["answers"]) == 16
    # The worst case - 24 parts, each answered with a full reason: every answer stays, the
    # names the bound cut go first and only then the last parts' rows.
    fitted = fit_reach_event(whole, REACH_EVENT_BUDGET_BYTES)
    assert _size(fitted) <= REACH_EVENT_BUDGET_BYTES < MAX_EVENT_BYTES
    assert [a["part"] for a in fitted["answers"]] == [a["part"] for a in whole["answers"]]
    assert fitted["lists_cut"]["cut_parts"] == [0, 30]
    assert fitted["lists_cut"]["issues"] == [len(fitted["issues"]), 24]
    assert len(fitted["issues"]) >= 20
    assert [i["part"] for i in fitted["issues"]] == [
        i["part"] for i in whole["issues"][: len(fitted["issues"])]
    ]
    assert all(i["consumes_of"] == 12 and len(i["consumes"]) < 12 for i in fitted["issues"])
    assert all(i["dismissed"] is True for i in fitted["issues"])
    for key in ("resolved", "open", "added_stories", "named", "cut", "bound", "model_calls"):
        assert fitted[key] == whole[key], key
    assert "cut to" in fitted["truncated_here"] and "consumes" in fitted["truncated_here"]
    assert whole["issues"][0]["consumes"][-1].endswith("11"), "the event handed in is not changed"


def test_past_every_bound_the_lists_lose_their_last_entries_and_say_so() -> None:
    whole = _event()
    tight = fit_reach_event(whole, 3000)
    assert _size(tight) <= 3000
    for key in ("resolved", "open", "added_stories"):
        assert tight[key] == whole[key], key
    assert tight["lists_cut"]["issues"][1] == REACH_REASK_MAX
    assert len(tight["issues"]) == tight["lists_cut"]["issues"][0] < REACH_REASK_MAX
    assert all(isinstance(i, dict) and "part" in i for i in tight["issues"]), "no marker entry"
    # An event this cannot measure is returned unchanged.
    odd = {"issues": object()}
    assert fit_reach_event(odd, 10) is odd


def test_the_findings_say_how_many_more_identifiers_a_bounded_part_consumes() -> None:
    fitted = fit_reach_event(_event(parts=16), REACH_EVENT_BUDGET_BYTES)
    kept = len(fitted["issues"][0]["consumes"])
    found = findings([fitted])
    assert 0 < kept < 12 and f"and {12 - kept} more" in found[0].text
    # A part whose row the budget cut is a finding, without its identifiers.
    worst = findings([fit_reach_event(_event(), REACH_EVENT_BUDGET_BYTES)])
    assert "mentions an emitted identifier" in worst[1].text


async def test_the_written_event_is_within_the_budget_and_counts_its_calls(
    tmp_path: Path,
) -> None:
    led, _ = _ledger(tmp_path)
    names = [f"consumer-service-number-{n:02d}" for n in range(30)]
    emits = [f"ledger.events.SettledNotice{i:02d}" for i in range(12)]

    def store(term: str, *_: Any) -> str:
        return "\n".join(f"{n}@main::consumer.listener.SettledListener.on#1:{0:06d}" for n in names)

    class Recording(StubAgent):
        """A stub whose every call writes the usage event a role's recorder writes."""

        async def invoke_async(self, *args: Any, **kwargs: Any) -> Any:
            log_audit_event(led, {"node": "model", "phase": "call", "role": ROLE})
            log_audit_event(led, {"node": "model", "phase": "call", "role": f"{ROLE}[research-1]"})
            return await super().invoke_async(*args, **kwargs)

    story = _story("S1", writes=["ledger-service/src/"]).model_copy(update={"emits": emits})
    answer = ReachAnswer(
        decisions=[
            ReachDecision(part=n, answer="not_needed", reason=REASON)
            for n in names[:REACH_REASK_MAX]
        ]
    )
    log_audit_event(led, {"node": "model", "phase": "call", "role": ROLE})  # a detail call
    await asked(Recording([answer]), design(story), led, None, None, store)
    line = next(
        raw
        for raw in (Path(led["run_dir"]) / "trace.jsonl").read_text().splitlines()
        if f'"{REACH_REASK_PHASE}"' in raw
    )
    assert len(line.encode()) <= MAX_EVENT_BYTES
    event = next(e for e in read_trace(led) if e.get("phase") == REACH_REASK_PHASE)
    assert event["model_calls"] == 1, "the role's own calls of the look, no other agent's"
    assert len(event["issues"]) == REACH_REASK_MAX and event["resolved"]["not_needed"] == 24
    assert "truncated_here" in event and event["issues"][0]["consumes_of"] == 12


def test_the_bounds_are_the_asks_own() -> None:
    assert REACH_EVENT_BUDGET_BYTES < MAX_EVENT_BYTES
    assert reach_reask.FITTED_CONSUMES_MAX == reach_reask.PART_IDENTIFIERS_MAX


# --- the design profile ------------------------------------------------------------------------


def _reach(**fields: Any) -> dict[str, Any]:
    return {
        "node": "architect_design",
        "phase": "reach_reask",
        "asked": True,
        "taken": True,
        **fields,
    }


def _unstamped(event: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in event.items() if k != "at"}


def _phases(tmp_path: Path, *more: dict[str, Any]) -> dict[str, Any]:
    trace = [*_trace()[:-1], *more]
    phases: dict[str, Any] = flow_facts.design_profile(_x_dir(tmp_path, trace))["phases"]
    return phases


def test_the_looks_calls_are_attributed_without_a_stamp(tmp_path: Path) -> None:
    calls = (
        _unstamped(_call(ROLE, 215, out=40, read=100, write=10)),
        _tool(ROLE, 216, "get_component", 100),
        _unstamped(_call(ROLE, 240, out=500, read=110, write=20, s=20.0)),
    )
    # The call events carry no stamp; the event says how many calls were the look's.
    phases = _phases(tmp_path / "a", *calls, _reach(model_calls=2, call_s=30.0, at=T0 + 240))
    assert (phases["reach_reask"]["calls"], phases["reach_reask"]["output_tokens"]) == (2, 540)
    assert "sketch_reask" not in phases and "after_sketch" not in phases
    # Nor does the event: a failed look that was never stamped.
    failed = _phases(
        tmp_path / "b", *calls[2:], _reach(model_calls=1, taken=False, error="refused")
    )
    assert failed["reach_reask"]["calls"] == 1 and "after_sketch" not in failed


def test_the_count_takes_no_call_of_another_phase(tmp_path: Path) -> None:
    before = _phases(tmp_path / "a")
    none = _phases(tmp_path / "b", _reach(model_calls=0, taken=False, error="x", call_s=0.2))
    assert {n: p["calls"] for n, p in none.items()} == {n: p["calls"] for n, p in before.items()}
    # One call counted: only the last of the two is the look's.
    one = _phases(
        tmp_path / "c",
        _call(ROLE, 215, out=40, read=100, write=10),
        _call(ROLE, 240, out=500, read=110, write=20, s=20.0),
        _reach(model_calls=1, call_s=30.0, at=T0 + 240),
    )
    assert one["reach_reask"]["calls"] == 1 and one["reach_reask"]["output_tokens"] == 500


def test_an_event_recorded_before_the_count_is_read_by_its_window() -> None:
    turns: list[dict[str, Any]] = [{"call": {"at": T0 + 240.0}}]
    event = _reach(call_s=30.0, at=T0 + 240)
    assert second_look_facts.mark_reach_turns(turns, event) == 1
    assert second_look_facts.mark_reach_turns([{"call": {}}], event) == 0
