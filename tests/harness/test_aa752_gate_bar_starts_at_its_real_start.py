"""The gate's drawn bar starts when the gate really started.

The ``gate.<arm>`` span starts at the request (the arm's start plus its own clock); its end event
carries ``gate_started_at``, the moment the gate took its slot. A gate that waited is drawn as two
bars - the wait, from the request to the real start, and the gate's run from there to its end. A
record without the real start, or one that did not wait, is drawn as one bar from the request.

Hermetic.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from autonomous_agent.harness import flow_gantt
from autonomous_agent.harness.activity_log import Event

REQUESTED = datetime(2027, 1, 15, 8, 40, 0, tzinfo=UTC)
WAIT = timedelta(minutes=12, seconds=10)
RUN = timedelta(minutes=5)


def _ts(when: datetime) -> str:
    return when.isoformat(timespec="microseconds")


def _events(data: dict[str, str]) -> list[Event]:
    end = REQUESTED + WAIT + RUN
    return [
        Event(ts=_ts(REQUESTED), actor="harness", step="gate.x", phase="start"),
        Event(ts=_ts(end), actor="harness", step="gate.x", phase="end", data=data),
    ]


def _gate_bars(data: dict[str, str]) -> list[flow_gantt.Bar]:
    gantt = flow_gantt.harness_gantt({"run": {"id": "demo"}}, _events(data))
    section = next(s for s in gantt.sections if s.title == "Arm X")
    return sorted(
        (bar for bar in section.bars if bar.label.startswith("gate X")),
        key=lambda bar: bar.start_utc,
    )


def test_gate_that_waited_is_drawn_as_wait_then_run() -> None:
    """The main behaviour, no fixture: two bars, the second from the real start."""
    data = {
        "summary": "1 repositories; 2 tests; 0 failing; 0 regressions",
        "wait_s": str(WAIT.total_seconds()),
        "width": "1",
        "gate_requested_at": _ts(REQUESTED),
        "gate_started_at": _ts(REQUESTED + WAIT),
    }
    wait, run = _gate_bars(data)
    assert wait.label.startswith("gate X waiting for its slot")
    assert (wait.start_utc, wait.seconds) == (REQUESTED, WAIT.total_seconds())
    assert not run.label.startswith("gate X waiting")
    assert (run.start_utc, run.seconds) == (REQUESTED + WAIT, RUN.total_seconds())
    assert "0 regressions" in run.label and "0 regressions" not in wait.label
    gantt = flow_gantt.harness_gantt({"run": {"id": "demo"}}, _events(data))
    assert "waiting for its slot" in gantt.times
    assert flow_gantt.lint_block(flow_gantt.render(gantt)) == []


def test_an_older_record_without_the_real_start_is_drawn_as_before() -> None:
    (bar,) = _gate_bars({"summary": "1 repositories", "wait_s": "730.0", "width": "1"})
    assert (bar.start_utc, bar.seconds) == (REQUESTED, (WAIT + RUN).total_seconds())
    gantt = flow_gantt.harness_gantt(
        {"run": {"id": "demo"}}, _events({"summary": "1 repositories"})
    )
    assert "waiting for its slot" not in gantt.times


def test_a_gate_that_did_not_wait_is_one_bar() -> None:
    data = {"gate_requested_at": _ts(REQUESTED), "gate_started_at": _ts(REQUESTED)}
    (bar,) = _gate_bars(data)
    assert (bar.start_utc, bar.seconds) == (REQUESTED, (WAIT + RUN).total_seconds())


def test_a_real_start_outside_the_span_or_unreadable_is_one_bar() -> None:
    for started in (_ts(REQUESTED + WAIT + RUN + RUN), _ts(REQUESTED - RUN), "soon", ""):
        (bar,) = _gate_bars({"gate_started_at": started})
        assert (bar.start_utc, bar.seconds) == (REQUESTED, (WAIT + RUN).total_seconds()), started
