"""`autonomous_agent/harness/flow_gantt.py` — the four FLOW gantts rendered by script.

The rules under test: `dateFormat YYYY-MM-DD HH:mm:ss`, second resolution with no minute padding,
bars of at least `1s` and milestones of `0s`, no colon (or `#`, `;`, newline) in a label, rows in
start order inside a section, sections in the order of their earliest row, the mm:ss duration
format, a legend table and a Times paragraph under every block, and `splice` leaving every other
byte of a FLOW file alone. The synthetic inputs are dicts and `Event`s - no files - except the CLI
test, which builds the synthetic run directory of `test_flow_facts` under `tmp_path`, and the recorded-run test,
which reads the pinned T1305 run and skips when it is absent.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import flow_facts, flow_gantt
from autonomous_agent.harness.activity_log import Actor, Event, Phase, read_events
from autonomous_agent.harness.arm_run import GATE_SPAN_NOTE
from tests.harness.recorded_runs import pinned_run
from tests.harness.test_flow_facts import synthetic_run

PINNED = "smoketest-contacts-limit-v2-02102026T1305"
#: A run whose activity log carries a gate span with the harness's GATE_SPAN_NOTE.
PINNED_WITH_LOG = "smoketest-contacts-limit-v2-05102026T1514"
ROOT = Path(__file__).resolve().parents[2]
GATE_SUMMARY = "25 tests; 15 failing (baseline 17); 0 regressions, 2 newly passing"

#: One mermaid task row as the renderer must write it: a label free of `:`/`#`/`;`, then
#: `:[tag, ]* YYYY-MM-DD HH:mm:ss, Ns`.
TASK_ROW = re.compile(
    r"^    (?P<label>[^:#;]+?) :(?P<tags>(?:(?:done|active|crit|milestone), )*)"
    r"(?P<start>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}), (?P<secs>\d+)s$"
)
SECTION_ROW = re.compile(r"^    section (?P<title>[^:#;]+)$")
DIRECTIVE = re.compile(r"^    (title |dateFormat |axisFormat |%%)")


def _utc(text: str) -> datetime:
    return datetime.fromisoformat(text).astimezone(UTC)


def _mermaid_lines(block: str) -> list[str]:
    """The lines between the fences of the one mermaid block in `block`."""
    assert block.startswith("```mermaid\n"), block[:40]
    inner = block.split("```mermaid\n", 1)[1].split("\n```", 1)[0]
    return inner.split("\n")


def _sections(block: str) -> list[tuple[str, list[dict[str, Any]]]]:
    """The chart's sections in file order, each with its parsed rows."""
    out: list[tuple[str, list[dict[str, Any]]]] = []
    for line in _mermaid_lines(block)[3:]:  # theme line, `gantt`, title handled by the checks
        if not line.strip() or DIRECTIVE.match(line):
            continue
        section = SECTION_ROW.match(line)
        if section:
            out.append((section.group("title"), []))
            continue
        row = TASK_ROW.match(line)
        assert row, f"not a task row: {line!r}"
        assert out, f"a row before any section: {line!r}"
        tags = tuple(t for t in row.group("tags").split(", ") if t)
        out[-1][1].append(
            {
                "label": row.group("label"),
                "tags": tags,
                "start": row.group("start"),
                "secs": int(row.group("secs")),
            }
        )
    return out


def _rows(block: str) -> list[dict[str, Any]]:
    return [row for _, rows in _sections(block) for row in rows]


def _task_lines(block: str) -> list[str]:
    return [line for line in _mermaid_lines(block) if TASK_ROW.match(line)]


def _colon_column(line: str) -> int:
    """The 1-based column of a task row's ` :` colon."""
    return line.index(" :") + 2


def _assert_short_lines(block: str) -> None:
    """No task line a word-wrapping viewer can split before its ` :`."""
    for line in _task_lines(block):
        assert len(line) <= flow_gantt.TASK_LINE_MAX, f"{len(line)} characters: {line!r}"
        assert (
            _colon_column(line) <= flow_gantt.TASK_COLON_MAX
        ), f"colon at column {_colon_column(line)}: {line!r}"


def _assert_mechanics(block: str) -> list[tuple[str, list[dict[str, Any]]]]:
    """Every gantt rule, on one rendered block; returns the parsed sections."""
    lines = _mermaid_lines(block)
    assert lines[0] == flow_gantt.THEME
    assert lines[1] == "gantt"
    assert lines[2].startswith("    title ")
    assert ":" not in lines[2][len("    title ") :]
    assert "    dateFormat YYYY-MM-DD HH:mm:ss" in lines
    assert "    axisFormat %H:%M" in lines
    sections = _sections(block)
    for title, rows in sections:
        assert rows, f"empty section {title!r}"
        starts = [row["start"] for row in rows]
        assert starts == sorted(starts), f"rows out of start order in {title!r}: {starts}"
        for row in rows:
            assert ":" not in row["label"] and "#" not in row["label"] and ";" not in row["label"]
            if "milestone" in row["tags"]:
                assert row["secs"] == 0, row
            else:
                assert row["secs"] >= 1, row
    earliest = [min(row["start"] for row in rows) for _, rows in sections]
    assert earliest == sorted(earliest), f"sections out of order: {earliest}"
    assert "| Colour | Tag | Means |" in block
    assert "\nTimes: " in block
    assert flow_gantt.lint_block(block) == []
    _assert_short_lines(block)
    return sections


# --- the rules ---------------------------------------------------------------------------------


def test_fmt_duration_follows_the_operators_rule() -> None:
    assert flow_gantt.fmt_duration(0) == "0 s"
    assert flow_gantt.fmt_duration(24) == "24 s"
    assert flow_gantt.fmt_duration(59.4) == "59 s"
    assert flow_gantt.fmt_duration(60) == "01:00"
    assert flow_gantt.fmt_duration(303) == "05:03"
    assert flow_gantt.fmt_duration(3599) == "59:59"
    assert flow_gantt.fmt_duration(3600) == "1:00:00"
    assert flow_gantt.fmt_duration(4335.6) == "1:12:16"
    assert flow_gantt.fmt_duration(10 * 3600 + 5) == "10:00:05"
    assert flow_gantt.fmt_duration(-3) == "0 s"
    # Inside a label the same rule is written without a colon (a colon ends a mermaid label).
    assert flow_gantt.fmt_duration_label(24) == "24 s"
    assert flow_gantt.fmt_duration_label(303) == "05m03s"
    assert flow_gantt.fmt_duration_label(4335.6) == "1h12m16s"


def test_render_has_no_colon_in_labels_rows_in_start_order_and_second_resolution() -> None:
    assert (
        flow_gantt.sanitise_label("req_gate: validated R1 to R3") == "req_gate - validated R1 to R3"
    )
    assert (
        flow_gantt.sanitise_label("77 reports 13:28:00 to 13:32:31")
        == "77 reports 13h28m00s to 13h32m31s"
    )
    assert flow_gantt.sanitise_label("launched at 13:05") == "launched at 13h05m"
    assert flow_gantt.sanitise_label("t 2026-10-02T13:05:37.123Z") == "t 2026-10-02T13h05m37sZ"
    cleaned = flow_gantt.sanitise_label("ContactsServiceImplTest#testCreate1; then\nthinking")
    assert "#" not in cleaned and ";" not in cleaned and "\n" not in cleaned
    assert cleaned == "ContactsServiceImplTest testCreate1, then thinking"
    assert flow_gantt.sanitise_label("") == "-"
    assert flow_gantt.clock(_utc("2026-10-02T13:05:37.9+00:00")) == "13h05m37s"

    t0 = _utc("2026-10-02T13:05:39.700+00:00")
    gantt = flow_gantt.Gantt(
        title="demo: a title with a colon",
        sections=[
            flow_gantt.Section(
                "Later: section",
                [
                    flow_gantt.Bar("b2 at 13:07:00", t0 + timedelta(seconds=81), 12.6),
                    flow_gantt.Bar("b1 open", t0 + timedelta(seconds=70), 0.3, ("active",)),
                    flow_gantt.Bar("tie second", t0 + timedelta(seconds=70, microseconds=900), 5),
                    flow_gantt.Bar("m", t0 + timedelta(seconds=75), 0, ("crit", "milestone")),
                ],
            ),
            flow_gantt.Section(
                "Earlier",
                [
                    # +02:00 offset: 13:05:39 UTC is 15:05:39 there - rendered in UTC.
                    flow_gantt.Bar(
                        "done #1; two\nlines",
                        t0.astimezone(timezone(timedelta(hours=2))),
                        290,
                        ("done",),
                    )
                ],
            ),
            flow_gantt.Section("Empty", []),
        ],
        legend=flow_gantt.HARNESS_LEGEND,
        times="from a: test",
    )
    block = flow_gantt.render(gantt)
    sections = _assert_mechanics(block)
    assert [title for title, _ in sections] == ["Earlier", "Later - section"]
    lines = _mermaid_lines(block)
    assert lines[2] == "    title demo - a title with a colon"
    earlier, later = (rows for _, rows in sections)
    assert earlier == [
        {
            "label": "done 1, two lines",
            "tags": ("done",),
            "start": "2026-10-02 13:05:39",
            "secs": 290,
        }
    ]
    assert [row["label"] for row in later] == ["b1 open", "tie second", "m", "b2 at 13h07m00s"]
    assert later[0] == {
        "label": "b1 open",
        "tags": ("active",),
        "start": "2026-10-02 13:06:49",  # the recorded second, not padded to the minute
        "secs": 1,  # 0.3 s drawn as the minimum 1s
    }
    assert later[1]["start"] == "2026-10-02 13:06:49"  # a tie keeps the given order (stable)
    assert later[2] == {
        "label": "m",
        "tags": ("crit", "milestone"),
        "start": "2026-10-02 13:06:54",
        "secs": 0,
    }
    assert later[3]["secs"] == 13  # 12.6 s rounds to whole seconds
    assert "    b1 open :active, 2026-10-02 13:06:49, 1s" in lines
    assert "    m :crit, milestone, 2026-10-02 13:06:54, 0s" in lines
    assert "| `#4C78A8` blue | *(none)* |" in block
    assert block.rstrip().endswith("Times: from a - test") or block.rstrip().endswith(
        "Times: from a: test"
    )
    # The linter catches what the renderer forbids.
    broken = block.replace("    m :crit, milestone,", "    m: late :crit, milestone,")
    assert any("colon" in problem for problem in flow_gantt.lint_block(broken))
    padded = block.replace(
        "    b1 open :active, 2026-10-02 13:06:49, 1s",
        "    b1 open :active, 2026-10-02 13:06:49, 0s",
    )
    assert any("0s" in problem for problem in flow_gantt.lint_block(padded))


# --- the builders ------------------------------------------------------------------------------


def _event(
    ts: str,
    actor: Actor,
    step: str,
    phase: Phase,
    note: str | None = None,
    data: dict[str, Any] | None = None,
) -> Event:
    return Event(ts=ts, actor=actor, step=step, phase=phase, note=note, data=data)


def _harness_events() -> list[Event]:
    d = "2026-10-02T"
    return [
        _event(f"{d}13:03:01.100000+00:00", "agent", "cleanup", "start"),
        _event(f"{d}13:03:02.000000+00:00", "agent", "cleanup.leftovers", "start"),
        _event(
            f"{d}13:03:20.000000+00:00", "agent", "cleanup.leftovers", "end", data={"removed": 3}
        ),
        _event(f"{d}13:03:21.000000+00:00", "agent", "cleanup.remember", "start"),
        _event(
            f"{d}13:03:22.000000+00:00",
            "agent",
            "cleanup.remember",
            "end",
            note="false positive: .remember under the runs root",
            data={"status": "error"},
        ),
        _event(f"{d}13:04:20.000000+00:00", "agent", "cleanup", "end", data={"freed_mb": 9}),
        _event(f"{d}13:04:25.000000+00:00", "agent", "credentials", "start"),
        _event(
            f"{d}13:04:33.000000+00:00", "agent", "credentials", "end", data={"expires": "14:09"}
        ),
        _event(f"{d}13:04:34.000000+00:00", "agent", "dry_run", "start"),
        _event(f"{d}13:05:10.000000+00:00", "agent", "dry_run", "end", data={"exit": 4}),
        _event(f"{d}13:05:37.000000+00:00", "agent", "launch", "mark", data={"run_id": "demo"}),
        _event(f"{d}13:05:39.000000+00:00", "harness", "preflight.credentials", "start"),
        _event(f"{d}13:05:40.000000+00:00", "harness", "preflight.credentials", "end"),
        _event(f"{d}13:05:41.000000+00:00", "harness", "preflight.store_probe", "start"),
        _event(
            f"{d}13:06:02.000000+00:00",
            "harness",
            "preflight.store_probe",
            "end",
            data={"verdict": "store probe: ok - 11 tools"},
        ),
        _event(f"{d}13:06:02.900000+00:00", "harness", "arm.a", "start"),
        _event(f"{d}13:06:02.900000+00:00", "harness", "arm.b", "start"),
        _event(f"{d}13:06:02.900000+00:00", "harness", "arm.x", "start"),
        _event(f"{d}13:11:06.000000+00:00", "harness", "gate.a", "start"),
        _event(f"{d}13:11:23.000000+00:00", "harness", "gate.a", "end"),
        _event(
            f"{d}13:11:23.100000+00:00",
            "harness",
            "arm.a",
            "end",
            data={"status": "ok", "wall": 302.6},
        ),
        _event(
            f"{d}13:11:23.200000+00:00",
            "harness",
            "score.a",
            "mark",
            data={"recall": 1.0, "gate": "28 tests; 15 failing; 0 regressions"},
        ),
        _event(f"{d}13:14:36.000000+00:00", "harness", "gate.b", "start"),
        _event(f"{d}13:14:53.000000+00:00", "harness", "gate.b", "end"),
        _event(
            f"{d}13:14:53.900000+00:00",
            "harness",
            "arm.b",
            "end",
            data={"status": "error", "wall": 509.6},
        ),
        _event(f"{d}13:14:54.000000+00:00", "harness", "score.b", "mark", data={"recall": 0.5}),
        _event(
            f"{d}13:39:45.000000+00:00",
            "harness",
            "harness_exit",
            "mark",
            data={"verdict": "PASS", "exit": 0},
        ),
        _event(f"{d}13:40:00.000000+00:00", "agent", "archive", "start"),
        _event(f"{d}13:40:05.000000+00:00", "agent", "archive", "end"),
        _event(f"{d}13:40:10.000000+00:00", "agent", "suite", "start"),
        _event(f"{d}13:46:10.000000+00:00", "agent", "suite", "end", data={"passed": 3016}),
        _event(f"{d}13:46:20.000000+00:00", "agent", "flow_generation", "start"),
        _event(f"{d}13:50:00.000000+00:00", "agent", "memory", "mark"),
        _event(f"{d}13:50:30.000000+00:00", "agent", "something_else", "mark"),
    ]


def _harness_facts() -> dict[str, Any]:
    return {
        "run": {"id": "smoketest-demo-02102026T1305", "task": "demo"},
        "meta": {"started_at": "2026-10-02T13:05:39.053685+00:00"},
        "arms": {
            "a": {"status": "ok", "wall_clock_s": 302.6, "stream": None},
            "b": {"status": "ok", "wall_clock_s": 509.6, "stream": None},
            "x": {"status": "ok", "wall_clock_s": 2003.0},
        },
        "x": None,
        "activity": [],
    }


# --- short task lines --------------------------------------------------------------------------


def test_task_lines_stay_short_for_wrapping_viewers() -> None:
    """A viewer that word-wraps a long task row at the space before its colon breaks the chart
    (`Expecting 'taskData', got 'NL'`): labels cap at 100, a note beside data is
    its first clause, and no task line is longer than 150 characters or has its colon past 106."""
    assert flow_gantt.LABEL_MAX == 100
    capped = flow_gantt.sanitise_label("x" * 300)
    assert len(capped) == 100 and capped.endswith("…")

    t_arm = "2026-10-05T15:17:31.496270+00:00"
    t_gate = "2026-10-05T15:22:05.123456+00:00"
    t_end = "2026-10-05T15:22:23.456789+00:00"
    events = [
        Event(ts=t_arm, actor="harness", step="arm.b", phase="start"),
        Event(
            ts=t_gate,
            actor="harness",
            step="arm.b",
            phase="end",
            data={"status": "ok", "wall_clock_s": "274.1"},
        ),
        Event(ts=t_gate, actor="harness", step="gate.b", phase="start", note=GATE_SPAN_NOTE),
        Event(
            ts=t_end, actor="harness", step="gate.b", phase="end", data={"summary": GATE_SUMMARY}
        ),
        Event(ts=t_end, actor="agent", step="cleanup", phase="start"),
        Event(
            ts="2026-10-05T15:22:40+00:00",
            actor="agent",
            step="cleanup",
            phase="end",
            note="freed 0 GB real (10 MB), 9.2 GB apparent",
        ),
    ]
    block = flow_gantt.render(flow_gantt.harness_gantt({"run": {"id": "demo"}}, events))
    sections = dict(_assert_mechanics(block))
    (gate_row,) = [row for row in sections["Arm B"] if row["label"].startswith("gate B")]
    # the data, then the note's first clause only - never the 150-character sentence
    assert (
        gate_row["label"] == f"gate B (summary {flow_gantt.sanitise_label(GATE_SUMMARY)}) - derived"
    )
    (gate_line,) = [line for line in _task_lines(block) if line.lstrip().startswith("gate B")]
    assert len(gate_line) <= flow_gantt.TASK_LINE_MAX
    assert _colon_column(gate_line) <= flow_gantt.TASK_COLON_MAX
    # a note without data stays whole
    (cleanup_row,) = [
        row for row in sections["Pre-launch cleanup"] if row["label"].startswith("cleanup")
    ]
    assert cleanup_row["label"] == "cleanup - freed 0 GB real (10 MB), 9.2 GB apparent"
    # the full gate clause is said once, in the Times paragraph
    times = block.split("\nTimes: ", 1)[1]
    assert "start = arm start + wall_clock_s" in times
    assert flow_gantt.TASK_LINE_MAX == 150 and flow_gantt.TASK_COLON_MAX == 106


def test_render_refuses_a_task_line_a_wrapping_viewer_can_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    t0 = _utc("2026-10-05T15:22:05+00:00")
    long_label = "w" * 170
    gantt = flow_gantt.Gantt(
        title="demo",
        sections=[flow_gantt.Section("S", [flow_gantt.Bar(long_label, t0, 18)])],
        legend=flow_gantt.HARNESS_LEGEND,
        times="t",
    )
    short = flow_gantt.render(gantt)  # the cap keeps the line legal
    _assert_short_lines(short)
    assert flow_gantt.lint_block(short) == []
    # a later cap change must not slip an over-long line past render
    monkeypatch.setattr(flow_gantt, "LABEL_MAX", 200)
    with pytest.raises(ValueError, match=r"characters|column"):
        flow_gantt.render(gantt)
    # lint_block reports the same two rules on a hand-edited block
    row = _task_lines(short)[0]
    bad = short.replace(row, f"    {long_label} :{t0:%Y-%m-%d %H:%M:%S}, 18s")
    problems = flow_gantt.lint_block(bad)
    assert any(str(flow_gantt.TASK_LINE_MAX) in problem for problem in problems), problems
    assert any(str(flow_gantt.TASK_COLON_MAX) in problem for problem in problems), problems


def test_the_gate_row_of_a_recorded_run_with_an_activity_log_is_short() -> None:
    run = pinned_run(PINNED_WITH_LOG)
    facts = flow_facts.collect(run.path)
    block = flow_gantt.render(flow_gantt.harness_gantt(facts, read_events(run.path)))
    sections = dict(_assert_mechanics(block))
    (gate_row,) = [row for row in sections["Arm B"] if row["label"].startswith("gate B")]
    assert gate_row["label"].endswith(") - derived"), gate_row["label"]
    assert "run_trial" not in gate_row["label"]
    (gate_line,) = [line for line in _task_lines(block) if line.lstrip().startswith("gate B")]
    assert len(gate_line) <= flow_gantt.TASK_LINE_MAX
    assert _colon_column(gate_line) <= flow_gantt.TASK_COLON_MAX


def test_harness_gantt_covers_cleanup_launch_arms_gates_and_close_out() -> None:
    events = _harness_events()
    block = flow_gantt.render(flow_gantt.harness_gantt(_harness_facts(), events))
    sections = _assert_mechanics(block)
    titles = [title for title, _ in sections]
    assert titles == [
        "Pre-launch cleanup",
        "Launch",
        "Arm A",
        "Arm B",
        "Arm X",
        "Close-out",
        "Other steps",
    ]
    by_title = dict(sections)

    cleanup = by_title["Pre-launch cleanup"]
    labels = [row["label"] for row in cleanup]
    assert labels[0].startswith("cleanup") and cleanup[0]["start"] == "2026-10-02 13:03:01"
    assert cleanup[0]["secs"] == 79  # 13:03:01.1 → 13:04:20.0, rounded
    assert any(label.startswith("cleanup.leftovers") and "removed 3" in label for label in labels)
    remember = next(row for row in cleanup if row["label"].startswith("cleanup.remember"))
    assert remember["tags"] == ("crit",)  # data status error = an incident
    assert "false positive" in remember["label"] and ":" not in remember["label"]
    assert any(label.startswith("credentials") and "14h09m" in label for label in labels)
    assert any(label.startswith("dry_run") and "exit 4" in label for label in labels)

    launch = by_title["Launch"]
    launch_mark = next(row for row in launch if row["label"].startswith("launch"))
    assert launch_mark["tags"] == ("milestone",) and launch_mark["start"] == "2026-10-02 13:05:37"
    probe = next(row for row in launch if row["label"].startswith("preflight.store_probe"))
    assert probe["secs"] == 21 and probe["tags"] == ()
    assert "store probe - ok - 11 tools" in probe["label"]
    assert sorted(
        r["label"]
        for r in launch
        if r["label"].startswith("arm ") and r["label"].endswith("started")
    ) == [
        "arm A started",
        "arm B started",
        "arm X started",
    ]
    assert all(r["tags"] == ("milestone",) for r in launch if r["label"].endswith("started"))

    arm_a = by_title["Arm A"]
    span_a = next(row for row in arm_a if row["label"].startswith("arm A"))
    assert span_a["tags"] == ("done",) and span_a["start"] == "2026-10-02 13:06:02"
    assert span_a["secs"] == 320  # 13:06:02.9 → 13:11:23.1
    assert "status ok" in span_a["label"] and "wall 05m03s" in span_a["label"]
    gate_a = next(row for row in arm_a if row["label"].startswith("gate A"))
    assert gate_a["secs"] == 17 and gate_a["tags"] == ()
    score_a = next(row for row in arm_a if row["label"].startswith("score A"))
    assert score_a["tags"] == ("milestone",) and "recall 1.0" in score_a["label"]
    assert "28 tests, 15 failing, 0 regressions" in score_a["label"]

    span_b = next(row for row in by_title["Arm B"] if row["label"].startswith("arm B"))
    assert span_b["tags"] == ("crit",)  # the arm's status is error

    arm_x = by_title["Arm X"]
    span_x = arm_x[0]
    assert span_x["label"].startswith("arm X") and span_x["label"].endswith("(open)")
    assert span_x["tags"] == ("active",)
    # an open span is drawn to the last event (13:50:30) from its start (13:06:02.9)
    assert span_x["secs"] == round(
        (_utc("2026-10-02T13:50:30+00:00") - _utc("2026-10-02T13:06:02.9+00:00")).total_seconds()
    )

    close = by_title["Close-out"]
    close_labels = [row["label"] for row in close]
    exit_row = next(row for row in close if row["label"].startswith("harness_exit"))
    assert exit_row["tags"] == ("milestone",) and "PASS" in exit_row["label"]
    assert any(label.startswith("archive") for label in close_labels)
    suite = next(row for row in close if row["label"].startswith("suite"))
    assert suite["secs"] == 360 and "passed 3016" in suite["label"]
    flow = next(row for row in close if row["label"].startswith("flow_generation"))
    assert flow["label"].endswith("(open)") and flow["tags"] == ("active",)
    memory = next(row for row in close if row["label"].startswith("memory"))
    assert memory["tags"] == ("milestone",)
    assert [row["label"] for row in by_title["Other steps"]] == ["something_else"]

    assert "harness-activity.jsonl" in block.split("\nTimes: ")[1]
    assert "minute resolution" in block.split("\nTimes: ")[1]

    # Without an activity log the arm sections fall back to the record: the stream for A/B, the
    # containers and status.md for X, `finished_at` for the gate, run-meta for the launch.
    facts = _harness_facts()
    facts["arms"]["a"]["stream"] = {
        "first_ts": "2026-10-02T13:06:16.039Z",
        "last_ts": "2026-10-02T13:11:06.701Z",
        "result": {"ts": "2026-10-02T13:11:06.701Z", "subtype": "success", "num_turns": 22},
        "timeline": [],
    }
    facts["arms"]["a"]["finished_at"] = "2026-10-02T13:11:23.150000+00:00"
    facts["x"] = {
        "containers": {
            "role-business-1": {
                "label": "business",
                "kind": "role",
                "launched": "2026-10-02T13:06:22+00:00",
                "exited": "2026-10-02T13:11:49+00:00",
                "elapsed_s": 327.0,
                "exit_code": 0,
            }
        },
        "artifacts": {"status.md": {"mtime": "2026-10-02T13:39:28.541697+00:00"}},
    }
    facts["arms"]["x"]["finished_at"] = "2026-10-02T13:39:45.800000+00:00"
    fallback = flow_gantt.render(flow_gantt.harness_gantt(facts, []))
    sections = _assert_mechanics(fallback)
    by_title = dict(sections)
    assert [title for title, _ in sections] == ["Launch", "Arm A", "Arm X"]
    started = by_title["Launch"][0]
    assert started["label"].startswith("harness started") and started["tags"] == ("milestone",)
    assert started["start"] == "2026-10-02 13:05:39"
    session = by_title["Arm A"][0]
    assert session["label"].startswith("arm A session") and session["tags"] == ("done",)
    assert session["start"] == "2026-10-02 13:06:16" and session["secs"] == 291
    gate = by_title["Arm A"][1]
    assert gate["label"].startswith("arm A gate") and gate["secs"] == 16
    assert by_title["Arm A"][2]["tags"] == ("milestone",)
    pipeline = by_title["Arm X"][0]
    assert pipeline["label"].startswith("arm X pipeline") and pipeline["tags"] == ("done",)
    assert pipeline["start"] == "2026-10-02 13:06:22" and pipeline["secs"] == 1987
    assert "no harness-activity.jsonl" in fallback.split("\nTimes: ")[1]


def _x_facts() -> dict[str, Any]:
    def container(
        label: str,
        kind: str,
        role: str,
        launched: str | None,
        exited: str | None,
        elapsed: float | None,
        exit_code: int | None,
        **extra: Any,
    ) -> dict[str, Any]:
        row: dict[str, Any] = {
            "name": f"aa-demo-x-1-{label}",
            "label": label,
            "kind": kind,
            "role": role,
            "story": None,
            "job": None,
            "attempt": 1,
            "launched": launched,
            "exited": exited,
            "elapsed_s": elapsed,
            "exit_code": exit_code,
        }
        row.update(extra)
        return row

    d = "2026-10-02T"
    return {
        "run": {"id": "smoketest-demo-02102026T1305", "task": "demo", "x_dir": "aa-runs/demo-x-1"},
        "meta": None,
        "arms": None,
        "x": {
            "dir": "aa-runs/demo-x-1",
            "containers": {
                "preflight-developer-preflight-1": container(
                    "developer[test_preflight]",
                    "preflight",
                    "developer",
                    f"{d}13:06:20.978+00:00",
                    f"{d}13:14:50.100+00:00",
                    509.1,
                    0,
                ),
                "role-business-1": container(
                    "business",
                    "role",
                    "business",
                    f"{d}13:06:22.283+00:00",
                    f"{d}13:11:49.700+00:00",
                    327.4,
                    0,
                ),
                "researcher-business-1-1": container(
                    "business[research-1.1]",
                    "researcher",
                    "business",
                    f"{d}13:07:03.696+00:00",
                    f"{d}13:08:00.000+00:00",
                    56.3,
                    0,
                    job=1,
                ),
                "researcher-business-2-1": container(
                    "business[research-2.1]",
                    "researcher",
                    "business",
                    f"{d}13:07:05.120+00:00",
                    f"{d}13:09:22.000+00:00",
                    136.9,
                    0,
                    job=2,
                ),
                "role-architect_design-1": container(
                    "architect_design",
                    "role",
                    "architect_design",
                    f"{d}13:11:51.052+00:00",
                    f"{d}13:16:11.000+00:00",
                    259.9,
                    0,
                ),
                "researcher-architect_design-1-1": container(
                    "architect_design[research-1.1]",
                    "researcher",
                    "architect_design",
                    f"{d}13:13:00.000+00:00",
                    f"{d}13:13:40.000+00:00",
                    40.0,
                    0,
                    job=1,
                ),
                "child-S-1-1": container(
                    "developer[S-1]",
                    "child",
                    "developer",
                    f"{d}13:16:12.584+00:00",
                    f"{d}13:23:09.500+00:00",
                    416.9,
                    0,
                    story="S-1",
                ),
                "child-S-2-1": container(
                    "developer[S-2]",
                    "child",
                    "developer",
                    f"{d}13:23:10.805+00:00",
                    f"{d}13:24:00.000+00:00",
                    49.2,
                    1,
                    story="S-2",
                ),
                "child-S-2-2": container(
                    "developer[S-2]",
                    "child",
                    "developer",
                    f"{d}13:24:01.000+00:00",
                    f"{d}13:26:50.000+00:00",
                    169.0,
                    0,
                    story="S-2",
                    attempt=2,
                ),
                "role-integration-1": container(
                    "developer[integration]",
                    "role",
                    "developer",
                    f"{d}13:26:52.447+00:00",
                    None,
                    None,
                    None,
                ),
                "ghost": container("ghost", "role", "developer", None, None, None, None),
            },
            "artifacts": {
                "prompt.md": {"mtime": f"{d}13:06:19.651089+00:00"},
                "requirements.json": {"mtime": f"{d}13:11:49.700737+00:00"},
                "design.json": {"mtime": f"{d}13:16:11.272664+00:00"},
                "tasks.json": {"mtime": f"{d}13:26:51.149878+00:00"},
                "status.md": {"mtime": f"{d}13:39:28.541697+00:00"},
                "DESIGN_BACKLOG.md": {"mtime": f"{d}13:26:51.000000+00:00"},
                "HALT.md": None,
            },
            "shared": {
                "requirements/R1.md": f"{d}13:11:49.000000+00:00",
                "design/overview.md": f"{d}13:16:10.000000+00:00",
                "notes/S-1.md": f"{d}13:23:09.000000+00:00",
                "integration/status.md": f"{d}13:38:15.580000+00:00",
                "baseline_tests.md": f"{d}13:14:49.770000+00:00",
            },
            "surefire": {
                "pre_gate": {
                    "modules": 37,
                    "reports": 77,
                    "first": f"{d}13:28:00.700000+00:00",
                    "last": f"{d}13:32:31.630000+00:00",
                },
                "gate": {
                    "modules": 1,
                    "reports": 4,
                    "first": f"{d}13:39:35.000000+00:00",
                    "last": f"{d}13:39:40.000000+00:00",
                },
            },
        },
        "activity": [],
    }


def _agent_facts() -> dict[str, Any]:
    d = "2026-10-02T"
    timeline = [
        {
            "ts": f"{d}13:06:17.671Z",
            "id": "t1",
            "tool": "Bash",
            "head": "ls && cat pom.xml | head -80; git diff",
            "result_ts": f"{d}13:06:20.100Z",
            "is_error": False,
        },
        {
            "ts": f"{d}13:06:18.900Z",
            "id": "t2",
            "tool": "Bash",
            "head": "find . -name '*.java'",
            "result_ts": f"{d}13:06:19.000Z",
            "is_error": False,
        },
        {
            "ts": f"{d}13:06:25.000Z",
            "id": "t3",
            "tool": "Read",
            "head": "/workspace/ts-contacts-service/pom.xml",
            "result_ts": None,
            "is_error": None,
        },
        {
            "ts": f"{d}13:06:30.000Z",
            "id": "t4",
            "tool": "Edit",
            "head": "ContactsServiceImpl.java",
            "result_ts": f"{d}13:06:31.200Z",
            "is_error": True,
        },
        {
            "ts": f"{d}13:06:40.000Z",
            "id": "t5",
            "tool": "Bash",
            "head": "mvn -o -pl ts-contacts-service test",
            "result_ts": f"{d}13:07:04.000Z",
            "is_error": False,
        },
        {
            "ts": f"{d}13:06:41.000Z",
            "id": "t6",
            "tool": "Bash",
            "head": "git status --short",
            "result_ts": f"{d}13:06:41.500Z",
            "is_error": False,
        },
        {
            "ts": None,
            "id": "t7",
            "tool": "Bash",
            "head": "no timestamp",
            "result_ts": None,
            "is_error": None,
        },
    ]
    return {
        "run": {"id": "smoketest-demo-02102026T1305", "task": "demo"},
        "meta": None,
        "arms": {
            "a": {
                "status": "ok",
                "turns": 22,
                "tool_calls": 21,
                "stream": {
                    "file": "stream-a-1.jsonl",
                    "first_ts": f"{d}13:06:16.039Z",
                    "last_ts": f"{d}13:08:00.701Z",
                    "tool_uses": 6,
                    "timeline": timeline,
                    "result": {
                        "ts": f"{d}13:08:00.701Z",
                        "subtype": "success",
                        "num_turns": 22,
                        "is_error": False,
                    },
                },
            },
            "b": {"status": "ok", "stream": None},
        },
        "x": None,
        "activity": [],
    }


def test_arm_gantts_come_from_containers_and_streams() -> None:
    block = flow_gantt.render(flow_gantt.arm_x_gantt(_x_facts()))
    sections = _assert_mechanics(block)
    titles = [title for title, _ in sections]
    assert titles == [
        "Roles",
        "Business research",
        "Shared pages",  # its earliest page (R1.md, 13:11:49) precedes the Architect's research
        "Architect research",
        "Children",
        "Integration pass",
    ]
    by_title = dict(sections)
    roles = by_title["Roles"]
    labels = [row["label"] for row in roles]
    assert labels[0].startswith("prompt.md") and roles[0]["tags"] == ("milestone",)
    preflight = next(row for row in roles if row["label"].startswith("developer[test_preflight]"))
    assert preflight["start"] == "2026-10-02 13:06:20" and preflight["secs"] == 509
    assert preflight["tags"] == ("done",)
    business = next(row for row in roles if row["label"].startswith("business"))
    assert business["secs"] == 327 and business["tags"] == ("done",)
    requirements = next(row for row in roles if row["label"].startswith("requirements.json"))
    assert requirements["tags"] == ("milestone",) and requirements["start"] == "2026-10-02 13:11:49"
    integration = next(row for row in roles if row["label"].startswith("developer[integration]"))
    assert integration["label"].endswith("(open)") and integration["tags"] == ("active",)
    # an open container is drawn to the chart's end, status.md
    assert integration["secs"] == round(
        (
            _utc("2026-10-02T13:39:28.541697+00:00") - _utc("2026-10-02T13:26:52.447+00:00")
        ).total_seconds()
    )
    assert labels[-1].startswith("status.md")
    assert not any("ghost" in label for label in labels)  # no launch time: not drawn, but counted

    research = by_title["Business research"]
    assert [row["label"][: len("business[research-2.1]")] for row in research] == [
        "business[research-1.1]",
        "business[research-2.1]",
    ]
    assert research[1]["secs"] == 137 and research[1]["tags"] == ("done",)
    assert by_title["Architect research"][0]["label"].startswith("architect_design[research-1.1]")

    children = by_title["Children"]
    assert [row["label"] for row in children] == [
        "developer[S-1]",
        "developer[S-2] exit 1",
        "developer[S-2] attempt 2",
    ]
    assert children[0]["tags"] == ("done",) and children[0]["secs"] == 417
    assert children[1]["tags"] == ("crit",) and children[2]["tags"] == ("done",)

    pass_rows = by_title["Integration pass"]
    assert len(pass_rows) == 1
    assert (
        pass_rows[0]["label"].startswith("surefire reports")
        and "77 reports" in pass_rows[0]["label"]
    )
    assert "37 modules" in pass_rows[0]["label"]
    assert pass_rows[0]["start"] == "2026-10-02 13:28:00" and pass_rows[0]["secs"] == 271

    pages = by_title["Shared pages"]
    assert all(row["tags"] == ("milestone",) for row in pages)
    page_labels = [row["label"] for row in pages]
    assert page_labels[0].startswith("shared/requirements/R1.md") and "business" in page_labels[0]
    assert any(
        label.startswith("shared/baseline_tests.md") and "test_preflight" in label
        for label in page_labels
    )
    assert any(
        label.startswith("shared/design/overview.md") and "architect" in label
        for label in page_labels
    )
    assert any(label.startswith("shared/notes/S-1.md") and "S-1" in label for label in page_labels)
    assert any(
        label.startswith("shared/integration/status.md") and "integration" in label
        for label in page_labels
    )
    times = block.split("\nTimes: ")[1]
    assert "containers.jsonl" in times and "surefire-reports.pre-gate" in times
    assert "1 container" in times and "ghost" in times  # the one without a launch row is named

    # arm A from its stream
    block_a = flow_gantt.render(flow_gantt.arm_agent_gantt(_agent_facts(), "a"))
    sections = _assert_mechanics(block_a)
    assert [title for title, _ in sections] == ["Session", "Activity", "Result"]
    by_title = dict(sections)
    session = by_title["Session"][0]
    assert session["label"].startswith("arm A session") and session["tags"] == ("done",)
    assert session["start"] == "2026-10-02 13:06:16" and session["secs"] == 105  # 16.039 → 00.701
    assert "22 turns" in session["label"] and "6 tool calls" in session["label"]
    activity = by_title["Activity"]
    assert [row["label"].split(" - ")[0] for row in activity] == [
        "Bash ×2",
        "Read",
        "Edit",
        "Bash ×2",
    ]
    merged = activity[0]
    assert merged["start"] == "2026-10-02 13:06:17" and merged["secs"] == 2  # 17.671 → 20.100
    assert "ls && cat pom.xml | head -80, git diff" in merged["label"]  # the first head, `;` → `,`
    assert activity[1]["secs"] == 1 and activity[1]["tags"] == ()  # no result: 1 s
    assert activity[2]["tags"] == ("crit",) and activity[2]["secs"] == 1  # 1.2 s, is_error
    assert activity[3]["secs"] == 24  # 40.000 → 64.000, the longer of the two merged results
    result = by_title["Result"][0]
    assert result["tags"] == ("milestone",) and result["start"] == "2026-10-02 13:08:00"
    assert "success" in result["label"]
    times = block_a.split("\nTimes: ")[1]
    assert "stream-a-1.jsonl" in times and "1 tool call" in times  # the untimestamped call is named
    assert "`result`" in times

    # arm B has no stream: the block still renders, says so, and holds no rows
    block_b = flow_gantt.render(flow_gantt.arm_agent_gantt(_agent_facts(), "b"))
    assert block_b.startswith("```mermaid\n") and flow_gantt.lint_block(block_b) == []
    assert _rows(block_b) == []
    assert "%% no timestamped source" in block_b
    assert "no stream-b-1.jsonl" in block_b.split("\nTimes: ")[1]


def test_arm_x_gantt_draws_session_bars_from_launches_sourced_containers() -> None:
    """On an AgentCore run `x.containers` is folded from `launches.jsonl` (each entry `source:
    "launches.jsonl"` with `session_id` / `runtime_arn`); the gantt draws the same bars and its
    Times paragraph names the source actually read, not `containers.jsonl`."""
    facts = _x_facts()
    for short, entry in facts["x"]["containers"].items():
        entry["source"] = "launches.jsonl"
        entry["session_id"] = f"sess-{short}"
        entry["runtime_arn"] = "arn:aws:bedrock-agentcore:eu-west-1:1:runtime/aa"
    block = flow_gantt.render(flow_gantt.arm_x_gantt(facts))
    sections = _assert_mechanics(block)
    by_title = dict(sections)
    assert [row["label"] for row in by_title["Children"]] == [
        "developer[S-1]",
        "developer[S-2] exit 1",
        "developer[S-2] attempt 2",
    ]
    assert any(row["label"].startswith("business") for row in by_title["Roles"])
    assert len(by_title["Business research"]) == 2
    # the docker fixture draws the same rows from the same timestamps
    assert _rows(block) == _rows(flow_gantt.render(flow_gantt.arm_x_gantt(_x_facts())))
    times = block.split("\nTimes: ")[1]
    assert "aa-runs/demo-x-1/launches.jsonl" in times
    assert "containers.jsonl" not in times
    assert "%% no" not in block


def test_arm_x_gantt_without_any_container_record_falls_back() -> None:
    """A run with neither `containers.jsonl` nor `launches.jsonl` renders the artifact and page
    milestones only, lints clean and says so in a source-neutral sentence."""
    facts = _x_facts()
    facts["x"]["containers"] = None
    block = flow_gantt.render(flow_gantt.arm_x_gantt(facts))
    assert flow_gantt.lint_block(block) == []
    rows = _rows(block)
    assert rows and all(
        row["tags"] == ("milestone",) or row["label"].startswith("surefire reports") for row in rows
    )  # artifact / page milestones and the gate's surefire span only
    assert not any(row["label"].startswith(("developer[", "business", "architect")) for row in rows)
    times = block.split("\nTimes: ")[1]
    assert "No container record (containers.jsonl / launches.jsonl) was read" in times
    assert "%% no container record" in block
    # the harness gantt's record fallback for arm X is source-neutral too
    harness_facts = {
        "run": facts["run"],
        "meta": {"started_at": "2026-10-02T13:05:00+00:00"},
        "arms": {"x": {"finished_at": "2026-10-02T13:45:00+00:00"}},
        "x": facts["x"],
    }
    harness = flow_gantt.render(flow_gantt.harness_gantt(harness_facts, events=[]))
    assert flow_gantt.lint_block(harness) == []
    assert "containers.jsonl" not in harness.split("\nTimes: ")[1].replace(
        "containers.jsonl / launches.jsonl", ""
    )


# --- splice -------------------------------------------------------------------------------------


FLOW_TEXT = (
    "# FLOW — demo\n"
    "\n"
    "| arm | status |\n"
    "|---|---|\n"
    "\n"
    "## Timeline\n"
    "\n"
    "Some prose: with a colon.  \n"
    "\n"
    "## Gantt - Harness\n"
    "\n"
    "```mermaid\n"
    "gantt\n"
    "    old harness :2026-10-02 13:00:00, 1s\n"
    "```\n"
    "\n"
    "old legend\n"
    "\n"
    "## Gantt — arm X\n"
    "\n"
    "old x body\n"
    "\n"
    "## Research dispatches\n"
    "\n"
    "| Dispatch |\n"
    "\n"
    "## Sources\n"
    "\n"
    "- trials.jsonl\n"
)


def test_splice_replaces_one_section_and_leaves_the_rest_byte_identical() -> None:
    body = "```mermaid\ngantt\n    new :2026-10-02 13:00:00, 1s\n```\n\nnew legend\n\nTimes: new.\n"
    out = flow_gantt.splice(FLOW_TEXT, "## Gantt - Harness", body)
    head, _, _ = FLOW_TEXT.partition("## Gantt - Harness\n")
    tail = FLOW_TEXT[FLOW_TEXT.index("\n## Gantt — arm X") :]
    assert out.startswith(
        head
        + "## Gantt - Harness\n\n```mermaid\ngantt\n    new :2026-10-02 13:00:00, 1s\n```\n\nnew legend\n\nTimes: new.\n"
    )
    assert out.endswith(tail)
    assert out == head + "## Gantt - Harness\n\n" + body.strip("\n") + "\n" + tail
    assert "old harness" not in out and "old x body" in out
    # idempotent, and the other gantt section is replaced independently
    assert flow_gantt.splice(out, "## Gantt - Harness", body) == out
    both = flow_gantt.splice(out, "## Gantt — arm X", "x body\n")
    assert "old x body" not in both and "x body\n\n## Research dispatches" in both
    assert both.endswith(FLOW_TEXT[FLOW_TEXT.index("\n## Research dispatches") :])
    # a missing section lands before `## Research dispatches` …
    added = flow_gantt.splice(both, "## Gantt — arm A", "a body")
    marker = "x body\n\n## Gantt — arm A\n\na body\n\n## Research dispatches\n"
    assert marker in added
    assert added.endswith(FLOW_TEXT[FLOW_TEXT.index("\n## Research dispatches") :])
    # … and at the end when there is none; the section at EOF is replaced to the end
    no_anchor = "# FLOW\n\n## Sources\n\n- a\n"
    appended = flow_gantt.splice(no_anchor, "## Gantt — arm B", "b body")
    assert appended == "# FLOW\n\n## Sources\n\n- a\n\n## Gantt — arm B\n\nb body\n"
    assert (
        flow_gantt.splice(appended, "## Gantt — arm B", "b2")
        == "# FLOW\n\n## Sources\n\n- a\n\n## Gantt — arm B\n\nb2\n"
    )
    no_newline = "# FLOW\n\n## Gantt — arm B\n\nb body"
    assert (
        flow_gantt.splice(no_newline, "## Gantt — arm B", "b3")
        == "# FLOW\n\n## Gantt — arm B\n\nb3\n"
    )
    # the heading must match the whole line: a longer heading is not the section
    assert "## Gantt - Harness extra" not in out
    other = flow_gantt.splice("## Gantt - Harness extra\n\nkeep\n", "## Gantt - Harness", "new")
    assert other == "## Gantt - Harness extra\n\nkeep\n\n## Gantt - Harness\n\nnew\n"


# --- the CLI ------------------------------------------------------------------------------------


def test_the_cli_prints_blocks_and_splices_into_a_flow_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_dir = synthetic_run(tmp_path)
    assert flow_gantt.main([str(run_dir), "--only", "harness"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("## Gantt - Harness\n\n```mermaid\n")
    _assert_mechanics(out.split("## Gantt - Harness\n\n", 1)[1])
    assert "credentials" in out and "arm A" in out

    assert flow_gantt.main([str(run_dir)]) == 0
    out = capsys.readouterr().out
    for heading in flow_gantt.HEADINGS.values():
        assert f"{heading}\n\n```mermaid\n" in out
    assert out.count("```mermaid") == 4

    flow = tmp_path / "FLOW-02102026_1305.md"
    flow.write_text(FLOW_TEXT, encoding="utf-8")
    assert flow_gantt.main([str(run_dir), "--into", str(flow)]) == 0
    text = flow.read_text(encoding="utf-8")
    assert text.startswith(FLOW_TEXT.split("## Gantt - Harness")[0])
    assert text.endswith(FLOW_TEXT[FLOW_TEXT.index("\n## Research dispatches") :])
    assert "old harness" not in text and "old x body" not in text
    assert text.count("```mermaid") == 4
    assert (
        text.index("## Gantt — arm X")
        < text.index("## Gantt — arm A")
        < text.index("## Gantt — arm B")
        < text.index("## Research dispatches")
    )
    # the four blocks in the file pass the checks
    for heading in flow_gantt.HEADINGS.values():
        section = text.split(heading + "\n\n", 1)[1].split("\n## ", 1)[0]
        _assert_mechanics(section)
    # idempotent
    assert flow_gantt.main([str(run_dir), "--into", str(flow)]) == 0
    assert flow.read_text(encoding="utf-8") == text
    # a lenient heading match keeps the file's own spelling
    variant = FLOW_TEXT.replace("## Gantt - Harness", "## Gantt — Harness")
    flow.write_text(variant, encoding="utf-8")
    assert flow_gantt.main([str(run_dir), "--only", "harness", "--into", str(flow)]) == 0
    text = flow.read_text(encoding="utf-8")
    assert text.count("## Gantt — Harness") == 1 and "## Gantt - Harness" not in text

    assert flow_gantt.main([str(tmp_path / "missing")]) == 2
    assert flow_gantt.main([str(run_dir), "--into", str(tmp_path / "nope.md")]) == 2
    assert "flow_gantt:" in capsys.readouterr().err


# --- the recorded run ---------------------------------------------------------------------------


def test_renders_a_recorded_run(capsys: pytest.CaptureFixture[str]) -> None:
    run = pinned_run(PINNED)
    facts = flow_facts.collect(run.path)
    events = read_events(run.path)
    harness = flow_gantt.render(flow_gantt.harness_gantt(facts, events))
    x = flow_gantt.render(flow_gantt.arm_x_gantt(facts))
    a = flow_gantt.render(flow_gantt.arm_agent_gantt(facts, "a"))
    b = flow_gantt.render(flow_gantt.arm_agent_gantt(facts, "b"))
    for block in (harness, x, a, b):
        _assert_mechanics(block)
    longest = max(len(line) for block in (harness, x, a, b) for line in _task_lines(block))
    assert longest <= flow_gantt.TASK_LINE_MAX
    assert all(
        _colon_column(line) <= flow_gantt.TASK_COLON_MAX
        for block in (harness, x, a, b)
        for line in _task_lines(block)
    )

    titles = [title for title, _ in _sections(harness)]
    assert {"Arm A", "Arm B", "Arm X"} <= set(
        titles
    )  # T1305 has no activity log: the fallback draws them

    x_sections = dict(_sections(x))
    assert {"Roles", "Business research", "Children", "Integration pass", "Shared pages"} <= set(
        x_sections
    )
    child_labels = [row["label"] for row in x_sections["Children"]]
    assert child_labels == ["developer[S-1]", "developer[S-2]"]
    role_labels = [row["label"] for row in x_sections["Roles"]]
    assert any(label.startswith("developer[integration]") for label in role_labels)
    assert any(label.startswith("status.md") for label in role_labels)
    assert len(x_sections["Business research"]) == 6
    assert "77 reports" in x_sections["Integration pass"][0]["label"]
    assert sum(len(rows) for rows in x_sections.values()) >= 12 + 5 + 19 + 1

    for block, arm in ((a, "a"), (b, "b")):
        sections = dict(_sections(block))
        assert sections["Session"][0]["label"].startswith(f"arm {arm.upper()} session")
        assert sections["Session"][0]["tags"] == ("done",)
        assert sections["Result"][0]["tags"] == ("milestone",)
        assert len(sections["Activity"]) >= 5

    assert flow_gantt.main([str(run.path), "--only", "harness"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("## Gantt - Harness\n\n```mermaid\n")
