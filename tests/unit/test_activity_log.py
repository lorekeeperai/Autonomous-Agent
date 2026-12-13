"""The harness activity log: the event contract, the reader, the span pairing and the `mark` CLI.

`autonomous_agent/harness/activity_log.py` is the data contract behind the harness gantt: the runbook's steps and
the harness itself append one JSON line per event to `<run-dir>/harness-activity.jsonl`, and the
renderer reads them back as
spans. Every test here builds its run directory under `tmp_path`; nothing reads the runs directory.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from autonomous_agent import processes
from autonomous_agent.harness import activity_log
from autonomous_agent.harness.activity_log import Event, Span, append, read_events, read_log, spans

ISO_UTC_MICROSECONDS = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}\+00:00$")


def test_append_writes_one_json_line_per_event_and_creates_the_directory(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "smoketest-contacts-limit-v2-02102026T1440"
    assert not run_dir.exists()

    first = append(run_dir, "agent", "cleanup", "start", note="section 1.0")
    second = append(run_dir, "harness", "preflight.credentials", "end", data={"verdict": "ok"})
    third = append(run_dir, "agent", "launch", "mark")

    path = run_dir / "harness-activity.jsonl"
    assert path.is_file(), "append creates the run directory and the log file"
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3, "one line per event"
    rows = [json.loads(line) for line in lines]

    assert rows[0] == {
        "ts": first.ts,
        "actor": "agent",
        "step": "cleanup",
        "phase": "start",
        "note": "section 1.0",
        "data": None,
    }
    assert rows[1]["actor"] == "harness"
    assert rows[1]["step"] == "preflight.credentials"
    assert rows[1]["phase"] == "end"
    assert rows[1]["note"] is None
    assert rows[1]["data"] == {"verdict": "ok"}
    assert rows[2]["phase"] == "mark"

    for event in (first, second, third):
        assert isinstance(event, Event)
        assert ISO_UTC_MICROSECONDS.match(event.ts), event.ts
        parsed = datetime.fromisoformat(event.ts)
        assert parsed.tzinfo is not None and parsed.utcoffset() == UTC.utcoffset(None)
    assert first.ts <= second.ts <= third.ts, "timestamps are monotonic in append order"

    with pytest.raises(ValueError):
        append(run_dir, "operator", "cleanup", "start")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        append(run_dir, "agent", "cleanup", "begin")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        append(run_dir, "agent", "", "start")
    assert len(path.read_text(encoding="utf-8").splitlines()) == 3, "a refused event writes nothing"


def test_read_events_round_trips_and_skips_a_malformed_line(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    assert read_events(run_dir) == [], "a missing file reads as no events"
    assert read_log(run_dir).malformed == 0

    written = [
        append(run_dir, "agent", "cleanup", "start"),
        append(run_dir, "agent", "cleanup", "end", note="done", data={"files": "3"}),
        append(run_dir, "harness", "harness_exit", "mark", data={"verdict": "PASS", "exit": "0"}),
    ]
    path = run_dir / "harness-activity.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        handle.write("{not json\n")
        handle.write("\n")
        handle.write('["a", "list", "is", "not", "an", "event"]\n')
        handle.write(
            json.dumps({"ts": "2026-10-02T14:40:00.000000+00:00", "actor": "agent"}) + "\n"
        )

    events = read_events(run_dir)
    assert events == written, "every well-formed line round-trips as the Event that wrote it"

    log = read_log(run_dir)
    assert log.events == written
    assert log.malformed == 3, "the broken JSON, the list and the row missing fields are counted"
    assert log.path == path


def _event(ts: str, step: str, phase: str, actor: str = "agent") -> Event:
    return Event(ts=ts, actor=actor, step=step, phase=phase, note=None, data=None)  # type: ignore[arg-type]


def test_spans_pair_start_and_end_and_keep_instants(tmp_path: Path) -> None:
    events = [
        _event("2026-10-02T14:00:00.000000+00:00", "cleanup", "start"),
        _event("2026-10-02T14:00:01.000000+00:00", "cleanup.leftovers", "start"),
        _event("2026-10-02T14:00:03.500000+00:00", "cleanup.leftovers", "end"),
        _event("2026-10-02T14:00:04.000000+00:00", "credentials", "mark"),
        _event("2026-10-02T14:00:05.000000+00:00", "cleanup", "end"),
        _event("2026-10-02T14:00:06.000000+00:00", "archive", "end"),
        _event("2026-10-02T14:00:07.000000+00:00", "suite", "start"),
        _event("2026-10-02T14:00:08.000000+00:00", "arm.a", "start", actor="harness"),
    ]

    result = spans(events)
    assert all(isinstance(span, Span) for span in result)
    by_step = {(span.actor, span.step): span for span in result}
    assert len(result) == len(by_step) == 6

    cleanup = by_step[("agent", "cleanup")]
    assert (cleanup.start, cleanup.end, cleanup.kind) == (
        "2026-10-02T14:00:00.000000+00:00",
        "2026-10-02T14:00:05.000000+00:00",
        "span",
    )
    assert cleanup.seconds == 5.0

    leftovers = by_step[("agent", "cleanup.leftovers")]
    assert leftovers.kind == "span" and leftovers.seconds == 2.5

    credentials = by_step[("agent", "credentials")]
    assert credentials.kind == "instant"
    assert credentials.start == credentials.end == "2026-10-02T14:00:04.000000+00:00"
    assert credentials.seconds == 0.0

    archive = by_step[("agent", "archive")]
    assert archive.kind == "instant", "a lone end is an instant"
    assert archive.start == archive.end == "2026-10-02T14:00:06.000000+00:00"

    suite = by_step[("agent", "suite")]
    assert suite.kind == "open" and suite.end is None and suite.seconds is None

    arm_a = by_step[("harness", "arm.a")]
    assert arm_a.kind == "open", "a start never ended is open"

    starts = [span.start for span in result]
    assert starts == sorted(starts), "spans come out in start order"

    assert spans([]) == []

    # Paired through the file as well: the reader and the pairing agree with what append wrote.
    run_dir = tmp_path / "run"
    append(run_dir, "agent", "dry_run", "start")
    append(run_dir, "agent", "dry_run", "end", note="exit 4")
    (only,) = spans(read_events(run_dir))
    assert only.kind == "span" and only.step == "dry_run" and only.note == "exit 4"


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return processes.run(
        [sys.executable, "-m", "autonomous_agent.harness.activity_log", *args],
        capture_output=True,
        text=True,
        check=False,
        cwd=Path(activity_log.__file__).resolve().parent.parent,
    )


def test_the_mark_cli_appends_with_run_dir_or_runs_root_and_run_id(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "smoketest-contacts-limit-v2-02102026T1440"

    # Form 1: an explicit run directory that does not exist yet.
    completed = _run_cli(str(run_dir), "mark", "cleanup", "start", "--note", "section 1.0")
    assert completed.returncode == 0, completed.stderr
    events = read_events(run_dir)
    assert [(e.actor, e.step, e.phase, e.note, e.data) for e in events] == [
        ("agent", "cleanup", "start", "section 1.0", None)
    ]

    # Form 2: --runs-root + --run-id resolves to the same directory and appends to the same file.
    completed = _run_cli(
        "--runs-root",
        str(tmp_path / "runs"),
        "--run-id",
        "smoketest-contacts-limit-v2-02102026T1440",
        "mark",
        "cleanup",
        "end",
        "--data",
        "files=3",
        "--data",
        "exit=0",
    )
    assert completed.returncode == 0, completed.stderr
    events = read_events(run_dir)
    assert len(events) == 2
    assert events[1].step == "cleanup" and events[1].phase == "end"
    assert events[1].data == {"files": "3", "exit": "0"}, "--data values stay strings"
    assert events[1].note is None

    # The harness's actor is selectable; the default is the runbook's agent.
    completed = _run_cli(str(run_dir), "mark", "harness_exit", "mark", "--actor", "harness")
    assert completed.returncode == 0, completed.stderr
    assert read_events(run_dir)[-1].actor == "harness"

    (only,) = [span for span in spans(read_events(run_dir)) if span.step == "cleanup"]
    assert only.kind == "span" and only.data == {"files": "3", "exit": "0"}

    # Refusals exit non-zero and write nothing.
    before = len(read_events(run_dir))
    bad_phase = _run_cli(str(run_dir), "mark", "cleanup", "begin")
    assert bad_phase.returncode != 0 and "begin" in bad_phase.stderr
    bad_data = _run_cli(str(run_dir), "mark", "cleanup", "mark", "--data", "novalue")
    assert bad_data.returncode != 0 and "novalue" in bad_data.stderr
    no_target = _run_cli("mark", "cleanup", "start")
    assert no_target.returncode != 0 and "run-dir" in no_target.stderr
    half_target = _run_cli("--runs-root", str(tmp_path), "mark", "cleanup", "start")
    assert half_target.returncode != 0 and "run-id" in half_target.stderr
    assert len(read_events(run_dir)) == before

    # The programmatic main mirrors the subprocess, and the stdout line is the event written.
    exit_code = activity_log.main([str(run_dir), "mark", "archive", "start"])
    assert exit_code == 0
    assert read_events(run_dir)[-1].step == "archive"


def test_append_takes_an_explicit_ts_for_a_step_recorded_before_the_run_dir_existed(
    tmp_path: Path,
) -> None:
    """The harness's Lorekeeper health check runs before `run_dir` exists, so the harness
    captures the instants and appends them afterwards with `ts=`. The keyword is optional (default:
    now), the value is canonicalised to the log's UTC-microseconds form, and a naive or unparsable
    `ts` is refused before anything is written."""
    run_dir = tmp_path / "run"

    explicit = append(
        run_dir, "harness", "preflight.lorekeeper", "start", ts="2026-10-02T14:00:00.250000+00:00"
    )
    assert explicit.ts == "2026-10-02T14:00:00.250000+00:00"

    zulu = append(run_dir, "harness", "preflight.lorekeeper", "end", ts="2026-10-02T14:00:01Z")
    assert zulu.ts == "2026-10-02T14:00:01.000000+00:00", "canonicalised: offset form, microseconds"

    offset = append(run_dir, "harness", "preflight.imds", "start", ts="2026-10-02T16:00:02+02:00")
    assert offset.ts == "2026-10-02T14:00:02.000000+00:00", "a non-UTC offset is converted to UTC"

    before = datetime.now(UTC)
    default = append(run_dir, "harness", "preflight.imds", "end")
    assert ISO_UTC_MICROSECONDS.match(default.ts), default.ts
    assert before <= default.when, "ts=None is now, as before"

    written = (run_dir / "harness-activity.jsonl").read_text(encoding="utf-8")
    rows = [json.loads(line) for line in written.splitlines()]
    assert [row["ts"] for row in rows] == [explicit.ts, zulu.ts, offset.ts, default.ts]
    health, imds = (s for s in spans(read_events(run_dir)) if s.kind == "span")
    assert (health.step, health.seconds) == ("preflight.lorekeeper", 0.75)
    assert imds.step == "preflight.imds"

    with pytest.raises(ValueError):
        append(run_dir, "harness", "preflight.credentials", "start", ts="2026-10-02T14:00:00")
    with pytest.raises(ValueError):
        append(run_dir, "harness", "preflight.credentials", "start", ts="yesterday")
    assert len(read_events(run_dir)) == 4, "a refused ts writes nothing"
