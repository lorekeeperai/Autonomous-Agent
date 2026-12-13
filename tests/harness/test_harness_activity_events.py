"""The harness writes its own events to the activity log.

`abx_benchmark.main` is driven end to end on a `tmp_path` runs root: every pre-spend probe faked
(`_preflight_fakes.stub_pre_spend_probes`, the store probe's verdict a fixture), the Maven baseline
and the trials replaced by stand-ins that spend nothing, and the events read back through
`activity_log.read_events`. Nothing here reads a recorded run or reaches the box.

What the harness records, actor `harness`: `preflight.lorekeeper` (its instants captured before the
run directory exists and appended with `ts=` right after `run_dir.mkdir`), `preflight.imds`,
`preflight.store_probe`, `preflight.credentials` (start/end, the end's `data.verdict` the printed
line's head), `arm.<arm>` start at the `starting` line and end at the status line (`status`,
`wall_clock_s`), `gate.<arm>` start/end (derived in `_one_trial`: the gate runs inside
`abx_harness.run_trial`, after the arm's own clock, so its start is the arm's start plus
`wall_clock_s` and its end the trial's return - the event's `note` says so), `score.<arm>` mark
(`recall`, `gate` summary head) and `harness_exit` mark (`verdict`, `exit`) at the `benchmark:` line.
A dry run writes nothing; an append that fails prints one `activity log:` line and changes nothing
else; `harness.log` gains no other line.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Sequence
from datetime import timedelta
from pathlib import Path

import pytest

from autonomous_agent.harness import activity_log
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.abx_harness import Trial
from autonomous_agent.harness.accounting import Metrics
from autonomous_agent.harness.activity_log import LOG_NAME, Event, read_events, spans
from autonomous_agent.harness.arm_store_probe import StoreProbeVerdict
from autonomous_agent.harness.scoring import Score
from autonomous_agent.harness.task import Task
from tests.harness.launch_support import register_sample_task
from tests.harness.preflight_fakes import stub_pre_spend_probes

RUN_ID = "t"
ARMS: tuple[str, ...] = ("a", "b", "x")
#: The arm's own clock the stand-in trial reports, and how long it really takes: the gate span is
#: derived from `wall_clock_s`, so the stand-in must outlast it for the derivation to be checkable.
WALL_CLOCK_S = 0.2
TRIAL_SLEEP_S = 0.3
ISO_UTC_MICROSECONDS = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}\+00:00$")
STORE_TOOLS = tuple(f"tool_{i}" for i in range(11))


def _fake_run_trial(
    *, wall_clock_s: float = WALL_CLOCK_S, sleep_s: float = TRIAL_SLEEP_S
) -> Callable[..., Trial]:
    """A `run_trial` that spends nothing: an `ok` trial touching every expected service (recall 1.0),
    a gate summary, and the arm's own clock as `wall_clock_s`."""

    def fake(task: Task, arm: str, trial: int, *args: object, **kwargs: object) -> Trial:
        time.sleep(sleep_s)
        score = Score(
            touched=list(task.expect_touched),
            expected=list(task.expect_touched),
            gate_ran=True,
            gate_summary=f"{arm}: 34 tests; 0 failing; 0 regressions - built {task.modules}",
        )
        return Trial(
            task_id=task.id,
            arm=arm,
            trial=trial,
            status="ok",
            metrics=Metrics(wall_clock_s=wall_clock_s),
            score=score,
        )

    return fake


def _drive(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    *extra: str,
    arms: str = "a+b+x",
    maven: bool = False,
) -> int:
    """`abx_benchmark.main` on `arms`, sequential, `--no-sandbox`, the runs root under `root`: the
    six pre-spend seams faked, the store probe answering with eleven tools, the Maven baseline `{}`
    when `maven` (else `--skip-maven`), the task the suite's sample one, and the trials the stand-in
    above."""
    task = register_sample_task(monkeypatch)
    corpus_dir = root / "corpus"
    (corpus_dir / ".git").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(abx_benchmark, "corpus_root", lambda corpus: corpus_dir)
    monkeypatch.setattr(abx_benchmark, "RUNS_DIR", root / "runs")
    monkeypatch.setattr(abx_benchmark, "other_mcp_servers", lambda project=None: {})
    stub_pre_spend_probes(monkeypatch)
    verdict = StoreProbeVerdict(ok=True, identity="profile 'lorekeeper'", tools=STORE_TOOLS)
    monkeypatch.setattr(abx_benchmark, "store_preflight", lambda *a, **k: verdict)
    monkeypatch.setattr(abx_benchmark, "baseline_outcomes", lambda *a, **k: {})
    monkeypatch.setattr(abx_benchmark, "run_trial", _fake_run_trial())
    monkeypatch.delenv("AA_ARM_CACHE_BASELINE", raising=False)
    argv = [
        "--tasks",
        task.id,
        "--corpus",
        task.corpus,
        "--arm",
        arms,
        "--layout",
        "mono",
        "--no-sandbox",
        "--sequential",
        "--run-id",
        RUN_ID,
        "--report",
        str(root / "r.md"),
        *extra,
    ]
    if not maven:
        argv.append("--skip-maven")
    return abx_benchmark.main(argv)


def _harness_events(root: Path) -> list[Event]:
    events = read_events(root / "runs" / RUN_ID)
    assert all(e.actor == "harness" for e in events), "the harness writes as itself"
    assert all(ISO_UTC_MICROSECONDS.match(e.ts) for e in events), "every ts in the log's form"
    return events


def _steps(events: Sequence[Event]) -> list[tuple[str, str]]:
    return [(e.step, e.phase) for e in events]


def _only(events: Sequence[Event], step: str, phase: str) -> Event:
    (event,) = [e for e in events if e.step == step and e.phase == phase]
    return event


def _verdict(events: Sequence[Event], step: str) -> str:
    """The `data.verdict` of `step`'s one `end` event."""
    end = _only(events, step, "end")
    assert end.data is not None, end
    return str(end.data["verdict"])


def test_preflights_write_start_and_end_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The four preflights each write a `start` and an `end`, in the order `_run_task` runs them,
    the `end` carrying the printed line's head (at most 120 chars) as `data.verdict`. The Lorekeeper
    check runs before the run directory exists: its instants are captured then and appended after
    `run_dir.mkdir`, so its pair precedes the IMDS pair in the file and in time. `--skip-maven`
    writes no gate event, and stderr gains no line."""
    code = _drive(tmp_path, monkeypatch)
    err = capsys.readouterr().err
    assert code == abx_benchmark.EXIT_OK, err

    events = _harness_events(tmp_path)
    preflights = [e for e in events if e.step.startswith("preflight.")]
    assert _steps(preflights) == [
        ("preflight.lorekeeper", "start"),
        ("preflight.lorekeeper", "end"),
        ("preflight.imds", "start"),
        ("preflight.imds", "end"),
        ("preflight.store_probe", "start"),
        ("preflight.store_probe", "end"),
        ("preflight.credentials", "start"),
        ("preflight.credentials", "end"),
    ]
    for start, end in zip(preflights[::2], preflights[1::2], strict=True):
        assert start.data is None, start
        assert end.data is not None and set(end.data) == {"verdict"}, end
        verdict = end.data["verdict"]
        assert isinstance(verdict, str) and 0 < len(verdict) <= 120, end
        assert start.ts <= end.ts, (start, end)
    assert _verdict(events, "preflight.lorekeeper").startswith("lorekeeper: ok")
    assert _verdict(events, "preflight.store_probe").startswith(
        "store probe: ok - the in-image Lorekeeper server answered initialize; 11 tools"
    )
    assert _verdict(events, "preflight.imds").startswith("imds: ")

    # Captured before the run directory existed, written after: still first, still in time order.
    lorekeeper_end = _only(events, "preflight.lorekeeper", "end")
    imds_start = _only(events, "preflight.imds", "start")
    assert lorekeeper_end.ts <= imds_start.ts
    assert events[0].step == "preflight.lorekeeper"

    # Paired as spans; nothing left open; the gate was not run, so no gate event.
    by_step = {(s.step, s.kind) for s in spans(events) if s.step.startswith("preflight.")}
    assert by_step == {
        ("preflight.lorekeeper", "span"),
        ("preflight.imds", "span"),
        ("preflight.store_probe", "span"),
        ("preflight.credentials", "span"),
    }
    assert not [e for e in events if e.step.startswith("gate.")], "--skip-maven: no gate ran"

    # The lines the runbook and the tests grep are still there; no new one joined them.
    assert (
        "lorekeeper: ok" in err
        and "store probe: ok" in err
        and f"{abx_benchmark.VERDICT_WORD}: PASS" in err
    )
    assert "activity log" not in err, err


def test_arms_gates_scores_and_exit_write_events_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Per arm: `arm.<arm>` start at the `starting` line, then the gate span, the score mark and the
    arm's end at its status line (`status`, `wall_clock_s`); `harness_exit` last, with the verdict
    and the exit code. The gate span is derived - its start is the arm's start plus `wall_clock_s`,
    its end the trial's return - and the start's note says so."""
    code = _drive(tmp_path, monkeypatch, maven=True)
    err = capsys.readouterr().err
    assert code == abx_benchmark.EXIT_OK, err

    events = _harness_events(tmp_path)
    for arm in ARMS:
        mine = [e for e in events if e.step.endswith(f".{arm}")]
        assert _steps(mine) == [
            (f"arm.{arm}", "start"),
            (f"gate.{arm}", "start"),
            (f"gate.{arm}", "end"),
            (f"score.{arm}", "mark"),
            (f"arm.{arm}", "end"),
        ], arm
        arm_start, gate_start, gate_end, score, arm_end = mine

        assert arm_start.data is None
        assert arm_end.data == {"status": "ok", "wall_clock_s": str(WALL_CLOCK_S)}
        assert arm_start.when < arm_end.when

        assert gate_start.when == arm_start.when + timedelta(
            seconds=WALL_CLOCK_S
        ), "the gate's start is derived from the arm's own clock"
        assert gate_start.note is not None and "wall_clock_s" in gate_start.note
        assert gate_start.when <= gate_end.when <= arm_end.when
        assert gate_end.data is not None and str(gate_end.data["summary"]).startswith(f"{arm}: 34")

        assert score.data is not None and set(score.data) == {"recall", "gate"}
        assert score.data["recall"] == "1.0"
        assert str(score.data["gate"]).startswith(f"{arm}: 34 tests; 0 failing; 0 regressions")
        assert len(str(score.data["gate"])) <= 120

    # Sequential, so the arms follow one another in the file: every event of arm a before arm b's.
    order = [
        e.step.rsplit(".", 1)[-1]
        for e in events
        if "." in e.step and not e.step.startswith("preflight")
        # The gate repository's residue sweep is one `gate.m2_residue` span before the
        # baseline - the harness's, not an arm's.
        and not e.step.startswith("gate.m2_residue")
        # So are the spans of the window before the arms start.
        and e.step not in ("gate.baseline", "cache.baseline", "layout.estate")
    ]
    assert order == sorted(order, key=ARMS.index), order

    exit_event = events[-1]
    assert (exit_event.step, exit_event.phase) == ("harness_exit", "mark")
    assert exit_event.data == {"verdict": "PASS", "exit": "0"}

    paired = {(s.step, s.kind) for s in spans(events)}
    for arm in ARMS:
        assert (f"arm.{arm}", "span") in paired
        assert (f"gate.{arm}", "span") in paired
        assert (f"score.{arm}", "instant") in paired
    assert ("harness_exit", "instant") in paired
    assert not [s for s in spans(events) if s.kind == "open"], "nothing left open"
    assert "activity log" not in err, err


def test_a_dry_run_writes_no_event_and_an_append_failure_does_not_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--dry-run` exits 4 and leaves no activity log in the run directory it creates. When
    `activity_log.append` raises, the run is unchanged - exit 0, the same stderr lines - plus one
    `activity log: <error>` line per failed append; the guard never lets the error out."""
    dry = tmp_path / "dry"
    assert _drive(dry, monkeypatch, "--dry-run") == 4
    assert (dry / "runs" / RUN_ID).is_dir(), "the dry run creates the run directory"
    assert not (dry / "runs" / RUN_ID / LOG_NAME).exists(), "and writes no event"
    assert "activity log" not in capsys.readouterr().err

    clean = tmp_path / "clean"
    assert _drive(clean, monkeypatch) == abx_benchmark.EXIT_OK
    clean_err = capsys.readouterr().err
    assert (clean / "runs" / RUN_ID / LOG_NAME).is_file()

    def failing_append(*args: object, **kwargs: object) -> Event:
        raise OSError("disk full")

    monkeypatch.setattr(activity_log, "append", failing_append)
    broken = tmp_path / "broken"
    assert _drive(broken, monkeypatch) == abx_benchmark.EXIT_OK, "the harness's result is unchanged"
    broken_err = capsys.readouterr().err
    assert not (broken / "runs" / RUN_ID / LOG_NAME).exists()

    fallback = [line for line in broken_err.splitlines() if line.startswith("activity log: ")]
    assert fallback, "a failed append is said once, on stderr"
    assert all(line == "activity log: disk full" for line in fallback), fallback

    # Every other line is the run's own: the same lines as the clean run, once the two roots and
    # the clock-dependent digits are masked.
    def masked(text: str, root: Path) -> list[str]:
        lines = [
            re.sub(r"\d", "0", line.replace(str(root), "<root>"))
            for line in text.splitlines()
            if not line.startswith("activity log: ")
        ]
        return lines

    assert masked(broken_err, broken) == masked(clean_err, clean)
