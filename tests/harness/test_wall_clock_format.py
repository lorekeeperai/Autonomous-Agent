"""Wall-clock format: a measured duration above 120 s renders as `mm:ss (N s)`.

One helper, `durations.wall_clock_text`,
serves every site that prints a measured duration - both reports, the arm-scheduling cell and the
smoke test's stderr verdict line - so the shape cannot drift between them. Caps, timeouts, ratios,
CVs and every figure on disk are untouched: a re-render of a recorded run formats the recorded
number.

Minutes fold into hours from 3,600 s: `H:MM:SS (N s)` with no leading
zero on the hours (`23698.7 -> "6:34:59 (23,699 s)"`). Every consumer inherits the fold because
there is one helper.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.abx_harness import Gate, Trial
from autonomous_agent.harness.abx_orchestrator import (
    SCHEDULING_CONCURRENT,
    Journal,
    scheduling_cell,
)
from autonomous_agent.harness.accounting import Metrics, Usage
from autonomous_agent.harness.durations import (
    WALL_CLOCK_HOURS_FROM_S,
    WALL_CLOCK_MMSS_ABOVE_S,
    wall_clock_text,
)
from tests.harness.launch_support import SAMPLE_CORPUS, SAMPLE_TASK

TASK = SAMPLE_TASK
CORPUS = SAMPLE_CORPUS

#: The rule as a table: whole seconds up to and including 120 s, `mm:ss (N s)` above it to
#: 3,599 s, `H:MM:SS (N s)` from 3,600 s with no leading zero on the hours, `None` blank. `119.6`
#: rounds to `120 s` because the threshold is on the measured value, not on the rounded one, and
#: `120.4` is above 120 so it takes the long form; the same rule at the hour boundary makes `3599.4`
#: `59:59 (3,599 s)` and `3599.6` `1:00:00 (3,600 s)`.
SHAPES: tuple[tuple[float | None, str], ...] = (
    (None, "—"),
    (0, "0 s"),
    (100, "100 s"),
    (119.6, "120 s"),
    (120, "120 s"),
    (120.4, "02:00 (120 s)"),
    (121, "02:01 (121 s)"),
    (447.5, "07:28 (448 s)"),
    (1733.4, "28:53 (1,733 s)"),
    (3599.4, "59:59 (3,599 s)"),  # the boundary is on the measured value
    (3599.6, "1:00:00 (3,600 s)"),  # ... and the digits on the rounded one
    (3600, "1:00:00 (3,600 s)"),
    (5690, "1:34:50 (5,690 s)"),
    (23698.7, "6:34:59 (23,699 s)"),
)


def _smoke_trial(arm: str, wall: float) -> Trial:
    return Trial(
        task_id=TASK.id,
        arm=arm,
        trial=1,
        status="ok",
        metrics=Metrics(
            wall_clock_s=wall, usage=Usage(input_tokens=1_000_000, output_tokens=20_000)
        ),
    )


def _smoke_report(tmp_path: Path, trials: dict[str, Trial]) -> str:
    return abx_benchmark.render_report(
        task=TASK,
        corpus=CORPUS,
        trials={arm: [trial] for arm, trial in trials.items()},
        gate=Gate(enabled=False),
        model="us.anthropic.claude-fable-5-1",
        layout="mono",
        run_id="smoke",
        run_dir=tmp_path,
        artifacts_dir=tmp_path / "artifacts",
        timeouts={"a": 5400, "b": 5400, "x": 9000},
        deviations=[],
        started_at=0.0,
        arms=tuple(sorted(trials)),
    )


def _row(body: str, label: str) -> str:
    rows = [ln for ln in body.splitlines() if ln.startswith(f"| {label} |")]
    assert len(rows) == 1, (label, rows)
    return rows[0]


@pytest.mark.parametrize(("seconds", "text"), SHAPES)
def test_wall_clock_text_thresholds_and_shapes(seconds: float | None, text: str) -> None:
    assert wall_clock_text(seconds) == text


def test_hours_fold_without_a_leading_zero() -> None:
    """From 3,600 s the shape is `H:MM:SS (N s)`, hours unpadded."""
    assert WALL_CLOCK_HOURS_FROM_S == 3600
    assert wall_clock_text(23698.7) == "6:34:59 (23,699 s)"
    assert wall_clock_text(5690) == "1:34:50 (5,690 s)"
    assert wall_clock_text(3600) == "1:00:00 (3,600 s)"
    assert wall_clock_text(36000) == "10:00:00 (36,000 s)"
    for seconds, text in SHAPES:
        if isinstance(seconds, (int, float)) and seconds >= WALL_CLOCK_HOURS_FROM_S:
            assert not text.startswith("0"), (seconds, text)
            assert text.count(":") == 2, (seconds, text)


def test_wall_clock_text_never_raises_on_journal_shapes() -> None:
    assert WALL_CLOCK_MMSS_ABOVE_S == 120
    # A string is what a journal can hold where a number should be; the annotation says number,
    # the function still answers - hence the ignore.
    assert wall_clock_text("447") == "—"  # type: ignore[arg-type]
    assert wall_clock_text(-1) == "—", "a negative duration was not measured"
    assert wall_clock_text(None, blank="n/a") == "n/a"


def _assert_both_reports_and_the_cell(tmp_path: Path) -> None:
    body = _smoke_report(tmp_path, {"b": _smoke_trial("b", 100.0), "x": _smoke_trial("x", 1733.4)})
    summary = _row(body, "wall clock")
    assert "**100 s**" in summary and "**28:53 (1,733 s)**" in summary, summary
    assert "| wall-clock s |" not in body, "the per-trial label lost its unit suffix"
    per_trial = _row(body, "wall-clock")
    assert "28:53 (1,733 s)" in per_trial and "100 s" in per_trial, per_trial

    record = {
        "scheduling": SCHEDULING_CONCURRENT,
        "arms": {"a": {}, "b": {}, "x": {}},
        "overlap_s": 1234.4,
    }
    assert scheduling_cell(record) == "concurrent — 3 arms, 20:34 (1,234 s) overlapping"
    assert scheduling_cell({**record, "overlap_s": 12.0}) == "concurrent — 3 arms, 12 s overlapping"


def test_both_reports_and_the_scheduling_cell_use_it(tmp_path: Path) -> None:
    _assert_both_reports_and_the_cell(tmp_path)


def _assert_stderr_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fake(task: object, arm: str, trial: int, *args: object, **kwargs: object) -> Trial:
        return Trial(
            task_id=TASK.id, arm=arm, trial=trial, status="ok", metrics=Metrics(wall_clock_s=1733.4)
        )

    monkeypatch.setattr(abx_benchmark, "run_trial", fake)
    journal = Journal(tmp_path, TASK)
    abx_benchmark._one_trial(
        "x",
        TASK,
        CORPUS,
        tmp_path / "corpus",
        tmp_path,
        Gate(enabled=False),
        None,
        tmp_path / "artifacts",
        estate=None,
        require_sandbox=False,
        timeout_s=1,
        append=journal.append,
    )
    assert "arm x: ok in 28:53 (1,733 s)" in capsys.readouterr().err


def test_the_stderr_verdict_line_uses_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _assert_stderr_line(tmp_path, monkeypatch, capsys)


def test_exit_criteria_wall_clock_format(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Checks the wall-clock format as a whole: shapes, both reports, stderr."""
    for seconds, text in SHAPES:
        assert wall_clock_text(seconds) == text, (seconds, text)
    _assert_both_reports_and_the_cell(tmp_path)
    _assert_stderr_line(tmp_path, monkeypatch, capsys)
