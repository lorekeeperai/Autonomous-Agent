"""Score: correctness, overreach, timeouts.

Three measurements, proven end to end on one synthetic run with no corpus, no
container and no model call:

* **Correctness** — ``correct_recall`` counts a touched reference service only when the gate compiled
  it and found no regression in it (the per-service verdict ``GateResult.by_service`` records).
* **Overreach** — ``overreach_count`` is journalled beside the list, and every extra service carries
  a note of at most two sentences: what changed, from the diff, and why, from the arm's own account.
* **Timed-out work** — ``Trial.scored`` is the one predicate; an unscored trial keeps its figures,
  which ``summarise`` lists under ``timeouts.partial_work`` and both renderers mark
  ``(unscored: <status>)``, and none of them enters a scored count, mean or ratio.

Plus the documentation check, and a sweep over every recorded journal: a row without a
per-service verdict has no ``correct_recall``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.abx_harness import Gate, Trial, _overreach_notes, summarise
from autonomous_agent.harness.accounting import Metrics, Usage
from autonomous_agent.harness.scoring import OVERREACH_NOTES, overreach_note
from tests.harness.launch_support import SAMPLE_CORPUS, SAMPLE_TASK
from tests.harness.recorded_runs import measure, sweep, sweep_journal_rows

PROJECT = Path(__file__).resolve().parents[2]
TASK = SAMPLE_TASK
EXPECTED = ["ts-common", "ts-user-service", "ts-order-service"]
DIFF = (
    "--- a/ts-common/A.java\n+++ b/ts-common/A.java\n+a\n"
    "--- a/ts-user-service/U.java\n+++ b/ts-user-service/U.java\n+u\n-old\n"
    "--- a/ts-extra/N.java\n+++ b/ts-extra/N.java\n+n1\n+n2\n"
    "--- a/ts-extra/M.java\n+++ b/ts-extra/M.java\n+m\n"
)
RATIONALE = (
    "The confirmations must say how the points moved, so the notifier renders them. Then more."
)


def _trial(arm: str, n: int, status: str, touched: list[str]) -> Trial:
    t = Trial(task_id=TASK.id, arm=arm, trial=n, status=status)
    t.metrics = Metrics(
        wall_clock_s=300.0,
        usage=Usage(input_tokens=1_000_000, output_tokens=20_000),
        tool_calls=40,
        mcp_calls_executed=7,
        implement_code=True if arm == "x" else None,
    )
    t.score.touched = touched
    t.score.expected = list(EXPECTED)
    t.score.gate_ran = True
    t.score.compiled = True
    return t


def _synthetic_run() -> tuple[Trial, Trial]:
    """One `ok` arm-X trial with a per-service verdict and one overreach service; one timed-out arm-B
    trial that had touched two reference services when the clock fired."""
    ok = _trial("x", 1, "ok", ["ts-common", "ts-user-service", "ts-extra"])
    ok.score.detail["gate"] = {
        "ran": True,
        "compiled": True,
        "regressions": ["user.UserTest#balance"],
        "by_service": {
            "ts-common": {"built": "success", "compiled": True, "regressions": []},
            "ts-user-service": {
                "built": "failure",
                "compiled": True,
                "regressions": ["user.UserTest#balance"],
            },
            "ts-order-service": {"built": "success", "compiled": True, "regressions": []},
        },
    }
    ok.score.regressions = ["user.UserTest#balance"]
    notes = _overreach_notes(ok.score, DIFF, lambda service: RATIONALE)
    ok.score.detail[OVERREACH_NOTES] = notes
    killed = _trial("b", 1, "timeout", ["ts-common", "ts-user-service"])
    killed.reason = "exceeded 5400s"
    return ok, killed


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?]) (?=[A-Z0-9`])", text) if s]


def test_exit_criteria_score_correctness_overreach_timeouts(tmp_path: Path) -> None:
    ok, killed = _synthetic_run()

    # Correctness: two of three reference services touched, one of them compiled with a regression.
    assert ok.score.recall == 0.667
    assert ok.score.correct_touched == ["ts-common"]
    assert ok.score.correct_recall == 0.333
    assert ok.score.unverified_touched == ["ts-extra"], "outside the gate's modules: no verdict"
    assert killed.score.correct_recall is None, "no per-service verdict recorded: not a figure"

    # Overreach: the count, and one two-sentence note naming the files and quoting the rationale.
    assert ok.score.overreach == ["ts-extra"] and ok.score.overreach_count == 1
    note = ok.score.detail[OVERREACH_NOTES]["ts-extra"]
    assert len(_sentences(note)) <= 2, note
    assert "2 files changed (+3/−0) in `ts-extra`: ts-extra/N.java, ts-extra/M.java" in note
    assert "not built by the gate (outside the task's modules)" in note
    assert "the arm's account, unverified" in note
    assert "so the notifier renders them." in note and "Then more" not in note
    assert note == overreach_note(
        "ts-extra",
        __import__("autonomous_agent.harness.scoring", fromlist=["x"]).diff_stats_by_service(DIFF)[
            "ts-extra"
        ],
        None,
        RATIONALE,
    )

    # Timed-out work: journalled unscored, listed once under partial_work, in no statistic.
    assert killed.scored is False and killed.as_dict()["scored"] is False
    assert ok.scored is True
    summary = summarise([ok, killed])
    assert summary["b"]["trials"] == 0, "the timed-out arm scored nothing"
    assert "gate_passed" not in summary["b"]
    assert summary["b"]["timeouts"]["partial_work"] == [
        {
            "trial": 1,
            "touched": ["ts-common", "ts-user-service"],
            "recall": 0.667,
            "correct_recall": None,
            "overreach_count": 0,
            "gate_clean": True,
        }
    ]
    assert summary["x"]["trials"] == 1 and summary["x"]["gate_passed"] == "0/1"
    assert summary["x"]["timeouts"]["partial_work"] == []

    # Both renderers mark the unscored cells and carry the note.
    smoke = abx_benchmark.render_report(
        task=TASK,
        corpus=SAMPLE_CORPUS,
        trials={"b": [killed], "x": [ok]},
        gate=Gate(enabled=False),
        model="us.anthropic.claude-opus-5",
        layout="mono",
        run_id="exit-criteria",
        run_dir=tmp_path,
        artifacts_dir=tmp_path / "artifacts",
        timeouts={"b": 5400, "x": 3900},
        deviations=[],
        started_at=0.0,
        arms=("b", "x"),
    )
    row = next(ln for ln in smoke.splitlines() if ln.startswith("| recall vs `expect_touched` |"))
    assert "| 0.667 (unscored: timeout) |" in row and "| 0.667 |" in row, row
    row = next(ln for ln in smoke.splitlines() if ln.startswith("| correct recall |"))
    assert "| not recorded (unscored: timeout) |" in row and "| 0.333 |" in row, row
    row = next(ln for ln in smoke.splitlines() if ln.startswith("| over-reach count |"))
    assert "| 0 (unscored: timeout) |" in row and "| 1 |" in row, row
    row = next(ln for ln in smoke.splitlines() if ln.startswith("| services touched"))
    assert "— partial, `timeout`" in row
    assert f"arm X, `ts-extra` — {note}" in smoke

    # Every row round-trips through the journal with its derived keys dropped and re-derived.
    for t in (ok, killed):
        payload = json.loads(json.dumps(t.as_dict()))
        for key in ("correct_recall", "correct_touched", "unverified_touched", "overreach_count"):
            assert key in payload["score"]
        back = Trial.from_dict(payload)
        assert back.scored is t.scored
        assert back.score.correct_recall == t.score.correct_recall
        assert back.score.overreach_count == t.score.overreach_count
        assert back.score.detail == t.score.detail

    # The docs carry the bounds where operators read.
    gotchas = (PROJECT / "docs" / "gotchas.md").read_text(encoding="utf-8")
    assert "touch count" in gotchas and "correct_recall" in gotchas


@sweep("journals")
def test_no_recorded_journal_row_fabricates_a_correct_recall() -> None:
    """A row with no per-service verdict has `correct_recall` `None`; a row that carries
    `by_service` may have one. `measure("journal recall", rows=…, with_verdict=…)` prints both
    counts as a `note:` line and lists them in the terminal summary (`with_verdict` here counts a
    `by_service` *dict*, the stricter predicate this criterion is about, where the harness suite's
    "journal scoring" counts the key); the test asserts only that rows exist, and each row's own
    property.
    """
    rows = [r for r in sweep_journal_rows() if not r.error]
    assert rows, "no journal row on disk; this test would pass vacuously"
    with_verdict = 0
    for row in rows:
        t = Trial.from_dict(row.payload)
        gate: Any = t.score.detail.get("gate")
        has_verdict = isinstance(gate, dict) and isinstance(gate.get("by_service"), dict)
        if has_verdict:
            with_verdict += 1
        else:
            assert t.score.correct_recall is None, f"{row.path}:{row.line}"
        assert t.scored is (row.status == "ok" and t.metrics.implement_code is not False)
    measure("journal recall", rows=len(rows), with_verdict=with_verdict)
