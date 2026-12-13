"""Baseline-passing tests that vanish behind a failed run are regressions.

``maven._regressions`` compares the ids failing now with the ids passing at the baseline. When a
repository's run collapses into the exit-code pseudo-test ``<repo>::test::exit`` - the install or the
test bootstrap broke - the baseline-passing ids are neither failing nor passing. The Node gate
counts every baseline-passing id of such a run as a regression and marks the row ``unreadable``,
unless the baseline failed the same way (it then has no passing id to lose).

Hermetic (``gate_rows_support``).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.harness.scoring import Score
from tests.harness.gate_rows_support import canned, exit_id, run_gate_over, tap

FIVE = [f"alpha::tap::case {n}" for n in ("one", "two", "three", "four", "five")]
FIVE_PASSING = dict.fromkeys(FIVE, "pass")
BOOTSTRAP_BROKE = canned("Error: Cannot find module './ledger'\n", exit_code=1)


def test_a_run_that_is_only_the_failing_pseudo_test_loses_every_passing_baseline_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = run_gate_over(tmp_path, monkeypatch, {"alpha": BOOTSTRAP_BROKE}, {"alpha": FIVE_PASSING})
    row = g.by_service["alpha"]
    assert row["source"] == "exit_code"
    assert row["regressions"] == sorted(FIVE)
    assert row["unreadable"] is True
    assert row["vanished"] == 5
    assert g.regressions == sorted(FIVE)
    # A row judged by the exit code alone is named after the counts.
    assert g.summary.endswith("5 regressions; 1 unmeasured")


def test_such_a_row_fails_the_regression_criterion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = run_gate_over(tmp_path, monkeypatch, {"alpha": BOOTSTRAP_BROKE}, {"alpha": FIVE_PASSING})
    score = Score(gate_ran=g.ran, compiled=g.compiled, regressions=g.regressions)
    assert score.no_regressions is False


def test_both_sides_only_the_failing_pseudo_test_is_no_regression(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = run_gate_over(
        tmp_path, monkeypatch, {"alpha": BOOTSTRAP_BROKE}, {"alpha": {exit_id("alpha"): "fail"}}
    )
    row = g.by_service["alpha"]
    assert row["regressions"] == []
    assert "unreadable" not in row and "vanished" not in row
    assert g.regressions == []


def test_baseline_failures_are_never_lost_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = {FIVE[0]: "pass", FIVE[1]: "fail", FIVE[2]: "pass"}
    g = run_gate_over(tmp_path, monkeypatch, {"alpha": BOOTSTRAP_BROKE}, {"alpha": baseline})
    assert g.by_service["alpha"]["regressions"] == sorted([FIVE[0], FIVE[2]])


def test_a_pseudo_test_that_passed_at_the_baseline_and_fails_now_is_one_regression(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = run_gate_over(
        tmp_path, monkeypatch, {"alpha": BOOTSTRAP_BROKE}, {"alpha": {exit_id("alpha"): "pass"}}
    )
    row = g.by_service["alpha"]
    assert row["regressions"] == [exit_id("alpha")]
    assert "unreadable" not in row, "the same id on both sides: the row is readable"


def test_a_readable_run_is_compared_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run with per-test outcomes that no longer holds a baseline id (a renamed or removed test)
    regresses nothing; the count is recorded as ``vanished`` and the row stays readable."""
    run = canned(tap("ok one", "not ok two", "ok renamed"), exit_code=1)
    baseline = {
        "alpha::tap::one": "pass",
        "alpha::tap::two": "pass",
        "alpha::tap::three": "pass",
    }
    g = run_gate_over(tmp_path, monkeypatch, {"alpha": run}, {"alpha": baseline})
    row = g.by_service["alpha"]
    assert row["regressions"] == ["alpha::tap::two"]
    assert row["vanished"] == 1
    assert "unreadable" not in row


def test_a_green_readable_run_carries_neither_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = canned(tap("ok one", "ok two"), exit_code=0)
    baseline = {"alpha::tap::one": "pass", "alpha::tap::two": "fail"}
    g = run_gate_over(tmp_path, monkeypatch, {"alpha": run}, {"alpha": baseline})
    row = g.by_service["alpha"]
    assert row["regressions"] == [] and row["newly_passing"] == ["alpha::tap::two"]
    assert "unreadable" not in row and "vanished" not in row
