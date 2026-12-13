"""A row the baseline could not build is ``not gated``, not one failing test.

When a repository's baseline is only the failing exit-code pseudo-test - its install or test
bootstrap cannot be made where the gate runs - a row whose own run fails the same way reads
``built: not gated``: no test, no failing test, no regression, outside the gate's ``compiled``
verdict (the gate judges by its other rows; a gate with no judged row at all still does not read
clean). An arm whose run does produce tests there gets an ordinary row: its tests and failures
count, nothing can regress against a baseline with no passing id, and it carries
``baseline_exit_only: true`` so the reader knows why.

Hermetic (``gate_rows_support``).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.harness import flow_facts
from autonomous_agent.harness.node_gate import BUILT_NOT_GATED
from autonomous_agent.harness.scoring import Score, _gate_phrase
from tests.harness.gate_rows_support import canned, exit_id, run_gate_over, tap

CANNOT_BUILD = canned("Error: version `GLIBC_9.99' not found\n", exit_code=1)
UNBUILT_BASELINE = {exit_id("native"): "fail"}
GREEN = canned(tap("ok one", "ok two"), exit_code=0)
GREEN_BASELINE = {"plain::tap::one": "pass", "plain::tap::two": "pass"}


def test_a_pseudo_test_only_baseline_reads_not_gated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = run_gate_over(
        tmp_path,
        monkeypatch,
        {"native": CANNOT_BUILD, "plain": GREEN},
        {"native": UNBUILT_BASELINE, "plain": GREEN_BASELINE},
    )
    row = g.by_service["native"]
    assert BUILT_NOT_GATED == "not gated"
    assert row["built"] == "not gated"
    assert (row["tests"], row["failures"]) == (0, 0)
    assert row["regressions"] == [] and row["newly_passing"] == []
    assert row["compiled"] is False, "nothing was judged in this row"
    assert "GLIBC_9.99" in row["failure_tail"], "why it could not be gated stays on the row"


def test_a_not_gated_row_is_outside_the_failing_count_and_the_criterion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = run_gate_over(
        tmp_path,
        monkeypatch,
        {"native": CANNOT_BUILD, "plain": GREEN},
        {"native": UNBUILT_BASELINE, "plain": GREEN_BASELINE},
    )
    assert (g.tests_total, g.current_failures, g.baseline_failures) == (2, 0, 0)
    assert g.regressions == []
    assert g.compiled is True, "judged by the row that could be"
    assert g.summary == (
        "2 repositories; 2 tests; 0 failing; 0 regressions; 1 not gated"
        "; verified 1 of 2 changed repositories"
    )
    score = Score(gate_ran=g.ran, compiled=g.compiled, regressions=g.regressions)
    assert score.no_regressions is True


def test_a_regression_in_a_gated_row_still_fails_beside_a_not_gated_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    red = canned(tap("ok one", "not ok two"), exit_code=1)
    g = run_gate_over(
        tmp_path,
        monkeypatch,
        {"native": CANNOT_BUILD, "plain": red},
        {"native": UNBUILT_BASELINE, "plain": GREEN_BASELINE},
    )
    assert g.regressions == ["plain::tap::two"]
    assert g.summary == (
        "2 repositories; 2 tests; 1 failing; 1 regressions; 1 not gated"
        "; verified 1 of 2 changed repositories"
    )


def test_a_gate_with_no_judged_row_does_not_read_clean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = run_gate_over(tmp_path, monkeypatch, {"native": CANNOT_BUILD}, {"native": UNBUILT_BASELINE})
    assert g.ran is True and g.compiled is False
    assert g.summary == "1 repositories; 0 tests; 0 failing; 0 regressions; 1 not gated"
    score = Score(gate_ran=g.ran, compiled=g.compiled, regressions=g.regressions)
    assert score.no_regressions is False


def test_an_arm_whose_run_produces_tests_there_counts_normally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = canned(tap("ok one", "not ok two", "ok three"), exit_code=1)
    g = run_gate_over(tmp_path, monkeypatch, {"native": built}, {"native": UNBUILT_BASELINE})
    row = g.by_service["native"]
    assert row["built"] == "failure" and row["compiled"] is True
    assert (row["tests"], row["failures"]) == (3, 1)
    assert row["regressions"] == [], "no baseline id passed, so nothing can regress"
    assert row["baseline_exit_only"] is True
    assert g.compiled is True and g.current_failures == 1
    assert "not gated" not in g.summary


def test_a_baseline_whose_pseudo_test_passed_is_gated_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = run_gate_over(
        tmp_path, monkeypatch, {"native": CANNOT_BUILD}, {"native": {exit_id("native"): "pass"}}
    )
    row = g.by_service["native"]
    assert row["built"] == "failure"
    assert row["regressions"] == [exit_id("native")]
    assert "baseline_exit_only" not in row


def test_a_green_row_never_carries_the_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = run_gate_over(tmp_path, monkeypatch, {"plain": GREEN}, {"plain": GREEN_BASELINE})
    assert "baseline_exit_only" not in g.by_service["plain"]
    assert g.summary == "1 repositories; 2 tests; 0 failing; 0 regressions"


# --- the report's words ---------------------------------------------------------------------------


def test_the_gate_phrase_of_a_not_gated_row() -> None:
    row = {"built": "not gated", "compiled": False, "regressions": []}
    assert _gate_phrase(row) == "not gated (its baseline could not run the tests)"


def test_a_not_gated_row_is_unverified_never_correct() -> None:
    gate = {
        "ran": True,
        "by_service": {
            "native": {"built": "not gated", "compiled": False, "regressions": []},
            "plain": {"built": "success", "compiled": True, "regressions": []},
        },
    }
    score = Score(
        touched=["native", "plain"],
        expected=["native", "plain"],
        gate_ran=True,
        compiled=True,
        detail={"gate": gate},
    )
    assert score.correct_touched == ["plain"]
    assert score.unverified_touched == ["native"]


def test_flow_facts_names_the_not_gated_rows() -> None:
    gate = {
        "ran": True,
        "by_service": {
            "native": {"built": "not gated", "failure_tail": "x", "build_failed": True},
            "plain": {"built": "success"},
        },
    }
    facts = flow_facts._gate_facts(gate)
    assert facts is not None
    assert facts["not_gated"] == ["native"]
    older = flow_facts._gate_facts({"ran": True, "by_service": {"m": {"built": "failure"}}})
    assert older is not None and older["not_gated"] == []
