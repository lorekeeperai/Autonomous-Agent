"""A failed gate row keeps why it failed.

``install_error`` is set only when the install step itself failed. A row whose run did not exit 0
carries ``failure_tail`` - the last ``FAILURE_TAIL_LINES`` lines of its output - and
``build_failed: true`` when the run left no per-test outcome (or its install failed); ``failures``
counts tests only, never the exit-code pseudo-test. ``flow_facts`` lists those rows as
``failed_rows`` of the gate.

Hermetic (``gate_rows_support``).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.harness import flow_facts
from autonomous_agent.harness.node_gate import FAILURE_TAIL_LINES
from tests.harness.gate_rows_support import canned, exit_id, run_gate_over, tap

BOOTSTRAP = "> @tiny/alpha@1.0.0 test\n> tape test/*.js\n\nError: Cannot find module './ledger'\n"


def test_a_test_command_that_exits_1_with_output_keeps_its_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = run_gate_over(
        tmp_path,
        monkeypatch,
        {"alpha": canned(BOOTSTRAP, exit_code=1)},
        {"alpha": {exit_id("alpha"): "pass"}},
    )
    row = g.by_service["alpha"]
    assert row["built"] == "failure"
    assert row["build_failed"] is True
    assert row["failure_tail"].splitlines()[-1] == "Error: Cannot find module './ledger'"
    assert "install_error" not in row, "the install was done; this is the test command's output"


def test_failures_count_tests_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    g = run_gate_over(
        tmp_path,
        monkeypatch,
        {"alpha": canned(BOOTSTRAP, exit_code=1)},
        {"alpha": {exit_id("alpha"): "pass"}},
    )
    row = g.by_service["alpha"]
    assert row["failures"] == 0, "the exit pseudo-test is the build's outcome, not a failing test"
    assert row["regressions"] == [exit_id("alpha")], "and it still regresses"
    assert g.current_failures == 0
    assert "0 failing; 1 regressions" in g.summary


def test_a_passing_row_carries_neither_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    g = run_gate_over(
        tmp_path,
        monkeypatch,
        {"alpha": canned(tap("ok one", "ok two"), exit_code=0), "beta": canned("done\n", 0)},
        {"alpha": {"alpha::tap::one": "pass"}, "beta": {exit_id("beta"): "pass"}},
    )
    for row in g.by_service.values():
        assert row["built"] == "success"
        assert "failure_tail" not in row and "build_failed" not in row


def test_a_red_run_with_per_test_outcomes_keeps_the_tail_and_is_not_a_failed_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = run_gate_over(
        tmp_path,
        monkeypatch,
        {"alpha": canned(tap("ok one", "not ok two"), exit_code=1)},
        {"alpha": {"alpha::tap::one": "pass", "alpha::tap::two": "fail"}},
    )
    row = g.by_service["alpha"]
    assert (row["tests"], row["failures"]) == (2, 1)
    assert "build_failed" not in row
    assert "not ok 2 - two" in row["failure_tail"]


def test_the_tail_is_the_last_forty_lines_without_colour_codes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert FAILURE_TAIL_LINES == 40
    output = (
        "".join(f"line {n}\n" for n in range(1, 101)) + "\x1b[31mgyp ERR! build error\x1b[0m\n\n"
    )
    g = run_gate_over(
        tmp_path,
        monkeypatch,
        {"alpha": canned(output, exit_code=1)},
        {"alpha": {exit_id("alpha"): "pass"}},
    )
    lines = g.by_service["alpha"]["failure_tail"].splitlines()
    assert len(lines) == 40
    assert lines[0] == "line 62" and lines[-1] == "gyp ERR! build error"


def test_a_failed_install_is_a_failed_build_with_both_texts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = run_gate_over(
        tmp_path,
        monkeypatch,
        {"alpha": canned("npm error code E404\n", exit_code=1, installed=False)},
        {"alpha": {"alpha::tap::one": "pass"}},
    )
    row = g.by_service["alpha"]
    assert row["build_failed"] is True
    assert "E404" in row["failure_tail"]


def test_a_timeout_keeps_its_tail_and_is_not_called_a_failed_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = run_gate_over(
        tmp_path,
        monkeypatch,
        {"alpha": canned("still compiling\n", exit_code=None, timed_out=True)},
        {"alpha": {"alpha::tap::one": "pass"}},
    )
    row = g.by_service["alpha"]
    assert row["built"] == "timeout"
    assert row["failure_tail"] == "still compiling"
    assert "build_failed" not in row


# --- flow_facts -----------------------------------------------------------------------------------


def test_flow_facts_lists_the_failed_rows_of_a_gate() -> None:
    gate = {
        "ran": True,
        "by_service": {
            "alpha": {
                "built": "failure",
                "build_failed": True,
                "failure_tail": "Error: Cannot find module './ledger'",
                "source": "exit_code",
                "tests": 1,
                "failures": 0,
            },
            "beta": {"built": "success", "tests": 4, "failures": 0, "source": "tap"},
            "gamma": {
                "built": "failure",
                "install_error": "npm error code E404",
                "failure_tail": "npm error code E404",
                "build_failed": True,
                "source": "exit_code",
            },
        },
    }
    facts = flow_facts._gate_facts(gate)
    assert facts is not None
    assert facts["by_service"] == gate["by_service"], "the rows themselves are carried whole"
    assert facts["failed_rows"] == [
        {
            "service": "alpha",
            "built": "failure",
            "source": "exit_code",
            "build_failed": True,
            "failure_tail": "Error: Cannot find module './ledger'",
        },
        {
            "service": "gamma",
            "built": "failure",
            "source": "exit_code",
            "build_failed": True,
            "failure_tail": "npm error code E404",
            "install_error": "npm error code E404",
        },
    ]


def _failed_rows(gate: dict[str, object]) -> object:
    facts = flow_facts._gate_facts(gate)
    assert facts is not None
    return facts["failed_rows"]


def test_flow_facts_has_no_failed_rows_for_a_clean_or_older_gate() -> None:
    assert (
        _failed_rows({"ran": True, "by_service": {"beta": {"built": "success", "tests": 4}}}) == []
    )
    assert _failed_rows({"ran": True, "summary": "3 tests"}) == []
    red = {"ran": True, "by_service": {"m": {"built": "failure", "tests": 9, "failures": 2}}}
    assert _failed_rows(red) == [], "a recorded row without the new keys"
    assert flow_facts._gate_facts(None) is None
