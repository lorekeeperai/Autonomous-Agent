"""A runner's own stdout summary is a gate source; exit-code-only rows read ``unmeasured``.

A runner may report only on stdout (``36 tests passed``) and exit non-zero for another reason.
``outcomes`` reads the summary line before the exit-code fallback - source ``summary``, ranked after
``tap`` and ``jest`` - as counts without ids; regressions of such a row are judged on the failing
count against the baseline's. A repository with neither reporter nor summary keeps the pseudo-test
for the comparison but is reported ``unmeasured``: no test in the totals, named at the end of the
summary.

Hermetic (``gate_rows_support``).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.harness import flow_facts
from autonomous_agent.harness.node_gate import (
    NODE_BASELINE_VERSION,
    SOURCES,
    outcomes,
    parse_summary,
    summary_outcomes,
)
from tests.harness.gate_rows_support import canned, exit_id, run_gate_over, tap

AVA_PASSING_EXIT_1 = (
    "  ✔ lib › validate › parses a request body (272ms)\n"
    "  ─\n\n"
    "  36 tests passed\n"
    "  5 uncaught exceptions\n"
)


def summary_baseline(repo: str, passed: int, failed: int = 0) -> dict[str, str]:
    return {f"{repo}::{key}": outcome for key, outcome in summary_outcomes(passed, failed).items()}


# --- the parser -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (AVA_PASSING_EXIT_1, (36, 0)),
        ("  1 test passed\n", (1, 0)),
        ("  3 tests failed\n  7 tests passed\n", (7, 3)),
        ("  2 tests failed\n", (0, 2)),
        ("\x1b[32m  12 tests passed\x1b[39m\n", (12, 0)),
        ("# tests 9\n# pass  7\n# fail  2\n", (7, 2)),
        ("# tests 4\n# pass 4\n# fail 0\n", (4, 0)),
        ("\n  14 passing (2s)\n  1 pending\n", (14, 0)),
        ("\n  3 passing (40ms)\n  2 failing\n", (3, 2)),
        ("Tests:       1 failed, 2 skipped, 5 passed, 8 total\n", (5, 1)),
        ("Tests:       6 passed, 6 total\n", (6, 0)),
    ],
)
def test_the_common_summaries_are_read(text: str, expected: tuple[int, int]) -> None:
    assert parse_summary(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "all good\n",
        "0 tests passed\n",
        "the worker reported 3 passing shots at the queue\n",
        "note: 4 tests passed yesterday\n",
    ],
)
def test_text_without_a_summary_reads_none(text: str) -> None:
    assert parse_summary(text) is None


def test_two_runs_of_one_runner_in_a_chain_add_up() -> None:
    assert parse_summary("  3 passing (1s)\n\n  4 passing (2s)\n  1 failing\n") == (7, 1)


# --- outcomes -------------------------------------------------------------------------------------


def test_the_source_is_ranked_after_the_per_test_shapes_and_before_the_exit_code() -> None:
    assert SOURCES[:5] == ("junit", "jest_json", "tap", "jest", "summary")
    assert SOURCES[-1] == "exit_code"  # `junit_stdout` sits between them
    assert NODE_BASELINE_VERSION >= 4, "the reading changed what a cached baseline measures"


def test_a_passing_summary_with_exit_1_is_n_tests_from_the_summary(tmp_path: Path) -> None:
    found, source = outcomes("svc", tmp_path, AVA_PASSING_EXIT_1, 1, 0.0)
    assert source == "summary"
    assert len(found) == 36 and set(found.values()) == {"pass"}
    assert exit_id("svc") not in found


def test_tap_lines_win_over_their_own_trailer(tmp_path: Path) -> None:
    text = tap("ok one", "ok two") + "# tests 2\n# pass 2\n"
    found, source = outcomes("svc", tmp_path, text, 0, 0.0)
    assert source == "tap" and len(found) == 2


def test_no_summary_is_the_exit_code_pseudo_test(tmp_path: Path) -> None:
    found, source = outcomes("svc", tmp_path, "nothing parseable\n", 1, 0.0)
    assert (found, source) == ({exit_id("svc"): "fail"}, "exit_code")


# --- the gate row ---------------------------------------------------------------------------------


def test_a_summary_row_is_gated_on_counts_and_never_not_gated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = canned(AVA_PASSING_EXIT_1, exit_code=1)
    g = run_gate_over(tmp_path, monkeypatch, {"svc": run}, {"svc": summary_baseline("svc", 36)})
    row = g.by_service["svc"]
    assert row["built"] == "failure", "the exit code is still the run's"
    assert (row["tests"], row["failures"], row["source"]) == (36, 0, "summary")
    assert row["regressions"] == [] and row["compiled"] is True
    assert "5 uncaught exceptions" in row["failure_tail"]
    assert "build_failed" not in row and "unmeasured" not in row
    # The summary names such a row.
    assert g.summary == "1 repositories; 36 tests; 0 failing; 0 regressions; 1 exit non-zero"


def test_a_summary_row_against_an_exit_only_baseline_counts_normally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = canned(AVA_PASSING_EXIT_1, exit_code=1)
    g = run_gate_over(tmp_path, monkeypatch, {"svc": run}, {"svc": {exit_id("svc"): "fail"}})
    row = g.by_service["svc"]
    assert row["built"] == "failure" and row["tests"] == 36
    assert row["baseline_exit_only"] is True and row["regressions"] == []


def test_a_failing_count_above_the_baselines_is_that_many_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = canned("  33 tests passed\n  3 tests failed\n", exit_code=1)
    g = run_gate_over(tmp_path, monkeypatch, {"svc": run}, {"svc": summary_baseline("svc", 35, 1)})
    row = g.by_service["svc"]
    assert (row["tests"], row["failures"]) == (36, 3)
    assert len(row["regressions"]) == 2, "3 failing now against 1 at the baseline"
    assert len(g.regressions) == 2 and g.baseline_failures == 1


def test_a_failing_count_at_or_below_the_baselines_regresses_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = canned("  40 tests passed\n  1 test failed\n", exit_code=1)
    g = run_gate_over(tmp_path, monkeypatch, {"svc": run}, {"svc": summary_baseline("svc", 34, 2)})
    row = g.by_service["svc"]
    assert row["regressions"] == [] and "vanished" not in row


def test_a_summary_run_against_a_per_test_baseline_is_judged_on_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = {"svc::tap::one": "pass", "svc::tap::two": "pass", "svc::tap::three": "fail"}
    run = canned("  1 test passed\n  2 tests failed\n", exit_code=1)
    g = run_gate_over(tmp_path, monkeypatch, {"svc": run}, {"svc": baseline})
    assert len(g.by_service["svc"]["regressions"]) == 1


def test_a_run_that_lost_its_summary_and_failed_regresses_the_baselines_passing_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = canned("Error: Cannot find module './app'\n", exit_code=1)
    g = run_gate_over(tmp_path, monkeypatch, {"svc": run}, {"svc": summary_baseline("svc", 5)})
    row = g.by_service["svc"]
    assert row["unreadable"] is True and len(row["regressions"]) == 5


# --- unmeasured -----------------------------------------------------------------------------------


def test_an_exit_code_only_row_is_unmeasured_not_one_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = run_gate_over(
        tmp_path,
        monkeypatch,
        {"quiet": canned("done\n", exit_code=0), "plain": canned(tap("ok one", "ok two"))},
        {
            "quiet": {exit_id("quiet"): "pass"},
            "plain": {"plain::tap::one": "pass", "plain::tap::two": "pass"},
        },
    )
    row = g.by_service["quiet"]
    assert row["unmeasured"] is True and row["source"] == "exit_code"
    assert (row["tests"], row["failures"]) == (0, 0)
    assert row["built"] == "success" and row["compiled"] is True
    assert "unmeasured" not in g.by_service["plain"]
    assert g.summary == (
        "2 repositories; 2 tests; 0 failing; 0 regressions; 1 unmeasured"
        "; verified 1 of 2 changed repositories"
    )
    assert g.compiled is True


def test_an_unmeasured_row_still_regresses_when_its_exit_turns_red(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = run_gate_over(
        tmp_path,
        monkeypatch,
        {"quiet": canned("boom\n", exit_code=1)},
        {"quiet": {exit_id("quiet"): "pass"}},
    )
    row = g.by_service["quiet"]
    assert row["unmeasured"] is True and row["tests"] == 0
    assert row["regressions"] == [exit_id("quiet")]
    assert g.summary == "1 repositories; 0 tests; 0 failing; 1 regressions; 1 unmeasured"


def test_a_not_gated_row_is_not_also_unmeasured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = run_gate_over(
        tmp_path,
        monkeypatch,
        {"native": canned("gyp ERR!\n", exit_code=1)},
        {"native": {exit_id("native"): "fail"}},
    )
    assert "unmeasured" not in g.by_service["native"]
    assert g.summary == "1 repositories; 0 tests; 0 failing; 0 regressions; 1 not gated"


def test_flow_facts_names_the_unmeasured_rows() -> None:
    gate = {
        "ran": True,
        "by_service": {
            "quiet": {"built": "success", "unmeasured": True},
            "plain": {"built": "success"},
        },
    }
    facts = flow_facts._gate_facts(gate)
    assert facts is not None and facts["unmeasured"] == ["quiet"]
    older = flow_facts._gate_facts({"ran": True, "by_service": {"plain": {"built": "success"}}})
    assert older is not None and older["unmeasured"] == []
