"""A summary-read row compares failing titles where the runner prints them.

A row read from a runner's stdout summary and judged on the failing count alone would hide one
test fixed and another broken in the same run. When the summary's failing count is not 0, the
failing titles are read from the same stdout where the runner prints them - ava's
``✘ [fail]: title`` (``✖ title`` before ava 4), mocha's numbered list after ``N failing``, TAP's
``not ok N - title`` - and kept as the failing ids (``<repo>::summary::failed: <title>``) when there
is exactly one per counted failure. A row whose two sides both carry titles is compared by title
(``comparison: "title"``); every other summary row with a failure keeps the count rule and says
``comparison: "count-only"``. The cache file keeps its shape: a baseline cached with ``failed <k>``
ids is count-only until it is recomputed.

Hermetic (``gate_rows_support``).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.harness.node_gate import (
    NODE_BASELINE_VERSION,
    _compare,
    outcomes,
    summary_failure_titles,
    summary_outcomes,
)
from tests.harness.gate_rows_support import canned, run_gate_over

AVA_TWO_FAILED = (
    "  ✔ adds two numbers\n"
    "  ✘ [fail]: rejects a negative amount Expected a rejection\n"
    "  ✘ [fail]: totals › rounds half up\n"
    "  ─\n\n"
    "  rejects a negative amount\n\n"
    "  lib/check.js:12\n\n"
    "  Expected a rejection\n\n"
    "  totals › rounds half up\n\n"
    "  2 tests failed\n"
    "  1 test passed\n"
)

MOCHA_TWO_FAILED = (
    "  ledger\n"
    "    ✓ opens\n"
    "    1) closes twice\n"
    "    2) rounds half up\n\n"
    "  1 passing (12ms)\n"
    "  2 failing\n\n"
    "  1) ledger\n"
    "       closes twice:\n"
    "     AssertionError: expected 1 to equal 2\n"
    "      at Context.<anonymous> (test/ledger.js:9:12)\n\n"
    "  2) ledger\n"
    "       totals\n"
    "         rounds half up:\n\n"
    "      AssertionError: expected 2 to equal 3\n"
)


def summary_baseline(
    repo: str, passed: int, failed: int = 0, titles: tuple[str, ...] = ()
) -> dict[str, str]:
    found = summary_outcomes(passed, failed, titles)
    return {f"{repo}::{key}": outcome for key, outcome in found.items()}


# --- the titles -----------------------------------------------------------------------------------


def test_ava_failure_lines_are_titles_without_the_appended_message() -> None:
    assert summary_failure_titles(AVA_TWO_FAILED) == [
        "rejects a negative amount",
        "totals › rounds half up",
    ]
    # ava before 4 prints a heavy cross and no `[fail]:` label; colour codes are removed.
    assert summary_failure_titles("  \x1b[31m✖ closes twice\x1b[39m\n\n  1 test failed\n") == [
        "closes twice"
    ]


def test_mochas_numbered_list_after_the_failing_line_is_the_titles() -> None:
    assert summary_failure_titles(MOCHA_TWO_FAILED) == [
        "ledger closes twice",
        "ledger totals rounds half up",
    ]


def test_tap_not_ok_lines_are_titles_and_directives_are_not() -> None:
    text = "ok 1 - opens\nnot ok 2 - closes twice\nnot ok 3 - later # TODO\n# pass 1\n# fail 1\n"
    assert summary_failure_titles(text) == ["closes twice"]


def test_text_without_failure_lines_has_no_titles() -> None:
    assert summary_failure_titles("  36 tests passed\n  2 tests failed\n") == []


# --- the ids --------------------------------------------------------------------------------------


def test_titles_become_the_failing_ids_only_when_there_is_one_per_failure() -> None:
    titled = summary_outcomes(1, 2, ["closes twice", "rounds half up"])
    assert titled == {
        "summary::passed 1": "pass",
        "summary::failed: closes twice": "fail",
        "summary::failed: rounds half up": "fail",
    }
    counted = {
        "summary::passed 1": "pass",
        "summary::failed 1": "fail",
        "summary::failed 2": "fail",
    }
    assert summary_outcomes(1, 2) == counted
    assert summary_outcomes(1, 2, ["closes twice"]) == counted, "one title for two failures"
    assert summary_outcomes(1, 2, ["a", "b", "c"]) == counted
    assert summary_outcomes(1, 2, ["a", " , "]) == counted, "a title that cleans to nothing"
    twice = summary_outcomes(0, 2, ["same", "same"])
    assert sorted(twice) == ["summary::failed: same", "summary::failed: same @2"]


def test_outcomes_reads_the_titles_with_the_summary(tmp_path: Path) -> None:
    found, source = outcomes("svc", tmp_path, AVA_TWO_FAILED, 1, 0.0)
    assert source == "summary"
    assert found == {
        "svc::summary::passed 1": "pass",
        "svc::summary::failed: rejects a negative amount": "fail",
        "svc::summary::failed: totals › rounds half up": "fail",
    }


def test_the_cache_shape_is_unchanged_so_the_version_is() -> None:
    assert NODE_BASELINE_VERSION == 4


# --- the comparison -------------------------------------------------------------------------------


def test_one_fixed_and_another_broken_is_a_regression_by_title() -> None:
    baseline = summary_baseline("svc", 5, 1, ("closes twice",))
    current = summary_baseline("svc", 5, 1, ("rounds half up",))
    assert _compare("svc", current, baseline) == {
        "regressions": ["svc::summary::failed: rounds half up"],
        "newly_passing": [],
        "comparison": "title",
    }


def test_the_same_failing_titles_regress_nothing() -> None:
    baseline = summary_baseline("svc", 4, 2, ("a", "b"))
    current = summary_baseline("svc", 5, 1, ("b",))
    out = _compare("svc", current, baseline)
    assert out["regressions"] == [] and out["comparison"] == "title"


def test_a_titled_run_against_a_green_summary_baseline_is_by_title() -> None:
    out = _compare("svc", summary_baseline("svc", 5, 1, ("a",)), summary_baseline("svc", 6))
    assert out["regressions"] == ["svc::summary::failed: a"] and out["comparison"] == "title"


@pytest.mark.parametrize(
    ("current", "baseline"),
    [
        (summary_baseline("svc", 5, 1), summary_baseline("svc", 5, 1, ("a",))),
        (summary_baseline("svc", 5, 1, ("a",)), summary_baseline("svc", 5, 1)),
        (summary_baseline("svc", 5, 1, ("a",)), {"svc::tap::one": "fail"}),
        ({"svc::tap::one": "fail"}, summary_baseline("svc", 5, 1, ("a",))),
    ],
)
def test_a_side_without_titles_keeps_the_count_rule_and_says_so(
    current: dict[str, str], baseline: dict[str, str]
) -> None:
    out = _compare("svc", current, baseline)
    assert out == {"regressions": [], "newly_passing": [], "comparison": "count-only"}


def test_a_summary_row_without_a_failure_names_no_comparison() -> None:
    out = _compare("svc", summary_baseline("svc", 6), summary_baseline("svc", 5, 1))
    assert out == {"regressions": [], "newly_passing": []}


# --- the gate row ---------------------------------------------------------------------------------


def test_the_gate_row_carries_the_comparison(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    baseline = summary_baseline("svc", 1, 2, ("rejects a negative amount", "closes twice"))
    run = canned(AVA_TWO_FAILED, exit_code=1)
    g = run_gate_over(tmp_path, monkeypatch, {"svc": run}, {"svc": baseline})
    row = g.by_service["svc"]
    assert (row["tests"], row["failures"], row["source"]) == (3, 2, "summary")
    assert row["comparison"] == "title"
    assert row["regressions"] == ["svc::summary::failed: totals › rounds half up"]
    # The count rule alone would read this row clean: 2 failing against 2 at the baseline.
    counted = run_gate_over(
        tmp_path / "again",
        monkeypatch,
        {"svc": canned("  1 test passed\n  2 tests failed\n", exit_code=1)},
        {"svc": baseline},
    )
    row = counted.by_service["svc"]
    assert row["regressions"] == [] and row["comparison"] == "count-only"
