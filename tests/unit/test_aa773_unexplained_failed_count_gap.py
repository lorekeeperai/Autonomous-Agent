"""The `Tests failed` cell does not attribute a gap to a non-compiling module when the record says
the gap is not explained by it.

When the dump's `tests_failed_difference.reason` says the difference is not explained, the cell
says so in the record's own words instead of listing the counted module(s) beside the report's
figure; a gap the modules do explain names them.
"""

from __future__ import annotations

from typing import Any

from autonomous_agent.harness.flow_facts import DIFFERENCE_UNEXPLAINED_REASON
from autonomous_agent.nodes.terminal import failed_tests_cell
from autonomous_agent.nodes.test_preflight import (
    FAILING_NEW_KEY,
    NON_COMPILING_KEY,
    TEST_REPAIRS_KEY,
)


def _ledger(at_baseline: list[str], modules: list[str]) -> dict[str, Any]:
    return {
        TEST_REPAIRS_KEY: {
            "baseline_failing_now": at_baseline,
            FAILING_NEW_KEY: [],
            NON_COMPILING_KEY: {
                "touched": [],
                "untouched_baseline": modules,
                "untouched_off_baseline": [],
            },
        }
    }


def test_an_explained_gap_names_the_module() -> None:
    cell = failed_tests_cell(
        {"tests_failed": 1}, _ledger(["pkg.AlphaTest#one", "mod-b"], ["mod-b"])
    )
    assert "the integration report counts 1 - it does not count 1 module" in cell
    assert "`mod-b`" in cell
    assert "not explained" not in cell


def test_an_unexplained_gap_gives_both_figures_and_says_it_is_unexplained() -> None:
    cell = failed_tests_cell(
        {"tests_failed": 40}, _ledger(["pkg.AlphaTest#one", "mod-b"], ["mod-b"])
    )
    assert cell.startswith("2 (2 at baseline, 0 new; the integration report counts 40")
    assert "not explained by" in cell and "`mod-b`" in cell
    # The record's wording and the page's agree.
    assert "not explained by the" in DIFFERENCE_UNEXPLAINED_REASON
    # The module is not offered as the reason: no bare list after the report's figure.
    assert "counts 40; 1 module" not in cell
    assert " · " not in cell


def test_an_unexplained_gap_with_two_modules_reads_in_the_plural() -> None:
    ledger = _ledger(["mod-a", "mod-b"], ["mod-a", "mod-b"])
    cell = failed_tests_cell({"tests_failed": 9}, ledger)
    assert "not explained by the 2 modules that do not compile" in cell
