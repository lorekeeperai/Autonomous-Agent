"""The status page says when the integration report's failure count is not the headline's.

Both figures are printed inside the `Tests failed` cell when a module that does not compile is
counted. For any other difference (a report that leaves the baseline's failures out, a report that
counts more) one note under the headline names both figures; agreeing figures, and a difference
the cell already names, add no line.
"""

from __future__ import annotations

from typing import Any

from autonomous_agent.nodes.terminal import build_headline, failed_count_difference_note
from autonomous_agent.nodes.test_preflight import (
    FAILING_NEW_KEY,
    NON_COMPILING_KEY,
    TEST_REPAIRS_KEY,
)

TEST = "pkg.AlphaTest#one"


def _ledger(at_baseline: list[str], new: list[str], **split: list[str]) -> dict[str, Any]:
    return {
        TEST_REPAIRS_KEY: {
            "baseline_failing_now": at_baseline,
            FAILING_NEW_KEY: new,
            NON_COMPILING_KEY: {
                "touched": [],
                "untouched_baseline": [],
                "untouched_off_baseline": [],
                **split,
            },
        }
    }


def _data(tests_failed: Any) -> dict[str, Any]:
    return {"build_ok": False, "compiled": True, "tests_passed": 9, "tests_failed": tests_failed}


def test_differing_counts_get_one_line_naming_both_figures() -> None:
    ledger = _ledger([TEST], ["pkg.BetaTest#two"])
    note = failed_count_difference_note(_data(5), ledger)
    assert "\n" not in note
    assert "counts 2" in note and "counts 5" in note
    _state, cells, notes = build_headline(_data(5), ledger)
    assert notes.count(note) == 1
    # The cell is the classification's.
    assert "**Tests failed:** 2 (1 at baseline, 1 new)" in cells


def test_equal_counts_get_no_line() -> None:
    ledger = _ledger([TEST], ["pkg.BetaTest#two"])
    assert failed_count_difference_note(_data(2), ledger) == ""
    _state, _cells, notes = build_headline(_data(2), ledger)
    assert not any("integration report counts" in note for note in notes)


def test_a_difference_the_cell_already_names_is_not_said_twice() -> None:
    ledger = _ledger([TEST, "mod-b"], [], untouched_baseline=["mod-b"])
    assert failed_count_difference_note(_data(1), ledger) == ""
    _state, cells, notes = build_headline(_data(1), ledger)
    assert "the integration report counts 1" in cells
    assert not any("integration report counts" in note for note in notes)


def test_no_record_or_no_figure_gets_no_line() -> None:
    assert failed_count_difference_note(_data(5), {}) == ""
    ledger = _ledger([TEST], [])
    assert failed_count_difference_note(_data(None), ledger) == ""
    assert failed_count_difference_note(_data(True), ledger) == ""
    assert failed_count_difference_note({"build_ok": True}, ledger) == ""
