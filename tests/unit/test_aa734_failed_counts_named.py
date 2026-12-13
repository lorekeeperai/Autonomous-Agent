"""The headline and the integration report count failed tests the same way, or both figures are
printed with the names behind the difference.

The headline's `Tests failed` is the classification's count, in which a module that does not compile
is one failed test; the integration report's own `tests_failed` may leave the module out. When the
two differ, the cell prints the report's figure and names the modules counted; the dump carries the
same as `tests_failed_difference`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autonomous_agent.harness import flow_facts
from autonomous_agent.nodes.terminal import build_headline, failed_tests_cell
from autonomous_agent.nodes.test_preflight import (
    FAILING_NEW_KEY,
    NON_COMPILING_KEY,
    TEST_REPAIRS_KEY,
    counted_modules,
)

TEST = "pkg.AlphaTest#one"


def _record(
    *, at_baseline: list[str], new: list[str], split: dict[str, list[str]]
) -> dict[str, Any]:
    return {
        "baseline_failing_now": at_baseline,
        FAILING_NEW_KEY: new,
        NON_COMPILING_KEY: {
            "touched": [],
            "untouched_baseline": [],
            "untouched_off_baseline": [],
            **split,
        },
    }


def _data(tests_failed: int) -> dict[str, Any]:
    return {"build_ok": False, "compiled": False, "tests_passed": 9, "tests_failed": tests_failed}


def test_the_modules_counted_are_the_entries_naming_a_module_of_the_split() -> None:
    record = _record(
        at_baseline=[TEST, "mod-b"],
        new=["mod-c: module does not compile - boom", "pkg.BetaTest#two - mod-b broke it"],
        split={"untouched_baseline": ["mod-b"], "untouched_off_baseline": ["mod-c"]},
    )
    assert counted_modules(record) == ["mod-b", "mod-c"]
    assert counted_modules({}) == []
    assert counted_modules({"baseline_failing_now": [TEST], FAILING_NEW_KEY: []}) == []


def test_a_module_the_report_left_out_is_named_and_both_figures_are_printed() -> None:
    ledger = {
        TEST_REPAIRS_KEY: _record(
            at_baseline=[TEST, "mod-b"], new=[], split={"untouched_baseline": ["mod-b"]}
        )
    }
    cell = failed_tests_cell(_data(1), ledger)
    assert cell.startswith("2 (2 at baseline, 0 new; ")
    assert "the integration report counts 1" in cell
    assert "1 module that does not compile" in cell and "`mod-b`" in cell
    # One cell of the headline: the separator of the cells is not inside it.
    assert " · " not in cell
    assert f"**Tests failed:** {cell}" in build_headline(_data(1), ledger)[1]


def test_agreeing_figures_print_nothing_more() -> None:
    ledger = {
        TEST_REPAIRS_KEY: _record(
            at_baseline=[TEST, "mod-b"], new=[], split={"untouched_baseline": ["mod-b"]}
        )
    }
    assert failed_tests_cell(_data(2), ledger) == "2 (2 at baseline, 0 new)"


def test_a_module_that_is_not_the_whole_difference_is_still_named() -> None:
    ledger = {
        TEST_REPAIRS_KEY: _record(
            at_baseline=[TEST, "mod-b"], new=[], split={"untouched_baseline": ["mod-b"]}
        )
    }
    cell = failed_tests_cell(_data(5), ledger)
    assert cell == (
        "2 (2 at baseline, 0 new; the integration report counts 5 - a difference of 3 not "
        "explained by the 1 module that does not compile, counted here as one failed test each "
        "(`mod-b`))"
    )


def test_a_difference_with_no_module_counted_keeps_the_cell() -> None:
    """A report that leaves the baseline's failures out differs with no module in it: the cell is
    the classification's; the dump carries the difference."""
    ledger = {TEST_REPAIRS_KEY: _record(at_baseline=[TEST], new=[], split={})}
    assert failed_tests_cell(_data(4), ledger) == "1 (1 at baseline, 0 new)"
    assert failed_tests_cell({"tests_failed": None}, ledger) == "1 (1 at baseline, 0 new)"


# --- the dump -------------------------------------------------------------------------------------


def _found(tmp_path: Path, record: dict[str, Any], reported: int) -> dict[str, Any]:
    event = {"node": "test_repairs", "phase": "done", **record}
    x_dir = tmp_path / "x"
    role = x_dir / "agents" / flow_facts.INTEGRATION_DIRS[0]
    role.mkdir(parents=True)
    (role / "output.json").write_text(
        json.dumps({"ok": True, "artifact": _data(reported)}), encoding="utf-8"
    )
    found = flow_facts._integration(x_dir, [event])
    assert found is not None
    return found


def test_the_dumps_two_figures_agree_or_carry_the_reason(tmp_path: Path) -> None:
    record = _record(at_baseline=[TEST, "mod-b"], new=[], split={"untouched_baseline": ["mod-b"]})
    found = _found(tmp_path / "differ", record, 1)
    assert (found["tests_failed"], found["tests_failed_reported"]) == (2, 1)
    assert found["tests_failed_difference"] == {
        "headline": 2,
        "reported": 1,
        "modules_counted": ["mod-b"],
        "reason": flow_facts.MODULES_COUNTED_REASON,
    }
    found = _found(tmp_path / "agree", record, 2)
    assert found["tests_failed"] == found["tests_failed_reported"] == 2
    assert found["tests_failed_difference"] is None
    found = _found(tmp_path / "other", _record(at_baseline=[TEST], new=[], split={}), 4)
    assert found["tests_failed_difference"] == {
        "headline": 1,
        "reported": 4,
        "modules_counted": [],
        "reason": flow_facts.DIFFERENCE_UNEXPLAINED_REASON,
    }


def test_the_dump_without_agents_carries_the_key(tmp_path: Path) -> None:
    event = {"node": "role", "role": min(flow_facts.INTEGRATION_ROLES), "phase": "start"}
    found = flow_facts._integration_from_trace([event], tmp_path)
    assert found is not None and found["tests_failed_difference"] is None
