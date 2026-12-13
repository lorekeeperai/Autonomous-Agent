"""The status page counts the tests that still fail against the tests of the baseline.

The classification's `baseline_failing_now` holds the baseline test ids and each module that did
not compile before the run (counted as one failure); an integration report's `baseline_failing`
may hold module lines, sentences and lines of the form `<class> (<n>)`. The sentence counts tests
against tests and names the modules apart; the classification records what the report's list
holds, by unit.
"""

from __future__ import annotations

from typing import Any

from autonomous_agent.nodes.terminal import _test_repair_lines
from autonomous_agent.nodes.test_preflight import (
    BASELINE_KEY,
    REPORTED_UNITS_KEY,
    TEST_REPAIRS_KEY,
    Baseline,
    reported_units,
)

TESTS = [f"alpha.service.AlphaServiceTest#case{n}" for n in range(4)] + [
    "beta.web.BetaControllerTest#lists",
    "beta.web.BetaControllerTest#pages",
]


def _ledger(still: list[str], **record: Any) -> dict[str, Any]:
    baseline = Baseline(
        failed=TESTS, tests_total=40, source="surefire", modules_not_compiling=["svc-gamma"]
    )
    return {
        BASELINE_KEY: baseline.as_dict(),
        TEST_REPAIRS_KEY: {
            "related": [],
            "unrelated": [],
            "incidental": [],
            "declared": [],
            "baseline_failing_now": still,
            "integration_report": "present",
            **record,
        },
    }


def test_a_module_that_does_not_compile_is_not_counted_among_the_tests() -> None:
    line = _test_repair_lines(_ledger([*TESTS, "svc-gamma"]))[-1]  # type: ignore[arg-type]
    assert "6 of the 6 pre-existing failures still fail" in line
    assert "7 of the 6" not in line
    assert "1 module that did not compile before the run still does not (`svc-gamma`)" in line
    assert "counted as one failed test" in line


def test_without_a_module_the_sentence_is_the_one_it_was() -> None:
    line = _test_repair_lines(_ledger(TESTS[:5], related=[TESTS[5]]))[-1]  # type: ignore[arg-type]
    assert line.endswith("5 of the 6 pre-existing failures still fail.")
    assert "module" not in line


def test_the_units_of_a_report_list_are_told_apart() -> None:
    entries = [
        "svc-gamma (module does not compile: Source option 7 is no longer supported.)",
        "All 6 tests on the PREFLIGHT_FAILED_TESTS list still fail; none now passes. Counts per class:",
        "alpha.service.AlphaServiceTest (4)",
        "beta.web.BetaControllerTest (2)",
    ]
    units = reported_units(entries, TESTS, ["svc-gamma"])
    assert units == {"entries": 4, "tests": 0, "classes": 2, "modules": 1, "other": 1}
    by_id = reported_units([*TESTS, "- `svc-gamma`"], TESTS, ["svc-gamma"])
    assert by_id == {"entries": 7, "tests": 6, "classes": 0, "modules": 1, "other": 0}
    assert reported_units([], TESTS, []) == {
        "entries": 0,
        "tests": 0,
        "classes": 0,
        "modules": 0,
        "other": 0,
    }


def test_a_report_list_that_is_not_test_ids_is_named_by_its_units() -> None:
    units = {"entries": 4, "tests": 0, "classes": 2, "modules": 1, "other": 1}
    line = _test_repair_lines(  # type: ignore[arg-type]
        _ledger([*TESTS, "svc-gamma"], **{REPORTED_UNITS_KEY: units})
    )[-1]
    assert "The integration report's own `baseline_failing` holds 4 entries" in line
    assert "2 classes, 1 module, 1 other line and no test id" in line
    assert "not a count of tests" in line
    # A list of test ids (and the module) needs no such sentence.
    plain = {"entries": 7, "tests": 6, "classes": 0, "modules": 1, "other": 0}
    line = _test_repair_lines(  # type: ignore[arg-type]
        _ledger([*TESTS, "svc-gamma"], **{REPORTED_UNITS_KEY: plain})
    )[-1]
    assert "baseline_failing" not in line
