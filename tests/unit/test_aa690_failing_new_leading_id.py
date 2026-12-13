"""A failure is at the baseline by its leading test id, not by a substring.

A new failure whose text cites a baseline-failing test id - "the stray state comes from
`OtherTest#two`" - stays in `failing_new`: the match is on the id the failure line starts with.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent.contracts import IntegrationReport
from autonomous_agent.nodes.terminal import failed_tests_cell
from autonomous_agent.nodes.test_preflight import (
    FAILING_NEW_KEY,
    TEST_REPAIRS_KEY,
    Baseline,
    classify_after_build,
    leading_test_id,
)

KNOWN = "OtherTest#two"
NEW_CITING = (
    f"AlphaTest#one (mod-a) - misplaced matcher detected at OtherTest.two(OtherTest.java:7); the "
    f"stray matcher comes from the baseline-failing {KNOWN} and surfaces in the next test"
)
KNOWN_LINE = f"{KNOWN} (mod-a) - boom"


def _record(tmp_path: Path, failures: list[str], *, failed: list[str]) -> tuple[Any, Any]:
    workspace = tmp_path / "runs" / "r1" / "workspace"
    workspace.mkdir(parents=True)
    ledger: dict[str, Any] = {
        "run_id": "r1",
        "run_dir": str(workspace.parent),
        "workspace": str(workspace),
        "implement_code": True,
    }
    model = IntegrationReport(
        build_ok=False,
        compiled=True,
        workspace_present=True,
        tests_passed=10,
        tests_failed=2,
        baseline_failing=[KNOWN],
        failures=failures,
        status_markdown="x",
    )
    classify_after_build(
        ledger,
        Baseline(failed=failed, source="report"),
        SimpleNamespace(structured_output=model),
        newer_than=None,
        parse=lambda *_a, **_k: {},
    )
    return ledger, model.model_dump()


def test_a_new_failure_citing_a_baseline_id_stays_new(tmp_path: Path) -> None:
    ledger, data = _record(tmp_path, [NEW_CITING, KNOWN_LINE], failed=[KNOWN])
    record = ledger[TEST_REPAIRS_KEY]
    assert record[FAILING_NEW_KEY] == [NEW_CITING]
    assert record["baseline_failing_now"] == [KNOWN]
    # The headline's total is the report's own `tests_failed`.
    assert failed_tests_cell(data, ledger) == "2 (1 at baseline, 1 new)"
    assert data["tests_failed"] == 2


def test_a_qualified_baseline_id_matches_its_short_leading_id(tmp_path: Path) -> None:
    ledger, _data = _record(tmp_path, [NEW_CITING, KNOWN_LINE], failed=[f"pkg.sub.{KNOWN}"])
    assert ledger[TEST_REPAIRS_KEY][FAILING_NEW_KEY] == [NEW_CITING]
    # ... and a class that merely ends with the same letters is another test.
    ledger, _data = _record(tmp_path / "b", [KNOWN_LINE], failed=[f"pkg.Another{KNOWN}"])
    assert ledger[TEST_REPAIRS_KEY][FAILING_NEW_KEY] == [KNOWN_LINE]


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("AlphaTest#one (mod-a) - boom", "AlphaTest#one"),
        ("`pkg.AlphaTest#one`: boom", "pkg.AlphaTest#one"),
        ("- AlphaTest#one[1], then more", "AlphaTest#one[1]"),
        ("repo-a::suite one::does a thing - boom", "repo-a::suite one::does a thing"),
        ("mod-b: module does not compile", "mod-b"),
        ("   ", ""),
    ],
)
def test_the_leading_id_of_a_failure_line(line: str, expected: str) -> None:
    assert leading_test_id(line) == expected
