"""A failure in a repository the preflight did not measure is never reported as new.

The integration pass files such a failure under its repository with a remark before the colon
(`scratch/<repo> (pre-existing, …): Class.method:line …`). The line is read as a failure of that
repository - not as a module that does not compile - and the pass's words for a failure it saw
before the change count as predating. A status page with a classification does not say that
nothing records what failed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.nodes.terminal import (
    TEST_REPAIRS_KEY,
    build_headline,
    failed_tests_cell,
    predating_failures,
)
from autonomous_agent.nodes.test_preflight import (
    _module_of,
    lead_repository,
    without_baseline,
)
from tests.unit.test_aa1041_run_end_records_read_plainly import _data, _record

REMARKED = [
    "scratch/orders (pre-existing, identical on the HEAD~1 export): LedgerTest.testOpen:197 wanted",
    "scratch/orders (pre-existing, not on the preflight list): LedgerTest.testClose:80 » NullPointer",
]


def _workspace(tmp_path: Path) -> Path:
    (tmp_path / "scratch" / "orders").mkdir(parents=True)
    return tmp_path


@pytest.mark.parametrize("entry", REMARKED)
def test_a_remark_before_the_colon_keeps_the_repository(entry: str, tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    assert lead_repository(entry, workspace) == "orders"
    assert _module_of(entry, workspace) is None


def test_a_module_entry_is_still_a_module(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    assert _module_of("scratch/orders does not compile: cannot find symbol", workspace) == (
        "scratch/orders"
    )
    assert _module_of("scratch/orders", workspace) == "scratch/orders"


def test_such_failures_have_no_baseline_when_the_repository_was_not_measured(
    tmp_path: Path,
) -> None:
    workspace = _workspace(tmp_path)
    entries, repositories = without_baseline(REMARKED, ["billing"], workspace)
    assert entries == sorted(REMARKED) and repositories == ["orders"]
    assert without_baseline(REMARKED, ["orders"], workspace) == ([], [])


@pytest.mark.parametrize(
    "entry",
    [
        *REMARKED,
        "scratch/orders: LedgerTest#open - expected 1 (also fails on HEAD~1)",
        "scratch/orders: LedgerTest#open - timeout (pre-existing)",
        "scratch/orders: LedgerTest#open - identical on the import commit",
        "scratch/orders: LedgerTest#open - fails identically at the import commit",
    ],
)
def test_the_words_of_the_pass_for_an_earlier_failure_count_as_predating(entry: str) -> None:
    record = _record([entry])
    assert predating_failures(_data([entry]), record) == [entry]


@pytest.mark.parametrize(
    "entry",
    [
        "scratch/orders: LedgerTest#open - expected 1",
        "scratch/orders: LedgerTest#open - the existing check now fails",
        "scratch/orders: LedgerTest#open - not pre-existing: introduced by the new field",
    ],
)
def test_other_words_do_not(entry: str) -> None:
    assert predating_failures(_data([entry]), _record([entry])) == []


def test_the_headline_counts_none_of_them_new() -> None:
    ledger: dict[str, Any] = {TEST_REPAIRS_KEY: _record(REMARKED)}
    data = _data(REMARKED)
    cell = failed_tests_cell(data, ledger)
    assert cell == "5 (all predate this run: 3 at baseline, 2 no baseline)"
    _state, cells, _notes = build_headline(data, ledger)
    assert " new" not in cells


def test_a_classified_page_does_not_say_nothing_records_what_failed() -> None:
    data = _data(REMARKED, workspace_present=True)
    _state, _cells, notes = build_headline(data, {TEST_REPAIRS_KEY: _record(REMARKED)})
    text = "\n".join(notes)
    assert "not a compilation failure" in text
    assert "does not say which" not in text
    _state, _cells, bare = build_headline(data, {})
    assert "does not say which" in "\n".join(bare)
