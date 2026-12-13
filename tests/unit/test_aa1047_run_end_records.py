"""The run-end records of a run whose failing tests all predate it.

A re-issued `tasks.md` names its failures from the classification record when the integration
pass lists none, and the status headline keeps the build tool's state and says beside it that
the change added no failure.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autonomous_agent.config import Settings
from autonomous_agent.harness.abx_flow import _BUILD_LINE, _TESTS_FAILED, _TESTS_PASSED
from autonomous_agent.ledger import RunLedger, new_run, write_spec_artifact
from autonomous_agent.nodes.terminal import (
    ALL_PREDATING,
    BUILD_FAILED_COMPILED,
    BUILD_FAILED_NOT_COMPILED,
    BUILD_OK,
    INTEGRATION_PASS_LABEL,
    LEDGER_BUILD_STATE,
    NO_FAILURE_FROM_CHANGE,
    NOT_ITEMISED,
    SEE_STILL_FAILING,
    build_headline,
    build_run_report,
    classified_failures,
    failures_predating_the_run,
    reissue_tasks,
    reissue_tasks_document,
)
from autonomous_agent.nodes.test_preflight import (
    FAILING_NEW_KEY,
    NO_BASELINE_KEY,
    NO_BASELINE_REPOSITORIES_KEY,
    TEST_REPAIRS_KEY,
)

OLD = ["pkg.AlphaTest#one", "pkg.AlphaTest#two", "pkg.GammaTest#three"]
UNMEASURED = "scratch/orders: BetaTest#four - expected 1"
SAID = "scratch/orders: BetaTest#five - timeout; fails identically at the import commit"
FRESH = "pkg.DeltaTest#six - expected 2"

TASKS_MD = """# Tasks

- [x] 1. Add the endpoint

## Verification

**Built:** yes · **Tests run:** 78 · **Failed:** 0 · **Modules:** `billing-service`

**Still failing:** none

| Story | Built | Tests run | Failed | Repaired | Modules |
| --- | --- | --- | --- | --- | --- |
| S1 | ✓ | 78 | 0 | 0 | `billing-service` |

## Implementation

Nothing more.
"""


def _record(
    new: list[str] | None = None, *, no_baseline: list[str] | None = None
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "baseline_failing_now": list(OLD),
        FAILING_NEW_KEY: sorted(new or []),
        "source": "report",
    }
    if no_baseline:
        record[NO_BASELINE_KEY] = sorted(no_baseline)
        record[NO_BASELINE_REPOSITORIES_KEY] = ["orders"]
    return record


def _silent(**more: Any) -> dict[str, Any]:
    """A pass report of a build that exited non-zero and lists no failure."""
    return {
        "build_ok": False,
        "workspace_present": True,
        "compiled": True,
        "tests_passed": 78,
        "tests_failed": 0,
        "failures": [],
        **more,
    }


def _ledger(tmp_path: Path, record: dict[str, Any] | None = None) -> RunLedger:
    led = new_run(
        Settings.from_env(
            {"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path), "AA_IMPLEMENT_CODE": "1"}
        ),
        "r1",
    )
    if record is not None:
        led[TEST_REPAIRS_KEY] = record
    return led


def _section(text: str) -> str:
    return text.split("## Verification\n", 1)[1].split("\n## ", 1)[0]


def _header(data: dict[str, Any], record: Any) -> str:
    return _section(reissue_tasks(TASKS_MD, data, BUILD_FAILED_COMPILED, record) or "")


# --- the re-issued plan ---------------------------------------------------------------------


def test_a_silent_pass_takes_the_names_from_the_classification_record() -> None:
    header = _header(_silent(), _record())

    assert ALL_PREDATING == "{count} failed, all predating this run"
    assert header.lstrip("\n").startswith(
        f"{INTEGRATION_PASS_LABEL} {BUILD_FAILED_COMPILED} · **Tests run:** 78"
        " · **Failed:** 3 failed, all predating this run\n"
    )
    assert "**Still failing:** " + ", ".join(f"`{name}`" for name in OLD) in header
    assert NOT_ITEMISED not in header


def test_failures_without_a_baseline_or_said_to_fail_identically_predate_too() -> None:
    record = _record([UNMEASURED, SAID], no_baseline=[UNMEASURED])

    header = _header(_silent(), record)

    assert "**Failed:** 5 failed, all predating this run" in header
    assert (
        "`pkg.AlphaTest#one`" in header and "BetaTest#four" in header and "BetaTest#five" in header
    )


def test_a_new_failure_in_the_record_is_named_and_not_called_predating() -> None:
    header = _header(_silent(), _record([FRESH]))

    assert "all predating" not in header and NOT_ITEMISED not in header
    assert "**Failed:** 4\n" in header
    assert f"`{FRESH}`" in header


def test_the_names_of_the_pass_win_over_the_record() -> None:
    listed = _silent(tests_failed=1, failures=["the orders module did not link"])

    header = _header(listed, _record())

    assert "**Failed:** 1\n" in header
    assert "**Still failing:** `the orders module did not link`" in header
    assert "pkg.AlphaTest#one" not in header


def test_not_itemised_stays_only_when_neither_source_names_a_failure() -> None:
    empty = {"baseline_failing_now": [], FAILING_NEW_KEY: []}
    for record in (None, {}, empty, {"baseline_failing_now": list(OLD)}, "unreadable"):
        header = _header(_silent(), record)
        assert f"**Failed:** {NOT_ITEMISED}" in header, record
        assert f"**Still failing:** {NOT_ITEMISED}" in header, record
    assert reissue_tasks(TASKS_MD, _silent(), BUILD_FAILED_COMPILED) == reissue_tasks(
        TASKS_MD, _silent(), BUILD_FAILED_COMPILED, None
    )


def test_a_repository_row_the_pass_did_not_itemise_points_at_the_list() -> None:
    data = _silent(
        by_repository={
            "billing-service": {"build_ok": False, "tests_passed": 78, "tests_failed": 0},
            "orders": {"build_ok": True, "tests_passed": 0, "tests_failed": 0},
        }
    )

    header = _header(data, _record())

    assert SEE_STILL_FAILING == "see still failing"
    assert (
        f"| billing-service | failed | 78 | {SEE_STILL_FAILING} | {SEE_STILL_FAILING} |" in header
    )
    assert "| orders | ok | 0 | 0 | — |" in header
    assert NOT_ITEMISED not in header
    assert f"| billing-service | failed | 78 | {NOT_ITEMISED} | {NOT_ITEMISED} |" in _header(
        data, None
    )


def test_a_green_pass_never_reads_the_record() -> None:
    green = _silent(build_ok=True)

    assert reissue_tasks(TASKS_MD, green, BUILD_OK, _record()) == reissue_tasks(
        TASKS_MD, green, BUILD_OK
    )
    assert "**Failed:** 0" in _section(reissue_tasks(TASKS_MD, green, BUILD_OK, _record()) or "")


def test_the_re_issue_with_a_record_is_idempotent() -> None:
    once = reissue_tasks(TASKS_MD, _silent(), BUILD_FAILED_COMPILED, _record()) or ""

    assert reissue_tasks(once, _silent(), BUILD_FAILED_COMPILED, _record()) == once


def test_the_document_is_re_issued_from_the_ledgers_record(tmp_path: Path) -> None:
    led = _ledger(tmp_path, _record())
    write_spec_artifact(led, "tasks.md", TASKS_MD)

    assert reissue_tasks_document(led, _silent(), BUILD_FAILED_COMPILED) is True

    text = (Path(led["run_dir"]) / "tasks.md").read_text(encoding="utf-8")
    assert "**Failed:** 3 failed, all predating this run" in text
    assert NOT_ITEMISED not in text


def test_the_two_readers_of_the_record_never_raise() -> None:
    for record in (None, "x", [], {"baseline_failing_now": 3, FAILING_NEW_KEY: None}):
        assert classified_failures(record) == []
        assert failures_predating_the_run({}, record) == 0
    assert classified_failures(_record([FRESH])) == [*OLD, FRESH]
    assert failures_predating_the_run(_silent(), _record()) == 3
    assert failures_predating_the_run(_silent(), _record([FRESH])) == 0
    assert (
        failures_predating_the_run(_silent(), {"baseline_failing_now": [], FAILING_NEW_KEY: []})
        == 0
    )


# --- the status headline --------------------------------------------------------------------


def test_the_build_cell_says_the_change_added_no_failure(tmp_path: Path) -> None:
    state, cells, _notes = build_headline(_silent(), _ledger(tmp_path, _record()))

    assert NO_FAILURE_FROM_CHANGE == "no failure from this change ({count} predate the run)"
    assert state == BUILD_FAILED_COMPILED, "the state is the build tool's"
    assert cells.startswith(
        " · **Build:** failed (compiled) - no failure from this change (3 predate the run)"
        " · **Tests passed:** 78 · **Tests failed:** 3 (3 at baseline, 0 new)"
    )


def test_no_baseline_and_said_by_the_pass_count_as_predating(tmp_path: Path) -> None:
    record = _record([UNMEASURED, SAID], no_baseline=[UNMEASURED])

    _state, cells, _notes = build_headline(_silent(), _ledger(tmp_path, record))

    assert (
        "**Build:** failed (compiled) - no failure from this change (5 predate the run) ·" in cells
    )


def test_a_new_failure_keeps_the_bare_state(tmp_path: Path) -> None:
    _state, cells, _notes = build_headline(_silent(), _ledger(tmp_path, _record([FRESH])))

    assert cells.startswith(" · **Build:** failed (compiled) · **Tests passed:**")


def test_a_run_without_a_record_or_without_a_failure_keeps_the_bare_state(tmp_path: Path) -> None:
    empty = {"baseline_failing_now": [], FAILING_NEW_KEY: []}
    for record in (None, empty):
        _state, cells, _notes = build_headline(
            _silent(), _ledger(tmp_path / str(bool(record)), record)
        )
        assert cells.startswith(" · **Build:** failed (compiled) · **Tests passed:**"), record


def test_only_a_build_that_compiled_and_failed_gains_the_words(tmp_path: Path) -> None:
    green = _silent(build_ok=True)
    state, cells, _notes = build_headline(green, _ledger(tmp_path / "a", _record()))
    assert "no failure from this change" not in cells

    broken = _silent(compiled=False)
    state, cells, _notes = build_headline(broken, _ledger(tmp_path / "b", _record()))
    assert state == BUILD_FAILED_NOT_COMPILED and "no failure from this change" not in cells


def test_a_report_counting_more_than_the_record_holds_keeps_the_bare_state(tmp_path: Path) -> None:
    more = _silent(tests_failed=7)

    _state, cells, _notes = build_headline(more, _ledger(tmp_path, _record()))

    assert "no failure from this change" not in cells


def test_the_harness_still_reads_the_headline(tmp_path: Path) -> None:
    _state, cells, _notes = build_headline(_silent(), _ledger(tmp_path, _record()))
    line = f"**Mode:** implemented{cells}"

    build = _BUILD_LINE.search(line)
    assert build is not None
    assert build["build"].strip().startswith(BUILD_FAILED_COMPILED)
    assert "·" not in build["build"]
    passed, failed = _TESTS_PASSED.search(line), _TESTS_FAILED.search(line)
    assert passed is not None and passed["n"] == "78"
    assert failed is not None and failed["n"] == "3"


async def test_the_status_page_and_the_plan_agree(tmp_path: Path) -> None:
    led = _ledger(tmp_path, _record())
    write_spec_artifact(led, "tasks.md", TASKS_MD)

    await build_run_report(led).invoke_async(json.dumps(_silent()), led)

    status = (Path(led["run_dir"]) / "status.md").read_text(encoding="utf-8")
    plan = (Path(led["run_dir"]) / "tasks.md").read_text(encoding="utf-8")
    assert (
        "**Build:** failed (compiled) - no failure from this change (3 predate the run) ·" in status
    )
    assert f"{INTEGRATION_PASS_LABEL} failed (compiled) · **Tests run:** 78" in plan
    assert "**Failed:** 3 failed, all predating this run" in plan
    assert led[LEDGER_BUILD_STATE] == BUILD_FAILED_COMPILED
