"""The run-end records read plainly.

The fulfilment section of the re-issued `requirements.md` lists a requirement's summary and only
the criteria that are not reported done; the status page's traceability section keeps every
criterion. A headline whose failing tests all predate the run says so, and a failure the
integration pass itself reports as failing identically at the import commit is never called new.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autonomous_agent.config import Settings
from autonomous_agent.harness.abx_flow import _TESTS_FAILED, _TESTS_PASSED
from autonomous_agent.ledger import RunLedger, append_trace, new_run, write_artifact
from autonomous_agent.nodes.terminal import (
    EVERY_OTHER_DONE,
    FULFILMENT_BY_CRITERION_HEADING,
    NOT_COVERED,
    NOT_DEMONSTRATED,
    annotate_requirements_document,
    build_headline,
    build_run_report,
    failed_tests_cell,
    predating_failures,
)
from autonomous_agent.nodes.test_preflight import (
    FAILING_NEW_KEY,
    NO_BASELINE_KEY,
    NO_BASELINE_REPOSITORIES_KEY,
    TEST_REPAIRS_KEY,
)

LATENCY = "WHEN an order is submitted, THE Service SHALL answer within 200 ms."
PLAIN = "WHEN an order is submitted, THE Service SHALL store it."
REJECT = "THE Service SHALL reject an order without a customer."
AUDIT = "THE Service SHALL record who submitted the order."


def _ledger(tmp_path: Path) -> RunLedger:
    return new_run(
        Settings.from_env(
            {"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path), "AA_IMPLEMENT_CODE": "1"}
        ),
        "r1",
    )


def _task(tid: str, title: str, reqs: list[str], *, done: bool = True) -> dict[str, object]:
    return {
        "id": tid,
        "title": title,
        "requirement_ids": reqs,
        "story_ids": [],
        "done": done,
        "optional": False,
    }


def _run(
    tmp_path: Path, criteria: dict[str, list[str]], tasks: list[dict[str, object]]
) -> RunLedger:
    led = _ledger(tmp_path)
    led["requirements"] = [
        {"id": rid, "statement": f"Requirement {rid}", "acceptance_criteria": list(texts)}
        for rid, texts in criteria.items()
    ]
    append_trace(
        led,
        {
            "node": "req_gate",
            "phase": "exit",
            "status": "validated",
            "requirement_ids": list(criteria),
        },
    )
    append_trace(led, {"node": "design_gate", "phase": "exit", "stories": {}})
    append_trace(
        led,
        {
            "node": "task_gate",
            "phase": "exit",
            "tasks": tasks,
            "implemented": True,
            "implementation": None,
            "unverified": {},
            "deviations": [],
        },
    )
    body = ["# Requirements Document", ""]
    for rid in criteria:
        body += [f"### Requirement {rid}: Orders", "", "#### Acceptance Criteria", "", "1. x", ""]
    write_artifact(led, "requirements.md", "\n".join(body))
    return led


def _mixed(tmp_path: Path) -> RunLedger:
    """R1: two criteria done, one not demonstrated, one planned, one not covered; R2: all done."""
    return _run(
        tmp_path,
        {"R1": [PLAIN, REJECT, LATENCY, AUDIT, PLAIN], "R2": [PLAIN, REJECT]},
        [
            _task("T1", "Build the order flow", ["R1.1", "R1.2", "R1.3"]),
            _task("T2", "Record the submitter", ["R1.4"], done=False),
            _task("T3", "Store and reject", ["R2.1", "R2.2"]),
        ],
    )


def _requirements_md(led: RunLedger) -> str:
    return (Path(led["run_dir"]) / "requirements.md").read_text(encoding="utf-8")


def _fulfilment(led: RunLedger) -> str:
    return _requirements_md(led).split("\n## Fulfilment\n", 1)[1]


# --- the fulfilment section of `requirements.md` --------------------------------------------------


def test_the_section_prints_one_summary_line_per_requirement(tmp_path: Path) -> None:
    led = _mixed(tmp_path)
    assert annotate_requirements_document(led) == ["R1", "R2"]
    section = _fulfilment(led)
    r1 = "2 of 5 criteria reported done, 1 planned, not implemented, 1 not demonstrated, 1 not covered"
    assert f"| R1 — Orders | — | {r1} |" in section
    assert "| R2 — Orders | — | 2 of 2 criteria reported done |" in section


def test_the_section_rows_only_the_criteria_that_are_not_reported_done(tmp_path: Path) -> None:
    led = _mixed(tmp_path)
    annotate_requirements_document(led)
    section = _fulfilment(led)
    assert f"| R1.3 — {LATENCY} | T1 (done) | {NOT_DEMONSTRATED} |" in section
    assert f"| R1.4 — {AUDIT} | T2 (planned) | planned, not implemented (1 task) |" in section
    assert f"| R1.5 — {PLAIN} | — | {NOT_COVERED} |" in section
    for done in ("R1.1", "R1.2", "R2.1", "R2.2"):
        assert f"| {done} — " not in section
    assert "| reported done (" not in section


def test_a_partly_implemented_criterion_keeps_its_row(tmp_path: Path) -> None:
    led = _run(
        tmp_path,
        {"R1": [PLAIN]},
        [_task("T1", "Store", ["R1.1"]), _task("T2", "Index", ["R1.1"], done=False)],
    )
    annotate_requirements_document(led)
    assert "| partly implemented (1 of 2 tasks reported done) |" in _fulfilment(led)


def test_the_section_ends_by_saying_every_other_criterion_is_reported_done(
    tmp_path: Path,
) -> None:
    led = _mixed(tmp_path)
    annotate_requirements_document(led)
    annotate_requirements_document(led)
    document = _requirements_md(led)
    assert EVERY_OTHER_DONE == "Every other criterion is reported done."
    assert document.rstrip("\n").endswith(EVERY_OTHER_DONE)
    assert document.count(EVERY_OTHER_DONE) == 1, "re-issued, not stacked"


def test_a_run_without_recorded_criteria_has_no_closing_sentence(tmp_path: Path) -> None:
    led = _mixed(tmp_path)
    del led["requirements"]
    annotate_requirements_document(led)
    section = _fulfilment(led)
    assert EVERY_OTHER_DONE not in section
    assert "| R1 — Orders | T1 (done), T2 (planned) |" in section


async def test_the_status_page_keeps_the_full_table_under_traceability(tmp_path: Path) -> None:
    led = _mixed(tmp_path)
    await build_run_report(led).invoke_async("{}", led)
    status = (Path(led["run_dir"]) / "status.md").read_text(encoding="utf-8")
    traceability = status.split("## Traceability\n", 1)[1].split("\n## ", 1)[0]
    assert FULFILMENT_BY_CRITERION_HEADING in traceability
    table = traceability.split(FULFILMENT_BY_CRITERION_HEADING, 1)[1]
    for criterion in ("R1.1", "R1.2", "R1.3", "R1.4", "R1.5", "R2.1", "R2.2"):
        assert table.count(f"| {criterion} — ") == 1
    assert f"| R1.1 — {PLAIN} | T1 (done) | reported done (1 of 1 task) |" in table
    assert f"| R1.3 — {LATENCY} | T1 (done) | {NOT_DEMONSTRATED} |" in table
    assert "| R2 | — | 2 of 2 criteria reported done |" in table
    assert EVERY_OTHER_DONE not in status
    # The deliverable carries the compact section of the same join.
    assert "| R1.1 — " not in _fulfilment(led) and "| R1.5 — " in _fulfilment(led)


async def test_a_run_without_recorded_criteria_adds_no_table_to_the_status_page(
    tmp_path: Path,
) -> None:
    led = _mixed(tmp_path)
    del led["requirements"]
    await build_run_report(led).invoke_async("{}", led)
    status = (Path(led["run_dir"]) / "status.md").read_text(encoding="utf-8")
    assert FULFILMENT_BY_CRITERION_HEADING not in status


# --- the failed-tests cell ------------------------------------------------------------------------

OLD = ["pkg.AlphaTest#one", "pkg.AlphaTest#two", "pkg.GammaTest#three"]
SAME_A = "scratch/orders: BetaTest#four - expected 1 (fails the same way at HEAD~1)"
SAME_B = "scratch/orders: BetaTest#five - timeout; fails identically at the import commit"
FRESH = "pkg.DeltaTest#six - expected 2"


def _record(new: list[str], *, no_baseline: list[str] | None = None) -> dict[str, Any]:
    record: dict[str, Any] = {
        "baseline_failing_now": list(OLD),
        FAILING_NEW_KEY: sorted(new),
        "source": "report",
    }
    if no_baseline:
        record[NO_BASELINE_KEY] = sorted(no_baseline)
        record[NO_BASELINE_REPOSITORIES_KEY] = ["orders"]
    return record


def _data(failures: list[str], **more: Any) -> dict[str, Any]:
    return {
        "build_ok": False,
        "compiled": True,
        "tests_passed": 40,
        "tests_failed": len(failures),
        "failures": failures,
        **more,
    }


def test_failures_that_all_predate_the_run_say_so(tmp_path: Path) -> None:
    ledger = {TEST_REPAIRS_KEY: _record([SAME_A, SAME_B], no_baseline=[SAME_A, SAME_B])}
    data = _data([SAME_A, SAME_B])
    cell = failed_tests_cell(data, ledger)
    assert cell == "5 (all predate this run: 3 at baseline, 2 no baseline)"
    _state, cells, notes = build_headline(data, ledger)
    assert f"**Tests failed:** {cell}" in cells
    assert "new" not in cells
    assert not any(" new" in note for note in notes if "not as new" not in note)
    assert not any("Failure counts differ" in note for note in notes)
    assert "not classified" not in cells


def test_a_failure_said_to_fail_identically_predates_the_run_without_a_baseline(
    tmp_path: Path,
) -> None:
    # The classification filed both as new: the preflight held nothing for their repository
    # and the record does not say so.
    record = _record([SAME_A, SAME_B])
    data = _data([SAME_A, SAME_B])
    assert predating_failures(data, record) == sorted([SAME_A, SAME_B])
    assert failed_tests_cell(data, {TEST_REPAIRS_KEY: record}) == (
        "5 (all predate this run: 3 at baseline, 2 no baseline)"
    )


def test_a_recorded_test_id_is_matched_to_the_line_of_the_pass(tmp_path: Path) -> None:
    record = _record(["pkg.BetaTest#four", "pkg.BetaTest#five"])
    record["source"] = "surefire"
    by_repository = {
        "orders": {"build_ok": False, "tests_failed": 1, "failures": [SAME_B]},
    }
    data = _data([SAME_A], by_repository=by_repository)
    assert predating_failures(data, record) == ["pkg.BetaTest#five", "pkg.BetaTest#four"]
    assert "all predate this run" in failed_tests_cell(data, {TEST_REPAIRS_KEY: record})


def test_a_new_failure_beside_them_is_still_counted_new(tmp_path: Path) -> None:
    ledger = {TEST_REPAIRS_KEY: _record([SAME_A, FRESH], no_baseline=[SAME_A])}
    data = _data([SAME_A, FRESH])
    assert failed_tests_cell(data, ledger) == "5 (3 at baseline, 1 new, 1 no baseline)"
    ledger = {TEST_REPAIRS_KEY: _record([SAME_A, FRESH])}
    assert failed_tests_cell(data, ledger) == "5 (3 at baseline, 1 new, 1 no baseline)"


def test_a_failure_without_a_baseline_and_without_the_pass_saying_so_is_not_predating(
    tmp_path: Path,
) -> None:
    plain = "scratch/orders: BetaTest#four - expected 1"
    ledger = {TEST_REPAIRS_KEY: _record([plain], no_baseline=[plain])}
    data = _data([plain])
    assert failed_tests_cell(data, ledger) == "4 (3 at baseline, 0 new, 1 no baseline)"
    notes = build_headline(data, ledger)[2]
    assert any("nothing says whether" in note for note in notes)


def test_the_status_page_says_why_they_predate_the_run(tmp_path: Path) -> None:
    ledger = {TEST_REPAIRS_KEY: _record([SAME_A, SAME_B], no_baseline=[SAME_A, SAME_B])}
    notes = build_headline(_data([SAME_A, SAME_B]), ledger)[2]
    note = next(n for n in notes if n.startswith("**Predating this run:"))
    assert "2 failing tests" in note and "integration pass" in note and "`orders`" in note
    assert not any("nothing says whether" in n for n in notes)


def test_a_headline_with_nothing_said_reads_as_before(tmp_path: Path) -> None:
    ledger = {TEST_REPAIRS_KEY: _record([FRESH])}
    assert failed_tests_cell(_data([FRESH]), ledger) == "4 (3 at baseline, 1 new)"
    ledger = {TEST_REPAIRS_KEY: _record([])}
    assert failed_tests_cell(_data([]), ledger) == "3 (3 at baseline, 0 new)"
    # Unreadable report fields cost nothing.
    odd = {"tests_failed": 1, "failures": "x", "by_repository": [1]}
    assert failed_tests_cell(odd, {TEST_REPAIRS_KEY: _record([FRESH])}) == (
        "4 (3 at baseline, 1 new)"
    )
    assert predating_failures(odd, None) == []


def test_the_harness_reads_the_counts_back_from_the_headline(tmp_path: Path) -> None:
    ledger = {TEST_REPAIRS_KEY: _record([SAME_A, SAME_B], no_baseline=[SAME_A, SAME_B])}
    cells = build_headline(_data([SAME_A, SAME_B]), ledger)[1]
    assert _TESTS_PASSED.search(cells)["n"] == "40"
    assert _TESTS_FAILED.search(cells)["n"] == "5"


async def test_the_status_page_carries_the_headline(tmp_path: Path) -> None:
    led = _mixed(tmp_path)
    led[TEST_REPAIRS_KEY] = _record([SAME_A, SAME_B], no_baseline=[SAME_A, SAME_B])
    await build_run_report(led).invoke_async(json.dumps(_data([SAME_A, SAME_B])), led)
    status = (Path(led["run_dir"]) / "status.md").read_text(encoding="utf-8")
    assert "**Tests failed:** 5 (all predate this run: 3 at baseline, 2 no baseline)" in status
