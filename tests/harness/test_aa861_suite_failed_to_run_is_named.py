"""A suite the gate could not run, reported green by the arm, is named.

Arm X's ``baseline_repairs.verified_green_by`` names a gate row when a failing id's *test name*
stands on a line the patch adds. A file the runner could not load or compile has no test name - its
one failing id is the runner's suite-level entry (``<row>::<file>::Test suite failed to run``) - so
such an id is placed by its *file*: a file of the row's tree the patch adds or changes. The entry
names the file, says ``kind: failed_to_run`` (``tests_failed`` for the per-test entry), and the
report's cell words it. A record, not a verdict.

No model, no docker.
"""

from __future__ import annotations

import json
from typing import Any

from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness import flow_facts
from autonomous_agent.harness.abx_harness import Trial
from autonomous_agent.harness.test_repairs import (
    KIND_FAILED_TO_RUN,
    KIND_TESTS_FAILED,
    VERIFIED_GREEN_KEY,
    _record_verified_green,
    record_test_repairs,
)
from autonomous_agent.nodes.test_preflight import TEST_REPAIRS_KEY
from tests.harness.recorded_runs import measure, sweep, sweep_journal_rows

SUITE = "test/unit/widget.test.ts"
SUITE_ID = f"svc-a::{SUITE}::Test suite failed to run"
ADDED = "svc-a::Widget schema::resolves the widget of a customer"
OLD_SUITE_ID = "svc-a::test/unit/legacy.test.ts::Test suite failed to run"
PATCH = """\
diff --git a/svc-a/src/schema/Widget.ts b/svc-a/src/schema/Widget.ts
--- a/svc-a/src/schema/Widget.ts
+++ b/svc-a/src/schema/Widget.ts
@@ -1,1 +1,2 @@
 export const widget = 1
+export const gadget = t.bigInt('gadgetId')
diff --git a/svc-a/test/unit/widget.test.ts b/svc-a/test/unit/widget.test.ts
new file mode 100644
--- /dev/null
+++ b/svc-a/test/unit/widget.test.ts
@@ -0,0 +1,4 @@
+describe('Widget schema', () => {
+  it('resolves the widget of a customer', async () => {
+  })
+})
diff --git a/svc-b/test/unit/widget.test.ts b/svc-b/test/unit/widget.test.ts
new file mode 100644
--- /dev/null
+++ b/svc-b/test/unit/widget.test.ts
@@ -0,0 +1,1 @@
+describe('Other', () => {})
diff --git a/svc-a/test/unit/removed.test.ts b/svc-a/test/unit/removed.test.ts
deleted file mode 100644
--- a/svc-a/test/unit/removed.test.ts
+++ /dev/null
@@ -1,1 +0,0 @@
-describe('Removed', () => {})
"""


def _record(**extra: Any) -> dict[str, Any]:
    return {
        "related": [],
        "unrelated": [],
        "incidental": [],
        "declared": [],
        "build_files": [],
        "baseline_failing_now": [],
        "failing_new": [],
        "source": "report",
        "integration_report": "present",
        **extra,
    }


def _green(scope: str, **extra: Any) -> dict[str, Any]:
    return {
        "built": True,
        "tests_run": 5,
        "tests_failed": 0,
        "failing": [],
        "module_scope": [scope],
        **extra,
    }


def _x(
    rows: dict[str, Any],
    *,
    verification: dict[str, Any] | None = None,
    record: dict[str, Any] | None = None,
) -> Trial:
    trial = Trial(task_id="t", arm="x", trial=1, status="ok")
    trial.score.gate_ran = True
    trial.score.detail["gate"] = {
        "ran": True,
        "regressions": [],
        "newly_passing": [],
        "by_service": rows,
    }
    before = (trial.status, trial.score.gate_ran, trial.score.no_regressions)
    ledger: dict[str, Any] = {TEST_REPAIRS_KEY: record if record is not None else _record()}
    if verification is not None:
        ledger["developer_fan_out"] = {"verification": verification}
    record_test_repairs(trial, stream=None, ledger=ledger, diff=PATCH)
    assert (trial.status, trial.score.gate_ran, trial.score.no_regressions) == before
    row = Trial.from_dict(json.loads(json.dumps(trial.as_dict())))
    assert row.baseline_repairs == trial.baseline_repairs
    return trial


def _suite_row(**extra: Any) -> dict[str, Any]:
    return {
        "built": "failure",
        "compiled": True,
        "tests": 2,
        "failures": 1,
        "regressions": [],
        "failure_class": "compile",
        "failing_ids": [SUITE_ID],
        **extra,
    }


def test_a_suite_that_failed_to_run_with_a_green_integration_report_yields_one_entry() -> None:
    rows = {"svc-a": _suite_row()}
    trial = _x(rows, verification={"S-1": _green("scratch/svc-a"), "S-2": _green("svc-b")})
    assert trial.baseline_repairs[VERIFIED_GREEN_KEY] == [
        {
            "row": "svc-a",
            "kind": KIND_FAILED_TO_RUN,
            "failing_added": [SUITE],
            "failing_added_count": 1,
            "ids_from": "failing_ids",
            "by": ["child S-1", "integration pass"],
        }
    ]
    assert KIND_FAILED_TO_RUN == "failed_to_run"
    assert rows["svc-a"]["verified_green_by"] == ["child S-1", "integration pass"]
    cell = abx_benchmark._baseline_repairs_cell(trial)
    assert (
        "gate disagrees with the arm's own reports: `svc-a` — 1 suite the patch adds or changes "
        "failed to run (`test/unit/widget.test.ts`), reported green by child S-1, integration pass"
        in cell
    )
    facts = flow_facts._repairs_facts(trial.baseline_repairs)
    assert facts is not None and facts["counts"]["verified_green_by"] == 1
    assert facts["counts"]["verified_green_failed_to_run"] == 1


def test_a_row_failing_both_ways_carries_one_entry_per_kind() -> None:
    rows = {"svc-a": _suite_row(failures=2, failing_ids=[ADDED, SUITE_ID])}
    trial = _x(rows, verification={"S-1": _green("svc-a")})
    entries = trial.baseline_repairs[VERIFIED_GREEN_KEY]
    assert [(e["kind"], e["failing_added"]) for e in entries] == [
        (KIND_TESTS_FAILED, [ADDED]),
        (KIND_FAILED_TO_RUN, [SUITE]),
    ]
    assert KIND_TESTS_FAILED == "tests_failed"
    cell = abx_benchmark._baseline_repairs_cell(trial)
    assert "1 failing test the patch adds, reported green by child S-1, integration pass" in cell
    assert "1 suite the patch adds or changes failed to run" in cell
    facts = flow_facts._repairs_facts(trial.baseline_repairs)
    assert facts is not None and facts["counts"]["verified_green_by"] == 2
    assert facts["counts"]["verified_green_failed_to_run"] == 1


def test_a_suite_the_patch_did_not_write_or_reports_that_named_it_leave_no_entry() -> None:
    # A suite of the row the patch does not touch: not the arm's own file.
    rows = {"svc-a": _suite_row(failing_ids=[OLD_SUITE_ID])}
    trial = _x(rows, verification={"S-1": _green("svc-a")})
    assert trial.baseline_repairs[VERIFIED_GREEN_KEY] == []
    # The same file name added under another row's tree does not place it.
    rows = {"svc-z": _suite_row(failing_ids=[SUITE_ID.replace("svc-a", "svc-z")])}
    assert (
        _x(rows, verification={"S-1": _green("svc-z")}).baseline_repairs[VERIFIED_GREEN_KEY] == []
    )
    # A file the patch only removes cannot be a suite it wrote.
    gone = "svc-a::test/unit/removed.test.ts::Test suite failed to run"
    rows = {"svc-a": _suite_row(failing_ids=[gone])}
    assert (
        _x(rows, verification={"S-1": _green("svc-a")}).baseline_repairs[VERIFIED_GREEN_KEY] == []
    )
    # The child listed the file as failing and the integration pass said the module does not
    # compile: the reports agree with the gate.
    rows = {"svc-a": _suite_row()}
    child = _green("svc-a", tests_failed=1, failing=[f"{SUITE}: Test suite failed to run"])
    record = _record(non_compiling_modules={"touched": ["svc-a"], "untouched_baseline": []})
    trial = _x(rows, verification={"S-1": child}, record=record)
    assert trial.baseline_repairs[VERIFIED_GREEN_KEY] == []
    assert "verified_green_by" not in rows["svc-a"]
    assert "gate disagrees" not in abx_benchmark._baseline_repairs_cell(trial)
    # The integration pass named the suite among its new failures: only the child said green.
    rows = {"svc-a": _suite_row()}
    trial = _x(rows, verification={"S-1": _green("svc-a")}, record=_record(failing_new=[SUITE_ID]))
    assert trial.baseline_repairs[VERIFIED_GREEN_KEY][0]["by"] == ["child S-1"]


def test_a_row_that_did_not_compile_and_keeps_no_id_is_read_from_its_tail() -> None:
    tail = (
        "[ERROR] /ws/svc-a/test/unit/widget.test.ts:[3,9] cannot find symbol\n[INFO] BUILD FAILURE"
    )
    row = {"built": "failure", "compiled": False, "tests": 0, "failures": 0, "failure_tail": tail}
    rows = {"svc-a": dict(row)}
    trial = _x(rows, verification={"S-1": _green("svc-a")})
    assert trial.baseline_repairs[VERIFIED_GREEN_KEY] == [
        {
            "row": "svc-a",
            "kind": KIND_FAILED_TO_RUN,
            "failing_added": [SUITE],
            "failing_added_count": 1,
            "ids_from": "failure_tail",
            "by": ["child S-1", "integration pass"],
        }
    ]
    # A tail that names no file the patch wrote, or a row that compiled, leaves nothing.
    rows = {"svc-a": dict(row, failure_tail="[ERROR] /ws/svc-a/src/Old.ts:[1,1] error")}
    assert (
        _x(rows, verification={"S-1": _green("svc-a")}).baseline_repairs[VERIFIED_GREEN_KEY] == []
    )
    rows = {"svc-a": dict(row, compiled=True)}
    assert (
        _x(rows, verification={"S-1": _green("svc-a")}).baseline_repairs[VERIFIED_GREEN_KEY] == []
    )


def test_an_entry_written_before_the_kind_reads_as_tests_failed() -> None:
    old = Trial(task_id="t", arm="x", trial=1, status="ok")
    old.baseline_repairs = {
        "related": [],
        "unrelated": [],
        "incidental": [],
        VERIFIED_GREEN_KEY: [
            {
                "row": "svc-a",
                "failing_added": [ADDED],
                "failing_added_count": 1,
                "by": ["child S-1"],
            }
        ],
    }
    cell = abx_benchmark._baseline_repairs_cell(old)
    assert "`svc-a` — 1 failing test the patch adds, reported green by child S-1" in cell
    facts = flow_facts._repairs_facts(old.baseline_repairs)
    assert facts is not None and facts["counts"]["verified_green_failed_to_run"] == 0
    # A row that never carried the key does not gain the count.
    older = flow_facts._repairs_facts({"related": [], "unrelated": [], "incidental": []})
    assert older is not None and "verified_green_failed_to_run" not in older["counts"]


@sweep("journals")
def test_the_recorded_rows_replayed_name_every_suite_that_failed_to_run() -> None:
    """Every recorded pipeline row with gate rows and its patch, replayed through the rule: each
    entry names a row of that gate, a known kind, at least one id and one report; a suite-level
    entry's ids are files of the patch. The counts are measured, never asserted."""
    replayed = entries = failed_to_run = 0
    for row in sweep_journal_rows():
        payload = row.payload
        gate = ((payload.get("score") or {}).get("detail") or {}).get("gate") or {}
        record = payload.get("baseline_repairs")
        patch = row.path.parent / f"diff-{payload.get('arm')}-{payload.get('trial')}.patch"
        if (
            row.error
            or str(payload.get("arm")).lower() != "x"
            or not isinstance(gate.get("by_service"), dict)
            or not isinstance(record, dict)
            or not patch.is_file()
        ):
            continue
        replayed += 1
        diff = patch.read_text(encoding="utf-8", errors="replace")
        again = dict(record)
        ledger = {"developer_fan_out": payload.get("developer_fan_out") or {}}
        _record_verified_green(again, json.loads(json.dumps(gate)), diff, ledger)
        for entry in again[VERIFIED_GREEN_KEY]:
            entries += 1
            assert entry["row"] in gate["by_service"]
            assert entry["kind"] in (KIND_TESTS_FAILED, KIND_FAILED_TO_RUN)
            assert entry["failing_added"] and entry["by"]
            if entry["kind"] == KIND_FAILED_TO_RUN:
                failed_to_run += 1
                assert all(f"/{name}\n" in diff for name in entry["failing_added"])
    measure(
        "gate rows the arm's own reports said green, replayed",
        rows_replayed=replayed,
        entries=entries,
        failed_to_run=failed_to_run,
    )
