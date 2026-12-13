"""A source change that breaks an existing suite, reported green, is named.

A suite the gate's clean copy could not run is named when the suite's *file* is one the patch adds
or changes. A source file the patch changed can also break a suite the patch never wrote: the
runner's one failing id for it names an existing file. Such a suite is a third kind of
``verified_green_by`` entry, ``existing_suite_failed_to_run``: the row's tree holds a file of the
patch, the suite is not one the patch wrote, it did not fail to run at the baseline, and a child
whose scope covers the row or the integration pass said green. A disagreement record: no
regression count, no ``status`` and no exit code changes with it.

No model, no docker.
"""

from __future__ import annotations

import json
from typing import Any

from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness import flow_facts, test_repairs
from autonomous_agent.harness.abx_harness import Trial
from autonomous_agent.harness.arm_run import EXIT_OK, exit_code_for
from autonomous_agent.harness.test_repairs import (
    KIND_FAILED_TO_RUN,
    VERIFIED_GREEN_KEY,
    _record_verified_green,
    record_test_repairs,
)
from autonomous_agent.nodes.test_preflight import TEST_REPAIRS_KEY
from tests.harness.recorded_runs import measure, sweep, sweep_journal_rows

KIND = "existing_suite_failed_to_run"
LEGACY = "test/unit/legacy.test.ts"
LEGACY_ID = f"svc-a::{LEGACY}::Test suite failed to run"
WRITTEN = "test/unit/widget.test.ts"
WRITTEN_ID = f"svc-a::{WRITTEN}::Test suite failed to run"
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
@@ -0,0 +1,1 @@
+describe('Widget schema', () => {})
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
        "regressions": [r for row in rows.values() for r in row.get("regressions", [])],
        "newly_passing": [],
        "by_service": rows,
    }
    before = (
        trial.status,
        trial.score.gate_ran,
        trial.score.no_regressions,
        json.dumps(trial.score.detail["gate"]["regressions"]),
        exit_code_for(("x",), {"x": [trial]}, {}),
    )
    ledger: dict[str, Any] = {TEST_REPAIRS_KEY: record if record is not None else _record()}
    ledger["developer_fan_out"] = {
        "verification": verification if verification is not None else {"S-1": _green("svc-a")}
    }
    record_test_repairs(trial, stream=None, ledger=ledger, diff=PATCH)
    after = (
        trial.status,
        trial.score.gate_ran,
        trial.score.no_regressions,
        json.dumps(trial.score.detail["gate"]["regressions"]),
        exit_code_for(("x",), {"x": [trial]}, {}),
    )
    assert after == before, "a record: no status, verdict, regression or exit code changes"
    assert before[-1] == EXIT_OK
    row = Trial.from_dict(json.loads(json.dumps(trial.as_dict())))
    assert row.baseline_repairs == trial.baseline_repairs
    return trial


def _row(**extra: Any) -> dict[str, Any]:
    return {
        "built": "failure",
        "compiled": True,
        "tests": 2,
        "failures": 1,
        "regressions": [],
        "failure_class": "compile",
        "failing_ids": [LEGACY_ID],
        **extra,
    }


def _entries(rows: dict[str, Any], **kwargs: Any) -> list[dict[str, Any]]:
    found = _x(rows, **kwargs).baseline_repairs[VERIFIED_GREEN_KEY]
    assert isinstance(found, list)
    return found


def test_an_unpatched_suite_that_failed_to_run_over_a_patched_source_file_yields_one_entry() -> (
    None
):
    assert test_repairs.KIND_EXISTING_SUITE == KIND
    # The gate row says which suites failed to run at the baseline too: none did.
    rows = {"svc-a": _row(suites_failed_to_run_baseline=[])}
    trial = _x(rows)
    assert trial.baseline_repairs[VERIFIED_GREEN_KEY] == [
        {
            "row": "svc-a",
            "kind": KIND,
            "failing_added": [LEGACY],
            "failing_added_count": 1,
            "ids_from": "failing_ids",
            "by": ["child S-1", "integration pass"],
            "ran_at_baseline_by": "suites_failed_to_run_baseline",
            "patch_files": ["svc-a/src/schema/Widget.ts", "svc-a/test/unit/widget.test.ts"],
            "patch_files_count": 2,
        }
    ]
    assert rows["svc-a"]["verified_green_by"] == ["child S-1", "integration pass"]
    cell = abx_benchmark._baseline_repairs_cell(trial)
    assert (
        "gate disagrees with the arm's own reports: `svc-a` — 1 existing suite the patch did not "
        "write failed to run (`test/unit/legacy.test.ts`) over the 2 files the patch changed "
        "there, reported green by child S-1, integration pass" in cell
    )
    facts = flow_facts._repairs_facts(trial.baseline_repairs)
    assert facts is not None and facts["counts"]["verified_green_by"] == 1
    assert facts["counts"]["verified_green_existing_suite"] == 1
    assert facts["counts"]["verified_green_failed_to_run"] == 0


def test_a_row_without_the_baseline_key_needs_its_tests_among_the_baseline_passing_ids() -> None:
    # A row that does not name the baseline's suites: nothing says the suite ran.
    assert _entries({"svc-a": _row()}) == []
    # Its tests passed at the baseline and are not reported now: they are the row's vanished ids.
    vanished = [f"svc-a::{LEGACY}::Legacy › keeps the total"]
    rows = {"svc-a": _row(vanished=1, vanished_ids=vanished)}
    (entry,) = _entries(rows)
    assert (entry["kind"], entry["failing_added"]) == (KIND, [LEGACY])
    assert entry["ran_at_baseline_by"] == "vanished_ids"
    # ... or, on a row the gate could not read per test, among its regressions.
    rows = {"svc-a": _row(regressions=vanished, unreadable=True)}
    (entry,) = _entries(rows)
    assert entry["ran_at_baseline_by"] == "regressions"
    # The vanished ids of another file place nothing.
    other = ["svc-a::test/unit/other.test.ts::Other › holds"]
    assert _entries({"svc-a": _row(vanished=1, vanished_ids=other)}) == []


def test_a_suite_broken_at_the_baseline_too_or_in_an_unpatched_row_leaves_no_entry() -> None:
    assert _entries({"svc-a": _row(suites_failed_to_run_baseline=[LEGACY])}) == []
    # The patch changed no file under this row.
    rows = {"svc-z": _row(failing_ids=[LEGACY_ID.replace("svc-a", "svc-z")])}
    rows["svc-z"]["suites_failed_to_run_baseline"] = []
    assert _entries(rows, verification={"S-1": _green("svc-z")}) == []
    # The reports agreed with the gate: the child listed the suite, the pass said not compiling.
    child = _green("svc-a", tests_failed=1, failing=[f"{LEGACY}: Test suite failed to run"])
    record = _record(non_compiling_modules={"touched": ["svc-a"], "untouched_baseline": []})
    rows = {"svc-a": _row(suites_failed_to_run_baseline=[])}
    assert _entries(rows, verification={"S-1": child}, record=record) == []
    assert "verified_green_by" not in rows["svc-a"]
    # A child whose scope does not cover the row said nothing about it.
    rows = {"svc-a": _row(suites_failed_to_run_baseline=[])}
    (entry,) = _entries(rows, verification={"S-2": _green("svc-b")})
    assert entry["by"] == ["integration pass"]


def test_a_suite_the_patch_wrote_stays_the_other_kind_and_is_not_counted_twice() -> None:
    rows = {
        "svc-a": _row(
            failures=2, failing_ids=[LEGACY_ID, WRITTEN_ID], suites_failed_to_run_baseline=[]
        )
    }
    entries = _entries(rows)
    assert [(e["kind"], e["failing_added"]) for e in entries] == [
        (KIND_FAILED_TO_RUN, [WRITTEN]),
        (KIND, [LEGACY]),
    ]
    assert "patch_files" not in entries[0], "the earlier kinds keep their shape"
    assert rows["svc-a"]["verified_green_by"] == ["child S-1", "integration pass"]
    assert rows["svc-a"]["regressions"] == [], "never a regression count"


def test_a_row_that_did_not_compile_names_the_existing_suite_of_its_tail() -> None:
    tail = (
        "[ERROR] /ws/svc-a/test/unit/legacy.test.ts:[3,9] cannot find symbol\n"
        "[ERROR] /ws/svc-a/src/schema/Old.ts:[1,1] error\n[INFO] BUILD FAILURE"
    )
    row = {
        "built": "failure",
        "compiled": False,
        "tests": 0,
        "failures": 0,
        "regressions": [],
        "failure_tail": tail,
    }
    # Nothing says the row ran tests at the baseline.
    assert _entries({"svc-a": dict(row)}) == []
    (entry,) = _entries({"svc-a": dict(row, baseline_tests=4)})
    assert (entry["kind"], entry["failing_added"]) == (KIND, [LEGACY])
    assert (entry["ids_from"], entry["ran_at_baseline_by"]) == ("failure_tail", "baseline_tests")
    # A row that compiled is not read from its tail.
    assert _entries({"svc-a": dict(row, compiled=True, baseline_tests=4)}) == []


@sweep("journals")
def test_the_recorded_rows_replayed_name_no_suite_the_patch_wrote_as_existing() -> None:
    """Every recorded pipeline row with gate rows and its patch, replayed: an entry of this
    kind names a file the patch does not hold. How many rows it names is measured."""
    replayed = suite_level = named = 0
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
        suite_level += sum(
            1
            for entry in gate["by_service"].values()
            if isinstance(entry, dict)
            and any(
                str(i).endswith("::Test suite failed to run")
                for i in entry.get("failing_ids") or []
            )
        )
        diff = patch.read_text(encoding="utf-8", errors="replace")
        again = dict(record)
        ledger = {"developer_fan_out": payload.get("developer_fan_out") or {}}
        _record_verified_green(again, json.loads(json.dumps(gate)), diff, ledger)
        for entry in again[VERIFIED_GREEN_KEY]:
            if entry["kind"] != KIND:
                continue
            named += 1
            assert entry["row"] in gate["by_service"] and entry["by"]
            assert not any(f"/{name}\n" in diff for name in entry["failing_added"])
    measure(
        "existing suites broken by a source change and reported green, replayed",
        rows_replayed=replayed,
        rows_with_a_suite_level_failure=suite_level,
        named_as_existing_suite=named,
    )
