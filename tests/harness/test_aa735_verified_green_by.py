"""A gate row failing on tests the arm added says who reported them green.

A child (or the integration pass) may report a repository's tests passing while the gate, on a
clean copy, reads the child's own new tests failing. After the gate, for every
gate row whose failing ids are tests the patch adds, arm X's ``baseline_repairs`` carries
``verified_green_by`` - the row, the ids, and which of the arm's own reports said green (``child
<story>``, ``integration pass``) - the gate row carries the same names, and the report prints the
disagreement. Records that agree print nothing. A record, not a verdict.

No model, no docker.
"""

from __future__ import annotations

import json
from typing import Any

from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness import flow_facts
from autonomous_agent.harness.abx_harness import Trial
from autonomous_agent.harness.test_repairs import VERIFIED_GREEN_KEY, record_test_repairs
from autonomous_agent.nodes.test_preflight import TEST_REPAIRS_KEY

ADDED = "svc-a::Widget schema::resolves the widget of a customer"
OLD = "svc-a::Legacy suite::keeps the old answer"
PATCH = """\
diff --git a/svc-a/test/unit/widget.test.js b/svc-a/test/unit/widget.test.js
new file mode 100644
--- /dev/null
+++ b/svc-a/test/unit/widget.test.js
@@ -0,0 +1,4 @@
+describe('Widget schema', () => {
+  it('resolves the widget of a customer', async () => {
+  })
+})
diff --git a/svc-b/src/Thing.java b/svc-b/src/Thing.java
--- a/svc-b/src/Thing.java
+++ b/svc-b/src/Thing.java
@@ -1,1 +1,2 @@
 class Thing {}
+// resolves the widget of a customer
diff --git a/mod-c/src/test/java/pkg/GadgetTest.java b/mod-c/src/test/java/pkg/GadgetTest.java
new file mode 100644
--- /dev/null
+++ b/mod-c/src/test/java/pkg/GadgetTest.java
@@ -0,0 +1,3 @@
+class GadgetTest {
+  @Test void opensTheGadget() {}
+}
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
    diff: str = PATCH,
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
    record_test_repairs(trial, stream=None, ledger=ledger, diff=diff)
    assert (trial.status, trial.score.gate_ran, trial.score.no_regressions) == before
    row = Trial.from_dict(json.loads(json.dumps(trial.as_dict())))
    assert row.baseline_repairs == trial.baseline_repairs
    return trial


def test_a_row_failing_on_added_tests_names_who_reported_them_green() -> None:
    rows = {"svc-a": {"tests": 9, "failures": 2, "failing_ids": [ADDED, OLD]}}
    trial = _x(rows, verification={"S-1": _green("scratch/svc-a"), "S-2": _green("svc-b")})
    assert trial.baseline_repairs[VERIFIED_GREEN_KEY] == [
        {
            "row": "svc-a",
            "kind": "tests_failed",
            "failing_added": [ADDED],
            "failing_added_count": 1,
            "ids_from": "failing_ids",
            "by": ["child S-1", "integration pass"],
        }
    ]
    assert rows["svc-a"]["verified_green_by"] == ["child S-1", "integration pass"]
    cell = abx_benchmark._baseline_repairs_cell(trial)
    assert (
        "gate disagrees with the arm's own reports: `svc-a` — 1 failing test the patch adds, "
        "reported green by child S-1, integration pass" in cell
    )
    facts = flow_facts._repairs_facts(trial.baseline_repairs)
    assert facts is not None and facts["counts"]["verified_green_by"] == 1


def test_a_class_and_method_id_is_placed_by_the_file_the_patch_adds() -> None:
    rows = {"mod-c": {"tests": 3, "failures": 1, "regressions": ["pkg.GadgetTest#opensTheGadget"]}}
    trial = _x(rows, verification={"S-3": _green("mod-c")})
    assert trial.baseline_repairs[VERIFIED_GREEN_KEY] == [
        {
            "row": "mod-c",
            "kind": "tests_failed",
            "failing_added": ["pkg.GadgetTest#opensTheGadget"],
            "failing_added_count": 1,
            "ids_from": "regressions",
            "by": ["child S-3", "integration pass"],
        }
    ]


def test_a_row_that_keeps_no_ids_is_read_from_its_tails_headings() -> None:
    tail = "\n\n  ● Widget schema › resolves the widget of a customer\n\n\nTests: 1 failed\n"
    rows = {"svc-a": {"tests": 9, "failures": 1, "failure_tail": tail}}
    trial = _x(rows, verification={"S-1": _green("scratch/svc-a")})
    (entry,) = trial.baseline_repairs[VERIFIED_GREEN_KEY]
    assert entry["ids_from"] == "failure_tail"
    assert entry["failing_added"] == ["Widget schema › resolves the widget of a customer"]
    assert entry["by"] == ["child S-1", "integration pass"]


def test_agreeing_records_print_nothing() -> None:
    rows = {"svc-a": {"tests": 9, "failures": 1, "failing_ids": [ADDED]}}
    # The child said the test failed, and so did the integration pass.
    child = _green("scratch/svc-a", tests_failed=1, failing=[ADDED])
    trial = _x(rows, verification={"S-1": child}, record=_record(failing_new=[ADDED]))
    assert trial.baseline_repairs[VERIFIED_GREEN_KEY] == []
    assert "verified_green_by" not in rows["svc-a"]
    assert "gate disagrees" not in abx_benchmark._baseline_repairs_cell(trial)
    # A failing id the patch does not add is not the arm's own test: nothing to reconcile.
    rows = {"svc-a": {"tests": 9, "failures": 1, "failing_ids": [OLD]}}
    trial = _x(rows, verification={"S-1": _green("scratch/svc-a")})
    assert trial.baseline_repairs[VERIFIED_GREEN_KEY] == []
    # A name the patch adds under another row's tree does not place the id.
    rows = {"svc-z": {"tests": 9, "failures": 1, "failing_ids": [ADDED.replace("svc-a", "svc-z")]}}
    assert (
        _x(rows, verification={"S-1": _green("svc-z")}).baseline_repairs[VERIFIED_GREEN_KEY] == []
    )
    # A passing row is never read.
    rows = {"svc-a": {"tests": 9, "failures": 0, "failing_ids": []}}
    assert (
        _x(rows, verification={"S-1": _green("svc-a")}).baseline_repairs[VERIFIED_GREEN_KEY] == []
    )


def test_only_the_report_that_said_green_is_named() -> None:
    rows = {"svc-a": {"tests": 9, "failures": 1, "failing_ids": [ADDED]}}
    # No integration report stood behind the classification: only the child is named.
    trial = _x(
        rows,
        verification={"S-1": _green("scratch/svc-a")},
        record=_record(integration_report="missing"),
    )
    assert trial.baseline_repairs[VERIFIED_GREEN_KEY][0]["by"] == ["child S-1"]
    # A child of another module, or one whose build failed, did not report this row green.
    rows = {"svc-a": {"tests": 9, "failures": 1, "failing_ids": [ADDED]}}
    trial = _x(rows, verification={"S-1": _green("svc-b"), "S-2": _green("svc-a", built=False)})
    assert trial.baseline_repairs[VERIFIED_GREEN_KEY][0]["by"] == ["integration pass"]


def test_an_older_row_and_an_agent_arm_carry_nothing() -> None:
    old = Trial(task_id="t", arm="x", trial=1, status="ok")
    old.baseline_repairs = {"related": [], "unrelated": [], "incidental": []}
    assert "gate disagrees" not in abx_benchmark._baseline_repairs_cell(old)
    facts = flow_facts._repairs_facts(old.baseline_repairs)
    assert facts is not None and "verified_green_by" not in facts["counts"]
    arm = Trial(task_id="t", arm="a", trial=1, status="ok")
    arm.score.gate_ran = True
    arm.score.detail["gate"] = {
        "ran": True,
        "newly_passing": [],
        "by_service": {"svc-a": {"tests": 9, "failures": 1, "failing_ids": [ADDED]}},
    }
    record_test_repairs(arm, stream=None, ledger=None, diff=PATCH)
    assert VERIFIED_GREEN_KEY not in (arm.baseline_repairs or {})
