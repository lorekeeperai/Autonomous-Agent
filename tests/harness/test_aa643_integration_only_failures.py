"""Failures only the integration pass sees are in the trial row, and a module that does not compile
is counted by one rule.

Integration-only failures: the integration report's new failures (not at baseline) that sit in
modules the gate does not run are listed by `baseline_repairs.integration_only_failures`, each with
its id and module; no verdict changes. One counting rule: a module that does not compile counts as
one failed test in the headline and in the report's own `tests_failed` alike.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.abx_harness import Trial
from autonomous_agent.harness.flow_facts import _integration
from autonomous_agent.harness.test_repairs import (
    INTEGRATION_ONLY_KEY,
    integration_only_failures,
    record_test_repairs,
)
from autonomous_agent.nodes.test_preflight import (
    TEST_REPAIRS_KEY,
    Baseline,
    baseline_block,
)

NEW_TEST = "pkg.auth.LoginTest#opens — a matcher leaked by another test. Not repaired."
NEW_MODULE = "mod-users — did not compile: `error: Source option 7 is no longer supported.`"
GATED_TEST = "pkg.pay.PayTest#refund: boom"


def _tree(tmp_path: Path) -> Path:
    tree = tmp_path / "workspace"
    for module, cls in (("mod-auth", "pkg/auth/LoginTest"), ("mod-pay", "pkg/pay/PayTest")):
        path = tree / module / "src" / "test" / "java" / f"{cls}.java"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("class X {}\n", encoding="utf-8")
    (tree / "mod-users").mkdir(exist_ok=True)
    return tree


def test_new_failures_outside_the_gated_modules_are_listed_with_their_module(
    tmp_path: Path,
) -> None:
    found = integration_only_failures(
        [NEW_TEST, NEW_MODULE, GATED_TEST],
        gated=["mod-pay", "mod-common"],
        regressions=[],
        tree=_tree(tmp_path),
    )
    assert found == [
        {"id": "pkg.auth.LoginTest#opens", "module": "mod-auth"},
        {"id": "mod-users", "module": "mod-users"},
    ]


def test_a_failure_the_gate_reports_or_an_unplaced_one(tmp_path: Path) -> None:
    tree = _tree(tmp_path)
    # The gate saw it as a regression: not integration-only, whatever its module.
    assert (
        integration_only_failures(
            [NEW_TEST], gated=[], regressions=["pkg.auth.LoginTest#opens"], tree=tree
        )
        == []
    )
    # No tree, or a class no file names: listed with no module, never dropped.
    assert integration_only_failures([NEW_TEST], gated=["mod-pay"], regressions=[], tree=None) == [
        {"id": "pkg.auth.LoginTest#opens", "module": None}
    ]
    assert integration_only_failures(
        ["pkg.gone.GoneTest#x"], gated=["mod-pay"], regressions=[], tree=tree
    ) == [{"id": "pkg.gone.GoneTest#x", "module": None}]
    # A repository-qualified id names its repository.
    assert integration_only_failures(
        ["repo-a::suite one::a test title", "repo-b::s::t"],
        gated=["repo-b"],
        regressions=[],
        tree=None,
    ) == [{"id": "repo-a::suite one::a test title", "module": "repo-a"}]


def _trial(gate: dict[str, Any]) -> Trial:
    trial = Trial(task_id="t", arm="x", trial=1, status="ok")
    trial.score.gate_ran = True
    trial.score.detail["gate"] = gate
    return trial


def _ledger(tmp_path: Path, failing_new: list[str] | None) -> dict[str, Any]:
    record: dict[str, Any] = {
        "related": [],
        "unrelated": [],
        "incidental": [],
        "declared": [],
        "build_files": [],
        "baseline_failing_now": ["pkg.old.OldTest#fails"],
        "source": "report",
    }
    if failing_new is not None:
        record["failing_new"] = failing_new
    return {"workspace": str(_tree(tmp_path)), TEST_REPAIRS_KEY: record}


def test_the_trial_row_carries_them_and_no_verdict_changes(tmp_path: Path) -> None:
    gate = {
        "ran": True,
        "regressions": [],
        "newly_passing": [],
        "by_service": {"mod-pay": {"tests": 3, "failures": 0}},
    }
    trial = _trial(gate)
    before = (trial.status, trial.score.gate_ran, trial.score.no_regressions)
    record_test_repairs(
        trial, stream=None, ledger=_ledger(tmp_path, [NEW_TEST, NEW_MODULE, GATED_TEST]), diff=""
    )
    assert trial.baseline_repairs[INTEGRATION_ONLY_KEY] == [
        {"id": "pkg.auth.LoginTest#opens", "module": "mod-auth"},
        {"id": "mod-users", "module": "mod-users"},
    ]
    assert (trial.status, trial.score.gate_ran, trial.score.no_regressions) == before
    row = Trial.from_dict(json.loads(json.dumps(trial.as_dict())))
    assert (
        row.baseline_repairs[INTEGRATION_ONLY_KEY] == trial.baseline_repairs[INTEGRATION_ONLY_KEY]
    )
    cell = abx_benchmark._baseline_repairs_cell(row)
    assert "integration-only failures: 2" in cell
    assert "`pkg.auth.LoginTest#opens` (mod-auth)" in cell and "`mod-users` (mod-users)" in cell


def test_a_record_without_the_list_or_a_gate_that_did_not_run_writes_no_key(
    tmp_path: Path,
) -> None:
    gate = {"ran": True, "regressions": [], "newly_passing": [], "by_service": {"mod-pay": {}}}
    old = _trial(gate)
    record_test_repairs(old, stream=None, ledger=_ledger(tmp_path, None), diff="")
    assert INTEGRATION_ONLY_KEY not in old.baseline_repairs
    assert "integration-only" not in abx_benchmark._baseline_repairs_cell(old)
    no_gate = _trial({})
    record_test_repairs(no_gate, stream=None, ledger=_ledger(tmp_path, [NEW_TEST]), diff="")
    assert INTEGRATION_ONLY_KEY not in no_gate.baseline_repairs
    # None found: the key says so, and the cell stays as it was.
    clean = _trial(gate)
    record_test_repairs(clean, stream=None, ledger=_ledger(tmp_path, [GATED_TEST]), diff="")
    assert clean.baseline_repairs[INTEGRATION_ONLY_KEY] == []
    assert "integration-only" not in abx_benchmark._baseline_repairs_cell(clean)


# --- one counting rule --------------------------------------------------------------------------------


def test_the_integration_brief_counts_any_module_that_does_not_compile_as_one() -> None:
    brief = baseline_block(Baseline(failed=["pkg.A#one"], source="report"), audience="integration")[
        "text"
    ]
    assert "on this list or not" in brief
    assert "counts as one failure in `tests_failed`" in brief
    assert "one entry of `failures`" in brief


def test_the_dump_reads_the_headlines_figure_and_keeps_the_reports_own(tmp_path: Path) -> None:
    x_dir = tmp_path / "task-x-1"
    agent = x_dir / "agents" / "role-integration-1"
    agent.mkdir(parents=True)
    report = {"build_ok": False, "compiled": True, "tests_passed": 10, "tests_failed": 3}
    (agent / "output.json").write_text(json.dumps({"ok": True, "artifact": report}))
    done = {
        "node": "test_repairs",
        "phase": "done",
        "baseline_failing_now": ["a#1", "a#2"],
        "failing_new": ["b#1", "mod-users — did not compile"],
    }
    found = _integration(x_dir, [done])
    assert found is not None
    assert found["tests_failed"] == 4 and found["tests_failed_reported"] == 3
    # No classification on the trace: the report's own figure.
    alone = _integration(x_dir, [])
    assert alone is not None
    assert alone["tests_failed"] == 3 and alone["tests_failed_reported"] == 3
