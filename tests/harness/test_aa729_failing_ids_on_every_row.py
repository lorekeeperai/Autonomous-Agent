"""Every failing gate row keeps its failing ids (capped), whatever its source.

A ``failure_tail`` - the closing lines of the output - says nothing of which tests failed when the
report was written to a file. Every row with a failing test carries ``failing_ids``: the first
``FAILING_IDS_CAP`` in id order, ``failures`` staying the whole count.

Hermetic.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import flow_facts, node_gate
from autonomous_agent.harness.maven import LOCAL_RUNTIME
from autonomous_agent.harness.node_gate import FAILING_IDS_CAP, JEST_JSON_REPORT, RepoRun, RunPlan
from tests.harness.gate_rows_support import canned, exit_id, run_gate_over, tap


def _json_report(failing: int, passing: int) -> dict[str, Any]:
    cases = [
        {"ancestorTitles": ["ledger"], "title": f"case {i:03d}", "status": "failed"}
        for i in range(failing)
    ] + [
        {"ancestorTitles": ["ledger"], "title": f"fine {i:03d}", "status": "passed"}
        for i in range(passing)
    ]
    return {"testResults": [{"name": "/ws/test/ledger.test.js", "assertionResults": cases}]}


def _gate_over_json_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing: int, passing: int
) -> dict[str, Any]:
    clone = tmp_path / "arm" / "alpha"
    clone.mkdir(parents=True)
    (clone / "package.json").write_text(
        json.dumps({"name": "@tiny/alpha", "scripts": {"test": "jest"}}), encoding="utf-8"
    )

    def fake_run(
        repo_dir: Path, plan: RunPlan, runtime: str, npm_cache: Path, timeout_s: int = 0
    ) -> RepoRun:
        report = repo_dir / JEST_JSON_REPORT
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(_json_report(failing, passing)), encoding="utf-8")
        return canned("Tests: some failed\n", exit_code=1 if failing else 0)

    monkeypatch.setattr(node_gate, "run_repo", fake_run)
    pins: dict[str, Any] = {"alpha": object()}
    g = node_gate.run_node_gate(
        {"alpha": clone},
        pins,
        lambda name: {},
        tmp_path / "gate",
        LOCAL_RUNTIME,
        tmp_path / "npm",
    )
    row: dict[str, Any] = g.by_service["alpha"]
    return row


def test_a_failing_row_read_from_a_json_report_names_its_failing_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = _gate_over_json_report(tmp_path, monkeypatch, failing=2, passing=3)
    assert row["source"] == "jest_json" and row["failures"] == 2
    assert len(row["failing_ids"]) == 2
    assert all("case 00" in test for test in row["failing_ids"])
    assert row["failing_ids"] == sorted(row["failing_ids"])


def test_the_cap_holds_and_the_count_stays_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = _gate_over_json_report(tmp_path, monkeypatch, failing=FAILING_IDS_CAP + 7, passing=1)
    assert row["failures"] == FAILING_IDS_CAP + 7
    assert len(row["failing_ids"]) == FAILING_IDS_CAP
    assert row["failing_ids"][0].endswith("case 000")


def test_a_failing_row_of_another_source_names_them_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = run_gate_over(
        tmp_path,
        monkeypatch,
        {"alpha": canned(tap("ok one", "not ok two"), exit_code=1)},
        {"alpha": {}},
    )
    assert g.by_service["alpha"]["failing_ids"] == ["alpha::tap::two"]


def test_a_green_row_and_an_exit_only_failure_carry_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = run_gate_over(
        tmp_path,
        monkeypatch,
        {"green": canned(tap("ok one")), "broken": canned("boom\n", exit_code=1)},
        {"green": {}, "broken": {exit_id("broken"): "pass"}},
    )
    assert "failing_ids" not in g.by_service["green"]
    assert "failing_ids" not in g.by_service["broken"], "the pseudo-test is no test"


def test_the_dump_lists_the_ids_of_a_failed_row() -> None:
    gate = {
        "by_service": {
            "alpha": {
                "built": "failure",
                "source": "jest_json",
                "failures": 1,
                "failure_tail": "Tests: 1 failed",
                "failing_ids": ["alpha::ledger::case 000"],
            }
        }
    }
    facts = flow_facts._gate_facts(gate)
    assert facts is not None
    (failed,) = facts["failed_rows"]
    assert failed["service"] == "alpha"
    assert failed["failing_ids"] == ["alpha::ledger::case 000"]
    quiet = {"by_service": {"alpha": {"built": "success", "failing_ids": ["alpha::s::a"]}}}
    listed = flow_facts._gate_facts(quiet)
    assert listed is not None and len(listed["failed_rows"]) == 1, "ids alone list the row"
