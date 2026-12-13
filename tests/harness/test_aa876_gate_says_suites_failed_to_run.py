"""A many-part gate whose suites failed to run says so.

A suite the runner could not load is one failing id with no baseline outcome, so it is never a
regression. Each row names its suites that failed to run (``suites_failed_to_run``, capped, with
``suites_failed_to_run_count``), why each counts (``suites_failed_to_run_why``: ``baseline_too`` /
``written`` / ``baseline_passed`` / ``unknown``) and those that failed at the baseline too
(``suites_failed_to_run_baseline``); the gate carries the total, the rows and how many are the
arm's by the gate's own evidence; the summary ends ``; <k> suite(s) failed to run``. ``compiled``
is false - the gate does not read clean - when such a suite is one the arm wrote or changed since
the pin, or one whose tests passed at the baseline. One that failed to run at the baseline too
changes nothing but the clause. No trial ``status`` and no exit code reads ``compiled``.

Hermetic: no docker, no npm; git only on a temporary repository.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness import flow_facts, node_gate
from autonomous_agent.harness.abx_harness import Trial
from autonomous_agent.harness.arm_run import EXIT_OK, exit_code_for
from autonomous_agent.harness.maven import LOCAL_RUNTIME, GateResult
from autonomous_agent.harness.test_repairs import _written_in_row, added_lines_of_patch
from tests.harness.gate_rows_support import canned
from tests.harness.recorded_runs import measure, sweep, sweep_journal_rows

SUITE = "test/unit/widget.test.ts"
SUITE_ID = f"alpha::{SUITE}::Test suite failed to run"
KEPT = "alpha::test/unit/kept.test.ts::Kept › holds"
OLD = f"alpha::{SUITE}::Widget › resolves"
RAN = {KEPT: "pass", SUITE_ID: "fail"}


def _gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    current: dict[str, str],
    baseline: dict[str, str],
    *,
    written: set[str] | None = None,
) -> GateResult:
    clone = tmp_path / "arm" / "alpha"
    clone.mkdir(parents=True)
    (clone / "package.json").write_text(
        json.dumps({"name": "@tiny/alpha", "scripts": {"test": "jest"}}), encoding="utf-8"
    )
    monkeypatch.setattr(node_gate, "run_repo", lambda *a, **k: canned("", 1))
    monkeypatch.setattr(node_gate, "outcomes", lambda *a, **k: (dict(current), "jest_json"))
    monkeypatch.setattr(node_gate, "changed_since_pin", lambda clone, sha, files: written)
    pins: dict[str, Any] = {"alpha": object()}
    return node_gate.run_node_gate(
        {"alpha": clone},
        pins,
        lambda name: dict(baseline),
        tmp_path / "gate",
        LOCAL_RUNTIME,
        tmp_path / "npm",
    )


def test_a_suite_the_arm_wrote_that_failed_to_run_is_named_and_the_gate_does_not_read_clean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = _gate(tmp_path, monkeypatch, RAN, {KEPT: "pass"}, written={SUITE})
    row = g.by_service["alpha"]
    assert row["suites_failed_to_run"] == [SUITE]
    assert row["suites_failed_to_run_count"] == 1
    assert row["suites_failed_to_run_why"] == {
        "baseline_too": 0,
        "written": 1,
        "baseline_passed": 0,
        "unknown": 0,
    }
    assert row["suites_failed_to_run_baseline"] == []
    assert row["regressions"] == [] and g.regressions == [], "never a regression"
    assert g.summary == "1 repositories; 2 tests; 1 failing; 0 regressions; 1 suite failed to run"
    assert g.compiled is False and g.no_regressions is False
    record = g.as_dict()
    assert record["suites_failed_to_run"] == 1
    assert record["suites_failed_to_run_rows"] == ["alpha"]
    assert record["suites_failed_to_run_arm"] == 1
    assert record["suites_failed_to_run_baseline"] == 0


def test_a_suite_whose_tests_passed_at_the_baseline_flips_it_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = _gate(tmp_path, monkeypatch, RAN, {KEPT: "pass", OLD: "pass"}, written=set())
    row = g.by_service["alpha"]
    assert row["suites_failed_to_run_why"]["baseline_passed"] == 1
    # The suite's tests vanished, none is a regression.
    assert (row["vanished"], row["vanished_ids"], row["regressions"]) == (1, [OLD], [])
    assert "unreadable" not in row
    assert g.compiled is False
    assert g.summary.endswith("0 regressions; 1 suite failed to run")


def test_a_suite_that_failed_to_run_at_the_baseline_too_changes_only_the_clause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Even when the arm changed the file: it was not runnable before the arm either.
    g = _gate(tmp_path, monkeypatch, RAN, {KEPT: "pass", SUITE_ID: "fail"}, written={SUITE})
    row = g.by_service["alpha"]
    assert row["suites_failed_to_run_why"]["baseline_too"] == 1
    assert row["suites_failed_to_run_baseline"] == [SUITE]
    assert g.compiled is True and g.no_regressions is True
    assert g.summary.endswith("; 1 suite failed to run (1 at the baseline too)")
    assert g.as_dict()["suites_failed_to_run_arm"] == 0


def test_a_suite_nothing_places_is_named_and_leaves_compiled_as_it_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Not the arm's file, no test of it at the baseline; and a clone git cannot answer for.
    cases: tuple[set[str] | None, ...] = (set(), None)
    for index, written in enumerate(cases):
        g = _gate(tmp_path / str(index), monkeypatch, RAN, {KEPT: "pass"}, written=written)
        assert g.by_service["alpha"]["suites_failed_to_run_why"]["unknown"] == 1
        assert g.compiled is True
        assert g.summary.endswith("; 1 suite failed to run")


def test_a_gate_without_such_a_suite_reads_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = _gate(tmp_path, monkeypatch, {KEPT: "pass"}, {KEPT: "pass"}, written=set())
    assert not [key for key in g.by_service["alpha"] if key.startswith("suites_failed")]
    assert "failed to run" not in g.summary and g.compiled is True
    record = g.as_dict()
    assert record["suites_failed_to_run"] == 0 and record["suites_failed_to_run_rows"] == []
    # A gate that is not the many-part gate carries none of the keys: its row keeps its shape.
    assert not [key for key in GateResult().as_dict() if key.startswith("suites_failed")]


def test_the_list_is_capped_and_the_count_is_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    many = {f"alpha::test/s{i:02d}.test.ts::Test suite failed to run": "fail" for i in range(25)}
    g = _gate(tmp_path, monkeypatch, {KEPT: "pass", **many}, {KEPT: "pass"}, written=set())
    row = g.by_service["alpha"]
    assert len(row["suites_failed_to_run"]) == node_gate.SUITES_FAILED_CAP == 20
    assert row["suites_failed_to_run_count"] == 25
    assert g.summary.endswith("; 25 suites failed to run")


def test_git_says_which_files_the_arm_wrote_or_changed_since_the_pin(tmp_path: Path) -> None:
    def git(*args: str) -> str:
        done = subprocess.run(
            ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t", *args],
            capture_output=True,
            text=True,
            check=True,
        )
        return done.stdout.strip()

    git("init", "-q")
    (tmp_path / "test").mkdir()
    for name in ("same", "changed", "committed"):
        (tmp_path / "test" / f"{name}.test.ts").write_text("one\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-q", "-m", "pin")
    sha = git("rev-parse", "HEAD")
    (tmp_path / "test" / "changed.test.ts").write_text("two\n", encoding="utf-8")
    (tmp_path / "test" / "new.test.ts").write_text("new\n", encoding="utf-8")
    (tmp_path / "test" / "committed.test.ts").write_text("two\n", encoding="utf-8")
    git("add", "test/committed.test.ts")
    git("commit", "-q", "-m", "the arm's commit")
    files = [f"test/{n}.test.ts" for n in ("same", "changed", "new", "committed", "absent")]
    assert node_gate.changed_since_pin(tmp_path, sha, files) == {
        "test/changed.test.ts",
        "test/new.test.ts",
        "test/committed.test.ts",
    }
    # No pin, an unknown commit or no repository: nobody knows, nothing is guessed.
    assert node_gate.changed_since_pin(tmp_path, "", files) is None
    assert node_gate.changed_since_pin(tmp_path, "0" * 40, files) is None
    assert node_gate.changed_since_pin(tmp_path / "nowhere", sha, files) is None


def test_the_flip_changes_no_status_and_no_exit_code() -> None:
    trial = Trial(task_id="t", arm="a", trial=1, status="ok")
    trial.score.gate_ran = True
    trial.score.compiled = False
    trial.score.detail["gate"] = {"ran": True, "compiled": False, "regressions": []}
    assert trial.status == "ok" and trial.score.no_regressions is False
    assert exit_code_for(("a",), {"a": [trial]}, {}) == EXIT_OK
    assert abx_benchmark._gate_cell(trial) == "not clean"


def test_the_dump_carries_the_keys_or_says_why_not() -> None:
    gate = {
        "ran": True,
        "compiled": False,
        "suites_failed_to_run": 1,
        "suites_failed_to_run_rows": ["alpha"],
        "suites_failed_to_run_arm": 1,
        "suites_failed_to_run_baseline": 0,
        "by_service": {},
    }
    facts = flow_facts._gate_facts(gate)
    assert facts is not None
    assert facts["suites_failed_to_run"] == 1
    assert facts["suites_failed_to_run_rows"] == ["alpha"]
    assert facts["suites_failed_to_run_arm"] == 1
    assert facts["suites_failed_to_run_baseline"] == 0
    older = flow_facts._gate_facts({"ran": True, "compiled": True, "by_service": {}})
    assert older is not None
    for key in (
        "suites_failed_to_run",
        "suites_failed_to_run_rows",
        "suites_failed_to_run_arm",
        "suites_failed_to_run_baseline",
    ):
        assert older[key] == {"not_applicable": flow_facts.NO_SUITES_FAILED}


@sweep("journals")
def test_the_recorded_many_part_gates_replayed_name_their_suites_that_failed_to_run() -> None:
    """Every recorded many-part gate row replayed through the row rule from what it kept (its
    ``failing_ids``, the patch for what the arm wrote; no baseline outcome is recorded): each
    named file is the file of a suite-level failing id of that row. Measured, not asserted: how
    many gates name one and how many of those read compiled today and would not."""
    gates = naming = suites = flipping = 0
    for row in sweep_journal_rows():
        payload = row.payload
        gate = ((payload.get("score") or {}).get("detail") or {}).get("gate") or {}
        by_service = gate.get("by_service")
        if row.error or not isinstance(by_service, dict) or not by_service:
            continue
        if not all(isinstance(r, dict) and "source" in r for r in by_service.values()):
            continue
        gates += 1
        patch = row.path.parent / f"diff-{payload.get('arm')}-{payload.get('trial')}.patch"
        added = (
            added_lines_of_patch(patch.read_text(encoding="utf-8", errors="replace"))
            if patch.is_file()
            else {}
        )
        rows = json.loads(json.dumps(by_service))
        for name, entry in rows.items():
            ids = [str(i) for i in entry.get("failing_ids") or []]
            node_gate.mark_suites_failed_to_run(
                name, entry, dict.fromkeys(ids, "fail"), None, set(_written_in_row(name, added))
            )
            for file in entry.get("suites_failed_to_run", []):
                assert f"{name}::{file}::{node_gate.JEST_SUITE_FAILED}" in ids
        total, named, arm, _ = node_gate.suites_failed_totals(rows)
        naming += bool(total)
        suites += total
        flipping += bool(arm and gate.get("compiled"))
        if total:
            assert named and node_gate.suites_failed_clause(total, 0).startswith("; ")
    measure(
        "recorded many-part gates, replayed for suites that failed to run",
        gates=gates,
        naming_a_suite_that_failed_to_run=naming,
        suites_named=suites,
        reading_compiled_today_and_not_after=flipping,
    )
