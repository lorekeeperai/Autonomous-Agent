"""The gate reads only its own surefire reports.

A test preflight leaves a report directory in every module, and an agent arm running Maven in a module the
gate does not rebuild adds its own. The gate
moves every pre-existing `<module>/target/surefire-reports` to `surefire-reports.pre-gate` before it runs Maven,
records what it moved (`GateResult.moved_aside`), and reads only what it produced; the built / stale partition
stays as defence in depth and its clause prints only when something was actually ignored.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.harness import abx_flow, maven
from autonomous_agent.harness.abx_harness import Trial
from autonomous_agent.harness.accounting import Metrics
from autonomous_agent.harness.arm_run import _moved_aside_cell
from autonomous_agent.harness.maven import (
    PRE_GATE_REPORTS,
    GateResult,
    move_reports_aside,
    run_gate,
)
from tests.harness.report_support import _report
from tests.harness.test_maven import _POM_WITH_NAME, _fake_build, _write_pom, _write_reports

ROOT = Path(__file__).resolve().parents[2]
OPERATOR_DOCS = ("docs/architecture.md", "docs/gotchas.md")


def _trial(status: str = "ok", arm: str = "x") -> Trial:
    return Trial(task_id="t", arm=arm, trial=1, status=status, metrics=Metrics())


_SUMMARY_TWO_BUILT = (
    "[INFO] Reactor Summary:\n"
    "[INFO] \n"
    "[INFO] ts-a 1.0 ...................................... SUCCESS [  2.000 s]\n"
    "[INFO] ts-b 1.0 ...................................... SUCCESS [  2.000 s]\n"
    "[INFO] BUILD SUCCESS\n"
)
_SUMMARY_ONE_BUILT = (
    "[INFO] Reactor Summary:\n"
    "[INFO] \n"
    "[INFO] ts-contacts 1.0 ...................................... SUCCESS [  2.000 s]\n"
    "[INFO] BUILD SUCCESS\n"
)
_BASELINE = {"C#old1": "fail", "C#old2": "pass", "C#ok": "fail", "C#red": "fail"}


def _pre_gate(worktree: Path, module: str) -> Path:
    return worktree / module / "target" / PRE_GATE_REPORTS


def _four_modules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> GateResult:
    """Four modules with a report each (the preflight's sweep); the runner builds two of them."""
    for module in ("ts-a", "ts-b", "ts-c", "ts-d"):
        _write_pom(tmp_path, module, _POM_WITH_NAME.format(artifact=module, name=module))
        _write_reports(tmp_path, module, {"old1": "fail", "old2": "pass"})
    _fake_build(
        monkeypatch,
        {"ts-a": {"ok": "pass", "red": "fail"}, "ts-b": {"other": "pass"}},
        _SUMMARY_TWO_BUILT,
    )
    return run_gate(tmp_path, ("ts-a", "ts-b"), tmp_path / "m2", 60, _BASELINE, "/rt")


def test_pre_gate_reports_are_moved_aside_and_only_the_runners_reports_are_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = _four_modules(tmp_path, monkeypatch)
    for module in ("ts-a", "ts-b", "ts-c", "ts-d"):
        assert (_pre_gate(tmp_path, module) / "TEST-C.xml").exists(), f"{module}: report not moved"
    for module in ("ts-c", "ts-d"):
        assert not (tmp_path / module / "target" / "surefire-reports").exists()
    assert g.moved_aside == {"modules": 4, "reports": 4}
    assert g.findings == []
    # Only the runner's fresh reports are read: ts-a (2 cases) + ts-b (1 case, a distinct name).
    assert g.tests_total == 3 and g.current_failures == 1
    assert g.stale_modules == [] and g.stale_reports_ignored == 0
    assert "stale" not in g.summary
    assert g.regressions == [] and g.newly_passing == ["C#ok"]
    assert {"moved_aside", "findings"} <= set(g.as_dict())
    assert g.as_dict()["moved_aside"] == {"modules": 4, "reports": 4}


def test_an_existing_pre_gate_directory_is_merged_and_a_duplicate_is_suffixed(
    tmp_path: Path,
) -> None:
    module = "ts-a"
    _write_pom(tmp_path, module, _POM_WITH_NAME.format(artifact=module, name=module))
    earlier = _pre_gate(tmp_path, module)
    earlier.mkdir(parents=True)
    (earlier / "TEST-C.xml").write_text("earlier gate", encoding="utf-8")
    _write_reports(tmp_path, module, {"x": "pass"})
    fresh = tmp_path / module / "target" / "surefire-reports"
    (fresh / "TEST-D.xml").write_text("second class", encoding="utf-8")
    first_text = (fresh / "TEST-C.xml").read_text(encoding="utf-8")

    moved, findings = move_reports_aside(tmp_path)

    assert moved == {"modules": 1, "reports": 2} and findings == []
    assert not fresh.exists()
    assert (earlier / "TEST-C.xml").read_text(
        encoding="utf-8"
    ) == "earlier gate", "never overwritten"
    assert (earlier / "TEST-C.xml.1").read_text(
        encoding="utf-8"
    ) == first_text, "duplicate suffixed"
    assert (earlier / "TEST-D.xml").read_text(encoding="utf-8") == "second class"


def test_a_rename_failure_records_none_and_a_finding_and_the_gate_proceeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for module in ("ts-a", "ts-stale"):
        _write_pom(tmp_path, module, _POM_WITH_NAME.format(artifact=module, name=module))
    _write_reports(tmp_path, "ts-stale", {"s1": "fail", "s2": "fail", "s3": "pass"})

    def _boom(self: Path, target: Path) -> Path:
        raise OSError(f"read-only: {self}")

    monkeypatch.setattr(Path, "rename", _boom)
    _fake_build(monkeypatch, {"ts-a": {"ok": "pass"}}, _SUMMARY_TWO_BUILT.replace("ts-b", "ts-a"))
    g = run_gate(tmp_path, ("ts-a",), tmp_path / "m2", 60, _BASELINE, "/rt")
    assert g.moved_aside is None
    assert len(g.findings) == 1 and "ts-stale" in g.findings[0] and "read-only" in g.findings[0]
    # The report stayed: the gate names it stale and ignores it.
    assert g.stale_modules == ["ts-stale"] and g.stale_reports_ignored == 3
    assert "3 stale surefire results in 1 unbuilt module(s) ignored" in g.summary
    assert g.tests_total == 1


def test_t1141_arm_b_shape_loses_the_clause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One unbuilt module with a 41-case report (the arm's own Maven run), one module the gate builds."""
    for module in ("ts-contacts", "ts-admin"):
        _write_pom(tmp_path, module, _POM_WITH_NAME.format(artifact=module, name=module))
    _write_reports(tmp_path, "ts-admin", {f"t{i}": "fail" if i % 2 else "pass" for i in range(41)})
    _fake_build(monkeypatch, {"ts-contacts": {"ok": "pass", "red": "fail"}}, _SUMMARY_ONE_BUILT)
    g = run_gate(tmp_path, ("ts-contacts",), tmp_path / "m2", 60, _BASELINE, "/rt")
    assert g.moved_aside == {"modules": 1, "reports": 1}
    assert g.stale_modules == [] and g.stale_reports_ignored == 0
    assert g.summary == "2 tests; 1 failing (baseline 3); 0 regressions, 1 newly passing"
    assert (_pre_gate(tmp_path, "ts-admin") / "TEST-C.xml").exists()


def test_the_stale_clause_prints_only_when_reports_were_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A report with no test cases in an unbuilt module is still stale, and still not a clause."""
    for module in ("ts-a", "ts-empty"):
        _write_pom(tmp_path, module, _POM_WITH_NAME.format(artifact=module, name=module))
    # The fake runner writes after the sweep, so this is how a stale report can still occur.
    _fake_build(
        monkeypatch,
        {"ts-a": {"ok": "pass"}, "ts-empty": {}},
        _SUMMARY_TWO_BUILT.replace("ts-b", "ts-a"),
    )
    g = run_gate(tmp_path, ("ts-a",), tmp_path / "m2", 60, _BASELINE, "/rt")
    assert g.stale_modules == ["ts-empty"] and g.stale_reports_ignored == 0
    assert "stale" not in g.summary
    assert g.moved_aside == {"modules": 0, "reports": 0}


def test_a_gate_that_does_not_run_moves_nothing(tmp_path: Path) -> None:
    _write_pom(tmp_path, "ts-a", _POM_WITH_NAME.format(artifact="ts-a", name="ts-a"))
    _write_reports(tmp_path, "ts-a", {"x": "pass"})
    g = run_gate(tmp_path, ("ts-a",), tmp_path / "m2", 60, {}, None)
    assert g.moved_aside is None and g.findings == []
    assert (tmp_path / "ts-a" / "target" / "surefire-reports" / "TEST-C.xml").exists()
    assert not _pre_gate(tmp_path, "ts-a").exists()


def test_the_report_and_the_flow_show_the_moved_aside_row(tmp_path: Path) -> None:
    x = _trial("ok", arm="x")
    x.score.detail["gate"] = {"tests_total": 42, "moved_aside": {"modules": 36, "reports": 73}}
    clean = _trial("ok", arm="b")
    clean.score.detail["gate"] = {"tests_total": 25, "moved_aside": {"modules": 0, "reports": 0}}
    old = _trial("ok", arm="a")
    old.score.detail["gate"] = {"tests_total": 3}
    text = _report(tmp_path, a=old, b=clean, x=x)
    assert "| surefire reports moved aside | not recorded | 0 | 73 reports in 36 modules |" in text
    failed = _trial("ok", arm="a")
    failed.score.detail["gate"] = {"moved_aside": None, "findings": ["ts-a: read-only"]}
    assert _moved_aside_cell(failed) == "not moved (finding)"

    span = {"started_at": 1.0, "finished_at": 2.0}
    arm = abx_flow._arm_record(tmp_path, "b", clean, span, "t")
    assert arm.moved_aside == {"modules": 0, "reports": 0}
    assert abx_flow._moved_aside_cell(arm) == "0"
    arm_x = abx_flow._arm_record(tmp_path, "x", x, span, "t")
    assert abx_flow._moved_aside_cell(arm_x) == "73 reports in 36 modules"
    older = abx_flow._arm_record(tmp_path, "a", old, span, "t")
    assert older.moved_aside is None and abx_flow._moved_aside_cell(older) == abx_flow.NOT_RECORDED
    assert isinstance(Trial(task_id="t", arm="x", trial=1, status="ok"), Trial)


def test_exit_criteria_gate_reads_only_its_own_surefire_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Checks that the gate reads only the surefire reports it produced."""
    g = _four_modules(tmp_path, monkeypatch)
    assert g.moved_aside == {"modules": 4, "reports": 4}
    for module in ("ts-a", "ts-b", "ts-c", "ts-d"):
        assert (_pre_gate(tmp_path, module) / "TEST-C.xml").exists()
    assert g.stale_modules == [] and g.stale_reports_ignored == 0
    assert "stale" not in g.summary
    assert {"moved_aside", "findings"} <= set(g.as_dict())
    assert maven.PRE_GATE_REPORTS == "surefire-reports.pre-gate"
    for name in OPERATOR_DOCS:
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "surefire-reports.pre-gate" in text, f"{name} lacks the new path"
