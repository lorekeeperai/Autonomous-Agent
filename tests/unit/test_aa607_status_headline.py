"""The `status.md` headline separates failures at baseline from new ones.

The headline reads both figures off the repair classification's record
(`ledger["test_repairs"]`) - the one the journal carries - and not the integration report's own
count; a baseline entry that is a module rather than a test counts once on every side.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from autonomous_agent.contracts import IntegrationReport
from autonomous_agent.nodes.diff import changed_paths
from autonomous_agent.nodes.terminal import failed_tests_cell
from autonomous_agent.nodes.test_preflight import (
    TEST_REPAIRS_KEY,
    Baseline,
    SurefireCase,
    baseline_block,
    classify_after_build,
    classify_repairs,
)

BASE = ["pkg.AlphaTest#one", "pkg.AlphaTest#two", "pkg.BetaTest#three"]


def _ledger(tmp_path: Path) -> dict[str, Any]:
    run_dir = tmp_path / "runs" / "r1"
    (run_dir / "workspace").mkdir(parents=True, exist_ok=True)
    return {
        "run_id": "r1",
        "run_dir": str(run_dir),
        "workspace": str(run_dir / "workspace"),
        "implement_code": True,
    }


def _report(**fields: Any) -> Any:
    report = IntegrationReport(
        build_ok=False, compiled=True, tests_passed=10, tests_failed=0, status_markdown="x"
    ).model_copy(update=fields)
    return SimpleNamespace(structured_output=report)


def _cases(failing: list[str], passing: list[str]) -> Any:
    cases = {t: SurefireCase(t, "fail", "boom") for t in failing}
    cases.update({t: SurefireCase(t, "pass") for t in passing})
    return lambda *_args, **_kwargs: cases


def test_three_baseline_failures_and_no_new_one(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    classify_after_build(
        ledger,
        Baseline(failed=BASE, source="surefire"),
        _report(),
        newer_than=None,
        parse=_cases(BASE, ["pkg.GammaTest#ok"]),
    )
    record = ledger[TEST_REPAIRS_KEY]
    assert record["baseline_failing_now"] == sorted(BASE) and record["failing_new"] == []
    assert failed_tests_cell({"tests_failed": 0}, ledger) == "3 (3 at baseline, 0 new)"


def test_a_new_failure_is_counted_apart(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    classify_after_build(
        ledger,
        Baseline(failed=BASE, source="surefire"),
        _report(),
        newer_than=None,
        parse=_cases([*BASE[:2], "pkg.NewTest#broken"], [BASE[2]]),
    )
    assert ledger[TEST_REPAIRS_KEY]["failing_new"] == ["pkg.NewTest#broken"]
    assert failed_tests_cell({"tests_failed": 7}, ledger) == "3 (2 at baseline, 1 new)"


def test_without_reports_on_disk_the_new_failures_are_the_reports_own(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    classify_after_build(
        ledger,
        Baseline(failed=BASE, source="report"),
        _report(failures=["pkg.NewTest#broken: boom", BASE[0]], baseline_failing=BASE),
        newer_than=None,
        parse=lambda *_a, **_k: {},
    )
    assert ledger[TEST_REPAIRS_KEY]["failing_new"] == ["pkg.NewTest#broken: boom"]
    assert failed_tests_cell({"tests_failed": 1}, ledger) == "4 (3 at baseline, 1 new)"


def test_without_a_classification_the_headline_is_the_reports_count(tmp_path: Path) -> None:
    assert failed_tests_cell({"tests_failed": 5}, _ledger(tmp_path)) == "5"
    assert failed_tests_cell({}, _ledger(tmp_path)) == "0"
    # A record without the field: no split is claimed.
    ledger = _ledger(tmp_path)
    ledger[TEST_REPAIRS_KEY] = {"baseline_failing_now": BASE}
    assert failed_tests_cell({"tests_failed": 5}, ledger) == "5"


def test_a_module_that_does_not_compile_counts_once_everywhere(tmp_path: Path) -> None:
    """One baseline entry names a module, not a test; no report on disk ever holds it."""
    module = "mod-a (module did not compile; tests not run)"
    baseline = Baseline(failed=[*BASE[:2], module], source="report")
    ledger = _ledger(tmp_path)
    classify_after_build(
        ledger, baseline, _report(), newer_than=None, parse=_cases(BASE[:2], ["pkg.GammaTest#ok"])
    )
    record = ledger[TEST_REPAIRS_KEY]
    assert len(record["baseline_failing_now"]) == 3 == record["baseline_failed"]
    assert failed_tests_cell({"tests_failed": 0}, ledger) == "3 (3 at baseline, 0 new)"
    brief = baseline_block(baseline, audience="integration")["text"]
    assert "PREFLIGHT_FAILED_TESTS: 3 " in brief
    assert "names a module rather than a test" in brief and "counts as one" in brief


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def _clone(path: Path, files: dict[str, str]) -> None:
    path.mkdir(parents=True)
    for name, text in files.items():
        (path / name).parent.mkdir(parents=True, exist_ok=True)
        (path / name).write_text(text, encoding="utf-8")
    _git(path, "init", "-q")
    _git(path, "add", "-A")
    _git(path, "-c", "user.email=a@b.c", "-c", "user.name=t", "commit", "-q", "-m", "base")


def test_a_declared_repair_in_an_estate_of_clones_is_related_not_incidental(
    tmp_path: Path,
) -> None:
    """On an estate the changed paths are each clone's own, so a declared repair whose file
    changed is `related` - what the journal's reconciliation calls matched - however many untouched
    files the clones hold."""
    workspace = tmp_path / "workspace"
    untouched = {f"src/main/java/pkg/Other{i}.java": "class X {}\n" for i in range(260)}
    _clone(workspace / "start-repo", {"src/main/java/pkg/Pay.java": "class Pay {}\n", **untouched})
    _clone(workspace / "scratch" / "other-repo", dict(untouched))
    changed_file = workspace / "start-repo" / "src/main/java/pkg/Pay.java"
    changed_file.write_text("class Pay { int x; }\n", encoding="utf-8")

    changed = changed_paths(workspace)
    assert changed == ["start-repo/src/main/java/pkg/Pay.java"]
    verdict = classify_repairs(
        {"pkg.PayServiceImplTest#testPay"},
        changed,
        declared=[
            {
                "test": "pkg.PayServiceImplTest#testPay",
                "related_file": "src/main/java/pkg/Pay.java",
                "reason": "covers the change",
            }
        ],
    )
    assert verdict.related == ["pkg.PayServiceImplTest#testPay"] and verdict.incidental == []
