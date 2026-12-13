"""The baseline says which modules did not compile, and `touched` is the patch's.

The preflight report and the shared baseline page carry `modules_not_compiling`, so the
classification finds the baseline modules, and `touched` holds only a module the patch changed a
path under.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from autonomous_agent.contracts import IntegrationReport
from autonomous_agent.harness import flow_facts
from autonomous_agent.nodes import test_preflight
from autonomous_agent.nodes.terminal import (
    BUILD_FAILED_COMPILED,
    BUILD_FAILED_NOT_COMPILED,
    build_headline,
    failed_tests_cell,
)
from autonomous_agent.nodes.test_preflight import (
    FAILING_NEW_KEY,
    NON_COMPILING_KEY,
    TEST_REPAIRS_KEY,
    Baseline,
    FailingTest,
    PreflightReport,
    baseline_block,
    baseline_page,
    classify_after_build,
)

TEST = "pkg.AlphaTest#one"
#: One shape an integration report uses: the module, a colon, a sentence.
MODULE_FAILURE = "mod-b: module does not compile - source option 7 is no longer supported"


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def _ledger(tmp_path: Path, *, touch: str) -> dict[str, Any]:
    run_dir = tmp_path / "runs" / "r1"
    workspace = run_dir / "workspace"
    for module in ("mod-a", "mod-b"):
        (workspace / module / "src").mkdir(parents=True)
        (workspace / module / "src" / "A.java").write_text("class A {}\n", encoding="utf-8")
    _git(workspace, "init", "-q")
    _git(workspace, "add", "-A")
    _git(workspace, "-c", "user.email=a@b.c", "-c", "user.name=t", "commit", "-q", "-m", "base")
    (workspace / touch / "src" / "A.java").write_text("class A { int x; }\n", encoding="utf-8")
    return {
        "run_id": "r1",
        "run_dir": str(run_dir),
        "workspace": str(workspace),
        "implement_code": True,
    }


def _classified(
    tmp_path: Path, *, touch: str, modules: list[str]
) -> tuple[dict[str, Any], dict[str, Any]]:
    ledger = _ledger(tmp_path, touch=touch)
    model = IntegrationReport(
        build_ok=False,
        compiled=False,
        workspace_present=True,
        tests_passed=10,
        tests_failed=2,
        baseline_failing=[TEST],
        failures=[MODULE_FAILURE],
        status_markdown="x",
    )
    classify_after_build(
        ledger,
        Baseline(failed=[TEST], modules_not_compiling=modules, source="report"),
        SimpleNamespace(structured_output=model),
        newer_than=None,
        parse=lambda *_a, **_k: {},
    )
    return ledger, model.model_dump()


# --- the preflight report and the baseline page ---------------------------------------------------


def test_the_preflight_report_carries_the_modules_into_the_baseline(tmp_path: Path) -> None:
    report = PreflightReport(
        command="build test",
        tests_passed=3,
        tests_failed=1,
        failures=[FailingTest(test=TEST, error="boom")],
        modules_not_compiling=["`mod-b/`", "mod-b", " "],
    )
    runner = test_preflight.TestPreflight(None, {"workspace": str(tmp_path)}, workspace=tmp_path)
    baseline = runner._baseline(report, {}, 1.0)
    assert baseline is not None
    assert baseline.failed == [TEST]
    assert baseline.modules_not_compiling == ["mod-b"]
    assert Baseline.from_dict(baseline.as_dict()).modules_not_compiling == ["mod-b"]
    # A ledger without the field reads as an empty list.
    assert Baseline.from_dict({"failed": [TEST]}).modules_not_compiling == []


def test_the_reports_on_disk_keep_the_reports_module_list(tmp_path: Path) -> None:
    report = PreflightReport(command="build test", modules_not_compiling=["mod-b"])
    runner = test_preflight.TestPreflight(None, {"workspace": str(tmp_path)}, workspace=tmp_path)
    baseline = runner._baseline(
        report, {TEST: test_preflight.SurefireCase(TEST, "fail", "boom")}, 1.0
    )
    assert baseline is not None and baseline.source == "surefire"
    assert baseline.modules_not_compiling == ["mod-b"]


def test_the_page_and_the_block_name_the_modules() -> None:
    baseline = Baseline(failed=[TEST], modules_not_compiling=["mod-b"], source="report")
    page = baseline_page(baseline)
    assert "## Modules that did not compile (preflight)" in page and "- `mod-b`" in page
    block = baseline_block(baseline, audience="integration")["text"]
    assert "`mod-b`" in block and "did not compile" in block
    # Nothing is added for a baseline without one.
    plain = Baseline(failed=[TEST], source="report")
    assert "Modules that did not compile" not in baseline_page(plain)
    assert "mod-b" not in baseline_block(plain)["text"]


# --- the classification and the headline ----------------------------------------------------------


def test_an_untouched_module_on_the_baseline_list_is_not_blamed_on_the_run(tmp_path: Path) -> None:
    ledger, data = _classified(tmp_path, touch="mod-a", modules=["mod-b"])
    record = ledger[TEST_REPAIRS_KEY]
    assert record[NON_COMPILING_KEY] == {
        "touched": [],
        "untouched_baseline": ["mod-b"],
        "untouched_off_baseline": [],
    }
    # The module's line is a baseline failure, not a new one; it is still one failed test.
    assert record[FAILING_NEW_KEY] == []
    assert record["baseline_failing_now"] == [TEST, "mod-b"]
    assert failed_tests_cell(data, ledger) == "2 (2 at baseline, 0 new)"
    state, cells, _notes = build_headline(data, ledger)
    assert state == BUILD_FAILED_COMPILED
    assert "1 baseline module does not compile" in cells and "`mod-b`" in cells


def test_a_module_the_patch_touches_still_reads_touched(tmp_path: Path) -> None:
    ledger, data = _classified(tmp_path, touch="mod-b", modules=["mod-b"])
    assert ledger[TEST_REPAIRS_KEY][NON_COMPILING_KEY] == {
        "touched": ["mod-b"],
        "untouched_baseline": [],
        "untouched_off_baseline": [],
    }
    assert build_headline(data, ledger)[0] == BUILD_FAILED_NOT_COMPILED


def test_touched_is_the_patchs_and_an_untouched_module_off_the_baseline_keeps_the_verdict(
    tmp_path: Path,
) -> None:
    """The module is on no baseline list and the patch holds no path under it.
    It is not `touched` - the patch decides that - and not `untouched_baseline` either, since no
    baseline says so; the report's `did not compile` stands (a changed dependency can do this)."""
    ledger, data = _classified(tmp_path, touch="mod-a", modules=[])
    record = ledger[TEST_REPAIRS_KEY]
    assert record[NON_COMPILING_KEY] == {
        "touched": [],
        "untouched_baseline": [],
        "untouched_off_baseline": ["mod-b"],
    }
    assert record[FAILING_NEW_KEY] == [MODULE_FAILURE]
    state, cells, _notes = build_headline(data, ledger)
    assert state == BUILD_FAILED_NOT_COMPILED and "baseline module" not in cells


# --- the dump -------------------------------------------------------------------------------------


def _found(tmp_path: Path, split: dict[str, list[str]]) -> dict[str, Any]:
    artifact = {"build_ok": False, "compiled": False, "tests_passed": 3, "tests_failed": 1}
    event = {
        "node": "test_repairs",
        "phase": "done",
        "baseline_failing_now": ["mod-b"],
        "failing_new": [],
        NON_COMPILING_KEY: split,
    }
    x_dir = tmp_path / "x"
    role = x_dir / "agents" / flow_facts.INTEGRATION_DIRS[0]
    role.mkdir(parents=True)
    (role / "output.json").write_text(
        json.dumps({"ok": True, "artifact": artifact}), encoding="utf-8"
    )
    (x_dir / "trace.jsonl").write_text(json.dumps(event) + "\n", encoding="utf-8")
    found = flow_facts._integration(x_dir, [event])
    assert found is not None
    return found


def test_the_dump_keeps_the_reports_word_over_a_module_off_the_baseline(tmp_path: Path) -> None:
    found = _found(
        tmp_path / "off",
        {"touched": [], "untouched_baseline": ["mod-b"], "untouched_off_baseline": ["mod-c"]},
    )
    assert found["compiled"] is False
    assert found["baseline_modules_not_compiling"] == ["mod-b"]
    found = _found(
        tmp_path / "on",
        {"touched": [], "untouched_baseline": ["mod-b"], "untouched_off_baseline": []},
    )
    assert found["compiled"] is True
