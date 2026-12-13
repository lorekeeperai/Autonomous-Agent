"""A non-compiling module named only among the report's baseline failures.

An integration report can name the module that does not compile only inside `baseline_failing`,
with `failures` empty. A module entry of that list is read as a module, so the split of the
non-compiling modules reads the one the report named instead of every module of the baseline; a
plain test id stays a test id.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from autonomous_agent.contracts import IntegrationReport
from autonomous_agent.nodes.test_preflight import (
    FAILING_NEW_KEY,
    NON_COMPILING_FROM_KEY,
    NON_COMPILING_KEY,
    TEST_REPAIRS_KEY,
    Baseline,
    classify_after_build,
)

TEST = "pkg.AlphaTest#one"
EMPTY_SPLIT: dict[str, list[str]] = {
    "touched": [],
    "untouched_baseline": [],
    "untouched_off_baseline": [],
}


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def _record(
    tmp_path: Path,
    *,
    touch: str,
    modules: list[str],
    baseline_failing: list[str],
    compiled: bool | None = False,
) -> dict[str, Any]:
    run_dir = tmp_path / "runs" / "r1"
    workspace = run_dir / "workspace"
    for module in ("mod-a", "mod-b", "mod-c"):
        (workspace / module / "src").mkdir(parents=True)
        (workspace / module / "src" / "A.java").write_text("class A {}\n", encoding="utf-8")
    _git(workspace, "init", "-q")
    _git(workspace, "add", "-A")
    _git(workspace, "-c", "user.email=a@b.c", "-c", "user.name=t", "commit", "-q", "-m", "base")
    (workspace / touch / "src" / "A.java").write_text("class A { int x; }\n", encoding="utf-8")
    ledger: dict[str, Any] = {
        "run_id": "r1",
        "run_dir": str(run_dir),
        "workspace": str(workspace),
        "implement_code": True,
    }
    model = IntegrationReport(
        build_ok=False,
        compiled=compiled,
        workspace_present=True,
        tests_passed=10,
        tests_failed=2,
        baseline_failing=baseline_failing,
        failures=[],
        status_markdown="x",
    )
    classify_after_build(
        ledger,
        Baseline(failed=[TEST], modules_not_compiling=modules, source="report"),
        SimpleNamespace(structured_output=model),
        newer_than=None,
        parse=lambda *_a, **_k: {},
    )
    record: dict[str, Any] = ledger[TEST_REPAIRS_KEY]
    return record


def test_the_module_named_among_the_baseline_failures_is_the_one_read(tmp_path: Path) -> None:
    """Two baseline modules, the report names one of them - only in `baseline_failing`: that one is
    on the list, the other (which the patch touches) is not read in its place."""
    record = _record(
        tmp_path,
        touch="mod-a",
        modules=["mod-a", "mod-b"],
        baseline_failing=[TEST, "mod-b (does not compile)"],
    )
    assert record[NON_COMPILING_KEY] == {**EMPTY_SPLIT, "untouched_baseline": ["mod-b"]}
    assert record["baseline_failing_now"] == [TEST, "mod-b"]
    assert record[FAILING_NEW_KEY] == []
    # The report named a module, so nothing was inferred from the baseline.
    assert NON_COMPILING_FROM_KEY not in record


def test_a_named_module_the_baseline_does_not_hold_keeps_the_reports_verdict(
    tmp_path: Path,
) -> None:
    record = _record(
        tmp_path, touch="mod-a", modules=[], baseline_failing=[TEST, "mod-c: compilation error"]
    )
    assert record[NON_COMPILING_KEY] == {**EMPTY_SPLIT, "untouched_off_baseline": ["mod-c"]}
    assert record["baseline_failing_now"] == [TEST]


def test_a_named_module_the_patch_touches_is_touched(tmp_path: Path) -> None:
    record = _record(tmp_path, touch="mod-b", modules=["mod-b"], baseline_failing=[TEST, "mod-b/"])
    assert record[NON_COMPILING_KEY] == {**EMPTY_SPLIT, "touched": ["mod-b"]}


def test_a_plain_test_id_stays_a_test_id(tmp_path: Path) -> None:
    """No module entry: the list is the test ids' alone - with and without a `#` - and the split
    is the baseline's module, read because the report named none."""
    record = _record(tmp_path, touch="mod-a", modules=[], baseline_failing=[TEST, "pkg.BetaTest"])
    assert record[NON_COMPILING_KEY] == EMPTY_SPLIT
    assert record["baseline_failing_now"] == [TEST]
    inferred = _record(
        tmp_path / "second", touch="mod-a", modules=["mod-b"], baseline_failing=[TEST]
    )
    assert inferred[NON_COMPILING_KEY] == {**EMPTY_SPLIT, "untouched_baseline": ["mod-b"]}
    assert inferred[NON_COMPILING_FROM_KEY] == "baseline"
