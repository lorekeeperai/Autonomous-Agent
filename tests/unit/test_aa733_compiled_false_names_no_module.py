"""`compiled: false` with no module named reads the baseline's modules.

The split of `touched` / `untouched_baseline` / `untouched_off_baseline` is built from the modules
the integration report's `failures` (or a still-failing baseline entry) name. When a report says
the tree did not compile and names no module, the baseline's non-compiling modules are read against
the patch's paths, so the headline is not `failed (did not compile)` over a module the run never
edited.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from autonomous_agent.contracts import IntegrationReport
from autonomous_agent.harness import flow_facts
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
    tmp_path: Path, *, touch: str, modules: list[str], compiled: bool | None = False
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The report's shape: `compiled: false`, an EMPTY `failures` list, the still-failing test on
    `baseline_failing`."""
    ledger = _ledger(tmp_path, touch=touch)
    model = IntegrationReport(
        build_ok=False,
        compiled=compiled,
        workspace_present=True,
        tests_passed=10,
        tests_failed=2,
        baseline_failing=[TEST],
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
    return ledger, model.model_dump()


def test_an_untouched_baseline_module_is_not_blamed_when_the_report_names_no_module(
    tmp_path: Path,
) -> None:
    ledger, data = _classified(tmp_path, touch="mod-a", modules=["mod-b"])
    record = ledger[TEST_REPAIRS_KEY]
    assert record[NON_COMPILING_KEY] == {**EMPTY_SPLIT, "untouched_baseline": ["mod-b"]}
    # The module is one failed test at the baseline, never a new failure.
    assert record["baseline_failing_now"] == [TEST, "mod-b"]
    assert record[FAILING_NEW_KEY] == []
    assert failed_tests_cell(data, ledger).startswith("2 (2 at baseline, 0 new")
    state, cells, notes = build_headline(data, ledger)
    assert state == BUILD_FAILED_COMPILED and state != BUILD_FAILED_NOT_COMPILED
    assert "1 baseline module does not compile" in cells and "`mod-b`" in cells
    assert not any("generated code did not compile" in note for note in notes)


def test_a_baseline_module_the_patch_touches_still_blames_the_run(tmp_path: Path) -> None:
    ledger, data = _classified(tmp_path, touch="mod-b", modules=["mod-b"])
    assert ledger[TEST_REPAIRS_KEY][NON_COMPILING_KEY] == {**EMPTY_SPLIT, "touched": ["mod-b"]}
    state, cells, _notes = build_headline(data, ledger)
    assert state == BUILD_FAILED_NOT_COMPILED and "baseline module" not in cells


def test_one_touched_module_among_the_baselines_keeps_the_verdict(tmp_path: Path) -> None:
    ledger, data = _classified(tmp_path, touch="mod-b", modules=["mod-a", "mod-b"])
    assert ledger[TEST_REPAIRS_KEY][NON_COMPILING_KEY] == {
        **EMPTY_SPLIT,
        "touched": ["mod-b"],
        "untouched_baseline": ["mod-a"],
    }
    assert build_headline(data, ledger)[0] == BUILD_FAILED_NOT_COMPILED


def test_no_baseline_module_keeps_todays_verdict(tmp_path: Path) -> None:
    ledger, data = _classified(tmp_path, touch="mod-a", modules=[])
    record = ledger[TEST_REPAIRS_KEY]
    assert record[NON_COMPILING_KEY] == EMPTY_SPLIT
    assert record["baseline_failing_now"] == [TEST]
    state, cells, _notes = build_headline(data, ledger)
    assert state == BUILD_FAILED_NOT_COMPILED and "baseline module" not in cells


def test_a_report_that_does_not_say_false_never_reads_the_baseline(tmp_path: Path) -> None:
    """`compiled: true` (or unknown) with a baseline module the report does not name: the module is
    not assumed to fail still, so it is neither split nor counted."""
    for index, compiled in enumerate((True, None)):
        ledger, _data = _classified(
            tmp_path / str(index), touch="mod-a", modules=["mod-b"], compiled=compiled
        )
        record = ledger[TEST_REPAIRS_KEY]
        assert record[NON_COMPILING_KEY] == EMPTY_SPLIT
        assert record["baseline_failing_now"] == [TEST]


def test_the_dump_clears_the_verdict_from_the_same_split(tmp_path: Path) -> None:
    ledger, data = _classified(tmp_path, touch="mod-a", modules=["mod-b"])
    event = {"node": "test_repairs", "phase": "done", **ledger[TEST_REPAIRS_KEY]}
    x_dir = tmp_path / "x"
    role = x_dir / "agents" / flow_facts.INTEGRATION_DIRS[0]
    role.mkdir(parents=True)
    (role / "output.json").write_text(json.dumps({"ok": True, "artifact": data}), encoding="utf-8")
    found = flow_facts._integration(x_dir, [event])
    assert found is not None
    assert found["compiled"] is True and found["compiled_reported"] is False
    assert found["baseline_modules_not_compiling"] == ["mod-b"]


def test_the_record_and_the_note_say_the_modules_were_read_from_the_baseline(
    tmp_path: Path,
) -> None:
    ledger, data = _classified(tmp_path / "unnamed", touch="mod-a", modules=["mod-b"])
    assert ledger[TEST_REPAIRS_KEY]["non_compiling_modules_from"] == "baseline"
    notes = build_headline(data, ledger)[2]
    assert any("named no module" in note for note in notes)
    assert not any("for that reason alone" in note for note in notes)
    # Nothing is added to a record whose split was not read from the baseline.
    plain, _data = _classified(tmp_path / "plain", touch="mod-a", modules=[])
    assert "non_compiling_modules_from" not in plain[TEST_REPAIRS_KEY]
