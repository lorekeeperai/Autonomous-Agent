"""The build verdict is over the modules the run touched.

The repair classification records which non-compiling modules the run touched; the headline judges
`compiled` over those and names the untouched modules that fail at the baseline apart. Such a
module is still one failed test in the headline.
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
    BUILD_OK,
    build_headline,
    failed_tests_cell,
)
from autonomous_agent.nodes.test_preflight import (
    NON_COMPILING_KEY,
    TEST_REPAIRS_KEY,
    Baseline,
    classify_after_build,
)

TEST = "pkg.AlphaTest#one"
MODULE = "mod-b (module, not a test: compilation failed, so its tests never ran)"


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


def _classified(tmp_path: Path, *, touch: str, **report: Any) -> tuple[dict[str, Any], Any]:
    ledger = _ledger(tmp_path, touch=touch)
    fields: dict[str, Any] = {
        "build_ok": False,
        "compiled": False,
        "workspace_present": True,
        "tests_passed": 10,
        "tests_failed": 2,
        "baseline_failing": [TEST, MODULE],
        "status_markdown": "x",
    }
    fields.update(report)
    model = IntegrationReport(**fields)
    classify_after_build(
        ledger,
        Baseline(failed=[TEST, MODULE], source="report"),
        SimpleNamespace(structured_output=model),
        newer_than=None,
        parse=lambda *_a, **_k: {},
    )
    return ledger, model.model_dump()


def test_an_untouched_baseline_module_is_named_apart_and_the_build_reads_ok(
    tmp_path: Path,
) -> None:
    ledger, data = _classified(tmp_path, touch="mod-a", build_ok=True)
    assert ledger[TEST_REPAIRS_KEY][NON_COMPILING_KEY] == {
        "touched": [],
        "untouched_baseline": ["mod-b"],
        "untouched_off_baseline": [],
    }
    state, cells, notes = build_headline(data, ledger)
    assert state == BUILD_OK
    assert "1 baseline module does not compile" in cells
    assert "`mod-b`" in cells
    assert not any("did not compile.**" in note for note in notes)
    assert any("mod-b" in note and "did not touch" in note for note in notes)
    # The count rule holds: the module is still one failed test.
    assert failed_tests_cell(data, ledger) == "2 (2 at baseline, 0 new)"


def test_a_non_zero_exit_over_an_untouched_baseline_module_is_failed_compiled(
    tmp_path: Path,
) -> None:
    ledger, data = _classified(tmp_path, touch="mod-a")
    state, cells, _notes = build_headline(data, ledger)
    assert state == BUILD_FAILED_COMPILED
    assert "1 baseline module does not compile" in cells


def test_a_touched_module_that_does_not_compile_is_did_not_compile(tmp_path: Path) -> None:
    ledger, data = _classified(tmp_path, touch="mod-b")
    assert ledger[TEST_REPAIRS_KEY][NON_COMPILING_KEY] == {
        "touched": ["mod-b"],
        "untouched_baseline": [],
        "untouched_off_baseline": [],
    }
    state, cells, _notes = build_headline(data, ledger)
    assert state == BUILD_FAILED_NOT_COMPILED
    assert "baseline module" not in cells


def test_a_module_off_the_baseline_list_counts_against_the_run(tmp_path: Path) -> None:
    ledger, data = _classified(
        tmp_path, touch="mod-b", failures=["mod-a (module: compilation failed)"]
    )
    record = ledger[TEST_REPAIRS_KEY][NON_COMPILING_KEY]
    # `touched` is the patch's; the untouched module no baseline holds is named apart and counts
    # against the run all the same.
    assert record["touched"] == ["mod-b"]
    assert record["untouched_off_baseline"] == ["mod-a"]
    assert build_headline(data, ledger)[0] == BUILD_FAILED_NOT_COMPILED


def test_without_the_record_the_reports_own_word_stands(tmp_path: Path) -> None:
    ledger, data = _classified(tmp_path, touch="mod-a")
    del ledger[TEST_REPAIRS_KEY][NON_COMPILING_KEY]
    state, cells, _notes = build_headline(data, ledger)
    assert state == BUILD_FAILED_NOT_COMPILED and "baseline module" not in cells
    # A report that named no module: nothing is known, nothing is overridden.
    ledger, data = _classified(tmp_path / "second", touch="mod-a", baseline_failing=[TEST])
    ledger[TEST_REPAIRS_KEY][NON_COMPILING_KEY] = {"touched": [], "untouched_baseline": []}
    assert build_headline(data, ledger)[0] == BUILD_FAILED_NOT_COMPILED


def _x_dir(tmp_path: Path, events: list[dict[str, Any]], artifact: dict[str, Any]) -> Path:
    x_dir = tmp_path / "x"
    role = x_dir / "agents" / flow_facts.INTEGRATION_DIRS[0]
    role.mkdir(parents=True)
    (role / "output.json").write_text(
        json.dumps({"ok": True, "artifact": artifact}), encoding="utf-8"
    )
    (x_dir / "trace.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in events), encoding="utf-8"
    )
    return x_dir


def test_the_dump_reads_compiled_over_the_touched_modules(tmp_path: Path) -> None:
    artifact = {"build_ok": False, "compiled": False, "tests_passed": 3, "tests_failed": 1}
    event = {
        "node": "test_repairs",
        "phase": "done",
        "baseline_failing_now": [MODULE],
        "failing_new": [],
        NON_COMPILING_KEY: {"touched": [], "untouched_baseline": ["mod-b"]},
    }
    found = flow_facts._integration(_x_dir(tmp_path, [event], artifact), [event])
    assert found is not None
    assert found["compiled"] is True and found["compiled_reported"] is False
    assert found["baseline_modules_not_compiling"] == ["mod-b"]

    touched = {**event, NON_COMPILING_KEY: {"touched": ["mod-b"], "untouched_baseline": []}}
    found = flow_facts._integration(_x_dir(tmp_path / "t", [touched], artifact), [touched])
    assert found is not None and found["compiled"] is False
    assert found["baseline_modules_not_compiling"] == []

    # A record without the field: the report's own word, and the list says why it is absent.
    old = {k: v for k, v in event.items() if k != NON_COMPILING_KEY}
    found = flow_facts._integration(_x_dir(tmp_path / "o", [old], artifact), [old])
    assert found is not None and found["compiled"] is False
    assert found["baseline_modules_not_compiling"] == {
        "not_applicable": "recorded before AA-667: the classification names no modules"
    }
