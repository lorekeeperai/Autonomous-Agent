"""Every `python -m <package>.<module>` entry point of the harness runs as a subprocess; `recorded`
is annotated.

Entry points: the `__main__` guard is the module's last statement, and the module runs - a helper
appended below the guard dies with `NameError` while every import-based test stays green.
Annotation: `tests/unit/test_task_gate.py`'s `recorded` loop variable is annotated.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

from autonomous_agent import processes

ROOT = Path(__file__).resolve().parents[2]
ENTRY_POINTS = (
    "autonomous_agent.harness.flow_gantt",
    "autonomous_agent.harness.activity_log",
    "autonomous_agent.harness.plan_measures",
)


def _is_main_guard(node: ast.stmt) -> bool:
    if not isinstance(node, ast.If):
        return False
    test = node.test
    return (
        isinstance(test, ast.Compare)
        and isinstance(test.left, ast.Name)
        and test.left.id == "__name__"
        and len(test.comparators) == 1
        and isinstance(test.comparators[0], ast.Constant)
        and test.comparators[0].value == "__main__"
    )


def _run(*argv: str) -> subprocess.CompletedProcess[str]:
    return processes.run(
        [sys.executable, "-m", *argv],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def _minimal_run(root: Path) -> Path:
    run = root / "benchmark-synthetic-10112026T0000"
    run.mkdir()
    (run / "run-meta.json").write_text(
        json.dumps({"run_id": run.name, "started_at": "2026-11-10T00:00:00+00:00", "arms": ["a"]}),
        encoding="utf-8",
    )
    (run / "trials.jsonl").write_text("", encoding="utf-8")
    return run


# --- entry points -------------------------------------------------------------------------------------


def assert_main_guard_is_last(module: str) -> None:
    path = ROOT.joinpath(*module.split(".")).with_suffix(".py")
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    guards = [i for i, node in enumerate(tree.body) if _is_main_guard(node)]
    assert len(guards) == 1, f"{module}: expected one __main__ guard, found {len(guards)}"
    assert _is_main_guard(tree.body[-1]), (
        f"{module}: {type(tree.body[-1]).__name__} at line {tree.body[-1].lineno} follows the "
        "__main__ guard and is undefined when the module runs as a script"
    )


def assert_answers_help(module: str) -> None:
    """The cheapest whole-module run: every top-level statement executes, then argparse exits 0."""
    proc = _run(module, "--help")
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert module in proc.stdout or "usage:" in proc.stdout


@pytest.mark.parametrize("module", ENTRY_POINTS)
def test_the_main_guard_is_the_last_top_level_statement(module: str) -> None:
    assert_main_guard_is_last(module)


@pytest.mark.parametrize("module", ENTRY_POINTS)
def test_the_entry_point_answers_help(module: str) -> None:
    assert_answers_help(module)


def test_flow_gantt_runs_as_a_script(tmp_path: Path) -> None:
    proc = _run("autonomous_agent.harness.flow_gantt", str(_minimal_run(tmp_path)))
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "gantt" in proc.stdout
    missing = _run("autonomous_agent.harness.flow_gantt", str(tmp_path / "absent"))
    assert missing.returncode == 2 and "is not a directory" in missing.stderr


def test_activity_log_runs_as_a_script(tmp_path: Path) -> None:
    run = tmp_path / "run"
    proc = _run(
        "autonomous_agent.harness.activity_log", str(run), "mark", "cleanup", "start", "--note", "n"
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    event = json.loads(proc.stdout)
    assert (event["step"], event["phase"], event["actor"]) == ("cleanup", "start", "agent")
    assert (run / "harness-activity.jsonl").read_text(encoding="utf-8").count("\n") == 1


def test_plan_measures_runs_as_a_script(tmp_path: Path) -> None:
    proc = _run("autonomous_agent.harness.plan_measures", str(tmp_path / "absent"))
    assert proc.returncode == 2 and "plan_measures:" in proc.stderr


# --- the annotation -----------------------------------------------------------------------------------


def test_recorded_is_annotated_in_the_task_gate_tests() -> None:
    path = ROOT / "tests" / "unit" / "test_task_gate.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    annotated = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "recorded"
    ]
    assert annotated, "`recorded` needs a type annotation (mypy: Need type annotation)"
