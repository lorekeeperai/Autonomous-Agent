"""`autonomous_agent/harness/flow_facts.py` runs as a script: `python -m autonomous_agent.harness.flow_facts <run>` must not meet a name
defined after the `if __name__ == "__main__":` guard. Two guards: the module's
last top-level statement is the `__main__` guard, and the module runs as a subprocess on a minimal run directory.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

from autonomous_agent import processes

ROOT = Path(__file__).resolve().parents[2]
MODULE = ROOT / "autonomous_agent" / "harness" / "flow_facts.py"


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


def test_main_guard_is_last_top_level_statement() -> None:
    tree = ast.parse(MODULE.read_text(encoding="utf-8"), filename=str(MODULE))
    guards = [i for i, node in enumerate(tree.body) if _is_main_guard(node)]
    assert len(guards) == 1, f"expected one __main__ guard, found {len(guards)}"
    last = tree.body[-1]
    assert _is_main_guard(last), (
        f"the __main__ guard is statement {guards[0] + 1} of {len(tree.body)}; "
        f"{type(last).__name__} at line {last.lineno} follows it and is undefined when the module runs as a script"
    )


def test_flow_facts_runs_as_a_script(tmp_path: Path) -> None:
    run = tmp_path / "benchmark-fake-06112026T0000"
    run.mkdir()
    (run / "run-meta.json").write_text(
        json.dumps({"run_id": run.name, "started_at": "2026-11-06T00:00:00+00:00", "arms": ["a"]}),
        encoding="utf-8",
    )
    (run / "trials.jsonl").write_text("", encoding="utf-8")
    # An arm-X directory with an empty trace makes `collect` take the `_x` path.
    x_dir = run / "aa-runs" / "fake-task-x-1"
    x_dir.mkdir(parents=True)
    (x_dir / "trace.jsonl").write_text("", encoding="utf-8")
    proc = processes.run(  # our own interpreter, our own module
        [sys.executable, "-m", "autonomous_agent.harness.flow_facts", str(run)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    dump = json.loads(proc.stdout)
    assert set(dump) >= {"run", "meta", "arms", "x", "activity"}, sorted(dump)
    assert dump["x"] is not None and "conventions" in dump["x"], "the _x path was not exercised"
