"""The task loop: `--tasks` selects registered tasks and `main` runs them one after another.

Pins, on a registry of the suite's two sample tasks:

- ``--tasks`` parses a list (registry order, spaces allowed), ``*`` and the ``--task`` alias, and
  refuses an unknown id and an empty list at parse time, naming the known ids;
- ``main`` runs ``_run_task`` once per selected task in registry order with per-task report paths
  and answers with the first non-zero code; one task keeps the given report path; the report's
  reproduce line spells ``--tasks``.
"""

from __future__ import annotations

import argparse
import inspect
from collections.abc import Iterator
from pathlib import Path

import pytest

from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness import task as task_module
from autonomous_agent.harness.arm_run import build_parser, exit_code_for_tasks, report_paths_for
from autonomous_agent.harness.task import Task
from tests.harness.launch_support import SAMPLE_NODE_TASK, SAMPLE_TASK


@pytest.fixture
def only_sample_tasks() -> Iterator[None]:
    """The registry holds the two sample tasks and nothing else; afterwards it holds what it
    held, in the order it held it."""
    before = dict(task_module.TASKS)
    task_module.TASKS.clear()
    task_module.TASKS[SAMPLE_TASK.id] = SAMPLE_TASK
    task_module.TASKS[SAMPLE_NODE_TASK.id] = SAMPLE_NODE_TASK
    try:
        yield
    finally:
        task_module.TASKS.clear()
        task_module.TASKS.update(before)


def test_exit_criteria_smoke_test_task_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    only_sample_tasks: None,
) -> None:
    # --- the registry: the two sample tasks and nothing else, in the order registered ----------
    assert abx_benchmark.TASKS is task_module.TASKS
    assert list(task_module.TASKS) == [SAMPLE_TASK.id, SAMPLE_NODE_TASK.id]

    # --- the flag ----------------------------------------------------------------------------
    parser = build_parser()
    listed = parser.parse_args(["--tasks", f"{SAMPLE_NODE_TASK.id} , {SAMPLE_TASK.id}"]).tasks
    assert listed == (SAMPLE_TASK, SAMPLE_NODE_TASK), "registry order, not typed order"
    assert parser.parse_args(["--tasks", "*"]).tasks == (SAMPLE_TASK, SAMPLE_NODE_TASK)
    assert parser.parse_args(["--task", SAMPLE_TASK.id]).tasks == (SAMPLE_TASK,)
    for value in ("nope", " , "):
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(["--tasks", value])
        assert exc.value.code == 2, value
        err = capsys.readouterr().err
        assert SAMPLE_TASK.id in err and SAMPLE_NODE_TASK.id in err, (value, err)

    # --- the loop: once per task, registry order, per-task reports, first non-zero ------------
    seen: list[tuple[str, Path]] = []
    codes = {SAMPLE_TASK.id: 0, SAMPLE_NODE_TASK.id: 3}

    def fake_run_task(args: argparse.Namespace, task: Task, report_path: Path) -> int:
        seen.append((task.id, report_path))
        return codes[task.id]

    monkeypatch.setattr(abx_benchmark, "_run_task", fake_run_task)
    report = tmp_path / "REPORT.md"
    assert abx_benchmark.main(["--tasks", "*", "--report", str(report)]) == 3
    assert seen == [
        (SAMPLE_TASK.id, tmp_path / f"REPORT-{SAMPLE_TASK.id}.md"),
        (SAMPLE_NODE_TASK.id, tmp_path / f"REPORT-{SAMPLE_NODE_TASK.id}.md"),
    ]
    seen.clear()
    assert abx_benchmark.main(["--tasks", SAMPLE_TASK.id, "--report", str(report)]) == 0
    assert seen == [(SAMPLE_TASK.id, report)], "one task: the given path, unchanged"
    assert report_paths_for(report, (SAMPLE_TASK,)) == (report,)
    assert exit_code_for_tasks([0, 2, 1]) == 2 and exit_code_for_tasks([0, 0]) == 0
    assert "  --tasks {task.id}" in inspect.getsource(abx_benchmark.render_report)
