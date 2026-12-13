"""Start repository at launch, end to end.

A registered task that declares no start repository runs multirepo when the operator names one at
launch: the dry run exits 4 with `start_repo_override` and the deviation in `run-meta.json`; an
unknown name and `--layout mono` are refused at exit 2; a re-render keeps the deviation.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.task import Task
from tests.harness.polyrepo_support import (  # noqa: F401 - `polyrepo` is a fixture
    TASK_ID,
    Polyrepo,
    _benchmark_argv,
    _prepare_benchmark,
    _task,
    polyrepo,
)


def test_exit_criteria_start_repo_at_launch(
    polyrepo: Polyrepo,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _prepare_benchmark(tmp_path, monkeypatch, cache=polyrepo.cache, corpus=polyrepo.corpus)
    monkeypatch.setitem(abx_benchmark.TASKS, TASK_ID, dataclasses.replace(_task(), start_repo=""))

    assert abx_benchmark.main(_benchmark_argv(tmp_path, "--dry-run", "--start-repo", "nope")) == 2
    assert (
        abx_benchmark.main(
            _benchmark_argv(tmp_path, "--dry-run", "--start-repo", "beta", "--layout", "mono")
        )
        == 2
    )
    capsys.readouterr()

    assert abx_benchmark.main(_benchmark_argv(tmp_path, "--dry-run", "--start-repo", "beta")) == 4
    run_dir = tmp_path / "runs" / "t"
    meta = json.loads((run_dir / abx_benchmark.RUN_META_NAME).read_text(encoding="utf-8"))
    assert meta["layout"] == "multirepo"
    assert meta["start_repo_override"] == {"name": "beta", "source": "cli"}
    deviation = [d for d in meta["deviations"] if "`beta`" in d]
    assert len(deviation) == 1

    # A dry run journals no trial, so the re-render is driven with one stub row and the renderer
    # captured: what matters is the task and the deviations it is handed.
    seen: dict[str, object] = {}

    def _render(**kwargs: object) -> str:
        seen.update(kwargs)
        return "rendered\n"

    monkeypatch.setattr(abx_benchmark, "load_journal", lambda run_dir: [_stub_trial()])
    monkeypatch.setattr(abx_benchmark, "render_report", _render)
    code = abx_benchmark.main(
        ["--rerender-from", str(run_dir), "--report", str(tmp_path / "rerendered.md")]
    )
    assert code == abx_benchmark.EXIT_RERENDERED
    task = seen["task"]
    assert isinstance(task, Task) and task.start_repo == "beta"
    assert deviation[0] in list(seen["deviations"])  # type: ignore[call-overload]


def _stub_trial() -> object:
    from autonomous_agent.harness.abx_harness import ARM_NAMING, Trial

    return Trial.from_dict(
        {"arm": "a", "trial": 1, "status": "ok", "task_id": TASK_ID, "arm_naming": ARM_NAMING}
    )
