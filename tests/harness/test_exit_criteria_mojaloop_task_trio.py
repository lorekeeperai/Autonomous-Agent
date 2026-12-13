"""A task written against one corpus is refused under another, before anything is prepared.

`foreign_corpus_refusal` names the task, its corpus and the selected one, with the way out; the
entry point prints that line, exits 2 and writes no run directory.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.harness import arm_run
from autonomous_agent.harness.task import foreign_corpus_refusal
from tests.harness.launch_support import SAMPLE_CORPUS, SAMPLE_NODE_CORPUS, register_samples
from tests.harness.preflight_fakes import stub_pre_spend_probes

NODE = SAMPLE_NODE_CORPUS.name
MAVEN = SAMPLE_CORPUS.name


def _boom(*args: object, **kwargs: object) -> None:
    raise AssertionError("reached a step that must come after the refusal")


def test_exit_criteria_mojaloop_task_trio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    maven_task, node_task = register_samples(monkeypatch)
    refusal_line = (
        f"task {node_task.id} is written against corpus '{NODE}', not the selected '{MAVEN}'; "
        f"run with --corpus {NODE} once that corpus is registered, or select tasks of '{MAVEN}'"
    )
    assert maven_task.corpus == MAVEN and node_task.corpus == NODE
    assert foreign_corpus_refusal([maven_task], MAVEN) is None
    assert foreign_corpus_refusal([maven_task, node_task], MAVEN) == refusal_line
    assert foreign_corpus_refusal([node_task], NODE) is None
    stub_pre_spend_probes(monkeypatch)
    monkeypatch.setattr(arm_run, "corpus_root", _boom)
    monkeypatch.setattr(arm_run, "RUNS_DIR", tmp_path / "runs")
    code = arm_run.main(
        [
            "--corpus",
            MAVEN,
            "--tasks",
            node_task.id,
            "--arm",
            "a",
            "--skip-maven",
            "--run-id",
            "t",
            "--report",
            str(tmp_path / "r.md"),
        ]
    )
    assert code == 2
    assert refusal_line in capsys.readouterr().err
    assert not (tmp_path / "runs").exists(), "a refused task writes no run directory"
