"""`Task.corpus` and the foreign-corpus refusal.

A task is written against one corpus, and a registered task can be written against a corpus the
run did not select. Both entry points refuse such a task before the preflight, the dry run, any
container, model call or spend - one stderr line, exit 2 - so registering a task ahead of its
corpus costs nothing. The check is one pure function so this module drives it without a run.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from autonomous_agent.harness import abx_harness, harness_config
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.task import Task, foreign_corpus_refusal
from tests.harness.launch_support import (
    SAMPLE_CORPUS,
    SAMPLE_NODE_CORPUS,
    SAMPLE_TASK,
    register_samples,
)
from tests.harness.preflight_fakes import stub_pre_spend_probes

SELECTED = SAMPLE_CORPUS.name
FOREIGN = SAMPLE_NODE_CORPUS.name
FOREIGN_ID = "foreign-corpus-task"

EXPECTED_LINE = (
    f"task foreign-corpus-task is written against corpus '{FOREIGN}', not the selected "
    f"'{SELECTED}'; run with --corpus {FOREIGN} once that corpus is registered, or select tasks "
    f"of '{SELECTED}'"
)


def _foreign(task_id: str = FOREIGN_ID) -> Task:
    return dataclasses.replace(SAMPLE_TASK, id=task_id, corpus=FOREIGN, start_repo="quote-api")


def _boom(*args: object, **kwargs: object) -> None:
    raise AssertionError("reached a step that must come after the refusal")


def test_corpus_defaults_to_train_ticket_and_every_train_ticket_task_keeps_it() -> None:
    """A task that names no corpus is written against the configured default one."""
    default = str(harness_config.default("corpus"))
    assert Task(id="x", title="t", prompt="p", hypothesis="h").corpus == default
    assert SAMPLE_TASK.corpus == SELECTED


def test_refusal_is_none_for_the_selected_corpus() -> None:
    assert foreign_corpus_refusal([SAMPLE_TASK], SELECTED) is None
    assert foreign_corpus_refusal([_foreign()], FOREIGN) is None
    assert foreign_corpus_refusal([], SELECTED) is None


def test_refusal_names_the_first_foreign_task_and_both_corpora() -> None:
    tasks = [SAMPLE_TASK, _foreign(), _foreign("second-foreign-task")]
    assert foreign_corpus_refusal(tasks, SELECTED) == EXPECTED_LINE
    assert foreign_corpus_refusal(tasks, SELECTED) == EXPECTED_LINE


def test_abx_benchmark_main_exits_2_before_any_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    register_samples(monkeypatch)
    monkeypatch.setitem(abx_benchmark.TASKS, FOREIGN_ID, _foreign())
    # The six pre-spend seams are faked as every driver of `main` must (test_preflight_fakes.py),
    # and the first step after the refusal - the corpus-root check - raises if reached, which proves
    # the refusal comes before the corpus, the preflight and the arms.
    stub_pre_spend_probes(monkeypatch)
    monkeypatch.setattr(abx_benchmark, "corpus_root", _boom)
    monkeypatch.setattr(abx_benchmark, "RUNS_DIR", tmp_path / "runs")

    code = abx_benchmark.main(
        [
            "--tasks",
            FOREIGN_ID,
            "--corpus",
            SELECTED,
            "--arm",
            "a",
            "--skip-maven",
            "--run-id",
            "t",
            "--report",
            str(tmp_path / "r.md"),
        ]
    )

    assert code == abx_benchmark.EXIT_PREFLIGHT == 2
    assert EXPECTED_LINE in capsys.readouterr().err
    assert not (tmp_path / "runs").exists(), "a refused task writes no run directory"


def test_abx_harness_main_exits_2_before_any_preflight(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    register_samples(monkeypatch)
    monkeypatch.setattr(abx_harness, "get_task", lambda task_id: _foreign(task_id))
    monkeypatch.setattr(abx_harness, "corpus_root", _boom)

    code = abx_harness.main(
        ["--task", FOREIGN_ID, "--corpus", SELECTED, "--arm", "b", "--skip-maven"]
    )

    assert code == 2
    assert EXPECTED_LINE in capsys.readouterr().err
