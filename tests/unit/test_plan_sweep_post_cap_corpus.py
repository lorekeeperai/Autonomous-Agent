"""The recorded-plan sweep's `with_steps > 0` floor is a statement about pre-cap plans: the plans
recorded while a plan still carried `steps`. On a corpus that holds no such plan the floor is
vacuous (measured, printed, not asserted) instead of failing, and on a pre-cap plan without steps
it still fails, so the floor keeps its meaning.

The two corpus drives run the sweep test in a subprocess with ``AA_RECORDED_RUNS_ROOT``, exactly as
the one-run-corpus exit-criteria test does.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from autonomous_agent import processes
from autonomous_agent.contracts import Task, TaskPlan
from tests.harness import recorded_runs
from tests.unit.test_exit_criteria_concise_stories_and_tasks import (
    PRE_CAP_CUTOFF,
    _recorded_before_cap,
)
from tests.unit.test_task_gate import BLAST_RADIUS, GUIDANCE

SWEEP_TEST = (
    "tests/unit/test_exit_criteria_concise_stories_and_tasks.py"
    "::test_recorded_plans_with_steps_still_load_and_render"
)
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _plan_without_steps() -> dict:
    plan = TaskPlan(
        markdown="## Tasks\n\n- S-1/1 — a task without steps\n",
        tasks=[Task(id="S-1/1", title="a task without steps", requirement_ids=["R1"])],
        guidance=GUIDANCE,
        blast_radius=BLAST_RADIUS,
    )
    return plan.model_dump(mode="json")


def _one_run_corpus(root: Path, run_id: str) -> Path:
    aa_run = root / run_id / "aa-runs" / "some-task-x-1"
    aa_run.mkdir(parents=True)
    (aa_run / "tasks.json").write_text(json.dumps(_plan_without_steps()), encoding="utf-8")
    return root


def _run_sweep(root: Path) -> subprocess.CompletedProcess[str]:
    return processes.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rs", SWEEP_TEST],
        cwd=PROJECT_ROOT,
        check=False,
        env={**os.environ, recorded_runs.RUNS_ROOT_ENV: str(root)},
        capture_output=True,
        text=True,
        timeout=600,
    )


def test_recorded_before_cap_reads_the_run_id_stamp() -> None:
    assert PRE_CAP_CUTOFF == "202611050000"
    assert _recorded_before_cap("smoketest-multi-company-v1-25092026T2041")
    assert _recorded_before_cap("benchmark-train-ticket-2-card-shortfall-04112026T2359")
    assert not _recorded_before_cap("benchmark-train-ticket-2-card-shortfall-05112026T0000")
    assert not _recorded_before_cap("benchmark-mojaloop-12-return-payment-06112026T0924")
    # An id without a stamp is not a pre-cap plan: it cannot carry the floor.
    assert not _recorded_before_cap("aa-20261106T110751-3d67a93827044eb78cb3a3580f104822")
    assert not _recorded_before_cap("no-stamp-at-all")


def test_the_plan_sweep_passes_vacuously_on_a_post_cap_only_corpus(tmp_path: Path) -> None:
    root = _one_run_corpus(tmp_path / "runs", "benchmark-some-task-06112026T0924")
    proc = _run_sweep(root)
    tail = "\n".join(proc.stdout.splitlines()[-25:])
    assert proc.returncode == 0, tail
    assert "1 passed" in proc.stdout, tail
    assert "with_steps 0" in proc.stdout and "pre_cap_plans 0" in proc.stdout, tail


def test_the_plan_sweep_still_fails_on_a_pre_cap_plan_without_steps(tmp_path: Path) -> None:
    root = _one_run_corpus(tmp_path / "runs", "smoketest-some-task-25092026T2041")
    proc = _run_sweep(root)
    tail = "\n".join(proc.stdout.splitlines()[-25:])
    assert proc.returncode == 1, tail
    assert "1 failed" in proc.stdout, tail
    assert "pre_cap_plans 1" in proc.stdout, tail


@pytest.mark.parametrize("stamp", ["04112026T2300", "05112026T0000"])
def test_the_cutoff_is_the_first_minute_of_the_fifth(stamp: str) -> None:
    before = _recorded_before_cap(f"benchmark-x-{stamp}")
    assert before is (stamp == "04112026T2300")
