"""Trials and a rendered report for tests of what the report says."""

from __future__ import annotations

from pathlib import Path

from autonomous_agent.harness.abx_harness import Gate, Trial
from autonomous_agent.harness.accounting import Metrics, Usage
from autonomous_agent.harness.arm_run import render_report
from autonomous_agent.harness.corpus import Corpus
from autonomous_agent.harness.task import Task
from tests.harness.launch_support import SAMPLE_CORPUS, SAMPLE_TASK


def _report(
    tmp_path: Path, *, task: Task = SAMPLE_TASK, corpus: Corpus = SAMPLE_CORPUS, **trials: Trial
) -> str:
    """`render_report` over the trials given, keyed by arm letter, with everything else inert.

    The gate is disabled and the paths are temporary: this exercises the *rendering*.
    Nothing here touches a corpus checkout or a model.
    """
    return render_report(
        task=task,
        corpus=corpus,
        # One row per arm: the mapping is `arm -> list[Trial]`.
        trials={arm: [trial] for arm, trial in trials.items()},
        gate=Gate(enabled=False),
        model="us.anthropic.claude-opus-5",
        layout="multirepo",
        run_id="smoke",
        run_dir=tmp_path,
        artifacts_dir=tmp_path / "artifacts",
        timeouts={"a": 1800, "b": 1800, "x": 3900},
        deviations=[],
        started_at=0.0,
        # **Derived from the trials given, not left at the default.** `render_report` defaults to
        # grounded+pipeline however many trials it is passed, and a one-arm test must get a one-arm
        # title and banner - which matters for anything that checks what the document *claims
        # about its own shape*.
        arms=tuple(k for k in ("a", "b", "x") if k in trials),
    )


def _usable(arm: str, cost: float) -> Trial:
    """A trial with enough usage that a ratio over it is legitimate.

    The other helpers build zero-usage trials, which is right for the suppression tests and
    wrong here: a zero-billed arm is *uncomparable* by design, so a ratio test built on one
    passes whether the ratio logic works or not.
    """
    return Trial(
        task_id="t",
        arm=arm,
        trial=1,
        status="ok",
        metrics=Metrics(
            wall_clock_s=100.0,
            cost_usd=cost,
            usage=Usage(input_tokens=1000, output_tokens=1000, cache_read_tokens=1000),
        ),
    )


def _arm_x(complete: bool | None, **figures: int) -> Trial:
    """A completed, comparable, implementing arm X (billed tokens, so the Conclusion's ratio branch
    renders) carrying the delivery flag and whichever of the plan figures the test sets."""
    t = _usable("x", 8.0)
    t.complete = complete
    t.metrics.implement_code = True
    t.metrics.developer_invocations = 1
    for name, value in figures.items():
        setattr(t.metrics, name, value)
    return t


def _paragraphs(text: str) -> list[str]:
    return [p for p in text.split("\n\n") if p.strip()]
