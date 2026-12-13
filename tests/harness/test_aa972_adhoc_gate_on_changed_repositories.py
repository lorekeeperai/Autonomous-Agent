"""A typed-prompt run on a Maven corpus is gated on the modules its diff changes.

A typed prompt declares no modules. The gate then takes the build's modules that hold a changed
path, with a baseline computed for exactly those modules; a changed directory that is not a module
of the build is named on the row and in the summary; a run that ends without a gate does not read
as a plain pass; and the console line prints the list cost the row holds.

Hermetic: Maven and the baseline are replaced.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import abx_harness, adhoc_arm
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.abx_harness import Gate, Trial, _apply_gate
from autonomous_agent.harness.maven import GateResult, changed_outside_modules
from autonomous_agent.harness.task import Task

REFERENCE = ("svc-a", "svc-b", "svc-c")


def _patch(*paths: str) -> str:
    return "".join(f"diff --git a/{p} b/{p}\n--- a/{p}\n+++ b/{p}\n" for p in paths)


def _task(modules: tuple[str, ...] = ()) -> Task:
    return dataclasses.replace(adhoc_arm.adhoc_task("a prompt", corpus="none"), modules=modules)


class _Calls:
    """What the replaced `run_gate` and the replaced baseline were asked."""

    def __init__(self) -> None:
        self.gated: list[tuple[str, ...]] = []
        self.baselines: list[dict[str, str]] = []
        self.asked: list[tuple[str, ...]] = []

    def run_gate(self, tree: Path, modules: tuple[str, ...], *args: Any, **kwargs: Any) -> Any:
        self.gated.append(tuple(modules))
        self.baselines.append(dict(args[2]))
        if not modules:
            return GateResult(summary="task declares no modules - nothing to build")
        return GateResult(ran=True, compiled=True, tests_total=7, summary="7 tests; 0 failing")

    def baseline_for(self, modules: tuple[str, ...]) -> tuple[dict[str, str], None]:
        self.asked.append(tuple(modules))
        return {f"{modules[0]}.T#t": "pass"}, None


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> _Calls:
    seen = _Calls()
    monkeypatch.setattr(abx_harness, "run_gate", seen.run_gate)
    monkeypatch.setattr(abx_harness, "_reference_modules", lambda tree, task: REFERENCE)
    monkeypatch.setattr(abx_harness, "added_modules", lambda tree, reference: ())
    return seen


def test_an_adhoc_run_gates_the_repositories_its_diff_changed(
    tmp_path: Path, calls: _Calls
) -> None:
    trial = Trial(task_id="adhoc-12345678", arm="b", trial=1, status="ok")
    gate = Gate(enabled=True, runtime="/usr/bin/docker", baseline_for_modules=calls.baseline_for)
    diff = _patch("svc-c/src/main/java/c/C.java", "svc-a/src/test/java/a/ATest.java")
    _apply_gate(trial, tmp_path, _task(), gate, diff=diff)

    assert calls.asked == [("svc-a", "svc-c")], "one baseline, for the changed modules only"
    assert calls.gated == [("svc-a", "svc-c")]
    assert calls.baselines == [{"svc-a.T#t": "pass"}], "the gate compares with that baseline"
    assert trial.score.gate_ran is True
    assert trial.score.gate_summary == "7 tests; 0 failing"
    assert trial.score.detail["gate_modules"] == {
        "source": "diff",
        "gated": ["svc-a", "svc-c"],
        "not_gated": [],
    }


def test_a_changed_path_outside_the_corpus_members_is_not_gated_and_is_named(
    tmp_path: Path, calls: _Calls
) -> None:
    diff = _patch("svc-a/src/main/java/a/A.java", "ui/static/index.html", "notes.txt")
    assert changed_outside_modules(REFERENCE, diff) == ("notes.txt", "ui")
    assert changed_outside_modules(REFERENCE, _patch("svc-b/pom.xml")) == ()

    trial = Trial(task_id="adhoc-12345678", arm="b", trial=1, status="ok")
    gate = Gate(enabled=True, runtime="/usr/bin/docker", baseline_for_modules=calls.baseline_for)
    _apply_gate(trial, tmp_path, _task(), gate, diff=diff)
    assert calls.gated == [("svc-a",)]
    assert trial.score.detail["gate_modules"]["not_gated"] == ["notes.txt", "ui"]
    assert trial.score.gate_summary.endswith(
        "; not gated: notes.txt, ui (not modules of the build)"
    )

    # Nothing buildable changed: no baseline, no build, and the row says what was left out.
    calls.gated.clear()
    calls.asked.clear()
    only_ui = Trial(task_id="adhoc-12345678", arm="b", trial=1, status="ok")
    _apply_gate(only_ui, tmp_path, _task(), gate, diff=_patch("ui/static/index.html"))
    assert calls.asked == [] and calls.gated == []
    assert only_ui.score.gate_ran is False
    assert only_ui.score.gate_summary == (
        "the diff changes no module of the build - nothing to build"
        "; not gated: ui (not modules of the build)"
    )


def test_a_baseline_that_cannot_be_computed_is_a_gate_that_could_not_run(
    tmp_path: Path, calls: _Calls
) -> None:
    def _unusable(modules: tuple[str, ...]) -> tuple[dict[str, str], None]:
        raise RuntimeError("no reports")

    trial = Trial(task_id="adhoc-12345678", arm="b", trial=1, status="ok")
    gate = Gate(enabled=True, runtime="/usr/bin/docker", baseline_for_modules=_unusable)
    _apply_gate(trial, tmp_path, _task(), gate, diff=_patch("svc-a/src/main/java/a/A.java"))
    assert calls.gated == []
    assert trial.score.gate_ran is False
    assert trial.score.gate_summary == "gate could not run: baseline: RuntimeError: no reports"


def test_an_ungated_adhoc_change_is_not_printed_as_a_plain_pass() -> None:
    ungated = Trial(task_id="adhoc-12345678", arm="b", trial=1, status="ok")
    gated = Trial(task_id="adhoc-12345678", arm="a", trial=1, status="ok")
    gated.score.gate_ran = True
    assert abx_benchmark.verdict_line(abx_benchmark.EXIT_OK, [gated]) == "PASS"
    assert (
        abx_benchmark.verdict_line(abx_benchmark.EXIT_OK, [gated, ungated])
        == "PASS - not gated: arm b"
    )
    # A registered task's verdict line is the same as before.
    registered = Trial(task_id="some-registered-task", arm="b", trial=1, status="ok")
    assert abx_benchmark.verdict_line(abx_benchmark.EXIT_OK, [registered]) == "PASS"
    # A failing code keeps its own wording.
    assert abx_benchmark.verdict_line(3, [ungated]) == "FAIL (exit 3)"


def test_the_console_line_prints_the_list_cost_of_the_row(tmp_path: Path) -> None:
    trial = Trial(task_id="adhoc-12345678", arm="b", trial=1, status="ok")
    trial.bedrock_cost_usd = 4.0837
    trial.score.gate_summary = "7 tests; 0 failing"
    (line,) = adhoc_arm.arm_lines([trial], tmp_path)
    assert "list cost $4.08," in line

    unpriced = Trial(task_id="adhoc-12345678", arm="a", trial=1, status="ok")
    (line,) = adhoc_arm.arm_lines([unpriced], tmp_path)
    assert "list cost not recorded," in line


def test_a_registered_task_keeps_its_declared_modules(tmp_path: Path, calls: _Calls) -> None:
    trial = Trial(task_id="some-registered-task", arm="b", trial=1, status="ok")
    gate = Gate(enabled=True, runtime="/usr/bin/docker", baseline={"m.T#t": "pass"})
    diff = _patch("svc-a/src/main/java/a/A.java")
    _apply_gate(trial, tmp_path, _task(("svc-b",)), gate, diff=diff)
    assert calls.gated == [("svc-b",)]
    assert calls.baselines == [{"m.T#t": "pass"}]
    assert "gate_modules" not in trial.score.detail

    # Declared modules win even when the run could derive them.
    calls.gated.clear()
    deriving = Gate(
        enabled=True,
        runtime="/usr/bin/docker",
        baseline={"m.T#t": "pass"},
        baseline_for_modules=calls.baseline_for,
    )
    _apply_gate(trial, tmp_path, _task(("svc-b",)), deriving, diff=diff)
    assert calls.gated == [("svc-b",)] and calls.asked == []

    # A task without modules and without a way to compute a baseline is skipped as it was.
    calls.gated.clear()
    plain = Trial(task_id="some-registered-task", arm="b", trial=1, status="ok")
    _apply_gate(plain, tmp_path, _task(), gate, diff=diff)
    assert calls.gated == [()]
    assert plain.score.gate_summary == "task declares no modules - nothing to build"
