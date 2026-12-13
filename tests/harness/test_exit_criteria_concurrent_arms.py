"""Exit-criteria test for concurrent arms with an orchestrator.

A selection of two or more arms runs concurrently by default, one worker per arm, through
`abx_orchestrator.ArmOrchestrator`; `--sequential` gives the cheapest-first order; the orchestrator
collects each arm's outcome, analyses the overlap, writes `orchestration.json`, and the renderer
prints an *arm scheduling* row (`not recorded` for a run directory without the file); a concurrent
run is a disclosed deviation; the gotchas name the flag. Every check here is
hermetic: barriers rather than sleeps, `tmp_path` rather than the runs directory, no model call.
"""

from __future__ import annotations

import re
import threading
from pathlib import Path

from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.abx_harness import Gate, Trial
from autonomous_agent.harness.abx_orchestrator import (
    RECORD_NAME,
    SCHEDULING_CONCURRENT,
    SCHEDULING_SEQUENTIAL,
    ArmOrchestrator,
    overlap_s,
    read_record,
    scheduling_deviation,
    scheduling_for,
)
from autonomous_agent.harness.accounting import Metrics, Usage
from tests.harness.launch_support import SAMPLE_CORPUS, SAMPLE_TASK

ROOT = Path(__file__).resolve().parents[2]
ARMS = ("a", "b", "x")
NOT_RECORDED = "not recorded (run predates the orchestration record)"


def _trial(arm: str) -> Trial:
    t = Trial(task_id=SAMPLE_TASK.id, arm=arm, trial=1, status="ok")
    t.metrics = Metrics(
        wall_clock_s=100.0,
        usage=Usage(input_tokens=1_000_000, output_tokens=10_000),
        tool_calls=5,
        implement_code=True if arm == "x" else None,
    )
    t.score.gate_ran = True
    t.score.compiled = True
    return t


def test_exit_criteria_concurrent_arms(tmp_path: Path) -> None:
    # --- the orchestrator: concurrent overlaps, sequential does not, an error is an outcome -------
    barrier = threading.Barrier(3, timeout=10)

    def blocking(arm: str) -> list[Trial]:
        barrier.wait()  # completes only if all three arms run at once
        return [_trial(arm)]

    concurrent = ArmOrchestrator(ARMS, scheduling=SCHEDULING_CONCURRENT).run(blocking)
    assert set(concurrent) == set(ARMS) and overlap_s(concurrent) > 0

    order: list[str] = []

    def recording(arm: str) -> list[Trial]:
        order.append(arm)
        return [_trial(arm)]

    sequential = ArmOrchestrator(ARMS, scheduling=SCHEDULING_SEQUENTIAL).run(recording)
    assert order == list(ARMS) and overlap_s(sequential) == 0.0

    def one_raises(arm: str) -> list[Trial]:
        if arm == "b":
            raise RuntimeError("instrument")
        return [_trial(arm)]

    outcomes = ArmOrchestrator(ARMS, scheduling=SCHEDULING_CONCURRENT).run(one_raises)
    assert outcomes["b"].error == "RuntimeError: instrument"
    assert outcomes["a"].trials and outcomes["x"].trials

    # --- the record round-trips with the documented keys -------------------------------------------
    orch = ArmOrchestrator(("b", "x"), scheduling=SCHEDULING_CONCURRENT)
    pair = threading.Barrier(2, timeout=10)
    orch.run(lambda arm: (pair.wait(), [_trial(arm)])[1])
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    assert orch.write_record(run_dir) == run_dir / RECORD_NAME
    record = read_record(run_dir)
    assert record is not None
    assert set(record) == {"scheduling", "arm_naming", "arms", "overlap_s"}
    for arm_record in record["arms"].values():
        assert set(arm_record) == {"started_at", "finished_at", "wall_clock_s", "trials", "error"}

    # --- the default and the flag ------------------------------------------------------------------
    assert scheduling_for(("b", "x"), sequential=False) == SCHEDULING_CONCURRENT
    assert scheduling_for(("a", "b", "x"), sequential=False) == SCHEDULING_CONCURRENT
    assert scheduling_for(("b", "x"), sequential=True) == SCHEDULING_SEQUENTIAL
    assert scheduling_for(("x",), sequential=False) == SCHEDULING_SEQUENTIAL
    assert abx_benchmark.build_parser().parse_args(["--sequential"]).sequential is True

    # --- the deviation: non-empty for a concurrent multi-arm run, empty otherwise ------------------
    assert scheduling_deviation(("b", "x"), SCHEDULING_CONCURRENT)
    assert scheduling_deviation(("b", "x"), SCHEDULING_SEQUENTIAL) == ""
    assert scheduling_deviation(("x",), SCHEDULING_CONCURRENT) == ""

    # --- the renderer prints the scheduling row, and `not recorded` without the file -------------
    def smoke(where: Path) -> str:
        return abx_benchmark.render_report(
            task=SAMPLE_TASK,
            corpus=SAMPLE_CORPUS,
            trials={"b": [_trial("b")], "x": [_trial("x")]},
            gate=Gate(enabled=False),
            model="us.anthropic.claude-opus-5",
            layout="mono",
            run_id="ec",
            run_dir=where,
            artifacts_dir=where / "artifacts",
            timeouts={"b": 5400, "x": 3900},
            deviations=[],
            started_at=0.0,
            arms=("b", "x"),
        )

    assert re.search(
        r"\| arm scheduling \| concurrent — 2 arms, (?:\d\d:\d\d \()?[\d,]+ s\)? overlapping \|",
        smoke(run_dir),
    )
    assert f"| arm scheduling | {NOT_RECORDED} |" in smoke(tmp_path)

    # --- the docs name the flag and the interrupt ----------------------------------------------
    gotchas = (ROOT / "docs" / "gotchas.md").read_text(encoding="utf-8")
    assert "concurren" in gotchas and "Ctrl-C" in gotchas and "--sequential" in gotchas
