"""The verdict reads the gate.

PASS means the run completed and no arm regressed: a gated row whose change regressed a test, or
broke a build that worked at the baseline, fails the benchmark with its own exit code, and the
verdict line names the arm and the count. What the gate could not attribute to the change - a
repository unmeasurable before and after alike, a partial coverage, a gate that did not run, a
timeout, a full disk - is not a regression.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import activity_log, node_gate
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.abx_harness import Trial
from autonomous_agent.harness.maven import GateResult
from autonomous_agent.harness.scoring import Score

REPO_ROOT = Path(__file__).resolve().parents[2]

_NATIVE = "npm error node-pre-gyp ERR! cwd /ws/node_modules/x\nnpm error node-pre-gyp ERR! not ok\n"


def _node_row(tests: int = 10, regressions: tuple[str, ...] = ()) -> dict[str, Any]:
    return {
        "built": "success",
        "compiled": True,
        "tests": tests,
        "failures": len(regressions),
        "regressions": list(regressions),
        "newly_passing": [],
        "source": "junit",
        "elapsed_s": 1.0,
        "install": "ci",
    }


def _node_broken(*, baseline_error: bool) -> dict[str, Any]:
    row: dict[str, Any] = {
        "built": "failure",
        "compiled": False,
        "tests": 0,
        "failures": 0,
        "regressions": [],
        "newly_passing": [],
        "source": "exit_code",
        "elapsed_s": 1.0,
        "install": "ci",
        "failure_tail": _NATIVE,
        "failure_class": "native_build",
        "build_failed": True,
        "unmeasured": True,
    }
    if baseline_error:
        row["baseline_error"] = _NATIVE
    return row


def _node_gate(rows: dict[str, dict[str, Any]]) -> GateResult:
    return node_gate.settle(GateResult(ran=True, by_service=copy.deepcopy(rows)))


def _maven_gate(
    *,
    regressions: tuple[str, ...] = (),
    not_compiled: dict[str, Any] | None = None,
) -> GateResult:
    """A Maven gate as `run_gate` leaves it: one module with tests, and - with `not_compiled` -
    one module the reactor failed without a report, carrying the not-compiled keys."""
    rows: dict[str, dict[str, Any]] = {
        "svc-a": {
            "built": "success",
            "compiled": True,
            "tests": 20,
            "failures": len(regressions),
            "regressions": list(regressions),
            "newly_passing": [],
        }
    }
    gate = GateResult(ran=True, compiled=True, tests_total=20, by_service=rows)
    gate.regressions = list(regressions)
    gate.compiled_all = True
    if not_compiled is not None:
        rows["svc-b"] = {
            "built": "failure",
            "compiled": False,
            "tests": 0,
            "failures": 0,
            "regressions": [],
            "newly_passing": [],
            **not_compiled,
        }
        gate.not_compiled = ["svc-b"]
        gate.compiled_all = False
        # `run_gate`: false only on the gate's own evidence that the module is the arm's doing.
        gate.compiled = not (not_compiled.get("baseline_tests") or not_compiled.get("added"))
    gate.summary = (
        f"20 tests; {len(regressions)} failing (baseline 0); {len(regressions)} regressions"
    )
    return gate


def _trial(
    arm: str, gate: GateResult | None, *, number: int = 1, status: str = "ok", summary: str = ""
) -> Trial:
    trial = Trial(arm=arm, trial=number, task_id="t", status=status)
    if gate is None:
        trial.score = Score(gate_summary=summary)
        return trial
    trial.score = Score(
        detail={"gate": gate.as_dict()},
        touched=sorted(gate.by_service),
        gate_ran=gate.ran,
        compiled=gate.compiled,
        regressions=list(gate.regressions),
        gate_summary=summary or gate.summary,
    )
    return trial


def _code(*trials: Trial, arms: tuple[str, ...] | None = None) -> int:
    by_arm: dict[str, list[Trial]] = {}
    for trial in trials:
        by_arm.setdefault(trial.arm, []).append(trial)
    return abx_benchmark.exit_code_for(arms or tuple(by_arm), by_arm, {})


def test_a_regressing_row_fails_the_benchmark_for_every_arm() -> None:
    assert abx_benchmark.EXIT_REGRESSION == 7
    taken = {
        abx_benchmark.EXIT_OK,
        abx_benchmark.EXIT_TRIAL_FAILED,
        abx_benchmark.EXIT_PREFLIGHT,
        abx_benchmark.EXIT_HARNESS_ERROR,
        4,  # a dry run
        abx_benchmark.EXIT_RERENDERED,
        abx_benchmark.EXIT_STOPPED,
    }
    assert abx_benchmark.EXIT_REGRESSION not in taken
    clean = _maven_gate()
    for arm in ("a", "b", "x"):
        others = [_trial(other, clean) for other in ("a", "b", "x") if other != arm]
        # A Maven row: one test that passed at the baseline fails now.
        maven = _trial(arm, _maven_gate(regressions=("svc-a::T#one",)))
        assert _code(maven, *others) == abx_benchmark.EXIT_REGRESSION, arm
        # A many-repository Node row.
        node = _trial(arm, _node_gate({"r1": _node_row(), "r2": _node_row(5, ("r2::s::t",))}))
        assert _code(node, *others) == abx_benchmark.EXIT_REGRESSION, arm
    assert _code(*(_trial(arm, clean) for arm in ("a", "b", "x"))) == abx_benchmark.EXIT_OK
    # `--trials` > 1: any regressing row fails.
    rows = [_trial("b", clean, number=1), _trial("b", _maven_gate(regressions=("x",)), number=2)]
    assert _code(*rows) == abx_benchmark.EXIT_REGRESSION
    # The run's code over several tasks keeps the first non-zero.
    assert abx_benchmark.exit_code_for_tasks([0, abx_benchmark.EXIT_REGRESSION]) == 7


def test_a_build_the_change_broke_fails_the_benchmark() -> None:
    # Maven: a module that ran tests at the baseline does not compile now.
    broke = _trial(
        "x", _maven_gate(not_compiled={"baseline_tests": 12, "vanished_not_compiled": 12})
    )
    assert broke.score.compiled is False
    assert abx_benchmark.gate_regression(broke) == (0, True)
    assert _code(broke) == abx_benchmark.EXIT_REGRESSION
    # Maven: a module the arm added does not compile.
    added = _trial("b", _maven_gate(not_compiled={"baseline_tests": 0, "added": True}))
    assert _code(added) == abx_benchmark.EXIT_REGRESSION
    # Node: a repository measured at the baseline cannot be installed after the change.
    node = _trial("x", _node_gate({"r1": _node_row(), "r2": _node_broken(baseline_error=False)}))
    assert node.score.compiled is False
    assert abx_benchmark.gate_regression(node) == (0, True)
    assert _code(node) == abx_benchmark.EXIT_REGRESSION
    # Node: a suite whose tests passed at the baseline no longer runs.
    row = _node_row()
    row["suites_failed_to_run_count"] = 1
    row["suites_failed_to_run_why"] = {node_gate.SUITE_BASELINE_PASSED: 1}
    suite = _trial("a", _node_gate({"r1": row, "r2": _node_row()}))
    assert suite.score.compiled is False
    assert _code(suite) == abx_benchmark.EXIT_REGRESSION


def test_not_attributable_and_partial_coverage_do_not_fail() -> None:
    # Unmeasurable at the baseline and after alike, and two repositories without tests.
    rows = {
        "r1": _node_row(),
        "r2": _node_broken(baseline_error=True),
        "r3": {**_node_row(0), "built": "no-tests", "source": "none"},
    }
    gate = _node_gate(rows)
    assert gate.coverage is not None and gate.coverage["verified"] == 1
    assert _code(_trial("x", gate)) == abx_benchmark.EXIT_OK
    # A row without the coverage keys for the same state: flags false, no `not_attributable` key.
    old = _trial("x", gate)
    old.score.compiled = False
    for entry in old.score.detail["gate"]["by_service"].values():
        entry.pop(node_gate.NOT_ATTRIBUTABLE, None)
    assert old.score.no_regressions is False
    assert _code(old) == abx_benchmark.EXIT_OK
    # Maven: a module that did not compile at the baseline either, and one with no baseline test.
    assert (
        _code(_trial("x", _maven_gate(not_compiled={"baseline_tests": 0}))) == abx_benchmark.EXIT_OK
    )
    # A journal row without the evidence keys: `compiled: false` and nothing that says whose it is.
    bare = _trial("b", _maven_gate())
    bare.score.compiled = False
    assert _code(bare) == abx_benchmark.EXIT_OK
    # A suite the arm wrote that does not load is not a build that worked at the baseline.
    row = _node_row()
    row["suites_failed_to_run_count"] = 1
    row["suites_failed_to_run_why"] = {node_gate.SUITE_WRITTEN: 1}
    assert _code(_trial("a", _node_gate({"r1": row, "r2": _node_row()}))) == abx_benchmark.EXIT_OK


def test_an_ungated_or_skipped_row_is_not_a_regression() -> None:
    # No gate ran: a skipped gate, no container runtime, a gate that raised.
    assert _code(_trial("a", None)) == abx_benchmark.EXIT_OK
    skipped = _trial("b", None, summary="gate: skipped - no change")
    assert abx_benchmark.gate_regression(skipped) is None
    assert _code(skipped) == abx_benchmark.EXIT_OK
    # A budget stop spent nothing and is never a failed trial - nor a regression.
    stop = _trial("x", None, status=abx_benchmark.BUDGET_STOPPED_STATUS)
    assert _code(stop) == abx_benchmark.EXIT_OK
    # A Maven timeout: `ran` true, `compiled` false - an unknown outcome, not a regression.
    timeout = GateResult(ran=True, summary="mvn timed out after 60s")
    assert _code(_trial("x", timeout)) == abx_benchmark.EXIT_OK
    # A full disk: not measured, 0 regressions counted.
    full = GateResult(
        ran=True, not_measured="no_space", summary="gate not measured for lack of space"
    )
    assert _code(_trial("x", full)) == abx_benchmark.EXIT_OK
    # A Node row that timed out, and one not gated.
    slow = {**_node_broken(baseline_error=False), "built": node_gate.BUILT_TIMEOUT}
    slow.pop("build_failed")
    assert _code(_trial("x", _node_gate({"r1": _node_row(), "r2": slow}))) == abx_benchmark.EXIT_OK


def test_harness_error_and_failed_trial_outrank_a_regression() -> None:
    regressed = _trial("b", _maven_gate(regressions=("x",)))
    failed = _trial("a", _maven_gate(), status="timeout")
    assert _code(failed, regressed) == abx_benchmark.EXIT_TRIAL_FAILED
    # An arm asked for that produced no row.
    assert (
        abx_benchmark.exit_code_for(("a", "b"), {"a": [], "b": [regressed]}, {})
        == abx_benchmark.EXIT_TRIAL_FAILED
    )

    class _Outcome:
        error = "boom"

    code = abx_benchmark.exit_code_for(("b",), {"b": [regressed]}, {"b": _Outcome()})  # type: ignore[dict-item]
    assert code == abx_benchmark.EXIT_HARNESS_ERROR


def test_the_verdict_line_names_the_arm_and_the_count() -> None:
    clean = _trial("a", _maven_gate())
    tests = _trial("x", _maven_gate(regressions=("one", "two", "three")))
    build = _trial("b", _maven_gate(not_compiled={"baseline_tests": 4}))
    rows = [clean, build, tests]
    line = abx_benchmark.verdict_line(abx_benchmark.EXIT_REGRESSION, rows)
    assert line == "FAIL - regression: arm b build, arm x 3 test(s)"
    assert f"benchmark: {line}".startswith("benchmark: FAIL")
    both = _trial("x", _maven_gate(regressions=("one",), not_compiled={"baseline_tests": 4}))
    assert (
        abx_benchmark.verdict_line(abx_benchmark.EXIT_REGRESSION, [both])
        == "FAIL - regression: arm x 1 test(s) + build"
    )
    # More than one row of an arm: the trial is named.
    pair = [
        _trial("b", _maven_gate(), number=1),
        _trial("b", _maven_gate(regressions=("x",)), number=2),
    ]
    assert (
        abx_benchmark.verdict_line(abx_benchmark.EXIT_REGRESSION, pair)
        == "FAIL - regression: arm b trial 2 1 test(s)"
    )
    # The other verdicts read as they did.
    assert abx_benchmark.verdict_line(abx_benchmark.EXIT_OK, [clean]) == "PASS"
    assert abx_benchmark.verdict_line(abx_benchmark.EXIT_TRIAL_FAILED, [clean]) == "FAIL (exit 1)"
    # ... and a failed trial beside a regression still names the regression.
    assert (
        abx_benchmark.verdict_line(abx_benchmark.EXIT_TRIAL_FAILED, rows)
        == "FAIL (exit 1) - regression: arm b build, arm x 3 test(s)"
    )
    # The report's note under the per-trial table.
    assert abx_benchmark.regression_note(rows) == (
        "> **Verdict:** FAIL - regression: arm b build, arm x 3 test(s) — a gated row whose change "
        "regressed a test, or broke a build that worked at the baseline, fails the benchmark "
        "(AA-954)."
    )
    assert abx_benchmark.regression_note([clean]) == ""


def _recorded_run(tmp_path: Path, rows: list[Trial], *, exit_code: int, verdict: str) -> Path:
    run_dir = tmp_path / "benchmark-t-recorded"
    run_dir.mkdir()
    (run_dir / "trials.jsonl").write_text("".join(json.dumps(t.as_dict()) + "\n" for t in rows))
    activity_log.append(
        run_dir,
        actor="harness",
        step="harness_exit",
        phase="mark",
        data={"verdict": verdict, "exit": str(exit_code)},
    )
    return run_dir


def test_rerender_recomputes_and_says_so(tmp_path: Path) -> None:
    regressed = [_trial("a", _maven_gate()), _trial("x", _maven_gate(regressions=("one", "two")))]
    run_dir = _recorded_run(tmp_path, regressed, exit_code=0, verdict="PASS")
    before = {p.name: p.read_bytes() for p in run_dir.iterdir()}
    line = abx_benchmark.recomputed_verdict_line(run_dir, regressed, ("a", "x"))
    assert line == (
        "verdict recomputed under the rule of 19/11/2026 (AA-954): FAIL - regression: arm x "
        "2 test(s) (exit 7); the run recorded PASS (exit 0)"
    )
    # Recorded files are never rewritten.
    assert {p.name: p.read_bytes() for p in run_dir.iterdir()} == before
    # The same verdict: nothing is said.
    clean = [_trial("a", _maven_gate()), _trial("x", _maven_gate())]
    (tmp_path / "same").mkdir()
    same = _recorded_run(tmp_path / "same", clean, exit_code=0, verdict="PASS")
    assert abx_benchmark.recomputed_verdict_line(same, clean, ("a", "x")) == ""
    # A run that recorded no verdict (no activity log): nothing to differ from.
    bare = tmp_path / "bare"
    bare.mkdir()
    assert abx_benchmark.recomputed_verdict_line(bare, regressed, ("a", "x")) == ""
    # The re-render path prints it.
    source = (REPO_ROOT / "autonomous_agent" / "harness" / "arm_run.py").read_text()
    body = source[source.index("def _rerender(") : source.index("# --- driver ---")]
    assert "recomputed_verdict_line(" in body


def test_design_holds_the_decision_and_brackets_the_old_one() -> None:
    design = (REPO_ROOT / ".sdd" / "DESIGN.md").read_text()
    decisions = design[design.index("## Decisions") :]
    new = [line for line in decisions.splitlines() if "AA-954" in line and "19/11/2026" in line]
    assert new, "the Decision of 19/11/2026 is recorded"
    assert any("the run completed and no arm regressed" in line for line in new)
    old = [line for line in decisions.splitlines() if "AA-951" in line and "18/11/2026" in line]
    assert any(re.search(r"\*\[19/11/2026, AA-954: superseded", line) for line in old)


@pytest.mark.parametrize("name", ["exit_code_for", "verdict_line", "gate_regression"])
def test_the_verdict_helpers_are_public(name: str) -> None:
    assert callable(getattr(abx_benchmark, name))


def test_the_hosted_flow_names_the_regression() -> None:
    source = (REPO_ROOT / "extensions" / "agentcore" / "orchestrator_server.py").read_text()
    assert "EXIT_REGRESSION" in source
    assert "a gated row regressed" in source
