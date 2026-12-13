"""Gate coverage in the verdict.

A many-repository row says how many changed repositories the gate verified, names the unmeasured
and the test-less ones, keeps its flags consistent, and the run status headline carries the
integration report's failure count. The fixture: eight changed repositories, four measured, two
that could not be installed at the baseline nor after the change (the same native-build failure),
two without tests.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any

from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness import node_gate
from autonomous_agent.harness.maven import GateResult
from autonomous_agent.harness.scoring import Score
from autonomous_agent.nodes import terminal

REPO_ROOT = Path(__file__).resolve().parents[2]

_NATIVE = (
    "npm error node-pre-gyp ERR! cwd /ws/node_modules/{module}\n"
    "npm error node-pre-gyp ERR! node -v v24.22.3\n"
    "npm error node-pre-gyp ERR! not ok\n"
)


def _measured(tests: int, source: str = "junit") -> dict[str, Any]:
    return {
        "built": "success",
        "compiled": True,
        "tests": tests,
        "failures": 0,
        "regressions": [],
        "newly_passing": [],
        "source": source,
        "elapsed_s": 250.0,
        "install": "ci",
    }


def _no_tests() -> dict[str, Any]:
    return {
        "built": "no-tests",
        "compiled": True,
        "tests": 0,
        "failures": 0,
        "regressions": [],
        "newly_passing": [],
        "source": "none",
        "elapsed_s": 0.0,
        "install": "none",
    }


def _unmeasured(module: str, *, baseline: bool = True) -> dict[str, Any]:
    tail = _NATIVE.format(module=module)
    entry: dict[str, Any] = {
        "built": "failure",
        "compiled": False,
        "tests": 0,
        "failures": 0,
        "regressions": [],
        "newly_passing": [],
        "source": "exit_code",
        "elapsed_s": 41.2,
        "install": "ci",
        "install_error": tail,
        "failure_tail": tail,
        "failure_class": "native_build",
        "build_failed": True,
        "unmeasured": True,
        "output_tail": tail,
    }
    if baseline:
        entry["baseline_error"] = tail
    return entry


def recorded_rows() -> dict[str, dict[str, Any]]:
    """The eight rows of the gate, cut to the keys the gate's totals read."""
    return {
        "ledger": _measured(3754),
        "settlement": _measured(776, "junit_stdout"),
        "wallet-demo": _no_tests(),
        "api-adapter": _measured(747),
        "test-harness": _no_tests(),
        "adapter": _unmeasured("sqlite3"),
        "quoting": _measured(734),
        "sdk": _unmeasured("grpc"),
    }


def _settled(rows: dict[str, dict[str, Any]]) -> GateResult:
    gate = GateResult(ran=True, by_service=copy.deepcopy(rows))
    return node_gate.settle(gate)


def _trial(arm: str, gate: GateResult, number: int = 1) -> Any:
    from autonomous_agent.harness.abx_harness import Trial

    trial = Trial(arm=arm, trial=number, task_id="t", status="ok")
    trial.score = Score(
        detail={"gate": gate.as_dict()},
        touched=sorted(gate.by_service),
        gate_ran=gate.ran,
        compiled=gate.compiled,
        regressions=list(gate.regressions),
        gate_summary=gate.summary,
    )
    return trial


def test_coverage_counts_changed_verified_unmeasured_and_test_less() -> None:
    gate = _settled(recorded_rows())
    assert gate.coverage == {
        "changed": 8,
        "verified": 4,
        "unmeasured": ["adapter", "sdk"],
        "no_tests": ["test-harness", "wallet-demo"],
    }
    assert gate.as_dict()["coverage"] == gate.coverage
    # A package the arm added inside a repository is no changed repository.
    rows = recorded_rows()
    rows["quoting/extra"] = {**_measured(3), "added": True}
    assert (_settled(rows).coverage or {})["changed"] == 8


def test_unmeasured_at_baseline_and_after_does_not_falsify_the_flags() -> None:
    gate = _settled(recorded_rows())
    assert gate.compiled is True
    assert gate.no_regressions is True
    assert gate.by_service["adapter"]["not_attributable"] is True
    assert gate.by_service["sdk"]["not_attributable"] is True
    # The row keeps what it measured: it did not compile, and it is still unmeasured.
    assert gate.by_service["adapter"]["compiled"] is False
    assert gate.by_service["adapter"]["unmeasured"] is True
    assert "not_attributable" not in gate.by_service["ledger"]


def test_measurable_at_baseline_and_broken_after_still_fails() -> None:
    rows = recorded_rows()
    rows["sdk"] = _unmeasured("grpc", baseline=False)
    gate = _settled(rows)
    assert "not_attributable" not in gate.by_service["sdk"]
    assert gate.compiled is False
    assert gate.no_regressions is False
    assert gate.coverage is not None
    assert gate.coverage["verified"] == 4
    assert gate.coverage["unmeasured"] == ["adapter", "sdk"]
    # A baseline that failed for another reason does not excuse the change either.
    rows["sdk"]["baseline_error"] = "the baseline of sdk timed out after 900 s"
    other = _settled(rows)
    assert "not_attributable" not in other.by_service["sdk"]
    assert other.compiled is False


def test_summary_and_verdict_line_name_partial_coverage() -> None:
    gate = _settled(recorded_rows())
    assert gate.summary == (
        "8 repositories; 6011 tests; 0 failing; 0 regressions; 2 unmeasured"
        "; verified 4 of 8 changed repositories"
    )
    trials = [_trial("a", _settled({"ledger": _measured(5), "quoting": _measured(7)}))]
    trials.append(_trial("x", gate))
    assert abx_benchmark.verdict_line(abx_benchmark.EXIT_OK, trials) == "PASS"
    assert abx_benchmark.gate_coverage_lines(trials) == [
        (
            "gate coverage: arm x verified 4 of 8 changed repositories "
            "(unmeasured: adapter, sdk; no tests: test-harness, wallet-demo)"
        )
    ]
    # Two trials of an arm are told apart.
    again = [_trial("x", gate, 1), _trial("x", gate, 2)]
    assert [line.split(" verified")[0] for line in abx_benchmark.gate_coverage_lines(again)] == [
        "gate coverage: arm x trial 1",
        "gate coverage: arm x trial 2",
    ]
    # The report says it under the per-trial table and in the gate cell.
    section = "\n".join(abx_benchmark._per_trial_section([trials[1]], ["x"]))
    assert "clean — verified 4 of 8" in section
    assert "> **Gate coverage:** `x1` verified 4 of 8 changed repositories" in section


def test_full_coverage_text_is_unchanged() -> None:
    gate = _settled({"ledger": _measured(5), "quoting": _measured(7)})
    assert gate.summary == "2 repositories; 12 tests; 0 failing; 0 regressions"
    assert gate.coverage == {"changed": 2, "verified": 2, "unmeasured": [], "no_tests": []}
    assert abx_benchmark.gate_coverage_lines([_trial("x", gate)]) == []
    section = "\n".join(abx_benchmark._per_trial_section([_trial("x", gate)], ["x"]))
    assert "verified" not in section and "Gate coverage" not in section
    # One changed repository: the row keeps its shape.
    single = _settled({"quoting": _measured(7)})
    assert single.coverage is None
    assert "coverage" not in single.as_dict()
    assert single.summary == "1 repositories; 7 tests; 0 failing; 0 regressions"
    # A journal row without the key says nothing.
    old = _trial("x", gate)
    del old.score.detail["gate"]["coverage"]
    assert abx_benchmark.gate_coverage_lines([old]) == []


def test_the_recorded_row_of_18112026_re_renders_as_verified_4_of_8() -> None:
    gate = _settled(recorded_rows())
    trial = _trial("x", gate)
    assert trial.score.compiled is True
    assert trial.score.no_regressions is True
    assert trial.score.gate_summary.endswith("; verified 4 of 8 changed repositories")
    exit_code = abx_benchmark.exit_code_for(["x"], {"x": [trial]}, {})
    assert abx_benchmark.verdict_line(exit_code, [trial]) == "PASS"
    assert abx_benchmark.gate_coverage_lines([trial])[0].startswith(
        "gate coverage: arm x verified 4 of 8 changed repositories"
    )


def test_status_headline_carries_the_integration_reports_count() -> None:
    ledger: Any = {
        terminal.TEST_REPAIRS_KEY: {"baseline_failing_now": [], terminal.FAILING_NEW_KEY: []}
    }
    data = {"compiled": True, "exit_code": 1, "tests_passed": 6526, "tests_failed": 27}
    _state, cells, _notes = terminal.build_headline(data, ledger)
    assert cells.endswith(
        "**Tests failed:** 0 (0 at baseline, 0 new)"
        " · 27 reported by the integration pass, not classified"
    )
    # The paragraph under the headline stays.
    assert terminal.failed_count_difference_note(data, ledger).startswith(
        "**Failure counts differ.**"
    )
    # Agreeing figures print nothing more.
    agreeing = {**data, "tests_failed": 0}
    _state, cells, _notes = terminal.build_headline(agreeing, ledger)
    assert cells.endswith("**Tests failed:** 0 (0 at baseline, 0 new)")


def test_design_holds_the_decision() -> None:
    design = (REPO_ROOT / ".sdd" / "DESIGN.md").read_text(encoding="utf-8")
    decisions = design[design.index("\n## Decisions") :]
    found = re.search(r"18/11/2026[^\n]*AA-951[^\n]*", decisions)
    assert found is not None
    line = found.group(0)
    assert "not attributable" in line
    assert "coverage" in line
    assert "blocks PASS" in line


def test_status_headline_has_no_clause_when_the_report_counts_fewer() -> None:
    # The report counts 0 and the classification 3 - the headline is the
    # classification's alone; the paragraph under it still says the counts differ.
    ledger: Any = {
        terminal.TEST_REPAIRS_KEY: {
            "baseline_failing_now": ["a::T::one", "a::T::two", "a::T::three"],
            terminal.FAILING_NEW_KEY: [],
        }
    }
    data = {"compiled": True, "exit_code": 1, "tests_passed": 120, "tests_failed": 0}
    _state, cells, _notes = terminal.build_headline(data, ledger)
    assert cells.endswith("**Tests failed:** 3 (3 at baseline, 0 new)")
    assert "reported by the integration pass" not in cells
    assert terminal.failed_count_difference_note(data, ledger).startswith(
        "**Failure counts differ.**"
    )
