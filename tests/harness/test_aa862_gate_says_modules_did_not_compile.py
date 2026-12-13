"""A gate whose gated modules did not compile says so.

One module leaving a surefire report is not a gate that compiled: the baseline-passing tests of
gated modules that did not compile and ran no test are in no comparison. So:

* ``not_compiled`` names every gated module the reactor failed without one surefire report, and
  ``compiled_all`` is false when there is one; the summary ends ``; <k> of <n> modules did not
  compile``;
* ``vanished_not_compiled`` counts the baseline-passing tests whose test class lies in such a
  module of the arm's tree (ids capped under ``vanished_not_compiled_ids``; per row
  ``baseline_tests`` and ``vanished_not_compiled``) - named, never added to ``regressions``;
* ``compiled`` is false when such a module ran tests at the baseline or is one the arm added: the
  gate does not read clean. A module that left no report at the baseline either (the corpus ships
  red) is named and does not flip it. No trial ``status`` and no exit code reads ``compiled``.

Hermetic: Maven is replaced.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness import flow_facts, maven
from autonomous_agent.harness.abx_harness import Trial
from autonomous_agent.harness.arm_run import EXIT_OK, exit_code_for
from autonomous_agent.harness.maven import GateResult, not_compiled_modules, run_gate
from tests.harness.recorded_runs import measure, sweep, sweep_journal_rows
from tests.harness.test_maven import _POM_WITH_NAME, _write_pom, _write_reports

MODULES = ("svc-a", "svc-b", "svc-c", "svc-d")
_STDOUT = (
    "[INFO] Reactor Summary:\n"
    "[INFO] \n"
    "[INFO] svc-a 1.0 ......................................... SUCCESS [  2.000 s]\n"
    "[INFO] svc-b 1.0 ......................................... FAILURE [  2.000 s]\n"
    "[INFO] svc-c 1.0 ......................................... FAILURE [  2.000 s]\n"
    "[INFO] svc-d 1.0 ......................................... FAILURE [  2.000 s]\n"
    "[INFO] BUILD FAILURE\n"
)
BASELINE = {
    "C#kept": "pass",
    "pkg.b.BrokenTest#keeps": "pass",
    "pkg.b.BrokenTest#holds": "pass",
    "pkg.b.BrokenTest$Inner#nested": "pass",
    "pkg.b.BrokenTest#was_red": "fail",
    "pkg.c.OtherTest#stays": "pass",
    "gone.RemovedTest#deleted": "pass",
}


class _Proc:
    returncode = 1

    def __init__(self, stdout: str) -> None:
        self.stdout = stdout


def _test_class(root: Path, module: str, name: str, language: str = "java") -> None:
    path = root / module / "src" / "test" / language / (name.replace(".", "/") + f".{language}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("// a test class\n", encoding="utf-8")


def _gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    baseline: dict[str, str] | None = None,
    stdout: str = _STDOUT,
    added: tuple[str, ...] = (),
    modules: tuple[str, ...] = MODULES,
) -> GateResult:
    """``svc-a`` runs one passing test; ``svc-b``, ``svc-c`` and ``svc-d`` fail in the reactor
    without a report. ``svc-b`` and ``svc-c`` hold test classes the baseline knows (``svc-c``'s in
    Kotlin); ``svc-d`` holds one the baseline never ran."""
    for module in (*modules, *added):
        _write_pom(tmp_path, module, _POM_WITH_NAME.format(artifact=module, name=module))
    _test_class(tmp_path, "svc-b", "pkg.b.BrokenTest")
    _test_class(tmp_path, "svc-c", "pkg.c.OtherTest", "kt")
    _test_class(tmp_path, "svc-d", "pkg.d.NeverRanTest")

    def _run(worktree: Path, asked: tuple[str, ...], *a: object, **k: object) -> _Proc:
        _write_reports(worktree, "svc-a", {"kept": "pass"})
        return _Proc(stdout)

    monkeypatch.setattr(maven, "_mvn", _run)
    return run_gate(
        tmp_path,
        modules,
        tmp_path / "m2",
        60,
        BASELINE if baseline is None else baseline,
        "/rt",
        added=added,
    )


def test_a_gate_with_most_rows_not_compiled_reads_not_compiled_and_names_the_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = _gate(tmp_path, monkeypatch)
    assert g.not_compiled == ["svc-b", "svc-c", "svc-d"]
    assert g.compiled_all is False
    assert g.compiled is False, "modules that ran tests at the baseline no longer compile"
    assert g.no_regressions is False
    assert g.summary == (
        "1 tests; 0 failing (baseline 1); 0 regressions, 0 newly passing; "
        "3 of 4 modules did not compile; 4 baseline-passing tests not run there"
    )
    # The baseline-passing tests of those modules are named, never added to the regressions.
    assert g.regressions == []
    assert g.vanished_not_compiled == 4
    assert g.vanished_not_compiled_ids == [
        "pkg.b.BrokenTest#holds",
        "pkg.b.BrokenTest#keeps",
        "pkg.b.BrokenTest$Inner#nested",
        "pkg.c.OtherTest#stays",
    ]
    rows = g.by_service
    assert (rows["svc-b"]["baseline_tests"], rows["svc-b"]["vanished_not_compiled"]) == (4, 3)
    assert (rows["svc-c"]["baseline_tests"], rows["svc-c"]["vanished_not_compiled"]) == (1, 1)
    assert (rows["svc-d"]["baseline_tests"], rows["svc-d"]["vanished_not_compiled"]) == (0, 0)
    assert "baseline_tests" not in rows["svc-a"] and "vanished_not_compiled" not in rows["svc-a"]
    record = g.as_dict()
    assert record["not_compiled"] == ["svc-b", "svc-c", "svc-d"]
    assert (record["compiled"], record["compiled_all"]) == (False, False)
    assert record["vanished_not_compiled"] == 4
    assert len(record["vanished_not_compiled_ids"]) == 4


def test_a_module_with_no_report_at_the_baseline_is_named_and_does_not_flip_compiled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stdout = _STDOUT.replace("svc-b 1.0 ......................................... FAILURE", "x")
    stdout = stdout.replace("svc-c 1.0 ......................................... FAILURE", "y")
    g = _gate(tmp_path, monkeypatch, stdout=stdout, modules=("svc-a", "svc-d"))
    assert g.not_compiled == ["svc-d"] and g.compiled_all is False
    assert g.compiled is True and g.no_regressions is True, "it ran no test at the baseline either"
    assert g.vanished_not_compiled == 0
    assert g.summary.endswith("0 regressions, 0 newly passing; 1 of 2 modules did not compile")
    assert "vanished_not_compiled_ids" not in g.as_dict()


def test_a_module_the_arm_added_that_does_not_compile_flips_compiled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stdout = _STDOUT.replace("svc-b 1.0 ......................................... FAILURE", "x")
    stdout = stdout.replace("svc-c 1.0 ......................................... FAILURE", "y")
    g = _gate(tmp_path, monkeypatch, stdout=stdout, modules=("svc-a",), added=("svc-d",))
    assert g.not_compiled == ["svc-d"]
    assert g.compiled is False and g.compiled_all is False
    assert g.summary.endswith("; 1 of 2 modules did not compile; 1 added")


def test_a_gate_whose_modules_all_compiled_reads_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stdout = (
        "[INFO] Reactor Summary:\n[INFO] \n"
        "[INFO] svc-a 1.0 ......................................... SUCCESS [  2.000 s]\n"
        "[INFO] BUILD SUCCESS\n"
    )
    g = _gate(tmp_path, monkeypatch, stdout=stdout, modules=("svc-a",), baseline={"C#kept": "pass"})
    assert g.not_compiled == [] and g.compiled_all is True and g.compiled is True
    assert g.vanished_not_compiled == 0
    assert g.summary == "1 tests; 0 failing (baseline 0); 0 regressions, 0 newly passing"
    record = g.as_dict()
    assert record["not_compiled"] == [] and record["compiled_all"] is True
    assert record["vanished_not_compiled"] == 0 and "vanished_not_compiled_ids" not in record
    # A gate that never built carries none of the keys: its row keeps its shape.
    never = GateResult().as_dict()
    assert not {"not_compiled", "compiled_all", "vanished_not_compiled"} & set(never)


def test_rows_alone_say_which_modules_did_not_compile() -> None:
    rows: dict[str, Any] = {
        "svc-a": {"built": "success", "compiled": True, "tests": 0},
        "svc-b": {"built": "failure", "compiled": False, "tests": 0},
        "svc-c": {"built": "failure", "compiled": True, "tests": 3},
        "svc-d": {"built": "unknown", "compiled": False, "tests": 0},
        "svc-e": {"built": "skipped", "compiled": False, "tests": 0},
        "svc-f": {"built": "failure", "compiled": False, "tests": 0, "extra": True},
    }
    assert not_compiled_modules(rows) == (["svc-b"], 5)


def test_the_flip_changes_no_status_and_no_exit_code_and_the_report_says_compile_failure() -> None:
    trial = Trial(task_id="t", arm="a", trial=1, status="ok")
    trial.score.gate_ran = True
    trial.score.compiled = False
    trial.score.detail["gate"] = {"ran": True, "compiled": False, "regressions": []}
    assert trial.status == "ok" and trial.score.no_regressions is False
    assert exit_code_for(("a",), {"a": [trial]}, {}) == EXIT_OK
    assert abx_benchmark._gate_cell(trial) == "not clean"
    assert "compile failure" in abx_benchmark._gate_state(trial)


def test_the_dump_carries_the_keys_or_says_why_not() -> None:
    gate = {
        "ran": True,
        "compiled": False,
        "compiled_all": False,
        "not_compiled": ["svc-b"],
        "vanished_not_compiled": 3,
        "vanished_not_compiled_ids": ["pkg.b.BrokenTest#keeps"],
        "by_service": {},
    }
    facts = flow_facts._gate_facts(gate)
    assert facts is not None
    assert facts["not_compiled"] == ["svc-b"] and facts["compiled_all"] is False
    assert facts["vanished_not_compiled"] == 3
    assert facts["vanished_not_compiled_ids"] == ["pkg.b.BrokenTest#keeps"]
    older = flow_facts._gate_facts({"ran": True, "compiled": True, "by_service": {}})
    assert older is not None
    for key in ("not_compiled", "compiled_all", "vanished_not_compiled"):
        assert older[key] == {"not_applicable": flow_facts.NO_NOT_COMPILED}
    assert "vanished_not_compiled_ids" not in older


@sweep("journals")
def test_the_recorded_maven_gates_replayed_name_their_modules_that_did_not_compile() -> None:
    """Every recorded Maven gate row that reads compiled, replayed through the row rule: each
    named module is a row of that gate that the reactor failed and that ran no test, and the
    count never exceeds the gated rows. How many gates would name one is measured."""
    gates = naming = modules = most = 0
    for row in sweep_journal_rows():
        gate = ((row.payload.get("score") or {}).get("detail") or {}).get("gate") or {}
        by_service = gate.get("by_service")
        if row.error or not isinstance(by_service, dict) or "baselines" in gate:
            continue
        if not gate.get("compiled") or not all(isinstance(r, dict) for r in by_service.values()):
            continue
        gates += 1
        named, gated = not_compiled_modules(by_service)
        assert len(named) <= gated <= len(by_service)
        for module in named:
            entry = by_service[module]
            assert entry.get("built") == "failure" and not entry.get("tests")
        naming += bool(named)
        modules += len(named)
        most = max(most, len(named))
    measure(
        "recorded Maven gates reading compiled, replayed",
        gates=gates,
        naming_a_module_that_did_not_compile=naming,
        modules_named=modules,
        most_in_one_gate=most,
    )
