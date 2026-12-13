"""A touched module outside the gate's test command is run as an extra row.

The Maven gate runs the tests of such modules (``not_run``) in a second invocation after its own
and records each as a ``by_service`` row marked ``extra: true``:

* no baseline is asked for, so nothing in it can regress or read newly passing; its failing and
  passing ids are listed on the row (``failing`` / ``passing``);
* it is outside the gate's totals, ``compiled`` and verdict, and scoring reads the module as
  unverified; the summary ends ``; <k> extra``;
* a module the second invocation does not reach either stays in ``not_run``;
* the reconciliation names a declared repair that passes or fails in an extra row
  (``declared_passing_extra`` / ``declared_failing_extra``).

Hermetic: Maven is replaced.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import flow_facts, maven, scoring, test_repairs
from autonomous_agent.harness.maven import GateResult, run_gate
from autonomous_agent.harness.scoring import Score
from tests.harness.test_maven import _POM_WITH_NAME, _write_pom, _write_reports

ROOT = Path(__file__).resolve().parents[2]

_MAIN = (
    "[INFO] Reactor Summary:\n"
    "[INFO] \n"
    "[INFO] svc-a 1.0 ......................................... SUCCESS [  2.000 s]\n"
    "[INFO] BUILD SUCCESS\n"
)
_EXTRA = (
    "[INFO] Reactor Summary:\n"
    "[INFO] \n"
    "[INFO] svc-c 1.0 ......................................... FAILURE [  2.000 s]\n"
    "[INFO] BUILD FAILURE\n"
)


class _Proc:
    returncode = 0

    def __init__(self, stdout: str) -> None:
        self.stdout = stdout


def _gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    touched: tuple[str, ...],
    *,
    extra: Any = None,
    main_stdout: str = _MAIN,
) -> tuple[GateResult, list[tuple[str, ...]]]:
    """The gate over ``svc-a`` (the task's module); ``extra`` answers the second invocation -
    by default it runs ``svc-c`` with one passing and one failing test."""
    for module in ("svc-a", "svc-c", "svc-d"):
        _write_pom(tmp_path, module, _POM_WITH_NAME.format(artifact=module, name=module))
    asked: list[tuple[str, ...]] = []

    def default_extra(worktree: Path, modules: tuple[str, ...]) -> _Proc:
        _write_reports(worktree, "svc-c", {"mended": "pass", "red": "fail"})
        return _Proc(_EXTRA)

    def _run(worktree: Path, modules: tuple[str, ...], *a: object, **k: object) -> _Proc:
        asked.append(modules)
        if len(asked) == 1:
            _write_reports(worktree, "svc-a", {"kept": "pass"})
            return _Proc(main_stdout)
        return (extra or default_extra)(worktree, modules)

    monkeypatch.setattr(maven, "_mvn", _run)
    g = run_gate(
        tmp_path,
        ("svc-a",),
        tmp_path / "m2",
        60,
        {"C#kept": "pass", "C#red": "pass", "C#mended": "fail"},
        "/rt",
        touched=touched,
    )
    return g, asked


def test_a_not_run_modules_tests_are_run_as_an_extra_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g, asked = _gate(tmp_path, monkeypatch, ("svc-a", "svc-c"))
    assert asked == [("svc-a",), ("svc-c",)], "a second invocation, for the unreached module only"
    row = g.by_service["svc-c"]
    assert row["extra"] is True
    assert (row["built"], row["compiled"], row["tests"], row["failures"]) == (
        "failure",
        True,
        2,
        1,
    )
    assert row["failing"] == ["C#red"], "a failure there is listed"
    assert row["passing"] == ["C#mended"]
    assert g.not_run == [] and g.as_dict()["not_run"] == []
    assert g.summary.endswith("; 1 extra")
    assert "not run" not in g.summary


def test_nothing_in_an_extra_row_regresses_or_joins_the_totals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The baseline handed to the gate even says `C#red` passed and `C#mended` failed: an extra
    # row is not compared with it.
    g, _ = _gate(tmp_path, monkeypatch, ("svc-a", "svc-c"))
    row = g.by_service["svc-c"]
    assert row["regressions"] == [] and row["newly_passing"] == []
    assert (g.regressions, g.newly_passing) == ([], [])
    assert (g.tests_total, g.current_failures) == (1, 0), "the gated totals are the task's modules"
    assert g.compiled is True and g.no_regressions is True
    assert g.summary.startswith("1 tests; 0 failing ")


def test_a_module_the_extra_run_does_not_reach_stays_not_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g, asked = _gate(tmp_path, monkeypatch, ("svc-a", "svc-c", "svc-d"))
    assert asked[1] == ("svc-c", "svc-d")
    assert g.by_service["svc-c"]["extra"] is True and "svc-d" not in g.by_service
    assert g.not_run == ["svc-d"]
    assert g.summary.endswith("; 1 extra; 1 not run")


def test_an_extra_run_that_times_out_or_breaks_costs_the_gate_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def timed_out(worktree: Path, modules: tuple[str, ...]) -> _Proc:
        raise subprocess.TimeoutExpired("mvn", 60)

    g, _ = _gate(tmp_path, monkeypatch, ("svc-a", "svc-c"), extra=timed_out)
    assert g.not_run == ["svc-c"] and "svc-c" not in g.by_service
    assert g.compiled is True and g.tests_total == 1
    assert g.summary.endswith("; 1 not run")
    assert any("extra run" in finding and "timed out" in finding for finding in g.findings)


def test_another_failure_of_the_extra_run_is_a_finding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(worktree: Path, modules: tuple[str, ...]) -> _Proc:
        raise OSError("no runtime")

    g, _ = _gate(tmp_path, monkeypatch, ("svc-a", "svc-c"), extra=broken)
    assert g.not_run == ["svc-c"] and g.no_regressions is True
    assert any("extra run" in finding and "OSError" in finding for finding in g.findings)


def test_no_extra_run_without_a_not_run_module_or_a_compiled_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g, asked = _gate(tmp_path, monkeypatch, ("svc-a",))
    assert asked == [("svc-a",)] and "extra" not in g.summary


def test_scoring_reads_an_extra_row_as_unverified_not_correct() -> None:
    row = {
        "built": "success",
        "compiled": True,
        "tests": 2,
        "failures": 0,
        "regressions": [],
        "newly_passing": [],
        "extra": True,
    }
    assert scoring._entry_has_verdict(row) is False, "no baseline, no verdict"
    assert scoring._entry_is_correct(row) is False
    score = Score(touched=["svc-a", "svc-c"], expected=["svc-a", "svc-c"])
    score.gate_ran = True
    score.detail["gate"] = {
        "ran": True,
        "by_service": {
            "svc-a": {"built": "success", "compiled": True, "regressions": []},
            "svc-c": row,
        },
    }
    assert score.correct_touched == ["svc-a"]
    assert score.unverified_touched == ["svc-c"]
    assert scoring._gate_phrase(row) == "tests run without a baseline (outside the task's modules)"


def test_flow_facts_names_the_extra_rows() -> None:
    facts = flow_facts._gate_facts(
        {"ran": True, "by_service": {"svc-c": {"built": "success", "extra": True}, "svc-a": {}}}
    )
    assert facts is not None and facts["extra"] == ["svc-c"]


# --- the reconciliation ---------------------------------------------------------------------------


def test_a_repair_declared_in_an_extra_module_is_observable() -> None:
    record = test_repairs.reconcile(
        ["a.KeptTest#fixed"],
        declared=["a.KeptTest#fixed", "MendedTest#works", "c.RedTest#fails", "GoneTest#nowhere"],
        extra_passing=["c.MendedTest#works", "c.OtherTest#fine"],
        extra_failing=["c.RedTest#fails"],
    )
    assert record["matched"] == ["a.KeptTest#fixed"]
    assert record["declared_passing_extra"] == ["MendedTest#works"]
    assert record["declared_failing_extra"] == ["c.RedTest#fails"]
    assert record["declared_not_newly_passing"] == [
        "GoneTest#nowhere",
        "MendedTest#works",
        "c.RedTest#fails",
    ], "the gate's own list is unchanged"
    assert record["counts"]["declared_passing_extra"] == 1
    assert record["counts"]["declared_failing_extra"] == 1


def test_an_extra_observation_is_not_outside_the_baseline() -> None:
    record = test_repairs.reconcile(
        [],
        declared=["MendedTest#works", "GoneTest#nowhere"],
        still_failing=[],
        extra_passing=["c.MendedTest#works"],
        extra_failing=[],
    )
    assert record["declared_passing_extra"] == ["MendedTest#works"]
    assert record["declared_outside_baseline"] == ["GoneTest#nowhere"]


def test_a_reconciliation_without_extra_rows_keeps_its_keys() -> None:
    record = test_repairs.reconcile(["T#a"], declared=["T#a"])
    assert "declared_passing_extra" not in record and "declared_failing_extra" not in record


def test_the_record_reads_the_extra_rows_of_the_gate() -> None:
    gate = {
        "by_service": {
            "svc-a": {"newly_passing": ["a.KeptTest#fixed"], "regressions": []},
            "svc-c": {
                "extra": True,
                "passing": ["c.MendedTest#works"],
                "failing": ["c.RedTest#fails"],
            },
        }
    }
    record: dict[str, Any] = {
        "source": "gate",
        "declared": [{"test": "MendedTest#works"}, {"test": "RedTest#fails"}],
    }
    test_repairs._reconcile_record(record, ["a.KeptTest#fixed"], gate)
    reconciliation = record["reconciliation"]
    assert reconciliation["declared_passing_extra"] == ["MendedTest#works"]
    assert reconciliation["declared_failing_extra"] == ["RedTest#fails"]
    # A gate without an extra row adds nothing.
    test_repairs._reconcile_record(record, [], {"by_service": {"svc-a": {}}})
    assert "declared_passing_extra" not in record["reconciliation"]


def test_the_docs_name_the_row() -> None:
    guide = (ROOT / "docs" / "operator-guide.md").read_text(encoding="utf-8")
    assert "`extra: true`" in guide
