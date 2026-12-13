"""The gate counts only what it built.

`TEST-*.xml` files left in modules the gate never rebuilt (`by_service[*].built == "unknown"`), for
instance by a whole-tree sweep before the gate, are not the gate's results.
A report counts only when the Reactor Summary says the gate built
its module in this invocation; everything else is *stale* and is named, not summed. `regressions` and
`newly_passing` compare per test name.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.harness.abx_harness import Trial
from autonomous_agent.harness.accounting import Metrics
from autonomous_agent.harness.maven import (
    BUILT_FAILURE,
    BUILT_SUCCESS,
    BUILT_UNKNOWN,
    GateResult,
    partition_by_built,
    run_gate,
)
from tests.harness.report_support import _report
from tests.harness.test_maven import _POM_WITH_NAME, _fake_build, _write_pom

ROOT = Path(__file__).resolve().parents[2]
OPERATOR_DOCS = ("docs/architecture.md", "docs/gotchas.md")


def _trial(status: str = "ok", arm: str = "x") -> Trial:
    return Trial(task_id="t", arm=arm, trial=1, status=status, metrics=Metrics())


_SUMMARY_ONE_BUILT = (
    "[INFO] Reactor Summary:\n"
    "[INFO] \n"
    "[INFO] ts-built 1.0 ...................................... SUCCESS [  2.000 s]\n"
    "[INFO] BUILD SUCCESS\n"
)


def _two_modules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> GateResult:
    """One module the gate built (a reactor row), one with reports and no row - a stale sweep."""
    for module in ("ts-built", "ts-stale"):
        _write_pom(tmp_path, module, _POM_WITH_NAME.format(artifact=module, name=module))
    _fake_build(
        monkeypatch,
        {
            "ts-built": {"ok": "pass", "red": "fail"},
            "ts-stale": {"s1": "fail", "s2": "fail", "s3": "pass"},
        },
        _SUMMARY_ONE_BUILT,
    )
    baseline = {"C#red": "fail", "C#s1": "fail", "C#s2": "pass", "C#ok": "fail"}
    return run_gate(tmp_path, ("ts-built",), tmp_path / "m2", 60, baseline, "/rt")


def test_partition_by_built_is_pure_and_names_the_stale_modules() -> None:
    by_module = {"a": {"C#1": "pass", "C#2": "fail"}, "b": {"C#3": "fail"}, "c": {"C#4": "pass"}}
    built = {"a": BUILT_SUCCESS, "b": BUILT_FAILURE, "c": BUILT_UNKNOWN}
    counted, stale, ignored = partition_by_built(by_module, built)
    assert counted == {"a": by_module["a"], "b": by_module["b"]}
    assert stale == ["c"] and ignored == 1
    # A module with reports but no status at all is stale too (never built here, never a guess).
    counted, stale, ignored = partition_by_built(by_module, {"a": BUILT_SUCCESS})
    assert set(counted) == {"a"} and stale == ["b", "c"] and ignored == 2


def test_a_module_the_gate_did_not_build_is_stale_and_uncounted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = _two_modules(tmp_path, monkeypatch)
    assert g.ran and g.compiled
    assert g.tests_total == 2 and g.current_failures == 1, "the built module alone"
    assert g.stale_modules == ["ts-stale"] and g.stale_reports_ignored == 3
    assert set(g.by_service) == {"ts-built"}, "no row for a module the gate did not build"
    assert g.by_service["ts-built"]["built"] == BUILT_SUCCESS
    d = g.as_dict()
    assert d["stale_modules"] == ["ts-stale"] and d["stale_reports_ignored"] == 3
    assert "2 tests; 1 failing" in g.summary and "stale" in g.summary


def test_regressions_and_newly_passing_do_not_move(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The differential fields compare per test name; a stale report reproduces the baseline."""
    g = _two_modules(tmp_path, monkeypatch)
    assert g.regressions == [] and g.newly_passing == ["C#ok"]


def test_a_module_in_modules_without_a_reactor_row_is_still_an_unknown_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What `test_maven.py` pins stays: a *declared* module the summary does not name is `unknown`,
    with no reports counted for it - and it is not a stale module (nothing was left behind)."""
    for module in ("ts-built", "ts-unmapped"):
        _write_pom(tmp_path, module, _POM_WITH_NAME.format(artifact=module, name=module))
    _fake_build(monkeypatch, {"ts-built": {"ok": "pass"}}, _SUMMARY_ONE_BUILT)
    g = run_gate(tmp_path, ("ts-built", "ts-unmapped"), tmp_path / "m2", 60, {}, "/rt")
    assert g.by_service["ts-unmapped"]["built"] == BUILT_UNKNOWN
    assert g.stale_modules == [] and g.stale_reports_ignored == 0


def test_the_report_shows_the_stale_row(tmp_path: Path) -> None:
    x = _trial("ok", arm="x")
    x.score.detail["gate"] = {
        "tests_total": 278,
        "stale_reports_ignored": 424,
        "stale_modules": ["ts-a", "ts-b"],
    }
    clean = _trial("ok", arm="b")
    clean.score.detail["gate"] = {"tests_total": 5, "stale_reports_ignored": 0, "stale_modules": []}
    old = _trial("ok", arm="a")
    old.score.detail["gate"] = {"tests_total": 3}
    text = _report(tmp_path, a=old, b=clean, x=x)
    assert (
        "| stale surefire reports ignored | not recorded | 0 | 424 (modules: ts-a, ts-b) |" in text
    )


def test_exit_criteria_gate_counts_only_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The gate counts only the modules it built."""
    g = _two_modules(tmp_path, monkeypatch)
    assert (g.tests_total, g.current_failures) == (2, 1)
    assert "ts-stale" not in g.by_service
    assert g.stale_modules == ["ts-stale"] and g.stale_reports_ignored == 3
    assert g.regressions == [] and g.newly_passing == ["C#ok"]
    assert {"stale_modules", "stale_reports_ignored"} <= set(g.as_dict())
    assert isinstance(Trial(task_id="t", arm="x", trial=1, status="ok"), Trial)
    for name in OPERATOR_DOCS:
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "stale" in text.lower() and "surefire" in text.lower(), f"{name} lacks the rule"
