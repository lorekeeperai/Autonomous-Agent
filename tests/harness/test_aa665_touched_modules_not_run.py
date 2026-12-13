"""A touched in-tree module the gate's test command does not run is named.

A module an arm creates is gated as an ``added`` row. A module that **exists at the pin**, that the
arm's diff touches and that the task's test command does not run is named by the Maven gate -
``not_run: [module, …]`` on the gate row, ``; <k> not run`` at the end of the summary, ``not_run``
in the facts dump's ``gate`` block. No verdict, no total and no default changes. The gate asks for
such modules in a second invocation (``extra`` rows); the fake Maven here leaves nothing for them,
so they stay named.

Hermetic: Maven is replaced.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.harness import abx_harness, flow_facts, maven
from autonomous_agent.harness.abx_harness import Gate, Trial, _apply_gate
from autonomous_agent.harness.maven import GateResult, run_gate, touched_reference_modules
from tests.harness.test_maven import _POM_WITH_NAME, _write_pom, _write_reports

ROOT = Path(__file__).resolve().parents[2]


def _patch(*paths: str) -> str:
    return "".join(f"diff --git a/{p} b/{p}\n--- a/{p}\n+++ b/{p}\n" for p in paths)


def test_touched_reference_modules_are_pin_modules_holding_a_changed_path() -> None:
    patch = _patch(
        "svc-a/src/main/java/a/A.java",
        "svc-c/src/test/java/c/CTest.java",
        "svc-new/pom.xml",
        "pom.xml",
        "group/svc-d/src/main/java/d/D.java",
        "svc-c-extra/readme.txt",
    )
    reference = ("svc-a", "svc-b", "svc-c", "group/svc-d")
    assert touched_reference_modules(reference, patch) == ("svc-a", "svc-c", "group/svc-d")
    assert touched_reference_modules(None, patch) == (), "no reference, no guess"
    assert touched_reference_modules(reference, "") == ()


_SUMMARY = (
    "[INFO] Reactor Summary:\n"
    "[INFO] \n"
    "[INFO] svc-up 1.0 ........................................ SUCCESS [  1.000 s]\n"
    "[INFO] svc-a 1.0 ......................................... SUCCESS [  2.000 s]\n"
    "[INFO] BUILD SUCCESS\n"
)


def _gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, touched: tuple[str, ...]
) -> tuple[GateResult, list[tuple[str, ...]]]:
    for module in ("svc-a", "svc-up", "svc-c", "svc-d"):
        _write_pom(tmp_path, module, _POM_WITH_NAME.format(artifact=module, name=module))
    asked: list[tuple[str, ...]] = []

    class _Proc:
        stdout = _SUMMARY
        returncode = 0

    def _run(worktree: Path, modules: tuple[str, ...], *a: object, **k: object) -> _Proc:
        asked.append(modules)
        _write_reports(worktree, "svc-a", {"kept": "pass"})
        return _Proc()

    monkeypatch.setattr(maven, "_mvn", _run)
    g = run_gate(
        tmp_path, ("svc-a",), tmp_path / "m2", 60, {"C#kept": "pass"}, "/rt", touched=touched
    )
    return g, asked


def test_a_touched_module_outside_the_test_command_is_named_not_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g, asked = _gate(tmp_path, monkeypatch, ("svc-a", "svc-c"))
    # The module is asked for in a second invocation; this one leaves no
    # report and no reactor row for it, so it stays named.
    assert asked == [("svc-a",), ("svc-c",)]
    assert g.not_run == ["svc-c"]
    assert g.as_dict()["not_run"] == ["svc-c"]
    assert "svc-c" not in g.by_service
    assert g.summary.endswith("; 1 not run")
    assert (g.tests_total, g.regressions, g.no_regressions) == (1, [], True), "no verdict change"


def test_an_untouched_module_is_not_listed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    g, _ = _gate(tmp_path, monkeypatch, ("svc-a",))
    assert g.not_run == [] and g.as_dict()["not_run"] == []
    assert "not run" not in g.summary


def test_a_touched_module_the_reactor_built_upstream_is_not_listed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # svc-up has a Reactor Summary row (`-am`): the test command reached it, tests or none.
    g, _ = _gate(tmp_path, monkeypatch, ("svc-up", "svc-c", "svc-d"))
    assert g.not_run == ["svc-c", "svc-d"]
    assert g.summary.endswith("; 2 not run")


def test_the_harness_passes_the_pin_modules_the_diff_touches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, object] = {}

    def _run_gate(*args: object, **kwargs: object) -> GateResult:
        seen.update(kwargs)
        return GateResult(ran=True, compiled=True, not_run=["svc-c"], summary="1 tests; 1 not run")

    monkeypatch.setattr(abx_harness, "run_gate", _run_gate)
    monkeypatch.setattr(
        abx_harness, "_reference_modules", lambda tree, task: ("svc-a", "svc-b", "svc-c")
    )
    task = type("T", (), {"modules": ("svc-a",), "corpus": "none"})()
    trial = Trial(task_id="t", arm="a", trial=1, status="ok")
    _apply_gate(
        trial,
        tmp_path,
        task,  # type: ignore[arg-type]
        Gate(enabled=True, runtime="/usr/bin/docker"),
        diff=_patch("svc-a/src/main/java/a/A.java", "svc-c/src/test/java/c/CTest.java"),
    )
    assert seen["touched"] == ("svc-a", "svc-c")
    assert trial.score.detail["gate"]["not_run"] == ["svc-c"]
    # Without a diff nothing is named.
    seen.clear()
    _apply_gate(trial, tmp_path, task, Gate(enabled=True, runtime="/usr/bin/docker"))  # type: ignore[arg-type]
    assert seen["touched"] == ()


def test_flow_facts_carries_not_run_in_the_gate_block() -> None:
    facts = flow_facts._gate_facts({"ran": True, "by_service": {}, "not_run": ["svc-c"]})
    assert facts is not None and facts["not_run"] == ["svc-c"]
    before = flow_facts._gate_facts({"ran": True, "by_service": {}})
    assert before is not None and before["not_run"] is None, "a row recorded before the key"
