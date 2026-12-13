"""A registered estate is gated repository by repository, each by its own toolchain. The
Maven run is scripted (surefire trees written by the seam): no `mvn`, no container."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from autonomous_agent.harness import (
    abx_harness,
    maven_repo_gate,
    node_gate,
)
from autonomous_agent.harness import (
    arm_run as abx_benchmark,
)
from autonomous_agent.harness.abx_harness import Gate, member_toolchains
from autonomous_agent.harness.corpus import REGISTRY, get_corpus
from autonomous_agent.harness.maven import GateResult
from autonomous_agent.harness.task import Task
from tests.unit.corpus_estate import Estate, make_estate


def surefire(tree: Path, outcomes: Mapping[str, str]) -> None:
    reports = tree / "target" / "surefire-reports"
    reports.mkdir(parents=True, exist_ok=True)
    by_class: dict[str, list[tuple[str, str]]] = {}
    for test, outcome in outcomes.items():
        cls, method = test.split("#")
        by_class.setdefault(cls, []).append((method, outcome))
    for cls, cases in by_class.items():
        body = "".join(
            f'<testcase classname="{cls}" name="{method}">'
            + ("<failure/>" if outcome == "fail" else "")
            + "</testcase>"
            for method, outcome in cases
        )
        (reports / f"TEST-{cls}.xml").write_text(
            f'<testsuite name="{cls}">{body}</testsuite>', encoding="utf-8"
        )


def scripted(script: Mapping[str, tuple[int, Mapping[str, str]]]) -> Any:
    """A Maven run answering by the tree's directory name: `(exit code, surefire outcomes)`."""
    calls: list[str] = []

    def run(tree: Path, m2: Path, timeout_s: int, runtime: str) -> tuple[int, str]:
        calls.append(tree.name)
        code, outcomes = script[tree.name]
        if outcomes:
            surefire(tree, outcomes)
        return code, "BUILD FAILURE: Could not resolve dependencies" if code else "BUILD SUCCESS"

    run.calls = calls  # type: ignore[attr-defined]
    return run


def trees(tmp_path: Path) -> tuple[Path, Path]:
    base, changed = tmp_path / "ledger-baseline", tmp_path / "ledger"
    base.mkdir()
    changed.mkdir()
    return base, changed


def gate_one(tmp_path: Path, script: Mapping[str, tuple[int, Mapping[str, str]]]) -> dict[str, Any]:
    base, changed = trees(tmp_path)
    return maven_repo_gate.gate_repository(
        "ledger",
        base,
        changed,
        runtime="local",
        cache=tmp_path / "m2",
        timeout_s=60,
        run=scripted(script),
    )


def test_a_maven_repository_is_gated_on_its_own_baseline_against_change(tmp_path: Path) -> None:
    row = gate_one(
        tmp_path,
        {
            "ledger-baseline": (1, {"A#one": "pass", "A#two": "fail"}),
            "ledger": (0, {"A#one": "pass", "A#two": "pass", "B#new": "pass"}),
        },
    )
    assert (row["built"], row["compiled"], row["tests"], row["failures"]) == ("success", True, 3, 0)
    assert row["regressions"] == [] and row["newly_passing"] == ["ledger:A#two"]
    assert (
        row["source"] == "surefire" and row["toolchain"] == "maven" and row["baseline_tests"] == 2
    )


def test_a_regression_in_a_maven_repository_is_on_the_row(tmp_path: Path) -> None:
    row = gate_one(
        tmp_path,
        {
            "ledger-baseline": (0, {"A#one": "pass", "A#two": "pass"}),
            "ledger": (1, {"A#one": "fail", "A#two": "pass"}),
        },
    )
    assert (
        row["regressions"] == ["ledger:A#one"] and row["failures"] == 1 and row["compiled"] is True
    )
    # A change that no longer builds loses every test that passed at the baseline.
    (tmp_path / "b").mkdir()
    broken = gate_one(
        tmp_path / "b", {"ledger-baseline": (0, {"A#one": "pass"}), "ledger": (1, {})}
    )
    assert broken["compiled"] is False and broken["regressions"] == ["ledger:A#one"]
    assert broken["built"] == "failure" and broken["unreadable"] is True


def test_a_maven_build_unresolvable_before_and_after_is_unmeasured(tmp_path: Path) -> None:
    row = gate_one(tmp_path, {"ledger-baseline": (1, {}), "ledger": (1, {})})
    assert row["built"] == node_gate.BUILT_NOT_GATED and row["unmeasured"] is True
    assert row["regressions"] == [] and row["tests"] == 0
    assert "Could not resolve" in row["baseline_error"]
    settled = node_gate.settle(GateResult(ran=True, by_service={"ledger": row}))
    assert settled.regressions == [] and "1 unmeasured" in settled.summary
    assert node_gate.coverage_of({"ledger": row}) == {
        "changed": 1,
        "verified": 0,
        "unmeasured": ["ledger"],
        "no_tests": [],
    }


@pytest.fixture
def estate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Estate:
    made = make_estate(tmp_path, monkeypatch)
    for key, value in made.env.items():
        monkeypatch.setenv(key, value)
    made.run("add-corpus", "everything", "--hyperspace", "Payments", "--hyperspace", "Front")
    return made


def trial_of() -> Any:
    return SimpleNamespace(
        score=SimpleNamespace(
            gate_ran=False, compiled=False, regressions=[], gate_summary="", detail={}
        )
    )


def node_gate_fake(seen: list[list[str]]) -> Any:
    def fake(
        trial: Any,
        repos: Mapping[str, Path],
        task: Any,
        gate: Gate,
        run_dir: Path,
        arm: str,
        n: int,
    ) -> None:
        seen.append(sorted(repos))
        rows = {
            name: {
                "built": "success",
                "compiled": True,
                "tests": 5,
                "failures": 0,
                "regressions": [],
                "newly_passing": [],
                "source": "jest_json",
                "elapsed_s": 1.0,
                "install": "ci",
            }
            for name in repos
        }
        result = node_gate.settle(GateResult(ran=True, by_service=rows))
        trial.score.detail["gate"] = {
            **result.as_dict(),
            "wait_s": 2.0,
            "width": 1,
            "baselines": {},
        }

    return fake


def apply(
    estate: Estate, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: list[str], script: Any
) -> Any:
    corpus = get_corpus("everything")
    gate = Gate(enabled=True, runtime="local", m2=tmp_path / "m2")
    gate.pins = {m.name: m for m in corpus.members}
    gate.member_toolchains = member_toolchains(corpus)
    seen: list[list[str]] = []
    monkeypatch.setattr(abx_harness, "_apply_node_gate", node_gate_fake(seen))
    run = scripted(script)
    monkeypatch.setattr(maven_repo_gate, "run_maven", run)
    repos = {}
    for name in changed:
        clone = tmp_path / "trial" / name
        clone.mkdir(parents=True)
        (clone / ".git").mkdir()
        (clone / "CHANGE.md").write_text("x", encoding="utf-8")
        repos[name] = clone
    run_dir = tmp_path / "runs" / "arm-b-x"
    run_dir.mkdir(parents=True)
    trial = trial_of()
    task = SimpleNamespace(id="adhoc-1", corpus="everything")
    abx_harness._apply_estate_gate(trial, repos, cast(Task, task), gate, run_dir, "b", 1)
    return trial, seen, run.calls, run_dir


def test_a_mixed_change_is_gated_by_each_repositorys_toolchain_in_one_row(
    estate: Estate, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trial, seen, calls, run_dir = apply(
        estate,
        tmp_path,
        monkeypatch,
        ["ledger", "web"],
        {
            "ledger-baseline": (0, {"A#one": "pass"}),
            "ledger": (0, {"A#one": "pass", "A#two": "pass"}),
        },
    )
    assert seen == [["web"]] and calls == ["ledger-baseline", "ledger"]
    gate = trial.score.detail["gate"]
    assert sorted(gate["by_service"]) == ["ledger", "web"]
    assert gate["toolchains"] == {"ledger": "maven", "web": "node"}
    assert trial.score.gate_ran and trial.score.compiled and trial.score.regressions == []
    assert gate["tests_total"] == 7 and gate["no_regressions"] is True
    assert gate["coverage"] == {"changed": 2, "verified": 2, "unmeasured": [], "no_tests": []}
    assert gate["wait_s"] == 2.0 and gate["baselines"] == {}, "the Node gate's own keys are kept"
    assert trial.score.gate_summary.startswith("2 repositories; 7 tests; 0 failing; 0 regressions")
    assert not (run_dir / "gate-b-1-maven").exists(), "the copies are removed"


def test_a_repository_without_a_toolchain_is_listed_test_less(
    estate: Estate, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trial, seen, calls, _ = apply(
        estate,
        tmp_path,
        monkeypatch,
        ["docs", "ledger"],
        {"ledger-baseline": (0, {"A#one": "pass"}), "ledger": (1, {"A#one": "fail"})},
    )
    assert seen == [] and calls == ["ledger-baseline", "ledger"]
    gate = trial.score.detail["gate"]
    assert gate["by_service"]["docs"]["built"] == node_gate.BUILT_NO_TESTS
    assert gate["toolchains"] == {"docs": "none", "ledger": "maven"}
    assert gate["coverage"] == {"changed": 2, "verified": 1, "unmeasured": [], "no_tests": ["docs"]}
    assert trial.score.regressions == ["ledger:A#one"] and gate["no_regressions"] is False
    assert "verified 1 of 2 changed repositories" in trial.score.gate_summary


def test_coverage_is_recorded_for_a_maven_estate(
    estate: Estate, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # One changed repository: a built-in Node gate records no coverage below two; an estate does.
    trial, _, _, _ = apply(
        estate,
        tmp_path,
        monkeypatch,
        ["billing"],
        {"billing-baseline": (1, {}), "billing": (1, {})},
    )
    gate = trial.score.detail["gate"]
    assert gate["coverage"] == {
        "changed": 1,
        "verified": 0,
        "unmeasured": ["billing"],
        "no_tests": [],
    }
    assert trial.score.regressions == [] and "wait_s" in gate and "width" in gate
    skipped = trial_of()
    abx_harness._apply_estate_gate(
        skipped,
        {},
        cast(Task, SimpleNamespace(id="t", corpus="everything")),
        Gate(enabled=False),
        tmp_path,
        "b",
        1,
    )
    assert skipped.score.gate_summary == "--skip-maven: validation gate not run"


def test_built_in_corpora_take_the_gate_path_they_took() -> None:
    assert Gate(enabled=True).member_toolchains == {}
    for corpus in REGISTRY.values():
        assert member_toolchains(corpus) == {}
    harness = Path(abx_harness.__file__).read_text(encoding="utf-8")
    start = harness.index("            if gate.member_toolchains:")
    branch = harness[start : start + 2500]
    assert branch.index("_apply_estate_gate(") < branch.index('elif gate.toolchain == "node":')
    assert branch.index('elif gate.toolchain == "node":') < branch.index(
        "_apply_gate(t, mono, task, gate"
    )
    benchmark = Path(abx_benchmark.__file__).read_text(encoding="utf-8")
    assert 'if registration is not None and corpus.kind == "polyrepo":' in benchmark
    assert "gate.member_toolchains = member_toolchains(corpus)" in benchmark
