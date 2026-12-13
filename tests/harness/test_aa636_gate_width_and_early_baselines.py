"""The gate phase can be wider than one, and a baseline is computed once.

* ``--gate-width N`` (default 1; ``AA_GATE_WIDTH`` is read when the flag is absent) lets that many
  arms' gates hold a slot at once; the AgentCore overrides schema carries it as
  ``harness.gate_width``.
* With a width above 1 under a container runtime, the baselines of the repositories an arm's diff
  names start in a background worker (``BaselinePrewarm``, one at a time) as soon as the arm's
  gate is asked for, before it has a slot. ``baseline_outcomes_node`` holds a lock per cache file,
  so the worker and a gate asking for the same baseline compute it once: the cache protocol stays
  the single writer path.
* ``wait_s`` and ``width`` ride on the ``gate.<arm>`` activity event and in the facts dump.

Hermetic: no docker, no npm; git on tiny repositories.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import abx_harness, flow_facts, node_gate
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness import corpus as corpus_module
from autonomous_agent.harness.abx_harness import GATE_LOCK, Gate, Trial
from autonomous_agent.harness.arm_run import build_parser
from autonomous_agent.harness.corpus import CORPUS_CACHE_ENV
from autonomous_agent.harness.gate_slots import GATE_WIDTH_ENV, resolve_gate_width
from autonomous_agent.harness.maven import LOCAL_RUNTIME, BaselineUnusable, GateResult
from autonomous_agent.harness.node_gate import (
    BaselineMemory,
    BaselinePrewarm,
    RepoRun,
    baseline_cache_path,
    baseline_outcomes_node,
)
from tests.harness.node_gate_polyrepo_support import (  # noqa: F401 - `polyrepo` is a fixture
    CORPUS_NAME,
    TASK_ID,
    Polyrepo,
    _task,
    polyrepo,
)
from tests.harness.test_node_gate_gate import _corpus_repo

ROOT = Path(__file__).resolve().parents[2]


# --- the width ------------------------------------------------------------------------------------


def test_the_flag_wins_over_the_environment_and_the_default_is_one() -> None:
    assert resolve_gate_width(None, {}) == (1, "default")
    assert resolve_gate_width(None, {GATE_WIDTH_ENV: "3"}) == (3, GATE_WIDTH_ENV)
    assert resolve_gate_width(2, {GATE_WIDTH_ENV: "3"}) == (2, "--gate-width")
    with pytest.raises(ValueError, match="--gate-width"):
        resolve_gate_width(0, {})
    with pytest.raises(ValueError, match=GATE_WIDTH_ENV):
        resolve_gate_width(None, {GATE_WIDTH_ENV: "two"})


def test_the_parser_and_the_overrides_schema_carry_the_option() -> None:
    parser = build_parser()
    assert parser.parse_args([]).gate_width is None, "absent: env, else 1"
    assert parser.parse_args(["--gate-width", "2"]).gate_width == 2
    schema = json.loads(
        (ROOT / "extensions" / "agentcore" / "overrides.schema.json").read_text(encoding="utf-8")
    )
    assert "gate_width" in schema["properties"]["harness"]["properties"]


def _node_gate(polyrepo: Polyrepo, runtime: str = "docker") -> Gate:  # noqa: F811
    return Gate(
        enabled=True,
        runtime=runtime,
        toolchain="node",
        npm=polyrepo.cache / ".npm",
        pins={p.name: p for p in polyrepo.corpus.members},
        timeout_s=60,
    )


def _result(repo: str) -> GateResult:
    return GateResult(ran=True, compiled=True, summary=f"1 repositories ({repo})")


@pytest.fixture
def wide() -> Any:
    """`GATE_LOCK` at width 2 for one test, back to 1 afterwards."""
    GATE_LOCK.resize(2)
    try:
        yield
    finally:
        GATE_LOCK.resize(1)


def _register(polyrepo: Polyrepo, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    monkeypatch.setenv(CORPUS_CACHE_ENV, str(polyrepo.cache))
    monkeypatch.setitem(corpus_module.REGISTRY, CORPUS_NAME, polyrepo.corpus)


def test_two_arms_touching_disjoint_repositories_gate_concurrently(
    polyrepo: Polyrepo,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wide: None,
) -> None:
    _register(polyrepo, monkeypatch)
    run_dir = tmp_path / "runs" / "t"
    run_dir.mkdir(parents=True)
    gate = _node_gate(polyrepo)
    both_inside = threading.Barrier(2, timeout=10)

    def fake_run_node_gate(repos: Any, *args: Any, **kwargs: Any) -> GateResult:
        both_inside.wait()  # passes only when the two gates hold a slot at the same time
        return _result(next(iter(repos)))

    monkeypatch.setattr(abx_harness, "run_node_gate", fake_run_node_gate)
    monkeypatch.setattr(abx_harness, "baseline_outcomes_node", lambda *a, **k: {})
    trials = {
        arm: Trial(task_id=TASK_ID, arm=arm, trial=1, status="ok", layout="multirepo")
        for arm in ("a", "b")
    }
    touched = {
        "a": {"alpha": tmp_path / "wt-a" / "alpha"},
        "b": {"beta": tmp_path / "wt-b" / "beta"},
    }
    threads = [
        threading.Thread(
            target=abx_harness._apply_node_gate,
            args=(trials[arm], touched[arm], _task(), gate, run_dir, arm, 1),
        )
        for arm in ("a", "b")
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(15)
    for arm in ("a", "b"):
        detail = trials[arm].score.detail
        assert "gate_error" not in detail, detail.get("gate_error")
        assert detail["gate"]["width"] == 2 and detail["gate"]["wait_s"] < 5.0
    gate.prewarm.wait(10)


# --- one baseline, computed once ------------------------------------------------------------------


def _slow_run(calls: list[str], hold: float = 0.2) -> Any:
    def fake_run(
        repo_dir: Path, plan: Any, runtime: str, npm_cache: Path, timeout_s: int = 0
    ) -> RepoRun:
        calls.append(repo_dir.name)
        time.sleep(hold)
        return RepoRun(
            exit_code=0,
            stdout="TAP version 13\nok 1 - one\n1..1\n",
            elapsed_s=hold,
            installed=True,
            timed_out=False,
        )

    return fake_run


def test_two_requests_for_one_baseline_compute_it_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    member = _corpus_repo(tmp_path / "corpus", "alpha")
    calls: list[str] = []
    monkeypatch.setattr(node_gate, "run_repo", _slow_run(calls))
    answers: list[dict[str, str]] = []
    errors: list[BaseException] = []

    def ask() -> None:
        try:
            answers.append(
                baseline_outcomes_node(
                    tmp_path / "corpus", member, tmp_path / "cache", LOCAL_RUNTIME, tmp_path / "npm"
                )
            )
        except BaseException as exc:  # noqa: BLE001 - reported by the assertion below
            errors.append(exc)

    threads = [threading.Thread(target=ask) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    assert errors == []
    assert len(calls) == 1, "the second request waited and read the cache"
    assert answers == [{"alpha::tap::one": "pass"}] * 2
    assert baseline_cache_path(tmp_path / "cache", member).exists()


def test_a_baseline_computed_early_is_reused_not_recomputed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    member = _corpus_repo(tmp_path / "corpus", "alpha")
    calls: list[str] = []
    monkeypatch.setattr(node_gate, "run_repo", _slow_run(calls, hold=0.05))

    def baseline_for(name: str) -> dict[str, str]:
        assert name == "alpha"
        return baseline_outcomes_node(
            tmp_path / "corpus", member, tmp_path / "cache", LOCAL_RUNTIME, tmp_path / "npm"
        )

    prewarm = BaselinePrewarm()
    assert prewarm.submit(["alpha"], baseline_for) == ["alpha"]
    assert prewarm.submit(["alpha"], baseline_for) == [], "asked once per run"
    # The gate asks while or after the worker computes: one computation either way.
    assert baseline_for("alpha") == {"alpha::tap::one": "pass"}
    assert prewarm.wait(10) is True
    assert len(calls) == 1
    assert prewarm.errors == {}


def test_an_unusable_early_baseline_is_remembered_not_raised(tmp_path: Path) -> None:
    memory = BaselineMemory()

    def baseline_for(name: str) -> dict[str, str]:
        memory.remember((name, "0" * 12, "env"), "the install failed")
        raise BaselineUnusable("the install failed")

    prewarm = BaselinePrewarm()
    assert prewarm.submit(["alpha"], baseline_for) == ["alpha"]
    assert prewarm.wait(10) is True
    assert "the install failed" in prewarm.errors["alpha"]
    assert len(memory) == 1, "the gate reads the verdict from the run's memory, as before"


# --- when the worker starts -----------------------------------------------------------------------


def _apply_once(
    polyrepo: Polyrepo,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    gate: Gate,
) -> tuple[Trial, list[tuple[str, str]]]:
    """One `_apply_node_gate` over `alpha` and `beta`; returns the trial and every baseline request
    as `(repository, thread name)`."""
    _register(polyrepo, monkeypatch)
    run_dir = tmp_path / "runs" / "t"
    run_dir.mkdir(parents=True)
    asked: list[tuple[str, str]] = []

    def fake_baseline(root: Path, member: Any, *args: Any, **kwargs: Any) -> dict[str, str]:
        asked.append((member.name, threading.current_thread().name))
        return {}

    def fake_run_node_gate(
        repos: Any, pins: Any, baseline_for: Any, *args: Any, **kwargs: Any
    ) -> GateResult:
        gate.prewarm.wait(10)
        for name in sorted(repos):
            baseline_for(name)
        return _result("alpha")

    monkeypatch.setattr(abx_harness, "baseline_outcomes_node", fake_baseline)
    monkeypatch.setattr(abx_harness, "run_node_gate", fake_run_node_gate)
    trial = Trial(task_id=TASK_ID, arm="x", trial=1, status="ok", layout="multirepo")
    repos = {"alpha": tmp_path / "wt" / "alpha", "beta": tmp_path / "wt" / "beta"}
    abx_harness._apply_node_gate(trial, repos, _task(), gate, run_dir, "x", 1)
    assert "gate_error" not in trial.score.detail, trial.score.detail.get("gate_error")
    return trial, asked


def test_width_one_computes_baselines_inside_the_gate_as_before(
    polyrepo: Polyrepo, tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    trial, asked = _apply_once(polyrepo, tmp_path, monkeypatch, _node_gate(polyrepo))
    assert [name for name, _ in asked] == ["alpha", "beta"]
    assert all(not thread.startswith("aa-baseline") for _, thread in asked)
    assert "prewarmed" not in trial.score.detail["gate"]


def test_a_wider_gate_starts_the_uncached_baselines_in_the_worker(
    polyrepo: Polyrepo,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wide: None,
) -> None:
    gate = _node_gate(polyrepo)
    cached = baseline_cache_path(tmp_path / "runs" / "_baselines", gate.pins["beta"])
    cached.parent.mkdir(parents=True)
    cached.write_text("{}", encoding="utf-8")
    trial, asked = _apply_once(polyrepo, tmp_path, monkeypatch, gate)
    early = [name for name, thread in asked if thread.startswith("aa-baseline")]
    assert early == ["alpha"], "beta's baseline is cached, so nothing is started for it"
    assert trial.score.detail["gate"]["prewarmed"] == ["alpha"]


def test_the_in_process_runtime_never_starts_the_worker(
    polyrepo: Polyrepo,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wide: None,
) -> None:
    gate = _node_gate(polyrepo, runtime=LOCAL_RUNTIME)
    trial, asked = _apply_once(polyrepo, tmp_path, monkeypatch, gate)
    assert all(not thread.startswith("aa-baseline") for _, thread in asked)
    assert "prewarmed" not in trial.score.detail["gate"]


# --- the record -----------------------------------------------------------------------------------


def test_the_gate_activity_event_carries_the_wait_and_the_width(tmp_path: Path) -> None:
    trial = Trial(task_id=TASK_ID, arm="x", trial=1, status="ok", layout="multirepo")
    trial.score.gate_summary = "1 repositories; 2 tests; 0 failing; 0 regressions"
    trial.score.detail["gate"] = {"ran": True, "wait_s": 125.5, "width": 2}
    abx_benchmark._record_trial_activity(
        tmp_path,
        "x",
        trial,
        started="2026-11-10T10:00:00.000000+00:00",
        returned="2026-11-10T10:30:00.000000+00:00",
        gate=Gate(enabled=True),
    )
    events = [
        json.loads(line)
        for line in (tmp_path / "harness-activity.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    end = next(e for e in events if e["step"] == "gate.x" and e["phase"] == "end")
    assert end["data"]["wait_s"] == "125.5" and end["data"]["width"] == "2"

    older = Trial(task_id=TASK_ID, arm="a", trial=1, status="ok", layout="multirepo")
    abx_benchmark._record_trial_activity(
        tmp_path,
        "a",
        older,
        started="2026-11-10T10:00:00.000000+00:00",
        returned="2026-11-10T10:30:00.000000+00:00",
        gate=Gate(enabled=True),
    )
    events = [
        json.loads(line)
        for line in (tmp_path / "harness-activity.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    end = next(e for e in events if e["step"] == "gate.a" and e["phase"] == "end")
    assert "wait_s" not in end["data"], "a gate that never ran has no slot to report"


def test_flow_facts_carries_the_wait_and_the_width() -> None:
    facts = flow_facts._gate_facts({"ran": True, "wait_s": 12.5, "width": 2, "by_service": {}})
    assert facts is not None and (facts["wait_s"], facts["width"]) == (12.5, 2)
    older = flow_facts._gate_facts({"ran": True, "by_service": {}})
    assert older is not None and older["wait_s"] is None and older["width"] is None
