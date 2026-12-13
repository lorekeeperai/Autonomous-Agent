"""``--early-baselines`` runs the baseline worker at gate width 1.

Without the flag early baselines start only with a gate phase wider than 1, because a baseline
beside a running gate is a second install on the shared package cache. ``--early-baselines``
(default off; AgentCore ``harness.early_baselines``) starts the worker at width 1 too and gives
every early computation its own package-cache directory under the run directory - the npm cache,
and with it yarn's cache and ``COREPACK_HOME``, which both runners keep inside it - removed when
the computation ends, so the worker never shares a cache with a running gate. A runtime that is not
a container runtime is refused before spend: in-process the two runs would share one network
namespace, and a baseline that lost a port to a gate would be cached red.

Hermetic: no docker, no npm; git on tiny repositories.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import abx_harness
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness import corpus as corpus_module
from autonomous_agent.harness.abx_harness import (
    EARLY_BASELINES_DIR,
    GATE_LOCK,
    Gate,
    Trial,
    early_baselines_refusal,
)
from autonomous_agent.harness.arm_run import build_parser
from autonomous_agent.harness.corpus import CORPUS_CACHE_ENV
from autonomous_agent.harness.maven import LOCAL_RUNTIME, GateResult
from tests.harness.node_gate_polyrepo_support import (  # noqa: F401 - `polyrepo` is a fixture
    CORPUS_NAME,
    TASK_ID,
    Polyrepo,
    _task,
    polyrepo,
)
from tests.harness.preflight_fakes import stub_pre_spend_probes

ROOT = Path(__file__).resolve().parents[2]


class _Stop(Exception):
    """Raised by a re-faked step that must not be reached."""


def _stop(*args: object, **kwargs: object) -> None:
    raise _Stop


def _benchmark_argv(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "--corpus",
        CORPUS_NAME,
        "--tasks",
        TASK_ID,
        "--arm",
        "a",
        "--run-id",
        "t",
        "--report",
        str(tmp_path / "r.md"),
        *extra,
    ]


def _prepare_benchmark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, polyrepo: Polyrepo  # noqa: F811
) -> None:
    """The fixture corpus in the registry, its task in `TASKS`, the cache, every pre-spend seam
    faked (the runtime answers `docker`), no other MCP server, `ensure_corpus` a stop (the corpus is
    present), and the two Maven-only steps a stop: a Node corpus never computes a Maven baseline nor
    sweeps a `.m2`."""
    monkeypatch.setenv(CORPUS_CACHE_ENV, str(polyrepo.cache))
    monkeypatch.setitem(corpus_module.REGISTRY, CORPUS_NAME, polyrepo.corpus)
    monkeypatch.setitem(abx_benchmark.TASKS, TASK_ID, _task())
    monkeypatch.setattr(abx_benchmark, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(abx_benchmark, "other_mcp_servers", lambda project=None: {})
    monkeypatch.delenv("AA_ARM_CACHE_BASELINE", raising=False)
    stub_pre_spend_probes(monkeypatch)
    monkeypatch.setattr(abx_benchmark, "ensure_corpus", _stop)
    monkeypatch.setattr(abx_benchmark, "baseline_outcomes", _stop)
    monkeypatch.setattr(abx_benchmark, "sweep_gate_residue", _stop)


# --- the option -----------------------------------------------------------------------------------


def test_the_option_is_off_by_default_and_in_the_overrides_schema() -> None:
    parser = build_parser()
    assert parser.parse_args([]).early_baselines is False
    assert parser.parse_args(["--early-baselines"]).early_baselines is True
    schema = json.loads(
        (ROOT / "extensions" / "agentcore" / "overrides.schema.json").read_text(encoding="utf-8")
    )
    assert schema["properties"]["harness"]["properties"]["early_baselines"]["default"] is False
    assert Gate(enabled=True).early_baselines is False


def test_only_a_container_runtime_is_accepted() -> None:
    assert early_baselines_refusal("docker") is None
    assert early_baselines_refusal("/usr/bin/podman") is None
    for runtime in (LOCAL_RUNTIME, None, ""):
        refusal = early_baselines_refusal(runtime)
        assert refusal is not None and "container runtime" in refusal
    assert "port" in str(early_baselines_refusal(LOCAL_RUNTIME))


# --- the worker -----------------------------------------------------------------------------------


def _node_gate(polyrepo: Polyrepo, *, early: bool, runtime: str = "docker") -> Gate:  # noqa: F811
    return Gate(
        enabled=True,
        runtime=runtime,
        toolchain="node",
        npm=polyrepo.cache / ".npm",
        pins={p.name: p for p in polyrepo.corpus.members},
        timeout_s=60,
        early_baselines=early,
    )


def _apply_once(
    polyrepo: Polyrepo,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    gate: Gate,
) -> tuple[Trial, list[tuple[str, str, Path, bool]], Path]:
    """One `_apply_node_gate` over `alpha` and `beta`; returns the trial, every baseline request
    as `(repository, thread name, npm cache, whether that cache existed)` and the run directory."""
    monkeypatch.setenv(CORPUS_CACHE_ENV, str(polyrepo.cache))
    monkeypatch.setitem(corpus_module.REGISTRY, CORPUS_NAME, polyrepo.corpus)
    run_dir = tmp_path / "runs" / "t"
    run_dir.mkdir(parents=True)
    asked: list[tuple[str, str, Path, bool]] = []

    def fake_baseline(
        root: Path, member: Any, cache_dir: Path, runtime: str, npm_cache: Path, *a: Any, **k: Any
    ) -> dict[str, str]:
        npm_cache.mkdir(parents=True, exist_ok=True)
        (npm_cache / "_cacache").mkdir(exist_ok=True)
        asked.append((member.name, threading.current_thread().name, npm_cache, True))
        return {}

    def fake_run_node_gate(
        repos: Any, pins: Any, baseline_for: Any, *args: Any, **kwargs: Any
    ) -> GateResult:
        gate.prewarm.wait(10)
        for name in sorted(repos):
            baseline_for(name)
        return GateResult(ran=True, compiled=True, summary="2 repositories")

    monkeypatch.setattr(abx_harness, "baseline_outcomes_node", fake_baseline)
    monkeypatch.setattr(abx_harness, "run_node_gate", fake_run_node_gate)
    trial = Trial(task_id=TASK_ID, arm="x", trial=1, status="ok", layout="multirepo")
    repos = {"alpha": tmp_path / "wt" / "alpha", "beta": tmp_path / "wt" / "beta"}
    abx_harness._apply_node_gate(trial, repos, _task(), gate, run_dir, "x", 1)
    assert "gate_error" not in trial.score.detail, trial.score.detail.get("gate_error")
    return trial, asked, run_dir


def _early(asked: list[tuple[str, str, Path, bool]]) -> list[tuple[str, Path]]:
    return [(name, cache) for name, thread, cache, _ in asked if thread.startswith("aa-baseline")]


def test_width_one_with_the_option_starts_the_worker_on_its_own_cache(
    polyrepo: Polyrepo, tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    assert GATE_LOCK.width == 1
    gate = _node_gate(polyrepo, early=True)
    trial, asked, run_dir = _apply_once(polyrepo, tmp_path, monkeypatch, gate)
    early = _early(asked)
    assert [name for name, _ in early] == ["alpha", "beta"]
    for name, cache in early:
        assert cache == run_dir / EARLY_BASELINES_DIR / name, "one cache per early computation"
        assert cache != gate.npm and gate.npm not in cache.parents
    assert trial.score.detail["gate"]["prewarmed"] == ["alpha", "beta"]
    # The gate's own requests still name the shared cache.
    inside = [cache for _, thread, cache, _ in asked if not thread.startswith("aa-baseline")]
    assert inside == [gate.npm, gate.npm]
    # Discarded: nothing of the early caches is left in the run directory.
    assert not (run_dir / EARLY_BASELINES_DIR).exists()


def test_width_one_without_the_option_is_unchanged(
    polyrepo: Polyrepo, tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    trial, asked, _ = _apply_once(
        polyrepo, tmp_path, monkeypatch, _node_gate(polyrepo, early=False)
    )
    assert _early(asked) == [] and "prewarmed" not in trial.score.detail["gate"]


def test_a_wider_gate_keeps_the_shared_cache_with_or_without_the_option(
    polyrepo: Polyrepo, tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    GATE_LOCK.resize(2)
    try:
        gate = _node_gate(polyrepo, early=True)
        _, asked, run_dir = _apply_once(polyrepo, tmp_path, monkeypatch, gate)
    finally:
        GATE_LOCK.resize(1)
    early = _early(asked)
    assert [name for name, _ in early] == ["alpha", "beta"]
    assert all(cache == gate.npm for _, cache in early), "the width-above-1 path is unchanged"
    assert not (run_dir / EARLY_BASELINES_DIR).exists()


def test_the_in_process_runtime_never_starts_the_worker_even_with_the_option(
    polyrepo: Polyrepo, tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    gate = _node_gate(polyrepo, early=True, runtime=LOCAL_RUNTIME)
    trial, asked, _ = _apply_once(polyrepo, tmp_path, monkeypatch, gate)
    assert _early(asked) == [] and "prewarmed" not in trial.score.detail["gate"]


# --- pre-spend ------------------------------------------------------------------------------------


def test_the_option_is_refused_before_spend_without_a_container_runtime(
    polyrepo: Polyrepo,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _prepare_benchmark(tmp_path, monkeypatch, polyrepo)
    stub_pre_spend_probes(monkeypatch, runtime=LOCAL_RUNTIME)
    code = abx_benchmark.main(_benchmark_argv(tmp_path, "--dry-run", "--early-baselines"))
    assert code == 2
    assert "early baselines: REFUSED" in capsys.readouterr().err


def test_the_option_is_accepted_and_recorded_under_a_container_runtime(
    polyrepo: Polyrepo,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _prepare_benchmark(tmp_path, monkeypatch, polyrepo)
    stub_pre_spend_probes(monkeypatch)  # the runtime answers `docker`
    code = abx_benchmark.main(_benchmark_argv(tmp_path, "--dry-run", "--early-baselines"))
    assert code == 4, "the dry run's own exit"
    assert "early baselines: on" in capsys.readouterr().err
    meta = json.loads(
        (tmp_path / "runs" / "t" / abx_benchmark.RUN_META_NAME).read_text(encoding="utf-8")
    )
    assert meta["gate_early_baselines"] is True
