"""An exit-only cached baseline is recomputed for a row read from a report.

A row measured from a report (a JUnit document on stdout) may meet a cached baseline that is the
exit pseudo-test alone and kept no output, so the "kept tail holds a report" rule cannot fire. The
gate asks for such a baseline again - once: a record computed by the current reader says so in its
sidecar (``reader``) and is trusted - and the row says ``baseline_recomputed``.

Hermetic.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import abx_harness, node_gate
from autonomous_agent.harness import corpus as corpus_module
from autonomous_agent.harness.abx_harness import Gate, Trial
from autonomous_agent.harness.corpus import CORPUS_CACHE_ENV
from autonomous_agent.harness.maven import LOCAL_RUNTIME, GateResult
from autonomous_agent.harness.node_gate import (
    BASELINE_READER,
    RECOMPUTE_EXIT_ONLY,
    RepoRun,
    baseline_cache_path,
    baseline_install_path,
    recompute_baseline_node,
)
from tests.harness.gate_rows_support import canned, exit_id, tap
from tests.harness.node_gate_polyrepo_support import (  # noqa: F401 - `polyrepo` is a fixture
    CORPUS_NAME,
    TASK_ID,
    Polyrepo,
    _task,
    polyrepo,
)
from tests.harness.test_node_gate_gate import _corpus_repo

REPORT = tap("ok one", "ok two")
RICH = {"alpha::tap::one": "pass", "alpha::tap::two": "pass"}


def _gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    run: RepoRun,
    baseline: dict[str, str],
    recomputed: dict[str, str] | None,
    asked: list[tuple[str, str]],
) -> GateResult:
    clone = tmp_path / "arm" / "alpha"
    clone.mkdir(parents=True)
    (clone / "package.json").write_text(
        json.dumps({"name": "@tiny/alpha", "scripts": {"test": "tape test/*.js"}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(node_gate, "run_repo", lambda *a, **k: run)

    def recompute(name: str, why: str) -> dict[str, str] | None:
        asked.append((name, why))
        return recomputed

    pins: dict[str, Any] = {"alpha": object()}
    return node_gate.run_node_gate(
        {"alpha": clone},
        pins,
        lambda name: dict(baseline),
        tmp_path / "gate",
        LOCAL_RUNTIME,
        tmp_path / "npm",
        baseline_recompute=recompute,
    )


def test_a_row_read_from_a_report_has_its_exit_only_baseline_recomputed_and_is_compared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[tuple[str, str]] = []
    run = canned(tap("ok one", "not ok two"), exit_code=1)
    g = _gate(tmp_path, monkeypatch, run, {exit_id("alpha"): "pass"}, RICH, asked)
    row = g.by_service["alpha"]
    assert asked == [("alpha", RECOMPUTE_EXIT_ONLY)], "one recompute"
    assert row["baseline_recomputed"] == RECOMPUTE_EXIT_ONLY
    assert row["regressions"] == ["alpha::tap::two"], "compared with the recomputed baseline"
    assert "vanished" not in row
    assert g.summary.endswith("; 1 baseline recomputed")


def test_an_exit_only_current_row_does_not_ask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[tuple[str, str]] = []
    g = _gate(
        tmp_path, monkeypatch, canned("ran something\n"), {exit_id("alpha"): "pass"}, RICH, asked
    )
    assert asked == []
    assert "baseline_recomputed" not in g.by_service["alpha"]
    assert "baseline recomputed" not in g.summary


def test_a_baseline_with_tests_does_not_ask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[tuple[str, str]] = []
    g = _gate(tmp_path, monkeypatch, canned(REPORT), RICH, RICH, asked)
    assert asked == [] and "baseline_recomputed" not in g.by_service["alpha"]


def test_a_refused_recompute_keeps_the_cached_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[tuple[str, str]] = []
    g = _gate(tmp_path, monkeypatch, canned(REPORT), {exit_id("alpha"): "pass"}, None, asked)
    row = g.by_service["alpha"]
    assert len(asked) == 1 and "baseline_recomputed" not in row
    assert row["vanished_ids"] == [exit_id("alpha")], "as before: the record is today's reader's"


# --- the cache ------------------------------------------------------------------------------------


def _cached_exit_only(tmp_path: Path, sidecar: dict[str, Any] | None) -> tuple[Any, Path]:
    member = _corpus_repo(tmp_path / "corpus", "alpha")
    cache = tmp_path / "cache"
    cache.mkdir()
    baseline_cache_path(cache, member).write_text(
        json.dumps({exit_id("alpha"): "pass"}), encoding="utf-8"
    )
    if sidecar is not None:
        baseline_install_path(cache, member).write_text(json.dumps(sidecar), encoding="utf-8")
    return member, cache


def _fake_run(stdout: str, calls: list[int]) -> Any:
    def fake(
        repo_dir: Path, plan: Any, runtime: str, npm_cache: Path, timeout_s: int = 0
    ) -> RepoRun:
        calls.append(1)
        return RepoRun(exit_code=0, stdout=stdout, elapsed_s=0.1, installed=True, timed_out=False)

    return fake


def test_an_exit_only_cached_baseline_is_recomputed_for_a_row_read_from_a_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    member, cache = _cached_exit_only(tmp_path, {"install": "ci", "source": "exit_code"})
    calls: list[int] = []
    monkeypatch.setattr(node_gate, "run_repo", _fake_run(REPORT, calls))
    found = recompute_baseline_node(
        tmp_path / "corpus",
        member,
        cache,
        LOCAL_RUNTIME,
        tmp_path / "npm",
        why=RECOMPUTE_EXIT_ONLY,
    )
    assert calls == [1] and found == RICH
    assert json.loads(baseline_cache_path(cache, member).read_text(encoding="utf-8")) == RICH
    sidecar = json.loads(baseline_install_path(cache, member).read_text(encoding="utf-8"))
    assert sidecar["reader"] == BASELINE_READER and sidecar["source"] == "tap"
    again = recompute_baseline_node(
        tmp_path / "corpus",
        member,
        cache,
        LOCAL_RUNTIME,
        tmp_path / "npm",
        why=RECOMPUTE_EXIT_ONLY,
    )
    assert again is None and calls == [1], "a baseline with tests is not asked for twice"


def test_exit_only_cached_baseline_is_recomputed_for_a_row_read_from_a_report(
    tmp_path: Path,
) -> None:
    """End to end and without a fixture but ``tmp_path``: the gate
    reads a row from a report, finds the cached baseline exit-only, the cache computes it again,
    and the row is compared with the new record and says so."""
    member, cache = _cached_exit_only(tmp_path, {"install": "ci", "source": "exit_code"})
    clone = tmp_path / "arm" / "alpha"
    clone.mkdir(parents=True)
    (clone / "package.json").write_text(
        json.dumps({"name": "@tiny/alpha", "scripts": {"test": "tape test/*.js"}}),
        encoding="utf-8",
    )
    runs: list[Path] = []

    def fake_run(repo_dir: Path, *args: Any, **kwargs: Any) -> RepoRun:
        runs.append(repo_dir)
        at_the_pin = "node-baseline-wt-" in repo_dir.name
        return canned(REPORT if at_the_pin else tap("ok one", "not ok two"), 0 if at_the_pin else 1)

    def baseline_for(name: str) -> dict[str, str]:
        return node_gate.baseline_outcomes_node(
            tmp_path / "corpus", member, cache, LOCAL_RUNTIME, tmp_path / "npm"
        )

    def recompute(name: str, why: str) -> dict[str, str] | None:
        return recompute_baseline_node(
            tmp_path / "corpus", member, cache, LOCAL_RUNTIME, tmp_path / "npm", why=why
        )

    real_run = node_gate.run_repo
    node_gate.run_repo = fake_run  # type: ignore[assignment]
    try:
        gates = [
            node_gate.run_node_gate(
                {"alpha": clone},
                {"alpha": member},
                baseline_for,
                tmp_path / f"gate-{n}",
                LOCAL_RUNTIME,
                tmp_path / "npm",
                baseline_recompute=recompute,
            )
            for n in (1, 2)
        ]
    finally:
        node_gate.run_repo = real_run
    first, second = (g.by_service["alpha"] for g in gates)
    assert first["baseline_recomputed"] == RECOMPUTE_EXIT_ONLY
    assert first["regressions"] == ["alpha::tap::two"] and "vanished" not in first
    assert gates[0].summary.endswith("; 1 baseline recomputed")
    assert "baseline_recomputed" not in second, "the next gate reads the new record"
    assert second["regressions"] == ["alpha::tap::two"]
    assert sum("node-baseline-wt-" in run.name for run in runs) == 1, "one recompute"
    assert json.loads(baseline_cache_path(cache, member).read_text(encoding="utf-8")) == RICH


def test_a_baseline_that_stays_exit_only_is_recomputed_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    member, cache = _cached_exit_only(tmp_path, None)
    calls: list[int] = []
    monkeypatch.setattr(node_gate, "run_repo", _fake_run("ran something\n", calls))
    args = (tmp_path / "corpus", member, cache, LOCAL_RUNTIME, tmp_path / "npm")
    first = recompute_baseline_node(*args, why=RECOMPUTE_EXIT_ONLY)
    second = recompute_baseline_node(*args, why=RECOMPUTE_EXIT_ONLY)
    assert first == {exit_id("alpha"): "pass"} and second is None
    assert calls == [1], "today's reader read it; the next gate trusts the record"


# --- the harness ----------------------------------------------------------------------------------


def test_the_harness_recomputes_and_records_the_new_baseline(
    polyrepo: Polyrepo, tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    monkeypatch.setenv(CORPUS_CACHE_ENV, str(polyrepo.cache))
    monkeypatch.setitem(corpus_module.REGISTRY, CORPUS_NAME, polyrepo.corpus)
    run_dir = tmp_path / "runs" / "t"
    run_dir.mkdir(parents=True)
    gate = Gate(
        enabled=True,
        runtime="docker",
        toolchain="node",
        npm=polyrepo.cache / ".npm",
        pins={p.name: p for p in polyrepo.corpus.members},
        timeout_s=60,
    )
    name = min(gate.pins)
    seen: dict[str, Any] = {}

    def fake_recompute(root: Path, member: Any, *args: Any, **kwargs: Any) -> dict[str, str]:
        seen["why"] = kwargs["why"]
        kwargs["progress"](
            member.name,
            "baseline_end",
            {"tests": 2, "failing": 0, "source": "tap", "elapsed_s": 3.0},
        )
        return {f"{name}::tap::one": "pass", f"{name}::tap::two": "pass"}

    def fake_run_node_gate(
        repos: Any, pins: Any, baseline_for: Any, *args: Any, **kwargs: Any
    ) -> GateResult:
        baseline_for(name)
        seen["before"] = kwargs["baseline_source_for"](name)
        seen["again"] = kwargs["baseline_recompute"](name, RECOMPUTE_EXIT_ONLY)
        seen["after"] = kwargs["baseline_source_for"](name)
        return GateResult(ran=True, compiled=True, summary="1 repositories")

    monkeypatch.setattr(
        abx_harness, "baseline_outcomes_node", lambda *a, **k: {exit_id(name): "pass"}
    )
    monkeypatch.setattr(abx_harness, "recompute_baseline_node", fake_recompute)
    monkeypatch.setattr(abx_harness, "run_node_gate", fake_run_node_gate)
    trial = Trial(task_id=TASK_ID, arm="x", trial=1, status="ok", layout="multirepo")
    abx_harness._apply_node_gate(
        trial, {name: tmp_path / "wt" / name}, _task(), gate, run_dir, "x", 1
    )
    assert "gate_error" not in trial.score.detail, trial.score.detail.get("gate_error")
    assert seen["why"] == RECOMPUTE_EXIT_ONLY and len(seen["again"]) == 2
    assert (seen["before"], seen["after"]) == ("exit_code", "tap")
    record = trial.score.detail["gate"]["baselines"][name]
    assert record["recomputed"] == RECOMPUTE_EXIT_ONLY
    assert (record["tests"], record["cached"], record["elapsed_s"]) == (2, False, 3.0)
