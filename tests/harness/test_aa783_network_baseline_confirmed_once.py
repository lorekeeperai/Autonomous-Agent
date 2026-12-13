"""A network-classed baseline its recomputation confirmed is not asked again.

A baseline that is the failing exit pseudo-test alone, with closing lines classed ``network``,
is computed again by the gate that meets it. When the untouched code really fails that way - its
closing lines only look like a network failure - the recomputation gives the same record, classed
``network`` again. The recomputation writes ``recompute_confirmed`` on the sidecar, and a
confirmed record is read as it is by every later gate and run. A recomputation that reads
something else is kept.

Hermetic.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autonomous_agent.harness import node_gate
from autonomous_agent.harness.maven import LOCAL_RUNTIME
from autonomous_agent.harness.node_gate import (
    BASELINE_READER,
    RECOMPUTE_CONFIRMED_KEY,
    RECOMPUTE_NETWORK,
    BaselineMemory,
    RepoRun,
    baseline_cache_path,
    baseline_install_path,
    baseline_output_tail,
    baseline_recomputable,
    recompute_baseline_node,
)
from tests.harness.gate_rows_support import canned, exit_id, tap
from tests.harness.test_node_gate_gate import _corpus_repo

#: Real failures of the untouched code whose closing lines match a network pattern.
LOOKS_OFFLINE = "Error: connect ECONNREFUSED 127.0.0.1:5432\n    at setup (test/setup.js:3:1)\n"
BROKEN = "SyntaxError: Unexpected token in setup.js\n"
REPORT = tap("ok one", "ok two")
RICH = {"alpha::tap::one": "pass", "alpha::tap::two": "pass"}


def _cached(tmp_path: Path, **sidecar: Any) -> tuple[Any, Path]:
    member = _corpus_repo(tmp_path / "corpus", "alpha")
    cache = tmp_path / "cache"
    cache.mkdir()
    baseline_cache_path(cache, member).write_text(
        json.dumps({exit_id("alpha"): "fail"}), encoding="utf-8"
    )
    baseline_install_path(cache, member).write_text(
        json.dumps(
            {
                "install": "ci",
                "source": "exit_code",
                "exit_code": 1,
                "reader": BASELINE_READER,
                "output_tail": LOOKS_OFFLINE,
                "failure_class": "network",
                **sidecar,
            }
        ),
        encoding="utf-8",
    )
    return member, cache


def _sidecar(cache: Path, member: Any) -> dict[str, Any]:
    return dict(json.loads(baseline_install_path(cache, member).read_text(encoding="utf-8")))


def _gates(
    tmp_path: Path, member: Any, cache: Path, at_the_pin: RepoRun, row: RepoRun, runs: int
) -> tuple[list[dict[str, Any]], int]:
    """Two gates per run over one clone, ``runs`` runs (a new memory each); the rows and how many
    baseline runs were made."""
    clone = tmp_path / "arm" / "alpha"
    clone.mkdir(parents=True)
    (clone / "package.json").write_text(
        json.dumps({"name": "@tiny/alpha", "scripts": {"test": "tape test/*.js"}}),
        encoding="utf-8",
    )
    pin_runs: list[Path] = []

    def fake_run(repo_dir: Path, *args: Any, **kwargs: Any) -> RepoRun:
        if "node-baseline-wt-" not in repo_dir.name:
            return row
        pin_runs.append(repo_dir)
        return at_the_pin

    common = (tmp_path / "corpus", member, cache, LOCAL_RUNTIME, tmp_path / "npm")

    def gate(memory: BaselineMemory, out: Path) -> dict[str, Any]:
        return node_gate.run_node_gate(
            {"alpha": clone},
            {"alpha": member},
            lambda name: node_gate.baseline_outcomes_node(*common, memory=memory),
            out,
            LOCAL_RUNTIME,
            tmp_path / "npm",
            baseline_recompute=lambda name, why: recompute_baseline_node(
                *common, why=why, memory=memory
            ),
            baseline_tail_for=lambda name: baseline_output_tail(cache, member),
        ).by_service["alpha"]

    rows: list[dict[str, Any]] = []
    real_run = node_gate.run_repo
    node_gate.run_repo = fake_run  # type: ignore[assignment]
    try:
        for run in range(runs):
            memory = BaselineMemory()
            rows += [gate(memory, tmp_path / f"gate-{run}-{n}") for n in range(2)]
    finally:
        node_gate.run_repo = real_run
    return rows, len(pin_runs)


def test_a_confirmed_network_baseline_is_recomputed_by_the_first_gate_only(
    tmp_path: Path,
) -> None:
    """The main behaviour, with ``tmp_path`` alone: two runs of two gates each over a
    baseline whose real failure looks like a network one - one baseline run in all."""
    member, cache = _cached(tmp_path)
    rows, pin_runs = _gates(
        tmp_path, member, cache, canned(LOOKS_OFFLINE, 1), canned(tap("ok one", "not ok two"), 1), 2
    )
    assert pin_runs == 1, "the first gate of the first run asked, nobody after it"
    assert rows[0]["baseline_recomputed"] == RECOMPUTE_NETWORK
    assert all("baseline_recomputed" not in row for row in rows[1:])
    assert all(row.get("baseline_exit_only") is True for row in rows)
    assert _sidecar(cache, member)[RECOMPUTE_CONFIRMED_KEY] == RECOMPUTE_NETWORK
    assert not baseline_recomputable(cache, member, RECOMPUTE_NETWORK)


def test_a_changed_result_is_kept(tmp_path: Path) -> None:
    member, cache = _cached(tmp_path)
    rows, pin_runs = _gates(
        tmp_path, member, cache, canned(REPORT, 0), canned(tap("ok one", "not ok two"), 1), 1
    )
    assert pin_runs == 1
    assert rows[0]["baseline_recomputed"] == RECOMPUTE_NETWORK
    assert [row["regressions"] for row in rows] == [["alpha::tap::two"]] * 2
    assert json.loads(baseline_cache_path(cache, member).read_text(encoding="utf-8")) == RICH
    assert RECOMPUTE_CONFIRMED_KEY not in _sidecar(cache, member)


def test_a_result_of_another_class_is_kept_and_not_called_confirmed(tmp_path: Path) -> None:
    member, cache = _cached(tmp_path)
    _rows, pin_runs = _gates(
        tmp_path, member, cache, canned(BROKEN, 1), canned(tap("ok one", "not ok two"), 1), 1
    )
    assert pin_runs == 1
    sidecar = _sidecar(cache, member)
    assert sidecar["failure_class"] == "compile" and RECOMPUTE_CONFIRMED_KEY not in sidecar


def test_a_first_time_baseline_is_not_confirmed_by_itself(tmp_path: Path) -> None:
    """Only a recomputation confirms: the first computation's network class is still asked once."""
    member = _corpus_repo(tmp_path / "corpus", "alpha")
    cache = tmp_path / "cache"
    real_run = node_gate.run_repo
    node_gate.run_repo = lambda *a, **k: canned(LOOKS_OFFLINE, 1)  # type: ignore[assignment]
    try:
        node_gate.baseline_outcomes_node(
            tmp_path / "corpus", member, cache, LOCAL_RUNTIME, tmp_path / "npm"
        )
    finally:
        node_gate.run_repo = real_run
    assert RECOMPUTE_CONFIRMED_KEY not in _sidecar(cache, member)
    assert baseline_recomputable(cache, member, RECOMPUTE_NETWORK)


def test_a_sidecar_confirmed_for_something_else_still_asks(tmp_path: Path) -> None:
    member, cache = _cached(tmp_path, **{RECOMPUTE_CONFIRMED_KEY: True})
    assert baseline_recomputable(cache, member, RECOMPUTE_NETWORK)
