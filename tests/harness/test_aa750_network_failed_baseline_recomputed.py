"""A baseline whose run failed on the network is asked for again.

A baseline run that could not reach the network leaves the exit pseudo-test alone. The sidecar
stores the failure's class, and a record classed ``network`` is computed again by the gate that
meets it - once (a recomputation that reads the same thing confirms the record), and not while the
row's own run cannot reach the network either. Any other class is kept.

Hermetic.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import node_gate
from autonomous_agent.harness.maven import LOCAL_RUNTIME
from autonomous_agent.harness.node_gate import (
    BASELINE_READER,
    RECOMPUTE_EXIT_ONLY,
    RECOMPUTE_NETWORK,
    RepoRun,
    baseline_cache_path,
    baseline_failure_class,
    baseline_install_path,
    baseline_output_tail,
    baseline_recomputable,
    recompute_baseline_node,
)
from tests.harness.gate_rows_support import canned, exit_id, tap
from tests.harness.test_node_gate_gate import _corpus_repo

OFFLINE = "npm error request failed, reason: getaddrinfo ENOTFOUND registry.invalid\n"
BROKEN = "SyntaxError: Unexpected token in setup.js\n"
REPORT = tap("ok one", "ok two")
RICH = {"alpha::tap::one": "pass", "alpha::tap::two": "pass"}


def _cached(tmp_path: Path, tail: str, **sidecar: Any) -> tuple[Any, Path]:
    """An exit-only failing baseline the current reader wrote, with the closing lines of its run."""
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
                "output_tail": tail,
                **sidecar,
            }
        ),
        encoding="utf-8",
    )
    return member, cache


def _clone(tmp_path: Path) -> Path:
    clone = tmp_path / "arm" / "alpha"
    clone.mkdir(parents=True)
    (clone / "package.json").write_text(
        json.dumps({"name": "@tiny/alpha", "scripts": {"test": "tape test/*.js"}}),
        encoding="utf-8",
    )
    return clone


def _gates(
    tmp_path: Path, member: Any, cache: Path, at_the_pin: list[RepoRun], row: RepoRun, count: int
) -> tuple[list[dict[str, Any]], int]:
    """``count`` gates in a row over one clone; the baseline's runs are answered in order by
    ``at_the_pin`` (the last one again when they run out). The rows and the baseline runs."""
    clone = _clone(tmp_path)
    pin_runs: list[Path] = []

    def fake_run(repo_dir: Path, *args: Any, **kwargs: Any) -> RepoRun:
        if "node-baseline-wt-" not in repo_dir.name:
            return row
        pin_runs.append(repo_dir)
        return at_the_pin[min(len(pin_runs), len(at_the_pin)) - 1]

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
        rows = [
            node_gate.run_node_gate(
                {"alpha": clone},
                {"alpha": member},
                baseline_for,
                tmp_path / f"gate-{n}",
                LOCAL_RUNTIME,
                tmp_path / "npm",
                baseline_recompute=recompute,
                baseline_tail_for=lambda name: baseline_output_tail(cache, member),
            ).by_service["alpha"]
            for n in range(count)
        ]
    finally:
        node_gate.run_repo = real_run
    return rows, len(pin_runs)


def test_network_failed_baseline_is_recomputed_once_and_read(
    tmp_path: Path,
) -> None:
    """The main behaviour, with ``tmp_path`` alone: the first gate recomputes and reads
    the report, the later gates trust it. A recomputation that fails the same way confirms the
    record."""
    member, cache = _cached(tmp_path, OFFLINE)
    rows, pin_runs = _gates(
        tmp_path,
        member,
        cache,
        [canned(REPORT, 0)],
        canned(tap("ok one", "not ok two"), 1),
        3,
    )
    first, second, third = rows
    assert pin_runs == 1, "the gate that met the network-failed record asked, no more"
    assert first["baseline_recomputed"] == RECOMPUTE_NETWORK
    assert first["regressions"] == ["alpha::tap::two"] and "vanished" not in first
    assert "baseline_recomputed" not in second and second["regressions"] == ["alpha::tap::two"]
    assert "baseline_recomputed" not in third and third["regressions"] == ["alpha::tap::two"]
    assert json.loads(baseline_cache_path(cache, member).read_text(encoding="utf-8")) == RICH


def test_the_failure_class_is_stored_beside_the_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    member, cache = _cached(tmp_path, OFFLINE)
    monkeypatch.setattr(node_gate, "run_repo", lambda *a, **k: canned(OFFLINE, 1))
    args = (tmp_path / "corpus", member, cache, LOCAL_RUNTIME, tmp_path / "npm")
    assert recompute_baseline_node(*args, why=RECOMPUTE_NETWORK) == {exit_id("alpha"): "fail"}
    sidecar = json.loads(baseline_install_path(cache, member).read_text(encoding="utf-8"))
    assert sidecar["failure_class"] == "network"
    assert baseline_failure_class(cache, member) == "network"
    # The same result confirmed the record; a record not yet confirmed is asked again.
    assert recompute_baseline_node(*args, why=RECOMPUTE_NETWORK) is None
    del sidecar["recompute_confirmed"]
    baseline_install_path(cache, member).write_text(json.dumps(sidecar), encoding="utf-8")
    monkeypatch.setattr(node_gate, "run_repo", lambda *a, **k: canned(BROKEN, 1))
    assert recompute_baseline_node(*args, why=RECOMPUTE_NETWORK) == {exit_id("alpha"): "fail"}
    sidecar = json.loads(baseline_install_path(cache, member).read_text(encoding="utf-8"))
    assert sidecar["failure_class"] == "compile"
    assert recompute_baseline_node(*args, why=RECOMPUTE_NETWORK) is None, "another class is kept"


def test_a_record_written_before_the_class_is_read_by_its_tail(tmp_path: Path) -> None:
    member, cache = _cached(tmp_path, OFFLINE)
    assert baseline_failure_class(cache, member) == "network"
    assert baseline_recomputable(cache, member, RECOMPUTE_NETWORK)
    # The current reader wrote it: the exit-only reason alone does not ask again.
    assert not baseline_recomputable(cache, member, RECOMPUTE_EXIT_ONLY)


def test_another_failure_class_is_kept(tmp_path: Path) -> None:
    member, cache = _cached(tmp_path, BROKEN)
    assert not baseline_recomputable(cache, member, RECOMPUTE_NETWORK)
    rows, pin_runs = _gates(
        tmp_path, member, cache, [canned(REPORT, 0)], canned(tap("ok one", "not ok two"), 1), 2
    )
    assert pin_runs == 0
    assert all("baseline_recomputed" not in row for row in rows)


def test_a_passing_exit_only_record_is_kept(tmp_path: Path) -> None:
    member, cache = _cached(tmp_path, OFFLINE)
    baseline_cache_path(cache, member).write_text(
        json.dumps({exit_id("alpha"): "pass"}), encoding="utf-8"
    )
    assert not baseline_recomputable(cache, member, RECOMPUTE_NETWORK)


def test_a_row_that_cannot_reach_the_network_either_does_not_ask(tmp_path: Path) -> None:
    """Network down on both sides: no baseline run is spent; the row reads `not gated`."""
    member, cache = _cached(tmp_path, OFFLINE)
    rows, pin_runs = _gates(tmp_path, member, cache, [canned(REPORT, 0)], canned(OFFLINE, 1), 1)
    assert pin_runs == 0
    assert rows[0]["built"] == node_gate.BUILT_NOT_GATED
    assert rows[0]["baseline_failure_class"] == "network"
