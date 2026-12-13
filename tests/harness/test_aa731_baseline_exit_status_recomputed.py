"""A baseline cached without its exit status is recomputed for an ``exit_nonzero`` row, so
``baseline_exit_nonzero`` is known.

A row whose run exits non-zero with every test passing asks whether the untouched code does the
same; the answer is the ``exit_code`` of the baseline's sidecar. Such a row asks again for a
baseline whose sidecar lacks the key (``exit-status``): it is computed again once and then stores
the status; one that stores it is read.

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
    RECOMPUTE_EXIT_ONLY,
    RECOMPUTE_EXIT_STATUS,
    RepoRun,
    baseline_cache_path,
    baseline_install_path,
    fill_baseline_exit,
    recompute_baseline_node,
)
from tests.harness.gate_rows_support import canned, tap
from tests.harness.test_node_gate_gate import _corpus_repo

KEPT = {"alpha::tap::one": "pass"}


def _gate_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run: RepoRun, asked: list[tuple[str, str]]
) -> dict[str, Any]:
    clone = tmp_path / "arm" / "alpha"
    clone.mkdir(parents=True)
    (clone / "package.json").write_text(
        json.dumps({"name": "@tiny/alpha", "scripts": {"test": "tape test/*.js"}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(node_gate, "run_repo", lambda *a, **k: run)

    def recompute(name: str, why: str) -> dict[str, str] | None:
        asked.append((name, why))
        return dict(KEPT)

    pins: dict[str, Any] = {"alpha": object()}
    g = node_gate.run_node_gate(
        {"alpha": clone},
        pins,
        lambda name: dict(KEPT),
        tmp_path / "gate",
        LOCAL_RUNTIME,
        tmp_path / "npm",
        baseline_recompute=recompute,
    )
    row: dict[str, Any] = g.by_service["alpha"]
    return row


def test_a_green_run_that_exits_non_zero_asks_for_the_baselines_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[tuple[str, str]] = []
    row = _gate_row(tmp_path, monkeypatch, canned(tap("ok one"), exit_code=1), asked)
    assert row["exit_nonzero"] is True
    assert asked == [("alpha", RECOMPUTE_EXIT_STATUS)]
    assert row["baseline_recomputed"] == RECOMPUTE_EXIT_STATUS


@pytest.mark.parametrize(
    "run",
    [canned(tap("ok one")), canned(tap("not ok one"), exit_code=1)],
    ids=["exit 0", "a failing test"],
)
def test_every_other_row_does_not_ask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run: RepoRun
) -> None:
    asked: list[tuple[str, str]] = []
    row = _gate_row(tmp_path, monkeypatch, run, asked)
    assert asked == [] and "baseline_recomputed" not in row


# --- the cache ------------------------------------------------------------------------------------


def _cached(tmp_path: Path, sidecar: dict[str, Any] | None) -> tuple[Any, Path]:
    member = _corpus_repo(tmp_path / "corpus", "alpha")
    cache = tmp_path / "cache"
    cache.mkdir()
    baseline_cache_path(cache, member).write_text(json.dumps(KEPT), encoding="utf-8")
    if sidecar is not None:
        baseline_install_path(cache, member).write_text(json.dumps(sidecar), encoding="utf-8")
    return member, cache


def _fake_run(exit_code: int, calls: list[int]) -> Any:
    def fake(
        repo_dir: Path, plan: Any, runtime: str, npm_cache: Path, timeout_s: int = 0
    ) -> RepoRun:
        calls.append(1)
        return RepoRun(
            exit_code=exit_code,
            stdout=tap("ok one"),
            elapsed_s=0.1,
            installed=True,
            timed_out=False,
        )

    return fake


@pytest.mark.parametrize(
    ("sidecar", "exit_code", "expected"),
    [
        ({"install": "ci", "source": "tap"}, 1, True),
        ({"install": "ci", "source": "tap"}, 0, False),
        (None, 1, True),
    ],
    ids=["exits non-zero too", "exits 0", "no sidecar"],
)
def test_a_baseline_without_a_stored_status_is_recomputed_once_and_the_row_knows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sidecar: dict[str, Any] | None,
    exit_code: int,
    expected: bool,
) -> None:
    member, cache = _cached(tmp_path, sidecar)
    calls: list[int] = []
    monkeypatch.setattr(node_gate, "run_repo", _fake_run(exit_code, calls))
    args = (tmp_path / "corpus", member, cache, LOCAL_RUNTIME, tmp_path / "npm")
    found = recompute_baseline_node(*args, why=RECOMPUTE_EXIT_STATUS)
    assert found == KEPT and calls == [1]
    rows: dict[str, Any] = {"alpha": {"exit_nonzero": True, "baseline_exit_nonzero": None}}
    fill_baseline_exit(rows, cache, {"alpha": member})
    assert rows["alpha"]["baseline_exit_nonzero"] is expected
    again = recompute_baseline_node(*args, why=RECOMPUTE_EXIT_STATUS)
    assert again is None and calls == [1], "the status is stored now"


@pytest.mark.parametrize("stored", [0, 1, None], ids=["exit 0", "exit 1", "ran nothing"])
def test_a_baseline_that_stores_the_status_is_not_recomputed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stored: int | None
) -> None:
    member, cache = _cached(tmp_path, {"install": "ci", "source": "tap", "exit_code": stored})
    calls: list[int] = []
    monkeypatch.setattr(node_gate, "run_repo", _fake_run(1, calls))
    args = (tmp_path / "corpus", member, cache, LOCAL_RUNTIME, tmp_path / "npm")
    assert recompute_baseline_node(*args, why=RECOMPUTE_EXIT_STATUS) is None
    assert recompute_baseline_node(*args, why=RECOMPUTE_EXIT_ONLY) is None, "it holds a test"
    assert calls == []
