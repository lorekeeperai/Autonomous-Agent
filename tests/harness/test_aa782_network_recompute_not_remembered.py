"""A network recomputation that fails on the network is asked again.

A baseline classed ``network`` is computed again by the gate that meets it. When that
recomputation cannot even install - the network is still down - the verdict does not go into the
run's memory of unusable baselines: the next gate asks again. A recomputation that fails for any
other reason (another failure class, a timeout) is remembered.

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
    BaselineMemory,
    BaselineUnusable,
    RepoRun,
    baseline_cache_path,
    baseline_install_path,
    recompute_baseline_node,
)
from tests.harness.gate_rows_support import canned, exit_id, tap
from tests.harness.test_node_gate_gate import _corpus_repo

OFFLINE = "npm error request failed, reason: getaddrinfo ENOTFOUND registry.invalid\n"
BROKEN = "SyntaxError: Unexpected token in setup.js\n"
REPORT = tap("ok one", "ok two")
RICH = {"alpha::tap::one": "pass", "alpha::tap::two": "pass"}


def _cached(tmp_path: Path, reader: int = BASELINE_READER) -> tuple[Any, Path]:
    """An exit-only failing baseline whose run's closing lines are classed ``network``."""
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
                "reader": reader,
                "output_tail": OFFLINE,
                "failure_class": "network",
            }
        ),
        encoding="utf-8",
    )
    return member, cache


def _ask(
    tmp_path: Path,
    member: Any,
    cache: Path,
    memory: BaselineMemory,
    runs: list[RepoRun],
    why: str = RECOMPUTE_NETWORK,
) -> tuple[list[Any], int]:
    """One recomputation request per run of ``runs`` - what one gate after another asks - over one
    memory. What each returned (the outcomes, or the first line of what it raised) and how many
    baseline runs were made."""
    made: list[Path] = []

    def fake_run(repo_dir: Path, *args: Any, **kwargs: Any) -> RepoRun:
        made.append(repo_dir)
        return runs[len(made) - 1]

    answers: list[Any] = []
    real_run = node_gate.run_repo
    node_gate.run_repo = fake_run  # type: ignore[assignment]
    try:
        for _ in runs:
            try:
                answers.append(
                    recompute_baseline_node(
                        tmp_path / "corpus",
                        member,
                        cache,
                        LOCAL_RUNTIME,
                        tmp_path / "npm",
                        why=why,
                        memory=memory,
                    )
                )
            except BaselineUnusable as exc:
                answers.append(str(exc).split("\n", 1)[0])
            if len(made) >= len(runs):
                break
    finally:
        node_gate.run_repo = real_run
    return answers, len(made)


def test_a_recomputation_that_fails_on_the_network_is_asked_again_by_the_next_gate(
    tmp_path: Path,
) -> None:
    """The main behaviour, with ``tmp_path`` alone: the first gate's recomputation cannot
    install (network down), the second gate asks again and reads the report."""
    member, cache = _cached(tmp_path)
    memory = BaselineMemory()
    answers, made = _ask(
        tmp_path,
        member,
        cache,
        memory,
        [canned(OFFLINE, 1, installed=False), canned(REPORT, 0)],
    )
    assert made == 2, "the second gate ran the baseline again"
    assert "install" in answers[0] and "failed" in answers[0]
    assert answers[1] == RICH
    assert len(memory) == 0, "a network failure of a network recomputation is not a verdict"
    assert json.loads(baseline_cache_path(cache, member).read_text(encoding="utf-8")) == RICH


def test_the_cached_record_stands_while_the_network_is_down(tmp_path: Path) -> None:
    member, cache = _cached(tmp_path)
    before = baseline_install_path(cache, member).read_text(encoding="utf-8")
    _ask(tmp_path, member, cache, BaselineMemory(), [canned(OFFLINE, 1, installed=False)])
    assert json.loads(baseline_cache_path(cache, member).read_text(encoding="utf-8")) == {
        exit_id("alpha"): "fail"
    }
    assert baseline_install_path(cache, member).read_text(encoding="utf-8") == before


def test_a_recomputation_that_fails_for_another_reason_is_remembered(tmp_path: Path) -> None:
    member, cache = _cached(tmp_path)
    memory = BaselineMemory()
    answers, made = _ask(
        tmp_path,
        member,
        cache,
        memory,
        [canned(BROKEN, 1, installed=False), canned(REPORT, 0)],
    )
    assert made == 1, "the second gate did not install again"
    assert len(memory) == 1
    assert answers[1].startswith("remembered from an earlier gate of this run")


def test_a_recomputation_that_times_out_is_remembered(tmp_path: Path) -> None:
    member, cache = _cached(tmp_path)
    memory = BaselineMemory()
    answers, made = _ask(
        tmp_path,
        member,
        cache,
        memory,
        [canned(OFFLINE, None, timed_out=True), canned(REPORT, 0)],
    )
    assert made == 1 and len(memory) == 1
    assert answers[1].startswith("remembered from an earlier gate of this run")


def test_a_recomputation_for_another_reason_is_remembered_whatever_its_class(
    tmp_path: Path,
) -> None:
    """Only the reason that expects a transient failure forgives one."""
    member, cache = _cached(tmp_path, reader=1)
    memory = BaselineMemory()
    answers, made = _ask(
        tmp_path,
        member,
        cache,
        memory,
        [canned(OFFLINE, 1, installed=False), canned(REPORT, 0)],
        why=RECOMPUTE_EXIT_ONLY,
    )
    assert made == 1 and len(memory) == 1
    assert answers[1].startswith("remembered from an earlier gate of this run")


def test_a_first_time_baseline_that_cannot_install_is_remembered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first computation's verdict is the run's, network or not."""
    member = _corpus_repo(tmp_path / "corpus", "alpha")
    memory = BaselineMemory()
    monkeypatch.setattr(node_gate, "run_repo", lambda *a, **k: canned(OFFLINE, 1, installed=False))
    args = (tmp_path / "corpus", member, tmp_path / "cache", LOCAL_RUNTIME, tmp_path / "npm")
    with pytest.raises(BaselineUnusable):
        node_gate.baseline_outcomes_node(*args, memory=memory)
    assert len(memory) == 1
