"""A row classed ``network`` is retried once; ``not gated - network``.

A repository whose tests download something at run time can fail the same way at the baseline and
with the change. A run that fails with closing lines classed ``network`` is run once more in the
same copy and the row is made from the second run (``retried: true``); when it is still
``network`` and the baseline's kept tail is ``network`` too, the row says
``baseline_failure_class: network`` and the summary ends ``; <k> not gated - network``.

Hermetic.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import node_gate
from autonomous_agent.harness.maven import LOCAL_RUNTIME, GateResult
from autonomous_agent.harness.node_gate import BUILT_NOT_GATED, RepoRun
from tests.harness.gate_rows_support import canned, exit_id, tap

OFFLINE = "fetching the test binary\nError: getaddrinfo ENOTFOUND files.example.invalid\n"
BROKEN = "TypeError: ledger is not a function\n"


def _gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    runs: list[RepoRun],
    baseline: dict[str, str],
    baseline_tail: str | None = None,
) -> tuple[GateResult, list[int]]:
    clone = tmp_path / "arm" / "alpha"
    clone.mkdir(parents=True)
    (clone / "package.json").write_text(
        json.dumps({"name": "@tiny/alpha", "scripts": {"test": "tape test/*.js"}}),
        encoding="utf-8",
    )
    calls: list[int] = []

    def fake_run(*args: Any, **kwargs: Any) -> RepoRun:
        calls.append(1)
        return runs[len(calls) - 1]

    monkeypatch.setattr(node_gate, "run_repo", fake_run)
    pins: dict[str, Any] = {"alpha": object()}
    g = node_gate.run_node_gate(
        {"alpha": clone},
        pins,
        lambda name: dict(baseline),
        tmp_path / "gate",
        LOCAL_RUNTIME,
        tmp_path / "npm",
        baseline_tail_for=lambda name: baseline_tail,
    )
    return g, calls


def test_a_network_failure_followed_by_a_success_yields_the_measured_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g, calls = _gate(
        tmp_path,
        monkeypatch,
        [canned(OFFLINE, exit_code=1), canned(tap("ok one", "ok two"))],
        {"alpha::tap::one": "pass", "alpha::tap::two": "pass"},
    )
    row = g.by_service["alpha"]
    assert calls == [1, 1]
    assert row["retried"] is True
    assert (row["built"], row["source"], row["tests"]) == ("success", "tap", 2)
    assert "failure_class" not in row and "unmeasured" not in row
    assert row["elapsed_s"] == 2.0, "both runs' time"
    assert g.compiled and g.regressions == []


def test_two_network_failures_keep_the_class(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g, calls = _gate(
        tmp_path,
        monkeypatch,
        [canned(OFFLINE, exit_code=1), canned(OFFLINE, exit_code=1)],
        {"alpha::tap::one": "pass"},
    )
    row = g.by_service["alpha"]
    assert calls == [1, 1], "once more, not again and again"
    assert row["retried"] is True and row["failure_class"] == "network"
    assert row["built"] == "failure" and row["regressions"] == ["alpha::tap::one"]


@pytest.mark.parametrize(
    "run",
    [canned(BROKEN, exit_code=1), canned(tap("ok one")), canned(OFFLINE, None, timed_out=True)],
    ids=["another failure", "a green run", "a timeout"],
)
def test_every_other_run_is_run_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run: RepoRun
) -> None:
    g, calls = _gate(tmp_path, monkeypatch, [run], {"alpha::tap::one": "pass"})
    assert calls == [1] and "retried" not in g.by_service["alpha"]


def test_network_on_both_sides_is_said_in_the_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g, _ = _gate(
        tmp_path,
        monkeypatch,
        [canned(OFFLINE, exit_code=1), canned(OFFLINE, exit_code=1)],
        {exit_id("alpha"): "fail"},
        baseline_tail=OFFLINE,
    )
    row = g.by_service["alpha"]
    assert row["built"] == BUILT_NOT_GATED and row["retried"] is True
    assert (row["failure_class"], row["baseline_failure_class"]) == ("network", "network")
    assert g.summary.endswith("; 1 not gated - network")
    assert "; 1 not gated;" not in g.summary and not g.summary.endswith("; 1 not gated")


@pytest.mark.parametrize("tail", [None, BROKEN], ids=["no kept tail", "another class"])
def test_a_baseline_that_is_not_network_keeps_the_plain_wording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tail: str | None
) -> None:
    g, _ = _gate(
        tmp_path,
        monkeypatch,
        [canned(OFFLINE, exit_code=1), canned(OFFLINE, exit_code=1)],
        {exit_id("alpha"): "fail"},
        baseline_tail=tail,
    )
    assert g.summary.endswith("; 1 not gated")
    assert g.by_service["alpha"].get("baseline_failure_class") != "network"
