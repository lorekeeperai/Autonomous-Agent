"""An agent arm that ended with an API error before its first turn skips its gate, and the stop of
the run is requested at once.

The arm made no model turn, so its diff is empty by construction and a gate over it judges
nothing: the row says `gate: skipped - api error before the first turn`, no gate runs, and the stop
is requested when the arm returns, before the diff, the scoring and the gate of that trial.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import abx_harness
from autonomous_agent.harness.accounting import Metrics
from autonomous_agent.harness.corpus import Corpus
from autonomous_agent.harness.run_stop import (
    ARM_API_ERROR_PREFIX,
    GATE_SKIPPED_API_ERROR,
    RUN_STOP,
    ended_before_first_turn,
)
from autonomous_agent.harness.task import Task
from tests.harness.contained_arms_support import _Daemon, _run
from tests.harness.test_kept_worktrees import _repo

API_MESSAGE = "API Error: 400 The CLI 2.1.1 does not support this model."
FAILED = f"{ARM_API_ERROR_PREFIX}{API_MESSAGE}"


@pytest.fixture(autouse=True)
def _clear_stop() -> Any:
    RUN_STOP.clear()
    RUN_STOP.stop_on_arm_api_error = True
    yield
    RUN_STOP.clear()
    RUN_STOP.stop_on_arm_api_error = True


def _stub(
    monkeypatch: pytest.MonkeyPatch, status: str, reason: str, order: list[str]
) -> list[tuple[Any, ...]]:
    """`run_agent_arm` answers `(status, reason)`; every gate entry point records its call, and
    what the stop was when the diff was read lands in `order`."""
    gates: list[tuple[Any, ...]] = []

    def fake_agent(task: Any, worktree: Path, stream: Path, *args: Any, **kw: Any) -> Any:
        Path(stream).write_text("", encoding="utf-8")
        return Metrics(), status, reason

    def fake_diff(*args: Any, **kw: Any) -> str:
        order.append(f"diff:stop={RUN_STOP.requested}")
        return ""

    monkeypatch.setattr(abx_harness, "run_agent_arm", fake_agent)
    monkeypatch.setattr(abx_harness, "other_mcp_servers", lambda project=None: {})
    monkeypatch.setattr(abx_harness, "write_mcp_config", lambda path: path)
    monkeypatch.setattr(abx_harness, "write_other_mcp_config", lambda path, project=None: None)
    monkeypatch.setattr(abx_harness, "capture_diff", fake_diff)
    monkeypatch.setattr(abx_harness, "touched_services", lambda *a, **k: [])
    monkeypatch.setattr(abx_harness, "restore_ownership", lambda *a, **k: "n/a")
    monkeypatch.setattr(abx_harness, "record_test_repairs", lambda *a, **k: None)
    monkeypatch.setattr(abx_harness, "_record_overreach_notes", lambda *a, **k: None)
    monkeypatch.setattr(abx_harness, "_apply_gate", lambda *a, **k: gates.append(("maven", *a)))
    monkeypatch.setattr(abx_harness, "_apply_node_gate", lambda *a, **k: gates.append(("node", *a)))
    return gates


def _mono(tmp_path: Path, arm: str = "a") -> abx_harness.Trial:
    root, sha = _repo(tmp_path)
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    corpus = Corpus(name="synthetic", clone_url="", branch="master", pinned_sha=sha)
    task = Task(id="t", title="t", prompt="p", hypothesis="h")
    gate = abx_harness.Gate(enabled=True, runtime=None)
    return abx_harness.run_trial(
        task, arm, 1, run_dir, corpus, root, gate, None, 1, artifacts_dir=tmp_path / "art"
    )


def test_the_predicate_reads_the_row_the_harness_journals() -> None:
    assert ended_before_first_turn("error", FAILED) is True
    assert ended_before_first_turn("ok", "") is False
    assert ended_before_first_turn("error", "exit 1") is False
    # A timeout that gained the words is still a timeout: the arm may have worked.
    assert ended_before_first_turn("timeout", FAILED) is False
    assert GATE_SKIPPED_API_ERROR == "gate: skipped - api error before the first turn"


def test_an_arm_that_ended_with_an_api_error_is_not_gated_and_stops_the_run_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    order: list[str] = []
    gates = _stub(monkeypatch, "error", FAILED, order)

    trial = _mono(tmp_path)

    assert trial.status == "error" and trial.reason == FAILED
    assert gates == [], "no gate over a diff that is empty by construction"
    assert trial.score.gate_summary == GATE_SKIPPED_API_ERROR
    assert trial.score.gate_ran is False and "gate" not in trial.score.detail
    # The stop was requested when the arm returned - before the diff, the scoring and the gate.
    assert order == ["diff:stop=True"]
    assert RUN_STOP.requested and "arm a" in RUN_STOP.reason and API_MESSAGE in RUN_STOP.reason
    assert f"[t] stopping the run: {RUN_STOP.reason}" in capsys.readouterr().err


def test_with_the_stop_switched_off_the_arm_is_still_not_gated_and_the_run_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    RUN_STOP.stop_on_arm_api_error = False
    gates = _stub(monkeypatch, "error", FAILED, [])

    trial = _mono(tmp_path)

    assert gates == [] and trial.score.gate_summary == GATE_SKIPPED_API_ERROR
    assert not RUN_STOP.requested


@pytest.mark.parametrize(
    ("status", "reason"), [("ok", ""), ("error", "exit 1: boom"), ("timeout", "exceeded 1s")]
)
def test_every_other_arm_is_gated_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: str, reason: str
) -> None:
    """The stub's diff is empty, so of these three only the `ok` arm is gated - an `error` or a
    `timeout` that changed nothing reads `gate: skipped - no change`; with a change they are gated
    (`test_aa900_no_change_is_not_gated.py`). The run is stopped by none of them."""
    gates = _stub(monkeypatch, status, reason, [])

    trial = _mono(tmp_path)

    assert not RUN_STOP.requested
    if status == "ok":
        assert [g[0] for g in gates] == ["maven"] and trial.score.gate_summary == ""
    else:
        assert gates == [] and trial.score.gate_summary == "gate: skipped - no change"


def test_a_multi_repository_arm_skips_its_gate_the_same_way(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def trial_of(where: Path, status: str, reason: str) -> tuple[abx_harness.Trial, list[Any]]:
        gates = _stub(monkeypatch, status, reason, [])
        bare = where / "bare"
        bare.mkdir(parents=True)
        estate = abx_harness.Estate(
            bare=bare, services=["svc-one", "svc-two"], daemon=_Daemon(bare)
        )
        task = Task(
            id="t",
            title="t",
            prompt="p",
            hypothesis="h",
            start_repo="svc-one",
            expect_touched=("svc-one",),
        )
        corpus = Corpus(name="synthetic", clone_url="", branch="main", pinned_sha="0" * 40)
        trial = abx_harness.run_multirepo_trial(
            task,
            "b",
            1,
            _run(where),
            corpus,
            where / "root",
            estate,
            abx_harness.Gate(enabled=True, toolchain="node"),
            None,
            5,
            artifacts_dir=where / "artifacts",
            require_sandbox=False,
        )
        return trial, gates

    failed, gates = trial_of(tmp_path / "failed", "error", FAILED)
    assert gates == [] and failed.score.gate_summary == GATE_SKIPPED_API_ERROR
    assert RUN_STOP.requested and "arm b" in RUN_STOP.reason

    RUN_STOP.clear()
    ran, gates = trial_of(tmp_path / "ran", "ok", "")
    assert [g[0] for g in gates] == ["node"] and not RUN_STOP.requested
    assert ran.score.gate_summary == ""


def test_the_benchmark_hands_the_option_to_the_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    """`--no-stop-on-arm-api-error` reaches the harness through the stop itself: the job's source
    sets it where the stop is cleared for the run."""
    import inspect

    from autonomous_agent.harness import arm_run as abx_benchmark

    src = inspect.getsource(abx_benchmark)
    cleared = src.index("RUN_STOP.clear()")
    assert "RUN_STOP.stop_on_arm_api_error = " in src[cleared : cleared + 600]
    # `clear` forgets the request, never the option.
    RUN_STOP.stop_on_arm_api_error = False
    RUN_STOP.request("r")
    RUN_STOP.clear()
    assert RUN_STOP.stop_on_arm_api_error is False and not RUN_STOP.requested
