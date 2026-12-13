"""A trial that ended without `ok` and changed nothing is not gated and reads no recall; an agent
arm that ended on a model-service error after doing work says so in its row.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import abx_harness, trial_outcome
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.accounting import Metrics
from autonomous_agent.harness.corpus import Corpus
from autonomous_agent.harness.run_stop import (
    ARM_API_ERROR_PREFIX,
    RUN_STOP,
    ended_before_first_turn,
)
from autonomous_agent.harness.scoring import Score
from autonomous_agent.harness.task import Task
from tests.harness.test_kept_worktrees import _repo

SERVICE_MESSAGE = "API Error: 503 The service is unable to process your request."


def _stream(*, turns: int = 3, status: int | None = 503, is_error: bool = True) -> list[str]:
    """A synthetic agent stream: `turns` model turns, then the CLI's `result` record."""
    lines = [
        json.dumps({"type": "assistant", "message": {"model": "model-one", "content": []}})
        for _ in range(turns)
    ]
    result: dict[str, Any] = {
        "type": "result",
        "is_error": is_error,
        "num_turns": turns,
        "terminal_reason": "api_error" if is_error else "completed",
        "result": SERVICE_MESSAGE if is_error else "done",
    }
    if status is not None:
        result["api_error_status"] = status
    return [*lines, json.dumps(result)]


@pytest.fixture(autouse=True)
def _clear_stop() -> Any:
    RUN_STOP.clear()
    yield
    RUN_STOP.clear()


def _stub(
    monkeypatch: pytest.MonkeyPatch, status: str, reason: str, diff: str, stream: list[str]
) -> list[str]:
    gates: list[str] = []

    def fake_agent(task: Any, worktree: Path, stream_path: Path, *args: Any, **kw: Any) -> Any:
        Path(stream_path).write_text("\n".join(stream), encoding="utf-8")
        return Metrics(), status, reason

    def fake_gate(trial: Any, *a: Any, **k: Any) -> None:
        gates.append("maven")
        trial.score.gate_ran = True
        trial.score.compiled = True
        trial.score.gate_summary = "1 tests; 0 failing; 0 regressions"

    monkeypatch.setattr(abx_harness, "run_agent_arm", fake_agent)
    monkeypatch.setattr(abx_harness, "other_mcp_servers", lambda project=None: {})
    monkeypatch.setattr(abx_harness, "write_mcp_config", lambda path: path)
    monkeypatch.setattr(abx_harness, "write_other_mcp_config", lambda path, project=None: None)
    monkeypatch.setattr(abx_harness, "capture_diff", lambda *a, **k: diff)
    monkeypatch.setattr(
        abx_harness, "touched_services", lambda *a, **k: ["svc-one"] if diff else []
    )
    monkeypatch.setattr(abx_harness, "restore_ownership", lambda *a, **k: "n/a")
    monkeypatch.setattr(abx_harness, "record_test_repairs", lambda *a, **k: None)
    monkeypatch.setattr(abx_harness, "_record_overreach_notes", lambda *a, **k: None)
    monkeypatch.setattr(abx_harness, "_apply_gate", fake_gate)
    return gates


def _mono(tmp_path: Path) -> abx_harness.Trial:
    root, sha = _repo(tmp_path)
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    corpus = Corpus(name="synthetic", clone_url="", branch="master", pinned_sha=sha)
    task = Task(id="t", title="t", prompt="p", hypothesis="h", expect_touched=("svc-one",))
    gate = abx_harness.Gate(enabled=True, runtime=None)
    return abx_harness.run_trial(
        task, "a", 1, run_dir, corpus, root, gate, None, 1, artifacts_dir=tmp_path / "art"
    )


# --- (a) no change, no gate, no recall ---------------------------------------------------------


def test_the_predicate_is_a_trial_that_did_not_end_ok_and_changed_nothing() -> None:
    assert trial_outcome.GATE_SKIPPED_NO_CHANGE == "gate: skipped - no change"
    assert trial_outcome.ended_without_change("error", "") is True
    assert trial_outcome.ended_without_change("timeout", "  \n") is True
    # An arm that finished and chose to change nothing did its work: gated and scored.
    assert trial_outcome.ended_without_change("ok", "") is False
    assert trial_outcome.ended_without_change("error", "diff --git a/x b/x\n") is False


@pytest.mark.parametrize("status", ["error", "timeout"])
def test_a_trial_that_ended_without_a_change_takes_no_gate_slot_and_reads_no_recall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: str
) -> None:
    gates = _stub(monkeypatch, status, "exit 1: boom", "", [])

    trial = _mono(tmp_path)

    assert gates == []
    assert trial.status == status, "the status is the arm's and does not move"
    assert trial.score.gate_summary == trial_outcome.GATE_SKIPPED_NO_CHANGE
    assert trial.score.gate_ran is False and "gate" not in trial.score.detail
    assert trial.score.recall is None
    row = trial.as_dict()
    assert row["score"]["recall"] is None
    assert (
        row["score"]["recall_reason"]
        == f"not measured - the trial ended `{status}` before any change"
    )
    # The reason survives the journal; a row without one reads its recall.
    again = abx_harness.Trial.from_dict(json.loads(json.dumps(row)))
    assert again.score.recall is None and again.score.recall_reason == trial.score.recall_reason


def test_an_arm_that_ended_before_its_first_turn_reads_no_recall_either(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    RUN_STOP.stop_on_arm_api_error = False
    try:
        _stub(monkeypatch, "error", f"{ARM_API_ERROR_PREFIX}refused", "", [])
        trial = _mono(tmp_path)
    finally:
        RUN_STOP.stop_on_arm_api_error = True
    assert trial.score.gate_summary == "gate: skipped - api error before the first turn"
    assert trial.score.recall is None and trial.score.recall_reason


@pytest.mark.parametrize(
    ("status", "diff"),
    [("ok", ""), ("ok", "diff --git a/x b/x\n"), ("error", "diff --git a/x b/x\n")],
)
def test_every_other_trial_is_gated_and_scored_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: str, diff: str
) -> None:
    gates = _stub(monkeypatch, status, "", diff, [])

    trial = _mono(tmp_path)

    assert gates == ["maven"]
    assert trial.score.recall == (1.0 if diff else 0.0)
    assert "recall_reason" not in trial.as_dict()["score"]


def test_a_score_without_a_reason_is_what_it_was() -> None:
    score = Score(touched=["a"], expected=["a", "b"])
    assert score.recall == 0.5 and "recall_reason" not in score.as_dict()
    unmeasured = Score(touched=[], expected=["a", "b"], recall_reason="not measured - x")
    assert unmeasured.recall is None and unmeasured.correct_recall is None
    assert unmeasured.as_dict()["recall_reason"] == "not measured - x"


def test_an_unmeasured_recall_enters_no_mean_and_prints_its_reason() -> None:
    assert trial_outcome.recall_cell(Score(touched=[], expected=["a"]), "0.000") == "0.000"
    cell = trial_outcome.recall_cell(
        Score(expected=["a"], recall_reason=trial_outcome.recall_reason_no_change("error")), "—"
    )
    assert cell == "not measured (no change)"


# --- (b) a model-service error after work -------------------------------------------------------


def test_a_service_error_after_work_is_read_from_the_stream() -> None:
    found = trial_outcome.service_error_after_work(_stream(turns=189))
    assert found == {"service_status": 503, "turn": 189, "message": SERVICE_MESSAGE}
    assert trial_outcome.service_error_reason(found) == (
        f"API error after work (service 503 at turn 189): {SERVICE_MESSAGE}"
    )
    # Not one: a finished stream, a stream with no result, an error before any model turn.
    assert trial_outcome.service_error_after_work(_stream(is_error=False)) is None
    assert trial_outcome.service_error_after_work(_stream()[:-1]) is None
    assert trial_outcome.service_error_after_work(_stream(turns=0)) is None
    # A status the stream does not carry is not invented.
    no_status = trial_outcome.service_error_after_work(_stream(status=None))
    assert no_status is not None and no_status["service_status"] is None
    assert trial_outcome.service_error_reason(no_status).startswith(
        "API error after work (service error at turn 3): "
    )


def test_the_reason_fills_an_error_row_only_and_never_reads_as_before_the_first_turn() -> None:
    lines = _stream(turns=7)
    status, reason = trial_outcome.with_service_error("error", "", lines)
    assert status == "error" and reason.startswith("API error after work (service 503 at turn 7)")
    assert not ended_before_first_turn(status, reason)
    # The container's own words stay, after the API's.
    _, kept = trial_outcome.with_service_error("error", "exit 1", lines)
    assert kept.endswith("; exit 1") and kept.startswith("API error after work")
    # An `ok` and a `timeout` keep their status and reason: the arm's exit decided them.
    assert trial_outcome.with_service_error("ok", "", lines) == ("ok", "")
    assert trial_outcome.with_service_error("timeout", "exceeded 5s", lines) == (
        "timeout",
        "exceeded 5s",
    )


def test_the_row_says_its_work_was_gated_and_the_cell_reads_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reason = trial_outcome.service_error_reason(
        {"service_status": 503, "turn": 5, "message": SERVICE_MESSAGE}
    )
    gates = _stub(monkeypatch, "error", reason, "diff --git a/x b/x\n", _stream(turns=5))

    trial = _mono(tmp_path)

    assert gates == ["maven"] and trial.status == "error", "an agent-arm fact: it did not finish"
    assert trial.partial == {
        "service_status": 503,
        "turn": 5,
        "work_gated": True,
        "work_scored": True,
    }
    row = trial.as_dict()
    assert row["partial"] == trial.partial and row["scored"] is False
    assert abx_harness.Trial.from_dict(json.loads(json.dumps(row))).partial == trial.partial
    assert trial_outcome.status_cell(trial) == "error (service 503 at turn 5; work gated)"


def test_a_row_without_the_record_prints_its_status_alone() -> None:
    plain = abx_harness.Trial(task_id="t", arm="a", trial=1, status="ok")
    assert trial_outcome.status_cell(plain) == "ok" and "partial" not in plain.as_dict()
    ungated = abx_harness.Trial(
        task_id="t",
        arm="a",
        trial=1,
        status="error",
        partial={"service_status": None, "turn": 9, "work_gated": False, "work_scored": True},
    )
    assert trial_outcome.status_cell(ungated) == "error (service error at turn 9; work not gated)"


def test_the_harness_reads_the_stream_where_it_decides_the_row() -> None:
    import inspect

    assert "with_service_error(" in inspect.getsource(abx_harness.run_agent_arm)


def test_the_report_prints_the_cell_and_the_unmeasured_recall() -> None:
    partial = abx_harness.Trial(
        task_id="t",
        arm="a",
        trial=1,
        status="error",
        partial={"service_status": 503, "turn": 189, "work_gated": True, "work_scored": True},
    )
    unchanged = abx_harness.Trial(task_id="t", arm="x", trial=2, status="error")
    unchanged.score.expected = ["svc-one"]
    unchanged.score.recall_reason = trial_outcome.recall_reason_no_change("error")
    unchanged.score.gate_summary = trial_outcome.GATE_SKIPPED_NO_CHANGE
    text = "\n".join(abx_benchmark._per_trial_section([partial, unchanged], ["a", "x"]))
    assert "error (service 503 at turn 189; work gated)" in text
    assert "not measured (no change)" in text
    assert "gate skipped (no change)" in text
