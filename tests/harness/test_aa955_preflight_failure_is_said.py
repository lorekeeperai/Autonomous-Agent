"""A failed test preflight is said - on the row, in the harness log, in the run status, in the
report and in the dump.

When arm X's test preflight fails (for instance on a request the model service rejects), the
pipeline goes on with no baseline of its own; the row, the harness log and `status.md` say so.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from botocore.exceptions import ClientError

from autonomous_agent.config import Settings
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness import flow_facts, trial_outcome
from autonomous_agent.harness.test_repairs import record_test_repairs
from autonomous_agent.ledger import new_run, read_trace
from autonomous_agent.nodes import terminal
from autonomous_agent.nodes.test_preflight import (
    PREFLIGHT_MARK,
    PREFLIGHT_OUTCOME_KEY,
    TEST_PREFLIGHT_NODE,
    TestPreflight,
    preflight_outcome,
    preflight_outcome_of_events,
)

REFUSAL = (
    "An error occurred (ValidationException) when calling the ConverseStream operation: The model "
    "returned the following errors: messages.1.content.11: Invalid `signature` in `thinking` block."
)


def _refusal() -> ClientError:
    error = ClientError(
        {
            "Error": {"Code": "ValidationException", "Message": REFUSAL},
            "ResponseMetadata": {"HTTPStatusCode": 400},
        },
        "ConverseStream",
    )
    error.args = (REFUSAL,)
    return error


class _Agent:
    tool_names = None

    def __init__(self, raises: BaseException | None = None) -> None:
        self.raises = raises

    async def invoke_async(self, task: Any, invocation_state: Any = None) -> Any:
        if self.raises is not None:
            raise self.raises
        return SimpleNamespace(structured_output=None, message={"role": "assistant", "content": []})


def _ledger(tmp_path: Path) -> Any:
    ledger = new_run(
        Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)}), "r1"
    )
    workspace = Path(ledger["workspace"])
    (workspace / "svc").mkdir(parents=True)
    (workspace / "svc" / "pom.xml").write_text("<project/>")
    return ledger


def _failed_run(tmp_path: Path) -> Any:
    ledger = _ledger(tmp_path)
    assert (
        asyncio.run(TestPreflight(_Agent(_refusal()), ledger, clock=lambda: 1000.0).result())
        is None
    )
    return ledger


def _trial(arm: str = "x", preflight: dict[str, Any] | None = None) -> Any:
    from autonomous_agent.harness.abx_harness import Trial

    trial = Trial(arm=arm, trial=1, task_id="task", status="ok")
    if preflight is not None:
        trial.preflight = preflight
    return trial


FAILED = {"status": "failed", "class": "clear", "error_name": "ValidationException", "at": 1000.0}


def test_the_preflight_records_its_outcome(tmp_path: Path) -> None:
    ledger = _failed_run(tmp_path)
    assert ledger[PREFLIGHT_OUTCOME_KEY] == FAILED
    assert preflight_outcome(ledger) == FAILED
    event = [e for e in read_trace(ledger) if e.get("node") == TEST_PREFLIGHT_NODE][-1]
    assert event["phase"] == "failed"
    assert (event["class"], event["error_name"]) == ("clear", "ValidationException")
    # The trace alone says the same: what a reader without the ledger has.
    assert preflight_outcome_of_events(read_trace(ledger)) == {**FAILED, "at": event.get("at")}
    # A skipped measurement and one that never ran.
    empty = new_run(
        Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path / "e")}), "r2"
    )
    assert asyncio.run(TestPreflight(_Agent(), empty).result()) is None
    assert preflight_outcome(empty)["status"] == "skipped"
    assert preflight_outcome({}) == {}
    assert preflight_outcome_of_events([{"node": TEST_PREFLIGHT_NODE, "phase": "started"}]) == {}
    assert preflight_outcome_of_events(
        [{"node": TEST_PREFLIGHT_NODE, "phase": "done", "at": 5.0}]
    ) == {"status": "ok", "at": 5.0}


def test_the_row_carries_the_preflight_outcome(tmp_path: Path) -> None:
    ledger = _failed_run(tmp_path)
    trial = _trial()
    record_test_repairs(trial, stream=None, ledger=ledger, diff="")
    assert trial.preflight == FAILED
    assert trial.status == "ok", "the row's status is not the preflight's"
    row = trial.as_dict()
    assert row["preflight"] == FAILED
    from autonomous_agent.harness.abx_harness import Trial

    assert Trial.from_dict(row).preflight == FAILED
    # A ledger without the key: the trace says it.
    older = {k: v for k, v in ledger.items() if k != PREFLIGHT_OUTCOME_KEY}
    again = _trial()
    record_test_repairs(again, stream=None, ledger=older, diff="")
    assert (again.preflight["status"], again.preflight["error_name"]) == (
        "failed",
        "ValidationException",
    )
    # An agent arm's row and a row of a run that says nothing keep their keys.
    agent_arm = _trial("a")
    record_test_repairs(agent_arm, stream=None, ledger=None, diff="")
    assert agent_arm.preflight == {}
    assert "preflight" not in agent_arm.as_dict()


def test_the_harness_log_prints_the_failure_line(capsys: Any) -> None:
    line = abx_benchmark.preflight_failure_line("task", _trial(preflight=FAILED))
    assert line == (
        "[task] arm x: test preflight FAILED (ValidationException, clear) - "
        "the run continues without its own baseline"
    )
    assert abx_benchmark.preflight_failure_line("task", _trial(preflight={"status": "ok"})) is None
    assert abx_benchmark.preflight_failure_line("task", _trial("a")) is None
    task = SimpleNamespace(id="task")
    abx_benchmark._trial_lines(task, "x", 1, _trial(preflight=FAILED))  # type: ignore[arg-type]
    printed = capsys.readouterr().err.splitlines()
    assert line in printed
    abx_benchmark._trial_lines(task, "x", 1, _trial(preflight={"status": "ok"}))  # type: ignore[arg-type]
    assert "test preflight" not in capsys.readouterr().err


def test_status_md_says_not_measured(tmp_path: Path) -> None:
    ledger = _failed_run(tmp_path)
    lines = terminal._test_repair_lines(ledger)
    assert lines[0] == (
        f"{PREFLIGHT_MARK} not measured — the test preflight failed (ValidationException)"
    )
    assert not lines[0].startswith(f"{PREFLIGHT_MARK} 0")
    # No preflight at all: still no line (a run without one says nothing).
    assert terminal._test_repair_lines({}) == []  # type: ignore[arg-type]


def test_the_report_and_the_dump_show_it(tmp_path: Path) -> None:
    failed, fine = _trial(preflight=FAILED), _trial(preflight={"status": "ok", "at": 1.0})
    assert trial_outcome.status_cell(failed) == "ok; preflight failed (clear)"
    assert trial_outcome.status_cell(fine) == "ok"
    assert trial_outcome.status_cell(_trial("a")) == "ok"
    assert abx_benchmark.preflight_failed_tests_cell(failed) == "not measured (preflight failed)"
    assert abx_benchmark.preflight_failed_tests_cell(fine) == "not recorded"
    fine.preflight_failed_tests = 3
    assert abx_benchmark.preflight_failed_tests_cell(fine) == 3
    note = abx_benchmark.preflight_failure_note([failed, fine])
    assert "arm x" in note and "ValidationException" in note
    assert "the gate measures its own baseline" in note
    assert abx_benchmark.preflight_failure_note([fine]) == ""
    ledger = _failed_run(tmp_path)
    facts = flow_facts.preflight_facts(read_trace(ledger))
    assert facts is not None
    assert (facts["status"], facts["class"], facts["error_name"]) == (
        "failed",
        "clear",
        "ValidationException",
    )
    assert flow_facts.preflight_facts(None) is None
    assert flow_facts.preflight_facts([]) is None
