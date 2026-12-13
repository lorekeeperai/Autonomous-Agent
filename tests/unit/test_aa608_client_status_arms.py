"""`client status` reads each arm's own trial status; the harness's exit code appears once, at the
top level.

An arm that passed reads its own state, even beside an arm that did not complete; the harness's
exit code is never set on an arm.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from extensions.agentcore.constants import STATE_COMPLETED, STATE_FAILED
from extensions.agentcore.progress import TRIALS_FILE, terminal_arm_cells
from tests.harness.launch_support import SAMPLE_TASK, register_sample_task
from tests.unit.test_agentcore_orchestrator import (
    INVOCATION_A,
    INVOCATION_B,
    _ctx,
    _join,
    _read_state,
    _server,
)

#: The payload's task id must be a registered one.
TASK_ID = SAMPLE_TASK.id
CORPUS = SAMPLE_TASK.corpus

MIXED = [
    {"arm": "a", "trial": 1, "status": "ok", "reason": ""},
    {"arm": "b", "trial": 1, "status": "ok", "reason": ""},
    {"arm": "x", "trial": 1, "status": "graph_not_completed", "reason": "the graph stopped early"},
]


@pytest.fixture(autouse=True)
def _process_environment_restored() -> Iterator[None]:
    before = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(before)


@pytest.fixture(autouse=True)
def _sample_task_registered(monkeypatch: pytest.MonkeyPatch) -> None:
    register_sample_task(monkeypatch)


def test_terminal_arm_cells_are_the_arms_own_last_trial_row() -> None:
    rows = [{"arm": "a", "trial": 1, "status": "error", "reason": "first try"}, *MIXED]
    assert terminal_arm_cells(rows, "a", STATE_FAILED) == {"state": "ok", "error": None}
    assert terminal_arm_cells(rows, "x", STATE_FAILED) == {
        "state": "graph_not_completed",
        "error": "the graph stopped early",
    }
    # An arm the journal never names keeps the flow's final state, and no error is invented.
    assert terminal_arm_cells(rows, "q", STATE_FAILED) == {"state": STATE_FAILED}
    assert terminal_arm_cells([], "a", STATE_COMPLETED) == {"state": STATE_COMPLETED}


def _journalling(rows: list[dict[str, Any]], code: int) -> Any:
    def run_task(args: Any, task: Any, report_path: Path) -> int:
        run_dir = Path(args.runs_dir) / str(args.run_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / TRIALS_FILE).write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
        return code

    return run_task


def test_a_mixed_journal_reads_ok_ok_and_the_failed_arms_own_status(tmp_path: Path) -> None:
    app, state, _ = _server(tmp_path, run_task=_journalling(MIXED, 1))
    app.invoke(
        {"action": "abx", "arm": "A+B+X", "tasks": [TASK_ID], "corpus": CORPUS, "overrides": {}},
        _ctx(INVOCATION_A),
    )
    _join(state, INVOCATION_A)
    doc = _read_state(state.root, INVOCATION_A)

    assert doc["state"] == STATE_FAILED
    assert {arm: cells["state"] for arm, cells in doc["arms"].items()} == {
        "a": "ok",
        "b": "ok",
        "x": "graph_not_completed",
    }
    assert doc["arms"]["x"]["error"] == "the graph stopped early"
    assert doc["arms"]["a"]["error"] is None
    # The harness's exit code once, at the top level - never on an arm.
    assert all("exit_code" not in cells for cells in doc["arms"].values())
    assert doc["harness_exit_code"] == 1
    assert doc["halt_reason"] == "harness_exit_1" and "exited 1" in doc["detail"]


def test_a_passing_flow_states_the_exit_code_once_too(tmp_path: Path) -> None:
    app, state, _ = _server(tmp_path, run_task=_journalling(MIXED[:1], 0), root=tmp_path / "aa2")
    app.invoke(
        {"action": "abx", "arm": "A", "tasks": [TASK_ID], "corpus": CORPUS, "overrides": {}},
        _ctx(INVOCATION_B),
    )
    _join(state, INVOCATION_B)
    doc = _read_state(state.root, INVOCATION_B)

    assert doc["state"] == STATE_COMPLETED and doc["harness_exit_code"] == 0
    assert doc["arms"] == {"a": {"state": "ok", "error": None}}
