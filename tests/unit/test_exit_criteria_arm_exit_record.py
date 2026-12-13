"""The AgentCore arm's exit record reaches CloudWatch.

An agent arm that ends at turn 0 (`result/error_during_execution`, `num_turns 0`, no text) is explained
only by the arm server's exit record - `returncode`, `status`, `stderr_tail` - so the record is emitted
as an otel record beside the EFS file, readable without the mount.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

import pytest

from autonomous_agent import observability as generic
from extensions.agentcore import arm_observability as arm
from extensions.agentcore.arm_observability import SCRUBBED, emit_exit_record
from tests.unit.test_agentcore_arm_observability import _attributes, _logger
from tests.unit.test_agentcore_arm_server import (  # noqa: F401 - the fixture
    INVOCATION_ID,
    _arm_layout,
    _join,
    _start,
    records,
)

ERROR_RESULT = {
    "type": "result",
    "subtype": "error_during_execution",
    "is_error": True,
    "num_turns": 0,
    "total_cost_usd": 0,
    "errors": ["cwd /mnt/aa/runs/x/wt-a-1/central-ledger does not exist"],
}

DYING_CLI = (
    "import json, sys\n"
    f"print(json.dumps({ERROR_RESULT!r}), flush=True)\n"
    "sys.stderr.write('fatal: cannot start api_key=sk-live-123456\\n')\n"
    "sys.exit(3)\n"
)


def test_exit_criteria_arm_exit_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    records: logging.Handler,  # noqa: F811 - the fixture, requested by its name
) -> None:
    # --- the CLI's `errors` list is the record's text, in both emitter copies alike ------------------
    for module in (arm, generic):
        fields = module._stream_fields(ERROR_RESULT)
        assert fields["aa.stream_type"] == "result/error_during_execution"
        assert "does not exist" in fields["aa.text"], module.__name__
    arm_logger, _ = _logger("aa424.arm")
    gen_logger, _ = _logger("aa424.generic")
    line = json.dumps(ERROR_RESULT)
    mine = arm.emit_stream_line(line, _attributes(arm), logger=arm_logger)
    theirs = generic.emit_stream_line(line, _attributes(generic), logger=gen_logger)
    assert mine == theirs, "the arm copy and the generic emitter agree, line for line"

    # --- the exit record as one otel record, the tail scrubbed ---------------------------------------
    logger, handler = _logger("aa424.exit")
    record = {
        "launch_id": "launch-1",
        "invocation_id": INVOCATION_ID,
        "arm": "a",
        "trial": 1,
        "returncode": 3,
        "status": "exited",
        "stderr_tail": "fatal: cannot start api_key=sk-live-123456\n",
        "stream_path": "/mnt/aa/runs/x/stream-a-1.jsonl",
        "stream_records": 1,
    }
    emitted = emit_exit_record(record, _attributes(arm), logger=logger)
    (log_record,) = handler.records
    assert log_record.getMessage() == "arm exit exited rc=3"
    assert (
        getattr(log_record, "aa.returncode") == 3 and getattr(log_record, "aa.status") == "exited"
    )
    tail = getattr(log_record, "aa.stderr_tail")
    assert tail.startswith("fatal: cannot start api_key=" + SCRUBBED) and "sk-live" not in tail
    assert (
        getattr(log_record, "aa.launch_id") == "launch-1" and getattr(log_record, "aa.arm") == "a"
    )
    assert getattr(log_record, "aa.invocation_id") == INVOCATION_ID
    assert emitted["aa.returncode"] == 3 and emitted["aa.stream_records"] == 1

    # --- the arm server emits it after a real child exit, beside the EFS file ------------------------
    root, launch_file = _arm_layout(tmp_path, [sys.executable, "-c", DYING_CLI])
    env = {"AGENT_OBSERVABILITY_ENABLED": "true", "PATH": os.environ.get("PATH", "/usr/bin")}
    state = _start(root, launch_file, env)
    _join(state)
    exits = [r for r in records.records if hasattr(r, "aa.returncode")]
    assert len(exits) == 1, [r.getMessage() for r in records.records]
    (exit_rec,) = exits
    assert exit_rec.getMessage() == "arm exit exited rc=3"
    assert "fatal: cannot start" in getattr(exit_rec, "aa.stderr_tail")
    assert "sk-live" not in getattr(exit_rec, "aa.stderr_tail")
    assert (
        getattr(exit_rec, "aa.invocation_id") == INVOCATION_ID
        and getattr(exit_rec, "aa.arm") == "a"
    )
    stream = [r for r in records.records if hasattr(r, "aa.stream_type")]
    assert any("does not exist" in getattr(r, "aa.text", "") for r in stream), "R2 live"
