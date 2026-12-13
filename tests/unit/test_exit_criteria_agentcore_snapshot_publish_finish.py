"""End-to-end test of the finish of an AgentCore Maven snapshot publish.

The orchestrator extracts a multi-gigabyte snapshot onto EFS for longer than botocore's default 60 s read
timeout, and a re-sent `publish_m2_finish` would race the first extraction on the partial tree
(`OSError: [Errno 39] Directory not empty`). Two groups:

1. `boto3_clients` builds the `bedrock-agentcore` client with a 900 s read timeout, a 60 s connect
   timeout and `total_max_attempts` 1 (standard mode) — one request per data-plane call, never re-sent — while
   the control-plane client keeps botocore's defaults;
2. `publish_m2_snapshot` says the finish line (through the deployer's `out`) after the last chunk line and
   before the record line that closes the publish.
"""

from __future__ import annotations

import re
from pathlib import Path

from autonomous_agent.harness.arm_cache import describe_baseline
from extensions.agentcore import deploy
from tests.unit.test_agentcore_deploy_commands import _applied, _write_snapshot


def test_exit_criteria_agentcore_snapshot_publish_finish(tmp_path: Path) -> None:
    # --- 1. The data-plane client: one long request, no retries ----------------------------------
    assert deploy.DATA_PLANE_READ_TIMEOUT_S == 900
    assert deploy.DATA_PLANE_CONNECT_TIMEOUT_S == 60
    assert deploy.DATA_PLANE_MAX_ATTEMPTS == 1
    clients = deploy.boto3_clients("us-east-1", None)
    data = clients.agentcore_data.meta.config
    assert data.read_timeout == 900 and data.connect_timeout == 60
    assert data.retries == {"total_max_attempts": 1, "mode": "standard"}, "one attempt in all"
    control = clients.agentcore_control.meta.config
    assert control.read_timeout == 60, "the control-plane client keeps botocore's defaults"
    assert not control.retries or control.retries.get("total_max_attempts") != 1

    # --- 2. The finish line, printed after the chunks and before the record -----------------------
    root = tmp_path / "aa"
    _account, harness, deployer = _applied(tmp_path, efs_root=root)
    snapshot = _write_snapshot(tmp_path / "aa-arm-cache-baseline")
    record = describe_baseline(snapshot)
    assert record is not None
    before = len(harness.lines)
    result = deployer.publish_m2_snapshot(snapshot, chunk_bytes=4096)
    assert result["digest"] == record.digest
    lines = [line for line in harness.lines[before:] if "publish-m2-snapshot" in line]
    chunk_lines = [i for i, line in enumerate(lines) if re.search(r"chunk \d+/\d+", line)]
    finish_lines = [
        i for i, line in enumerate(lines) if "finish - the orchestrator extracts" in line
    ]
    assert chunk_lines and finish_lines
    assert record.digest in lines[0] and "digest" in lines[0], "the first line names the snapshot"
    assert (
        max(chunk_lines) < finish_lines[0] < len(lines) - 1
    ), "finish after the chunks, before the record"
    assert "this takes minutes" in lines[finish_lines[0]]
    assert record.digest in lines[-1] and "files" in lines[-1], "the record is the last line said"
