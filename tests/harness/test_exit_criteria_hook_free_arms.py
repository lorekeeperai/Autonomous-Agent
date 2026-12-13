"""Hook-free agent arms and MCP wording, end to end.

One function, six numbered groups. The suites of the hook guard, the tool usage, the MCP surface
and the entry point hold the detail; this pins that the whole
behaviour - flag, guard, counter, wording and documentation - is in place at once.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from autonomous_agent.harness import abx_harness
from autonomous_agent.harness.abx_harness import (
    ARM_SETTINGS,
    Gate,
    Trial,
    agent_arm_argv,
    granted_line,
    mcp_surface,
    remove_operator_memory,
)
from autonomous_agent.harness.accounting import Metrics
from autonomous_agent.harness.arm_run import render_report
from autonomous_agent.harness.task import Task
from autonomous_agent.harness.tool_usage import hook_injections, tool_log_line, usage_from_stream
from tests.harness.launch_support import SAMPLE_CORPUS, SAMPLE_TASK

PROJECT = Path(__file__).resolve().parent.parent.parent


def _assistant(*names: str) -> str:
    blocks = [
        {"type": "tool_use", "id": f"id-{i}", "name": n, "input": {}} for i, n in enumerate(names)
    ]
    return json.dumps({"type": "assistant", "message": {"content": blocks}})


def _hook() -> str:
    return json.dumps(
        {
            "type": "system",
            "subtype": "hook_response",
            "hook_name": "SessionStart:startup",
            "hook_event": "SessionStart",
            "output": "=== REMEMBER ===",
        }
    )


def test_exit_criteria_hook_free_arms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # (1) both agent argvs disable every hook through a settings override: the document is
    # `ARM_SETTINGS` (hooks off plus the provider routing) and `--bare` cuts the sources outright,
    # which is why `--setting-sources` is absent.
    a = agent_arm_argv(prompt="p", worktree=Path("/tmp/wt"), mcp_config=None, model="m")
    b = agent_arm_argv(
        prompt="p", worktree=Path("/tmp/wt"), mcp_config=Path("/tmp/m.json"), model="m"
    )
    assert json.loads(ARM_SETTINGS)["disableAllHooks"] is True
    for argv in (a, b):
        assert argv[argv.index("--settings") + 1] == ARM_SETTINGS
        assert "--setting-sources" not in argv

    # (2) "not granted", never "denied", for a server the arm was not given
    usage = usage_from_stream(
        [_assistant("Bash")], other_servers=("aws-mcp",), lorekeeper_denied=True
    )
    line = tool_log_line("t", "a", 1, usage)
    assert "lorekeeper: not granted" in line and "n/a (not granted)" in line
    assert "denied" not in line
    start = granted_line("t", "a", 1, ["aws-mcp"])
    assert "not granted: lorekeeper" in start and "denied" not in start
    assert mcp_surface(("a",), ["aws-mcp"])["a"] == {
        "granted": ["aws-mcp"],
        "not_granted": ["lorekeeper"],
    }

    # (3) the report's arm-A cells
    arm_a = Trial(task_id="t", arm="a", trial=1, status="ok", metrics=Metrics(mcp_calls_executed=0))
    arm_a.tool_usage = usage.as_dict()
    arm_b = Trial(task_id="t", arm="b", trial=1, status="ok", metrics=Metrics(mcp_calls_executed=3))
    body = render_report(
        task=SAMPLE_TASK,
        corpus=SAMPLE_CORPUS,
        trials={"a": [arm_a], "b": [arm_b]},
        gate=Gate(enabled=False),
        model="m",
        layout="mono",
        run_id="smoke",
        run_dir=tmp_path,
        artifacts_dir=tmp_path / "artifacts",
        timeouts={"a": 1, "b": 1},
        deviations=[],
        started_at=0.0,
        arms=("a", "b"),
    )
    assert "Lorekeeper not granted" in body
    assert "none granted" not in body and "(denied)" not in body

    # (4) the counter sees exactly the hook_response events, and an injected trial is an error
    assert hook_injections([_hook(), _hook(), _assistant("Bash"), "", "x"]) == 2
    monkeypatch.setattr(
        abx_harness.subprocess,
        "run",
        lambda argv, **kw: SimpleNamespace(
            stdout=_hook() + "\n" + _assistant("Bash"), stderr="", returncode=0
        ),
    )
    _, status, reason = abx_harness.run_agent_arm(
        Task(id="t", title="t", prompt="p", hypothesis="h"),
        tmp_path,
        tmp_path / "s.jsonl",
        None,
        None,
        5,
        # the arm launches in a container; runtime and credentials injected.
        runtime="docker",
        credentials={"AWS_ACCESS_KEY_ID": "AKIAEXAMPLE", "AWS_SECRET_ACCESS_KEY": "secret"},
        env={},
    )
    assert status == "error" and "operator hook injected 1 event(s)" in reason

    # (5) no .remember in an arm's tree
    (tmp_path / ".remember").mkdir()
    assert remove_operator_memory(tmp_path) is True and not (tmp_path / ".remember").exists()

    # (6) the documentation names the flag
    gotchas = (PROJECT / "docs" / "gotchas.md").read_text(encoding="utf-8")
    assert "disableAllHooks" in gotchas and ".remember" in gotchas
