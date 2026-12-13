"""The host `bash` tool's result events carry `exit_code` like `sandbox_shell`'s.

The exit code is written on a `tool`/`result` event where the tool result carries one. These tests
drive the tool through a real `strands.Agent` with the product's recorder, on the host shape and
on the contained (exec) shape.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from strands import Agent

from autonomous_agent import processes
from autonomous_agent.activity import EXIT_CODE_KEY, RoleActivityRecorder
from autonomous_agent.harness.arm_x_tools import BASH_TOOL_NAME, build_bash_tool
from autonomous_agent.ledger import read_trace
from tests.unit.test_context_window import _ledger
from tests.unit.test_history import RecordingModel


def _run(tool: Any, commands: list[str], ledger: dict[str, Any]) -> RecordingModel:
    script: list[dict[str, Any]] = [
        {
            "tool_uses": [{"id": f"u{i}", "name": BASH_TOOL_NAME, "input": {"command": command}}],
            "stop": "tool_use",
        }
        for i, command in enumerate(commands)
    ]
    script.append({"text": "done", "stop": "end_turn"})
    model = RecordingModel(script)
    agent = Agent(
        model=model,
        tools=[tool],
        hooks=[RoleActivityRecorder("developer[S-1]", ledger)],
        callback_handler=None,
    )
    agent("go")
    return model


def _results(ledger: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        e
        for e in read_trace(ledger)
        if e.get("node") == "tool" and e.get("phase") == "result" and e.get("tool") == "bash"
    ]


def _answers(model: RecordingModel) -> list[dict[str, Any]]:
    """Every `toolResult` the model was sent, in order."""
    return [
        block["toolResult"]
        for message in model.calls[-1]["messages"]
        for block in message["content"]
        if "toolResult" in block
    ]


def test_host_results_carry_the_exit_code_and_ok_follows_it(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    model = _run(
        build_bash_tool(work),
        ["echo fine", "echo warned >&2", "ls /nonexistent-path-xyz", "exit 7"],
        ledger,
    )
    events = _results(ledger)
    assert [e.get(EXIT_CODE_KEY) for e in events] == [0, 0, 2, 7]
    # Judged on the exit code, as the sandbox shell's are: stderr on a zero exit is ok.
    assert [e["ok"] for e in events] == [True, True, False, False]
    # What the model reads is the text alone (the key sits beside `content`, where the provider's
    # request formatter drops it - `sandbox_shell`'s arrangement).
    answers = _answers(model)
    assert answers[0]["content"] == [{"text": "fine\n"}]
    assert answers[2]["content"][0]["text"].startswith("`ls /nonexistent-path-xyz` failed (exit 2)")
    assert all(answer["status"] == "success" for answer in answers)


def test_contained_results_carry_the_exit_code_too(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    codes = iter([0, 3])

    def runner(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        return processes.completed(argv, next(codes), "out", "")

    tool = build_bash_tool(tmp_path, exec_argv=lambda c: ["exec", c], runner=runner)
    _run(tool, ["make", "make check"], ledger)
    assert [e.get(EXIT_CODE_KEY) for e in _results(ledger)] == [0, 3]


def test_a_command_that_did_not_finish_carries_no_exit_code(tmp_path: Path) -> None:
    """There is none to report; the text says so."""
    ledger = _ledger(tmp_path)

    def runner(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        raise processes.timed_out(argv, 1)

    tool = build_bash_tool(tmp_path, exec_argv=lambda c: ["exec", c], runner=runner)
    model = _run(tool, ["sleep 9999"], ledger)
    (event,) = _results(ledger)
    assert EXIT_CODE_KEY not in event
    assert "did not finish" in _answers(model)[0]["content"][0]["text"]
