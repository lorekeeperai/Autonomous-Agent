"""A command line that prints its command's exit status carries that status.

`timeout -s KILL 60 <test run> > log 2>&1; echo exit=$?` exits 0 whatever the run did: the shell's
status is the echo's. The shell tool reads the status the line printed
(`build_commands.masked_exit`) and puts it on the tool result beside `exit_code`
(`activity.MASKED_EXIT_KEY`); the recorder writes it on the event and judges `ok` on it. The
content the model reads is not changed by it.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent.activity import (
    EXIT_CODE_KEY,
    MASKED_EXIT_KEY,
    RoleActivityRecorder,
    _is_error_result,
)
from autonomous_agent.build_commands import masked_exit
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.test_preflight import NODE_TEST_PREFLIGHT_PROMPT
from autonomous_agent.roles.factory import _developer_build_steps, integration_brief
from autonomous_agent.roles.sandbox import LocalSandbox
from autonomous_agent.toolchain import MAVEN, NODE, NODE_STATUS_SENTENCE


@pytest.mark.parametrize(
    ("command", "stdout", "status"),
    [
        ("run-tests > /tmp/t.log 2>&1; echo exit=$?", "exit=137\n", 137),
        ('run-tests > /tmp/t.log 2>&1; echo "exit=$?"; tail -5 /tmp/t.log', "exit=1\nlast\n", 1),
        ("run-tests; echo exit=$?", "all good\nexit=0\n", 0),
        ("run-tests; echo $?", "noise\n2\n", 2),
        ('run-tests; echo "$?"', "0\n", 0),
        ('run-tests; echo "EXIT: $?"', "EXIT: 124\n", 124),
        ('(run-tests > l 2>&1; echo "exit=$?" >> l); tail -3 l', "tests done\nexit=137\n", 137),
        # A loop prints one status per round: the last one that is not zero.
        (
            'for f in a b c; do run-test $f > l 2>&1; echo "$f rc=$? lines=$(wc -l < l)"; done',
            "a rc=0 lines=3\nb rc=1 lines=9\nc rc=0 lines=3\n",
            1,
        ),
    ],
)
def test_the_status_a_line_printed_is_read(command: str, stdout: str, status: int) -> None:
    assert masked_exit(command, stdout) == status


@pytest.mark.parametrize(
    ("command", "stdout"),
    [
        ("run-tests", "exit=1\n"),  # the line prints no status: the output's own text is not one
        ("run-tests > /tmp/t.log 2>&1", ""),
        ("run-tests; echo done", "done\n"),
        ("run-tests; echo exit=$? > /tmp/status", ""),  # printed into a file nothing shows
        ("run-tests; echo $?; ls pkg | wc -l", "0\n17\n"),  # a bare number is read at the end only
        ("run-tests; echo 'exit=$?'", "exit=$?\n"),  # single quotes: no status was printed
        ('run-tests; echo "$f $?"', "a 1\n"),  # no label to find it by, and not the last line
        ("grep -c '$?' notes.txt", "3\n"),
    ],
)
def test_a_line_that_printed_no_status_has_none(command: str, stdout: str) -> None:
    assert masked_exit(command, stdout) is None


def _result(stdout: str, exit_code: int, masked: Any = None) -> dict[str, Any]:
    result: dict[str, Any] = {
        "toolUseId": "t-1",
        "status": "success",
        "content": [{"text": json.dumps({"output": stdout, "error": ""})}],
        EXIT_CODE_KEY: exit_code,
    }
    if masked is not None:
        result[MASKED_EXIT_KEY] = masked
    return result


def test_a_non_zero_masked_status_is_not_ok() -> None:
    assert _is_error_result(_result("exit=137\n", 0, 137)) is True
    assert _is_error_result(_result("exit=0\n", 0, 0)) is False
    assert _is_error_result(_result("exit=1\n", 0)) is False  # a plain command: no status
    assert _is_error_result(_result("exit=1\n", 0, True)) is False  # a bool is no status


def test_a_killed_run_behind_an_echo_carries_its_status_on_the_result_event(
    tmp_path: Path,
) -> None:
    """Through the vended shell and the recorder: the run is killed, the line exits 0."""
    sandbox = LocalSandbox(working_dir=str(tmp_path))
    tool = next(t for t in sandbox.get_tools() if t.tool_name == "sandbox_shell")

    def call(command: str) -> dict[str, Any]:
        return asyncio.run(tool._tool_func(command=command, tool_context=None))

    killed = call("timeout -s KILL 1 sleep 30 > run.log 2>&1; echo exit=$?")
    assert killed[EXIT_CODE_KEY] == 0 and killed[MASKED_EXIT_KEY] == 137
    assert json.loads(killed["content"][0]["text"]) == {"output": "exit=137\n", "error": ""}
    passed = call("true > run.log 2>&1; echo exit=$?")
    assert passed[EXIT_CODE_KEY] == 0 and passed[MASKED_EXIT_KEY] == 0
    plain = call("echo exit=7")
    assert plain[EXIT_CODE_KEY] == 0 and MASKED_EXIT_KEY not in plain

    (tmp_path / "run").mkdir()
    ledger = {"run_dir": str(tmp_path / "run")}
    recorder = RoleActivityRecorder("developer[S-1]", ledger)
    for result in (killed, passed, plain):
        recorder._after_tool_call(
            SimpleNamespace(tool_use={"name": "sandbox_shell", "input": {}}, result=result)
        )
    events = [e for e in read_trace(ledger) if e.get("phase") == "result"]
    assert [(e["ok"], e["exit_code"], e.get("masked_exit")) for e in events] == [
        (False, 0, 137),
        (True, 0, 0),
        (True, 0, None),
    ]


def test_the_toolchain_note_tells_roles_not_to_mask_the_status() -> None:
    sentence = NODE_STATUS_SENTENCE
    assert "`exit $rc`" in sentence and "`echo exit=$?`" in sentence
    assert len(sentence.split()) <= 30
    assert MAVEN.timeout_sentence == ""
    assert NODE.timeout_sentence.endswith(sentence)
    assert _developer_build_steps("S-1", True, toolchain=NODE).count(sentence) == 1
    assert integration_brief(3, toolchain=NODE).count(sentence) == 1
    assert NODE_TEST_PREFLIGHT_PROMPT.count(sentence) == 1
    # the single-tree integration brief carries the sentence too
    assert integration_brief(3).count(sentence) == 1
