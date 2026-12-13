"""The shell tool's result states a non-zero exit status in the content the model
reads - `[exit N]`, the first line of `error` - and nothing for exit 0; the tool's description says so
and the toolchain note does not leave printing the status to the role.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from autonomous_agent.activity import EXIT_CODE_KEY, _is_error_result
from autonomous_agent.context_bounds import SHELL_STDERR_MAX_CHARS, compact_shell_result
from autonomous_agent.nodes.test_preflight import NODE_TEST_PREFLIGHT_PROMPT
from autonomous_agent.roles.factory import _developer_build_steps, integration_brief
from autonomous_agent.roles.sandbox import (
    SHELL_EXIT_SENTENCE,
    BuildLockedSandbox,
    LocalSandbox,
    exit_status_line,
)
from autonomous_agent.toolchain import NODE, NODE_STATUS_SENTENCE


def _shell(sandbox: Any) -> Any:
    return next(t for t in sandbox.get_tools() if t.tool_name == "sandbox_shell")


def _call(sandbox: Any, command: str) -> dict[str, Any]:
    result: dict[str, Any] = asyncio.run(
        _shell(sandbox)._tool_func(command=command, tool_context=None)
    )
    return result


def test_the_form_is_one_short_line_and_nothing_for_zero() -> None:
    assert exit_status_line(3) == "[exit 3]"
    assert exit_status_line(137) == "[exit 137]"
    assert exit_status_line(0) == ""


def test_a_non_zero_status_is_in_the_text_the_model_reads(tmp_path: Path) -> None:
    sandbox = LocalSandbox(working_dir=str(tmp_path))
    failed = _call(sandbox, "echo out; echo warn >&2; exit 3")
    payload = json.loads(failed["content"][0]["text"])
    # Exactly the two keys the shell compaction reads; the status leads `error`.
    assert payload == {"output": "out\n", "error": "[exit 3]\nwarn\n"}
    assert failed[EXIT_CODE_KEY] == 3 and _is_error_result(failed) is True
    silent = _call(sandbox, "exit 1")
    assert json.loads(silent["content"][0]["text"]) == {"output": "", "error": "[exit 1]"}
    killed = _call(sandbox, "timeout -s KILL 1 sleep 30")
    assert json.loads(killed["content"][0]["text"])["error"].startswith("[exit 137]")


def test_exit_zero_adds_nothing(tmp_path: Path) -> None:
    sandbox = LocalSandbox(working_dir=str(tmp_path))
    passed = _call(sandbox, "echo out; echo warn >&2")
    assert json.loads(passed["content"][0]["text"]) == {"output": "out\n", "error": "warn\n"}
    quiet = _call(sandbox, "true")
    assert json.loads(quiet["content"][0]["text"]) == {"output": "", "error": ""}


def test_the_status_survives_the_compaction_of_a_long_stderr(tmp_path: Path) -> None:
    sandbox = LocalSandbox(working_dir=str(tmp_path))
    noisy = _call(
        sandbox,
        f"i=0; while [ $i -lt {SHELL_STDERR_MAX_CHARS // 10} ]; do "
        "echo 0123456789 >&2; i=$((i+1)); done; exit 2",
    )
    compacted = json.loads(compact_shell_result(noisy["content"][0]["text"]))
    assert compacted["error"].startswith("[exit 2]\n")
    assert len(compacted["error"]) < len(json.loads(noisy["content"][0]["text"])["error"])


def test_the_tool_says_where_the_status_is_once(tmp_path: Path) -> None:
    assert "`[exit N]`" in SHELL_EXIT_SENTENCE and len(SHELL_EXIT_SENTENCE.split()) <= 25
    local = LocalSandbox(working_dir=str(tmp_path))
    assert str(_shell(local).tool_spec["description"]).count(SHELL_EXIT_SENTENCE) == 1
    # A wrapper re-vends the inner tool's description: the sentence is not said twice.
    wrapped = BuildLockedSandbox(local, lock_path=None, ledger=None, role="developer[S-1]")
    assert str(_shell(wrapped).tool_spec["description"]).count(SHELL_EXIT_SENTENCE) == 1


def test_the_toolchain_note_no_longer_asks_roles_to_print_the_status() -> None:
    sentence = NODE_STATUS_SENTENCE
    assert "`[exit N]`" in sentence and sentence.startswith("Never print the status")
    assert "`exit $rc`" in sentence and "`echo exit=$?`" in sentence
    assert len(sentence.split()) <= 28  # one short sentence
    assert NODE.timeout_sentence.endswith(sentence)
    assert _developer_build_steps("S-1", True, toolchain=NODE).count(sentence) == 1
    assert integration_brief(3, toolchain=NODE).count(sentence) == 1
    assert NODE_TEST_PREFLIGHT_PROMPT.count(sentence) == 1
