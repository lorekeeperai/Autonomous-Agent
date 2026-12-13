"""A shell result's `ok` follows the command's exit code where the sandbox reports one, and a
session's child processes do not inherit the instrumentation.

The SDK's shell tool returns `{"output": stdout, "error": stderr}` and drops the exit code. The
sandboxes vend a shell whose tool result carries the exit code beside the same content, and
`_is_error_result` reads it.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from strands.vended_tools.shell import make_shell

from autonomous_agent.activity import EXIT_CODE_KEY, _is_error_result
from autonomous_agent.roles.sandbox import (
    SHELL_EXIT_SENTENCE,
    BuildLockedSandbox,
    LocalSandbox,
    instrumentation_free_prefix,
    make_exit_shell,
)


def _result(stdout: str, stderr: str, exit_code: Any = None, status: str = "success") -> dict:
    result: dict[str, Any] = {
        "toolUseId": "t-1",
        "status": status,
        "content": [{"text": json.dumps({"output": stdout, "error": stderr})}],
    }
    if exit_code is not None:
        result[EXIT_CODE_KEY] = exit_code
    return result


def test_exit_zero_with_stderr_is_ok() -> None:
    assert _is_error_result(_result("42\n", "WARNING instrumentation says hello\n", 0)) is False


def test_a_non_zero_exit_is_not_ok_even_without_stderr() -> None:
    assert _is_error_result(_result("", "", 1)) is True
    assert _is_error_result(_result("partial\n", "boom\n", 2)) is True


def test_without_an_exit_code_the_current_rule_stands() -> None:
    assert _is_error_result(_result("42\n", "something on stderr\n")) is True
    assert _is_error_result(_result("created\n", "")) is False
    # A bool is not an exit code.
    assert _is_error_result(_result("42\n", "something on stderr\n", True)) is True


def test_an_error_status_outranks_the_exit_code() -> None:
    assert _is_error_result(_result("", "", 0, status="error")) is True


def _shell(sandbox: Any) -> Any:
    return next(t for t in sandbox.get_tools() if t.tool_name == "sandbox_shell")


def _call(tool: Any, command: str) -> dict[str, Any]:
    return asyncio.run(tool._tool_func(command=command, tool_context=None))


@pytest.mark.parametrize("locked", [False, True])
def test_the_vended_shell_reports_the_exit_code_beside_the_same_content(
    tmp_path: Path, locked: bool
) -> None:
    sandbox: Any = LocalSandbox(working_dir=str(tmp_path))
    if locked:
        sandbox = BuildLockedSandbox(sandbox, lock_path=None, ledger=None, role="developer")
    tool = _shell(sandbox)

    noisy = _call(tool, "echo out; echo warn >&2")
    assert noisy["status"] == "success" and noisy[EXIT_CODE_KEY] == 0
    # The content is the SDK's, key for key: what the model and the shell compaction read.
    assert json.loads(noisy["content"][0]["text"]) == {"output": "out\n", "error": "warn\n"}
    assert _is_error_result(noisy) is False

    failed = _call(tool, "exit 3")
    assert failed[EXIT_CODE_KEY] == 3 and _is_error_result(failed) is True


def test_the_shell_keeps_the_sdk_tools_schema(tmp_path: Path) -> None:
    sandbox = LocalSandbox(working_dir=str(tmp_path))
    ours = make_exit_shell(sandbox=sandbox, name="sandbox_shell", description="d").tool_spec
    theirs = make_shell(sandbox=sandbox, name="sandbox_shell", description="d").tool_spec
    assert ours["inputSchema"] == theirs["inputSchema"]
    # The description carries the one sentence on where a non-zero status is stated.
    assert ours["name"] == theirs["name"]
    assert ours["description"] == f"{theirs['description']} {SHELL_EXIT_SENTENCE}"


def test_the_prefix_drops_the_instrumentation_and_nothing_else() -> None:
    prefix = instrumentation_free_prefix(
        {
            "OTEL_PYTHON_DISTRO": "x",
            "OTEL_SERVICE_NAME": "y",
            "AGENT_OBSERVABILITY_ENABLED": "true",
            "PYTHONPATH": "/site/opentelemetry/instrumentation/auto_instrumentation:/opt/lib",
            "HOME": "/home/agent",
            "OTEL_bad name": "skipped",
        }
    )
    assert prefix.startswith(
        "unset AGENT_OBSERVABILITY_ENABLED OTEL_PYTHON_DISTRO OTEL_SERVICE_NAME; "
    )
    assert "export PYTHONPATH=/opt/lib; " in prefix
    assert "HOME" not in prefix and "bad name" not in prefix
    only = instrumentation_free_prefix({"PYTHONPATH": "/x/opentelemetry/auto_instrumentation"})
    assert only == "unset PYTHONPATH; "
    assert instrumentation_free_prefix({"HOME": "/h", "PYTHONPATH": "/opt/lib"}) == ""


def test_a_session_child_process_does_not_inherit_the_instrumentation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OTEL_PYTHON_DISTRO", "a_distro")
    monkeypatch.setenv("PYTHONPATH", "/nowhere/opentelemetry/auto_instrumentation:/opt/lib")
    monkeypatch.setenv("AA_KEPT", "kept")
    sandbox = LocalSandbox(working_dir=str(tmp_path))
    out = asyncio.run(
        sandbox.execute('echo "${OTEL_PYTHON_DISTRO-unset} ${PYTHONPATH-unset} $AA_KEPT"')
    ).stdout
    assert out.strip() == "unset /opt/lib kept"
