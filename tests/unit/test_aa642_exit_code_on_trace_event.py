"""The shell's exit code is on the `tool`/`result` trace event, and the dump's
`tool_errors.by_kind` splits a shell failure into `non_zero_exit` and `stderr_only`.

`make_exit_shell` puts the code on the tool result beside `content`; the recorder judges `ok` on it
and writes it on the event, so a flagged shell result is told from any other.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from autonomous_agent.activity import EXIT_CODE_KEY, RoleActivityRecorder
from autonomous_agent.harness.flow_facts import _trace
from autonomous_agent.ledger import read_trace


def _event(name: str, result: Any) -> Any:
    return SimpleNamespace(tool_use={"name": name, "input": {}}, result=result)


def _shell_result(stdout: str, stderr: str, exit_code: Any = None) -> dict[str, Any]:
    result: dict[str, Any] = {
        "toolUseId": "t-1",
        "status": "success",
        "content": [{"text": json.dumps({"output": stdout, "error": stderr})}],
    }
    if exit_code is not None:
        result[EXIT_CODE_KEY] = exit_code
    return result


def _ledger(tmp_path: Path) -> dict[str, Any]:
    (tmp_path / "run").mkdir(exist_ok=True)
    return {"run_dir": str(tmp_path / "run")}


def _results(ledger: dict[str, Any]) -> list[dict[str, Any]]:
    return [e for e in read_trace(ledger) if e.get("phase") == "result"]


def test_exit_zero_with_stderr_is_ok_and_carries_the_code(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    rec = RoleActivityRecorder("developer[S-1]", ledger)
    rec._after_tool_call(_event("sandbox_shell", _shell_result("42\n", "WARNING hello\n", 0)))
    (event,) = _results(ledger)
    assert event["ok"] is True
    assert event["exit_code"] == 0


def test_a_non_zero_exit_is_on_the_event_beside_the_error(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    rec = RoleActivityRecorder("developer[S-1]", ledger)
    rec._after_tool_call(_event("sandbox_shell", _shell_result("", "boom\n", 2)))
    (event,) = _results(ledger)
    assert event["ok"] is False
    assert event["exit_code"] == 2
    assert "boom" in event["error"]


def test_a_result_without_an_exit_code_writes_no_key(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    rec = RoleActivityRecorder("developer[S-1]", ledger)
    rec._after_tool_call(_event("file_editor", {"status": "success", "content": [{"text": "ok"}]}))
    rec._after_tool_call(
        _event("sandbox_shell", _shell_result("x\n", "", True))
    )  # a bool is no code
    rec._after_tool_call(_event("sandbox_shell", object()))
    assert all("exit_code" not in event for event in _results(ledger))


def test_the_dump_splits_shell_errors_by_exit_code(tmp_path: Path) -> None:
    x_dir = tmp_path / "task-x-1"

    def result(tool: str, ok: bool, **extra: Any) -> dict[str, Any]:
        return {
            "node": "tool",
            "phase": "result",
            "role": "developer[S-1]",
            "tool": tool,
            "ok": ok,
            **extra,
        }

    rows = [
        result("sandbox_shell", False, exit_code=1),
        result("sandbox_shell", False, exit_code=127),
        result("sandbox_shell", False),
        result("sandbox_shell", True, exit_code=0),
        result("file_editor", False),
    ]
    x_dir.mkdir(parents=True)
    (x_dir / "trace.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    trace = _trace(x_dir)
    assert trace is not None
    assert trace["tool_errors"]["count"] == 4
    assert trace["tool_errors"]["by_kind"] == {
        "non_zero_exit": 2,
        "stderr_only": 1,
        "file_editor": 1,
    }
    # A trace that records no exit code at all cannot split: `shell`.
    old = [result("sandbox_shell", False), result("sandbox_shell", True)]
    (x_dir / "trace.jsonl").write_text("".join(json.dumps(r) + "\n" for r in old))
    earlier = _trace(x_dir)
    assert earlier is not None
    assert earlier["tool_errors"]["by_kind"] == {"shell": 1}
