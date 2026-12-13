"""Editor paths are normalised; a directory is not a write target.

The SDK editor's `_validate_path` refuses any `..` segment ("path traversal is not allowed"), so a path
such as `/workspace/../home/agent/.cache/aa-work/<inv>/child-S-1-1/<module>/File.java`, whose normal
form is ordinary, would cost a turn. The Guardrail rewrites the path to `posixpath.normpath` before its
own anchor/scope checks, which then judge the normal form. `ChunkedWrite.write_file` of a directory
refuses with a message naming the path.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent import activity
from autonomous_agent.guardrails.hooks import Guardrail, GuardrailViolation
from autonomous_agent.ledger import read_trace
from autonomous_agent.roles.sandbox import WRITE_CHUNK_CHARS, LocalSandbox

SANDBOX = {"sandbox_shell", "sandbox_file_editor"}
RECORDED = "/workspace/../home/agent/.cache/aa-work/inv-1/child-S-1-1/module/src/File.java"


def _ledger(tmp_path: Path, role: str) -> dict[str, Any]:
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    return {"run_dir": str(run), activity.ACTIVITY_KEY: {role: {activity.TOOL_CALLS_ATTEMPTED: 3}}}


def _normalised_events(ledger: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        e
        for e in read_trace(ledger)
        if e.get("node") == "guardrail" and e.get("phase") == "path_normalised"
    ]


def test_container_editor_path_normalised_before_the_tool_runs(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, "developer[S-1]")
    guard = Guardrail(
        role="developer[S-1]",
        allowed_tools=set(SANDBOX),
        workspace=Path("/workspace"),
        container_tools=set(SANDBOX),
        ledger=ledger,
    )
    event = SimpleNamespace(
        tool_use={
            "name": "sandbox_file_editor",
            "input": {"command": "create", "path": RECORDED, "file_text": "x"},
        },
        cancel_tool=False,
    )
    guard._before_tool_call(event)  # type: ignore[arg-type]
    expected = "/home/agent/.cache/aa-work/inv-1/child-S-1-1/module/src/File.java"
    assert event.tool_use["input"]["path"] == expected
    assert event.tool_use["input"]["file_text"] == "x"
    assert not event.cancel_tool
    events = _normalised_events(ledger)
    assert len(events) == 1
    assert events[0]["role"] == "developer[S-1]"
    assert events[0]["tool"] == "sandbox_file_editor"
    assert events[0]["from"] == RECORDED and events[0]["to"] == expected


def test_relative_container_path_with_dotdot_is_normalised_after_anchoring() -> None:
    guard = Guardrail(
        role="developer[S-1]",
        allowed_tools=set(SANDBOX),
        workspace=Path("/workspace"),
        container_tools=set(SANDBOX),
        container_root="/workspace",
    )
    out = guard.check_call("sandbox_file_editor", {"command": "view", "path": "a/../b/c.txt"})
    assert out["path"] == "/workspace/b/c.txt"
    out = guard.check_call("sandbox_file_editor", {"command": "view", "path": "../sibling/c.txt"})
    assert out["path"] == "/sibling/c.txt"


def test_clean_path_untouched_and_unlogged(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, "developer[S-1]")
    guard = Guardrail(
        role="developer[S-1]",
        allowed_tools=set(SANDBOX),
        workspace=Path("/workspace"),
        container_tools=set(SANDBOX),
        ledger=ledger,
    )
    args = {"command": "view", "path": "/workspace/src/A.java"}
    assert guard.check_call("sandbox_file_editor", args) is args
    # `..` as part of a name is not a segment.
    named = {"command": "view", "path": "/workspace/a..b/c..txt"}
    assert guard.check_call("sandbox_file_editor", named) is named
    assert _normalised_events(ledger) == []


def test_host_editor_scope_judges_the_normalised_path(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    guard = Guardrail(role="developer[S-1]", allowed_tools={"file_editor"}, workspace=work)
    inside = f"/elsewhere/..{work}/src/A.java"
    out = guard.check_call("file_editor", {"command": "create", "path": inside, "file_text": ""})
    assert out["path"] == str(work / "src" / "A.java")
    with pytest.raises(GuardrailViolation):
        guard.check_call(
            "file_editor", {"command": "create", "path": f"{work}/../outside.txt", "file_text": ""}
        )


def test_sandbox_routed_editor_normalised_and_outside_scope_still_refused(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    guard = Guardrail(
        role="developer[S-1]",
        allowed_tools={"file_editor"},
        workspace=work,
        container_root="/workspace",
        sandbox_routed_tools={"file_editor"},
    )
    out = guard.check_call("file_editor", {"command": "view", "path": "/workspace/sub/../A.java"})
    assert out["path"] == "/workspace/A.java"
    with pytest.raises(GuardrailViolation):
        guard.check_call("file_editor", {"command": "view", "path": "/workspace/../etc/passwd"})


@pytest.mark.parametrize("size", [8, WRITE_CHUNK_CHARS])
def test_chunked_write_refuses_a_directory_path(tmp_path: Path, size: int) -> None:
    target = tmp_path / "module"
    target.mkdir()
    sandbox = LocalSandbox(working_dir=str(tmp_path))
    with pytest.raises(IsADirectoryError, match="is a directory; give the file's path") as info:
        asyncio.run(sandbox.write_file(str(target), b"x" * size))
    assert str(target) in str(info.value)
    assert target.is_dir() and list(target.iterdir()) == []


def test_chunked_write_of_a_file_still_works(tmp_path: Path) -> None:
    sandbox = LocalSandbox(working_dir=str(tmp_path))
    target = tmp_path / "new" / "f.txt"
    asyncio.run(sandbox.write_file(str(target), b"hello\n"))
    assert target.read_bytes() == b"hello\n"
