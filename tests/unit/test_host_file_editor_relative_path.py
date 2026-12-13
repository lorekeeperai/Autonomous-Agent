"""The Developer's `file_editor` writes where its sandbox is, so the Guardrail
anchors it there.

The SDK's `file_editor` is *sandbox-routed* - it
writes through `tool_context.agent.sandbox` - and a sandboxed Developer's agent holds the run
container's `DockerSandbox`, so the call runs in the container. A relative path anchored to the
host workspace would have the container `mkdir -p` a host path under its read-only root
(`OSError - mkdir: cannot create directory '/home/ec2-user': Read-only file system`). These tests
use a stand-in container (one writable
mount at `/workspace`, read-only elsewhere) and the Guardrail `build_developer` actually wires.
"""

from __future__ import annotations

import asyncio
import posixpath
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

import pytest
from strands import Agent
from strands.hooks import BeforeToolCallEvent
from strands.models.bedrock import BedrockModel
from strands.sandbox.base import Sandbox
from strands.sandbox.errors import SandboxPathNotFoundError
from strands.sandbox.types import ExecutionResult, FileInfo

# Private on purpose, as in `test_sandbox_wiring.py`: these are the SDK editor's own handlers, so the
# test drives the exact code a `file_editor` call runs.
from strands.vended_tools.file_editor.file_editor import _handle_create, _handle_view

from autonomous_agent.config import Settings
from autonomous_agent.guardrails.hooks import Guardrail, GuardrailViolation
from autonomous_agent.roles.factory import WRITE_TOOL, build_developer
from autonomous_agent.roles.sandbox import SANDBOX_WORKING_DIR, LocalSandbox

RELATIVE = "scratch/central-ledger/src/migrations/961100_quotePrice.js"


class _Container(Sandbox):
    """A run container in miniature: `/workspace` is a bind mount of `mount`, everything else is the
    image's read-only root - the shape of a run container, without a daemon."""

    def __init__(self, mount: Path) -> None:
        self.mount = mount

    def _host(self, path: str) -> Path | None:
        if path == SANDBOX_WORKING_DIR or path.startswith(SANDBOX_WORKING_DIR + "/"):
            return self.mount / posixpath.relpath(path, SANDBOX_WORKING_DIR)
        return None

    async def execute_streaming(  # type: ignore[override]
        self, command: str, **kwargs: Any
    ) -> AsyncGenerator[ExecutionResult]:
        yield ExecutionResult(exit_code=1, stdout="", stderr="not used")

    async def execute_code_streaming(  # type: ignore[override]
        self, code: str, language: str, **kwargs: Any
    ) -> AsyncGenerator[ExecutionResult]:
        yield ExecutionResult(exit_code=1, stdout="", stderr="not used")

    async def read_file(self, path: str, **kwargs: Any) -> bytes:
        host = self._host(path)
        if host is None or not host.is_file():
            raise SandboxPathNotFoundError(path)
        return host.read_bytes()

    async def write_file(self, path: str, content: bytes, **kwargs: Any) -> None:
        host = self._host(path)
        if host is None:
            top = "/" + path.lstrip("/").split("/")[0]
            raise OSError(f"mkdir: cannot create directory ‘{top}’: Read-only file system")
        host.parent.mkdir(parents=True, exist_ok=True)
        host.write_bytes(content)

    async def remove_file(self, path: str, **kwargs: Any) -> None:
        raise NotImplementedError

    async def list_files(self, path: str, **kwargs: Any) -> list[FileInfo]:
        host = self._host(path)
        if host is None or not host.is_dir():
            raise SandboxPathNotFoundError(path)
        return [FileInfo(name=p.name, is_dir=p.is_dir()) for p in host.iterdir()]


def _settings(tmp_path: Path) -> Settings:
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_RUNS_DIR": str(tmp_path / "runs-dir"),
            "AA_AUTHORITY_MODEL": "a",
            "AA_IMPLEMENTER_MODEL": "i",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_IMPLEMENT_CODE": "1",
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
        }
    )


def _guardrail_of(agent: Agent) -> Guardrail:
    entries = agent.hooks._registered_callbacks.get(BeforeToolCallEvent, [])  # type: ignore[attr-defined]
    guards = [
        provider
        for entry in entries
        if isinstance(provider := getattr(entry.callback, "__self__", None), Guardrail)
    ]
    assert len(guards) == 1, guards
    return guards[0]


def _child(tmp_path: Path, workspace: Path, sandbox: Sandbox | None) -> Agent:
    """A story child as `build_developer` builds it."""
    return build_developer(
        settings=_settings(tmp_path),
        model=BedrockModel(model_id="i", region_name="us-east-1"),
        lorekeeper_tools=[],
        workspace=workspace,
        story="S-1",
        soft_guardrail=True,
        sandbox=sandbox,
    )


def _layout(tmp_path: Path) -> Path:
    """The host trial root (the ledger's workspace), mounted into the container at `/workspace`."""
    workspace = tmp_path / "wt-x-1"
    (workspace / "scratch" / "central-ledger" / "src" / "migrations").mkdir(parents=True)
    return workspace


def _create(sandbox: Sandbox, guard: Guardrail, path: str, text: str = "x") -> str:
    arguments = guard.check_call(WRITE_TOOL.tool_name, {"command": "create", "path": path})
    return asyncio.run(_handle_create(sandbox, arguments["path"], text))


def test_relative_scratch_path_is_anchored_to_the_workspace(tmp_path: Path) -> None:
    """A relative `scratch/<repo>/…` create by a sandboxed child
    lands under the mounted workspace, and the Guardrail hands the tool the container path."""
    workspace = _layout(tmp_path)
    container = _Container(workspace)
    child = _child(tmp_path, workspace, container)
    guard = _guardrail_of(child)

    # The write tool is sandbox-routed: it reaches the agent's sandbox, which is the container.
    assert WRITE_TOOL.tool_name in child.tool_names and child.sandbox is not None

    arguments = guard.check_call(WRITE_TOOL.tool_name, {"command": "create", "path": RELATIVE})
    assert arguments["path"] == f"{SANDBOX_WORKING_DIR}/{RELATIVE}"
    assert _create(container, guard, RELATIVE, "exports.up = 1\n").startswith(
        "File created successfully"
    )
    assert (workspace / RELATIVE).read_text() == "exports.up = 1\n"


def test_host_absolute_and_container_absolute_paths_reach_the_same_file(tmp_path: Path) -> None:
    """A host-absolute path under the trial root and a container-absolute one both name the
    mounted file; the jail refuses a write outside the workspace in either namespace."""
    workspace = _layout(tmp_path)
    (workspace / "scratch" / "central-ledger" / "a.js").write_text("one\n")
    container = _Container(workspace)
    guard = _guardrail_of(_child(tmp_path, workspace, container))

    for spelling in (
        str(workspace / "scratch" / "central-ledger" / "a.js"),
        f"{SANDBOX_WORKING_DIR}/scratch/central-ledger/a.js",
        "scratch/central-ledger/a.js",
    ):
        arguments = guard.check_call(WRITE_TOOL.tool_name, {"command": "view", "path": spelling})
        assert arguments["path"] == f"{SANDBOX_WORKING_DIR}/scratch/central-ledger/a.js"
        assert "one" in asyncio.run(_handle_view(container, arguments["path"], None))
    # A container-absolute create is admitted (it is inside the mount) and lands in the workspace.
    _create(container, guard, f"{SANDBOX_WORKING_DIR}/scratch/central-ledger/b.js")
    assert (workspace / "scratch" / "central-ledger" / "b.js").is_file()
    # The jail still refuses a write outside the workspace, in either namespace.
    for outside in ("/etc/passwd", str(tmp_path / "elsewhere.js"), "../escape.js"):
        with pytest.raises(GuardrailViolation, match="outside the run workspace"):
            guard.check_call(WRITE_TOOL.tool_name, {"command": "create", "path": outside})


def test_an_unsandboxed_or_local_sandbox_writer_keeps_host_anchoring(tmp_path: Path) -> None:
    """No container namespace, no translation: without a sandbox the editor runs on the host
    (`NotASandboxLocalEnvironment`), and a `LocalSandbox` runs in this process's own filesystem."""
    workspace = _layout(tmp_path)
    for sandbox in (None, LocalSandbox(SANDBOX_WORKING_DIR)):
        guard = _guardrail_of(_child(tmp_path, workspace, sandbox))
        assert guard.check_call(WRITE_TOOL.tool_name, {"command": "create", "path": RELATIVE}) == {
            "command": "create",
            "path": str(workspace.resolve() / RELATIVE),
        }


def test_exit_criteria_host_file_editor_relative_path(tmp_path: Path) -> None:
    """The same create through the same wiring writes the file, and a host path handed to the
    container produces the read-only error text."""
    workspace = _layout(tmp_path)
    container = _Container(workspace)
    guard = _guardrail_of(_child(tmp_path, workspace, container))
    # Host anchoring, reproduced: the host path handed to the container is refused as read-only.
    with pytest.raises(OSError, match="Read-only file system"):
        asyncio.run(_handle_create(container, str(workspace.resolve() / RELATIVE), "x"))
    # The wired Guardrail: the same relative create succeeds and the file is on the host workspace.
    assert _create(container, guard, RELATIVE).startswith("File created successfully")
    assert (workspace / RELATIVE).is_file()
