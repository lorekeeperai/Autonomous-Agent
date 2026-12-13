"""Arm X's pipeline replaced by recording stand-ins - the roles, the graph, the drive, the MCP
client and the container lifecycle - so `run_arm_x` runs without a model, a daemon or a server."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import pytest

from autonomous_agent.harness.abx_harness import run_arm_x


class _FakeSession:
    """A stand-in for `roles.sandbox.sandbox_session`, recording its own lifecycle.

    Records into a shared list rather than counting, so a test can assert *order* - that the graph
    ran while the container was still up, which is the property a `try/finally` around
    `build_roles` alone would fail to have.
    """

    def __init__(self, events: list[str], sandbox: Any, exit_error: BaseException | None) -> None:
        self.events = events
        self.sandbox = sandbox
        self.exit_error = exit_error

    def __enter__(self) -> Any:
        self.events.append("enter")
        return self.sandbox

    def __exit__(self, *exc: object) -> Literal[False]:
        self.events.append("exit")
        if self.exit_error is not None:
            raise self.exit_error
        return False


@dataclasses.dataclass
class _Recorder:
    """What the stubbed pipeline saw: the container's lifecycle, and how the roles were built."""

    events: list[str] = dataclasses.field(default_factory=list)
    #: One entry per `_sandbox_lifecycle` call: `(settings, ledger, required)`.
    lifecycles: list[tuple[Any, dict[str, Any], bool]] = dataclasses.field(default_factory=list)
    #: One entry per `build_roles` call: its keyword arguments.
    build_roles: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    #: The lifecycle events as they stood when the graph was driven.
    events_at_drive: list[str] = dataclasses.field(default_factory=list)


_SANDBOX_HANDLE = "a-DockerSandbox-stand-in"


def stub_pipeline(monkeypatch: pytest.MonkeyPatch) -> _Recorder:
    """Everything `run_arm_x` reaches that would cost money, a daemon or a server, replaced.

    A plain function so a test module can build its own fixture from it; `stubbed_pipeline` below
    is the fixture over it.

    Patched on the pipeline's own modules rather than on `autonomous_agent.harness.abx_harness`, because `run_arm_x`
    imports them *inside* the function - so this exercises the real import path and fails if
    one of those names is renamed or moved.

    Everything else in `run_arm_x` is the real thing: `arm_x_settings`, `new_run`, the execution
    manifest, the activity totals, the guidance join and the metrics assembly all run for real
    against `tmp_path`.
    """
    import autonomous_agent.cli as cli_mod
    import autonomous_agent.graph as graph_mod
    import autonomous_agent.grounding.lorekeeper as lk_mod
    import autonomous_agent.roles.factory as factory_mod

    rec = _Recorder()

    class _Client:
        """The MCP client `run_arm_x` opens, advertising exactly the tools the check demands."""

        def __enter__(self) -> Any:
            return self

        def __exit__(self, *exc: object) -> Literal[False]:
            return False

        def list_tools_sync(self) -> list[Any]:
            return [SimpleNamespace(tool_name=name) for name in sorted(lk_mod.AUTHORITY_TOOLS)]

    monkeypatch.setattr(lk_mod, "lorekeeper_client", lambda settings: _Client())
    # No *other* MCP servers: `run_arm_x` opens one real `MCPClient` per non-lorekeeper
    # server in the operator's `.mcp.json`, so an `aws-mcp` entry there would make this fixture spawn
    # the proxy over the network and hand its tools to the roles - the tests must see only the stubs.
    from autonomous_agent.harness import abx_harness as harness_mod

    monkeypatch.setattr(harness_mod, "other_mcp_servers", lambda project=None: {})

    def _build_roles(settings: Any, **kwargs: Any) -> Any:
        rec.build_roles.append(kwargs)
        return "roles"

    monkeypatch.setattr(factory_mod, "build_roles", _build_roles)
    monkeypatch.setattr(graph_mod, "build_graph", lambda roles, ledger, settings: "graph")

    async def _drive(graph: Any, prompt: str, ledger: Any, respond: Any) -> None:
        rec.events_at_drive = list(rec.events)

    monkeypatch.setattr(cli_mod, "drive", _drive)

    # `arm_x_settings` reads the ambient environment, so the two sandbox variables are cleared:
    # a developer's shell must not decide what these tests measure.
    monkeypatch.setenv("LOREKEEPER_PYTHON", "/nonexistent/python")
    monkeypatch.delenv("AA_SANDBOX_CONTAINER", raising=False)
    monkeypatch.delenv("AA_SANDBOX_IMAGE", raising=False)
    return rec


@pytest.fixture
def stubbed_pipeline(monkeypatch: pytest.MonkeyPatch) -> _Recorder:
    """The stub as a fixture; see `stub_pipeline`."""
    return stub_pipeline(monkeypatch)


def _lifecycle(
    rec: _Recorder, *, sandbox: Any = _SANDBOX_HANDLE, exit_error: BaseException | None = None
) -> Any:
    """A `_sandbox_lifecycle` stand-in that records every call and every enter/exit."""

    def make(settings: Any, ledger: dict[str, Any], *, required: bool = True) -> Any:
        rec.lifecycles.append((settings, dict(ledger), required))
        return _FakeSession(rec.events, sandbox, exit_error)

    return make


def _one_arm_x(
    tmp_path: Path,
    rec: _Recorder,
    *,
    require_sandbox: bool = True,
    lifecycle: Any = None,
    harvest: Any = None,
) -> tuple[Any, ...]:
    """One `run_arm_x` call against `tmp_path`, with the container lifecycle injected.

    `harvest` is the second injected seam: the per-role usage reader that `activity.py` normally
    provides. Left `None` it resolves to the product's own `activity.usage_by_role`, which against
    these ledgers harvests nothing - correct for the tests that are about the container.
    """
    from autonomous_agent.harness.task import Task

    worktree = tmp_path / "wt"
    worktree.mkdir()
    return run_arm_x(
        Task(id="t", title="t", prompt="do the thing", hypothesis="h"),
        "t-x-1",
        tmp_path / "aa-runs",
        worktree,
        60,
        artifacts_dir=tmp_path / "artifacts",
        require_sandbox=require_sandbox,
        sandbox_lifecycle=lifecycle if lifecycle is not None else _lifecycle(rec),
        harvested_usage=harvest,
    )
