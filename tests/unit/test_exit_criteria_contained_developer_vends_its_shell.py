"""A contained building kind vends its shell.

The SDK registers only the tools a sandbox *vends*, and `strands.sandbox.NotASandboxLocalEnvironment`
vends none. `roles/sandbox.LocalSandbox` vends the two sandbox tools, running them as local processes in
the mounted workspace, and `agent_main` refuses any building kind - the integration pass
(`developer[integration]`, agent directory `role-integration-1`), a story child, the whole-run Developer,
the test preflight - that could not hold them. No docker, no Bedrock: the shell is `sh`, the agent is
real.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from strands import Agent
from strands.sandbox.base import Sandbox
from strands.sandbox.errors import SandboxTimeoutError
from strands.sandbox.not_a_sandbox_local_environment import NotASandboxLocalEnvironment

from autonomous_agent import agent_main
from autonomous_agent.agent_main import DeveloperWithoutShell, build_agent, local_ledger, run_agent
from autonomous_agent.agent_protocol import KIND_ROLE, TRACE_FILE, AgentSpec, read_agent_output
from autonomous_agent.config import INTEGRATION_LABEL
from autonomous_agent.roles.factory import SANDBOX_TOOLS
from autonomous_agent.roles.sandbox import SANDBOX_WORKING_DIR, LocalSandbox
from tests.unit.test_agent_main import FakeAgent, FakeClient, _launch, _settings

ROOT = Path(__file__).resolve().parents[2]
INTEGRATION = AgentSpec(kind=KIND_ROLE, role="developer", label=INTEGRATION_LABEL)
OPERATOR_DOCS = ("README.md", "docs/gotchas.md", "docs/architecture.md")


def _sandbox(tmp_path: Path) -> LocalSandbox:
    return LocalSandbox(working_dir=str(tmp_path))


def _run(coro: Any) -> Any:
    return asyncio.run(coro)


# --- the sandbox vends its tools ------------------------------------------------------------------


def test_local_sandbox_vends_the_two_sandbox_tools(tmp_path: Path) -> None:
    """The SDK registers exactly what a sandbox vends."""
    sandbox = _sandbox(tmp_path)
    assert isinstance(sandbox, Sandbox)
    tools = sandbox.get_tools()
    assert {t.tool_name for t in tools} == set(SANDBOX_TOOLS)
    # The location sentence names the local working directory, not a container.
    shell = next(t for t in tools if t.tool_name == "sandbox_shell")
    editor = next(t for t in tools if t.tool_name == "sandbox_file_editor")
    assert str(tmp_path) in shell.tool_spec["description"]
    assert str(tmp_path) in editor.tool_spec["description"]
    assert "container" not in shell.tool_spec["description"].lower().replace("this container", "")
    # A real Agent holds both; the SDK's "not a sandbox" holds neither.
    assert set(SANDBOX_TOOLS) <= set(
        Agent(tools=[], sandbox=sandbox, callback_handler=None).tool_names
    )
    bare = Agent(tools=[], sandbox=NotASandboxLocalEnvironment(), callback_handler=None)
    assert not set(SANDBOX_TOOLS) & set(bare.tool_names)


def test_sandbox_shell_runs_locally_in_the_working_directory(tmp_path: Path) -> None:
    sandbox = _sandbox(tmp_path)
    result = _run(sandbox.execute("echo hi; pwd; exit 3"))
    assert result.exit_code == 3
    assert "hi" in result.stdout and str(tmp_path.resolve()) in result.stdout
    sub = tmp_path / "sub"
    sub.mkdir()
    assert _run(sandbox.execute("pwd", cwd=str(sub))).stdout.strip() == str(sub.resolve())
    assert _run(sandbox.execute('printf "%s" "$AA_PROBE"', env={"AA_PROBE": "x y"})).stdout == "x y"
    failed = _run(sandbox.execute("echo oops >&2; exit 1"))
    assert failed.exit_code == 1 and "oops" in failed.stderr


def test_sandbox_shell_kills_a_command_past_the_timeout(tmp_path: Path) -> None:
    sandbox = _sandbox(tmp_path)
    started = time.monotonic()
    with pytest.raises(SandboxTimeoutError):
        _run(sandbox.execute("sleep 30", timeout=0.5))
    assert time.monotonic() - started < 10, "the process group is killed, not waited for"
    # No per-call timeout → the sandbox's default (the Executer's execution timeout) applies.
    bounded = LocalSandbox(working_dir=str(tmp_path), default_timeout_s=0.5)
    started = time.monotonic()
    with pytest.raises(SandboxTimeoutError):
        _run(bounded.execute("sleep 30"))
    assert time.monotonic() - started < 10
    # And the same command inside its budget completes.
    assert _run(bounded.execute("sleep 0.05; echo done")).stdout.strip() == "done"


def test_files_round_trip_under_the_working_directory(tmp_path: Path) -> None:
    sandbox = _sandbox(tmp_path)
    path = str(tmp_path / "notes" / "a.txt")
    payload = "hello ✓ résumé\n".encode()
    _run(sandbox.write_file(path, payload))
    assert _run(sandbox.read_file(path)) == payload
    assert "a.txt" in {f.name for f in _run(sandbox.list_files(str(tmp_path / "notes")))}
    _run(sandbox.remove_file(path))
    assert not Path(path).exists()
    with pytest.raises(FileNotFoundError):
        _run(sandbox.read_file(path))


# --- the building kinds hold the tools ----------------------------------------------------------


def _real_integration(seen: dict[str, Any]) -> Any:
    """A roles builder that returns a REAL Agent for the integration pass, holding whatever the sandbox vends."""

    def builder(settings: Any, **kwargs: Any) -> Any:
        seen.update(kwargs)
        return SimpleNamespace(
            integration=Agent(tools=[], sandbox=kwargs["sandbox"], callback_handler=None)
        )

    return builder


def test_the_integration_pass_is_built_with_both_sandbox_tools_and_records_them(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path, AA_IMPLEMENT_CODE="true")
    agent_dir = tmp_path / "agents" / "role-integration-1"
    agent_dir.mkdir(parents=True)
    ledger = local_ledger(agent_dir, {"run_id": "r-258"})
    seen: dict[str, Any] = {}
    agent = build_agent(INTEGRATION, settings, [], ledger, roles_builder=_real_integration(seen))
    # The default factory is the product's LocalSandbox, in /workspace, bounded by the run's timeout.
    assert isinstance(seen["sandbox"], LocalSandbox)
    assert seen["sandbox"].working_dir == SANDBOX_WORKING_DIR
    assert seen["sandbox"].default_timeout_s == settings.execution_timeout_seconds
    assert isinstance(agent_main._local_sandbox(settings), LocalSandbox)
    assert set(SANDBOX_TOOLS) <= set(agent.tool_names)
    # One trace event names what the Executer holds.
    events = [json.loads(line) for line in (agent_dir / TRACE_FILE).read_text().splitlines()]
    tools_events = [e for e in events if e.get("node") == "agent" and e.get("phase") == "tools"]
    assert len(tools_events) == 1 and tools_events[0]["role"] == INTEGRATION_LABEL
    assert set(SANDBOX_TOOLS) <= set(tools_events[0]["tools"])
    assert tools_events[0]["tools"] == sorted(tools_events[0]["tools"])


def test_a_shell_less_integration_pass_is_refused_before_any_model_call(tmp_path: Path) -> None:
    settings = _settings(tmp_path, AA_IMPLEMENT_CODE="true")
    agent_dir = _launch(tmp_path, INTEGRATION, settings)
    agent = FakeAgent(None, tool_names=["list_repositories", "search_code", "IntegrationReport"])
    output = run_agent(
        agent_dir,
        env={},
        roles_builder=lambda s, **kw: SimpleNamespace(integration=agent),
        client_factory=lambda s, e: FakeClient(),
        sandbox_factory=lambda s: NotASandboxLocalEnvironment(),
    )
    assert not output.ok
    assert output.failure.startswith(
        f"DeveloperWithoutShell: {INTEGRATION_LABEL} built without a shell"
    )
    assert "sandbox_shell" in output.failure and "sandbox_file_editor" in output.failure
    assert agent.calls == [], "refused before any model call"
    assert read_agent_output(agent_dir) == output
    # `build_agent` raises it; an Executer holding the two tools is accepted whatever vended them.
    with pytest.raises(DeveloperWithoutShell, match="sandbox tools missing"):
        build_agent(
            INTEGRATION,
            settings,
            [],
            {},
            roles_builder=lambda s, **kw: SimpleNamespace(
                integration=FakeAgent(None, tool_names=[])
            ),
            sandbox_factory=lambda s: NotASandboxLocalEnvironment(),
        )
    accepted = FakeAgent(None, tool_names=[*sorted(SANDBOX_TOOLS), "IntegrationReport"])
    built = build_agent(
        INTEGRATION,
        settings,
        [],
        {},
        roles_builder=lambda s, **kw: SimpleNamespace(integration=accepted),
        sandbox_factory=lambda s: NotASandboxLocalEnvironment(),
    )
    assert built is accepted
    # An authority role is never checked for a shell.
    plain = FakeAgent(None, tool_names=[])
    built = build_agent(
        AgentSpec(kind=KIND_ROLE, role="business", label="business"),
        settings,
        [],
        {},
        roles_builder=lambda s, **kw: SimpleNamespace(business=plain),
        sandbox_factory=lambda s: pytest.fail("no sandbox for an authority role"),
    )
    assert built is plain


# --- the documents --------------------------------------------------------------------------------


def test_the_documents_carry_the_bracket() -> None:
    for rel in OPERATOR_DOCS:
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "LocalSandbox" in text, rel
        assert "build.sh" in text, rel
    design = (ROOT / ".sdd" / "DESIGN.md").read_text(encoding="utf-8")
    r6 = next(
        l
        for l in design.splitlines()
        if l.startswith("- **R6 — The Executer** runs inside `aa-executer`")
    )
    assert "LocalSandbox" in r6 and "AA-258" in r6
    assert "## Feature: Contained Executer vends its shell" in design


# --- every check together -------------------------------------------------------------------------


def test_exit_criteria_contained_developer_vends_its_shell(tmp_path: Path) -> None:
    """(1) LocalSandbox vends exactly SANDBOX_TOOLS and a real Agent registers them; (2) a shell command
    runs in the working directory with its exit code and is killed past the timeout; (3) files round-trip;
    (4) the Executer built through build_agent holds both tools and its trace names them; (5) a sandbox
    that vends nothing is refused before any model call with a named failure; (6) the documents name
    `LocalSandbox` and the owed rebuild."""
    for i, check in enumerate(
        (
            test_local_sandbox_vends_the_two_sandbox_tools,
            test_sandbox_shell_runs_locally_in_the_working_directory,
            test_sandbox_shell_kills_a_command_past_the_timeout,
            test_files_round_trip_under_the_working_directory,
            test_the_integration_pass_is_built_with_both_sandbox_tools_and_records_them,
            test_a_shell_less_integration_pass_is_refused_before_any_model_call,
        ),
        start=1,
    ):
        sub = tmp_path / f"c{i}"
        sub.mkdir()
        check(sub)
    test_the_documents_carry_the_bracket()
