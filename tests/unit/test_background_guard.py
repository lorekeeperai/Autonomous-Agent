"""No backgrounded builds: the `background`
Guardrail rule and the integration pass's wider shell window.

A whole-tree run under `nohup … &` is outside the build lock and outside the shell tool's timeout, its
exit read later from a log. `build_commands.is_background_command` recognises a
simple command that backgrounds a build or test run - `nohup`/`setsid`/`disown` wrapping a build command
(`is_build_command`'s words, a `bash -c '…'` script included) or a top-level `&` (not `&&`, not inside
quotes) after one; `guardrails/hooks.background_violation` names the rule and the alternative, and
`Guardrail.check_call` applies it beside the install rule for every role - soft for the Developer family,
hard elsewhere. A backgrounded non-build command is not refused. The window: the SDK's shell tool
hands the model's `timeout` (120 s by default) straight to
the sandbox, so `roles/sandbox.BuildLockedSandbox` has `max_timeout_s`, the cap on the model's own
argument: `Settings.integration_shell_timeout_s` (`AA_INTEGRATION_SHELL_TIMEOUT`, default 3600) under
`INTEGRATION_LABEL`, `DEFAULT_CHILD_SHELL_TIMEOUT_S` for a story child.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from strands.sandbox.types import ExecutionResult, StreamChunk

from autonomous_agent import activity
from autonomous_agent.build_commands import is_background_command, is_build_command
from autonomous_agent.config import (
    DEFAULT_CHILD_SHELL_TIMEOUT_S,
    DEFAULT_INTEGRATION_SHELL_TIMEOUT_S,
    INTEGRATION_LABEL,
    INTEGRATION_SHELL_TIMEOUT_ENV,
)
from autonomous_agent.guardrails import hooks
from autonomous_agent.guardrails.hooks import (
    RULE_BACKGROUND,
    Guardrail,
    GuardrailViolation,
    background_violation,
)
from autonomous_agent.ledger import new_run, read_trace
from autonomous_agent.roles import factory
from autonomous_agent.roles.factory import build_roles, integration_brief
from autonomous_agent.roles.sandbox import BuildLockedSandbox
from autonomous_agent.toolchain import NODE
from tests.unit.test_roles import (
    _docker_sandbox,
    _guardrail_of,
    _refuse_to_build_a_container,
    _settings,
)

SANDBOX = {"sandbox_shell", "sandbox_file_editor"}
#: An integration pass's backgrounded whole-tree line.
RECORDED_LINE = (
    "cd /workspace && nohup bash -c 'mvn -o -fae test -T 1 > /tmp/fulltree.log 2>&1; "
    'echo "MVN_EXIT=$?" >> /tmp/fulltree.log\' >/dev/null 2>&1 & echo started'
)


def test_is_background_command_recognises_the_recorded_shapes() -> None:
    """The recorded line and every wrapper shape are backgrounded builds; a backgrounded non-build
    command, `&&`, an `&` inside quotes, `2>&1` and a word that merely says `nohup` are not."""
    for command in (
        RECORDED_LINE,
        "mvn -o -fae test &",
        "mvn -o -fae test > /tmp/x.log 2>&1 &",
        "cd /workspace && mvn test&",
        "setsid npm test",
        "setsid mvn -o test > /tmp/x.log 2>&1 < /dev/null",
        "nohup mvn test",
        "nohup mvn -o -fae test > /tmp/x.log 2>&1 &",
        "nohup ./mvnw verify &",
        "cd scratch/x && nohup npm run test:unit > /tmp/x.log 2>&1 &",
        "mvn test & disown",
        "(mvn -o test > /tmp/x.log 2>&1 &)",
        "bash -c 'mvn test' &",
        "nohup sh -c 'cd ts-x && mvn -o test' >/dev/null 2>&1 &",
    ):
        assert is_background_command(command), command
    for command in (
        "mvn -o -fae test",
        "cd /workspace && mvn -o -fae test > /tmp/fulltree.log 2>&1",
        "mvn test && echo ok",
        "mvn -o -q -pl ts-x -am test > /tmp/S-1/test.log 2>&1; echo done",
        "timeout 600 mvn -o test",
        "echo nohup",
        "echo 'mvn test &'",
        "grep -c 'nohup mvn' /tmp/x.log",
        "sleep 5 &",
        "tail -f /tmp/fulltree.log &",
        "nohup sleep 60 &",
        "setsid tail -f /tmp/x.log",
        "ls -la",
        "",
    ):
        assert not is_background_command(command), command
    # The lock's question looks inside the wrapper too (the `bash -c` script hides the word).
    assert is_build_command("nohup mvn test &")
    assert is_build_command(RECORDED_LINE)


def _ledger(tmp_path: Path, *, role: str, attempted: int = 7) -> dict[str, Any]:
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    return {
        "run_dir": str(run),
        activity.ACTIVITY_KEY: {role: {activity.TOOL_CALLS_ATTEMPTED: attempted}},
    }


def _integration(ledger: dict[str, Any] | None = None, **kw: Any) -> Guardrail:
    """The integration pass's shape: the sandbox tools as `container_tools`, soft, bounded at 3, no scope."""
    return Guardrail(
        role=INTEGRATION_LABEL,
        allowed_tools=set(SANDBOX),
        workspace=Path("/workspace"),
        container_tools=set(SANDBOX),
        soft=True,
        max_soft_refusals=3,
        ledger=ledger,
        **kw,
    )


def _event(command: str, tool: str = "sandbox_shell") -> MagicMock:
    event = MagicMock()
    event.cancel_tool = False
    event.tool_use = {"name": tool, "input": {"command": command}}
    return event


def test_the_integration_guard_refuses_a_backgrounded_build_softly_with_rule_background(
    tmp_path: Path,
) -> None:
    """The recorded line is a cancelled call carrying the rule's message - the alternative named, the
    window in seconds - one `refused` event with `rule: background`, the same facts on the guard's
    `Refusal`; the foreground whole-tree run is admitted; a backgrounded `sleep` is admitted; the rule
    applies to every role, so the Architect's hard guard raises the same `rule`; a child's guard refuses
    it before the scope rule."""
    why = background_violation(RECORDED_LINE)
    assert why is not None
    assert "may not background a build or test run" in why
    assert "`nohup … &`" in why and "`setsid`" in why and "a trailing `&`" in why
    assert "run it in the foreground inside the shell's timeout" in why
    assert f"the integration pass's window is {DEFAULT_INTEGRATION_SHELL_TIMEOUT_S} s" in why
    assert "`-pl`/`-am`" in why
    assert background_violation("mvn -o -fae test", 900) is None
    assert background_violation("sleep 5 &") is None
    assert "window is 7200 s" in (background_violation("mvn test &", 7200) or "")

    ledger = _ledger(tmp_path, role=INTEGRATION_LABEL)
    guard = _integration(ledger)
    assert guard.integration_shell_timeout_s == DEFAULT_INTEGRATION_SHELL_TIMEOUT_S
    with pytest.raises(
        GuardrailViolation, match=r"role developer\[integration\] may not background"
    ) as info:
        guard.check_call("sandbox_shell", {"command": RECORDED_LINE})
    assert info.value.rule == RULE_BACKGROUND == "background"
    assert info.value.tool == "sandbox_shell" and info.value.path is None

    event = _event(RECORDED_LINE)
    guard._before_tool_call(event)
    assert isinstance(event.cancel_tool, str)
    assert "may not background a build or test run" in event.cancel_tool
    assert "refusal 1 of 3" in event.cancel_tool
    assert guard.soft_refusals == 1
    (record,) = read_trace(ledger)
    assert record["node"] == hooks.TRACE_NODE_GUARDRAIL and record["phase"] == hooks.PHASE_REFUSED
    assert record["rule"] == "background"
    assert record["count"] == 1 and record["of"] == 3 and record["hard"] is False
    assert record["command"] == RECORDED_LINE[: hooks.REFUSED_COMMAND_CHARS]
    assert [r.rule for r in guard.refusals] == ["background"]

    # The foreground whole-tree run and a backgrounded non-build command are admitted.
    for allowed in (
        "cd /workspace && mvn -o -fae test > /tmp/fulltree.log 2>&1",
        "sleep 5 &",
        "tail -f /tmp/fulltree.log &",
        "mvn -o -fae test && echo ok",
    ):
        assert guard.check_call("sandbox_shell", {"command": allowed}) == {"command": allowed}

    # The guard built with the run's window names it.
    wide = _integration(integration_shell_timeout_s=7200)
    with pytest.raises(GuardrailViolation, match="window is 7200 s"):
        wide.check_call("sandbox_shell", {"command": "mvn test &"})

    # Every role: a hard, host-side guard raises the same rule at once.
    architect = Guardrail(role="architect", allowed_tools={"bash"}, workspace=tmp_path)
    with pytest.raises(GuardrailViolation, match="role architect may not background") as hard:
        architect.check_call("bash", {"command": "nohup mvn -q test &"})
    assert hard.value.rule == "background"
    assert architect.soft_refusals == 0 and architect.refusals == []

    # A child: install, then background, then scope - `mvn -pl own test &` is in scope and still refused.
    child = Guardrail(
        role="developer[S-1]",
        allowed_tools=set(SANDBOX),
        workspace=Path("/workspace"),
        container_tools=set(SANDBOX),
        container_root="/workspace",
        build_scope=("own/src/main/java",),
        soft=True,
        max_soft_refusals=3,
    )
    with pytest.raises(GuardrailViolation) as scoped:
        child.check_call("sandbox_shell", {"command": "mvn -o -pl own test &"})
    assert scoped.value.rule == "background"
    with pytest.raises(GuardrailViolation) as install:
        child.check_call("sandbox_shell", {"command": "nohup mvn -pl own install &"})
    assert install.value.rule == "install"
    with pytest.raises(GuardrailViolation) as scope:
        child.check_call("sandbox_shell", {"command": "mvn test"})
    assert scope.value.rule == "scope"


class _Inner:
    """A sandbox that records the per-call timeout it was handed."""

    working_dir = "/workspace"

    def __init__(self) -> None:
        self.timeouts: list[float | None] = []

    async def execute_streaming(  # type: ignore[override]
        self,
        command: str,
        *,
        timeout: float | None = None,
        cwd: str | None = None,
        env: Any = None,
        **kw: Any,
    ) -> AsyncGenerator[StreamChunk | ExecutionResult]:
        self.timeouts.append(timeout)
        yield ExecutionResult(stdout=f"ran {command}", stderr="", exit_code=0)

    def get_tools(self) -> list[Any]:
        return []


async def _run(wrapper: BuildLockedSandbox, command: str, timeout: float | None) -> None:
    async for _ in wrapper.execute_streaming(command, timeout=timeout):
        pass


@pytest.mark.asyncio
async def test_the_integration_shell_window_is_wider_than_a_childs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`BuildLockedSandbox.max_timeout_s` caps the model's `timeout`: the integration pass's wrapper
    (3600 by default) hands `timeout=3600` through, a child's (900) caps it at 900; `None` (no cap)
    and a `timeout` of `None` (the inner default) pass unchanged; the vended
    `sandbox_shell` description names the cap. `build_developer` wires the setting under
    `INTEGRATION_LABEL` only, a story child gets the child cap, and the brief names the window."""
    integration_inner, child_inner, uncapped_inner = _Inner(), _Inner(), _Inner()
    integration = BuildLockedSandbox(
        integration_inner,
        lock_path=None,
        ledger=None,
        role=INTEGRATION_LABEL,
        max_timeout_s=DEFAULT_INTEGRATION_SHELL_TIMEOUT_S,
    )
    child = BuildLockedSandbox(
        child_inner,
        lock_path=None,
        ledger=None,
        role="developer[S-1]",
        max_timeout_s=DEFAULT_CHILD_SHELL_TIMEOUT_S,
    )
    uncapped = BuildLockedSandbox(uncapped_inner, lock_path=None, ledger=None, role="developer")
    assert uncapped.max_timeout_s is None
    for wrapper in (integration, child, uncapped):
        await _run(wrapper, "mvn -o -fae test", 3600)
        await _run(wrapper, "mvn -o -fae test", 120)
        await _run(wrapper, "ls", None)
    assert integration_inner.timeouts == [3600, 120, None]
    assert child_inner.timeouts == [DEFAULT_CHILD_SHELL_TIMEOUT_S, 120, None]
    assert uncapped_inner.timeouts == [3600, 120, None]
    assert DEFAULT_CHILD_SHELL_TIMEOUT_S < DEFAULT_INTEGRATION_SHELL_TIMEOUT_S == 3600
    shell = next(t for t in integration.get_tools() if t.tool_name == "sandbox_shell")
    assert "`timeout` is capped at 3600 s" in str(shell.tool_spec["description"])
    plain = next(t for t in uncapped.get_tools() if t.tool_name == "sandbox_shell")
    assert "capped" not in str(plain.tool_spec["description"])

    # The setting: env, toml, validation (`_settings` pins `AA_CONFIG` at an absent file; a written one
    # is the toml source).
    assert _settings(tmp_path).integration_shell_timeout_s == 3600
    assert (
        _settings(tmp_path, AA_INTEGRATION_SHELL_TIMEOUT="7200").integration_shell_timeout_s == 7200
    )
    toml = tmp_path / "aa.toml"
    toml.write_text(
        'lorekeeper_python = "/x"\nintegration_shell_timeout = 1800\n', encoding="utf-8"
    )
    assert _settings(tmp_path, AA_CONFIG=str(toml)).integration_shell_timeout_s == 1800
    assert (
        _settings(
            tmp_path, AA_CONFIG=str(toml), AA_INTEGRATION_SHELL_TIMEOUT="7200"
        ).integration_shell_timeout_s
        == 7200
    )
    with pytest.raises(ValueError, match=INTEGRATION_SHELL_TIMEOUT_ENV):
        _settings(tmp_path, AA_INTEGRATION_SHELL_TIMEOUT="0")
    toml.write_text(
        'lorekeeper_python = "/x"\nintegration_shell_timeout = true\n', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="integration_shell_timeout in the config file"):
        _settings(tmp_path, AA_CONFIG=str(toml))

    # Wired by `build_developer`: the integration pass's sandbox carries the setting, a child's the child
    # cap, and the brief names the window; the Guardrail of every Developer-family agent names it too.
    monkeypatch.setattr(factory, "build_sandbox", _refuse_to_build_a_container)
    settings = _settings(tmp_path, AA_IMPLEMENT_CODE="1", AA_INTEGRATION_SHELL_TIMEOUT="5400")
    assert settings.integration_shell_timeout_s == 5400
    roles = build_roles(
        settings, lorekeeper_tools=[], ledger=new_run(settings, "w1"), sandbox=_docker_sandbox()
    )
    assert roles.integration is not None
    assert roles.integration.sandbox.max_timeout_s == 5400
    assert _guardrail_of(roles.integration).integration_shell_timeout_s == 5400
    story = roles.developer_factory("S-1", writes_under=["ts-x/src/main/java"])
    assert story.sandbox.max_timeout_s == DEFAULT_CHILD_SHELL_TIMEOUT_S
    assert _guardrail_of(story).integration_shell_timeout_s == 5400
    prompt = roles.integration.system_prompt or ""
    assert "in the foreground" in prompt and "`timeout` up to 5400 s" in prompt
    assert "never backgrounded" in prompt
    assert "`timeout` up to 3600 s" in integration_brief()
    assert "`timeout` up to 3600 s" in integration_brief(toolchain=NODE)
    assert "`timeout` up to 900 s" in integration_brief(shell_timeout_s=900)
