"""`mvn … install|deploy` is refused for every role, and the `refused` event names its rule.

A session resolves from the run's Maven snapshot and installs nothing into any repository: a
whole-tree `mvn -Dmaven.repo.local=/mnt/aa/corpora/.m2 -DskipTests -T 2 install` would write into
the gate's shared repository. `guardrails/hooks.maven_install_violation`
names the rule; `Guardrail.check_call` applies it on every command key for every role, after the git rule and
before the scope rule, raising `GuardrailViolation(rule="install")`. The guard's shape decides what the
refusal costs (soft and bounded for the Developer family). `GuardrailViolation.rule` is `git`
for the git rule, `scope` for the scope rule, `install` here and `None` elsewhere; `Refusal.rule` and the
`guardrail`/`refused` event's `rule` key follow, so a reader counts the rules apart.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from autonomous_agent import activity
from autonomous_agent.config import INTEGRATION_LABEL
from autonomous_agent.guardrails import hooks
from autonomous_agent.guardrails.hooks import (
    Guardrail,
    GuardrailViolation,
    Refusal,
    maven_install_violation,
    maven_scope_violation,
)
from autonomous_agent.ledger import read_trace

SANDBOX = {"sandbox_shell", "sandbox_file_editor"}
SCOPE = ("own/src/main/java", "own/src/test/java")
#: An integration pass's whole-tree install line.
RECORDED_INSTALL_LINE = (
    "cd /workspace && mvn -Dmaven.repo.local=/mnt/aa/corpora/.m2 -DskipTests -T 2 install "
    "> /tmp/integration/install.log 2>&1"
)


def _ledger(tmp_path: Path, *, role: str, attempted: int = 7) -> dict[str, Any]:
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    return {
        "run_dir": str(run),
        activity.ACTIVITY_KEY: {role: {activity.TOOL_CALLS_ATTEMPTED: attempted}},
    }


def _integration(ledger: dict[str, Any] | None = None) -> Guardrail:
    """The integration pass's shape: the sandbox tools as `container_tools`, soft, bounded at 3, no scope."""
    return Guardrail(
        role=INTEGRATION_LABEL,
        allowed_tools=set(SANDBOX),
        workspace=Path("/workspace"),
        container_tools=set(SANDBOX),
        soft=True,
        max_soft_refusals=3,
        ledger=ledger,
    )


def _child(ledger: dict[str, Any] | None = None) -> Guardrail:
    """A story child's shape: the same sandbox tools, soft and bounded, its story's write set as scope."""
    return Guardrail(
        role="developer[S-1]",
        allowed_tools=set(SANDBOX),
        workspace=Path("/workspace"),
        container_tools=set(SANDBOX),
        container_root="/workspace",
        build_scope=SCOPE,
        soft=True,
        max_soft_refusals=3,
        ledger=ledger,
    )


def _event(command: str, tool: str = "sandbox_shell") -> MagicMock:
    event = MagicMock()
    event.cancel_tool = False
    event.tool_use = {"name": tool, "input": {"command": command}}
    return event


def test_an_integration_shaped_guard_refuses_install_softly_with_rule_install(
    tmp_path: Path,
) -> None:
    """The install line is a cancelled call carrying the rule's message and the count, one `refused`
    event with `rule: install` and `count: 1`, the same facts on the guard's `Refusal`; an unscoped guard
    still admits the whole-tree test the integration pass is for; the rule applies to every role, so a hard
    guard on another role raises the same `rule`."""
    why = maven_install_violation(RECORDED_INSTALL_LINE)
    assert why is not None
    assert "may not run `mvn install`/`deploy`" in why
    assert "Maven snapshot" in why and "installs nothing into any repository" in why
    assert "mvn -o … test" in why
    assert maven_install_violation("mvn -o -q -T 2 test") is None
    assert maven_install_violation("grep install pom.xml") is None

    ledger = _ledger(tmp_path, role=INTEGRATION_LABEL)
    guard = _integration(ledger)
    with pytest.raises(
        GuardrailViolation, match=r"role developer\[integration\] may not run"
    ) as info:
        guard.check_call("sandbox_shell", {"command": RECORDED_INSTALL_LINE})
    assert info.value.rule == "install" and info.value.tool == "sandbox_shell"
    assert info.value.path is None

    event = _event(RECORDED_INSTALL_LINE)
    guard._before_tool_call(event)
    assert isinstance(event.cancel_tool, str)
    assert "may not run `mvn install`/`deploy`" in event.cancel_tool
    assert "refusal 1 of 3" in event.cancel_tool
    assert guard.soft_refusals == 1

    (record,) = read_trace(ledger)
    assert record["node"] == hooks.TRACE_NODE_GUARDRAIL and record["phase"] == hooks.PHASE_REFUSED
    assert record["rule"] == "install"
    assert record["count"] == 1 and record["of"] == 3 and record["hard"] is False
    assert record["sub"] is None and record["path"] is None
    assert record["command"] == RECORDED_INSTALL_LINE[: hooks.REFUSED_COMMAND_CHARS]
    assert record["cause"] == "GuardrailViolation" and record["seq"] == 7
    assert guard.refusals == [
        Refusal(
            tool="sandbox_shell",
            command=RECORDED_INSTALL_LINE[: hooks.REFUSED_COMMAND_CHARS],
            sub=None,
            path=None,
            count=1,
            of=3,
            hard=False,
            rule="install",
        )
    ]

    # Unscoped: the whole tree's test command is the integration pass's, and it still passes
    # (without `-T`: the `threads` rule refuses a parallel whole-tree run).
    whole_tree = "cd /workspace && mvn -o -B -fae test > /tmp/integration/test.log 2>&1"
    assert guard.check_call("sandbox_shell", {"command": whole_tree}) == {"command": whole_tree}
    assert guard.check_call("sandbox_shell", {"command": "mvn -o -q -pl ts-x -am verify"}) == {
        "command": "mvn -o -q -pl ts-x -am verify"
    }

    # The third refusal is the hard one and keeps its rule.
    guard._before_tool_call(_event("./mvnw deploy"))
    with pytest.raises(GuardrailViolation, match="refusal 3 of 3") as third:
        guard._before_tool_call(_event("mvn -DskipTests install"))
    assert third.value.rule == "install"
    assert [r["rule"] for r in read_trace(ledger)] == ["install", "install", "install"]
    assert [r["hard"] for r in read_trace(ledger)] == [False, False, True]

    # Every role: a hard, host-side guard with a `command` key raises the same rule at once.
    architect = Guardrail(role="architect", allowed_tools={"bash"}, workspace=tmp_path)
    with pytest.raises(GuardrailViolation, match="role architect may not run") as hard:
        architect.check_call("bash", {"command": "mvn -q install"})
    assert hard.value.rule == "install"
    assert architect.soft_refusals == 0 and architect.refusals == []


def test_a_child_guard_refuses_install_before_scope_and_passes_a_scoped_test(
    tmp_path: Path,
) -> None:
    """`mvn -pl own install` is in scope and still refused, as `install` - the install rule runs before the
    scope rule; the scoped test is admitted; `mvn test` is the scope rule; `git stash` the git rule; a
    jail refusal and a disallowed tool carry no rule."""
    ledger = _ledger(tmp_path, role="developer[S-1]", attempted=4)
    guard = _child(ledger)

    with pytest.raises(GuardrailViolation, match="may not run `mvn install`") as install:
        guard.check_call("sandbox_shell", {"command": "mvn -pl own install"})
    assert install.value.rule == "install"
    # The scope rule alone would have admitted it: `own` is the story's module.
    assert maven_scope_violation("mvn -pl own install", SCOPE) is None

    scoped = "mvn -o -q -pl own -am test > /tmp/S-1/test.log 2>&1"
    assert guard.check_call("sandbox_shell", {"command": scoped}) == {"command": scoped}

    with pytest.raises(GuardrailViolation, match="-pl") as scope:
        guard.check_call("sandbox_shell", {"command": "mvn test"})
    assert scope.value.rule == "scope"

    with pytest.raises(GuardrailViolation, match="may not rewind") as git:
        guard.check_call("sandbox_shell", {"command": "git stash"})
    assert git.value.rule == "git"

    # A line that breaks two rules is refused by the first one that applies: git, then install, then scope.
    with pytest.raises(GuardrailViolation) as both:
        guard.check_call("sandbox_shell", {"command": "git stash -q && mvn install"})
    assert both.value.rule == "git"
    with pytest.raises(GuardrailViolation) as two:
        guard.check_call("sandbox_shell", {"command": "mvn install"})
    assert two.value.rule == "install"

    # Through the hook: three refusals, three events, the rules told apart - the third is the bound
    # (3 of 3) and raises hard with its own rule, as the Developer family's shape does.
    for command in ("mvn -pl own install", "mvn test"):
        cancelled = _event(command)
        guard._before_tool_call(cancelled)
        assert isinstance(cancelled.cancel_tool, str)
    with pytest.raises(GuardrailViolation, match="refusal 3 of 3") as third:
        guard._before_tool_call(_event("git stash"))
    assert third.value.rule == "git"
    assert [r["rule"] for r in read_trace(ledger)] == ["install", "scope", "git"]
    assert [r.rule for r in guard.refusals] == ["install", "scope", "git"]
    assert [r["sub"] for r in read_trace(ledger)] == [None, None, "stash"]
    assert [r["count"] for r in read_trace(ledger)] == [1, 2, 3]

    # `None` elsewhere: the jail and the allowlist are not rules of the shell.
    with pytest.raises(GuardrailViolation) as denied:
        guard.check_call("file_editor", {"command": "view", "path": "/etc/passwd"})
    assert denied.value.rule is None
    host = Guardrail(role="developer", allowed_tools={"file_editor"}, workspace=tmp_path / "ws")
    (tmp_path / "ws").mkdir()
    with pytest.raises(GuardrailViolation, match="outside the run workspace") as jailed:
        host.check_call(
            "file_editor", {"command": "create", "path": "/etc/passwd", "file_text": "x"}
        )
    assert jailed.value.rule is None and jailed.value.path == "/etc/passwd"
    # A raise that names no rule carries `rule=None`; one that names it carries it.
    plain = GuardrailViolation("x")
    assert plain.rule is None and plain.tool is None and plain.path is None
    assert GuardrailViolation("x", tool="t", path="p", rule="install").rule == "install"
