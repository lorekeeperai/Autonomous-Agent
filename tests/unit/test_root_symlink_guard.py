"""A story child may not create a symbolic link directly at the workspace root. After a scope
refusal a child could run `ln -s scratch/<clone> <clone>` then `cd /workspace/<clone> && mvn test`,
and the Maven scope rule - which reads the build directory by name - would admit it.
`root_link_violation` refuses the link; the integration pass and the whole-run Developer (scope
`None`) are unrestricted.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.guardrails.hooks import (
    RULE_SCOPE,
    Guardrail,
    GuardrailViolation,
    root_link_violation,
)

SCOPE = ("peer/src/",)
ROOT = "/workspace"


def _why(command: str, scope: tuple[str, ...] | None = SCOPE) -> str | None:
    return root_link_violation(command, scope, cwd=ROOT)


@pytest.mark.parametrize(
    "command",
    [
        "ln -s scratch/peer peer",
        "cd /workspace && ln -sfn scratch/peer peer",
        "ln -s /workspace/scratch/peer /workspace/peer",
        "ln -s scratch/peer",
        "ln --symbolic scratch/peer peer",
        "ln -s -t . scratch/peer",
        "ln -s --target-directory=/workspace scratch/peer",
        "cd scratch && ln -s peer ../peer",
        "true && ln -s scratch/peer peer && cd /workspace/peer && mvn -q test",
    ],
)
def test_a_link_at_the_workspace_root_is_refused(command: str) -> None:
    why = _why(command)
    assert why is not None, command
    assert "workspace root" in why
    assert "`peer`" in why


@pytest.mark.parametrize(
    "command",
    [
        "ln -s x /tmp/y",
        "cd scratch/peer && ln -s ../a b",
        "ln -s ../x peer/link",
        "ln -s scratch/peer ../peer",
        "ln a b",
        "ln -f a b",
        "mvn -q test",
        "ls -la peer",
        "echo ln -s a b",
        "",
    ],
)
def test_other_lines_are_allowed(command: str) -> None:
    assert _why(command) is None, command


def test_an_unrestricted_role_may_link_anywhere() -> None:
    assert _why("ln -s scratch/peer peer", None) is None


def _guard(build_scope: tuple[str, ...] | None) -> Guardrail:
    return Guardrail(
        role="developer[S-1]",
        allowed_tools={"sandbox_shell"},
        workspace=Path("/tmp/ws"),
        container_tools={"sandbox_shell"},
        container_root=ROOT,
        build_scope=build_scope,
    )


def test_the_guard_refuses_a_child_with_the_scope_rule() -> None:
    with pytest.raises(GuardrailViolation, match="workspace root") as raised:
        _guard(SCOPE).check_call("sandbox_shell", {"command": "ln -s scratch/peer peer"})
    assert raised.value.rule == RULE_SCOPE


def test_the_guard_admits_an_unrestricted_role() -> None:
    _guard(None).check_call("sandbox_shell", {"command": "ln -s scratch/peer peer"})
