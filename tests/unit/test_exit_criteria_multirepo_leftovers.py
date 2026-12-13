"""End-to-end checks of the multirepo root rule and the multirepo integration brief."""

from __future__ import annotations

from autonomous_agent.guardrails.hooks import maven_scope_violation
from autonomous_agent.roles.factory import integration_brief


def test_exit_criteria_multirepo_leftovers() -> None:
    scope = ("svc-a/src/main/java/a/",)
    root = "/workspace"
    # The multirepo root refuses, mono keeps its rule, a build inside the repository passes.
    assert maven_scope_violation("mvn -o -q -pl svc-a test", scope, cwd=root, multirepo=True)
    assert maven_scope_violation("mvn -o -q -pl svc-a test", scope, cwd=root) is None
    assert (
        maven_scope_violation("cd svc-a && mvn -o -q test", scope, cwd=root, multirepo=True) is None
    )
    # The multirepo integration brief keeps the pass's notes out of the repositories.
    assert "`.aa/`" in integration_brief(multirepo=True)
    assert integration_brief() == integration_brief(multirepo=False)
