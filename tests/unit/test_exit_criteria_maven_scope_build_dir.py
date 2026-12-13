"""Maven scope reads the build's directory, end to end."""

from __future__ import annotations

from autonomous_agent.guardrails.hooks import maven_scope_violation


def test_exit_criteria_maven_scope_build_dir() -> None:
    multi = ("scratch/svc-pay/src/main/java/pay/",)
    mono = ("svc-core/src/main/java/core/",)
    root = "/workspace"
    assert (
        maven_scope_violation("cd /workspace/scratch/svc-pay && mvn -o -q test", multi, cwd=root)
        is None
    )
    why = maven_scope_violation("cd /workspace/scratch/svc-x && mvn -o -q test", multi, cwd=root)
    assert why is not None and "svc-x" in why
    assert maven_scope_violation("mvn -o -q test", multi, cwd=root) is not None
    assert maven_scope_violation("cd svc-core && mvn test", mono, cwd=root) is None
