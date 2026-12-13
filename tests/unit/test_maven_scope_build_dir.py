"""The Maven scope guard reads the directory a build runs in. A `mvn` inside a directory builds the
project rooted there, so on the
multirepo layout `cd /workspace/scratch/<repo> && mvn test` is a one-repository build; at the root a
`mvn` without `-pl` is still the whole tree.

Synthetic names only.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.guardrails.hooks import Guardrail, GuardrailViolation, maven_scope_violation

MULTI = (
    "scratch/svc-pay/src/main/java/pay/service/",
    "scratch/svc-pay/src/test/java/pay/",
)
MONO = ("svc-core/src/main/java/core/", "svc-core/src/test/java/core/")
ROOT = "/workspace"


def _ok(command: str, scope: tuple[str, ...]) -> None:
    assert maven_scope_violation(command, scope, cwd=ROOT) is None, command


def _refused(command: str, scope: tuple[str, ...], named: str) -> None:
    why = maven_scope_violation(command, scope, cwd=ROOT)
    assert why is not None and named in why, (command, why)


def test_a_build_inside_a_cloned_repository_in_scope_is_allowed() -> None:
    for command in (
        "cd /workspace/scratch/svc-pay && mvn -o -q test",
        "cd scratch/svc-pay && mvn -o -q test > /tmp/S-3/test.log 2>&1; echo exit=$?",
        "cd /workspace/scratch/svc-pay && mvn -o -q -f pom.xml test",
        "cd /workspace/scratch/svc-pay && mvn -o -q test -Dtest=PayServiceTest",
    ):
        _ok(command, MULTI)


def test_a_build_inside_another_repository_is_refused_naming_it() -> None:
    _refused("cd /workspace/scratch/svc-other && mvn -o -q test", MULTI, "scratch/svc-other")


def test_the_root_still_needs_pl() -> None:
    why = maven_scope_violation("cd /workspace && mvn -o -q test", MULTI, cwd=ROOT)
    assert why is not None and "-pl" in why
    assert maven_scope_violation("mvn -o -q test", MULTI, cwd=ROOT) is not None


def test_pl_inside_a_directory_is_relative_to_it() -> None:
    _ok("cd /workspace/scratch/svc-pay && mvn -o -q -pl . test", MULTI)
    _refused("cd svc-other && mvn -o -q -pl . test", MONO, "svc-other")


def test_mono_module_directory_builds_that_module() -> None:
    _ok("cd svc-core && mvn -o -q test", MONO)
    _ok("cd /workspace/svc-core && mvn -o -q test", MONO)
    _refused("cd svc-other && mvn -o -q test", MONO, "svc-other")


def test_a_directory_outside_the_workspace_is_refused() -> None:
    _refused("cd /tmp/elsewhere && mvn -o -q test", MULTI, "/tmp/elsewhere")


def test_the_guard_applies_it_from_the_container_anchor() -> None:
    guard = Guardrail(
        role="developer[S-3]",
        allowed_tools={"sandbox_shell"},
        workspace=Path("/tmp/ws"),
        container_tools={"sandbox_shell"},
        container_root=ROOT,
        build_scope=MULTI,
    )
    command = "cd /workspace/scratch/svc-pay && mvn -o -q test"
    assert guard.check_call("sandbox_shell", {"command": command}) == {"command": command}
    with pytest.raises(GuardrailViolation, match="svc-other"):
        guard.check_call(
            "sandbox_shell", {"command": "cd /workspace/scratch/svc-other && mvn -o -q test"}
        )


def test_an_artifact_selector_is_not_prefixed_with_the_directory() -> None:
    """`-pl :artifactId` names an artifact, not a path - inside a directory it is judged as
    written, never as `<dir>/:<own module>`."""
    _ok("cd svc-core && mvn -o -q -pl :svc-core test", MONO)
    _ok("cd /workspace/scratch/svc-pay && mvn -o -q -pl :svc-pay test", MULTI)
    _refused("cd svc-core && mvn -o -q -pl :svc-other test", MONO, ":svc-other")
