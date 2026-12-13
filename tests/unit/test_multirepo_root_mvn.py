"""On a multirepo workspace a `mvn` at the trial root is refused: the root holds no pom there, so
`cd /workspace && mvn -pl <repo>` cannot build however
in scope `<repo>` is. Mono keeps its rule. Also the cases of an
aggregator pom outside the workspace, which the directory rule refuses.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.guardrails.hooks import Guardrail, GuardrailViolation, maven_scope_violation

MULTI = ("svc-a/src/main/java/a/", "scratch/svc-b/src/main/java/b/")
MONO = ("svc-a/src/main/java/a/",)
ROOT = "/workspace"


def _why(command: str, scope: tuple[str, ...], multirepo: bool) -> str | None:
    return maven_scope_violation(command, scope, cwd=ROOT, multirepo=multirepo)


def test_a_root_build_naming_an_in_scope_repository_is_refused_on_multirepo() -> None:
    for command in (
        "cd /workspace && mvn -o -q -pl svc-a test",
        "mvn -o -q -f svc-a/pom.xml test",
        "mvn -o -q -pl scratch/svc-b test",
    ):
        why = _why(command, MULTI, True)
        assert why is not None and "inside the repository" in why, command


def test_builds_inside_a_repository_stay_allowed_on_multirepo() -> None:
    for command in (
        "cd /workspace/svc-a && mvn -o -q test",
        "cd scratch/svc-b && mvn -o -q -pl . test",
    ):
        assert _why(command, MULTI, True) is None, command


def test_mono_keeps_its_root_rule() -> None:
    assert _why("mvn -o -q -pl svc-a test", MONO, False) is None
    assert _why("mvn -o -q test", MONO, False) is not None


def test_an_aggregator_outside_the_workspace_is_refused() -> None:
    for command in (
        "cd /tmp/S-3 && mvn -o -q -pl scratch/svc-b test",
        "mvn -o -q -f /tmp/S-3/pom.xml -pl scratch/svc-b test",
    ):
        for multirepo in (True, False):
            assert _why(command, MULTI, multirepo) is not None, (command, multirepo)


def test_the_guard_carries_the_flag() -> None:
    guard = Guardrail(
        role="developer[S-1]",
        allowed_tools={"sandbox_shell"},
        workspace=Path("/tmp/ws"),
        container_tools={"sandbox_shell"},
        container_root=ROOT,
        build_scope=MULTI,
        multirepo=True,
    )
    with pytest.raises(GuardrailViolation, match="inside the repository"):
        guard.check_call("sandbox_shell", {"command": "cd /workspace && mvn -o -q -pl svc-a test"})


def test_a_clone_named_with_or_without_scratch_is_the_same_repository() -> None:
    """A write set may name a clone as `<repo>/…` or `scratch/<repo>/…`; a build inside
    `scratch/<repo>` matches either, and another repository stays refused."""
    bare = ("svc-b/src/main/java/b/",)
    prefixed = ("scratch/svc-b/src/main/java/b/",)
    for scope in (bare, prefixed):
        for multirepo in (True, False):
            assert _why("cd /workspace/scratch/svc-b && mvn -o -q test", scope, multirepo) is None
            assert _why("cd scratch/svc-b && mvn -o -q -pl . test", scope, multirepo) is None
            why = _why("cd /workspace/scratch/svc-c && mvn -o -q test", scope, multirepo)
            assert why is not None and "svc-c" in why
    # A start-repository build against a bare write set is unchanged; mono unchanged.
    assert _why("cd /workspace/svc-b && mvn -o -q test", bare, True) is None
    assert _why("mvn -o -q -pl svc-a test", MONO, False) is None
    assert _why("mvn -o -q -pl svc-z test", MONO, False) is not None


def test_an_unprefixed_standard_layout_entry_is_the_start_repositorys_on_multirepo() -> None:
    """On multirepo the start repository is the only one outside `scratch/`, so a write
    set naming `src/…` / `pom.xml` without a repository prefix matches a build inside it."""
    scope = ("src/main/java/p/Thing.java", "src/test/java/p/ThingTest.java")
    for command in (
        "cd /workspace/start-repo && mvn -o -q test -Dtest=ThingTest",
        "mkdir -p /tmp/S-2 && cd /workspace/start-repo && mvn -o -q test",
    ):
        assert _why(command, scope, True) is None, command
    assert _why("cd /workspace/start-repo && mvn -o -q test", ("pom.xml",), True) is None
    # A clone is not the start repository; a non-standard entry is not widened; mono unchanged.
    assert _why("cd /workspace/scratch/svc-b && mvn -o -q test", scope, True) is not None
    assert _why("cd /workspace/start-repo && mvn -o -q test", ("lib/x.js",), True) is not None
    assert _why("cd /workspace/start-repo && mvn -o -q test", scope, False) is not None
