"""Builds behind a nested script, an unreadable indirection or a `cd` into a variable.

The background rule reads a nested script's own `&` / `nohup` when the shell itself stays in the
foreground, a line whose build goes through an unreadable indirection holds the whole-tree build
lock, and a `cd` into a variable before a build is refused softly under a declared scope.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.build_commands import (
    is_background_command,
    needs_build_lock,
    unreadable_build,
)
from autonomous_agent.guardrails.hooks import (
    PLAIN_BUILD_SENTENCE,
    RULE_BACKGROUND,
    RULE_SCOPE,
    Guardrail,
    GuardrailViolation,
    background_violation,
    scope_violation,
)
from autonomous_agent.maven_reactor import WHOLE_TREE, lock_keys
from autonomous_agent.roles.sandbox import node_lock_keys
from autonomous_agent.toolchain import MAVEN, NODE

ROOT = "/workspace"
SCOPE = ["svc-alpha/"]
NODE_SCOPE = ["scratch/repo-a/"]

#: A shell in the foreground whose script detaches its own build.
NESTED_BACKGROUND = [
    "bash -c 'mvn -o -q test &'",
    "bash -c 'mvn -o -q test > /tmp/out.log 2>&1 & echo started'",
    "sh -c 'nohup mvn -o -q test > /tmp/out.log'",
    "bash -lc 'cd svc-alpha && setsid npm test'",
    "cd svc-alpha && bash -o pipefail -c 'npm test & wait'",
    "timeout 600 bash -c \"sh -c 'mvn -o -q test &'\"",
    "bash <<'EOF'\nmvn -o -q test &\nEOF",
    "bash <<EOF\ncd svc-alpha\nnohup npm test > /tmp/out.log\nEOF",
    "bash -c '\ncd svc-alpha\nmvn -o -q test &\n'",
    "echo start\nmvn -o -q test &\necho started",
]

#: A nested script that backgrounds nothing, or backgrounds no build.
NESTED_FOREGROUND = [
    "bash -c 'mvn -o -q test'",
    "bash -c 'mvn -o -q test > /tmp/out.log 2>&1; echo $?'",
    "bash -c 'sleep 5 & mvn -o -q test'",
    "bash -c 'tail -f build.log &'",
    "bash -c 'mvn -o -q test && echo ok'",
    "echo \"bash -c 'mvn test &'\"",
    "bash run.sh &",
    "cat > run.sh <<'EOF'\nnohup mvn -o -q test &\nEOF",
    "tee notes.txt <<EOF\nmvn -o -q test &\nEOF\nls",
    'git commit -m "first line\nmvn test &\n"',
    "echo start\nmvn -o -q test\nsleep 5 &",
]

#: Lines whose build goes through an indirection no reader can follow.
UNREADABLE = [
    "bash ./retry.sh 3 mvn -o -q -pl svc-alpha test",
    "find . -name pom.xml -execdir mvn -o -q test \\;",
    "MVN=mvn; $MVN -o -q -pl svc-alpha test",
    "stdbuf -oL mvn -o -q -pl svc-alpha test",
    "mvn -o -q -pl svc-alpha $ARGS test",
    "cd $D && mvn -o -q -pl svc-alpha test",
]

#: (the line, the `cd` the refusal names)
CD_VARIABLE = [
    ("cd $D && mvn -o -q test", "cd $D"),
    ('cd "$D" && mvn -o -q -pl svc-alpha test', 'cd "$D"'),
    ("cd ${REPO}/svc-alpha; npm test", "cd ${REPO}/svc-alpha"),
    ("cd scratch/$R && npm run test:unit", "cd scratch/$R"),
    ("bash -c 'cd $D && mvn -o -q test'", "cd $D"),
    ("cd svc-alpha && cd $SUB && mvn -o -q test", "cd $SUB"),
]

#: A `cd` into a variable that no build follows, or that a build does not run under.
CD_PLAIN = [
    "cd $D && ls",
    "cd svc-alpha && mvn -o -q test",
    "(cd $D && ls); mvn -o -q -pl svc-alpha test",
    "cd $D && ls; cd /workspace/svc-alpha && mvn -o -q test",
    'echo "cd $D && mvn test"',
]


def test_a_nested_script_that_backgrounds_its_build_is_refused() -> None:
    top_level = background_violation("mvn -o -q test &")
    assert top_level is not None
    for line in NESTED_BACKGROUND:
        assert is_background_command(line), line
        assert background_violation(line) == top_level, line
    for line in NESTED_FOREGROUND:
        assert not is_background_command(line), line
        assert background_violation(line) is None, line


def test_the_nested_background_refusal_keeps_the_rule_s_class() -> None:
    guard = Guardrail(
        role="developer",
        allowed_tools={"sandbox_shell"},
        workspace=Path("/nonexistent/ws"),
        container_tools={"sandbox_shell"},
        container_root=ROOT,
        soft=True,
        max_soft_refusals=3,
    )
    with pytest.raises(GuardrailViolation) as refused:
        guard.check_call("sandbox_shell", {"command": "bash -c 'mvn -o -q test &'"})
    assert refused.value.rule == RULE_BACKGROUND
    assert "foreground" in str(refused.value)
    guard.check_call("sandbox_shell", {"command": "bash -c 'mvn -o -q test'"})


@pytest.mark.parametrize("line", UNREADABLE)
def test_an_unreadable_build_line_holds_the_whole_tree(line: str, tmp_path: Path) -> None:
    assert needs_build_lock(line)
    assert lock_keys(line, tmp_path) == frozenset({WHOLE_TREE})
    assert node_lock_keys(line, tmp_path) == frozenset({WHOLE_TREE})


def test_a_line_that_builds_nothing_takes_no_lock(tmp_path: Path) -> None:
    for line in ("bash ./retry.sh 3 ls", "cd $D && ls", "stdbuf -oL tail -f build.log", "ls $DIR"):
        assert not needs_build_lock(line), line
        assert lock_keys(line, tmp_path) is None
        assert node_lock_keys(line, tmp_path) is None
    assert needs_build_lock("mvn -o -q -pl svc-alpha test")
    assert lock_keys("mvn -o -q -pl svc-alpha test", tmp_path) == frozenset({"svc-alpha"})
    assert node_lock_keys("cd scratch/repo-a && npm test", tmp_path) == frozenset(
        {"scratch/repo-a"}
    )


@pytest.mark.parametrize(("line", "cd"), CD_VARIABLE)
def test_a_cd_into_a_variable_before_a_build_is_refused_under_a_scope(line: str, cd: str) -> None:
    what = f"a `cd` into a variable (`{cd}`)"
    assert unreadable_build(line) == what
    for toolchain, scope in ((MAVEN, SCOPE), (NODE, NODE_SCOPE)):
        why = scope_violation(line, scope, toolchain, cwd=ROOT)
        assert why is not None, line
        assert why.startswith(f"may not start a build through {what}"), why
        assert PLAIN_BUILD_SENTENCE in why
        assert "name the directory itself" in why
        # Without a declared scope - the whole-run pass, a story that declares none - it passes.
        assert scope_violation(line, None, toolchain, cwd=ROOT) is None


def test_a_cd_into_a_variable_passes_this_rule_under_an_undeclared_scope() -> None:
    from autonomous_agent.guardrails.hooks import indirect_build_violation

    for line, _cd in CD_VARIABLE:
        assert indirect_build_violation(line, (), MAVEN) is None
        assert indirect_build_violation(line, (), NODE) is None


@pytest.mark.parametrize("line", CD_PLAIN)
def test_a_cd_that_no_build_runs_under_is_untouched(line: str) -> None:
    assert unreadable_build(line) is None
    assert scope_violation(line, SCOPE, MAVEN, cwd=ROOT) is None


def test_the_cd_refusal_is_a_soft_scope_refusal() -> None:
    guard = Guardrail(
        role="developer",
        allowed_tools={"sandbox_shell"},
        workspace=Path("/nonexistent/ws"),
        container_tools={"sandbox_shell"},
        container_root=ROOT,
        soft=True,
        max_soft_refusals=3,
        build_scope=tuple(SCOPE),
    )
    with pytest.raises(GuardrailViolation) as refused:
        guard.check_call("sandbox_shell", {"command": "cd $D && mvn -o -q -pl svc-alpha test"})
    assert refused.value.rule == RULE_SCOPE
    guard.check_call("sandbox_shell", {"command": "cd svc-alpha && mvn -o -q test"})
