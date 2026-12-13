"""Indirections no rule can read are refused under a declared scope.

A build tool handed to a script file run by a shell, to `find -exec`, to a parallel runner, started
through a variable that holds its name or behind a wrapper the reader does not skip - and a build
with an unquoted variable among its arguments - receives words that are not the ones on the line, so
no rule can check the modules or the directory. Under a declared scope such a line is refused softly
(the scope rule's class) with the plain form to write; the same indirection without a build tool,
and every line without a declared scope, is untouched.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.build_commands import unreadable_build
from autonomous_agent.guardrails.hooks import (
    PLAIN_BUILD_SENTENCE,
    RULE_SCOPE,
    Guardrail,
    GuardrailViolation,
    indirect_build_violation,
    scope_violation,
)
from autonomous_agent.toolchain import MAVEN, NODE

ROOT = "/workspace"
SCOPE = ["svc-alpha/"]
NODE_SCOPE = ["scratch/repo-a/"]

#: (the line, what the refusal names)
INDIRECT = [
    ("bash ./retry.sh 3 mvn -o -q -pl svc-alpha test", "a script file run by `bash`"),
    ("sh ./mvnw -o -q -pl svc-alpha test", "a script file run by `sh`"),
    ("cd svc-alpha && bash -x run.sh npm test", "a script file run by `bash`"),
    ("find . -name pom.xml -execdir mvn -o -q test \\;", "`find -execdir`"),
    ("find . -name package.json -exec npm test --prefix {} ';'", "`find -exec`"),
    (
        "find . -maxdepth 2 -name pom.xml -exec sh -c 'cd $(dirname {}) && mvn test' \\;",
        "`find -exec`",
    ),
    ("parallel mvn -o -q -pl {} test ::: svc-alpha svc-beta", "the parallel runner `parallel`"),
    ("ls -d svc-* | parallel -j 2 'mvn -o -q -pl {} test'", "the parallel runner `parallel`"),
    ("MVN=mvn; $MVN -o -q -pl svc-alpha test", "a variable holding the tool's name (`$MVN`)"),
    ('RUN="mvn -o -q"; ${RUN} -pl svc-alpha test', "a variable holding the tool's name (`${RUN}`)"),
    (
        "export TOOL=./mvnw && $TOOL -pl svc-alpha test",
        "a variable holding the tool's name (`$TOOL`)",
    ),
    ("stdbuf -oL mvn -o -q -pl svc-alpha test", "the wrapper `stdbuf`"),
    ("stdbuf -oL bash -c 'mvn -o -q -pl svc-alpha test'", "the wrapper `stdbuf`"),
    ("flock /tmp/build.lock npm test", "the wrapper `flock`"),
    ("script -qc 'mvn -o -q -pl svc-alpha test' /dev/null", "the wrapper `script`"),
    ("mvn -o -q -pl svc-alpha $ARGS test", "an unquoted variable among its arguments (`$ARGS`)"),
    ("mvn ${OPTS} -pl svc-alpha test", "an unquoted variable among its arguments (`${OPTS}`)"),
    (
        "bash -c 'mvn -o -q -pl svc-alpha test $EXTRA'",
        "an unquoted variable among its arguments (`$EXTRA`)",
    ),
    ("npm --prefix $DIR test", "an unquoted variable among its arguments (`$DIR`)"),
]

#: The same indirections with no build tool, and lines that only mention one.
UNTOUCHED = [
    "bash ./retry.sh 3 ls",
    "sh ./setup.sh",
    "bash -x run.sh --verbose",
    "find . -name pom.xml -exec grep -l mvn {} \\;",
    "find . -name '*.log' -exec rm {} +",
    "find . -name mvnw",
    "parallel gzip ::: a.log b.log",
    "TOOL=grep; $TOOL -r needle src",
    "$EDITOR notes.txt",
    "stdbuf -oL tail -f build.log",
    "flock /tmp/x.lock sleep 1",
    "command -v mvn",
    "command -v npm && echo found",
    "which mvn",
    "grep -r mvn .",
    'echo "bash run.sh mvn test"',
    'git commit -m "find . -exec mvn test; parallel mvn; stdbuf mvn"',
    "ls $DIR",
    "echo $ARGS mvn",
]

#: Ordinary builds: a variable that is quoted, attached to an option, a redirection's file, or the
#: module list (the Maven rule's own sentence) is not this rule's.
PLAIN = [
    "mvn -o -q -pl svc-alpha test",
    "cd svc-alpha && mvn -o -q test",
    'mvn -o -q -pl svc-alpha test -Dtest="$CLASS"',
    "mvn -o -q -pl svc-alpha test -Dtest=$CLASS",
    "mvn -o -q -pl svc-alpha test > $LOG 2>&1",
    "mvn -o -q -pl svc-alpha test >$LOG; echo $?",
    "mvn -o -q -pl svc-alpha test | tee $OUT",
    "timeout 600 mvn -o -q -pl svc-alpha test",
    "bash -c 'mvn -o -q -pl svc-alpha test'",
]


@pytest.mark.parametrize(("line", "what"), INDIRECT)
def test_an_indirection_with_a_build_tool_is_refused_with_the_sentence(
    line: str, what: str
) -> None:
    assert unreadable_build(line) == what
    for toolchain, scope in ((MAVEN, SCOPE), (NODE, NODE_SCOPE)):
        why = scope_violation(line, scope, toolchain, cwd=ROOT)
        assert why is not None, line
        assert why.startswith(f"may not start a build through {what}"), why
        assert PLAIN_BUILD_SENTENCE in why
        assert ", ".join(f"`{p}`" for p in scope) in why
    assert "`mvn -o -q -pl <module> test …`" in (
        scope_violation(line, SCOPE, MAVEN, cwd=ROOT) or ""
    )
    assert "npm run test:unit" in (scope_violation(line, NODE_SCOPE, NODE, cwd=ROOT) or "")


@pytest.mark.parametrize("line", UNTOUCHED)
def test_the_same_indirection_without_a_build_tool_is_untouched(line: str) -> None:
    assert unreadable_build(line) is None
    assert scope_violation(line, SCOPE, MAVEN, cwd=ROOT) is None
    assert scope_violation(line, NODE_SCOPE, NODE, cwd=ROOT) is None


@pytest.mark.parametrize("line", PLAIN)
def test_a_plain_build_keeps_its_verdict(line: str) -> None:
    assert unreadable_build(line) is None
    assert scope_violation(line, SCOPE, MAVEN, cwd=ROOT) is None


def test_a_module_list_variable_keeps_the_maven_rule_s_sentence() -> None:
    # A loop whose values are not on the line (one over literal values is read).
    why = scope_violation("for m in $MODS; do mvn -o -q -pl $m test; done", SCOPE, MAVEN, cwd=ROOT)
    assert why is not None and why.startswith("may not build `-pl` `$m`")


@pytest.mark.parametrize(("line", "what"), INDIRECT)
def test_without_a_declared_scope_nothing_is_refused(line: str, what: str) -> None:
    for toolchain in (MAVEN, NODE):
        # The integration pass (no scope) and a story that declares none.
        assert indirect_build_violation(line, None, toolchain) is None
        assert indirect_build_violation(line, (), toolchain) is None
        assert scope_violation(line, None, toolchain, cwd=ROOT) is None


def test_eval_and_xargs_keep_their_verdict_under_an_undeclared_scope() -> None:
    assert indirect_build_violation("eval 'mvn -o -q test'", (), MAVEN) is not None
    assert indirect_build_violation("echo a | xargs mvn -o -q test -pl", (), MAVEN) is not None


def test_the_refusal_class_is_the_scope_rule_s() -> None:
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
        guard.check_call("sandbox_shell", {"command": "stdbuf -oL mvn -o -q -pl svc-alpha test"})
    assert refused.value.rule == RULE_SCOPE
    assert PLAIN_BUILD_SENTENCE in str(refused.value)
    plain = {"command": "mvn -o -q -pl svc-alpha test"}
    guard.check_call("sandbox_shell", plain)
