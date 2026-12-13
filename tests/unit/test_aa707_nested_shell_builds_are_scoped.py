"""A build started through an indirection is read by the build rules.

In `bash -c 'mvn -o -q test'` the command word is `bash`; `eval 'mvn …'` and `… | xargs mvn …`
hide the build the same way. The script of a nested shell is read by the same reader as the line
itself (the script takes the shell's place on the line, so a `cd` before it still counts), and a
build tool handed to `eval` or `xargs` - whose arguments are not what is written on the line - is
refused under a build scope with a sentence that says to write the build out as a plain command.
A line that merely mentions a tool name in an argument or in a quoted string that is not executed
is untouched.
"""

from __future__ import annotations

import pytest

from autonomous_agent.build_commands import (
    build_invocations,
    indirect_build,
    is_build_command,
    is_maven_install_command,
    is_node_install_command,
)
from autonomous_agent.guardrails.hooks import (
    PLAIN_BUILD_SENTENCE,
    scope_violation,
    threads_violation,
)
from autonomous_agent.toolchain import MAVEN, NODE

ROOT = "/workspace"
SCOPE = ["svc-alpha/", "svc-beta/"]
NODE_SCOPE = ["scratch/repo-a/"]


def _why(command: str, scope: list[str] | None = None) -> str | None:
    return scope_violation(command, SCOPE if scope is None else scope, MAVEN, cwd=ROOT)


def _node(command: str) -> str | None:
    return scope_violation(command, NODE_SCOPE, NODE, cwd=ROOT)


def test_a_nested_shell_build_is_scoped() -> None:
    # Outside the write set: refused naming the module.
    why = _why("bash -c 'mvn -o -q -pl svc-gamma test'")
    assert why is not None and "`svc-gamma`" in why
    # The whole tree: refused with the sentence that says how to write it (`-pl <module>`).
    why = _why("sh -c 'mvn -o -q test'")
    assert why is not None and "whole tree" in why and "-pl <module>" in why
    # Inside the write set: passes, and is a build (so it takes the build lock).
    inside = "bash -c 'mvn -o -q -pl svc-alpha test'"
    assert _why(inside) is None
    assert is_build_command(inside)
    # Node: the directory of the nested build is judged.
    assert _node("sh -c 'cd scratch/repo-b && npm run test:unit'") is not None
    assert _node("sh -c 'cd scratch/repo-a && npm run test:unit'") is None


@pytest.mark.parametrize(
    "line",
    [
        "bash -c '{mvn}'",
        'bash -c "{mvn}"',
        "sh -c '{mvn}; echo $?'",
        "bash -lc '{mvn}'",
        "bash -ec 'true; {mvn}'",
        "bash -o pipefail -c '{mvn} | tail -5'",
        "/bin/bash -c '{mvn}'",
        "timeout 600 bash -c '{mvn}'",
        "LOG=/tmp/S-7/x.log bash -c '{mvn} > $LOG 2>&1'",
        "cd /workspace && bash -c '{mvn}' > /tmp/S-7/out.log 2>&1",
        "true && sh -c '{mvn}' || echo red",
        "for i in 1 2; do sh -c '{mvn}'; done",
        "bash -c \"sh -c '{mvn}'\"",
        "(bash -c '{mvn}')",
        "out=$(bash -c '{mvn}')",
    ],
)
def test_every_nested_shell_form_is_read_like_the_line_itself(line: str) -> None:
    outside = line.replace("{mvn}", "mvn -o -q -pl svc-gamma test")
    why = _why(outside)
    assert why is not None and "`svc-gamma`" in why, outside
    whole = line.replace("{mvn}", "mvn -o -q test")
    why = _why(whole)
    assert why is not None and "whole tree" in why, whole
    inside = line.replace("{mvn}", "mvn -o -q -pl svc-alpha test")
    assert _why(inside) is None, inside
    assert is_build_command(inside), inside
    # The integration pass (no scope) is unrestricted.
    assert scope_violation(whole, None, MAVEN, cwd=ROOT) is None


def test_a_nested_build_keeps_the_directory_of_the_line() -> None:
    assert build_invocations("cd svc-alpha && bash -c 'mvn -o -q test'", ROOT) == [
        ("svc-alpha", "mvn", ["-o", "-q", "test"])
    ]
    assert _why("cd svc-alpha && bash -c 'mvn -o -q test'") is None
    why = _why("cd svc-gamma && bash -c 'mvn -o -q test'")
    assert why is not None and "`svc-gamma`" in why
    assert build_invocations("bash -c 'cd svc-beta && mvn -o -q test'", ROOT) == [
        ("svc-beta", "mvn", ["-o", "-q", "test"])
    ]
    # A module the rule cannot read stays unreadable inside a script; a loop over values written
    # on the line is read per value, in a double-quoted script too.
    why = _why('for m in $MODULES; do bash -c "mvn -o -q -pl $m test"; done')
    assert why is not None and "`$m`" in why
    assert _why('for m in svc-alpha svc-beta; do bash -c "mvn -o -q -pl $m test"; done') is None
    why = _why('for m in svc-alpha svc-gamma; do bash -c "mvn -o -q -pl $m test"; done')
    assert why is not None and "`svc-gamma`" in why


def test_the_other_build_rules_read_a_nested_script_too() -> None:
    assert is_maven_install_command("bash -c 'mvn -o -q -pl svc-alpha install'")
    assert not is_maven_install_command("bash -c 'mvn -o -q -pl svc-alpha test'")
    assert is_node_install_command("sh -c 'cd scratch/repo-a && npm publish'")
    why = threads_violation("bash -c 'mvn -o -T 1C test'")
    assert why is not None and "`-T 1C`" in why
    assert threads_violation("bash -c 'mvn -o -T 1C -pl svc-alpha -amd test'") is None


@pytest.mark.parametrize(
    ("line", "word"),
    [
        ("echo svc-alpha | xargs mvn -o -q test -pl", "xargs"),
        ("echo svc-alpha | xargs -I{} mvn -o -q -pl {} test", "xargs"),
        ("cat /tmp/S-7/modules | xargs -n 1 mvn -o -q test -pl", "xargs"),
        ("ls -d svc-* | xargs -I % sh -c 'mvn -o -q -pl % test'", "xargs"),
        ("printf 'OneTest' | xargs -r timeout 600 mvn -o -q -pl svc-alpha test -Dtest=", "xargs"),
        ("eval 'mvn -o -q -pl svc-alpha test'", "eval"),
        ('eval "mvn -o -q -pl $m test"', "eval"),
        ("eval mvn -o -q -pl svc-alpha test", "eval"),
        ('cmd="mvn -o -q test"; eval "$cmd -pl svc-alpha"', None),
        ("bash -c 'echo svc-alpha | xargs mvn -o -q test -pl'", "xargs"),
        ('for m in svc-alpha; do eval "mvn -o -q -pl $m test"; done', "eval"),
    ],
)
def test_a_build_tool_handed_to_eval_or_xargs_is_refused(line: str, word: str | None) -> None:
    if word is None:
        # The tool name is in a variable: not `eval`'s indirection. The variable the line itself
        # assigns a build tool to is refused under a declared scope, and only there.
        assert indirect_build(line) is None and _why(line, scope=[]) is None
        why = _why(line)
        assert why is not None and "`$cmd`" in why and PLAIN_BUILD_SENTENCE in why
        return
    assert indirect_build(line) == word, line
    for scope in (SCOPE, []):
        why = _why(line, scope=scope)
        assert why is not None, line
        # The refusal names the word and says how to write the build instead.
        assert f"`{word}`" in why and PLAIN_BUILD_SENTENCE in why, why
        assert "mvn -o -q -pl <module>" in why
    # Seen as a build by the lock, unrestricted for the integration pass.
    assert is_build_command(line), line
    assert scope_violation(line, None, MAVEN, cwd=ROOT) is None


def test_node_builds_through_eval_or_xargs_are_refused_with_the_node_form() -> None:
    for line, word in (
        ("ls scratch | xargs -I{} npm --prefix scratch/{} test", "xargs"),
        ("eval 'cd scratch/repo-a && npm run test:unit'", "eval"),
    ):
        why = _node(line)
        assert why is not None and f"`{word}`" in why and PLAIN_BUILD_SENTENCE in why
        assert "npm run test:unit" in why and "mvn" not in why
        assert scope_violation(line, None, NODE, cwd=ROOT) is None


def test_an_install_through_eval_or_xargs_is_read() -> None:
    assert is_maven_install_command("echo svc-alpha | xargs mvn -o -q install -pl")
    assert is_maven_install_command("eval 'mvn -o -q -pl svc-alpha install'")
    assert is_node_install_command("echo pkg | xargs npm install -g")


@pytest.mark.parametrize(
    "line",
    [
        "echo \"bash -c 'mvn -o -q test'\"",
        "echo 'eval mvn test' >> notes.txt",
        'grep -rn "sh -c \'mvn" docs',
        "grep -rn 'xargs mvn' docs | head -3",
        "git log --grep \"bash -c 'npm test'\" --oneline",
        'git commit -m "run the suite through xargs mvn"',
        "printf '%s\\n' \"sh -c 'mvn test'\" > /tmp/S-7/hint.txt",
        "ssh build-host \"bash -c 'mvn -o -q test'\"",
        "find . -name pom.xml | xargs grep -l mvn",
        "find . -name '*.log' | xargs rm -f",
        "ls | xargs -n 1 echo mvn",
        "eval 'echo mvn test'",
        'eval "$(cat /tmp/S-7/env.sh)"',
        "bash -c 'echo mvn test'",
        "bash -c 'grep -c npm package.json'",
        "bash scripts/format.sh",
        "sh -c 'ls svc-gamma'",
        "bash -c \"echo 'unbalanced",
        "python3 -c 'print(\"mvn test\")'",
        "cat docs/eval-mvn.md | head",
    ],
)
def test_a_line_that_only_mentions_a_tool_is_untouched(line: str) -> None:
    assert not is_build_command(line), line
    assert indirect_build(line) is None, line
    assert _why(line) is None, line
    assert _node(line) is None, line
    assert not is_maven_install_command(line), line
    assert threads_violation(line) is None, line


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("mvn -o -q -pl svc-alpha test", [(".", "mvn", ["-o", "-q", "-pl", "svc-alpha", "test"])]),
        (
            "cd svc-alpha && timeout 600 mvn -o -q test > /tmp/S-7/a.log 2>&1",
            [("svc-alpha", "mvn", ["-o", "-q", "test", ">", "/tmp/S-7/a.log", "2>&1"])],
        ),
        (
            "npm --prefix scratch/repo-a test",
            [("scratch/repo-a", "npm", ["--prefix", "scratch/repo-a", "test"])],
        ),
        ("ls -la && git status --short", []),
    ],
)
def test_ordinary_single_builds_read_exactly_as_before(
    line: str, expected: list[tuple[str, str, list[str]]]
) -> None:
    assert build_invocations(line, ROOT) == expected
    assert indirect_build(line) is None
