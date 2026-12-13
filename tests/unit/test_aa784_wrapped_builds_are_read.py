"""A build behind a wrapping word whose option takes a separate value is a build.

The command reader (`build_commands._command_index`) skips a wrapping word (`timeout`, `env`, `nice`,
`exec`, `nohup`, ...), its flags and numbers, the *value* of an option that takes one
(`timeout -s KILL 300 npm test`), the time limit's duration whatever its spelling, and a chain of
wrapping words (`nohup timeout 600 mvn test`). Such a line is a build: it takes the build lock and
the build rules (scope, install, background) read it.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from autonomous_agent.build_commands import (
    _command_index,
    is_background_command,
    is_build_command,
    lock_reason,
    needs_build_lock,
    newly_read_build,
)
from autonomous_agent.guardrails.hooks import (
    NEWLY_READ_RULES,
    RULE_SCOPE,
    Guardrail,
    background_violation,
    maven_install_violation,
    maven_scope_violation,
    node_install_violation,
    node_scope_violation,
)
from autonomous_agent.toolchain import NODE

#: The prefixes the reader knows, each with an option that takes a separate value, before a build.
WRAPPED_BUILDS = [
    ("timeout -s KILL 300 npm test", "npm"),
    ("timeout --signal KILL 300 npm test", "npm"),
    ("timeout -k 5 -s TERM 300 yarn test", "yarn"),
    ("timeout --kill-after 5 300 mvn -o -q -pl mod-a test", "mvn"),
    ("timeout --preserve-status -s KILL 1.5m npm run test:unit", "npm"),
    ('timeout -s KILL "$LIMIT" npm test', "npm"),
    ("env -u CI npm test", "npm"),
    ("env --unset CI -C pkg-a npm test", "npm"),
    ("env --chdir pkg-a FOO=1 npx jest", "npx"),
    ("exec -a worker npm test", "npm"),
    ("nice -n 5 npm test", "npm"),
    ("nice --adjustment 5 mvn -o test", "mvn"),
    ("nohup timeout 600 mvn -o test", "mvn"),
    ("timeout -s KILL 300 env CI=1 nice -n 5 npm test", "npm"),
    ("cd pkg-a && CI=1 timeout -s KILL 900 npm run test:unit > /tmp/t.log 2>&1", "npm"),
    ("for d in a b; do timeout -s KILL 60 npm test; done", "npm"),
]

#: The same words with no build after them, and build words that are a value or an argument.
NO_BUILDS = [
    "timeout -s KILL 300 ls",
    "timeout -s KILL 300 node server.js",
    "timeout -k 5 300 grep npm package.json",
    "env -u npm printenv",
    "env -C npm ls",
    "exec -a npm sleep 5",
    "nice -n 5 cat npm.log",
    "nohup timeout 600 sleep 500",
    "timeout 300 echo npm test",
    "timeout -s KILL 300",
    "env -u CI",
]


@pytest.mark.parametrize(("line", "word"), WRAPPED_BUILDS)
def test_a_build_behind_a_wrapping_word_with_an_option_value_is_a_build(
    line: str, word: str
) -> None:
    assert is_build_command(line), line
    assert needs_build_lock(line), line
    assert lock_reason(line) == word


@pytest.mark.parametrize("line", NO_BUILDS)
def test_the_same_wrapping_words_with_no_build_after_them_are_no_build(line: str) -> None:
    assert not is_build_command(line), line
    assert not needs_build_lock(line), line
    assert lock_reason(line) is None


def test_the_toolchain_notes_own_prefix_is_read_by_the_lock() -> None:
    """The prefix the Node note asks for, with a number in the place of `<N>`."""
    assert "`timeout -s KILL <N>`" in NODE.timeout_sentence
    line = "timeout -s KILL 900 npm run test:unit"
    assert needs_build_lock(line) and lock_reason(line) == "npm"
    assert not needs_build_lock("timeout -s KILL 900 sleep 800")


def test_the_command_word_is_the_one_after_the_values() -> None:
    assert _command_index(["timeout", "-s", "KILL", "300", "npm", "test"]) == 4
    assert _command_index(["timeout", "-k", "5", "-s", "KILL", "300", "npm", "test"]) == 6
    assert _command_index(["env", "-u", "CI", "-C", "pkg", "FOO=1", "npm", "test"]) == 6
    assert _command_index(["exec", "-a", "name", "npm", "test"]) == 3
    assert _command_index(["nohup", "timeout", "600", "mvn", "test"]) == 3
    # An attached value, a plain number, no prefix, a prefix with nothing after it.
    assert _command_index(["timeout", "--signal=KILL", "300", "npm", "test"]) == 3
    assert _command_index(["timeout", "600", "mvn", "test"]) == 2
    assert _command_index(["FOO=1", "npm", "test"]) == 1
    assert _command_index(["timeout", "-s", "KILL", "300"]) is None
    assert _command_index([]) is None


def test_each_build_rule_reads_the_wrapped_build() -> None:
    # background
    assert is_background_command("timeout -s KILL 300 npm test > /tmp/t.log 2>&1 &")
    assert background_violation("nohup timeout -s KILL 300 npm test > /tmp/t.log") is not None
    assert background_violation("timeout -s KILL 300 sleep 200 &") is None
    # install
    assert node_install_violation("timeout -s KILL 300 npm install -g left-pad") is not None
    assert node_install_violation("timeout -s KILL 300 npm install") is None
    assert maven_install_violation("timeout -k 5 -s KILL 600 mvn -o install") is not None
    assert maven_install_violation("timeout -s KILL 600 mvn -o test") is None
    # scope: the directory of a Node build, the module list of a Maven one
    scope = ("scratch/repo-own/src/a.js",)
    assert (
        node_scope_violation("cd scratch/repo-other && timeout -s KILL 300 npm test", scope)
        is not None
    )
    assert (
        node_scope_violation("cd scratch/repo-own && timeout -s KILL 300 npm test", scope) is None
    )
    assert node_scope_violation("cd scratch/repo-other && timeout -s KILL 300 ls", scope) is None
    assert maven_scope_violation("timeout -s KILL 600 mvn -o -q test", ("mod-a/",)) is not None
    assert (
        maven_scope_violation("timeout -s KILL 600 mvn -o -q -pl mod-a test", ("mod-a/",)) is None
    )


def _soft_child() -> Guardrail:
    return Guardrail(
        role="developer[S-1]",
        allowed_tools={"sandbox_shell"},
        workspace=Path("/tmp/ws"),
        container_tools={"sandbox_shell"},
        container_root="/workspace",
        build_scope=("scratch/repo-own/src",),
        soft=True,
        max_soft_refusals=3,
        toolchain=NODE,
    )


def _event(command: str) -> MagicMock:
    event = MagicMock()
    event.cancel_tool = False
    event.tool_use = {"name": "sandbox_shell", "input": {"command": command}}
    return event


def test_a_line_only_the_new_reader_reads_is_told_apart() -> None:
    assert newly_read_build("timeout -s KILL 300 npm test")
    assert newly_read_build("cd pkg && nohup timeout 600 mvn -o test")
    assert not newly_read_build("timeout 300 npm test")
    assert not newly_read_build("npm test")
    assert not newly_read_build("timeout -s KILL 300 ls")


def test_a_newly_read_refusal_stays_soft_and_spends_none_of_the_bound() -> None:
    """Four refusals of the note's own prefix on a bound of three: each is cancelled with the rule's
    message and recorded, none ends the stage; a hard refusal still counts."""
    guard = _soft_child()
    for _ in range(4):
        event = _event("cd scratch/repo-other && timeout -s KILL 300 npm test")
        guard._before_tool_call(event)
        assert "outside your story's write set" in str(event.cancel_tool)
        assert "refusal" not in str(event.cancel_tool)
    assert guard.soft_refusals == 0
    assert [(r.rule, r.hard, r.newly_read, r.count) for r in guard.refusals] == [
        (RULE_SCOPE, False, True, 0)
    ] * 4
    assert RULE_SCOPE in NEWLY_READ_RULES
    event = _event("cd scratch/repo-other && npm test")
    guard._before_tool_call(event)
    assert "refusal 1 of 3" in str(event.cancel_tool)
    assert guard.soft_refusals == 1 and guard.refusals[-1].newly_read is False
    # A build in scope behind the prefix runs.
    event = _event("cd scratch/repo-own && timeout -s KILL 300 npm test")
    guard._before_tool_call(event)
    assert event.cancel_tool is False
