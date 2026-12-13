"""Two wrapping forms are read, beside the option values of a time limit, an environment
prefix, `exec` and a priority prefix:

- an environment prefix that takes a whole command string - `env -S '<command line>'`,
  `env --split-string='<command line>'` - runs the words of that string: the string is read in the
  option's place, so a build in it is a build with the directory the line had reached;
- a timing prefix with an output file or a format - `time -o <file> <command>`, `time -f <format>
  <command>` (`--output`, `--format`) - runs the word after the value, not the value.

Each such line with a build behind it is a build: it takes the build lock and the build rules read
it. A refusal of one stays outside a soft guard's bound.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from autonomous_agent.build_commands import (
    _command_index,
    build_invocations,
    is_background_command,
    is_build_command,
    lock_reason,
    needs_build_lock,
    newly_read_build,
)
from autonomous_agent.guardrails.hooks import (
    RULE_SCOPE,
    Guardrail,
    maven_install_violation,
    maven_scope_violation,
    node_scope_violation,
)
from autonomous_agent.toolchain import NODE

WRAPPED_BUILDS = [
    # a timing prefix with an output file or a format
    ("time -o /tmp/S-1/time.txt npm test", "npm"),
    ("time --output /tmp/S-1/time.txt npm run test:unit", "npm"),
    ("time -f '%e s' mvn -o -q -pl mod-a test", "mvn"),
    ("time --format '%e %M' yarn test", "yarn"),
    ("time -v -o /tmp/t.txt -f %e npx jest", "npx"),
    ("time -p -o t.txt timeout -s KILL 300 npm test", "npm"),
    ("cd pkg-a && CI=1 time -o /tmp/t.txt npm test > /tmp/t.log 2>&1", "npm"),
    # an environment prefix that takes a whole command string
    ("env -S 'npm test'", "npm"),
    ('env -S "CI=1 npm run test:unit"', "npm"),
    ("env --split-string='mvn -o -q -pl mod-a test'", "mvn"),
    ("env --split-string 'yarn test'", "yarn"),
    ("env -i -S 'PATH=/usr/bin npm test'", "npm"),
    ("env -u CI -S 'timeout -s KILL 300 npm test'", "npm"),
    ("env -S'npx jest'", "npx"),
    ("cd pkg-a && timeout 600 env -S 'npm test' > /tmp/t.log 2>&1", "npm"),
    ("bash -c \"env -S 'npm test'\"", "npm"),
    # the string holds the options, the words after it the build
    ("env -S 'CI=1 NODE_ENV=test' npm test", "npm"),
]

NO_BUILDS = [
    "time -o npm ls",
    "time -f npm sleep 1",
    "time --output npm.txt node server.js",
    "time -o /tmp/t.txt",
    "env -S 'ls -la'",
    "env -S 'grep npm package.json'",
    "env --split-string='node server.js'",
    "env -S 'CI=1' printenv",
    "echo env -S 'npm test'",
    "printf '%s' \"env -S 'npm test'\"",
]


@pytest.mark.parametrize(("line", "word"), WRAPPED_BUILDS)
def test_each_form_with_a_build_behind_it_takes_the_lock(line: str, word: str) -> None:
    assert is_build_command(line), line
    assert needs_build_lock(line), line
    assert lock_reason(line) == word


@pytest.mark.parametrize("line", NO_BUILDS)
def test_the_same_forms_with_no_build_behind_them_are_no_build(line: str) -> None:
    assert not is_build_command(line), line
    assert not needs_build_lock(line), line
    assert lock_reason(line) is None


def test_the_command_word_is_the_one_after_the_timing_values() -> None:
    assert _command_index(["time", "-o", "t.txt", "npm", "test"]) == 3
    assert _command_index(["time", "-f", "%e", "-o", "t.txt", "npm", "test"]) == 5
    # A flag without a value, an attached value, no option.
    assert _command_index(["time", "-p", "npm", "test"]) == 2
    assert _command_index(["time", "--output=t.txt", "npm", "test"]) == 2
    assert _command_index(["time", "npm", "test"]) == 1


def test_the_build_rules_read_the_build_behind_each_form() -> None:
    scope = ("scratch/repo-own/src/a.js",)
    for line in (
        "cd scratch/repo-other && time -o /tmp/t.txt npm test",
        "cd scratch/repo-other && env -S 'npm test'",
    ):
        assert node_scope_violation(line, scope) is not None, line
        assert node_scope_violation(line.replace("repo-other", "repo-own"), scope) is None, line
    assert build_invocations("cd pkg-a && env -S 'CI=1 npm run test:unit'", ".") == [
        ("pkg-a", "npm", ["run", "test:unit"])
    ]
    assert maven_scope_violation("env -S 'mvn -o -q test'", ("mod-a/",)) is not None
    assert maven_scope_violation("env -S 'mvn -o -q -pl mod-a test'", ("mod-a/",)) is None
    assert maven_scope_violation("time -f %e mvn -o -q -pl mod-a test", ("mod-a/",)) is None
    assert maven_install_violation("time -o t.txt mvn -o install") is not None
    assert maven_install_violation("env -S 'mvn -o install'") is not None
    # background
    assert is_background_command("env -S 'npm test' > /tmp/t.log 2>&1 &")
    assert is_background_command("time -o /tmp/t.txt npm test > /tmp/t.log 2>&1 &")
    assert not is_background_command("env -S 'sleep 60' &")
    assert not is_background_command("time -o npm.txt sleep 60 &")


def test_a_line_only_the_new_reader_reads_is_told_apart() -> None:
    assert newly_read_build("time -o /tmp/t.txt npm test")
    assert newly_read_build("env -S 'npm test'")
    assert newly_read_build("cd pkg && env --split-string='CI=1 mvn -o test'")
    assert not newly_read_build("time npm test")
    assert not newly_read_build("time -p npm test")
    assert not newly_read_build("env CI=1 npm test")
    assert not newly_read_build("env -S 'ls -la'")
    assert not newly_read_build("env -S 'CI=1' npm test")


def _event(command: str) -> MagicMock:
    event = MagicMock()
    event.cancel_tool = False
    event.tool_use = {"name": "sandbox_shell", "input": {"command": command}}
    return event


def test_a_refusal_of_either_form_stays_soft_and_spends_none_of_the_bound() -> None:
    guard = Guardrail(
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
    lines = [
        "cd scratch/repo-other && time -o /tmp/t.txt npm test",
        "cd scratch/repo-other && env -S 'npm test'",
    ] * 2
    for line in lines:
        event = _event(line)
        guard._before_tool_call(event)
        assert "outside your story's write set" in str(event.cancel_tool)
        assert "refusal" not in str(event.cancel_tool)
    assert guard.soft_refusals == 0
    assert [(r.rule, r.hard, r.newly_read) for r in guard.refusals] == [
        (RULE_SCOPE, False, True)
    ] * 4
    # In scope, each form runs.
    for line in lines[:2]:
        event = _event(line.replace("repo-other", "repo-own"))
        guard._before_tool_call(event)
        assert event.cancel_tool is False
