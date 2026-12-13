"""More build forms are read.

- **(a) a package manager run through its interpreter by a script with no version in its file
  name**: the file is the manager's by its *directory* - the unversioned release in the manager's
  own releases directory, or the CLI entry file in the `bin` directory of the manager's package.
- **(b) a nested shell's double-quoted script whose loop variable is escaped** is written out
  when the outer shell expands nothing the loop reads.
- **(c) a `while read` loop around a build**: the refusal such a line gets names the form that is
  read.
- **(d)** the integration pass's single-tree brief carries the exit-status sentence.
- **(e)** a refused module list with a variable, inside a loop whose values are not on the line,
  ends with one sentence about the loop that is read, not two.
- **(f)** a bare status written to a file and printed back by the same line is read when it is
  unambiguous, and every status a line printed is recorded on its result event.

Lines read as builds through these forms stay soft and uncounted (`newly_read_build`); nothing
turns hard.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from autonomous_agent.activity import (
    EXIT_CODE_KEY,
    MASKED_EXIT_KEY,
    PRINTED_EXITS_KEY,
    RoleActivityRecorder,
    _is_error_result,
)
from autonomous_agent.build_commands import (
    build_invocations,
    is_build_command,
    lock_reason,
    masked_exit,
    needs_build_lock,
    newly_read_build,
    printed_exits,
    read_loops,
    unrolled_loops,
)
from autonomous_agent.guardrails.hooks import (
    LOOP_VALUES_SENTENCE,
    RULE_SCOPE,
    WHILE_READ_FORM,
    WHILE_READ_SENTENCE,
    Guardrail,
    scope_violation,
)
from autonomous_agent.ledger import read_trace
from autonomous_agent.roles.factory import integration_brief
from autonomous_agent.roles.sandbox import LocalSandbox, node_lock_keys
from autonomous_agent.toolchain import MAVEN, MAVEN_LITERAL_MODULES_SENTENCE, NODE, STATUS_SENTENCE

WORKSPACE = "/workspace"
NODE_SCOPE = ("scratch/repo-a/src", "scratch/repo-b/src")
MAVEN_SCOPE = ("mod-a/", "mod-b/")


# --- (a) a manager's script with no version in its file name ------------------------------------

ENTRY_FILES = [
    ("node .yarn/releases/yarn.cjs install --immutable", "yarn"),
    ("cd scratch/repo-a && node /workspace/scratch/repo-a/.yarn/releases/yarn.js test", "yarn"),
    ("node /usr/lib/node_modules/npm/bin/npm-cli.js ci", "npm"),
    (
        "cd scratch/repo-a && timeout -s KILL 300 node /opt/node/lib/node_modules/npm/bin/npm-cli.js test",
        "npm",
    ),
    ("node /usr/lib/node_modules/npm/bin/npx-cli.js jest --ci", "npx"),
    ("node node_modules/yarn/bin/yarn.js install --frozen-lockfile", "yarn"),
    ("nodejs --max-old-space-size=4096 /opt/tools/node_modules/pnpm/bin/pnpm.cjs install", "pnpm"),
    ("cd scratch/repo-a && (node ../../node_modules/pnpm/bin/pnpm.mjs test; echo exit=$?)", "pnpm"),
]

#: A script named like a manager that is not the manager's by its directory.
NOT_ENTRY_FILES = [
    "node yarn.js install",
    "node scripts/yarn.js install",
    "node tools/npm-cli.js ci",
    "node bin/npm.js test",
    "node src/bin/yarn.js install",
    "node scripts/releases/yarn.cjs install",
    "node .yarn/releases/pnpm.cjs install",
    "node .yarn/plugins/yarn.cjs install",
    "node node_modules/yarn-helper/bin/yarn.js install",
    "node node_modules/npm/lib/npm.js test",
    "node node_modules/npm/bin/yarn.js test",
    "node node_modules/yarn/bin/yarn-cli.txt install",
    "ls -la .yarn/releases/yarn.cjs",
    "echo node .yarn/releases/yarn.cjs install",
    "node -e \"require('./node_modules/npm/bin/npm-cli.js')\"",
]


@pytest.mark.parametrize(("line", "manager"), ENTRY_FILES)
def test_a_managers_unversioned_release_or_cli_entry_file_is_a_build(
    line: str, manager: str
) -> None:
    assert is_build_command(line) and needs_build_lock(line), line
    assert lock_reason(line) == manager
    assert newly_read_build(line), line  # soft and uncounted


@pytest.mark.parametrize("line", NOT_ENTRY_FILES)
def test_a_script_named_like_a_manager_elsewhere_is_no_build(line: str) -> None:
    assert not is_build_command(line) and not needs_build_lock(line), line
    assert not newly_read_build(line) and node_lock_keys(line, WORKSPACE) is None


def test_an_entry_file_takes_its_repository_key_and_the_build_rules() -> None:
    line = "cd /workspace/scratch/repo-a && node .yarn/releases/yarn.cjs run test:unit"
    assert node_lock_keys(line, WORKSPACE) == {"scratch/repo-a"}
    assert [(d, tool, args) for d, tool, args in build_invocations(line, WORKSPACE)] == [
        ("scratch/repo-a", "yarn", ["run", "test:unit"])
    ]
    scope = ("scratch/repo-own/src",)
    other = "cd scratch/repo-other && node /usr/lib/node_modules/npm/bin/npm-cli.js test"
    assert scope_violation(other, scope, NODE) is not None
    assert scope_violation(other.replace("repo-other", "repo-own"), scope, NODE) is None


def test_through_the_guard_a_newly_read_entry_file_is_soft_and_uncounted() -> None:
    guard = _guard(NODE, ("scratch/repo-own/src",))
    lines = [
        "cd scratch/repo-other && node .yarn/releases/yarn.cjs test",
        "cd scratch/repo-other && node /usr/lib/node_modules/npm/bin/npm-cli.js ci",
    ]
    for line in lines:
        event = _event(line)
        guard._before_tool_call(event)
        assert "outside your story's write set" in str(event.cancel_tool), line
        assert "refusal" not in str(event.cancel_tool)  # outside the bound: it ends no stage
    assert guard.soft_refusals == 0
    assert [(r.rule, r.hard, r.newly_read, r.count) for r in guard.refusals] == [
        (RULE_SCOPE, False, True, 0)
    ] * len(lines)
    event = _event("cd scratch/repo-own && node .yarn/releases/yarn.cjs test")
    guard._before_tool_call(event)
    assert event.cancel_tool is False


# --- (b) a nested shell's double-quoted script with an escaped loop variable -------------------


def test_a_double_quoted_nested_loop_is_written_out_when_its_variable_is_escaped() -> None:
    line = 'bash -c "for d in scratch/repo-a scratch/repo-b; do (cd \\$d && npm test); done"'
    text, unknown = unrolled_loops(line)
    assert unknown == () and "for " not in text and text.startswith('bash -c "'), text
    assert node_lock_keys(line, WORKSPACE) == {"scratch/repo-a", "scratch/repo-b"}
    assert scope_violation(line, NODE_SCOPE, NODE) is None
    refused = scope_violation(line, ("scratch/repo-a/src",), NODE)
    assert refused is not None and "scratch/repo-b" in refused
    # `${m}`, a variable the outer shell expands beside it, and a status the inner shell prints
    line = (
        'cd /workspace && sh -c "for m in mod-a mod-b; do mvn -o -q -pl \\${m} test > '
        '$LOGS/\\$m.log 2>&1; echo \\$m \\$?; done"'
    )
    text, unknown = unrolled_loops(line)
    assert unknown == () and "-pl mod-a test > $LOGS/mod-a.log" in text, text
    assert "echo mod-b \\$?" in text and "\\$m" not in text
    assert scope_violation(line, MAVEN_SCOPE, MAVEN, cwd=WORKSPACE) is None


def test_a_double_quoted_nested_loop_the_outer_shell_expands_is_left_as_written() -> None:
    for line in (
        # the outer shell expands `$d` before the loop ever sets it
        'bash -c "for d in scratch/repo-a scratch/repo-b; do (cd $d && npm test); done"',
        # an escape the reader does not model, a substitution of the outer shell
        'bash -c "for d in repo-a repo-b; do (cd \\$d && npm test -- \\"x\\"); done"',
        'bash -c "for d in repo-a repo-b; do (cd \\$d && npm test `date`); done"',
        # two quoted pieces are not one double-quoted word
        "bash -c \"for d in repo-a repo-b; do (cd \\$d && \"'npm test); done'",
    ):
        assert unrolled_loops(line)[0] == line, line
    # values the outer shell supplies: the loop is named, not written out
    line = 'bash -c "for d in $REPOS; do (cd \\$d && npm test); done"'
    assert unrolled_loops(line) == (line, ("d",))
    # escaped and unescaped uses of one name: the nested loop's are written out, the outer
    # shell's expansion stays
    line = 'bash -c "for d in repo-a repo-b; do (cd \\$d && npm test > /tmp/$d.log); done"'
    assert "cd repo-a && npm test > /tmp/$d.log" in unrolled_loops(line)[0]
    # the single-quoted spelling is read too
    line = "bash -c 'for d in scratch/repo-a scratch/repo-b; do (cd $d && npm test); done'"
    assert node_lock_keys(line, WORKSPACE) == {"scratch/repo-a", "scratch/repo-b"}


# --- (c) a `while read` loop around a build, (e) one sentence about the loop -------------------

WHILE_READ = [
    ("while read d; do (cd $d && npm test); done < /tmp/dirs.txt", NODE, NODE_SCOPE, "d"),
    ("cat /tmp/tests.txt | while read -r f; do npx tape $f; done", NODE, NODE_SCOPE, "f"),
    (
        "cd scratch/repo-a && while IFS= read -r t; do npx jest ${t}; done < /tmp/t.txt",
        NODE,
        NODE_SCOPE,
        "t",
    ),
    ("while read m; do (cd $m && mvn -o -q test); done < /tmp/mods.txt", MAVEN, MAVEN_SCOPE, "m"),
]


@pytest.mark.parametrize(("line", "toolchain", "scope", "name"), WHILE_READ)
def test_a_refused_while_read_loop_is_told_the_form_that_is_read(  # type: ignore[no-untyped-def]
    line: str, toolchain, scope, name: str
) -> None:
    assert read_loops(line) == (name,)
    why = scope_violation(line, scope, toolchain)
    assert why is not None
    hint = f"{WHILE_READ_SENTENCE.format(name=name)}: {WHILE_READ_FORM.format(name=name)}"
    assert why.endswith(hint), why
    assert f"`for {name} in <a> <b>; do …; done`" in why
    assert LOOP_VALUES_SENTENCE.split("{")[0] not in why


def test_a_while_read_loop_without_a_build_that_uses_it_is_not_named() -> None:
    for line in (
        "while read f; do echo $f; done < /tmp/files.txt; npm test",
        "while read f; do npm test; done < /tmp/files.txt",
        "while sleep 5; do npm test && break; done",
        "echo 'while read m; do mvn -pl $m test; done'",
        "for m in $MODS; do mvn -o -q -pl $m test; done",
    ):
        assert read_loops(line) == (), line
    # a passing line gains nothing: the hint is a refusal's
    line = "cd scratch/repo-a && while read f; do echo $f; done < /tmp/f.txt; npm test"
    assert scope_violation(line, NODE_SCOPE, NODE) is None


def test_a_refused_module_list_in_a_loop_carries_one_sentence_about_the_loop() -> None:
    """The brief's own sentence already names the loop that is read."""
    for line in (
        "for m in $MODULES; do mvn -o -q -pl $m test; done",
        "for m in $(ls -d mod-*); do mvn -o -q -pl $m test; done",
    ):
        why = scope_violation(line, MAVEN_SCOPE, MAVEN)
        assert why is not None and why.endswith(MAVEN_LITERAL_MODULES_SENTENCE), why
        assert LOOP_VALUES_SENTENCE.split("{")[0] not in why
        assert why.count("`for m in ") == 1
    # a `while read` loop under the same refusal: what is wrong with it, and no second form
    why = scope_violation(
        "while read m; do mvn -o -q -pl $m test; done < /tmp/mods.txt", MAVEN_SCOPE, MAVEN
    )
    assert why is not None and why.endswith(WHILE_READ_SENTENCE.format(name="m")), why
    assert MAVEN_LITERAL_MODULES_SENTENCE in why and why.count("`for m in ") == 1
    # any other unknown loop keeps the loop sentence
    why = scope_violation("for m in mod-*; do (cd $m && mvn -o -q test); done", MAVEN_SCOPE, MAVEN)
    assert why is not None and why.endswith(LOOP_VALUES_SENTENCE.format(name="m"))


def _event(command: str) -> MagicMock:
    event = MagicMock()
    event.cancel_tool = False
    event.tool_use = {"name": "sandbox_shell", "input": {"command": command}}
    return event


def _guard(toolchain: Any, scope: tuple[str, ...]) -> Guardrail:
    return Guardrail(
        role="developer[S-1]",
        allowed_tools={"sandbox_shell"},
        workspace=Path("/tmp/ws"),
        container_tools={"sandbox_shell"},
        container_root="/workspace",
        build_scope=scope,
        soft=True,
        max_soft_refusals=3,
        toolchain=toolchain,
    )


def test_through_the_guard_a_while_read_refusal_stays_soft() -> None:
    guard = _guard(NODE, NODE_SCOPE)
    event = _event("while read d; do (cd $d && npm test); done < /tmp/dirs.txt")
    guard._before_tool_call(event)
    assert WHILE_READ_SENTENCE.format(name="d") in str(event.cancel_tool)
    assert [(r.rule, r.hard) for r in guard.refusals] == [(RULE_SCOPE, False)]


# --- (d) the integration pass's single-tree brief ------------------------------------------------


def test_every_integration_brief_carries_the_status_sentence_once_under_its_cap() -> None:
    for bound in (2, 3, 10):
        for toolchain in (MAVEN, NODE):
            for multirepo in (False, True):
                brief = integration_brief(bound, toolchain=toolchain, multirepo=multirepo)
                assert brief.count(STATUS_SENTENCE) == 1, (toolchain.name, multirepo)
                assert len(brief.split()) < 640, (toolchain.name, multirepo)


# --- (f) a status written to a file and printed back; every printed status ----------------------


@pytest.mark.parametrize(
    ("command", "stdout", "status"),
    [
        # the file is printed by the line's last command: the last line of the output
        ("(run-tests > /tmp/t.log 2>&1; echo $? > /tmp/t.rc); cat /tmp/t.rc", "137\n", 137),
        ('run-tests > /tmp/t.log 2>&1; echo "$?" > /tmp/t.rc; cat /tmp/t.rc', "0\n", 0),
        ("run-tests; echo $? >/tmp/t.rc; tail -2 /tmp/t.log; cat /tmp/t.rc", "a\n12 ok\n2\n", 2),
        # printed in the middle: the one bare number among the output's lines
        (
            "(run-tests > /tmp/t.log 2>&1; echo $? > /tmp/t.rc); cat /tmp/t.rc; tail -2 /tmp/t.log",
            "1\n# tests 12\n# fail 1\n",
            1,
        ),
    ],
)
def test_a_bare_status_written_to_a_file_and_printed_back_is_read(
    command: str, stdout: str, status: int
) -> None:
    assert masked_exit(command, stdout) == status
    assert printed_exits(command, stdout) == (status,)


@pytest.mark.parametrize(
    ("command", "stdout"),
    [
        # two bare numbers after a `cat` in the middle: which one is the status is not known
        (
            "(run-tests > /tmp/t.log 2>&1; echo $? > /tmp/t.rc); cat /tmp/t.rc; grep -c fail /tmp/t.log",
            "1\n3\n",
        ),
        # the file is not printed, another file is, the file is written twice or appended to
        ("run-tests; echo $? > /tmp/t.rc; tail -1 /tmp/t.log", "7\n"),
        ("run-tests; echo $? > /tmp/t.rc; cat /tmp/other.rc", "7\n"),
        ("run-a; echo $? > /tmp/t.rc; run-b; echo $? > /tmp/t.rc; cat /tmp/t.rc", "0\n"),
        ("run-tests; echo $? >> /tmp/t.rc; cat /tmp/t.rc", "1\n0\n"),
        # written by a detached run: the file may not be there yet
        ("(run-tests; echo $? > /tmp/t.rc) & sleep 5; cat /tmp/t.rc", "0\n"),
        # the file's name is not on the line, the `cat` prints into a pipe
        ("run-tests; echo $? > $RC; cat $RC", "1\n"),
        ("run-tests; echo $? > /tmp/t.rc; cat /tmp/t.rc | wc -l", "1\n"),
        # the last line is no status
        ("run-tests; echo $? > /tmp/t.rc; cat /tmp/t.rc", "cat: /tmp/t.rc: No such file\n"),
        ("run-tests; echo $? > /tmp/t.rc; cat /tmp/t.rc", ""),
    ],
)
def test_an_ambiguous_status_file_is_not_read(command: str, stdout: str) -> None:
    assert masked_exit(command, stdout) is None
    assert printed_exits(command, stdout) == ()


@pytest.mark.parametrize(
    ("command", "stdout", "statuses"),
    [
        (
            'run-lint; echo "lint exit $?"; run-tests; echo "exit $?"',
            "lint exit 2\nexit 0\n",
            (2, 0),
        ),
        ("run-lint; echo lint=$?; run-tests; echo rc=$?", "lint=1\nrc=0\n", (1, 0)),
        ("run-lint; echo lint=$?; run-tests; echo $?", "lint=1\n0\n", (1, 0)),
        ("run-a; echo exit=$?; run-b; echo exit=$?", "exit=0\nnoise\nexit=3\n", (0, 3)),
        # the order is the output's, whatever the labels
        (
            'for f in a b; do run-test $f; echo "$f rc=$?"; done; run-all; echo all=$?',
            "a rc=1\nb rc=0\nall=0\n",
            (1, 0, 0),
        ),
        # one written to a file the line shows, with its label
        (
            "(run-a; echo build=$? > /tmp/rc.txt); run-b; echo test=$? >> /tmp/rc.txt; cat /tmp/rc.txt",
            "build=2\ntest=0\n",
            (2, 0),
        ),
        ("run-tests; echo exit=$?", "exit=1\n", (1,)),
        ("run-tests; echo 'exit=$?'", "exit=$?\n", ()),
        ("echo exit=7", "exit=7\n", ()),
    ],
)
def test_every_status_a_line_printed_is_listed_in_the_outputs_order(
    command: str, stdout: str, statuses: tuple[int, ...]
) -> None:
    assert printed_exits(command, stdout) == statuses
    # the masked status is the last one the line prints, with or without the list
    assert masked_exit(command, stdout) == (statuses[-1] if statuses else None)


def test_a_long_list_keeps_its_failures() -> None:
    command = 'for f in $FILES; do run-test $f; echo "rc=$?"; done'
    rounds = [0] * 5 + [4] + [0] * 9 + [1] + [0] * 4
    stdout = "".join(f"rc={status}\n" for status in rounds)
    listed = printed_exits(command, stdout)
    assert len(listed) == 8 and [status for status in listed if status] == [4, 1]
    assert listed[-1] == 0  # the last printed stays last


def _results(tmp_path: Path, commands: list[str]) -> list[dict[str, Any]]:
    sandbox = LocalSandbox(working_dir=str(tmp_path))
    tool: Any = next(t for t in sandbox.get_tools() if t.tool_name == "sandbox_shell")
    return [asyncio.run(tool._tool_func(command=c, tool_context=None)) for c in commands]


def test_the_result_event_lists_the_statuses_and_an_earlier_failure_is_not_lost(
    tmp_path: Path,
) -> None:
    two, one, filed, plain = _results(
        tmp_path,
        [
            "false; echo lint=$?; true; echo test=$?",
            "false; echo exit=$?",
            "(false; echo $? > t.rc); cat t.rc",
            "echo exit=7",
        ],
    )
    assert two[MASKED_EXIT_KEY] == 0 and two[PRINTED_EXITS_KEY] == [1, 0]
    # one status is the masked one: no list beside it
    assert one[MASKED_EXIT_KEY] == 1 and PRINTED_EXITS_KEY not in one
    assert filed[EXIT_CODE_KEY] == 0 and filed[MASKED_EXIT_KEY] == 1
    assert MASKED_EXIT_KEY not in plain and PRINTED_EXITS_KEY not in plain
    # `ok` is judged on the exit code and the last printed status
    assert _is_error_result(two) is False and _is_error_result(filed) is True

    (tmp_path / "run").mkdir()
    ledger = {"run_dir": str(tmp_path / "run")}
    recorder = RoleActivityRecorder("developer[S-1]", ledger)
    for result in (two, one, filed, plain, {**plain, PRINTED_EXITS_KEY: [True, "1"]}):
        event: Any = SimpleNamespace(tool_use={"name": "sandbox_shell", "input": {}}, result=result)
        recorder._after_tool_call(event)
    events = [e for e in read_trace(ledger) if e.get("phase") == "result"]
    assert [(e["ok"], e.get("masked_exit"), e.get("printed_exits")) for e in events] == [
        (True, 0, [1, 0]),
        (False, 1, None),
        (False, 1, None),
        (True, None, None),
        (True, None, None),
    ]
