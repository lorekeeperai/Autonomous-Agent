"""A build inside a `for` loop over values written on the line is judged per iteration.

`for m in mod-a mod-b; do mvn -o -q -pl $m test; done` and `for d in scratch/repo-a scratch/repo-b;
do (cd $d && npm test); done` are how a child runs the tests of the few things it touched. The
values *are* on the line: the scope rule reads such a loop as its body once per value
(`build_commands.unrolled_loops`) and judges every iteration's target on its own. A loop whose
values are not on the line (a variable, a glob, a command's output) is refused, and the refusal
says what form would be read. The reading only ever lifts a refusal: a line the rule passes as
written passes.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from autonomous_agent.build_commands import build_invocations, unrolled_loops
from autonomous_agent.guardrails.hooks import (
    LOOP_VALUES_SENTENCE,
    RULE_SCOPE,
    Guardrail,
    scope_violation,
)
from autonomous_agent.toolchain import MAVEN, MAVEN_LITERAL_MODULES_SENTENCE, NODE

MAVEN_SCOPE = ("mod-a/src/main/java/A.java", "mod-b/")
NODE_SCOPE = ("scratch/repo-a/src/a.js", "scratch/repo-b/src/b.js")

#: Loops over literal values whose every iteration is in scope: (line, toolchain, scope).
IN_SCOPE = [
    ("for m in mod-a mod-b; do mvn -o -q -pl $m test; done", MAVEN, MAVEN_SCOPE),
    (
        "for m in mod-a mod-b; do mvn -o -q -pl ${m} -am test > /tmp/S-1/$m.log 2>&1; done",
        MAVEN,
        MAVEN_SCOPE,
    ),
    (
        'for m in mod-a mod-b\ndo\n  mvn -o -q -pl $m test\n  echo "$m rc=$?"\ndone',
        MAVEN,
        MAVEN_SCOPE,
    ),
    ("for m in mod-a mod-b; do (cd $m && mvn -o -q test); done", MAVEN, MAVEN_SCOPE),
    (
        "for t in ATest BTest; do mvn -o -q -pl mod-a test -Dtest=$t; done | tail -5",
        MAVEN,
        MAVEN_SCOPE,
    ),
    (
        "for d in scratch/repo-a scratch/repo-b; do (cd $d && npm run test:unit); done",
        NODE,
        NODE_SCOPE,
    ),
    (
        'for d in repo-a repo-b; do (cd "scratch/$d" && timeout -s KILL 300 npm test > /tmp/$d.log 2>&1; echo "$d rc=$?"); done',
        NODE,
        NODE_SCOPE,
    ),
    ("for d in scratch/repo-a scratch/repo-b; do npm --prefix $d test; done", NODE, NODE_SCOPE),
    (
        "cd scratch/repo-a && for f in test/a.test.js test/b.test.js; do npx jest $f; done",
        NODE,
        NODE_SCOPE,
    ),
    # two loops, and a loop inside a loop
    (
        "for m in mod-a; do mvn -o -q -pl $m test; done; for n in mod-b; do mvn -o -q -pl $n test; done",
        MAVEN,
        MAVEN_SCOPE,
    ),
    (
        "for m in mod-a mod-b; do for t in ATest BTest; do mvn -o -q -pl $m test -Dtest=$t; done; done",
        MAVEN,
        MAVEN_SCOPE,
    ),
]

#: The same loops with one value outside the scope: the refusal names that value.
OUT_OF_SCOPE = [
    ("for m in mod-a mod-z; do mvn -o -q -pl $m test; done", MAVEN, MAVEN_SCOPE, "mod-z"),
    ("for m in mod-a mod-z; do (cd $m && mvn -o -q test); done", MAVEN, MAVEN_SCOPE, "mod-z"),
    (
        "for d in scratch/repo-a scratch/repo-z; do (cd $d && npm test); done",
        NODE,
        NODE_SCOPE,
        "scratch/repo-z",
    ),
    (
        "for d in repo-a repo-z; do npm --prefix scratch/$d test; done",
        NODE,
        NODE_SCOPE,
        "scratch/repo-z",
    ),
]

#: Loops whose values are not on the line, or whose body does not use the variable plainly.
#: A refused module list ends with the brief's own sentence, which names the loop that
#: is read; the loop-values sentence is not said after it.
UNKNOWN_MODULE_LIST = [
    ("for m in $MODULES; do mvn -o -q -pl $m test; done", MAVEN, MAVEN_SCOPE, "m"),
    ("for m in $(ls -d mod-*); do mvn -o -q -pl $m test; done", MAVEN, MAVEN_SCOPE, "m"),
]
UNKNOWN = [
    ("for m in mod-*; do (cd $m && mvn -o -q test); done", MAVEN, MAVEN_SCOPE, "m"),
    ("for d in scratch/*/; do (cd $d && npm test); done", NODE, NODE_SCOPE, "d"),
    ("for d in scratch/repo-{a,b}; do (cd $d && npm test); done", NODE, NODE_SCOPE, "d"),
    ('for d in "$@"; do (cd $d && npm test); done', NODE, NODE_SCOPE, "d"),
    ("for d in `cat /tmp/repos.txt`; do (cd scratch/$d && npm test); done", NODE, NODE_SCOPE, "d"),
    # literal values, a body that trims or reassigns the variable
    (
        "for d in scratch/repo-a/ scratch/repo-b/; do (cd ${d%/} && npm test); done",
        NODE,
        NODE_SCOPE,
        "d",
    ),
    ("for d in repo-a repo-b; do d=scratch/$d; (cd $d && npm test); done", NODE, NODE_SCOPE, "d"),
]


def _unrolled(line: str) -> str:
    text, unknown = unrolled_loops(line)
    assert unknown == ()
    return text


def test_a_loop_over_literal_values_is_read_as_its_body_once_per_value() -> None:
    line = "for m in mod-a mod-b; do mvn -o -q -pl $m test > /tmp/$m.log; done; echo finished"
    text = _unrolled(line)
    assert "for " not in text and "done" not in text and "$m" not in text
    assert [arguments for _dir, _tool, arguments in build_invocations(text, ".")] == [
        ["-o", "-q", "-pl", "mod-a", "test", ">", "/tmp/mod-a.log"],
        ["-o", "-q", "-pl", "mod-b", "test", ">", "/tmp/mod-b.log"],
    ]
    assert text.rstrip().endswith("echo finished")
    # the directory of each iteration
    text = _unrolled("for d in scratch/repo-a scratch/repo-b; do (cd $d && npm test); done")
    assert [directory for directory, _tool, _arguments in build_invocations(text, ".")] == [
        "scratch/repo-a",
        "scratch/repo-b",
    ]
    # a `cd` without a subshell lasts into the next iteration, as in the shell
    text = _unrolled("for d in a b; do cd $d && npm test; done")
    assert [directory for directory, _tool, _arguments in build_invocations(text, ".")] == [
        "a",
        "a/b",
    ]
    # a loop over literal values inside one whose values are unknown is still written out
    text, unknown = unrolled_loops(
        "for d in scratch/*/; do for t in a.test.js b.test.js; do npx jest $t; done; done"
    )
    assert unknown == () and "npx jest a.test.js" in text and "npx jest b.test.js" in text
    # another variable of the same prefix is not the loop's
    text = _unrolled("for m in mod-a; do echo $mx ${m}x '$m'; mvn -pl $m test; done")
    assert "$mx" in text and "mod-ax" in text


def test_a_line_without_a_literal_loop_is_returned_as_written() -> None:
    for line in (
        "mvn -o -q -pl mod-a test",
        "echo 'for m in a b; do mvn -pl $m test; done'",
        "while read m; do mvn -o -q -pl $m test; done < /tmp/mods.txt",
        "for ((i=0;i<3;i++)); do mvn -o -q -pl mod-a test; done",
        'git commit -m "for m in a b; do x; done"',
        "for m in mod-a mod-b; do mvn -pl $m test",  # no `done`
    ):
        assert unrolled_loops(line)[0] == line, line


def test_a_loop_whose_values_are_not_on_the_line_is_named() -> None:
    for line, _toolchain, _scope, name in [*UNKNOWN_MODULE_LIST, *UNKNOWN]:
        text, unknown = unrolled_loops(line)
        assert text == line and unknown == (name,), line
    # no build in the body: nothing to name
    assert unrolled_loops("for f in $(ls); do echo $f; done; npm test")[1] == ()


@pytest.mark.parametrize(("line", "toolchain", "scope"), IN_SCOPE)
def test_each_iteration_in_scope_passes(line: str, toolchain, scope) -> None:  # type: ignore[no-untyped-def]
    assert scope_violation(line, scope, toolchain) is None, line


@pytest.mark.parametrize(("line", "toolchain", "scope", "named"), OUT_OF_SCOPE)
def test_an_iteration_out_of_scope_is_refused_by_its_own_target(  # type: ignore[no-untyped-def]
    line: str, toolchain, scope, named: str
) -> None:
    why = scope_violation(line, scope, toolchain)
    assert why is not None and f"`{named}`" in why, why
    assert "outside your story's write set" in why
    assert LOOP_VALUES_SENTENCE.split("{")[0] not in why


@pytest.mark.parametrize(("line", "toolchain", "scope", "name"), UNKNOWN)
def test_an_unknown_loop_keeps_its_refusal_and_is_told_the_form_that_is_read(  # type: ignore[no-untyped-def]
    line: str, toolchain, scope, name: str
) -> None:
    why = scope_violation(line, scope, toolchain)
    assert why is not None
    assert why.endswith(LOOP_VALUES_SENTENCE.format(name=name)), why
    assert f"`for {name} in <a> <b>; do …; done`" in why


@pytest.mark.parametrize(("line", "toolchain", "scope", "name"), UNKNOWN_MODULE_LIST)
def test_an_unknown_loop_around_a_module_list_is_told_the_form_once(  # type: ignore[no-untyped-def]
    line: str, toolchain, scope, name: str
) -> None:
    why = scope_violation(line, scope, toolchain)
    assert why is not None and why.endswith(MAVEN_LITERAL_MODULES_SENTENCE), why
    assert LOOP_VALUES_SENTENCE.split("{")[0] not in why


def test_a_refusal_without_a_loop_is_worded_as_before() -> None:
    why = scope_violation("cd $D && npm test", NODE_SCOPE, NODE)
    assert why is not None and "for " not in why
    why = scope_violation("mvn -o -q -pl $M test", MAVEN_SCOPE, MAVEN)
    # The brief's own sentence, which ends this refusal, names the loop that is read;
    # the loop-values sentence is only a loop's.
    assert why is not None and LOOP_VALUES_SENTENCE.split("{")[0] not in why


def test_the_reading_only_lifts_a_refusal() -> None:
    """A line the rule passes as written is not judged again on its iterations. Under an undeclared
    scope a build after a `cd` into the loop variable passes, whatever the values are."""
    line = "for d in scratch /tmp/elsewhere; do (cd $d && npm test); done"
    assert scope_violation(line, (), NODE) is None
    # the integration pass is unrestricted
    assert scope_violation(line, None, NODE) is None
    assert scope_violation("for m in $(ls); do mvn -pl $m test; done", None, MAVEN) is None


def _event(command: str) -> MagicMock:
    event = MagicMock()
    event.cancel_tool = False
    event.tool_use = {"name": "sandbox_shell", "input": {"command": command}}
    return event


def test_through_the_guard_a_literal_loop_runs_and_an_unknown_one_stays_soft() -> None:
    guard = Guardrail(
        role="developer[S-1]",
        allowed_tools={"sandbox_shell"},
        workspace=Path("/tmp/ws"),
        container_tools={"sandbox_shell"},
        container_root="/workspace",
        build_scope=NODE_SCOPE,
        soft=True,
        max_soft_refusals=3,
        toolchain=NODE,
    )
    event = _event("for d in scratch/repo-a scratch/repo-b; do (cd $d && npm test); done")
    guard._before_tool_call(event)
    assert event.cancel_tool is False and guard.refusals == []
    event = _event("for d in scratch/*/; do (cd $d && npm test); done")
    guard._before_tool_call(event)
    assert LOOP_VALUES_SENTENCE.format(name="d") in str(event.cancel_tool)
    assert "refusal 1 of 3" in str(event.cancel_tool)
    assert [(r.rule, r.hard) for r in guard.refusals] == [(RULE_SCOPE, False)]
