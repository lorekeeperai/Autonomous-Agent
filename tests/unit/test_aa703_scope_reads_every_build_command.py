"""The scope rule reads every build command of a compound line.

In `for m in a b; do mvn -o -q -pl $m test; done` the simple command after the `;` reads
`do mvn …`. A shell keyword that opens a list (`do`, `then`, `else`, `{`, `!`, …) is skipped like a
command prefix, a backtick ends a simple command like `$(`, every `mvn` of the line is judged on
its own - its own directory and its own `-pl` - and a `-pl` the rule cannot read (a shell variable,
a command substitution) is refused with the sentence the brief carries: name modules literally.
"""

from __future__ import annotations

import pytest

from autonomous_agent.build_commands import is_build_command
from autonomous_agent.guardrails.hooks import scope_violation
from autonomous_agent.maven_reactor import maven_selection
from autonomous_agent.roles.factory import MAVEN_LITERAL_MODULES_SENTENCE
from autonomous_agent.toolchain import MAVEN, NODE

ROOT = "/workspace"
SCOPE = ["svc-alpha/", "svc-beta/"]


def _why(command: str, scope: list[str] | None = None) -> str | None:
    return scope_violation(command, SCOPE if scope is None else scope, MAVEN, cwd=ROOT)


def test_a_build_command_inside_a_shell_loop_is_scoped() -> None:
    # `mvn` directly after `do`, its module a shell variable. A loop over values written on the
    # line is judged per value: the one outside the write set is named; a loop whose values are
    # not on the line is refused for the variable.
    why = _why("for m in svc-alpha svc-gamma; do mvn -o -q -pl $m test; done")
    assert why is not None
    assert "`svc-gamma`" in why and MAVEN_LITERAL_MODULES_SENTENCE not in why
    assert _why("for m in svc-alpha svc-beta; do mvn -o -q -pl $m test; done") is None
    why = _why("for m in $MODULES; do mvn -o -q -pl $m test; done")
    assert why is not None
    assert "`$m`" in why and MAVEN_LITERAL_MODULES_SENTENCE in why
    # A loop over a literal module outside the write set is refused naming it ...
    why = _why("for t in OneTest TwoTest; do mvn -o -q -pl svc-gamma test -Dtest=$t; done")
    assert why is not None and "`svc-gamma`" in why
    assert MAVEN_LITERAL_MODULES_SENTENCE not in why
    # ... a whole-tree build inside one too ...
    why = _why("for t in OneTest TwoTest; do mvn -o -q test -Dtest=$t; done")
    assert why is not None and "whole tree" in why
    # ... and a loop over in-scope literal modules passes.
    assert _why("for t in OneTest TwoTest; do mvn -o -q -pl svc-alpha test -Dtest=$t; done") is None
    assert (
        _why("for i in 1 2; do mvn -o -q -pl svc-alpha,svc-beta test > /tmp/S-7/$i.log 2>&1; done")
        is None
    )


@pytest.mark.parametrize(
    "line",
    [
        "for i in 1 2; do {mvn}; done",
        "while true; do {mvn}; break; done",
        "if true; then {mvn}; fi",
        "if false; then echo no; else {mvn}; fi",
        "if false; then echo no; elif {mvn}; then echo ok; fi",
        "if {mvn}; then echo ok; fi",
        "if ! {mvn}; then echo red; fi",
        "while ! {mvn}; do sleep 1; done",
        "until {mvn}; do sleep 1; done",
        "{ {mvn}; }",
        "({mvn})",
        "true && {mvn}",
        "false || {mvn}",
        "true; {mvn}",
        "true | {mvn}",
        "out=$({mvn})",
        "out=`{mvn}`",
        "for i in 1 2\ndo\n  {mvn}\ndone",
        "time {mvn}",
        "case x in x) {mvn};; esac",
    ],
)
def test_every_position_of_a_compound_command_is_scoped(line: str) -> None:
    outside = line.replace("{mvn}", "mvn -o -q -pl svc-gamma test")
    why = _why(outside)
    assert why is not None and "`svc-gamma`" in why, outside
    whole = line.replace("{mvn}", "mvn -o -q test")
    why = _why(whole)
    assert why is not None and "whole tree" in why, whole
    inside = line.replace("{mvn}", "mvn -o -q -pl svc-alpha test")
    assert _why(inside) is None, inside
    assert is_build_command(inside), inside


@pytest.mark.parametrize(
    "selector",
    [
        "-pl $m",
        "-pl ${m}",
        '-pl "$m"',
        "-pl svc-alpha,$m",
        "-pl svc-$m",
        "--projects $m",
        "--projects=$m",
        "-pl=$m",
        "-pl $(cat /tmp/S-7/modules)",
        "-pl `cat /tmp/S-7/modules`",
    ],
)
def test_a_module_the_rule_cannot_read_is_refused_with_the_literal_sentence(selector: str) -> None:
    for line in (
        f"mvn -o -q {selector} test",
        # a loop whose values are not on the line (one over literal values is read)
        f"for m in $MODULES; do mvn -o -q {selector} test; done",
        f"m=svc-alpha; cd {ROOT} && mvn -o -q {selector} test",
    ):
        why = _why(line)
        assert why is not None and MAVEN_LITERAL_MODULES_SENTENCE in why, line
        # Also where no write set is declared: any module is accepted there, but it has to be read.
        why = _why(line, scope=[])
        assert why is not None and MAVEN_LITERAL_MODULES_SENTENCE in why, line
        # The integration pass (no scope) is unrestricted.
        assert scope_violation(line, None, MAVEN, cwd=ROOT) is None


def test_each_build_of_a_line_is_judged_on_its_own() -> None:
    # A second `mvn` does not borrow the first one's `-pl` ...
    why = _why("mvn -o -q -pl svc-alpha test; mvn -o -q test")
    assert why is not None and "whole tree" in why
    why = _why("mvn -o -q -pl svc-alpha test && mvn -o -q -pl svc-gamma test")
    assert why is not None and "`svc-gamma`" in why
    # ... nor its directory.
    why = _why("cd svc-alpha && mvn -o -q test; cd ../svc-gamma && mvn -o -q test")
    assert why is not None and "`svc-gamma`" in why
    assert _why("cd svc-alpha && mvn -o -q test; cd ../svc-beta && mvn -o -q test") is None
    assert _why("mvn -o -q -pl svc-alpha test && mvn -o -q -pl svc-beta test") is None
    # A version print beside a build does not wave the build through.
    why = _why("mvn -v; mvn -o -q test")
    assert why is not None and "whole tree" in why
    assert _why("mvn -v; mvn -o -q -pl svc-alpha test") is None
    assert _why("mvn -v") is None


@pytest.mark.parametrize(
    "line",
    [
        "for f in a b; do echo $f; done",
        "for f in a b; do grep -c mvn $f.log; done",
        "if grep -q FAIL /tmp/S-7/test.log; then echo do mvn; fi",
        "echo 'do mvn -pl $m test'",
        "cat docs/do-mvn.md | head",
        "ls svc-gamma && do_mvn=1",
        "git log --oneline | head -3",
    ],
)
def test_a_line_without_a_build_is_unchanged(line: str) -> None:
    assert not is_build_command(line), line
    assert _why(line) is None, line
    assert scope_violation(line, SCOPE, NODE, cwd=ROOT) is None, line


def test_a_node_build_inside_a_loop_is_scoped_too() -> None:
    scope = ["scratch/repo-a/"]
    inside = "for i in 1 2; do npm --prefix scratch/repo-a run test:unit; done"
    outside = "for i in 1 2; do npm --prefix scratch/repo-b run test:unit; done"
    assert scope_violation(inside, scope, NODE, cwd=ROOT) is None
    assert scope_violation(outside, scope, NODE, cwd=ROOT) is not None


def test_the_build_lock_reads_the_loop_as_the_same_build() -> None:
    # The lock's own reader (`maven_reactor.maven_selection`) names the module the looped build
    # selects.
    looped = "for t in OneTest TwoTest; do mvn -o -q -pl svc-alpha -am test -Dtest=$t; done"
    selection = maven_selection(looped)
    assert selection is not None
    assert selection.modules == ("svc-alpha",) and selection.also_make
    assert maven_selection("for f in a b; do echo $f; done") is None
