"""The single-tree child brief names the loop that is read, and carries the
exit-status sentence the many-repository brief has.

A `for` loop over values written on the line is read by the scope rule and keyed per iteration by
the lock, so the Maven reactor brief names that form instead of forbidding every loop. It also
carries the counterpart of the Node note's status sentence: a line that prints `$?` through an
`echo` exits 0 whatever the build did.
"""

from __future__ import annotations

from autonomous_agent.guardrails.hooks import scope_violation
from autonomous_agent.roles.factory import _developer_build_steps, integration_brief
from autonomous_agent.toolchain import (
    MAVEN,
    MAVEN_LITERAL_MODULES_SENTENCE,
    NODE,
    NODE_STATUS_SENTENCE,
    STATUS_SENTENCE,
)

SCOPE = ["mod-a/", "mod-b/"]


def test_the_sentence_names_the_loop_that_is_read_and_the_variable_that_is_not() -> None:
    sentence = MAVEN_LITERAL_MODULES_SENTENCE
    assert "never through a shell variable or a loop" not in sentence
    assert sentence.startswith("Name every module literally after `-pl`")
    assert "`for m in <module-a> <module-b>; do … -pl $m …; done`" in sentence
    assert "`-pl $MODULES`" in sentence
    assert len(sentence.split()) <= 50  # one clause for the loop, one for the variable
    assert _developer_build_steps("S-1", True, MAVEN).count(sentence) == 1


def test_the_forms_the_sentence_names_are_the_ones_the_rule_reads() -> None:
    comma = "mvn -o -q -pl mod-a,mod-b test > /tmp/S-1/test.log 2>&1"
    loop = "for m in mod-a mod-b; do mvn -o -q -pl $m test > /tmp/S-1/$m.log 2>&1; done"
    variable = "mvn -o -q -pl $MODULES test > /tmp/S-1/test.log 2>&1"
    assert scope_violation(comma, SCOPE, MAVEN, cwd="/workspace") is None
    assert scope_violation(loop, SCOPE, MAVEN, cwd="/workspace") is None
    refused = scope_violation(variable, SCOPE, MAVEN, cwd="/workspace")
    assert refused is not None and refused.endswith(MAVEN_LITERAL_MODULES_SENTENCE)
    # a loop over a module outside the write set is refused for the module, not for the loop
    outside = loop.replace("mod-b;", "mod-c;")
    refused = scope_violation(outside, SCOPE, MAVEN, cwd="/workspace")
    assert refused is not None and "mod-c" in refused


def test_the_maven_child_briefs_carry_the_status_sentence_once() -> None:
    assert STATUS_SENTENCE == NODE_STATUS_SENTENCE  # one sentence, both toolchains
    assert "`[exit N]`" in STATUS_SENTENCE and "`exit $rc`" in STATUS_SENTENCE
    for multirepo in (False, True):
        for story in ("S-1", None):
            steps = _developer_build_steps(story, True, MAVEN, multirepo=multirepo)
            assert steps.count(STATUS_SENTENCE) == 1, (story, multirepo)
    # the Node brief keeps its one copy (in the toolchain's note); a Developer without a shell
    # runs nothing and is told nothing
    assert _developer_build_steps("S-1", True, NODE).count(STATUS_SENTENCE) == 1
    assert STATUS_SENTENCE not in _developer_build_steps("S-1", False, MAVEN)


def test_the_integration_brief_is_under_its_cap() -> None:
    """The integration brief carries the status sentence once and stays within its word cap."""
    for bound in (2, 3, 10):
        maven = integration_brief(bound)
        assert maven.count(STATUS_SENTENCE) == 1 and len(maven.split()) < 640
        node = integration_brief(bound, toolchain=NODE)
        assert node.count(STATUS_SENTENCE) == 1 and len(node.split()) < 640
