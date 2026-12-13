"""The Node scope rule and the parallel-build and module-list checks judge each build of a compound
command on its own.

Every reader takes a line through `build_commands.build_invocations`: the Node scope rule judges
the directory of each build, so a second build in another directory of the same line is seen; the
parallel-build rule and the module list keep the `-pl` entries of each build apart, so a whole-tree
parallel build after a narrow one on the same line is seen.
"""

from __future__ import annotations

import pytest

from autonomous_agent.build_commands import maven_threads, maven_threads_of
from autonomous_agent.guardrails.hooks import (
    RULE_THREADS,
    maven_builds,
    maven_modules,
    node_scope_violation,
    scope_violation,
    threads_violation,
)
from autonomous_agent.toolchain import NODE

ROOT = "/workspace"
SCOPE = ["scratch/repo-a/"]


def _node(command: str, scope: list[str] | None = None) -> str | None:
    return scope_violation(command, SCOPE if scope is None else scope, NODE, cwd=ROOT)


def test_a_second_build_of_a_compound_command_is_judged_on_its_own() -> None:
    # Node: the second build runs in a repository the story does not write under.
    why = _node("cd scratch/repo-a && npm run test:unit; cd ../repo-b && npm run test:unit")
    assert why is not None and "`scratch/repo-b`" in why
    # Maven, the integration pass's parallel rule: the whole-tree parallel build is the second one.
    why = threads_violation("mvn -o -q -pl svc-alpha test && mvn -o -T 1C test")
    assert why is not None and RULE_THREADS in why and "`-T 1C`" in why
    # The module list keeps the builds apart: the second one selects nothing - the whole tree.
    assert maven_builds("mvn -o -q -pl svc-alpha test && mvn -o -T 1C test") == [["svc-alpha"], []]


@pytest.mark.parametrize(
    "line",
    [
        "cd scratch/repo-a && npm run test:unit; cd ../repo-b && npm run test:unit",
        "npm --prefix scratch/repo-a test && npm --prefix scratch/repo-b test",
        "npm --prefix scratch/repo-a test; cd scratch && npm test",
        "cd scratch/repo-a && npm test; cd /tmp/elsewhere && npm test",
        "for r in 1 2; do npm --prefix scratch/repo-a test; npx --prefix scratch/repo-b jest; done",
        "npm test && yarn --cwd scratch/repo-b test",
    ],
)
def test_a_later_node_build_outside_the_scope_is_refused(line: str) -> None:
    assert _node(line) is not None, line
    assert node_scope_violation(line, SCOPE, cwd=ROOT) is not None, line
    # The integration pass (no scope) is unrestricted.
    assert node_scope_violation(line, None, cwd=ROOT) is None, line


def test_the_refusal_says_how_to_write_the_node_build() -> None:
    why = _node("npm --prefix scratch/repo-a test && npm --prefix scratch/repo-b test")
    assert why is not None
    assert "`scratch/repo-b`" in why and "`scratch/repo-a/`" in why
    assert "test only the start repository or `scratch/<repo>`" in why
    why = _node("npm --prefix scratch/repo-a test; cd scratch && npm test")
    assert why is not None and "whole estate" in why and "inside one repository" in why


@pytest.mark.parametrize(
    "line",
    [
        "npm test",
        "cd scratch/repo-a && npm run test:unit",
        "npm --prefix scratch/repo-a run test:unit",
        "cd scratch/repo-a && npm ci && npm run test:unit",
        "npm test; cd scratch/repo-a && npm test",
        "cd scratch/repo-a && npm test; cd ../.. && npm test",
        "for i in 1 2; do npm --prefix scratch/repo-a test; done",
        "ls scratch/repo-b && cd scratch/repo-a && npm test",
        "cd scratch/repo-b && git log --oneline | head -3",
        "grep -c npm scratch/repo-b/package.json",
    ],
)
def test_node_builds_inside_the_scope_pass_as_before(line: str) -> None:
    assert _node(line) is None, line


def test_single_node_builds_are_refused_as_before() -> None:
    why = _node("cd scratch/repo-b && npm test")
    assert why is not None and "`scratch/repo-b`" in why
    why = _node("cd scratch && npm test")
    assert why is not None and "whole estate" in why
    why = _node("cd .. && npm test")
    assert why is not None and "`..`" in why
    # An undeclared scope accepts any single repository and still refuses the estate.
    assert _node("cd scratch/repo-b && npm test", scope=[]) is None
    assert _node("cd scratch/repo-b && npm test; cd .. && npm test", scope=[]) is not None


@pytest.mark.parametrize(
    "line",
    [
        "mvn -o -q -pl svc-alpha test && mvn -o -T 1C test",
        "mvn -o -q -pl svc-alpha test; mvn -o --threads=2 test",
        "mvn -o -T 2 test && mvn -o -q -pl svc-alpha test",
        "mvn -v; mvn -o -T2 test",
        "for i in 1 2; do mvn -o -q -pl svc-alpha test; mvn -T 1C -o test; done",
    ],
)
def test_a_whole_tree_parallel_build_beside_a_narrow_one_is_refused(line: str) -> None:
    why = threads_violation(line)
    assert why is not None and RULE_THREADS in why, line
    # The refusal says how to write it instead.
    assert "without `-T`" in why and "-pl <modules> -amd" in why


@pytest.mark.parametrize(
    "line",
    [
        "mvn -o test",
        "mvn -o -T 2 -pl svc-alpha -amd test",
        "mvn -o -T 2 -pl svc-alpha test && mvn -o test",
        "mvn -o test && mvn -o -T 2 -pl svc-alpha test",
        "mvn -o -T 1C -pl svc-alpha test; mvn -o --threads 2 --projects svc-beta test",
        "mvn -v",
        "tar -T list -cf out.tar; mvn -o test",
        "echo mvn -T 2 test",
        "npm test",
    ],
)
def test_parallel_scoped_builds_and_serial_whole_tree_builds_pass(line: str) -> None:
    assert threads_violation(line) is None, line


def test_single_parallel_builds_are_judged_as_before() -> None:
    why = threads_violation("mvn -o -T 1C test")
    assert why is not None and "`-T 1C`" in why
    why = threads_violation("cd /workspace && timeout 600 mvn -o --threads 2 -fae test")
    assert why is not None and "`-T 2`" in why
    assert threads_violation("mvn -o -T 1C -pl svc-alpha,svc-beta -amd test") is None


def test_threads_are_read_per_build() -> None:
    assert maven_threads_of(["-o", "-T", "1C", "test"]) == "1C"
    assert maven_threads_of(["-o", "-T2", "test"]) == "2"
    assert maven_threads_of(["--threads=4", "test"]) == "4"
    assert maven_threads_of(["-o", "test", "&", "-T", "2"]) is None
    assert maven_threads_of(["-o", "-pl", "svc-alpha", "test"]) is None
    # The line's reader: the first value any Maven build of the line names.
    assert maven_threads("mvn -o -pl svc-alpha test && mvn -T 1C test") == "1C"
    assert maven_threads("tar -T list") is None


def test_the_module_list_is_kept_per_build() -> None:
    assert maven_builds("mvn -o -q -pl svc-alpha,svc-beta test") == [["svc-alpha", "svc-beta"]]
    assert maven_builds("mvn -o test") == [[]]
    assert maven_builds("mvn -o -pl svc-alpha test; mvn -o test; mvn -f svc-beta/pom.xml test") == [
        ["svc-alpha"],
        [],
        ["svc-beta"],
    ]
    # A version print is no build; a line without Maven has none.
    assert maven_builds("mvn -v; mvn -o -pl svc-alpha test") == [["svc-alpha"]]
    assert maven_builds("mvn -v") == []
    assert maven_builds("npm test") == []
    assert maven_builds(f"mvn -f {ROOT}/pom.xml -pl svc-alpha test", cwd=ROOT) == [["svc-alpha"]]
    # The flat list is the builds' lists in order; a version print beside a build does not hide it.
    assert maven_modules("mvn -o -pl svc-alpha test; mvn -o -pl svc-beta test") == [
        "svc-alpha",
        "svc-beta",
    ]
    assert maven_modules("mvn -v; mvn -o -pl svc-alpha test") == ["svc-alpha"]
    assert maven_modules("mvn -o test") == []
    assert maven_modules("mvn -v") is None
    assert maven_modules("npm test") is None
