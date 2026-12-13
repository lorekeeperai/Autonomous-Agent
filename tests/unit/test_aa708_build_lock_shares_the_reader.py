"""The build lock reads a command line with the shared reader of `build_commands`, not its own copy.

The lock reads `build_commands.build_invocations` - the reader the scope rule uses - and takes the
keys of each build of a line on its own: `setsid mvn -pl a test` is a build that takes a lock, and
`mvn -pl a test; mvn test` holds the whole tree for its second build.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest

from autonomous_agent import maven_reactor
from autonomous_agent.build_commands import is_build_command
from autonomous_agent.guardrails.hooks import maven_builds
from autonomous_agent.maven_reactor import (
    WHOLE_TREE,
    MavenSelection,
    lock_keys,
    maven_selection,
    maven_selections,
)

#: One table of lines for both readers: the line and the modules each of its Maven builds selects
#: (`[]` - the whole tree), in order. Prefixes, shell keywords, loops, nested shells.
LINES: list[tuple[str, list[list[str]]]] = [
    ("mvn -o -q -pl svc-alpha test", [["svc-alpha"]]),
    ("mvn -o test", [[]]),
    ("timeout 600 mvn -o -q -pl svc-alpha test", [["svc-alpha"]]),
    ("time mvn -o -q -pl svc-alpha test", [["svc-alpha"]]),
    ("nice -n 5 mvn -o -q -pl svc-alpha test", [["svc-alpha"]]),
    ("setsid mvn -o -q -pl svc-alpha test", [["svc-alpha"]]),
    ("env JAVA_OPTS=-Xmx1g mvn -o -q -pl svc-alpha test", [["svc-alpha"]]),
    ("exec mvn -o -q --projects=svc-alpha,svc-beta test", [["svc-alpha", "svc-beta"]]),
    ("MAVEN_OPTS=-Xmx1g ./mvnw -o -q -pl svc-alpha test", [["svc-alpha"]]),
    ("cd /workspace && mvn -o -q -f svc-beta/pom.xml test", [["svc-beta"]]),
    ("for t in OneTest TwoTest; do mvn -o -q -pl svc-alpha test -Dtest=$t; done", [["svc-alpha"]]),
    (
        "if mvn -o -q -pl svc-alpha test; then echo ok; else mvn -o -q -pl svc-beta test; fi",
        [["svc-alpha"], ["svc-beta"]],
    ),
    ("while ! mvn -o -q -pl svc-alpha test; do sleep 1; done", [["svc-alpha"]]),
    ("{ mvn -o -q -pl svc-alpha test; }", [["svc-alpha"]]),
    ("out=$(mvn -o -q -pl svc-alpha test)", [["svc-alpha"]]),
    ("out=`mvn -o -q -pl svc-alpha test`", [["svc-alpha"]]),
    ("mvn -o -q -pl svc-alpha test; mvn -o -q test", [["svc-alpha"], []]),
    ("mvn -o -q -pl svc-alpha test && mvn -o -q -pl svc-beta test", [["svc-alpha"], ["svc-beta"]]),
    ("mvn -v; mvn -o -q -pl svc-alpha test", [["svc-alpha"]]),
    ("rm -f svc-alpha/target/x.class && mvn -o -q -pl svc-alpha test", [["svc-alpha"]]),
    ("bash -c 'mvn -o -q -pl svc-alpha test'", [["svc-alpha"]]),
    ("timeout 600 sh -c 'mvn -o -q test; echo $?'", [[]]),
    ("mvn -v", []),
    ("grep -rn mvn . ; ls", []),
    ("echo 'do mvn -pl svc-alpha test'", []),
    ("for f in a b; do echo $f; done", []),
]


def _keys(modules: list[list[str]]) -> frozenset[str] | None:
    if not modules:
        return None
    if any(not build for build in modules):
        return frozenset({WHOLE_TREE})
    return frozenset(module for build in modules for module in build)


@pytest.mark.parametrize(("line", "modules"), LINES)
def test_the_lock_and_the_rules_agree_on_every_line(
    line: str, modules: list[list[str]], tmp_path: Path
) -> None:
    # The rules' reading ...
    assert maven_builds(line) == modules, line
    # ... is the lock's, build by build ...
    assert [list(selection.modules) for selection in maven_selections(line)] == modules, line
    # ... and so are the keys: a build takes a lock exactly when the rules see one.
    assert lock_keys(line, tmp_path) == _keys(modules), line
    if modules:
        assert is_build_command(line), line


def test_no_second_prefix_list_or_argument_reader_remains() -> None:
    for name in ("_COMMAND_PREFIXES", "_ENV_ASSIGNMENT", "_maven_arguments", "_SHELL_KEYWORDS"):
        assert not hasattr(maven_reactor, name), name
    source = inspect.getsource(maven_reactor)
    assert "import shlex" not in source and "_SIMPLE_COMMAND_SPLIT" not in source
    assert "build_invocations" in source


def test_each_build_of_a_line_takes_its_own_keys(tmp_path: Path) -> None:
    # A whole-tree build beside a narrow one holds the whole tree ...
    assert lock_keys("mvn -o -q -pl svc-alpha test; mvn -o -q test", tmp_path) == {WHOLE_TREE}
    assert lock_keys("mvn -o -q test && mvn -o -q -pl svc-alpha test", tmp_path) == {WHOLE_TREE}
    # ... two narrow ones hold both modules, an exclusion anywhere the whole tree.
    assert lock_keys("mvn -pl svc-alpha test; mvn -pl svc-beta test", tmp_path) == {
        "svc-alpha",
        "svc-beta",
    }
    assert lock_keys("mvn -pl svc-alpha test; mvn -pl '!svc-beta' test", tmp_path) == {WHOLE_TREE}
    # `-am` belongs to the build that names it.
    assert maven_selections("mvn -pl svc-alpha -am test; mvn -pl svc-beta test") == [
        MavenSelection(("svc-alpha",), True),
        MavenSelection(("svc-beta",), False),
    ]


def test_a_build_through_eval_or_xargs_holds_the_whole_tree(tmp_path: Path) -> None:
    # What the tool receives is not on the line, so no narrower key can be trusted.
    assert lock_keys("echo svc-beta | xargs mvn -o -q -pl svc-alpha test -pl", tmp_path) == {
        WHOLE_TREE
    }
    assert lock_keys("eval 'mvn -o -q -pl svc-alpha test'", tmp_path) == {WHOLE_TREE}
    assert lock_keys("ls | xargs grep -l mvn", tmp_path) is None


def test_single_builds_select_as_before() -> None:
    assert maven_selection("mvn -o -q -pl a -am test") == MavenSelection(("a",), True)
    assert maven_selection("cd /workspace && mvn --projects=a,c --also-make verify") == (
        MavenSelection(("a", "c"), True)
    )
    assert maven_selection("timeout 600 mvn -f b/pom.xml test") == MavenSelection(("b",), False)
    assert maven_selection("mvn -o test") == MavenSelection((), False)
    assert maven_selection("mvn -v") is None
    assert maven_selection("cat x | grep mvn") is None
    # The line's selection is its builds' selections in order.
    assert maven_selection("mvn -v && mvn -pl c test") == MavenSelection(("c",), False)
    assert maven_selection("mvn -pl a test; mvn -pl b -am test") == MavenSelection(("a", "b"), True)


def test_a_build_of_another_toolchain_is_a_whole_tree_build_to_the_maven_lock(
    tmp_path: Path,
) -> None:
    assert lock_keys("npm test", tmp_path) == {WHOLE_TREE}
    assert lock_keys("cd svc-alpha && npm run test:unit", tmp_path) == {WHOLE_TREE}
