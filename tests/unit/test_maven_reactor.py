"""Lock keys from the command and the reactor.

`autonomous_agent/maven_reactor.py` is a leaf beside `build_commands`: it reads a Maven command line's
`-pl`/`--projects`/`-f` selection and its `-am`, the reactor's modules from the root `pom.xml` and each
module's own pom (group id inherited from the parent, the sibling dependencies by `groupId:artifactId`),
and turns the two into the set of keys a build must hold - the selected directories plus, under `-am`, their
transitive upstream siblings; `{*}` for the whole tree; `None` for a line that builds nothing. The fixture
reactor here is the one the build-lock tests share: `common` <- `a` <- `b`, `c` alone.
"""

from __future__ import annotations

import ast
from pathlib import Path

from autonomous_agent import maven_reactor
from autonomous_agent.maven_reactor import (
    WHOLE_TREE,
    MavenSelection,
    ReactorModule,
    lock_keys,
    maven_selection,
    reactor_modules,
    upstream_closure,
)

_POM_HEAD = (
    '<project xmlns="http://maven.apache.org/POM/4.0.0"'
    ' xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">\n'
    "  <modelVersion>4.0.0</modelVersion>\n"
)


def _module_pom(artifact: str, deps: list[tuple[str, str]], group: str | None = None) -> str:
    own = f"  <groupId>{group}</groupId>\n" if group else ""
    dependencies = "".join(
        f"    <dependency>\n      <groupId>{g}</groupId>\n      <artifactId>{a}</artifactId>\n"
        "    </dependency>\n"
        for g, a in deps
    )
    return (
        _POM_HEAD + "  <parent>\n    <groupId>org.fixture</groupId>\n"
        "    <artifactId>root</artifactId>\n    <version>1</version>\n  </parent>\n"
        f"{own}  <artifactId>{artifact}</artifactId>\n"
        f"  <dependencies>\n{dependencies}  </dependencies>\n</project>\n"
    )


def write_fixture_reactor(workspace: Path) -> Path:
    """`common` <- `a` <- `b`, `c` alone: a root pom listing the four modules,
    each module's pom naming its siblings by `groupId:artifactId` beside an external dependency; `c` carries
    its own group id, the others inherit the parent's. Returns `workspace`."""
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "pom.xml").write_text(
        _POM_HEAD + "  <groupId>org.fixture</groupId>\n  <artifactId>root</artifactId>\n"
        "  <version>1</version>\n  <packaging>pom</packaging>\n"
        "  <modules>\n    <module>common</module>\n    <module>a</module>\n"
        "    <module>b</module>\n    <module>c</module>\n  </modules>\n"
        "  <dependencyManagement>\n    <dependencies>\n      <dependency>\n"
        "        <groupId>org.fixture</groupId>\n        <artifactId>c</artifactId>\n"
        "      </dependency>\n    </dependencies>\n  </dependencyManagement>\n</project>\n",
        encoding="utf-8",
    )
    for name, deps, group in (
        ("common", [("junit", "junit")], None),
        ("a", [("org.fixture", "common"), ("junit", "junit")], None),
        ("b", [("org.fixture", "a")], None),
        ("c", [("org.slf4j", "slf4j-api")], "org.other"),
    ):
        (workspace / name).mkdir(exist_ok=True)
        (workspace / name / "pom.xml").write_text(_module_pom(name, deps, group), encoding="utf-8")
    return workspace


def test_selection_and_closure_over_a_fixture_reactor(tmp_path: Path) -> None:
    """The `-pl` set plus the `-am` closure, `:artifactId` resolved through the reactor, the whole
    tree when nothing is selected, `None` for a line that builds nothing; without a root pom the selection
    is kept as written."""
    workspace = write_fixture_reactor(tmp_path / "ws")
    assert WHOLE_TREE == "*"
    # The reactor: four modules, group ids inherited or own, sibling dependencies only.
    reactor = reactor_modules(workspace)
    assert set(reactor) == {"common", "a", "b", "c"}
    assert reactor["a"] == ReactorModule(
        directory="a", group_id="org.fixture", artifact_id="a", depends_on=frozenset({"common"})
    )
    assert reactor["common"].depends_on == frozenset() and reactor["c"].group_id == "org.other"
    assert reactor["b"].depends_on == frozenset({"a"})
    assert upstream_closure(reactor, {"b"}) == frozenset({"a", "common"})
    assert upstream_closure(reactor, {"c", "common"}) == frozenset()
    assert upstream_closure(reactor, {"nowhere"}) == frozenset()
    # The selection alone.
    assert maven_selection("mvn -o -q -pl a -am test") == MavenSelection(("a",), True)
    assert maven_selection("cd /workspace && mvn --projects=a,c --also-make verify") == (
        MavenSelection(("a", "c"), True)
    )
    assert maven_selection("timeout 600 mvn -f b/pom.xml test") == MavenSelection(("b",), False)
    assert maven_selection("mvn -o test") == MavenSelection((), False)
    assert maven_selection("mvn -v") is None
    assert maven_selection("mvn --version") is None
    assert maven_selection("cat x | grep mvn") is None
    assert maven_selection("sed -i s/x/y/ pom.xml") is None
    assert maven_selection("grep -rn mvn . ; ls") is None
    # The keys the lock takes.
    keys = {
        "mvn -o -q -pl a -am test": {"a", "common"},
        "mvn -o -q -pl b -am test": {"b", "a", "common"},
        "mvn -o -q -pl c test": {"c"},
        "mvn -pl :a -am test": {"a", "common"},
        "mvn --projects=a,c test": {"a", "c"},
        "mvn -pl :c,:zzz test": {"c", ":zzz"},
        "mvn test": {WHOLE_TREE},
        "mvn -f pom.xml test": {WHOLE_TREE},
        "mvn -pl . test": {WHOLE_TREE},
        "mvn -v && mvn -pl c test": {"c"},
        "ls; /opt/maven/bin/mvn -q -pl ./a/ -am test > /tmp/x.log 2>&1": {"a", "common"},
    }
    for command, expected in keys.items():
        assert lock_keys(command, workspace) == frozenset(expected), command
    for command in ("mvn -v", "mvn -h", "cat x | grep mvn", "sed -i s/x/y/ pom.xml", "ls -la"):
        assert lock_keys(command, workspace) is None, command
    # No root pom: the selection as written, `-am` adds nothing, the whole tree stays the whole tree.
    bare = tmp_path / "bare"
    bare.mkdir()
    assert reactor_modules(bare) == {}
    assert lock_keys("mvn -o -q -pl a -am test", bare) == frozenset({"a"})
    assert lock_keys("mvn -pl :a -am test", bare) == frozenset({":a"})
    assert lock_keys("mvn test", bare) == frozenset({WHOLE_TREE})
    assert lock_keys("mvn -v", bare) is None


def test_the_reactor_is_cached_on_the_root_pom_and_the_module_is_a_leaf(tmp_path: Path) -> None:
    """The reactor is re-read only when the root pom's mtime changes; the module imports nothing from the
    package but `build_commands` (the leaf beside it), so the sandbox and the guard can both read it.
    """
    workspace = write_fixture_reactor(tmp_path / "ws")
    first = reactor_modules(workspace)
    assert reactor_modules(workspace) is first
    root = workspace / "pom.xml"
    text = root.read_text(encoding="utf-8").replace("<module>c</module>\n", "")
    root.write_text(text, encoding="utf-8")
    import os

    stat = root.stat()
    os.utime(root, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    second = reactor_modules(workspace)
    assert second is not first and set(second) == {"common", "a", "b"}
    assert lock_keys("mvn -pl c test", workspace) == frozenset(
        {"c"}
    ), "unknown names kept as written"
    source = Path(maven_reactor.__file__).read_text(encoding="utf-8")
    imported = {
        (node.module or "")
        for node in ast.parse(source).body
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("autonomous_agent")
    }
    assert imported == {"autonomous_agent.build_commands"}
    assert not any(
        isinstance(node, ast.Import)
        and any(a.name.startswith("autonomous_agent") for a in node.names)
        for node in ast.parse(source).body
    )
