"""The parallel-build rule and the build lock read the directory a build runs in.

A build started after `cd <module>` with no module list builds that module: the integration pass's
`threads` rule does not call it a whole-tree build, and the build lock does not hold the whole tree
for it. Both read the build's directory - `build_commands.build_invocations` has it - before
calling a build whole-tree; at the workspace root, or in a directory the reader cannot place, a build
with no module list is the whole tree.
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path

import pytest

from autonomous_agent import maven_reactor
from autonomous_agent.config import INTEGRATION_LABEL
from autonomous_agent.guardrails.hooks import Guardrail, GuardrailViolation, threads_violation
from autonomous_agent.maven_reactor import WHOLE_TREE, MavenSelection, lock_keys, maven_selections
from tests.unit.test_maven_reactor import write_fixture_reactor

ROOT = "/workspace"


@pytest.mark.parametrize(
    "line",
    [
        "cd svc-alpha && mvn -o -fae -T 1C test",
        "cd /workspace/svc-alpha && mvn -o -T 2 test",
        "cd svc-alpha/ && timeout 600 mvn -o --threads=2 test > /tmp/alpha.log 2>&1",
        "cd svc-alpha && bash -c 'mvn -o -T 1C test'",
        "(cd svc-alpha && mvn -o -T 1C test) && mvn -o -fae test",
        "cd svc-alpha; mvn -o test; mvn -o -T 1C test",
    ],
)
def test_a_parallel_build_inside_a_module_is_that_module_s(line: str) -> None:
    assert threads_violation(line, cwd=ROOT) is None, line


@pytest.mark.parametrize(
    "line",
    [
        "mvn -o -fae -T 1C test",
        "cd /workspace && mvn -o -fae test -T 2",
        "cd svc-alpha && cd .. && mvn -o -T 1C test",
        "cd svc-alpha && mvn -o test; cd /workspace && mvn -o -T 1C test",
        # A `cd` inside a subshell or a nested script does not outlast it.
        "(cd svc-alpha && mvn -o test) && mvn -o -fae -T 1C test",
        "bash -c 'cd svc-alpha && mvn -o test'; mvn -o -T 1C test",
        "bash <<'EOF'\ncd svc-alpha\nmvn -o test\nEOF\nmvn -o -T 1C test",
        # A directory the reader cannot place is not called a module.
        "cd /elsewhere/tree && mvn -o -T 1C test",
        "cd .. && mvn -o -T 1C test",
        "cd ~ && mvn -o -T 1C test",
    ],
)
def test_a_parallel_build_at_the_root_stays_whole_tree(line: str) -> None:
    why = threads_violation(line, cwd=ROOT)
    assert why is not None, line
    assert "rule `threads`" in why and "without `-T`" in why and "-pl <modules> -amd" in why


def test_the_guard_hands_the_rule_its_anchor() -> None:
    guard = Guardrail(
        role=INTEGRATION_LABEL,
        allowed_tools={"sandbox_shell"},
        workspace=Path("/nonexistent/ws"),
        container_tools={"sandbox_shell"},
        container_root=ROOT,
        soft=True,
        max_soft_refusals=3,
    )
    guard.check_call("sandbox_shell", {"command": "cd /workspace/svc-alpha && mvn -o -T 1C test"})
    with pytest.raises(GuardrailViolation) as refused:
        guard.check_call("sandbox_shell", {"command": "cd /workspace && mvn -o -T 1C test"})
    assert refused.value.rule == "threads"


def test_the_lock_holds_the_module_a_build_runs_in(tmp_path: Path) -> None:
    workspace = write_fixture_reactor(tmp_path / "ws")
    assert lock_keys("cd a && mvn -o -T 1C test", workspace) == {"a"}
    assert lock_keys("cd a && mvn -o -q test", workspace) == {"a"}
    assert lock_keys(f"cd {workspace}/b && mvn -o -q test", workspace) == {"b"}
    assert lock_keys("cd a && bash -c 'mvn -o -q test'; cd ../c && mvn -o test", workspace) == {
        "a",
        "c",
    }
    assert maven_selections("cd a && mvn -o -q test") == [MavenSelection((), False, "a")]
    # At the root, back at the root, or in a directory that is no module of the reactor: the tree.
    for line in (
        "mvn -o -T 1C test",
        f"cd {workspace} && mvn -o -q test",
        "cd a && cd .. && mvn -o -q test",
        "cd a/src && mvn -o -q test",
        "cd docs && mvn -o -q test",
        "cd /elsewhere/a && mvn -o -q test",
        "cd a && mvn -o -q test; cd .. && mvn -o -q test",
        "(cd a && mvn -o -q test); mvn -o -q test",
        "bash -c 'cd a && mvn -o -q test'; mvn -o -q test",
        'out="$(cd a && mvn -o -q test)"; mvn -o -q test',
    ):
        assert lock_keys(line, workspace) == {WHOLE_TREE}, line
    # A build with a module list.
    assert lock_keys("mvn -o -q -pl a test", workspace) == {"a"}
    assert lock_keys("cd a && mvn -o -q -pl '!b' test", workspace) == {WHOLE_TREE}


def test_a_module_that_holds_other_modules_is_not_a_key_of_its_own(tmp_path: Path) -> None:
    workspace = write_fixture_reactor(tmp_path / "ws")
    root = workspace / "pom.xml"
    root.write_text(
        root.read_text(encoding="utf-8").replace(
            "<module>c</module>", "<module>c</module>\n    <module>a/inner</module>"
        ),
        encoding="utf-8",
    )
    (workspace / "a" / "inner").mkdir()
    (workspace / "a" / "inner" / "pom.xml").write_text(
        (workspace / "c" / "pom.xml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    assert lock_keys("cd a && mvn -o -q test", workspace) == {WHOLE_TREE}
    assert lock_keys("cd a/inner && mvn -o -q test", workspace) == {"a/inner"}


def test_without_a_reactor_a_build_in_a_directory_holds_the_tree(tmp_path: Path) -> None:
    assert lock_keys("cd a && mvn -o -q test", tmp_path) == {WHOLE_TREE}


def test_the_build_lock_module_names_no_real_module() -> None:
    docstring = inspect.getdoc(maven_reactor) or ""
    # Synthetic names only - the fixture's `common`, `a`, `b`, `c` shape: no quoted name carries a
    # short prefix and a hyphen, no coordinates, no measurement of a named tree.
    quoted = re.findall(r"`([^`]+)`", docstring)
    assert not [name for name in quoted if re.search(r"(?:^|[\s:])[a-z]{2,3}-[a-z*]", name)]
    assert "corpus" not in docstring
    assert "`common`" in docstring
