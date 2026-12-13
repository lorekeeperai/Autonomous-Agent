"""The build lock reads the forms the build rules read.

- **(a) a build inside a `for` loop over values written on the line** - the lock keys each
  iteration, as the scope rule reads such a loop per iteration; a `-pl` that still holds an
  expansion holds the whole tree (keyed by the *word* `$m` it would share a key with no build of
  the real modules).
- **(b) a package manager run through its interpreter by script path** (`node
  .yarn/releases/yarn-<version>.cjs install`) - read as the manager: a build, with its lock and
  its build rules.
- **(c) a wrapping word spelled with a path** (`/usr/bin/time -v mvn …`) and **(d) a loop inside
  a nested shell's quoted script** - read as the bare word and as a loop on the line.

Lines read as builds through these forms stay soft and uncounted (`newly_read_build`).
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from autonomous_agent.build_commands import (
    build_invocations,
    is_background_command,
    is_build_command,
    lock_reason,
    needs_build_lock,
    newly_read_build,
    unrolled_loops,
)
from autonomous_agent.guardrails.hooks import (
    RULE_SCOPE,
    Guardrail,
    background_violation,
    node_install_violation,
    scope_violation,
)
from autonomous_agent.maven_reactor import WHOLE_TREE, lock_keys
from autonomous_agent.roles.sandbox import node_lock_keys
from autonomous_agent.toolchain import MAVEN, NODE

WORKSPACE = "/workspace"
MANAGER = ".yarn/releases/yarn-4.9.1.cjs"


def _reactor(root: Path, modules: dict[str, tuple[str, ...]]) -> Path:
    """A synthetic reactor: each module with the sibling modules it depends on."""
    (root / "pom.xml").write_text(
        "<project><groupId>g</groupId><artifactId>root</artifactId><version>1</version>"
        "<packaging>pom</packaging><modules>"
        + "".join(f"<module>{name}</module>" for name in modules)
        + "</modules></project>",
        encoding="utf-8",
    )
    for name, upstream in modules.items():
        (root / name).mkdir()
        (root / name / "pom.xml").write_text(
            "<project><parent><groupId>g</groupId><artifactId>root</artifactId>"
            f"<version>1</version></parent><artifactId>{name}</artifactId><dependencies>"
            + "".join(
                f"<dependency><groupId>g</groupId><artifactId>{dep}</artifactId></dependency>"
                for dep in upstream
            )
            + "</dependencies></project>",
            encoding="utf-8",
        )
    return root


# --- (a) a loop over written values is keyed per iteration ---------------------------------------


def test_a_node_loop_over_written_directories_holds_one_key_per_iteration() -> None:
    line = "for d in scratch/repo-a scratch/repo-b; do (cd $d && npm test); done"
    assert node_lock_keys(line, WORKSPACE) == {"scratch/repo-a", "scratch/repo-b"}
    line = (
        "cd /workspace/scratch; for d in repo-a repo-b; do echo $d; (cd $d && timeout -s KILL "
        "300 npx tsc --noEmit -p . > /tmp/tsc-$d.log 2>&1; echo exit=$?); done"
    )
    assert node_lock_keys(line, WORKSPACE) == {"scratch/repo-a", "scratch/repo-b"}
    # a loop over files inside one repository: that repository's key, not the whole tree
    line = "cd scratch/repo-a && for f in test/a.test.js test/b.test.js; do npx tape $f; done"
    assert node_lock_keys(line, WORKSPACE) == {"scratch/repo-a"}
    # a `cd` without a subshell lasts into the next iteration, as in the shell
    assert node_lock_keys("for d in own own-inner; do cd $d && npm test; done", WORKSPACE) == {
        "own"
    }


def test_a_node_loop_whose_values_are_not_on_the_line_keeps_the_whole_tree() -> None:
    for line in (
        "for d in scratch/*/; do (cd $d && npm test); done",
        "for d in $REPOS; do (cd scratch/$d && npm test); done",
        "for d in scratch/repo-a/ scratch/repo-b/; do (cd ${d%/} && npm test); done",
    ):
        assert node_lock_keys(line, WORKSPACE) == {WHOLE_TREE}, line


def test_a_maven_loop_over_written_modules_holds_the_modules_of_each_iteration(
    tmp_path: Path,
) -> None:
    root = _reactor(tmp_path, {"mod-common": (), "mod-a": ("mod-common",), "mod-b": ()})
    line = "for m in mod-a mod-b; do mvn -o -q -pl $m test > /tmp/$m.log 2>&1; echo $m $?; done"
    assert lock_keys(line, root, anchor=WORKSPACE) == {"mod-a", "mod-b"}
    # `-am` closes over the upstream of the iteration that names it
    line = "cd /workspace && for m in mod-a mod-b; do mvn -o -q -pl $m -am test; done"
    assert lock_keys(line, root, anchor=WORKSPACE) == {"mod-a", "mod-b", "mod-common"}
    # a retry loop that names its module literally is keyed by that module
    line = "for i in 1 2 3; do mvn -o -q -pl mod-b test && break; done"
    assert lock_keys(line, root, anchor=WORKSPACE) == {"mod-b"}


def test_a_module_list_that_holds_an_expansion_holds_the_whole_tree(tmp_path: Path) -> None:
    """`-pl $m` is not keyed by the word `$m`, a key no other build holds."""
    root = _reactor(tmp_path, {"mod-a": (), "mod-b": ()})
    for line in (
        "for m in $MODULES; do mvn -o -q -pl $m test; done",
        "for m in mod-*; do mvn -o -q -pl $m test; done",
        "mvn -o -q -pl $(cat /tmp/modules.txt) test",
        "mvn -o -q -pl mod-a,${OTHER} test",
    ):
        assert lock_keys(line, root, anchor=WORKSPACE) == {WHOLE_TREE}, line
    assert lock_keys("mvn -o -q -pl mod-a test", root, anchor=WORKSPACE) == {"mod-a"}


# --- (b) a package manager run through its interpreter by script path ---------------------------

INTERPRETED = [
    f"node {MANAGER} install --immutable",
    f"cd scratch/repo-a && node {MANAGER} run test:unit > /tmp/t.log 2>&1; echo exit=$?",
    f"cd scratch/repo-a && time node {MANAGER} install --immutable",
    f"cd scratch/repo-a && timeout 100 node {MANAGER} install --immutable > /tmp/i.log 2>&1",
    f"cd scratch/repo-a && timeout -s KILL 300 node {MANAGER} test",
    f"cd scratch/repo-a && (node {MANAGER} install --immutable > /tmp/i.log 2>&1; echo exit=$?)",
    f"cd scratch/repo-a && node --max-old-space-size=4096 /workspace/scratch/repo-a/{MANAGER} test",
    "cd scratch/repo-a && nodejs /opt/tools/pnpm-9.1.0.mjs install --frozen-lockfile",
    "cd scratch/repo-a && node /opt/tools/npm-10.8.2.js ci",
]

NOT_INTERPRETED = [
    "node scripts/yarn-helper.js install",
    "node build.js yarn install",
    "node -e \"console.log('yarn-4.9.1.cjs install')\"",
    f"echo node {MANAGER} install",
    f"ls -la {MANAGER}",
    f"grep -c install {MANAGER}",
    "node tools/yarn-lock-check.js",
]


@pytest.mark.parametrize("line", INTERPRETED)
def test_a_manager_run_by_script_path_is_a_build(line: str) -> None:
    assert is_build_command(line) and needs_build_lock(line), line
    assert lock_reason(line) in {"yarn", "npm", "pnpm"}
    assert newly_read_build(line), line


@pytest.mark.parametrize("line", NOT_INTERPRETED)
def test_an_interpreter_that_runs_no_manager_is_no_build(line: str) -> None:
    assert not needs_build_lock(line) and not newly_read_build(line), line
    assert node_lock_keys(line, WORKSPACE) is None


def test_a_manager_run_by_script_path_takes_its_repository_key_and_the_build_rules() -> None:
    line = f"cd /workspace/scratch/repo-a && node {MANAGER} install --immutable && node {MANAGER} run test:unit"
    assert node_lock_keys(line, WORKSPACE) == {"scratch/repo-a"}
    assert [(d, tool, args[:1]) for d, tool, args in build_invocations(line, WORKSPACE)] == [
        ("scratch/repo-a", "yarn", ["install"]),
        ("scratch/repo-a", "yarn", ["run"]),
    ]
    scope = ("scratch/repo-own/src",)
    assert scope_violation(f"cd scratch/repo-other && node {MANAGER} test", scope, NODE)
    assert scope_violation(f"cd scratch/repo-own && node {MANAGER} test", scope, NODE) is None
    assert node_install_violation(f"node {MANAGER} global add left-pad") is not None
    assert node_install_violation(f"node {MANAGER} install --immutable") is None
    # detached from the shell's timeout
    detached = f"cd repo-a && nohup node {MANAGER} install --immutable > /tmp/i.log 2>&1 &"
    assert is_background_command(detached) and background_violation(detached) is not None
    assert not is_background_command("nohup node server.js > /tmp/s.log 2>&1 &")


# --- (c) a wrapping word spelled with a path ----------------------------------------------------

PATH_WRAPPED = [
    ("/usr/bin/time -v mvn -o -q -pl mod-a test", "mvn"),
    ("/usr/bin/time -o /tmp/t.txt npm test", "npm"),
    ("/usr/bin/env CI=1 npm test", "npm"),
    ("/usr/bin/env -u CI npm test", "npm"),
    ("/usr/bin/timeout -s KILL 300 npm test", "npm"),
    ("cd scratch/repo-a && /usr/bin/nice -n 5 yarn test", "yarn"),
    ("/bin/nohup /usr/bin/timeout 600 mvn -o test", "mvn"),
    ("/usr/bin/env -S 'CI=1 npm test'", "npm"),
]


@pytest.mark.parametrize(("line", "tool"), PATH_WRAPPED)
def test_a_wrapping_word_spelled_with_a_path_is_skipped(line: str, tool: str) -> None:
    assert needs_build_lock(line) and lock_reason(line) == tool, line
    assert newly_read_build(line), line


def test_a_path_wrapped_line_without_a_build_is_none_and_the_plain_spelling_is_unchanged() -> None:
    for line in ("/usr/bin/time -v ls", "/usr/bin/env CI=1 node server.js", "/usr/bin/timeout 5 x"):
        assert not needs_build_lock(line) and not newly_read_build(line), line
    for line in ("time npm test", "env CI=1 npm test", "timeout 300 npm test", "nice mvn -o test"):
        assert needs_build_lock(line) and not newly_read_build(line), line
    assert node_lock_keys("cd scratch/repo-a && /usr/bin/time npm test", WORKSPACE) == {
        "scratch/repo-a"
    }
    assert is_background_command("/usr/bin/nohup npm test > /tmp/t.log 2>&1")
    assert not is_background_command("/usr/bin/nohup sleep 60")


# --- (d) a loop inside a nested shell's quoted script -------------------------------------------


def test_a_loop_inside_a_nested_shells_script_is_read_per_iteration(tmp_path: Path) -> None:
    line = "bash -c 'for d in scratch/repo-a scratch/repo-b; do (cd $d && npm test); done'"
    text, unknown = unrolled_loops(line)
    assert unknown == () and "for " not in text and text.startswith("bash -c '")
    assert node_lock_keys(line, WORKSPACE) == {"scratch/repo-a", "scratch/repo-b"}
    scope = ("scratch/repo-a/src", "scratch/repo-b/src")
    assert scope_violation(line, scope, NODE) is None
    refused = scope_violation(line, ("scratch/repo-a/src",), NODE)
    assert refused is not None and "scratch/repo-b" in refused
    root = _reactor(tmp_path, {"mod-a": (), "mod-b": ()})
    line = "cd /workspace && bash -lc 'for m in mod-a mod-b; do mvn -o -q -pl $m test; done'"
    assert lock_keys(line, root, anchor=WORKSPACE) == {"mod-a", "mod-b"}
    assert scope_violation(line, ("mod-a/", "mod-b/"), MAVEN, cwd=WORKSPACE) is None
    assert scope_violation(line, ("mod-a/",), MAVEN, cwd=WORKSPACE) is not None


def test_a_nested_script_the_outer_shell_expands_is_left_as_written() -> None:
    """In double quotes the outer shell expands `$d` before the script runs: not the loop's."""
    for line in (
        'bash -c "for d in scratch/repo-a scratch/repo-b; do (cd $d && npm test); done"',
        "echo 'for d in a b; do (cd $d && npm test); done'",
        "bash run.sh 'for d in a b; do (cd $d && npm test); done'",
    ):
        assert unrolled_loops(line)[0] == line, line
    line = 'bash -c "for d in scratch/repo-a scratch/repo-b; do (cd $d && npm test); done"'
    assert node_lock_keys(line, WORKSPACE) == {WHOLE_TREE}
    # a nested loop whose values are unknown is named, as a loop on the line is
    line = "bash -c 'for d in scratch/*/; do (cd $d && npm test); done'"
    assert unrolled_loops(line) == (line, ("d",))


# --- lines read through these forms stay soft and uncounted --------------------------------------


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


def test_a_refusal_of_a_newly_read_form_stays_soft_and_spends_none_of_the_bound() -> None:
    guard = _soft_child()
    lines = [
        f"cd scratch/repo-other && node {MANAGER} run test:unit",
        "cd scratch/repo-other && /usr/bin/time -v npm test",
        f"cd scratch/repo-other && /usr/bin/timeout 300 node {MANAGER} test",
        f"cd scratch/repo-other && node {MANAGER} install --immutable",
    ]
    for line in lines:
        event = _event(line)
        guard._before_tool_call(event)
        assert "outside your story's write set" in str(event.cancel_tool), line
        assert "refusal" not in str(event.cancel_tool)
    assert guard.soft_refusals == 0
    assert [(r.rule, r.hard, r.newly_read, r.count) for r in guard.refusals] == [
        (RULE_SCOPE, False, True, 0)
    ] * len(lines)
    # in scope, each form runs
    for line in (
        f"cd scratch/repo-own && node {MANAGER} run test:unit",
        "cd scratch/repo-own && /usr/bin/time -v npm test",
        "cd scratch/repo-own && for f in a.test.js b.test.js; do npx tape $f; done",
    ):
        event = _event(line)
        guard._before_tool_call(event)
        assert event.cancel_tool is False, line
