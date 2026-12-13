"""Workspace git guard.

`Guardrail` path-jails file tools; a shell command in a shared worktree can still mutate every sibling
story's work (`git stash`, `git reset --hard`). These tests pin the guard: any `command`
argument carrying a working-tree-mutating git subcommand is refused, for every role, before the
exemptions; read-only git passes; the Developer is told.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from autonomous_agent.guardrails.hooks import (
    TREE_MUTATING_GIT,
    Guardrail,
    GuardrailViolation,
    tree_mutating_git,
)
from autonomous_agent.roles.factory import _developer_run_section

ROOT = Path(__file__).resolve().parents[2]

#: A fan-out child's stash-and-test line (its tail elided); the
#: worktree path is a stand-in, because only `tests/harness/recorded_runs.py` may name the corpus.
RECORDED_STASH_LINE = (
    "cd /work/smoketest-rewards-programme-v2-22092026T1832/wt-x-1 && git show "
    "HEAD:ts-cancel-service/src/main/java/cancel/service/CancelServiceImpl.java | sed -n 41,43p; "
    "echo ---; git show HEAD:ts-cancel-service/src/test/java/cancel/service/CancelServiceImplTest.java "
    '| grep -nE "@Test|public void test|http://" ; echo ---; git stash -q && (mvn -o -q test '
    '-pl ts-cancel-service -Djacoco.skip=true 2>&1 | grep -E "Tests run:|FAIL" | head -5); git…'
)

#: A shell line whose `git stash list;` is inspection: the argument group of the pattern must not
#: capture `list;` as a mutating form. The paths are stand-ins.
RECORDED_EXECUTER_STASH_LIST_LINE = (
    "cd /workspace && git diff ts-station-service/src/test/java/fdse/microservice/service/"
    'StationServiceImplTest.java | head -60; echo ====; grep -n -B2 -A14 "public boolean exist" '
    "ts-station-service/src/main/java/fdse/microservice/service/StationServiceImpl.java; echo ====; "
    "git stash list; git diff --stat ts-station-service | tail -1"
)

MUTATING = [
    ("git stash -q", "stash"),
    ("git stash", "stash"),
    ("git stash pop", "stash"),
    ("git stash drop -q", "stash"),
    ("git -C ts-common checkout -- .", "checkout"),
    ("git --no-pager checkout stash@{0} -- pom.xml", "checkout"),
    ("git switch main", "switch"),
    ("git restore .", "restore"),
    ("git reset --hard", "reset"),
    ("git reset -q", "reset"),
    ("git clean -fd", "clean"),
    ("/usr/bin/git stash", "stash"),
    ("cd wt && mvn -q test; git checkout -- src", "checkout"),
    # shell punctuation glued to the form does not launder it
    ("git stash;", "stash"),
    ("git stash pop;", "stash"),
    ("git stash drop; echo done", "stash"),
    ("git stash pop | tail -1", "stash"),
    ("git checkout -- .;", "checkout"),
    ("(git reset --hard)", "reset"),
]

READ_ONLY = [
    "git show HEAD:pom.xml",
    "git diff --stat",
    "git diff HEAD -- ts-cancel-service | tail -1",
    "git status --short",
    "git log -1 --oneline",
    "git stash list",
    "git stash show --name-only stash@{0}",
    "git stash show -p stash@{0} -- pom.xml",
    # the word ends where the shell ends it
    "git stash list;",
    "git stash list | head",
    "git -C x stash list;",
    "git --no-pager stash show -p;",
    "git stash 'list'",
    'git stash "show" -p',
    "(git stash list)",
    RECORDED_EXECUTER_STASH_LIST_LINE,
    "mvn clean verify -q",
    "echo reset; ls .git",
    "grep -rn legit src/",
]


def _developer(tmp_path: Path, *, soft: bool = False) -> Guardrail:
    return Guardrail(
        role="developer[S-7]", allowed_tools={"bash", "file_editor"}, workspace=tmp_path, soft=soft
    )


def _executer() -> Guardrail:
    """The integration pass's guard: the sandbox tools as
    `container_tools`."""
    return Guardrail(
        role="developer[integration]",
        allowed_tools={"sandbox_shell", "sandbox_file_editor"},
        workspace=Path("/workspace"),
        container_tools={"sandbox_shell", "sandbox_file_editor"},
    )


def test_the_recorded_stash_line_is_refused_and_its_recovery_inspection_passes(
    tmp_path: Path,
) -> None:
    """The stash-and-test line, and the two commands that restore a stash."""
    assert tree_mutating_git(RECORDED_STASH_LINE) == "stash"
    with pytest.raises(GuardrailViolation, match=r"may not rewind the run workspace: `git stash`"):
        _developer(tmp_path).check_call("bash", {"command": RECORDED_STASH_LINE})
    for inspect in ("git stash list", "git stash show --name-only stash@{0}"):
        assert _developer(tmp_path).check_call("bash", {"command": inspect}) == {"command": inspect}


@pytest.mark.parametrize(("command", "sub"), MUTATING)
def test_every_tree_mutating_subcommand_is_refused_behind_any_prefix(
    tmp_path: Path, command: str, sub: str
) -> None:
    """Behind a path, `-C <dir>`, a global option or a compound line, the subcommand is found."""
    assert sub in TREE_MUTATING_GIT
    assert tree_mutating_git(command) == sub
    with pytest.raises(GuardrailViolation) as excinfo:
        _developer(tmp_path).check_call("bash", {"command": command})
    assert f"`git {sub}`" in str(excinfo.value)
    assert "git show HEAD:<path>" in str(excinfo.value)


@pytest.mark.parametrize("command", READ_ONLY)
def test_read_only_git_and_non_git_commands_pass(tmp_path: Path, command: str) -> None:
    """Inspection is not mutation, and the words alone are not git."""
    assert tree_mutating_git(command) is None
    assert _developer(tmp_path).check_call("bash", {"command": command}) == {"command": command}


def test_the_executer_shell_is_covered_before_its_container_exemption() -> None:
    """`sandbox_shell` is exempt from the *path* check, not from this one: the container's
    `/workspace` is the same tree."""
    guard = _executer()
    with pytest.raises(GuardrailViolation, match=r"role developer\[integration\] may not rewind"):
        guard.check_call("sandbox_shell", {"command": "git reset --hard"})
    assert guard.check_call("sandbox_shell", {"command": "git status --short"}) == {
        "command": "git status --short"
    }


def test_a_soft_guard_cancels_the_call_with_the_reason(tmp_path: Path) -> None:
    """The arm-X shape: the refusal reaches the model as a cancelled call carrying the message."""
    event = MagicMock()
    event.cancel_tool = False
    event.tool_use = {"name": "bash", "input": {"command": "git stash -q && mvn -q test"}}
    _developer(tmp_path, soft=True)._before_tool_call(event)
    assert isinstance(event.cancel_tool, str)
    assert "may not rewind the run workspace" in event.cancel_tool
    assert "git diff" in event.cancel_tool


def test_the_developer_is_told_the_rule_when_implementing(tmp_path: Path) -> None:
    """The implementing run section names the rule and the alternative; plan-only does not,
    because a plan-only Developer holds no shell and no write tool."""
    implementing = _developer_run_section(tmp_path / "w", True)
    assert "Never rewind the working tree" in implementing
    assert "`git show HEAD:<path>`" in implementing and "`git diff`" in implementing
    assert "rewind" not in _developer_run_section(None, False)


def test_the_recorded_executer_stash_list_line_passes(tmp_path: Path) -> None:
    """`git stash list;` is inspection for both guard shapes."""
    assert tree_mutating_git(RECORDED_EXECUTER_STASH_LIST_LINE) is None
    for guard, tool in ((_developer(tmp_path), "bash"), (_executer(), "sandbox_shell")):
        assert guard.check_call(tool, {"command": RECORDED_EXECUTER_STASH_LIST_LINE}) == {
            "command": RECORDED_EXECUTER_STASH_LIST_LINE
        }


def test_exit_criteria_stash_inspection_parse(tmp_path: Path) -> None:
    """Stash inspection parses as inspection: glued punctuation neither hides nor invents a mutation."""
    guards = (_developer(tmp_path), _executer())
    tools = ("bash", "sandbox_shell")
    inspection = [
        RECORDED_EXECUTER_STASH_LIST_LINE,
        "git stash list;",
        "git stash list | head",
        "git -C x stash list;",
        "git stash show -p;",
        "git stash 'list'",
    ]
    refused = ["git stash;", "git stash pop;", "git stash drop;", "git checkout -- .;"]
    for guard, tool in zip(guards, tools, strict=True):
        for command in inspection:
            assert tree_mutating_git(command) is None
            assert guard.check_call(tool, {"command": command}) == {"command": command}
        for command in refused:
            with pytest.raises(GuardrailViolation) as excinfo:
                guard.check_call(tool, {"command": command})
            assert f"`git {tree_mutating_git(command)}`" in str(excinfo.value)
    # every mutating and read-only case still holds
    for command, sub in MUTATING:
        assert tree_mutating_git(command) == sub
    for command in READ_ONLY:
        assert tree_mutating_git(command) is None


def test_exit_criteria_workspace_git_guard(tmp_path: Path) -> None:
    """The workspace git guard end to end: mutating git refused, read-only git passes, the Developer told."""
    guards = (_developer(tmp_path), _executer())
    tools = ("bash", "sandbox_shell")
    refused = [
        "git stash -q",
        "git stash pop",
        "git -C x checkout -- .",
        "git switch main",
        "git restore .",
        "git reset --hard",
        "git clean -fd",
        "/usr/bin/git stash",
        RECORDED_STASH_LINE,
    ]
    passed = [
        "git show HEAD:pom.xml",
        "git diff --stat",
        "git status --short",
        "git log -1",
        "git stash list",
        "git stash show --name-only stash@{0}",
        "mvn clean verify",
        "echo reset",
    ]
    for guard, tool in zip(guards, tools, strict=True):
        for command in refused:
            with pytest.raises(GuardrailViolation) as excinfo:
                guard.check_call(tool, {"command": command})
            assert f"`git {tree_mutating_git(command)}`" in str(excinfo.value)
        for command in passed:
            assert guard.check_call(tool, {"command": command}) == {"command": command}
    event = MagicMock()
    event.cancel_tool = False
    event.tool_use = {"name": "bash", "input": {"command": "git stash"}}
    _developer(tmp_path, soft=True)._before_tool_call(event)
    assert "may not rewind" in str(event.cancel_tool)
    assert "Never rewind the working tree" in _developer_run_section(tmp_path / "w", True)
    assert "rewind" not in _developer_run_section(None, False)
