"""A repository is keyed by its own root, wherever its build file sits.

A repository of a workspace of several repositories is recognised by a build file at its root or
by its version-control marker: one whose build file sits in a subdirectory is keyed by its own
root, not by that subdirectory, and one without a build file does not hold the whole tree.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.maven_reactor import WHOLE_TREE, lock_keys
from autonomous_agent.roles.sandbox import _ranges

ROOT = "/workspace"
POM = "<project><modelVersion>4.0.0</modelVersion></project>\n"
SUB = frozenset({"repo-sub"})
BARE_A = frozenset({"repo-bare-a"})
BARE_B = frozenset({"scratch/repo-bare-b"})
WHOLE = frozenset({WHOLE_TREE})


def _estate(tmp_path: Path) -> Path:
    """No build file at the root. `repo-sub` holds its build files in `backend` and `tools`;
    `repo-bare-a` and `scratch/repo-bare-b` hold none (the second one's marker is a file, as in a
    linked checkout); `repo-one` holds one at its root; `notes` is no repository."""
    workspace = tmp_path / "ws"
    for directory in ("repo-sub/.git", "repo-bare-a/.git", "scratch/repo-bare-b", "notes"):
        (workspace / directory).mkdir(parents=True)
    (workspace / "scratch/repo-bare-b/.git").write_text("gitdir: elsewhere\n", encoding="utf-8")
    for directory in ("repo-sub/backend", "repo-sub/tools", "repo-one", "repo-one/svc-alpha"):
        (workspace / directory).mkdir(parents=True)
        (workspace / directory / "pom.xml").write_text(POM, encoding="utf-8")
    return workspace


def _keys(line: str, workspace: Path) -> frozenset[str] | None:
    return lock_keys(line, workspace, anchor=ROOT)


def _overlap(first: frozenset[str], second: frozenset[str]) -> bool:
    for start_a, length_a in _ranges(first):
        for start_b, length_b in _ranges(second):
            if length_a == 0 or length_b == 0 or start_a == start_b:
                return True
    return False


def test_two_builds_in_subdirectories_of_one_repository_share_a_key(tmp_path: Path) -> None:
    workspace = _estate(tmp_path)
    backend = _keys("cd repo-sub/backend && mvn -o -q test", workspace)
    tools = _keys("cd /workspace/repo-sub/tools && mvn -o -q verify", workspace)
    assert backend == SUB and tools == SUB
    assert _overlap(backend, tools)
    for line in (
        "mvn -o -f repo-sub/backend/pom.xml test",
        "cd repo-sub && mvn -o -f tools/pom.xml test",
        "cd repo-sub && mvn -o -pl backend test",
    ):
        assert _keys(line, workspace) == SUB, line


def test_two_repositories_without_a_root_build_file_do_not_share_a_key(tmp_path: Path) -> None:
    workspace = _estate(tmp_path)
    first = _keys("cd repo-bare-a && mvn -o -q test", workspace)
    second = _keys("cd scratch/repo-bare-b && mvn -o -q test", workspace)
    # Neither holds the whole tree, and each still excludes its own repository's builds.
    assert first == BARE_A and second == BARE_B
    assert not _overlap(first, second)
    assert not _overlap(first, SUB) and not _overlap(second, SUB)
    assert _keys("cd repo-bare-a/docs/site && mvn -o test", workspace) == BARE_A


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        # A build file at the repository's root keys it.
        ("cd repo-one && mvn -o test", frozenset({"repo-one"})),
        ("cd repo-one/svc-alpha && mvn -o test", frozenset({"repo-one"})),
        # No repository to tell, or a selection that leaves it: every key.
        ("mvn -o test", WHOLE),
        ("cd notes && mvn -o test", WHOLE),
        ("cd scratch && mvn -o test", WHOLE),
        ("cd repo-sub/backend && mvn -o -f ../../repo-one/pom.xml test", WHOLE),
        ("cd repo-sub && mvn $ARGS test", WHOLE),
    ],
)
def test_the_other_readings_stand(line: str, expected: frozenset[str], tmp_path: Path) -> None:
    assert _keys(line, _estate(tmp_path)) == expected, line


def test_a_marker_at_the_workspace_root_changes_nothing(tmp_path: Path) -> None:
    workspace = _estate(tmp_path)
    (workspace / ".git").mkdir()
    assert _keys("mvn -o test", workspace) == WHOLE
    assert _keys("cd notes && mvn -o test", workspace) == WHOLE
    assert _keys("cd repo-sub/backend && mvn -o test", workspace) == SUB
    assert _keys("cd repo-one && mvn -o test", workspace) == frozenset({"repo-one"})
