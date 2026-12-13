"""In a workspace of several repositories the build lock is keyed per repository.

A workspace whose root holds no build file and whose directories are whole repositories has no
reactor at the root. A build inside a repository holds that repository's key: two
repositories build side by side, one repository's builds exclude each other, and a build at the
workspace root - or one whose repository cannot be told - holds every key.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.maven_reactor import WHOLE_TREE, lock_keys
from autonomous_agent.roles.sandbox import _ranges

ROOT = "/workspace"
POM = "<project><modelVersion>4.0.0</modelVersion></project>\n"
ONE = frozenset({"repo-one"})
TWO = frozenset({"scratch/repo-two"})
WHOLE = frozenset({WHOLE_TREE})


def _estate(tmp_path: Path) -> Path:
    """No build file at the root; `repo-one` a reactor with the modules `svc-alpha` and `svc-beta`,
    `scratch/repo-two` a second repository, `notes` a directory with no build file."""
    workspace = tmp_path / "ws"
    poms = ("repo-one", "repo-one/svc-alpha", "repo-one/svc-beta", "scratch/repo-two")
    for directory in (*poms, "notes"):
        (workspace / directory).mkdir(parents=True)
    for directory in poms:
        (workspace / directory / "pom.xml").write_text(POM, encoding="utf-8")
    return workspace


def _keys(line: str, workspace: Path) -> frozenset[str] | None:
    return lock_keys(line, workspace, anchor=ROOT)


def _overlap(first: frozenset[str], second: frozenset[str]) -> bool:
    """Whether two key sets wait on each other on the lock file: some byte range of one meets one
    of the other (`0, 0` is the whole file)."""
    for start_a, length_a in _ranges(first):
        for start_b, length_b in _ranges(second):
            if length_a == 0 or length_b == 0 or start_a == start_b:
                return True
    return False


def test_two_repositories_do_not_share_a_build_lock(tmp_path: Path) -> None:
    workspace = _estate(tmp_path)
    one = _keys("cd repo-one && mvn -o -q test", workspace)
    two = _keys("cd /workspace/scratch/repo-two && mvn -o -q test", workspace)
    assert one == ONE and two == TWO
    assert not _overlap(one, two)
    # One repository's builds exclude each other, whole or scoped, from any directory in it.
    for line in (
        "cd repo-one && mvn -o -pl svc-alpha -am test",
        "cd repo-one/svc-beta && mvn -o test",
        "cd repo-one && bash -c 'mvn -o -q verify'",
        "mvn -o -f repo-one/pom.xml test",
        "mvn -o -pl repo-one/svc-alpha test",
    ):
        keys = _keys(line, workspace)
        assert keys is not None and _overlap(keys, one), line
        assert not _overlap(keys, two), line
    # A build at the workspace root holds every key.
    root = _keys("mvn -o -q test", workspace)
    assert root == WHOLE and _overlap(root, one) and _overlap(root, two)


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("cd repo-one && mvn -o test", ONE),
        ("cd repo-one/svc-alpha && mvn -o test", ONE),
        ("cd repo-one && mvn -o -pl svc-alpha,svc-beta test", ONE),
        ("cd repo-one && mvn -o -pl :svc-alpha -am test", ONE),
        ("cd repo-one && mvn -o -pl '!svc-beta' test", ONE),
        ("cd scratch/repo-two && timeout 600 mvn -o test > /tmp/two.log 2>&1", TWO),
        ("cd repo-one && mvn -o test; cd ../scratch/repo-two && mvn -o test", ONE | TWO),
        ("(cd repo-one && mvn -o test); (cd scratch/repo-two && mvn -o test)", ONE | TWO),
    ],
)
def test_a_build_inside_a_repository_holds_its_key(
    line: str, expected: frozenset[str], tmp_path: Path
) -> None:
    assert _keys(line, _estate(tmp_path)) == expected


@pytest.mark.parametrize(
    "line",
    [
        "mvn -o test",
        "cd scratch && mvn -o test",
        "cd notes && mvn -o test",
        "cd /tmp/elsewhere && mvn -o test",
        "cd .. && mvn -o test",
        # A selection that reaches outside the repository the build runs in.
        "cd repo-one && mvn -o -pl ../scratch/repo-two test",
        "cd repo-one && mvn -o -f /tmp/elsewhere/pom.xml test",
        "(cd repo-one && mvn -o test); mvn -o test",
        # Unreadable lines hold the whole tree.
        "cd $REPO && mvn -o test",
        "cd $(cat where.txt) && mvn -o test",
        "cd repo-one && bash retry.sh 3 mvn -o test",
        "cd repo-one && echo svc-alpha | xargs mvn -o test -pl",
        "cd repo-one && mvn $ARGS test",
        "cd repo-one && npm test",
    ],
)
def test_a_build_whose_repository_cannot_be_told_holds_every_key(line: str, tmp_path: Path) -> None:
    assert _keys(line, _estate(tmp_path)) == WHOLE, line


def test_a_single_reactor_and_a_bare_workspace_keep_their_keys(tmp_path: Path) -> None:
    reactor = tmp_path / "mono"
    (reactor / "svc-alpha").mkdir(parents=True)
    (reactor / "pom.xml").write_text(
        "<project><modules><module>svc-alpha</module></modules></project>\n", encoding="utf-8"
    )
    (reactor / "svc-alpha" / "pom.xml").write_text(POM, encoding="utf-8")
    assert _keys("mvn -o test", reactor) == WHOLE
    assert _keys("cd svc-alpha && mvn -o test", reactor) == frozenset({"svc-alpha"})
    assert _keys("mvn -o -pl svc-alpha test", reactor) == frozenset({"svc-alpha"})
    bare = tmp_path / "bare"
    bare.mkdir()
    assert _keys("mvn -o -pl svc-alpha test", bare) == frozenset({"svc-alpha"})
    assert _keys("cd svc-alpha && mvn -o test", bare) == WHOLE
    assert _keys("ls", bare) is None
