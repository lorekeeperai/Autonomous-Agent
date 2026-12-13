"""The build-root list follows the workspace.

A repository may be cloned after the first resolution of the list. The list is read again whenever
a readable tree is at hand and united with what the ledger holds, and the walk reaches
`BUILD_ROOT_DEPTH` levels within `BUILD_ROOT_WALK_LIMIT` directories.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.guardrails import hooks
from autonomous_agent.guardrails.hooks import (
    BUILD_ROOT_DEPTH,
    BUILD_ROOTS_KEY,
    build_roots,
    resolved_build_roots,
    threads_violation,
)

ROOT = "/workspace"
POM = "<project><modelVersion>4.0.0</modelVersion></project>\n"


def _repository(workspace: Path, relative: str) -> None:
    (workspace / relative).mkdir(parents=True)
    (workspace / relative / "pom.xml").write_text(POM, encoding="utf-8")


def _estate(tmp_path: Path) -> Path:
    workspace = tmp_path / "ws"
    _repository(workspace, "repo-one")
    _repository(workspace, "scratch/repo-two")
    return workspace


def test_a_repository_cloned_after_the_first_resolution_is_listed_at_the_next_one(
    tmp_path: Path,
) -> None:
    workspace = _estate(tmp_path)
    ledger: dict[str, object] = {}
    assert resolved_build_roots(ledger, workspace) == ["repo-one", "scratch/repo-two"]
    _repository(workspace, "scratch/repo-late")
    later = resolved_build_roots(ledger, workspace)
    assert later == ["repo-one", "scratch/repo-late", "scratch/repo-two"]
    assert ledger[BUILD_ROOTS_KEY] == later
    # The rule of a guard that cannot see the tree reads the refreshed list.
    line = "cd scratch/repo-late && mvn -o -T 1C test"
    assert threads_violation(line, cwd=ROOT, build_roots=later) is not None
    # Where the tree cannot be read the held list stands, and nothing is lost from it.
    assert resolved_build_roots(ledger, tmp_path / "absent") == later
    assert resolved_build_roots(ledger, None) == later


def test_a_narrower_view_of_the_tree_removes_nothing_from_the_list(tmp_path: Path) -> None:
    ledger: dict[str, object] = {BUILD_ROOTS_KEY: ["repo-one", "scratch/repo-two"]}
    partial = tmp_path / "partial"
    _repository(partial, "repo-three")
    assert resolved_build_roots(ledger, partial) == ["repo-one", "repo-three", "scratch/repo-two"]
    # A build file that appears above a listed root makes the directory above the root.
    _repository(partial, "scratch")
    assert resolved_build_roots(ledger, partial) == ["repo-one", "repo-three", "scratch"]


def test_a_repository_nested_deeper_than_three_levels_is_listed(tmp_path: Path) -> None:
    workspace = _estate(tmp_path)
    assert BUILD_ROOT_DEPTH >= 5
    deep = "/".join(f"level-{n}" for n in range(1, BUILD_ROOT_DEPTH)) + "/repo-deep"
    assert deep.count("/") + 1 == BUILD_ROOT_DEPTH
    _repository(workspace, deep)
    _repository(workspace, "group-a/team-b/area-c/repo-four")
    # One level past the bound is not looked for; nothing below a root is.
    _repository(workspace, "/".join(f"far-{n}" for n in range(1, BUILD_ROOT_DEPTH + 1)) + "/repo")
    _repository(workspace, "repo-one/svc-alpha")
    assert build_roots(workspace) == sorted(
        ["repo-one", "scratch/repo-two", "group-a/team-b/area-c/repo-four", deep]
    )


def test_the_walk_stays_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    workspace = _estate(tmp_path)
    for n in range(40):
        (workspace / "notes" / f"topic-{n:02d}" / "pages").mkdir(parents=True)
    _repository(workspace, "notes/topic-39/pages/repo-far")
    listed: list[str] = []
    real = hooks.os.scandir

    def counting(path: str):  # type: ignore[no-untyped-def]
        listed.append(str(path))
        return real(path)

    monkeypatch.setattr(hooks.os, "scandir", counting)
    monkeypatch.setattr(hooks, "BUILD_ROOT_WALK_LIMIT", 50)
    roots = build_roots(workspace)
    assert len(listed) == 50
    # Level by level: the shallow repositories are found before a wide tree below them spends
    # the budget, and what was found by then is the answer.
    assert roots == ["repo-one", "scratch/repo-two"]
    # Build output, dependency trees and hidden directories are never listed.
    for skipped in ("target", "node_modules", ".git"):
        (workspace / skipped / "inner").mkdir(parents=True)
    listed.clear()
    monkeypatch.setattr(hooks, "BUILD_ROOT_WALK_LIMIT", 10_000)
    assert build_roots(workspace) == [
        "notes/topic-39/pages/repo-far",
        "repo-one",
        "scratch/repo-two",
    ]
    assert not [path for path in listed if Path(path).name in ("target", "node_modules", ".git")]
    assert not [path for path in listed if path.endswith("inner")]
