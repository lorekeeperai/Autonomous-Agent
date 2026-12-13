"""The build roots of the workspace are resolved once and handed to the guard.

The parallel-build rule reads the tree to tell a whole repository from a module of a reactor, and
the guard's process may not see the workspace. The roots are resolved where the tree is readable,
kept on the run's ledger, handed to every agent with the ledger's stash, and the rule reads the
list.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.agent_main import local_ledger
from autonomous_agent.agent_protocol import LEDGER_STASH_KEYS, ledger_subset
from autonomous_agent.config import INTEGRATION_LABEL
from autonomous_agent.guardrails.hooks import (
    BUILD_ROOTS_KEY,
    Guardrail,
    GuardrailViolation,
    build_roots,
    resolved_build_roots,
    threads_violation,
)

ROOT = "/workspace"
POM = "<project><modelVersion>4.0.0</modelVersion></project>\n"
ROOTS = ["repo-one", "scratch/repo-two"]


def _estate(tmp_path: Path) -> Path:
    """A workspace of whole repositories: `repo-one` a reactor with the module `svc-alpha`,
    `scratch/repo-two` a second repository, build output and a dependency tree beside them."""
    workspace = tmp_path / "ws"
    for directory in (
        "repo-one/svc-alpha",
        "scratch/repo-two",
        "notes",
        "repo-one/target/classes",
        "scratch/repo-two/node_modules/lib-x",
        ".git/hooks",
    ):
        (workspace / directory).mkdir(parents=True)
    for directory in (
        "repo-one",
        "repo-one/svc-alpha",
        "scratch/repo-two",
        "scratch/repo-two/node_modules/lib-x",
        ".git/hooks",
    ):
        (workspace / directory / "pom.xml").write_text(POM, encoding="utf-8")
    return workspace


def test_the_build_roots_of_a_workspace(tmp_path: Path) -> None:
    assert build_roots(_estate(tmp_path)) == ROOTS
    reactor = tmp_path / "mono"
    (reactor / "svc-alpha").mkdir(parents=True)
    for directory in (".", "svc-alpha"):
        (reactor / directory / "pom.xml").write_text(POM, encoding="utf-8")
    # One reactor: nothing below the root is a build root. No tree: nothing is known.
    assert build_roots(reactor) == []
    assert build_roots(tmp_path / "absent") is None
    assert build_roots(None) is None


@pytest.mark.parametrize(
    "line",
    [
        "cd repo-one && mvn -o -fae -T 1C test",
        "cd /workspace/scratch/repo-two && mvn -o -T 2 test",
        "cd ./repo-one/ && bash -c 'mvn -o -T 1C test'",
    ],
)
def test_with_a_list_and_no_readable_tree_a_parallel_build_in_a_build_root_is_whole_tree(
    line: str,
) -> None:
    why = threads_violation(line, cwd=ROOT, build_roots=ROOTS)
    assert why is not None and "rule `threads`" in why and "without `-T`" in why
    # Without a list and without a tree the rule has nothing to read.
    assert threads_violation(line, cwd=ROOT) is None
    assert threads_violation(line, cwd=ROOT, build_roots=None, workspace=None) is None


@pytest.mark.parametrize(
    "line",
    [
        "cd repo-one/svc-alpha && mvn -o -T 1C test",
        "cd repo-one && mvn -o -T 1C -pl svc-alpha test",
        "cd repo-one && mvn -o test",
        "cd notes && mvn -o -T 1C test",
    ],
)
def test_with_a_list_a_module_and_a_scoped_build_pass(line: str) -> None:
    assert threads_violation(line, cwd=ROOT, build_roots=ROOTS) is None, line


def test_the_roots_are_resolved_once_and_kept_on_the_ledger(tmp_path: Path) -> None:
    workspace = _estate(tmp_path)
    ledger: dict[str, object] = {}
    assert resolved_build_roots(ledger, workspace) == ROOTS
    assert ledger[BUILD_ROOTS_KEY] == ROOTS
    # A later reader gets the list where the tree cannot be seen.
    assert resolved_build_roots(ledger, tmp_path / "absent") == ROOTS
    assert resolved_build_roots(ledger, None) == ROOTS
    # A reader that sees the tree reads it again: a repository that appeared is listed.
    (workspace / "repo-three").mkdir()
    (workspace / "repo-three" / "pom.xml").write_text(POM, encoding="utf-8")
    assert resolved_build_roots(ledger, workspace) == sorted([*ROOTS, "repo-three"])
    # Nothing readable and nothing handed over: nothing known, nothing recorded.
    empty: dict[str, object] = {}
    assert resolved_build_roots(empty, tmp_path / "absent") is None and empty == {}
    assert resolved_build_roots(None, workspace) == sorted([*ROOTS, "repo-three"])


def test_the_list_travels_with_the_ledger_stash(tmp_path: Path) -> None:
    assert BUILD_ROOTS_KEY in LEDGER_STASH_KEYS
    stash = ledger_subset({"run_id": "r1", BUILD_ROOTS_KEY: ROOTS})
    assert stash[BUILD_ROOTS_KEY] == ROOTS
    ledger = local_ledger(tmp_path / "agent", stash)
    assert ledger[BUILD_ROOTS_KEY] == ROOTS


def test_the_guard_reads_the_list_without_a_tree() -> None:
    def guard(roots: list[str] | None) -> Guardrail:
        return Guardrail(
            role=INTEGRATION_LABEL,
            allowed_tools={"sandbox_shell"},
            workspace=None,
            container_tools={"sandbox_shell"},
            container_root=ROOT,
            soft=True,
            max_soft_refusals=3,
            build_roots=roots,
        )

    line = {"command": "cd /workspace/repo-one && mvn -T 1C test"}
    guard(None).check_call("sandbox_shell", dict(line))
    listed = guard(ROOTS)
    listed.check_call("sandbox_shell", {"command": "cd repo-one/svc-alpha && mvn -o -T 1C test"})
    with pytest.raises(GuardrailViolation) as refused:
        listed.check_call("sandbox_shell", dict(line))
    assert refused.value.rule == "threads"
