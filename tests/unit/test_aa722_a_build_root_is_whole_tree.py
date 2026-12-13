"""The parallel-build rule treats a directory that is itself a build root as whole-tree.

Where each top-level directory is a whole repository, a parallel build inside one is a parallel
build of a whole repository. The rule reads the workspace: a directory that holds its own root build
file with no build file above it is a build root, and a parallel build there with no module list is
refused as a whole-tree one; inside a module of a reactor it passes.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.config import INTEGRATION_LABEL
from autonomous_agent.guardrails.hooks import Guardrail, GuardrailViolation, threads_violation

ROOT = "/workspace"
POM = "<project><modelVersion>4.0.0</modelVersion></project>\n"


def _estate(tmp_path: Path) -> Path:
    """A workspace of whole repositories: no build file at the root, `repo-one` a reactor with the
    module `svc-alpha`, `scratch/repo-two` a second repository."""
    workspace = tmp_path / "ws"
    for directory in ("repo-one", "repo-one/svc-alpha", "scratch/repo-two", "notes"):
        (workspace / directory).mkdir(parents=True)
    for directory in ("repo-one", "repo-one/svc-alpha", "scratch/repo-two"):
        (workspace / directory / "pom.xml").write_text(POM, encoding="utf-8")
    return workspace


def _reactor(tmp_path: Path) -> Path:
    """A workspace that is one reactor: a root build file and the module `svc-alpha`."""
    workspace = tmp_path / "mono"
    (workspace / "svc-alpha" / "inner").mkdir(parents=True)
    for directory in (".", "svc-alpha", "svc-alpha/inner"):
        (workspace / directory / "pom.xml").write_text(POM, encoding="utf-8")
    return workspace


@pytest.mark.parametrize(
    "line",
    [
        "cd repo-one && mvn -o -fae -T 1C test",
        "cd /workspace/repo-one && mvn -o -T 2 test",
        "cd scratch/repo-two && timeout 600 mvn -o --threads=2 test > /tmp/two.log 2>&1",
        "cd repo-one && bash -c 'mvn -o -T 1C test'",
        "cd repo-one/svc-alpha && mvn -o -T 1C test; cd ../../scratch/repo-two && mvn -T 1C test",
    ],
)
def test_a_parallel_build_of_a_build_root_is_whole_tree(line: str, tmp_path: Path) -> None:
    workspace = _estate(tmp_path)
    why = threads_violation(line, cwd=ROOT, workspace=workspace)
    assert why is not None, line
    # The refusal says how to write it instead.
    assert "rule `threads`" in why and "without `-T`" in why and "-pl <modules> -amd" in why
    # Without a workspace to read, the line passes.
    assert threads_violation(line, cwd=ROOT) is None


@pytest.mark.parametrize(
    "line",
    [
        "cd repo-one/svc-alpha && mvn -o -T 1C test",
        "cd /workspace/repo-one/svc-alpha && mvn -o -T 2 test",
        "cd repo-one && mvn -o -T 1C -pl svc-alpha test",
        "cd repo-one && mvn -o -fae test",
        "cd notes && mvn -o -T 1C test",
        "cd repo-one && npm test",
    ],
)
def test_inside_a_module_of_a_reactor_it_passes(line: str, tmp_path: Path) -> None:
    assert threads_violation(line, cwd=ROOT, workspace=_estate(tmp_path)) is None, line


def test_a_module_of_a_root_reactor_passes_and_the_root_stays_whole_tree(tmp_path: Path) -> None:
    workspace = _reactor(tmp_path)
    for line in (
        "cd svc-alpha && mvn -o -T 1C test",
        "cd svc-alpha/inner && mvn -o -T 1C test",
        "cd /workspace/svc-alpha && mvn -o -T 2 test",
    ):
        assert threads_violation(line, cwd=ROOT, workspace=workspace) is None, line
    assert threads_violation("mvn -o -T 1C test", cwd=ROOT, workspace=workspace) is not None


def test_the_guard_hands_the_rule_its_workspace(tmp_path: Path) -> None:
    guard = Guardrail(
        role=INTEGRATION_LABEL,
        allowed_tools={"sandbox_shell"},
        workspace=_estate(tmp_path),
        container_tools={"sandbox_shell"},
        container_root=ROOT,
        soft=True,
        max_soft_refusals=3,
    )
    guard.check_call("sandbox_shell", {"command": "cd repo-one/svc-alpha && mvn -o -T 1C test"})
    with pytest.raises(GuardrailViolation) as refused:
        guard.check_call("sandbox_shell", {"command": "cd /workspace/repo-one && mvn -T 1C test"})
    assert refused.value.rule == "threads"
