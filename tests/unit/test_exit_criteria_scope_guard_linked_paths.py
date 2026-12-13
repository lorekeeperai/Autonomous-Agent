"""The scope guard resolves linked paths.

`build_commands.build_scope_dir` relativises an absolute directory against `cwd` by real path, so a
session whose cwd is a link to the tree (the `/workspace` link) and a command that quotes the tree's
real path (`cd /mnt/aa/runs/<inv>/wt-x-1/scratch/<repo> && npm ci …`) read the same in-scope
directory. One test: a real symlinked cwd (`tmp/workspace -> tmp/wt`) in both directions, that
command shape through `build_scope_dir` and through the Guardrail's Node scope rule, a path outside
both, and every case of `test_build_scope_dir_reads_cd_prefix_and_C` (called, not copied), so that
contract is met here byte for byte.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.build_commands import build_scope_dir
from autonomous_agent.guardrails.hooks import node_scope_violation
from tests.unit.test_build_commands_phases import (
    test_build_scope_dir_reads_cd_prefix_and_C as existing_build_scope_dir_cases,
)

pytestmark = pytest.mark.unit

#: A `cd <absolute path> && npm ci` line, with the shared-mount path stood in by the test's real directory.
REFUSED_SHAPE = (
    "mkdir -p /tmp/S-6 && cd {wt}/scratch/q && (nohup npm ci --no-audit --no-fund > "
    "/tmp/S-6/npm-ci.log 2>&1 &) ; sleep 2; echo started"
)


def test_exit_criteria_scope_guard_resolves_linked_paths(tmp_path: Path) -> None:
    # A real tree and a link to it: `wt/scratch/q` exists, `workspace -> wt`.
    wt = tmp_path.resolve() / "wt"
    (wt / "scratch" / "q").mkdir(parents=True)
    link = tmp_path.resolve() / "workspace"
    link.symlink_to(wt, target_is_directory=True)
    assert link.is_symlink() and (link / "scratch" / "q").is_dir()

    # An absolute real path under a linked cwd reads `scratch/q` (AgentCore's shape: cwd is the
    # `/workspace` link, the child quotes the EFS path).
    assert build_scope_dir(f"cd {wt}/scratch/q && npm ci", str(link)) == "scratch/q"
    # An absolute linked path under a real cwd reads the same.
    assert build_scope_dir(f"cd {link}/scratch/q && npm ci", str(wt)) == "scratch/q"
    # The command shape under a linked cwd reads `scratch/<repo>` ...
    refused = REFUSED_SHAPE.format(wt=wt)
    assert build_scope_dir(refused, str(link)) == "scratch/q"
    # ... and the Guardrail's Node scope rule admits it for a story that writes under `scratch/q`,
    # while a story that does not is still refused naming the directory as the workspace's.
    assert node_scope_violation(refused, ("scratch/q/src",), cwd=str(link)) is None
    foreign = node_scope_violation(refused, ("scratch/other/src",), cwd=str(link))
    assert foreign is not None and "`scratch/q`" in foreign

    # A path outside both stays absolute, whichever side is the link.
    assert build_scope_dir("cd /tmp/x && npm ci", str(link)) == "/tmp/x"
    assert build_scope_dir("cd /tmp/x && npm ci", str(wt)) == "/tmp/x"
    # A sibling of the real tree is outside the linked cwd too (no prefix match on the real names).
    sibling = tmp_path.resolve() / "wt-other"
    (sibling / "scratch" / "q").mkdir(parents=True)
    assert build_scope_dir(f"cd {sibling}/scratch/q && npm ci", str(link)) == f"{sibling}/scratch/q"

    # Every `build_scope_dir` case of the contract test holds here, byte for byte.
    existing_build_scope_dir_cases()
