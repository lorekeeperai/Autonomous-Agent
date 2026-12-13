"""The arms may read their own `/tmp`.

`/tmp` is the per-container tmpfs - nothing shared between arms or with the host - so the `claude`
command carries a second `--add-dir /tmp` beside `/workspace`, appended after `container_argv`'s
host→container mapping as a container-side path; the arm can then read its own
`/tmp/preflight.log` and the like. The container is the read boundary: `Read(//)`, `Read(~/)` and
`permissions.blockReadsOutsideWorkingDirectories` are off by default.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from autonomous_agent.harness.arm_container import (
    CONTAINER_TMP,
    CONTAINER_WORKSPACE,
    READ_DENY_RULES,
    ArmMounts,
    foreign_host_paths,
)
from autonomous_agent.harness.arm_mcp import container_argv
from tests.harness.contained_arms_support import _run, _Runner
from tests.harness.test_contained_arms import _expected_mounts, _launch

ROOT = Path(__file__).resolve().parents[2]
OPERATOR_DOCS = (
    "docs/architecture.md",
    "docs/gotchas.md",
)


def _add_dirs(command: list[str]) -> list[str]:
    return [command[i + 1] for i, tok in enumerate(command) if tok == "--add-dir"]


def _claude_command(argv: list[str]) -> list[str]:
    return argv[argv.index("claude") :]


def test_container_argv_appends_container_side_readables_after_the_mapping(tmp_path: Path) -> None:
    worktree = tmp_path / "wt-a-1"
    worktree.mkdir()
    mounts = ArmMounts(worktree=worktree, config_dir=tmp_path / "cfg", caches=(), mcp_configs=())
    host = ["-p", "x", "--add-dir", str(worktree), "--model", "m"]
    out = container_argv(host, mounts, readable=(CONTAINER_TMP,))
    assert _add_dirs(out) == [CONTAINER_WORKSPACE, CONTAINER_TMP], "the mapped dir first, then /tmp"
    assert out[-2:] == ["--add-dir", CONTAINER_TMP], "appended after everything the host argv had"
    assert foreign_host_paths(out, mounts) == []
    assert container_argv(host, mounts) == out[:-2], "without readables the argv is as before"


def test_a_host_path_is_refused_as_a_readable(tmp_path: Path) -> None:
    worktree = tmp_path / "wt-a-1"
    worktree.mkdir()
    mounts = ArmMounts(worktree=worktree, config_dir=tmp_path / "cfg", caches=(), mcp_configs=())
    host = ["-p", "x", "--add-dir", str(worktree)]
    with pytest.raises(ValueError, match="readable"):
        container_argv(host, mounts, readable=("/etc/passwd",))
    with pytest.raises(ValueError, match="readable"):
        container_argv(host, mounts, readable=(str(worktree),))
    with pytest.raises(ValueError, match="readable"):
        container_argv(host, mounts, readable=("relative/dir",))


def test_exit_criteria_arms_read_their_own_tmp(tmp_path: Path) -> None:
    """Both agent arms launch with `/workspace` and `/tmp` as added directories, no read block,
    and the product's documents name the flag."""
    run_dir = _run(tmp_path)
    for arm in ("a", "b"):
        runner = _Runner("")
        _launch(run_dir, arm, runner, other=(arm == "b"))
        argv = runner.calls[0][0]
        command = _claude_command(argv)
        assert _add_dirs(command) == [CONTAINER_WORKSPACE, CONTAINER_TMP], arm
        assert foreign_host_paths(argv, _expected_mounts(run_dir, arm, other=(arm == "b"))) == []
        doc = json.loads(command[command.index("--settings") + 1])
        # The container is the read boundary - the block and the `Read` rules are off;
        # `--add-dir /tmp` is still needed, because `acceptEdits` needs the directory for edits.
        assert "blockReadsOutsideWorkingDirectories" not in doc["permissions"]
        assert not set(READ_DENY_RULES) & set(doc["permissions"].get("deny") or [])
        # `/workspace` stays the working directory; `/tmp` is readable, not the cwd.
        assert "-w" in argv and argv[argv.index("-w") + 1] == CONTAINER_WORKSPACE
    for name in OPERATOR_DOCS:
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "--add-dir" in text and "/tmp" in text, f"{name} does not name the flag"
