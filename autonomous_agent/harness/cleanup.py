"""Sweep helper for what a killed run leaves behind: worktrees on disk, containers still running.

A run removes its own containers and worktrees on every Python-reachable exit path — but `kill -9`
is not Python-reachable. The container keeps running, because its PID 1 is the keep-alive command
and `--rm` only fires when PID 1 exits (`autonomous_agent/roles/sandbox.py::_create_argv`), and the
per-trial `finally` blocks that would have removed the worktree died with the process. This module
is the recovery: one operator command that *lists* both kinds of residue, each beside the command
that would remove it, and removes nothing itself: a sweeper that deletes what it did not create
has no undo.

Run it as `./.venv/bin/python -m autonomous_agent.harness.cleanup`.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from autonomous_agent.harness import harness_config
from autonomous_agent.roles.sandbox import (
    CommandRunner,
    find_container_runtime,
    leftover_trial_containers,
)

#: Where the A/B harness keeps its run directories, and therefore where trial worktrees leak.
DEFAULT_RUNS_DIR = Path(__file__).resolve().parents[2] / str(harness_config.default("runs_dir"))


def claimed_worktrees(run_dir: Path) -> set[str]:
    """The `wt-*` names a run's journalled trials claim (`artifacts.worktree` or `trial_root`).

    A trial keeps its worktree as its deliverable, so a `wt-*` a journal row names
    is not a leak. A run without `trials.jsonl`, or an unparseable line, claims nothing.
    """
    journal = run_dir / "trials.jsonl"
    if not journal.exists():
        return set()
    names: set[str] = set()
    for line in journal.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        artifacts = row.get("artifacts") if isinstance(row, dict) else None
        if not isinstance(artifacts, dict):
            continue
        for key in ("worktree", "trial_root"):
            if isinstance(artifacts.get(key), str):
                names.add(artifacts[key])
    return names


def _worktrees(runs_dir: Path) -> list[Path]:
    return sorted(path for path in runs_dir.glob("*/wt-*") if path.is_dir())


def leftover_worktrees(runs_dir: Path) -> list[Path]:
    """Every `wt-*` directory under any run that **no journalled trial claims**, sorted.

    Worktrees are kept by default, so the test is the journal: a `wt-*` no row
    names is the killed-run residue this sweeper exists for.
    """
    return [p for p in _worktrees(runs_dir) if p.name not in claimed_worktrees(p.parent)]


def kept_worktrees(runs_dir: Path) -> list[Path]:
    """Every `wt-*` directory a journalled trial claims - kept by design, listed so an operator
    who wants the space back knows the command; removing one loses that trial's tree."""
    return [p for p in _worktrees(runs_dir) if p.name in claimed_worktrees(p.parent)]


def prune_command(worktree: Path) -> str | None:
    """The `git worktree prune` the parent clone needs once the directory is deleted, or None.

    A linked worktree's `.git` is a one-line file — `gitdir: <parent>/.git/worktrees/<name>` — so
    the parent clone's path is read from the leftover itself rather than guessed. After `rm -rf`,
    the clone still lists the dead worktree until pruned. None when the pointer is missing or has
    some other shape: the `rm -rf` is still right, there is just no clone to point at.
    """
    try:
        pointer = (worktree / ".git").read_text(encoding="utf-8")
    except OSError:
        return None
    head, sep, _ = pointer.strip().partition("/.git/worktrees/")
    if not sep or not head.startswith("gitdir: "):
        return None
    return f"git -C {head.removeprefix('gitdir: ')} worktree prune"


def render_report(
    *,
    worktrees: Sequence[Path],
    containers: Sequence[str],
    runtime: str | None,
    kept: Sequence[Path] = (),
) -> str:
    """The sweep, as text: findings with their removal commands, or the sentence that all is clean."""
    lines: list[str] = []
    if worktrees:
        lines.append(f"{len(worktrees)} leftover trial worktree(s) — remove with:")
        for worktree in worktrees:
            lines.append(f"  rm -rf {worktree}")
            prune = prune_command(worktree)
            if prune:
                lines.append(f"  {prune}")
    if kept:
        lines.append(
            f"{len(kept)} kept trial worktree(s) — a journalled trial's deliverable (kept by "
            f"default since 18/09/2026); not a leak, listed so the space is accounted for:"
        )
        for worktree in kept:
            prune = prune_command(worktree)
            reclaim = f"rm -rf {worktree}" + (f" && {prune}" if prune else "")
            # A claimed tree with no `.git` is not a kept worktree but what a teardown left
            # behind (root-owned container output `rmtree` could not remove).
            note = "" if (worktree / ".git").exists() else "residue of a pre-18/09/2026 teardown; "
            lines.append(f"  {worktree}  ({note}to reclaim: {reclaim})")
    if containers:
        lines.append(f"{len(containers)} trial container(s) still running — remove with:")
        lines.extend(f"  {runtime} rm --force {name}" for name in containers)
    if runtime is None:
        lines.append("no container runtime answered `images`; running containers were not checked.")
    if not lines:
        return "Nothing to sweep: no leftover worktrees, no running trial containers."
    if not worktrees and not containers:
        lines.append("Nothing to sweep: no leftover worktrees, no running trial containers.")
    lines.append("This helper removes nothing; the commands above are the operator's to run.")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None, *, runner: CommandRunner | None = None) -> int:
    """List the residue and exit 0 either way — a sweep is a report, not a gate."""
    parser = argparse.ArgumentParser(
        prog="autonomous_agent.harness.cleanup",
        description="List leftover trial worktrees and running trial containers; remove nothing.",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=DEFAULT_RUNS_DIR,
        help=f"runs tree to sweep for wt-* worktrees (default: {DEFAULT_RUNS_DIR})",
    )
    parser.add_argument(
        "--runtime",
        default=None,
        help="container runtime to query; default probes like the sandbox does",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    runtime: str | None
    if args.runtime:
        runtime = args.runtime
    elif runner is not None:
        runtime = find_container_runtime(runner=runner)
    else:
        runtime = find_container_runtime()
    containers = (
        leftover_trial_containers(runner=runner, runtime=runtime) if runtime is not None else []
    )
    print(
        render_report(
            worktrees=leftover_worktrees(args.runs_dir),
            containers=containers,
            runtime=runtime,
            kept=kept_worktrees(args.runs_dir),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
