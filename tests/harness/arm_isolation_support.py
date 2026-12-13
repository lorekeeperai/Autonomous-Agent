"""A synthetic run directory in the harness's layout and the trace events of one tool call, for
tests of the isolation audit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _attempt(tool: str, seq: int = 1, *, role: str = "developer[S-15]", **args: object) -> str:
    """One `node=tool, phase=attempt` event, in the shape the pipeline's `trace.jsonl` records."""
    return json.dumps(
        {"node": "tool", "phase": "attempt", "role": role, "seq": seq, "tool": tool, "args": args}
    )


class _Run:
    """A synthetic run directory in the harness's own layout, deep enough to be classified."""

    #: The directory holding the runs directory; a subclass names its own.
    RUNS_PARENT = "project"

    def __init__(
        self, tmp_path: Path, *, run_id: str = "smoketest-task-v1-21092026T0959", arm: str = "a"
    ) -> None:
        self.repo = tmp_path / "repo"
        # The classifier reads the run-tree marker - the two segments above the run directory -
        # off the stream's location, so the tree carries a runs directory under a named parent.
        self.runs = self.repo.joinpath(self.RUNS_PARENT, "runs")
        self.run_dir = self.runs / run_id
        self.worktree = self.run_dir / f"wt-{arm}-1"
        self.config = self.run_dir / f"claude-config-{arm}-1"
        self.claude = tmp_path / "home" / ".claude"
        self.memory = self.claude / "projects" / "-tmp-corpus" / "memory"
        self.worktree.mkdir(parents=True)

    def stream(self, *lines: str, name: str = "stream-a-1.jsonl") -> Path:
        path = self.run_dir / name
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def trace(self, *lines: str, aa_run_id: str = "task-v1-x-1") -> Path:
        """Arm X's own record, where the harness has the pipeline write it: `aa-runs/<id>/`."""
        path = self.run_dir / "aa-runs" / aa_run_id / "trace.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path


def _result(
    tool: str, seq: int, *, role: str = "developer[S-15]", ok: bool = True, error: str | None = None
) -> str:
    """One `node=tool, phase=result` event, in the shape the pipeline's `trace.jsonl` records: a
    success carries `ok: true` and no `error`; a refusal or a failure `ok: false` and the text."""
    event: dict[str, Any] = {
        "node": "tool",
        "phase": "result",
        "role": role,
        "seq": seq,
        "tool": tool,
        "ok": ok,
    }
    if error is not None:
        event["error"] = error
    return json.dumps(event)
