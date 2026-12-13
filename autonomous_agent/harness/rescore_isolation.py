"""Re-score the isolation of a recorded run: `--rescore-isolation RUN_DIR`.

`--rerender-from` re-renders from `trials.jsonl` and never re-classifies isolation, so a row keeps
the classification it was journalled with. This runs the scan `_record_outside_reach`
runs, over the recorded streams and traces, with the same functions and the same flags:

* arm X: `outside_reach_trace` over `<aa_run_dir>/trace.jsonl`, worktree = the trial root,
  `contained_shell=True` when the row's `sandbox` is `attached` (the run container);
* agent arms: `outside_reach` over the row's stream, `contained=True` (`run_agent_arm` runs the
  per-trial arm container or raises, so every journalled agent-arm row ran contained).

It writes `isolation-rescored.json` beside the journal and **never rewrites `trials.jsonl`**: the
journal is the record of what the harness decided at the time.
Isolation only - the registry count and every other figure are left to the journal.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from autonomous_agent.harness.arm_isolation import (
    contaminating_calls,
    outside_reach,
    outside_reach_trace,
    reach_summary,
)

#: The sidecar, beside `trials.jsonl`.
RESCORE_NAME = "isolation-rescored.json"
#: Same name as `abx_harness.JOURNAL_NAME`; repeated so this module imports nothing heavy.
JOURNAL_NAME = "trials.jsonl"
CLASSIFIER = "arm_isolation"
#: The note `_record_outside_reach` writes into a row's reason when the count is non-zero.
ISOLATION_NOTE_PREFIX = "arm reached outside its worktree: "
#: `reach_summary` joins its benign tail with this; it is part of the isolation note, not another note.
BENIGN_SEGMENT = "benign: "
PIPELINE_ARM = "x"
SANDBOX_ATTACHED = "attached"


def _resolve(run_dir: Path, recorded: str | None, *, under: str | None = None) -> Path | None:
    """A journalled path, as recorded when it exists, else its basename under `run_dir` (or
    `run_dir/<under>`): an archived or moved run keeps its layout but not its absolute paths."""
    if not recorded:
        return None
    path = Path(recorded)
    if path.is_absolute() and path.exists():
        return path
    base = run_dir / under if under else run_dir
    return base / path.name


def _isolation_only(reason: str) -> bool:
    """Did the row's reason come from the isolation note alone? The note's own summary may hold one
    `; benign: …` segment; any other `; `-joined segment is another note (registry, timeout, …)."""
    if not reason.startswith(ISOLATION_NOTE_PREFIX):
        return False
    segments = reason[len(ISOLATION_NOTE_PREFIX) :].split("; ")
    return all(segment.startswith(BENIGN_SEGMENT) for segment in segments[1:])


def _worktree(run_dir: Path, artifacts: Mapping[str, Any]) -> Path | None:
    recorded = artifacts.get("worktree_path")
    if recorded:
        return _resolve(run_dir, str(recorded))
    name = artifacts.get("trial_root") or artifacts.get("worktree")
    return run_dir / str(name) if name else None


def rescore_row(run_dir: Path, row: Mapping[str, Any]) -> dict[str, Any]:
    """One journal row re-scanned: the sidecar's row."""
    artifacts: Mapping[str, Any] = row.get("artifacts") or {}
    arm = row.get("arm")
    original_status = row.get("status")
    original_reach = row.get("outside_reach")
    out: dict[str, Any] = {
        "arm": arm,
        "trial": row.get("trial"),
        "original_status": original_status,
        "original_outside_reach": original_reach,
        "outside_reach": None,
        "summary": "",
        "status": original_status,
    }
    if arm == PIPELINE_ARM:
        aa_run = _resolve(run_dir, artifacts.get("aa_run_dir"), under="aa-runs")
        transcript = aa_run / "trace.jsonl" if aa_run is not None else None
    else:
        stream = artifacts.get("stream")
        transcript = _resolve(run_dir, str(stream)) if stream else None
    worktree = _worktree(run_dir, artifacts)
    if transcript is None or not transcript.is_file():
        out["summary"] = f"not recorded: no transcript at {transcript or 'an unrecorded path'}"
        return out
    if worktree is None:
        out["summary"] = "not recorded: the row names no worktree"
        return out
    if arm == PIPELINE_ARM:
        reaches = outside_reach_trace(
            transcript, worktree, contained_shell=row.get("sandbox") == SANDBOX_ATTACHED
        )
    else:
        reaches = outside_reach(transcript, worktree, contained=True)
    count = contaminating_calls(reaches)
    out["outside_reach"] = count
    out["summary"] = reach_summary(reaches)
    if count == 0 and original_status == "error" and _isolation_only(str(row.get("reason") or "")):
        out["status"] = "ok"
    elif count > 0 and original_status == "ok":
        out["status"] = "error"
    return out


def rescore(run_dir: Path, *, today: datetime | None = None) -> dict[str, Any]:
    """The sidecar document for `run_dir`, one row per journal row in journal order. Reads only."""
    run_dir = Path(run_dir)
    rows = [
        json.loads(line)
        for line in (run_dir / JOURNAL_NAME).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return {
        "rescored_at": (today or datetime.now(UTC)).isoformat(timespec="seconds"),
        "classifier": CLASSIFIER,
        "rows": [rescore_row(run_dir, row) for row in rows],
    }


def write_rescore(run_dir: Path, *, today: datetime | None = None) -> Path:
    """`rescore` written to `run_dir/isolation-rescored.json` (replacing an earlier one)."""
    run_dir = Path(run_dir)
    path = run_dir / RESCORE_NAME
    doc = rescore(run_dir, today=today)
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
