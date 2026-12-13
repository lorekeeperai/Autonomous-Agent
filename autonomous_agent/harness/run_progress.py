"""What a running arm X trial is doing, read from its run directory.

`progress_lines(run_dir)` gives one line per arm X trial under `run_dir/aa-runs/`: the stage of
the pipeline, the sessions live now and, during the fan-out, the story counts. The stage is told
by the files the gates write, the boundaries the flow document uses. Reading only; never raises.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

STAGE_PREFLIGHT = "Harness preflight"
STAGE_BUSINESS = "Business Agent"
STAGE_ARCHITECT = "Solutions-Architect"
STAGE_FAN_OUT = "Developer fan-out"
STAGE_INTEGRATION = "Integration pass"
STAGE_HARNESS = "Harness: diff, gate, report"
STAGE_HALTED = "halted"

#: The file that opens each stage, latest first: the first one present names the stage.
_STAGE_FILES: tuple[tuple[str, str], ...] = (
    ("HALT.md", STAGE_HALTED),
    ("status.md", STAGE_HARNESS),
    ("tasks.json", STAGE_INTEGRATION),
    ("design.json", STAGE_FAN_OUT),
    ("requirements.json", STAGE_ARCHITECT),
    ("prompt.md", STAGE_BUSINESS),
)

LAUNCHES_FILE = "launches.jsonl"
BACKLOG_FILE = "DESIGN_BACKLOG.md"
LIVE = "launched"
KIND_RESEARCHER = "researcher"
#: The story statuses of the design backlog, in the order a line reports them.
STORY_STATUSES: tuple[str, ...] = ("done", "started", "not-started", "not-built", "error")

_TRIAL_DIR = re.compile(r"-x-(\d+)$")
_STATUS_LINE = re.compile(r"(?m)^- Status: (.+)$")
_STATUS_CELL = re.compile(r"([a-z-]+) (\d+)")


def stage_of(trial_dir: Path) -> str:
    """The stage a trial is in, by the files its gates have written so far."""
    for name, stage in _STAGE_FILES:
        if (Path(trial_dir) / name).is_file():
            return stage
    return STAGE_PREFLIGHT


def live_sessions(trial_dir: Path) -> list[dict[str, Any]]:
    """The rows of `launches.jsonl` whose session was launched and has no later row, in launch
    order. A line that is not a JSON object is skipped."""
    try:
        text = (Path(trial_dir) / LAUNCHES_FILE).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    live: dict[str, dict[str, Any]] = {}
    for line in text.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        session = str(row.get("session_id") or row.get("name") or "")
        if row.get("status") == LIVE:
            live[session] = row
        else:
            live.pop(session, None)
    return list(live.values())


def story_counts(trial_dir: Path) -> dict[str, int]:
    """The non-zero story counts of the design backlog's status line, by status."""
    try:
        text = (Path(trial_dir) / BACKLOG_FILE).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}
    found = _STATUS_LINE.search(text)
    if found is None:
        return {}
    counts = {name: int(number) for name, number in _STATUS_CELL.findall(found.group(1))}
    return {name: counts[name] for name in STORY_STATUSES if counts.get(name)}


def _story_key(story: str) -> tuple[int, str]:
    digits = re.findall(r"\d+", story)
    return (int(digits[-1]) if digits else 0, story)


def _live_text(rows: list[dict[str, Any]]) -> str:
    stories = sorted({str(r["story"]) for r in rows if r.get("story")}, key=_story_key)
    researchers = sum(1 for r in rows if r.get("kind") == KIND_RESEARCHER)
    others = [
        str(r.get("label") or r.get("session_id"))
        for r in rows
        if not r.get("story") and r.get("kind") != KIND_RESEARCHER
    ]
    parts = others + stories
    if researchers:
        parts.append(f"{researchers} researcher" + ("s" if researchers != 1 else ""))
    return ", ".join(parts)


def _trial_line(trial_dir: Path) -> str:
    stage = stage_of(trial_dir)
    parts = [stage]
    if stage == STAGE_FAN_OUT:
        counts = story_counts(trial_dir)
        if counts:
            parts.append("stories " + ", ".join(f"{n} {name}" for name, n in counts.items()))
    live = _live_text(live_sessions(trial_dir))
    if live:
        parts.append(f"live: {live}")
    return " · ".join(parts)


def progress_lines(run_dir: Path) -> list[str]:
    """One line per arm X trial of the run, in trial order; `[]` for a run without one or a run
    directory that cannot be read."""
    try:
        trials = sorted(
            (int(found.group(1)), path)
            for path in (Path(run_dir) / "aa-runs").iterdir()
            if path.is_dir() and (found := _TRIAL_DIR.search(path.name))
        )
        many = len(trials) > 1
        return [
            f"arm X{f' trial {number}' if many else ''}: {_trial_line(path)}"
            for number, path in trials
        ]
    except Exception:  # noqa: BLE001 - a progress line never costs a status answer
        return []
