"""A run directory's one run record.

A run directory may hold two files with near-identical names: `run-meta.json` (what the launch
resolved, the planned worktree paths) and the legacy `run_meta.json` (the paths the trials used,
and nothing else).

`RUN_RECORD_NAME` is the record: every writer writes it, every reader reads it through
`read_run_record`. It holds both path sets - `worktrees` (planned before anything is spent) and
`worktrees_made` (the paths the trials used) - and `worktrees_of` gives the trials' paths over
the planned ones.

A recorded run keeps the files it was written with: nothing here renames or rewrites
`LEGACY_RUN_RECORD_NAME`. `read_run_record` falls back to it - a key only the legacy file holds
is read from it, and beside a record its `worktrees` are what they were there, the trials' paths
(`worktrees_made`). `merge_run_record` writes the record only; in a directory that holds only the
legacy file it starts from what that file says, so nothing a reader saw is lost.

Standard library only: every harness module may import it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

#: The run record: beside `trials.jsonl`, merge-written.
RUN_RECORD_NAME = "run-meta.json"
#: The legacy name; read on recorded runs, never written.
LEGACY_RUN_RECORD_NAME = "run_meta.json"
#: Both names, the record first.
RUN_RECORD_NAMES: tuple[str, ...] = (RUN_RECORD_NAME, LEGACY_RUN_RECORD_NAME)

#: The planned worktree paths, `{arm: <absolute path>}`, written before anything is spent.
PLANNED_WORKTREES = "worktrees"
#: The paths the trials used, `{arm: <absolute path>}`, written once they ran.
MADE_WORKTREES = "worktrees_made"


def _load(path: Path) -> dict[str, Any] | None:
    """The object in `path`; `None` when the file is absent, unreadable or not an object."""
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return None
    return loaded if isinstance(loaded, dict) else None


def read_run_record(run_dir: Path) -> dict[str, Any]:
    """The run's record, `{}` when the directory holds none that parses. Never raises.

    On a recorded run that also holds the legacy file, a key only that file holds is added, and
    its `worktrees` - the trials' paths - are read as `worktrees_made` unless the record already
    carries that key. A directory with only the legacy file reads as that file."""
    record = _load(Path(run_dir) / RUN_RECORD_NAME)
    legacy = _load(Path(run_dir) / LEGACY_RUN_RECORD_NAME)
    if record is None:
        return dict(legacy) if legacy is not None else {}
    if legacy is None:
        return record
    merged = dict(record)
    for key, value in legacy.items():
        if key == PLANNED_WORKTREES:
            merged.setdefault(MADE_WORKTREES, value)
        else:
            merged.setdefault(key, value)
    return merged


def merge_run_record(run_dir: Path, updates: Mapping[str, Any]) -> dict[str, Any]:
    """Merge `updates` into the record, keeping every key another writer already put there, and
    return what was written. The legacy file is never written: where it is the only one, the
    record starts from its content. Raises `OSError` when the record cannot be written."""
    path = Path(run_dir) / RUN_RECORD_NAME
    current = _load(path)
    if current is None:
        current = _load(Path(run_dir) / LEGACY_RUN_RECORD_NAME) or {}
    merged = {**current, **updates}
    path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    return merged


def worktrees_of(record: Mapping[str, Any]) -> dict[str, Any]:
    """`{arm: path}`: the paths the trials used over the planned ones; `{}` when neither is
    recorded."""
    planned, made = record.get(PLANNED_WORKTREES), record.get(MADE_WORKTREES)
    return {
        **(planned if isinstance(planned, Mapping) else {}),
        **(made if isinstance(made, Mapping) else {}),
    }


#: The journal of a run: one row per arm and trial.
TRIALS_JOURNAL = "trials.jsonl"
#: The arm whose trials also leave a directory under `aa-runs/` (`<task>-x-<trial>`).
PIPELINE_ARM = "x"
#: The files a trial leaves beside the journal, by arm and trial number.
_TRIAL_FILE = re.compile(
    r"^(?:diff-(?P<d>[^-]+)-(?P<dn>\d+)\.patch|stream-(?P<s>[^-]+)-(?P<sn>\d+)\.jsonl)$"
)
_PIPELINE_DIR = re.compile(rf"-{PIPELINE_ARM}-(?P<n>\d+)$")


def trial_numbers(run_dir: Path) -> dict[str, list[int]]:
    """`{arm: [trial, ...]}` - the trials a run directory holds of each arm, ascending:
    the `trial` of the arm's rows in `trials.jsonl`, the `<n>` of its
    `diff-<arm>-<n>.patch` and `stream-<arm>-<n>.jsonl`, and for the pipeline arm of its
    `aa-runs/<task>-x-<n>` directories - so a trial that has left a stream and no row yet counts.
    A run with several trials is one where an arm has more than one number. `{}` for a directory
    that holds none of these. Never raises."""
    found: dict[str, set[int]] = {}

    def note(arm: Any, number: Any) -> None:
        if (
            isinstance(arm, str)
            and arm
            and isinstance(number, int)
            and not isinstance(number, bool)
        ):
            found.setdefault(arm, set()).add(number)

    root = Path(run_dir)
    try:
        lines = (root / TRIALS_JOURNAL).read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            note(row.get("arm"), row.get("trial"))
    try:
        names = sorted(p.name for p in root.iterdir())
    except OSError:
        names = []
    for name in names:
        match = _TRIAL_FILE.match(name)
        if match is not None:
            note(match["d"] or match["s"], int(match["dn"] or match["sn"]))
    try:
        records = sorted(p.name for p in (root / "aa-runs").iterdir() if p.is_dir())
    except OSError:
        records = []
    for name in records:
        match = _PIPELINE_DIR.search(name)
        if match is not None:
            note(PIPELINE_ARM, int(match["n"]))
    return {arm: sorted(found[arm]) for arm in sorted(found)}
