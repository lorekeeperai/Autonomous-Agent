"""The sketch before and after each scope round, kept as files.

A `scope_reask` event holds the ids, surfaces and field names of a round (`before`, `changed`)
and nothing of the answer's text: what a round rewrote - a decision's reason, a story's intent,
the overview - is not on the event. So each round writes the two sketches it stands between,
whole, beside the trace:

    <run directory>/scope_rounds/round-<n>-before.json    the sketch the ask was put to
    <run directory>/scope_rounds/round-<n>-after.json     the sketch it was answered with

`<n>` is the round's number (1 the re-ask, 2 its one refusal, 3 the extra ask) or `followup`
(the ask after them, whose `after` is the sketch with the stories it added). A round whose call
failed has no `after`. The run directory is the ledger's `run_dir`: for a role that runs in a
container that is its **agent directory** (`<run>/agents/<agent>/`), a path the host already
reads - the way the consumers lookup's record travels (`grounding/consumers_lookup.py`).
`read_round` finds either place.

- **Bounded.** A sketch is its overview, its skeletons, its guidance and its decisions. One
  file holds at most `SKETCH_FILE_MAX_BYTES` (256 KB); over it
  the file keeps `stories` and `scope_decisions` - what the scope rules read - and
  `truncated_here` names the fields left out; still over, nothing is written and the event's
  `sketches.not_kept` says so. At most eight files per sketch (three rounds and the follow-up).
- **A record only.** No role is handed the files or their paths, no rule reads them, and they
  are the *last* sketch's: a design stage tried again replaces them.
- **Never a cost.** Whole files (a temporary file and a rename); a directory that cannot be
  written, a ledger without a run directory or a sketch this cannot dump yields `None` and the
  round goes on.

The event gains `sketches: {before: <path>, after: <path>}`, relative to the run directory of
the process that wrote them.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from autonomous_agent.activity import log_audit_event
from autonomous_agent.nodes.stage_keep import KEEP_DIR, KEPT_STAGES, SKETCH_FILE

#: The directory of the files inside a run directory, and where a contained role's run
#: directory lies inside the host's (`consumers_lookup.AGENTS_SUBDIR`).
ROUNDS_SUBDIR = "scope_rounds"
AGENTS_SUBDIR = "agents"
#: The key of the record on a round's event.
SKETCHES_KEY = "sketches"
#: The `<n>` of the ask after the scope rounds (`nodes/scope_followup.py`).
FOLLOWUP_ROUND = "followup"
#: The most one file holds.
SKETCH_FILE_MAX_BYTES = 262144
#: The event that says where a design's finished sketch is kept (`record_final`).
FINAL_PHASE = "sketch_kept"
WHY_NO_FINAL = "the stage kept no sketch file in this run directory"
#: What a file over the bound keeps: the fields the scope rules read.
_KEPT_OVER_BOUND = ("stories", "scope_decisions")


def _name(round_: int | str, side: str) -> str:
    return f"round-{round_}-{side}.json"


def _body(sketch: Any) -> bytes | None:
    """The sketch as the file's bytes, within the bound - whole, else its stories and decisions
    with `truncated_here`; `None` when even those are over it."""
    data = sketch.model_dump(mode="json")
    whole = json.dumps(data).encode()
    if len(whole) <= SKETCH_FILE_MAX_BYTES:
        return whole
    left_out = sorted(k for k in data if k not in _KEPT_OVER_BOUND)
    cut = {
        **{k: data[k] for k in _KEPT_OVER_BOUND if k in data},
        "truncated_here": (
            f"cut to {SKETCH_FILE_MAX_BYTES} bytes: the sketch is {len(whole)}; left out "
            + ", ".join(left_out)
        ),
    }
    body = json.dumps(cut).encode()
    return body if len(body) <= SKETCH_FILE_MAX_BYTES else None


def _write(directory: Path, name: str, body: bytes) -> None:
    fd, temp = tempfile.mkstemp(dir=directory, prefix=f".{name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(body)
        os.replace(temp, directory / name)
    except BaseException:
        Path(temp).unlink(missing_ok=True)
        raise


def keep(
    ledger: Mapping[str, Any] | None, round_: int | str, before: Any, after: Any
) -> dict[str, Any] | None:
    """Write the two sketches of round `round_` (module docstring) and return the event's
    `sketches` record: `{before: <path>, after: <path>}`, relative to the run directory; a side
    that was not written is `None` (`after` of a failed call; a side over the bound, which
    `not_kept` then names). `None` - no record - when nothing could be written. Never raises."""
    try:
        if ledger is None or not ledger.get("run_dir"):
            return None
        directory = Path(str(ledger["run_dir"])) / ROUNDS_SUBDIR
        bodies = {
            side: (None if sketch is None else _body(sketch))
            for side, sketch in (("before", before), ("after", after))
        }
        directory.mkdir(exist_ok=True)
        record: dict[str, Any] = {}
        over: list[str] = []
        for side, sketch in (("before", before), ("after", after)):
            name = _name(round_, side)
            body = bodies[side]
            if body is None:
                # No sketch on this side, or one over the bound: an earlier sketch's file of
                # the same round is not left to be read as this one's.
                (directory / name).unlink(missing_ok=True)
                record[side] = None
                if sketch is not None:
                    over.append(f"{side}: over {SKETCH_FILE_MAX_BYTES} bytes")
                continue
            _write(directory, name, body)
            record[side] = f"{ROUNDS_SUBDIR}/{name}"
        if over:
            record["not_kept"] = "; ".join(over)
        return record
    except Exception:  # noqa: BLE001 - a record on the path of a paid call
        return None


def read_round(run_dir: Any, round_: int | str) -> tuple[Any, Any]:
    """`(before, after)` of round `round_` as the files hold them, `None` for a side without a
    readable file: the newest of the run directory's own file (a role in this process) and its
    agents' (a contained role). For replays; no role and no rule calls it. Never raises."""
    out: list[Any] = []
    for side in ("before", "after"):
        name = _name(round_, side)
        found: Any = None
        try:
            root = Path(str(run_dir))
            candidates = [
                root / ROUNDS_SUBDIR / name,
                *root.glob(f"{AGENTS_SUBDIR}/*/{ROUNDS_SUBDIR}/{name}"),
            ]
            existing = sorted(
                (p for p in candidates if p.is_file()), key=lambda p: p.stat().st_mtime
            )
            if existing:
                found = json.loads(existing[-1].read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - a file this cannot read is no record
            found = None
        out.append(found)
    return out[0], out[1]


def record_final(ledger: Any, role: str) -> dict[str, Any] | None:
    """Where the finished sketch of `role`'s design is kept, written as one `sketch_kept` event.
    A design with no scope round and no follow-up has no round file. The sketch is not written a
    second time: the stage keeps the sketch it accepted - after the rounds and the follow-up - on
    **every** design
    (`stage_keep.keep_sketch`, `stage_keep/<role>/sketch.json`), so the record points at that
    file: `{file, bytes, scope_rounds: [the round files' names]}`, relative to the run directory
    of the process that wrote them; `file: None` with the `reason` when it is not there. `None`
    - no event - for a stage whose sketch is not kept (a plan) or without a run directory.
    Never raises."""
    try:
        if ledger is None or role not in KEPT_STAGES or not ledger.get("run_dir"):
            return None
        root = Path(str(ledger["run_dir"]))
        target = root / KEEP_DIR / role / SKETCH_FILE
        rounds = root / ROUNDS_SUBDIR
        record: dict[str, Any] = {
            "file": f"{KEEP_DIR}/{role}/{SKETCH_FILE}" if target.is_file() else None,
            "scope_rounds": (
                sorted(p.name for p in rounds.glob("round-*.json")) if rounds.is_dir() else []
            ),
        }
        if record["file"] is None:
            record["reason"] = WHY_NO_FINAL
        else:
            record["bytes"] = target.stat().st_size
        log_audit_event(ledger, {"node": role, "phase": FINAL_PHASE, **record})
        return record
    except Exception:  # noqa: BLE001 - a record on the path of a paid call
        return None
