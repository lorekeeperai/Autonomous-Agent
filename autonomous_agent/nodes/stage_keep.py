"""What a design stage has finished is an artifact of the stage as it completes, so a stage
retried after a model-service error (`nodes/stage_retry`) starts from it.

Two things are kept, for the design role only (`KEPT_STAGES`):

* **the accepted sketch** - after the scope rounds and the follow-up, the sketch the detail calls
  are authored from;
* **each finished detail batch** - the items its call answered, after its lone re-asks.

Both go to the run ledger (`ledger["stage_kept"][<role>]`) and to
`<run dir>/stage_keep/<role>/` (`sketch.json`, `batch-<n>-of-<m>.json`). In process the ledger is
what the second attempt reads. In a role container or a hosted session the ledger is the launch's
own and dies with it; its run directory is the agent directory, which the host reads after the
failure (`resume(..., agent_dir=...)`) into its own ledger - a key of the stash the next launch is
handed (`agent_protocol.LEDGER_STASH_KEYS`).

Only a retry resumes: `resume` marks the record, `begin` returns a marked record and drops an
unmarked one, so a first attempt can never start from something left behind. A kept sketch is the
first attempt's own accepted one and a kept batch its own answer, loaded through the same models;
a record that does not load, or a batch whose ids are not its group's, is authored again. Nothing
is taken from or added to what the role reads: the detail calls of the missing batches receive the
prompt the first attempt's would have. `forget` drops the record when the stage is over, so no
later launch is handed it. Every function here never raises.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from autonomous_agent.activity import log_audit_event
from autonomous_agent.ledger import RunLedger

#: The ledger key (one of `agent_protocol.LEDGER_STASH_KEYS`, by value there).
KEPT_KEY = "stage_kept"
#: The directory under the run directory (in a container: under the agent directory).
KEEP_DIR = "stage_keep"
SKETCH_FILE = "sketch.json"
BATCH_FILE = "batch-{number}-of-{of}.json"
#: The stages whose work is kept: the design. A plan is a story child's attempt.
KEPT_STAGES: frozenset[str] = frozenset({"architect_design"})
#: The event a second attempt writes when it starts from a kept record: `sketch`,
#: `detail_batches` (the batch numbers not authored again), `of`.
PHASE_RESUMED = "stage_resumed"
_RESUME = "resume"


def _record(ledger: RunLedger | None, role: str) -> dict[str, Any] | None:
    kept = ledger.get(KEPT_KEY) if ledger is not None else None
    record = kept.get(role) if isinstance(kept, dict) else None
    return record if isinstance(record, dict) else None


def _directory(ledger: RunLedger | None, role: str) -> Path | None:
    run_dir = ledger.get("run_dir") if ledger is not None else None
    return Path(str(run_dir)) / KEEP_DIR / role if run_dir else None


def _write(path: Path, data: Any) -> None:
    """Whole or not at all: a launch can end between two bytes."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")
        partial.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        os.replace(partial, path)
    except OSError:
        pass


def keep_sketch(ledger: RunLedger | None, role: str, sketch: Any) -> None:
    """The accepted sketch of `role`'s stage, kept. It replaces whatever record was there: the
    batches of another sketch are not this one's."""
    try:
        if ledger is None or role not in KEPT_STAGES or not isinstance(sketch, BaseModel):
            return
        dump = sketch.model_dump(mode="json")
        ledger.setdefault(KEPT_KEY, {})[role] = {"sketch": dump, "batches": {}}
        directory = _directory(ledger, role)
        if directory is not None:
            _write(directory / SKETCH_FILE, dump)
    except Exception:  # noqa: BLE001 - a record that cannot be kept is a batch authored again
        return


def keep_batch(
    ledger: RunLedger | None,
    role: str,
    number: int,
    of: int,
    ids: Sequence[Any],
    items: Sequence[Any],
) -> None:
    """One finished detail batch, kept beside the sketch it was authored from."""
    try:
        record = _record(ledger, role)
        if record is None or role not in KEPT_STAGES:
            return
        entry = {
            "of": int(of),
            "ids": [str(i) for i in ids],
            "items": [item.model_dump(mode="json") for item in items],
        }
        record.setdefault("batches", {})[str(number)] = entry
        directory = _directory(ledger, role)
        if directory is not None:
            _write(directory / BATCH_FILE.format(number=number, of=of), {"number": number, **entry})
    except Exception:  # noqa: BLE001
        return


def _from_directory(directory: Path) -> dict[str, Any] | None:
    """What a failed launch left under its agent directory, or `None` without a sketch."""
    try:
        sketch = json.loads((directory / SKETCH_FILE).read_text(encoding="utf-8"))
        if not isinstance(sketch, dict):
            return None
        batches: dict[str, Any] = {}
        for path in sorted(directory.glob("batch-*-of-*.json")):
            try:
                entry = json.loads(path.read_text(encoding="utf-8"))
                batches[str(int(entry["number"]))] = {
                    "of": int(entry["of"]),
                    "ids": list(entry["ids"]),
                    "items": list(entry["items"]),
                }
            except Exception:  # noqa: BLE001, S112 - an unreadable batch is authored again
                continue
        return {"sketch": sketch, "batches": batches}
    except Exception:  # noqa: BLE001
        return None


def resume(
    ledger: RunLedger | None, role: str, *, agent_dir: Path | str | None = None
) -> dict[str, Any]:
    """Mark `role`'s kept record for the second attempt and say what it holds:
    `{"sketch": bool, "detail_batches": "<n> of <m>"}` - the `reused` fields of `stage_retry`.
    `agent_dir` is a failed launch's agent directory: its files become the host ledger's record."""
    nothing = {"sketch": False, "detail_batches": "0 of 0"}
    try:
        if ledger is None or role not in KEPT_STAGES:
            return nothing
        if agent_dir is not None:
            found = _from_directory(Path(agent_dir) / KEEP_DIR / role)
            if found is None:
                forget(ledger, role)
                return nothing
            ledger.setdefault(KEPT_KEY, {})[role] = found
        record = _record(ledger, role)
        if record is None or not isinstance(record.get("sketch"), dict):
            return nothing
        record[_RESUME] = True
        batches = record.get("batches") or {}
        of = max((int(entry.get("of", 0)) for entry in batches.values()), default=0)
        if not of:
            of = len(record["sketch"].get("stories") or [])
            of = 0 if not batches else of
        return {"sketch": True, "detail_batches": f"{len(batches)} of {of}"}
    except Exception:  # noqa: BLE001
        return nothing


def begin(ledger: RunLedger | None, role: str) -> dict[str, Any] | None:
    """The record an attempt starts from: the one a retry marked, else `None` - and an unmarked
    record is dropped, since a first attempt keeps its own."""
    try:
        record = _record(ledger, role)
        if record is None:
            return None
        if role in KEPT_STAGES and record.get(_RESUME) is True:
            return record
        forget(ledger, role)
    except Exception:  # noqa: BLE001 - nothing to start from
        return None
    return None


def sketch_of(kept: Mapping[str, Any] | None, model: type[BaseModel]) -> Any:
    """The kept sketch as `model`, or `None` when there is none or it does not load."""
    try:
        if kept is None or not isinstance(kept.get("sketch"), dict):
            return None
        return model.model_validate(kept["sketch"])
    except Exception:  # noqa: BLE001 - a sketch that does not load is authored again
        return None


def batches_of(
    kept: Mapping[str, Any] | None,
    groups: Sequence[Sequence[Any]],
    load: Callable[[list[Any]], list[Any]],
) -> dict[int, list[Any]]:
    """`{batch number: items}` for every kept batch that is still this design's: the same count of
    batches, the group's ids in its order, and items `load` accepts with those ids."""
    out: dict[int, list[Any]] = {}
    batches = kept.get("batches") if kept is not None else None
    if not isinstance(batches, Mapping):
        return out
    for number, group in enumerate(groups, start=1):
        try:
            entry = batches.get(str(number))
            ids = [str(item.id) for item in group]
            if not isinstance(entry, Mapping) or int(entry["of"]) != len(groups):
                continue
            if list(entry["ids"]) != ids:
                continue
            items = load(list(entry["items"]))
            if [str(item.id) for item in items] != ids:
                continue
            out[number] = items
        except Exception:  # noqa: BLE001, S112 - a batch that does not load is authored again
            continue
    return out


def record_resumed(
    ledger: RunLedger | None, role: str, *, sketch: bool, batches: Sequence[int], of: int
) -> None:
    log_audit_event(
        ledger,
        {
            "node": role,
            "phase": PHASE_RESUMED,
            "sketch": sketch,
            "detail_batches": sorted(batches),
            "of": of,
        },
    )


def forget(ledger: RunLedger | None, role: str) -> None:
    """Drop `role`'s record from the ledger (the files stay): the stage is over."""
    try:
        kept = ledger.get(KEPT_KEY) if ledger is not None else None
        if isinstance(kept, dict):
            kept.pop(role, None)
            if not kept and ledger is not None:
                ledger.pop(KEPT_KEY, None)
    except Exception:  # noqa: BLE001
        return
