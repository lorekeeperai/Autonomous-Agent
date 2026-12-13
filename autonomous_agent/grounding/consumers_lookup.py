"""One consumers lookup per design.

The emitted identifiers of a design are looked up by the design role, for its one look at the
finished design (`nodes/reach_reask.py`), and by the design gate
(`nodes/design_gate._consumers_lookup`). Both call the one function, `lookup`, with the one pair
of caps, so the two read the same inputs:

- the space scope is the run's resolved ids (`run_spaces.RUN_SPACES_KEY`, a key every contained
  agent is handed) wherever they are known; a process that cannot read a corpus takes the ids'
  names for it, so a hit outside the run is dropped there too;
- the role's answers travel as a record beside its trace - `consumers_lookup.json` in its run
  directory, which is the agent directory of a contained role, a path the host reads - and the
  gate replays them (`record=`): a term the role searched under the same space scope is answered
  from the record, a term it did not search (or that failed) is searched. In one process the gate
  searches nothing and the two records are the same; where the role had no workspace the gate's
  own inputs (the introduced names, the start repository) still decide its record, and its event
  says what the two named differently (`role_lookup`). A role without the workspace reads the
  introduced names from the host's index of the workspace (`names_index`, `role_names_index`),
  and the start repository and the run's surfaces the host
  derived (`grounding/handed_layout.py`: `handed_layout`, `role_handed_layout`), so on a members
  root it reads a design's write paths, and keeps its hits, as the gate does.

A record that is absent, unreadable or of another space scope is no record: the gate looks up
for itself. Nothing here raises for a record's sake.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from autonomous_agent.config import DEFAULT_EMITS_LOOKUP_DESIGN_MAX, DEFAULT_EMITS_LOOKUP_MAX
from autonomous_agent.contracts import Design
from autonomous_agent.grounding import handed_layout, names_index
from autonomous_agent.grounding.consumers import (
    _COMPONENT_IDS,
    LOOKUP_WIDTH,
    ConsumersReport,
    consumers_by_name,
    emitted_identifiers,
    introduced_identifiers,
    run_corpus,
    scoped_caller,
    spaces_cover,
)
from autonomous_agent.grounding.run_spaces import RUN_SPACES_KEY, run_space_ids
from autonomous_agent.nodes.scope import (
    multirepo_start_repository,
    start_design_surfaces,
    surface_of,
    workspace_design_surfaces,
)

#: The record's file name, in the run directory of the process that looked up, and its version.
LOOKUP_RECORD_FILE = "consumers_lookup.json"
RECORD_VERSION = 1
#: Where the host finds a contained role's record: `<run>/agents/<agent>/consumers_lookup.json`.
AGENTS_SUBDIR = "agents"
WHY_OTHER_SCOPE = "the role's lookup read another space scope"
WHY_DESIGN_CHANGED = "the design changed after the role's lookup"

#: `(space ids, unmatched corpus names, listing error)` for a corpus - the gate's resolver.
SpacesResolver = Callable[[Collection[str] | None], tuple[list[str], list[str], str | None]]


@dataclass(frozen=True)
class Lookup:
    """What one lookup read and found: the report, its inputs, and how it was paid."""

    report: ConsumersReport
    identifiers: list[tuple[str, str]]
    own: set[str]
    space_ids: list[str] = field(default_factory=list)
    unmatched: list[str] = field(default_factory=list)
    listing_error: str | None = None
    #: Whether the calls named the run's spaces (and the server did not refuse them).
    space_filtered: bool = False
    #: Whether this process could read the workspace (the introduced names, the start repository).
    workspace_read: bool = False
    #: Whether the introduced names were read from the host's names index instead - a
    #: process without the workspace that was handed one (`grounding/names_index.py`).
    names_index: bool = False
    #: Whether the start repository and the surfaces were the ones the host handed - a
    #: process without the workspace (`grounding/handed_layout.py`).
    handed_layout: bool = False
    lookup_s: float = 0.0
    #: Terms answered from the role's record, and calls made to the store.
    replayed: int = 0
    searched: int = 0
    #: `term -> component ids` of every answer that was not an error: what a record carries.
    answers: dict[str, list[str]] = field(default_factory=dict)
    #: Why a record that was handed in was not replayed (`""` when it was, or none was handed).
    not_replayed: str = ""


class _Answers:
    """The caller of one lookup: a term the record answers is not searched; every answer that is
    not an error is kept, as the component ids `consumers_by_name` reads from it."""

    def __init__(self, caller: Any, known: Mapping[str, Sequence[str]]) -> None:
        self._caller = caller
        self._known = known
        self._lock = threading.Lock()
        self.replayed = 0
        self.searched = 0
        self.answers: dict[str, list[str]] = {}

    def __call__(self, term: str) -> str:
        held = self._known.get(term)
        if held is not None:
            with self._lock:
                self.replayed += 1
                self.answers[term] = [str(c) for c in held]
            return "\n".join(str(c) for c in held)
        text = self._caller(term)
        text = text if isinstance(text, str) else str(text)
        with self._lock:
            self.searched += 1
            if not text.startswith("error:"):
                self.answers[term] = list(dict.fromkeys(_COMPONENT_IDS.findall(text)))
        return text


def _known_spaces(
    corpus: Collection[str] | None, caller: Any, resolved: Any
) -> tuple[list[str], list[str], str | None]:
    """The run's resolved ids, when the caller takes them (the default resolver: no listing)."""
    if not getattr(caller, "accepts_space_ids", False):
        return [], [], None
    unmatched = resolved.get("unmatched") if isinstance(resolved, Mapping) else None
    return run_space_ids(resolved), [str(n) for n in unmatched or []], None


def workspace_readable(workspace: str | None) -> bool:
    """Whether the workspace is one this process can read a design against: a repository, or a
    members root with its start repository. Never raises."""
    try:
        root = Path(workspace) if workspace else None
        if root is None or not root.is_dir():
            return False
        return (root / ".git").exists() or multirepo_start_repository(workspace) is not None
    except OSError:
        return False


def lookup(
    design: Design,
    ledger: Mapping[str, Any],
    caller: Any,
    *,
    cap: int | None = None,
    design_cap: int | None = None,
    estate_source: str | None = None,
    estate_names_file: str | None = None,
    scope_stash: Any = None,
    spaces: SpacesResolver | None = None,
    record: Mapping[str, Any] | None = None,
) -> Lookup:
    """The consumers-by-name lookup of `design` (module docstring) - the one both the design role
    and the design gate make. `spaces` resolves the space ids for a corpus (the gate's resolver
    reads the store's listing when the run resolved none); without it the run's resolved ids are
    used. `record` is an earlier lookup's record (`read_record`): its answers are replayed when
    they were read under the same space scope. A caller that fails is that identifier's error."""
    workspace = str(ledger.get("workspace") or "")
    resolved = ledger.get(RUN_SPACES_KEY)
    identifiers = emitted_identifiers(design)
    # A process without the workspace reads a design's write paths against the start
    # repository the host derived, and keeps its hits in the host's surfaces - the gate's reading.
    layout = handed_layout.handed(ledger)
    if layout is not None:
        own = set(start_design_surfaces(design, layout.start_repo, scope_stash))
    else:
        own = set(workspace_design_surfaces(design, workspace, scope_stash))
    # The host's surfaces where it knew any; else what this process can read.
    corpus = (
        set(layout.surfaces)
        if layout is not None and layout.surfaces
        else run_corpus(workspace, estate_source, estate_names_file)
    )
    if corpus is None:
        # A process that reads no workspace and no estate listing (a contained design role): the
        # run's resolved spaces are the corpus the host read.
        corpus = {surface_of(i) for i in run_space_ids(resolved)} - {""} or None
    started = time.monotonic()
    if spaces is not None:
        space_ids, unmatched, listing_error = spaces(corpus)
    else:
        space_ids, unmatched, listing_error = _known_spaces(corpus, caller, resolved)
    sent = list(space_ids) if spaces_cover(space_ids, own) else []
    scoped = scoped_caller(caller, sent)
    scope_sent = sorted(sent) if scoped is not caller else []
    known: Mapping[str, Sequence[str]] = {}
    not_replayed = ""
    if record is not None:
        held = record.get("answers")
        if record.get("space_ids") == scope_sent and isinstance(held, Mapping):
            known = held
        else:
            not_replayed = WHY_OTHER_SCOPE
    answering = _Answers(scoped, known)
    # A process without the workspace reads the introduced names from the host's index of
    # it, so it searches what the gate searches; without either nothing is set aside.
    readable = workspace_readable(workspace)
    tree = None if readable else names_index.tree_of(ledger)
    report = consumers_by_name(
        identifiers,
        answering,
        own_surfaces=own,
        cap=DEFAULT_EMITS_LOOKUP_MAX if cap is None else cap,
        corpus=corpus,
        design_cap=DEFAULT_EMITS_LOOKUP_DESIGN_MAX if design_cap is None else design_cap,
        introduced=introduced_identifiers(design, workspace, tree=tree),
        width=LOOKUP_WIDTH,
    )
    refused = bool(getattr(scoped, "refused", False))
    return Lookup(
        report=report,
        identifiers=identifiers,
        own=own,
        space_ids=list(space_ids),
        unmatched=list(unmatched),
        listing_error=listing_error,
        space_filtered=scoped is not caller and not refused,
        workspace_read=readable,
        names_index=tree is not None,
        handed_layout=layout is not None,
        lookup_s=round(time.monotonic() - started, 1),
        replayed=answering.replayed,
        searched=answering.searched,
        # A scope the server refused midway mixes filtered and unfiltered answers: none is kept.
        answers={} if refused else dict(answering.answers),
        not_replayed=not_replayed,
    )


def identifiers_digest(design: Design) -> str:
    """A digest of what a design emits, per story: two designs with the same digest are looked up
    for the same identifiers."""
    text = json.dumps(emitted_identifiers(design), sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def record_of(design: Design, found: Lookup) -> dict[str, Any]:
    """The record a lookup hands on: its answers, the space scope they were read under, the parts
    it named and the inputs a reader needs to tell two lookups apart."""
    report = found.report
    return {
        "version": RECORD_VERSION,
        "space_ids": sorted(found.space_ids) if found.space_filtered else [],
        "answers": {term: list(ids) for term, ids in sorted(found.answers.items())},
        "parts": sorted(report.consumers),
        "digest": identifiers_digest(design),
        "identifiers": len(found.identifiers),
        "looked_up": report.looked_up,
        "introduced": len(report.introduced),
        "truncated_design": len(report.truncated_design),
        "workspace_read": found.workspace_read,
        "names_index": found.names_index,
        "handed_layout": found.handed_layout,
    }


def write_record(ledger: Mapping[str, Any], design: Design, found: Lookup) -> bool:
    """Write the record into the run directory of this process, whole (a temporary file and a
    rename). `False` when it could not be written - the gate then looks up for itself."""
    try:
        directory = Path(str(ledger["run_dir"]))
        fd, temp = tempfile.mkstemp(dir=directory, prefix=f".{LOOKUP_RECORD_FILE}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(record_of(design, found), handle)
            os.replace(temp, directory / LOOKUP_RECORD_FILE)
        except BaseException:
            Path(temp).unlink(missing_ok=True)
            raise
        return True
    except Exception:  # noqa: BLE001 - a record that cannot be written is no record
        return False


def read_record(ledger: Mapping[str, Any]) -> dict[str, Any] | None:
    """The newest record of this run: the run directory's own (a role in this process) or one of
    its agents' (a contained role). `None` without a readable one of this version."""
    try:
        root = Path(str(ledger["run_dir"]))
        candidates = [
            root / LOOKUP_RECORD_FILE,
            *root.glob(f"{AGENTS_SUBDIR}/*/{LOOKUP_RECORD_FILE}"),
        ]
        found = sorted((p for p in candidates if p.is_file()), key=lambda p: p.stat().st_mtime)
    except Exception:  # noqa: BLE001 - a ledger or a directory this cannot read holds no record
        return None
    for path in reversed(found):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except OSError, ValueError:
            continue
        if (
            isinstance(data, dict)
            and data.get("version") == RECORD_VERSION
            and isinstance(data.get("answers"), dict)
        ):
            return data
    return None


def role_lookup(record: Mapping[str, Any] | None, design: Design, found: Lookup) -> dict[str, Any]:
    """What the gate's event says of the role's record: whether one was found, how many terms it
    answered and how many the gate searched, and - for the same emitted identifiers - whether the
    two lookups name the same parts (`role_only` / `gate_only` otherwise). Pure."""
    if record is None:
        return {"found": False}
    out: dict[str, Any] = {"found": True, "replayed": found.replayed, "searched": found.searched}
    if found.not_replayed:
        return {**out, "why": found.not_replayed}
    if record.get("digest") != identifiers_digest(design):
        return {**out, "agrees": None, "why": WHY_DESIGN_CHANGED}
    theirs = {str(p) for p in record.get("parts") or []}
    mine = set(found.report.consumers)
    out.update(
        agrees=theirs == mine, role_only=sorted(theirs - mine), gate_only=sorted(mine - theirs)
    )
    if record.get("workspace_read") is False and found.workspace_read:
        out["role_workspace_read"] = False
        # Whether the role read the introduced names from the host's index all the same.
        out["role_names_index"] = record.get("names_index") is True
        # And whether it read the host's start repository and surfaces.
        out["role_handed_layout"] = record.get("handed_layout") is True
    return out
