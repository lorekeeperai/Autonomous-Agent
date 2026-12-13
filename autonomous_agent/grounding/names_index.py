"""A names index of the workspace for a design role that cannot read it.

The consumers lookup sets aside the identifiers a design itself introduces
(`consumers.introduced_identifiers`): a name whose leaf no existing file of the story's
surfaces spells. That is read from the workspace, and a design role in a container or a hosted
session has none - without an index its lookup would search the introduced names too, the design
ceiling would cut others, and its one look at the finished design (`nodes/reach_reask.py`) would
ask about look-alike parts the gate's record does not name.

The design does not exist when the role is launched, so the host cannot answer the rule ahead;
it hands over what the rule reads instead: per surface of the workspace the **words** its files
hold (`[A-Za-z0-9_]{3,}`), scanned under the bounds of the gate's own scan, written once into the
design role's input directory (`input/workspace_names.json.gz`) - a file, not a ledger key, since
it is the size of the tree's vocabulary and only this one role reads it.

The answer is the gate's:

- a leaf made of word characters occurs in a file exactly when it is part of one of its words;
- a leaf with other characters (`return-window-ms`) can only occur where each of its pieces does:
  an inner piece as a whole word, the first as the end of one, the last as the start of one. A
  piece that is missing proves the leaf absent; when every piece is held the leaf is read as
  present (not introduced - it is searched, the careful side);
- a surface the gate's scan reads as unknown (no file, over the file bound, not there) is unknown
  here, and a module a single repository does not hold yet is empty on both sides.

No index (none written, over `NAMES_INDEX_MAX_BYTES`, unreadable) sets nothing aside.
Nothing here raises.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import time
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

from autonomous_agent.activity import log_audit_event
from autonomous_agent.agent_protocol import INPUT_DIR, KIND_ROLE
from autonomous_agent.grounding.consumers import (
    INTRODUCED_LEAF_MIN_CHARS,
    INTRODUCED_SCAN_MAX_BYTES,
    INTRODUCED_SCAN_MAX_FILES,
    INTRODUCED_SCAN_PRUNED,
)
from autonomous_agent.nodes.scope import multirepo_start_repository

#: The file, in the input directory of the one role that reads it, and its version.
NAMES_INDEX_FILE = "workspace_names.json.gz"
INDEX_VERSION = 1
#: The roles whose lookup reads the index: the one that looks at its finished design.
NAMES_ROLES: tuple[str, ...] = ("architect_design",)
#: The words' bytes an index may hold; a larger vocabulary is not written.
NAMES_INDEX_MAX_BYTES = 8_000_000
WHY_OVER_BOUND = "the workspace's words are over the index bound"
WHY_NO_WORKSPACE = "the workspace is not a repository nor a members root"
#: The host's one trace event per hand-over (`hand_over`): node, its two phases, and the
#: directory under the host's run directory where an index is kept by workspace state.
NAMES_INDEX_NODE = "names_index"
PHASE_WRITTEN = "written"
PHASE_SKIPPED = "skipped"
KEPT_SUBDIR = "names_index"
_STATE_CHARS = 16

_WORD = re.compile(rb"[A-Za-z0-9_]{%d,}" % INTRODUCED_LEAF_MIN_CHARS)
_PIECES = re.compile(r"[^A-Za-z0-9_]+")
_SCRATCH = "scratch"


def _words(directory: Path) -> list[str] | None:
    """The words of the files under `directory`, read as `consumers._leaves_found` reads them
    (same order, pruning and bounds); `None` past the file bound or without a file."""
    found: set[bytes] = set()
    files = 0
    for current, subdirs, names in os.walk(directory):
        subdirs[:] = sorted(
            d for d in subdirs if not d.startswith(".") and d not in INTRODUCED_SCAN_PRUNED
        )
        for name in sorted(names):
            files += 1
            if files > INTRODUCED_SCAN_MAX_FILES:
                return None
            target = Path(current) / name
            try:
                if target.stat().st_size > INTRODUCED_SCAN_MAX_BYTES:
                    continue
                found.update(_WORD.findall(target.read_bytes()))
            except OSError:
                continue
    return sorted(w.decode("ascii") for w in found) if files else None


def _entries(directory: Path) -> dict[str, str]:
    """`name -> "d" | "f"` of a directory's own entries; `{}` when it is none."""
    if not directory.is_dir():
        return {}
    return {p.name: ("d" if p.is_dir() else "f") for p in directory.iterdir()}


def build(workspace: str | None) -> dict[str, Any] | None:
    """The index of `workspace`: its layout as the rule reads it (a repository, or a members root
    with its start repository; the entries of the root, of `scratch/` and of the start repository)
    and the words of every directory a story's path can name as its surface. `None` for a
    workspace that is neither, that cannot be read, or whose words are over the bound."""
    try:
        root = Path(workspace) if workspace else None
        if root is None or not root.is_dir():
            return None
        mono = (root / ".git").exists()
        start = None if mono else multirepo_start_repository(workspace)
        if not mono and start is None:
            return None
        top = _entries(root)
        scratch = _entries(root / _SCRATCH)
        surfaces: dict[str, list[str] | None] = {}
        size = 0
        # `scratch/` is never a surface itself (its clones are), nor is the repository's store.
        keyed = [
            (n, root / n)
            for n, kind in sorted(top.items())
            if kind == "d" and n not in (".git", _SCRATCH)
        ]
        keyed += [
            (f"{_SCRATCH}/{n}", root / _SCRATCH / n)
            for n, kind in sorted(scratch.items())
            if kind == "d"
        ]
        for key, directory in keyed:
            words = _words(directory)
            surfaces[key] = words
            size += sum(len(w) + 1 for w in words or ())
            if size > NAMES_INDEX_MAX_BYTES:
                return None
        return {
            "version": INDEX_VERSION,
            "mono": mono,
            "start": start,
            "top": top,
            "scratch": sorted(n for n, kind in scratch.items() if kind == "d"),
            "start_top": sorted(_entries(root / start)) if start else [],
            "surfaces": surfaces,
        }
    except OSError:
        return None


def write_for(agent_dir: Path, spec: Any, ledger: Mapping[str, Any]) -> dict[str, Any] | None:
    """The host's hand-over, where it writes an agent's input: the index of the run's workspace
    into the input directory of a design role that reads it (`NAMES_ROLES`). `None` for any other
    agent (nothing is written or created); else what was done - `written`, and `surfaces`,
    `names`, `bytes` or the reason `why`. Never raises: without an index nothing is set aside."""
    try:
        if (
            getattr(spec, "kind", None) != KIND_ROLE
            or getattr(spec, "role", None) not in NAMES_ROLES
        ):
            return None
        workspace = str(ledger.get("workspace") or "")
        index = build(workspace)
        if index is None:
            root = Path(workspace) if workspace else None
            known = (
                root is not None
                and root.is_dir()
                and ((root / ".git").exists() or multirepo_start_repository(workspace) is not None)
            )
            return {"written": False, "why": WHY_OVER_BOUND if known else WHY_NO_WORKSPACE}
        directory = Path(agent_dir) / INPUT_DIR
        directory.mkdir(parents=True, exist_ok=True)
        data = gzip.compress(json.dumps(index, separators=(",", ":")).encode("utf-8"), mtime=0)
        temp = directory / f".{NAMES_INDEX_FILE}.tmp"
        temp.write_bytes(data)
        os.replace(temp, directory / NAMES_INDEX_FILE)
        held = [w for w in index["surfaces"].values() if w is not None]
        return {
            "written": True,
            "surfaces": len(held),
            "names": sum(len(w) for w in held),
            "bytes": len(data),
        }
    except Exception as exc:  # noqa: BLE001 - an index that cannot be written is no index
        return {"written": False, "why": f"{type(exc).__name__}: {exc}"[:200]}


def read(ledger: Mapping[str, Any]) -> dict[str, Any] | None:
    """The index the host wrote into this process's input directory, or `None` (none there, not
    readable, another version). Never raises."""
    try:
        path = Path(str(ledger["run_dir"])) / INPUT_DIR / NAMES_INDEX_FILE
        if not path.is_file():
            return None
        data = json.loads(gzip.decompress(path.read_bytes()).decode("utf-8"))
    except Exception:  # noqa: BLE001 - a file this cannot read is no index
        return None
    if (
        isinstance(data, dict)
        and data.get("version") == INDEX_VERSION
        and isinstance(data.get("surfaces"), dict)
        and isinstance(data.get("top"), dict)
    ):
        return data
    return None


def tree_of(ledger: Mapping[str, Any]) -> IndexedTree | None:
    """The index of this process as the tree `consumers.introduced_identifiers` reads."""
    index = read(ledger)
    return IndexedTree(index) if index is not None else None


class IndexedTree:
    """The workspace as the introduced-names rule reads it, answered from an index: `dirs` is
    `consumers._surface_dirs` and `found` is `consumers._leaves_found`, on the recorded layout
    and words."""

    def __init__(self, index: Mapping[str, Any]) -> None:
        self._mono = bool(index.get("mono"))
        start = index.get("start")
        self._start = str(start) if start else None
        self._top = {str(k): str(v) for k, v in (index.get("top") or {}).items()}
        self._scratch = {str(n) for n in index.get("scratch") or []}
        self._start_top = {str(n) for n in index.get("start_top") or []}
        self._surfaces: Mapping[str, Any] = index.get("surfaces") or {}
        self._blobs: dict[str, str] = {}

    def dirs(self, paths: Sequence[str]) -> list[str] | None:
        """The surfaces `paths` lie in, as index keys, or `None` when one cannot be read."""
        out: list[str] = []
        for path in paths:
            segments = [s for s in (path or "").strip().split("/") if s and s != "."]
            if not segments:
                return None
            head = segments[0]
            if head == _SCRATCH:
                if len(segments) < 2 or segments[1] not in self._scratch:
                    return None
                key = f"{_SCRATCH}/{segments[1]}"
            elif self._top.get(head) == "d":
                key = head
            elif head in self._top:
                return None
            elif self._mono:
                continue  # a module the repository does not hold yet: no file to read
            elif self._start is not None and head in self._start_top:
                key = self._start
            else:
                return None
            if key not in self._surfaces:
                return None  # a directory the index did not scan is unknown
            if key not in out:
                out.append(key)
        return out

    def found(self, key: str, leaves: Collection[str]) -> set[str] | None:
        """The `leaves` a file of the surface may spell, or `None` for a surface the scan could
        not read (no file, over the file bound)."""
        words = self._surfaces.get(key)
        if not isinstance(words, list):
            return None
        blob = self._blobs.get(key)
        if blob is None:
            blob = self._blobs[key] = "\n" + "\n".join(str(w) for w in words) + "\n"
        return {leaf for leaf in leaves if _may_hold(blob, leaf)}


def _may_hold(blob: str, leaf: str) -> bool:
    """Whether a file whose words are `blob` (one per line, a line break at both ends) can spell
    `leaf`: `False` only when it cannot (module docstring)."""
    pieces = _PIECES.split(leaf)
    if len(pieces) == 1:
        return leaf in blob
    last = len(pieces) - 1
    for at, piece in enumerate(pieces):
        if len(piece) < INTRODUCED_LEAF_MIN_CHARS:
            continue  # empty at an edge, or shorter than any word the index holds: not provable
        if at == 0:
            held = f"{piece}\n" in blob
        elif at == last:
            held = f"\n{piece}" in blob
        else:
            held = f"\n{piece}\n" in blob
        if not held:
            return False
    return True


# -- the hand-over is recorded, and reused for an unchanged workspace -----


def workspace_state(workspace: str | None) -> str | None:
    """What identifies the workspace as `build` reads it: a hash of the index version and
    bounds, of the entries of the root, of `scratch/` and of the start repository (name and
    kind), and of every file the scan would open (path, size, modification time in ns) - the
    scan's own walk and pruning, a `stat` per file and no read. An edit that keeps a file's size moves its time; a state
    is compared inside one run directory only, never across runs. `None` when the workspace is
    not a directory or cannot be walked. Never raises."""
    try:
        root = Path(workspace) if workspace else None
        if root is None or not root.is_dir():
            return None
        digest = hashlib.sha256()
        digest.update(
            f"{INDEX_VERSION}|{NAMES_INDEX_MAX_BYTES}|{INTRODUCED_SCAN_MAX_FILES}|"
            f"{INTRODUCED_SCAN_MAX_BYTES}|{INTRODUCED_LEAF_MIN_CHARS}|"
            f"{sorted(INTRODUCED_SCAN_PRUNED)}\n".encode()
        )
        mono = (root / ".git").exists()
        start = None if mono else multirepo_start_repository(workspace)
        listed = [root, root / _SCRATCH] + ([root / start] if start else [])
        for directory in listed:
            digest.update(f"{directory.name}:{sorted(_entries(directory).items())}\n".encode())
        for current, subdirs, names in os.walk(root):
            subdirs[:] = sorted(
                d for d in subdirs if not d.startswith(".") and d not in INTRODUCED_SCAN_PRUNED
            )
            for name in sorted(names):
                target = os.path.join(current, name)
                try:
                    found = os.stat(target)
                    stamp = f"{found.st_size}|{found.st_mtime_ns}"
                except OSError:
                    stamp = "unreadable"
                digest.update(f"{os.path.relpath(target, root)}|{stamp}\n".encode())
        return digest.hexdigest()[:_STATE_CHARS]
    except Exception:  # noqa: BLE001 - a workspace this cannot walk has no state: build it
        return None


def _kept_facts(data: bytes) -> dict[str, Any] | None:
    """The facts `write_for` reports, of a kept index's bytes; `None` when they are no index."""
    try:
        index = json.loads(gzip.decompress(data).decode("utf-8"))
        if not isinstance(index, dict) or index.get("version") != INDEX_VERSION:
            return None
        held = [w for w in index["surfaces"].values() if w is not None]
        return {
            "written": True,
            "surfaces": len(held),
            "names": sum(len(w) for w in held),
            "bytes": len(data),
        }
    except Exception:  # noqa: BLE001 - a kept file this cannot read is built again
        return None


def _place(directory: Path, name: str, data: bytes) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    temp = directory / f".{name}.{os.getpid()}.tmp"
    temp.write_bytes(data)
    os.replace(temp, directory / name)


def hand_over(
    agent_dir: Path, spec: Any, ledger: Any, *, run_dir: Path | str | None = None
) -> dict[str, Any] | None:
    """`write_for`, recorded and reused: what both dispatchers call where they write an
    agent's input. `None` - nothing written, no event - for an agent that reads no index. Else
    the one `names_index` event it wrote to the host's trace:

    - `written`: `bytes`, `surfaces`, `words`, `build_s` (this hand-over's seconds, the state
      included), `state` and `reused` - `True` when the index was copied from the one an earlier
      launch of this run built for the same workspace state
      (`<run_dir>/names_index/<state>.json.gz`; `workspace_state`), so a stage tried again does
      not scan the tree twice. Kept per run directory only: no other run reads it.
    - `skipped`: the `reason` (over the bound, no workspace, an error).

    The index a role reads is `write_for`'s either way - a kept copy is its bytes for the same
    state, and one this cannot read is built again. Never raises."""
    try:
        if (
            getattr(spec, "kind", None) != KIND_ROLE
            or getattr(spec, "role", None) not in NAMES_ROLES
        ):
            return None
        started = time.monotonic()
        event: dict[str, Any] = {"node": NAMES_INDEX_NODE, "role": str(spec.role)}
        facts: dict[str, Any] | None = None
        reused = False
        kept: Path | None = None
        state: str | None = None
        try:
            state = workspace_state(str(ledger.get("workspace") or ""))
            if run_dir and state:
                kept = Path(str(run_dir)) / KEPT_SUBDIR / f"{state}.json.gz"
            if kept is not None and kept.is_file():
                data = kept.read_bytes()
                facts = _kept_facts(data)
                if facts is not None:
                    _place(Path(agent_dir) / INPUT_DIR, NAMES_INDEX_FILE, data)
                    reused = True
        except Exception:  # noqa: BLE001 - no reuse: the index is built
            facts = None
        if facts is None:
            facts = write_for(agent_dir, spec, ledger) or {"written": False, "why": "not a role"}
            if facts.get("written") and kept is not None:
                try:
                    built = (Path(agent_dir) / INPUT_DIR / NAMES_INDEX_FILE).read_bytes()
                    _place(kept.parent, kept.name, built)
                except OSError:
                    pass  # not kept: the next launch builds it
        if facts.get("written"):
            event.update(
                phase=PHASE_WRITTEN,
                bytes=facts.get("bytes"),
                surfaces=facts.get("surfaces"),
                words=facts.get("names"),
                build_s=round(time.monotonic() - started, 3),
                reused=reused,
                state=state,
            )
        else:
            event.update(phase=PHASE_SKIPPED, reason=str(facts.get("why") or "not written"))
        log_audit_event(ledger, event)
        return event
    except Exception:  # noqa: BLE001 - a record on the path of a launch
        return None
