"""An invocation's state on the shared file system.

`invocations/<invocation_id>/state.json` is what the `status` action reads, from **any** orchestrator
session - the one that started the flow, a fresh microVM under the same session id, or another
session altogether - so the file, not the process, is the record. `InvocationState` is its one writer:
`start` writes `accepted`; `transition` moves it along the only edges a flow has (`accepted ->
preflight -> running -> completed | failed | cancelled`, plus `preflight -> failed` for a refused
preflight; anything else is a `ValueError` and writes nothing); `record_launch` mirrors a
`launches.jsonl` row (the live sessions kept by id, the finished ones counted); `record_arm`,
`record_settings_sources` and `record_observability` fill the cells `status` echoes. Every write is
atomic (`state.json.tmp` then `os.replace`, so a reader never sees half a document) and stamps
`updated_at`; `history` keeps every state with the clock reading it was entered at.

Standard library only; nothing here touches AWS. A `threading.Lock` serialises the read-modify-write
cycle, because the orchestrator writes from its handler thread, its worker thread and the trace sink
that mirrors the dispatcher's rows.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from extensions.agentcore import efs
from extensions.agentcore.constants import (
    ACTION_ABX,
    ACTION_RUN,
    STATE_ACCEPTED,
    STATE_CANCELLED,
    STATE_COMPLETED,
    STATE_FAILED,
    STATE_FILE,
    STATE_PREFLIGHT,
    STATE_RUNNING,
    STATES,
)

#: The two kinds of flow `start` admits (`run` the pipeline, `abx` the benchmark).
KINDS: tuple[str, ...] = (ACTION_RUN, ACTION_ABX)
#: The legal edges, from -> the states reachable in one step. Terminal states have none.
EDGES: dict[str, frozenset[str]] = {
    STATE_ACCEPTED: frozenset({STATE_PREFLIGHT}),
    STATE_PREFLIGHT: frozenset({STATE_RUNNING, STATE_FAILED}),
    STATE_RUNNING: frozenset({STATE_COMPLETED, STATE_FAILED, STATE_CANCELLED}),
    STATE_COMPLETED: frozenset(),
    STATE_FAILED: frozenset(),
    STATE_CANCELLED: frozenset(),
}
#: A `launches.jsonl` row's statuses: the one that opens a session and the ones that close it
#: (`nodes/contained.PHASE_*`, spelled here so the module stays standard-library only).
LAUNCH_LIVE = "launched"
LAUNCH_TERMINAL: frozenset[str] = frozenset({"exited", "killed", "timeout", "swept"})

Clock = Callable[[], float]
Listener = Callable[[dict[str, Any]], None]


class InvocationState:
    """`invocations/<invocation_id>/state.json` under `root`; see the module docstring.

    `clock` stamps `started_at`/`updated_at`/`history[].at`; `on_write` is called with the document
    after `start` and every `transition` (the orchestrator's memory recorder hangs here), never on the
    record_* writes, so one memory event is one stage transition.
    """

    def __init__(
        self,
        invocation_id: str,
        root: str | Path = efs.EFS_ROOT,
        clock: Clock | None = None,
        *,
        on_write: Listener | None = None,
    ) -> None:
        self.invocation_id = invocation_id
        self.root = Path(root)
        self.directory = efs.invocation_dir(invocation_id, self.root)
        self.path = self.directory / STATE_FILE
        self.clock: Clock = clock if clock is not None else time.time
        self.on_write = on_write
        self._lock = threading.Lock()

    # -- reading -----------------------------------------------------------------------------------

    def read(self) -> dict[str, Any] | None:
        """The document, or `None` when the file is absent or not a JSON object."""
        return _read_document(self.path)

    @staticmethod
    def list_all(root: str | Path = efs.EFS_ROOT) -> list[dict[str, Any]]:
        """Every readable `state.json` under `<root>/invocations/`, oldest `started_at` first (then by
        id); an entry without one, or one that is not a JSON object, is left out."""
        base = Path(root) / efs.INVOCATIONS_DIR
        if not base.is_dir():
            return []
        documents: list[dict[str, Any]] = []
        for entry in base.iterdir():
            document = _read_document(entry / STATE_FILE)
            if document is not None:
                documents.append(document)
        documents.sort(
            key=lambda d: (float(d.get("started_at") or 0.0), str(d.get("invocation_id")))
        )
        return documents

    # -- writing -----------------------------------------------------------------------------------

    def start(self, kind: str, request: Mapping[str, Any]) -> dict[str, Any]:
        """Write `accepted` with `started_at`; refuses a kind outside `KINDS` and a second start."""
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {', '.join(KINDS)}, got {kind!r}")
        with self._lock:
            if self.path.exists():
                raise ValueError(f"{self.path} exists: invocation {self.invocation_id} was started")
            now = self.clock()
            document: dict[str, Any] = {
                "invocation_id": self.invocation_id,
                "kind": kind,
                "state": STATE_ACCEPTED,
                "stage": None,
                "run_id": None,
                "started_at": now,
                "updated_at": now,
                "finished_at": None,
                "halt_reason": None,
                "detail": None,
                "report_path": None,
                "request": dict(request),
                "arms": {},
                "launches": _empty_launches(),
                "settings_sources": {},
                "settings_layers": {},
                "log_groups": [],
                "span_count": 0,
                "memory": None,
                "history": [{"state": STATE_ACCEPTED, "at": now}],
            }
            self._write(document, at=now)
        self._notify(document)
        return document

    def transition(
        self,
        state: str,
        *,
        stage: str | None = None,
        run_id: str | None = None,
        halt_reason: str | None = None,
        report_path: str | None = None,
        detail: str | None = None,
        harness_exit_code: int | None = None,
    ) -> dict[str, Any]:
        """Move to `state` along a legal edge; `ValueError` names the edge otherwise and writes nothing.

        `harness_exit_code` is an `abx` flow's harness exit code, once, at the
        top level of the document - set when given, like the others.

        `stage`, `run_id`, `halt_reason`, `report_path` and `detail` are set when given and kept
        otherwise, so a `running` transition may carry the stage alone and the terminal one the report.
        A terminal state also stamps `finished_at`.
        """
        if state not in STATES:
            raise ValueError(f"{state!r} is not a state; the states are {', '.join(STATES)}")
        with self._lock:
            document = self._current()
            current = str(document["state"])
            if state not in EDGES.get(current, frozenset()):
                raise ValueError(
                    f"invocation {self.invocation_id}: no edge {current} -> {state}; from {current} "
                    f"the next state is one of {', '.join(sorted(EDGES.get(current, ()))) or 'none'}"
                )
            now = self.clock()
            document["state"] = state
            if stage is not None:
                document["stage"] = stage
            if run_id is not None:
                document["run_id"] = run_id
            if halt_reason is not None:
                document["halt_reason"] = halt_reason
            if report_path is not None:
                document["report_path"] = report_path
            if detail is not None:
                document["detail"] = detail
            if harness_exit_code is not None:
                document["harness_exit_code"] = int(harness_exit_code)
            if not EDGES[state]:
                document["finished_at"] = now
            document.setdefault("history", []).append({"state": state, "at": now})
            self._write(document, at=now)
        self._notify(document)
        return document

    def set_stage(self, stage: str) -> dict[str, Any]:
        """Record the node the pipeline is in without a state change (`running` stays `running`)."""
        with self._lock:
            document = self._current()
            document["stage"] = stage
            self._write(document)
        return document

    def record_launch(self, row: Mapping[str, Any]) -> dict[str, Any]:
        """Mirror one `launches.jsonl` row: a `launched` row joins `launches.live` under its session id
        (`session_id`, else `name`); a terminal row leaves it and counts under `finished` and
        `by_status`; `total` counts every session ever launched."""
        with self._lock:
            document = self._current()
            launches = document.get("launches") or _empty_launches()
            session_id = str(row.get("session_id") or row.get("name") or "")
            status = str(row.get("status") or "")
            live: list[dict[str, Any]] = [
                r for r in launches.get("live", []) if str(r.get("session_id")) != session_id
            ]
            if status == LAUNCH_LIVE:
                live.append({**dict(row), "session_id": session_id})
                launches["total"] = int(launches.get("total", 0)) + 1
            elif status in LAUNCH_TERMINAL:
                launches["finished"] = int(launches.get("finished", 0)) + 1
                by_status = dict(launches.get("by_status") or {})
                by_status[status] = int(by_status.get(status, 0)) + 1
                launches["by_status"] = by_status
            launches["live"] = live
            document["launches"] = launches
            self._write(document)
        return document

    def record_arm(self, arm: str, **cells: Any) -> dict[str, Any]:
        """Set the given cells of `arms[arm]` (`state`, `trial`, `usage`, `cost_usd`, ...), keeping the
        others."""
        with self._lock:
            document = self._current()
            arms = dict(document.get("arms") or {})
            current = dict(arms.get(arm) or {})
            current.update(cells)
            arms[arm] = current
            document["arms"] = arms
            self._write(document)
        return document

    def record_settings_sources(
        self, sources: Mapping[str, str], layers: Mapping[str, str | None] | None = None
    ) -> dict[str, Any]:
        """`settings_sources` (`key -> image|config|overrides|overrides.env|orchestrator`) and, when given, the
        `settings_layers` (the files each layer was read from)."""
        with self._lock:
            document = self._current()
            document["settings_sources"] = dict(sources)
            if layers is not None:
                document["settings_layers"] = dict(layers)
            self._write(document)
        return document

    def record_env_applied(self, keys: list[str]) -> dict[str, Any]:
        """`env_applied`: the names of the invocation's `env` overrides the
        orchestrator wrote into the environment its harness or pipeline reads - `[]` when it carried
        none.
        """
        with self._lock:
            document = self._current()
            document["env_applied"] = list(keys)
            self._write(document)
        return document

    def record_closing(self, lines: list[str]) -> dict[str, Any]:
        """`closing`: the lines a client prints when the flow ends - the run's summary and the
        documents arm X produced."""
        with self._lock:
            document = self._current()
            document["closing"] = [str(line) for line in lines]
            self._write(document)
        return document

    def record_observability(self, log_groups: list[str], span_count: int) -> dict[str, Any]:
        with self._lock:
            document = self._current()
            document["log_groups"] = list(log_groups)
            document["span_count"] = int(span_count)
            self._write(document)
        return document

    def record_memory(self, record: Mapping[str, Any] | None) -> dict[str, Any]:
        """The memory scope this invocation writes its stage events under (`None` without memory)."""
        with self._lock:
            document = self._current()
            document["memory"] = dict(record) if record is not None else None
            self._write(document)
        return document

    # -- internals ---------------------------------------------------------------------------------

    def _current(self) -> dict[str, Any]:
        document = self.read()
        if document is None:
            raise ValueError(
                f"invocation {self.invocation_id} has no {STATE_FILE} under {self.directory}: "
                "start() it first"
            )
        return document

    def _write(self, document: dict[str, Any], *, at: float | None = None) -> None:
        """Stamp `updated_at` (`at`, else one clock reading) and write atomically."""
        document["updated_at"] = self.clock() if at is None else at
        self.directory.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(STATE_FILE + ".tmp")
        tmp.write_text(json.dumps(document, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.path)

    def _notify(self, document: dict[str, Any]) -> None:
        if self.on_write is None:
            return
        try:
            self.on_write(dict(document))
        except Exception:  # noqa: BLE001, S110 - a listener's failure must not fail the write
            pass


def _empty_launches() -> dict[str, Any]:
    return {"live": [], "finished": 0, "total": 0, "by_status": {}}


def _read_document(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return None
    return dict(data) if isinstance(data, Mapping) else None


__all__ = ["EDGES", "KINDS", "LAUNCH_LIVE", "LAUNCH_TERMINAL", "InvocationState"]
