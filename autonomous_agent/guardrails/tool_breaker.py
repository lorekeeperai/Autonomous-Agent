"""A tool that keeps failing the same way is withdrawn for the run.

A run-wide record counts the failed results of each tool under the limit by a normalised error
signature - the first line of the error, digits and ids masked. When one signature reaches the
limit the tool is withdrawn: every later call of it in the run, by any agent, is answered before
the tool runs with one line naming the error and what to use instead, and an agent that starts
later reads the withdrawn tools in its first message. A success resets nothing.

What the record holds is readable per tool (`recorded`), and a dispatch of researchers writes it
into each researcher's prompt when its job starts (`recorded_lines`): a withdrawn tool, or a tool
that has failed below the limit, so that researchers started together do not each fail it once.

Only the tools named in `[guardrails] breaker_tools` are under the limit, and a store read tool
is never one of them whatever the key says, so no agent loses a way to reach the store.

The record is one JSON page in the run's shared directory (`ledger["shared"]`), because that is
the one directory every session of a run reads and writes at call time: the roles of the host
process have it beside the run directory, a contained session has it mounted, a hosted session is
given its path on the shared file system. The run directory is not such a place - each contained
or hosted session has its own. The page is read before a call and rewritten through an atomic
replace after a failure, under a lock file beside it that a listing of the shared directory hides.

Each session also keeps the record in its own run directory. What a session reads is the merge of
the two - the higher count of each signature, every withdrawal of either - and what it writes is
that merge, to both. So a count never goes down and a withdrawal is never lost, whatever a slower
writer puts on the page later. A session that cannot reach the shared page - no shared directory
named, a private one, a missing or unwritable one - goes on with its own file and writes one trace
event, `{"node": "tool", "phase": "breaker_unshared", "role", "why"}`.

A file that is missing or unreadable is an empty record. Nothing here raises, and an unreadable
record never refuses a call.
"""

from __future__ import annotations

import fcntl
import json
import re
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

from strands.hooks import (
    AfterToolCallEvent,
    BeforeInvocationEvent,
    BeforeToolCallEvent,
    HookProvider,
    HookRegistry,
)

from autonomous_agent import project_config
from autonomous_agent.activity import (
    TRACE_NODE_TOOL,
    _error_text,
    _is_error_result,
    _is_lorekeeper_call,
    log_audit_event,
)
from autonomous_agent.build_commands import effective_document
from autonomous_agent.config import Settings
from autonomous_agent.ledger import RunLedger
from autonomous_agent.shared_workspace import write_text_atomic

#: The record's file - the page in the shared directory and the session's copy in its run
#: directory - and the file the writers of a session's copy lock.
RECORD_FILE = "tool_breaker.json"
LOCK_FILE = "tool_breaker.lock"
#: The file the writers of the shared page lock: named as the shared workspace names its
#: temporary files, so `shared_list` does not show it.
SHARED_LOCK_FILE = ".tool_breaker.lock.tmp"
#: `ledger["shared_scope"]` of a session whose shared directory is its own, not the run's.
SCOPE_PRIVATE = "private"
#: The trace phase of the one event a withdrawal writes: `{"node": "tool", "phase": "withdrawn",
#: "role", "tool", "failures", "signature"}`. Not `attempt` or `result`, so no counter moves.
PHASE_WITHDRAWN = "withdrawn"
#: The trace phase of the one event a session writes when it cannot reach the shared page:
#: `{"node": "tool", "phase": "breaker_unshared", "role", "why"}`.
PHASE_UNSHARED = "breaker_unshared"
#: The longest signature and the longest error quoted in an answer.
SIGNATURE_CHARS = 200
#: How long a writer waits for the lock before it writes without it.
LOCK_WAIT_S = 2.0
#: Signatures kept per tool: a tool that fails a new way every time must not grow the file.
MAX_SIGNATURES = 50

#: `[guardrails] breaker_tools` of the project file: what an overlay without the key keeps.
DEFAULT_BREAKER_TOOLS: tuple[str, ...] = tuple(project_config.default("guardrails.breaker_tools"))

_IDS = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
    r"|\b(?=[0-9a-fA-F]*\d)[0-9a-fA-F]{8,}\b"
)
_DIGITS = re.compile(r"\d+")
_SPACES = re.compile(r"\s+")


def breaker_tools(document: Mapping[str, Any] | None = None) -> tuple[str, ...]:
    """The tools under the limit: `[guardrails] breaker_tools` of the effective configuration
    without any store read tool. Never raises; an unreadable key is no tool."""
    try:
        table = effective_document(document).get("guardrails") or {}
        names = table.get("breaker_tools", DEFAULT_BREAKER_TOOLS)
        return tuple(
            name
            for name in dict.fromkeys(names)
            if isinstance(name, str) and name and not _is_lorekeeper_call(name)
        )
    except Exception:  # noqa: BLE001 - a hook's configuration never costs a run
        return ()


def _first_line(text: Any) -> str:
    if not isinstance(text, str):
        return ""
    for line in text.splitlines():
        if line.strip():
            return _SPACES.sub(" ", line.strip())
    return ""


def signature_of(error: Any) -> str:
    """The signature two failures of one kind share: the first line of the error with ids and
    digits masked, bounded. `""` for an error without text. Never raises."""
    try:
        line = _first_line(error)
        return _DIGITS.sub("#", _IDS.sub("#", line))[:SIGNATURE_CHARS]
    except Exception:  # noqa: BLE001 - see the module docstring
        return ""


def _empty() -> dict[str, dict[str, Any]]:
    return {"failures": {}, "withdrawn": {}}


def _clean(document: Any) -> dict[str, dict[str, Any]]:
    """`document` as a record, every part of an unexpected shape dropped."""
    state = _empty()
    if not isinstance(document, dict):
        return state
    failures = document.get("failures")
    if isinstance(failures, dict):
        for tool, counts in failures.items():
            if isinstance(tool, str) and isinstance(counts, dict):
                state["failures"][tool] = {
                    str(signature): count
                    for signature, count in counts.items()
                    if isinstance(count, int) and not isinstance(count, bool)
                }
    withdrawn = document.get("withdrawn")
    if isinstance(withdrawn, dict):
        for tool, entry in withdrawn.items():
            if isinstance(tool, str) and isinstance(entry, dict):
                state["withdrawn"][tool] = dict(entry)
    return state


def merge(one: Any, other: Any) -> dict[str, dict[str, Any]]:
    """The record that holds everything `one` and `other` hold: the higher count of each
    signature and every withdrawal - of a tool both withdrew, the entry with more failures.
    Never raises; a part of an unexpected shape counts as empty."""
    merged = _clean(one)
    late = _clean(other)
    for tool, counts in late["failures"].items():
        mine = merged["failures"].setdefault(tool, {})
        for signature, count in counts.items():
            mine[signature] = max(count, mine.get(signature, 0))
    for tool, entry in late["withdrawn"].items():
        held = merged["withdrawn"].get(tool)
        if held is None or _failures(entry) > _failures(held):
            merged["withdrawn"][tool] = entry
    return merged


def _failures(entry: Mapping[str, Any]) -> int:
    count = entry.get("failures")
    return count if isinstance(count, int) and not isinstance(count, bool) else 0


def _shared_page(ledger: RunLedger | None) -> tuple[Path | None, str]:
    """`(page, why)`: the record's page in the run's shared directory, or `None` and why this
    session has none. A ledger without a run directory has neither."""
    if ledger is None or not ledger.get("run_dir"):
        return None, ""
    root = ledger.get("shared")
    if not root:
        return None, "the ledger names no shared directory"
    if ledger.get("shared_scope") == SCOPE_PRIVATE:
        return None, f"the shared directory {root} is this session's own, not the run's"
    if not Path(root).is_dir():
        return None, f"the shared directory {root} is missing or not a directory"
    return Path(root) / RECORD_FILE, ""


class ToolBreakerRecord:
    """The run's record of tool failures as one session sees it: the page in the run's shared
    directory merged with the session's own copy - the file in its run directory when the ledger
    names one, else this object's state. No method raises."""

    def __init__(self, ledger: RunLedger | None = None) -> None:
        run_dir = None
        with suppress(Exception):
            run_dir = ledger.get("run_dir") if ledger is not None else None
        self.path: Path | None = Path(run_dir) / RECORD_FILE if run_dir else None
        self.shared_path: Path | None = None
        self._why = ""
        try:
            self.shared_path, self._why = _shared_page(ledger)
        except Exception as exc:  # noqa: BLE001 - see the class docstring
            self._why = f"the shared directory cannot be resolved: {exc}"
        self._reported = False
        self._state = _empty()
        self._mutex = threading.Lock()

    def unshared(self) -> str:
        """Why this session's record is not the run's - once; `""` when it is, when there is no
        run, and on every later call."""
        if not self._why or self._reported:
            return ""
        self._reported = True
        return self._why

    def _unreachable(self, exc: BaseException) -> None:
        if not self._why:
            self._why = f"the shared record {self.shared_path} cannot be reached: {exc}"

    def _read_own(self) -> dict[str, dict[str, Any]]:
        if self.path is None:
            return self._state
        try:
            return _clean(json.loads(self.path.read_text(encoding="utf-8")))
        except Exception:  # noqa: BLE001 - a missing or corrupt file is an empty record
            return _empty()

    def _read_shared(self) -> dict[str, dict[str, Any]]:
        if self.shared_path is None:
            return _empty()
        try:
            text = self.shared_path.read_text(encoding="utf-8")
        except FileNotFoundError as exc:
            # No page yet is an empty record; no directory to hold one is an unreachable record.
            if not self.shared_path.parent.is_dir():
                self._unreachable(exc)
            return _empty()
        except Exception as exc:  # noqa: BLE001 - see the class docstring
            self._unreachable(exc)
            return _empty()
        try:
            return _clean(json.loads(text))
        except Exception:  # noqa: BLE001 - a corrupt page is an empty record
            return _empty()

    def _read(self) -> dict[str, dict[str, Any]]:
        return merge(self._read_own(), self._read_shared())

    def _write(self, state: dict[str, dict[str, Any]]) -> None:
        """`state` to the session's copy and to the shared page. Raises only when the session's
        copy could not be written and no shared page was."""
        text = json.dumps(state, indent=1, sort_keys=True)
        shared_written = False
        if self.shared_path is not None:
            try:
                if not self.shared_path.parent.is_dir():
                    raise FileNotFoundError(f"{self.shared_path.parent} is not a directory")
                write_text_atomic(self.shared_path, text)
                shared_written = True
            except Exception as exc:  # noqa: BLE001 - the session's copy still holds the count
                self._unreachable(exc)
        if self.path is None:
            self._state = state
            return
        try:
            write_text_atomic(self.path, text)
        except Exception:
            if not shared_written:
                raise

    @contextmanager
    def _locked(self) -> Iterator[None]:
        """The writers' lock: this process's mutex and an advisory lock on a file beside the
        shared page, else beside the session's copy. A lock that cannot be taken in
        `LOCK_WAIT_S` is gone without: the replace stays atomic."""
        with self._mutex:
            handle = None
            lock: Path | None = None
            if self.shared_path is not None and self.shared_path.parent.is_dir():
                lock = self.shared_path.with_name(SHARED_LOCK_FILE)
            elif self.path is not None:
                lock = self.path.with_name(LOCK_FILE)
            if lock is not None:
                with suppress(Exception):
                    lock.parent.mkdir(parents=True, exist_ok=True)
                    handle = lock.open("a", encoding="utf-8")
                    deadline = time.monotonic() + LOCK_WAIT_S
                    while True:
                        try:
                            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                            break
                        except OSError:
                            if time.monotonic() >= deadline:
                                break
                            time.sleep(0.02)
            try:
                yield
            finally:
                if handle is not None:
                    with suppress(Exception):
                        handle.close()

    def state(self) -> dict[str, dict[str, Any]]:
        """`{"failures": {tool: {signature: count}}, "withdrawn": {tool: entry}}`: the merged
        record as it is now, read without writing anything."""
        try:
            return self._read()
        except Exception:  # noqa: BLE001 - see the class docstring
            return _empty()

    def withdrawn(self) -> dict[str, dict[str, Any]]:
        """`{tool: {"signature", "failures", "error"}}` of every withdrawn tool. A withdrawal
        read from the shared page is kept in the session's copy, so the session honours it
        whatever the page says later."""
        try:
            own = self._read_own()
            state = merge(own, self._read_shared())
            if set(state["withdrawn"]) - set(own["withdrawn"]):
                with suppress(Exception), self._locked():
                    kept = merge(self._read_own(), state)
                    if self.path is None:
                        self._state = kept
                    else:
                        write_text_atomic(self.path, json.dumps(kept, indent=1, sort_keys=True))
            return dict(state["withdrawn"])
        except Exception:  # noqa: BLE001 - see the class docstring
            return {}

    def fail(self, tool: str, signature: str, error: str, limit: int) -> int | None:
        """Count one failure of `tool` under `signature`. The count when this failure withdrew
        the tool, else `None` - also for a tool already withdrawn and for a record that could
        not be written."""
        try:
            with self._locked():
                own = self._read_own()
                shared = self._read_shared()
                state = merge(own, shared)
                if tool in state["withdrawn"]:
                    # A page or a copy that lost the withdrawal gets it back.
                    if tool not in own["withdrawn"] or (
                        self.shared_path is not None and tool not in shared["withdrawn"]
                    ):
                        self._write(state)
                    return None
                counts = state["failures"].setdefault(tool, {})
                if signature not in counts and len(counts) >= MAX_SIGNATURES:
                    return None
                counts[signature] = counts.get(signature, 0) + 1
                reached = counts[signature] >= limit
                if reached:
                    state["withdrawn"][tool] = {
                        "signature": signature,
                        "failures": counts[signature],
                        "error": error,
                    }
                self._write(state)
                return counts[signature] if reached else None
        except Exception:  # noqa: BLE001 - see the class docstring
            return None


#: One record object per session run directory in this process.
_RECORDS: dict[str, ToolBreakerRecord] = {}
_MAX_RECORDS = 64


def record_for(ledger: RunLedger | None) -> ToolBreakerRecord:
    """The record every role built in this process for `ledger`'s run shares; a run without a
    run directory gets a record of its own. Never raises."""
    record = ToolBreakerRecord(ledger)
    if record.path is None:
        return record
    key = str(record.path)
    if key not in _RECORDS:
        while len(_RECORDS) >= _MAX_RECORDS:
            _RECORDS.pop(next(iter(_RECORDS)))
        _RECORDS[key] = record
    return _RECORDS[key]


#: What an agent uses in place of a withdrawn derived tool.
INSTEAD = "use `trace_dependencies` or the direct store read tool instead"


def withdrawn_line(tool: str, entry: Mapping[str, Any]) -> str:
    """The one line that answers a call of a withdrawn tool."""
    error = _first_line(entry.get("error"))[:SIGNATURE_CHARS] or "no error text"
    return (
        f"tool `{tool}` is withdrawn for this run: it failed {entry.get('failures')} times with "
        f"the same error ({error}) - {INSTEAD}; do not call it again"
    )


def _sentence(withdrawn: Mapping[str, Any]) -> str:
    if not withdrawn:
        return ""
    names = ", ".join(f"`{tool}`" for tool in sorted(withdrawn))
    return (
        f"Tools withdrawn for this run after repeated identical failures: {names} - do not call "
        f"them; {INSTEAD}."
    )


def withdrawn_tools(ledger: RunLedger | None) -> list[str]:
    """The names of the tools withdrawn in `ledger`'s run, sorted. Never raises."""
    try:
        return sorted(ToolBreakerRecord(ledger).withdrawn())
    except Exception:  # noqa: BLE001 - see the module docstring
        return []


def withdrawn_sentence(ledger: RunLedger | None) -> str:
    """The sentence a first message gains: the tools already withdrawn in `ledger`'s run, or
    `""` when there is none. Never raises."""
    try:
        return _sentence(ToolBreakerRecord(ledger).withdrawn())
    except Exception:  # noqa: BLE001 - see the module docstring
        return ""


#: The line a researcher's prompt gains for a withdrawn tool, and for a tool that has failed
#: without reaching the limit.
RECORDED_WITHDRAWN_LINE = "{tool} is withdrawn for this run: do not call it"
RECORDED_FAILED_LINE = (
    "{tool} failed {failures} time(s) in this run with: {error}; call it at most once, and not "
    "at all if a sibling's failure of it is already recorded"
)


def recorded(
    ledger: RunLedger | None, tools: Sequence[str] | None = None
) -> dict[str, dict[str, Any]]:
    """`{tool: {"failures", "withdrawn", "error"}}` of every tool under the limit, as the run's
    merged record holds it now: the failures of the signature that failed most (of a withdrawn
    tool, the count that withdrew it), whether the tool is withdrawn, and the first line of that
    error - the signature while the tool is not withdrawn, `""` with no failure. `tools` defaults
    to `breaker_tools()`. Never raises; a record that cannot be read is `{}`."""
    try:
        names = breaker_tools() if tools is None else tuple(tools)
        state = ToolBreakerRecord(ledger).state()
        out: dict[str, dict[str, Any]] = {}
        for tool in dict.fromkeys(names):
            if not isinstance(tool, str) or not tool or _is_lorekeeper_call(tool):
                continue
            counts = state["failures"].get(tool) or {}
            signature = max(counts, key=lambda s: counts[s], default="")
            failures = counts.get(signature, 0)
            entry = state["withdrawn"].get(tool)
            error = signature
            if isinstance(entry, dict):
                failures = max(failures, _failures(entry))
                error = _first_line(entry.get("error"))[:SIGNATURE_CHARS] or str(
                    entry.get("signature") or signature
                )
            out[tool] = {
                "failures": failures,
                "withdrawn": isinstance(entry, dict),
                "error": error,
            }
        return out
    except Exception:  # noqa: BLE001 - see the module docstring
        return {}


def recorded_lines(ledger: RunLedger | None, tools: Sequence[str] | None = None) -> list[str]:
    """One line per tool under the limit that is withdrawn or has failed in `ledger`'s run, in
    the order the tools are listed; no line for a tool without a recorded failure. Never
    raises."""
    try:
        lines = []
        for tool, state in recorded(ledger, tools).items():
            if state["withdrawn"]:
                lines.append(RECORDED_WITHDRAWN_LINE.format(tool=tool))
            elif state["failures"] > 0:
                lines.append(
                    RECORDED_FAILED_LINE.format(
                        tool=tool,
                        failures=state["failures"],
                        error=state["error"] or "no error text",
                    )
                )
        return lines
    except Exception:  # noqa: BLE001 - see the module docstring
        return []


class ToolBreaker(HookProvider):
    """One role's view of the run's record: refuses a withdrawn tool before it runs, counts the
    failed results of the tools under the limit, and names the withdrawn tools in the role's
    first message. No callback raises."""

    def __init__(
        self,
        role: str,
        ledger: RunLedger | None,
        *,
        limit: int,
        record: ToolBreakerRecord | None = None,
        tools: Sequence[str] | None = None,
    ) -> None:
        self.role = role
        self.ledger = ledger
        self.limit = int(limit)
        self.record = record if record is not None else record_for(ledger)
        names = breaker_tools() if tools is None else tuple(tools)
        self.tools = frozenset(name for name in names if not _is_lorekeeper_call(name))

    def register_hooks(self, registry: HookRegistry, **kwargs: Any) -> None:
        registry.add_callback(BeforeToolCallEvent, self._before_tool_call)
        registry.add_callback(AfterToolCallEvent, self._after_tool_call)
        registry.add_callback(BeforeInvocationEvent, self._before_invocation)

    def _report_unshared(self) -> None:
        """Write the one event of a session whose record is not the run's."""
        why = self.record.unshared()
        if why:
            log_audit_event(
                self.ledger,
                {"node": TRACE_NODE_TOOL, "phase": PHASE_UNSHARED, "role": self.role, "why": why},
            )

    def _watched(self, event: Any) -> str | None:
        tool_use = getattr(event, "tool_use", None)
        name = tool_use.get("name") if isinstance(tool_use, dict) else None
        return name if isinstance(name, str) and name in self.tools else None

    def _before_tool_call(self, event: BeforeToolCallEvent) -> None:
        try:
            name = self._watched(event)
            if name is None or self.limit <= 0:
                return
            entry = self.record.withdrawn().get(name)
            self._report_unshared()
            if isinstance(entry, dict):
                event.cancel_tool = withdrawn_line(name, entry)
        except Exception:  # noqa: BLE001 - an unreadable record never refuses a call
            return

    def _after_tool_call(self, event: AfterToolCallEvent) -> None:
        try:
            name = self._watched(event)
            # A cancelled call did not run: its answer is not a failure of the tool.
            if name is None or self.limit <= 0 or getattr(event, "cancel_message", None):
                return
            result = getattr(event, "result", None)
            if not _is_error_result(result):
                return
            error = _first_line(_error_text(result))[:SIGNATURE_CHARS]
            signature = signature_of(error)
            failures = self.record.fail(name, signature, error, self.limit)
            self._report_unshared()
            if failures is not None:
                log_audit_event(
                    self.ledger,
                    {
                        "node": TRACE_NODE_TOOL,
                        "phase": PHASE_WITHDRAWN,
                        "role": self.role,
                        "tool": name,
                        "failures": failures,
                        "signature": signature,
                    },
                )
        except Exception:  # noqa: BLE001 - a lost count must not become a lost run
            return

    def _before_invocation(self, event: BeforeInvocationEvent) -> None:
        """Add the withdrawn-tools sentence to the role's first message, once. The caller's
        message is copied, never edited in place."""
        try:
            messages = getattr(event, "messages", None)
            if self.limit <= 0 or not messages or getattr(event.agent, "messages", None):
                return
            last = messages[-1]
            content = last.get("content") if isinstance(last, dict) else None
            if last.get("role") != "user" or not isinstance(content, list):
                return
            sentence = _sentence(self.record.withdrawn())
            if not sentence:
                return
            if any(isinstance(b, dict) and sentence in str(b.get("text") or "") for b in content):
                return
            added: Any = {**last, "content": [*content, {"text": sentence}]}
            event.messages = [*messages[:-1], added]
        except Exception:  # noqa: BLE001 - a sentence never costs a role its start
            return


def breaker_hooks(role: str, ledger: RunLedger | None, settings: Settings) -> list[HookProvider]:
    """The hooks a role gains: one `ToolBreaker` on the run's record, none with
    `Settings.tool_failure_limit` 0."""
    if settings.tool_failure_limit <= 0:
        return []
    return [ToolBreaker(role, ledger, limit=settings.tool_failure_limit)]
