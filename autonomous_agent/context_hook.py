"""`ContextBounder`: bound what a tool call leaves in a role's context, at the moment it lands.

**Why.** Tool results are the largest share of a role's context growth - dependency trees of ~12
JSON lines per node, build logs of hundreds of lines - and every model call re-sends the whole
conversation, so each later call pays for them again.

**Where it sits.** One instance per role Agent, constructed `(role, ledger, enabled)` and registered
beside `RoleActivityRecorder` in `roles/factory.py`. It observes `AfterToolCallEvent` only: the
result has been produced and is about to be appended to `agent.messages`. Editing it here changes
only the tail of the history - the turn that just ran - so the cached prompt prefix is intact. A
rewrite of an *older* turn would move the cache boundary and re-write everything after it; that is
why this is not a `BeforeModelCallEvent` hook (`history.py::RoleHistoryRepair` is one, for a repair
that must reach the wire regardless).

**The `toolUse` that requested the result is never edited.** The heredoc bodies of a shell
command in that dict are the model's own output, kept in its history as tool-call input. An
elision marker in their place is imitated by the model as a file body, and a note in the model's
own tool input reads as tampering with its transcript, whatever it says, and can end the turn with
`stopReason=content_filtered`. What the model wrote stays what it reads; prompt caching pays for it.

**What it does, by tool family** (`context_bounds` holds the pure functions and the constants):
`LOREKEEPER_COMPACT_TOOLS` -> `compact_lorekeeper_result` (one line per node, every component id
verbatim - `traced`, `evidence` and `changed` still copy them); `SHELL_TOOLS` -> `compact_shell_result`
on the result (level-aware shell compaction: the `sandbox_shell` `{"output", "error"}` JSON
envelope decoded, the level lines - `ERROR`, `WARN`, `FAIL`, traces, summaries - kept with their
lines of context, same-template runs folded to `[×N]`, then `cap_shell_output`'s head, tail and
character caps on the filtered stdout, stderr whole up to its cap, the two keys re-encoded), the
command left as written;
`DOCUMENT_TOOLS` -> `cap_text`; `SHARED_READ_TOOLS`
-> `cap_shared_read` (the shared agents workspace: a `shared_read` result is capped at
`SHARED_READ_MAX_CHARS`, marker included). Only `{"text": …}` blocks of the result are touched; other
block kinds and other tools pass through untouched.

**What it writes.** One event per tool call whose rewrite changed the size, into the run's
`trace.jsonl` through `activity.log_audit_event` (never raises, 8 KB budget):

    {"node": "context", "phase": "bounded", "role": r, "tool": name,
     "before_chars": a, "after_chars": b}

and, when a rewrite itself fails, `{"node": "context", "phase": "failed", "role", "tool", "error"}`
with the result left exactly as the tool returned it. The three other readers of the log ignore the
node by construction: `activity.recount_events` reads `node`/`phase`/`tool`/`ok` for `tool` and
`model` nodes, `nodes/terminal.py` keeps `phase == "exit"` and `node == "guidance"`, and
`history.py`'s own node is `history` (its docstring lists the consumers a new shape is checked against).

**The sink.** A
`MemorySink` is `(tool, tool_use_id, full_text) -> handle | None`: when one is given to the
constructor, or installed as the module-level default with `set_memory_sink` (the factory constructs
bounders without one), every text block a rewrite *shrank* is first handed to it whole, and the
handle it returns is appended to the bounded text as `\n[full result: memory://…]`, so the role keeps
the summary in its context and a way back to the rest (`recall_memory`, `extensions/agentcore/memory.py`).
The `bounded` event then carries `memory_handle`. A sink that returns `None` or raises costs nothing
but the handle: the bounded text stands. With no sink anywhere the bounded text carries no handle.

**No callback here may raise** - the same rule as `RoleActivityRecorder`, for the same reason: this
is an observer on the path of a paid model call, and a bounding failure must cost at most the bound.
`enabled=False` (`Settings.bound_context`, env `AA_BOUND_CONTEXT`) makes every callback a no-op.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from strands.hooks import AfterToolCallEvent, HookProvider, HookRegistry

from autonomous_agent.activity import log_audit_event, note_bounded_result
from autonomous_agent.context_bounds import (
    BLAST_RADIUS_TOOLS,
    DOCUMENT_TOOLS,
    LOREKEEPER_COMPACT_TOOLS,
    SHARED_READ_TOOLS,
    SHELL_TOOLS,
    cap_shared_read,
    cap_text,
    compact_lorekeeper_result,
    compact_shell_result,
)
from autonomous_agent.ledger import RunLedger

#: The `node` of every event this module writes. Not `tool`: `recount_events` counts `tool` nodes.
TRACE_NODE = "context"
PHASE_BOUNDED = "bounded"
PHASE_FAILED = "failed"

#: `(tool, tool_use_id, full_text) -> handle | None` - see *The sink* in the module docstring.
MemorySink = Callable[[str, str, str], str | None]
#: What a bounded block ends with once its original text has a handle.
HANDLE_NOTE = "\n[full result: {handle}]"
_default_sink: MemorySink | None = None


def set_memory_sink(sink: MemorySink | None) -> MemorySink | None:
    """Install the sink every bounder built without one falls back to (`None` clears it) and return
    the previous one, so a caller can restore it. Resolved at call time, so a sink installed after the
    roles were built still reaches them."""
    global _default_sink
    previous = _default_sink
    _default_sink = sink
    return previous


def bare_tool_name(name: Any) -> str:
    """`trace_dependencies` whether the caller spelled it bare or `mcp__lorekeeper__trace_dependencies`.

    Strands' `MCPClient` advertises a server's raw names in-process; the CLI convention prefixes them.
    Both reach this hook (a fan-out Developer's tools are re-advertised under the CLI spelling in the
    tool-usage log), so the family lookup is on the last `__`-separated part. Anything that is not a
    string is the empty name, which belongs to no family.
    """
    if not isinstance(name, str):
        return ""
    return name.rsplit("__", 1)[-1]


class ContextBounder(HookProvider):
    """Compacts and caps one role's tool traffic as it enters the conversation; never its commands."""

    def __init__(
        self,
        role: str,
        ledger: RunLedger | None,
        enabled: bool = True,
        sink: MemorySink | None = None,
    ) -> None:
        self.role = role
        self.ledger = ledger
        self.enabled = enabled
        #: This bounder's own sink; `None` defers to the module-level default at call time.
        self.sink = sink

    def register_hooks(self, registry: HookRegistry, **kwargs: Any) -> None:
        registry.add_callback(AfterToolCallEvent, self._after_tool_call)

    # -- the callback -----------------------------------------------------------------------------

    def _after_tool_call(self, event: Any) -> None:
        if not self.enabled:
            return
        tool_use = getattr(event, "tool_use", None)
        name = bare_tool_name(tool_use.get("name") if isinstance(tool_use, dict) else None)
        if not name:
            return
        try:
            before, after, handle = self._bound_result(event, name)
        except Exception as exc:  # noqa: BLE001 - see the module docstring; losing a run is worse
            self._log(PHASE_FAILED, tool=name, error=f"{type(exc).__name__}: {exc}")
            return
        if after < before:
            # The recorder of the same call, which runs after this hook, puts both sizes
            # on the `tool`/`result` event (it has the call's `seq`; this event has none).
            result = getattr(event, "result", None)
            note_bounded_result(
                str(
                    # The call's own id first: it is the key the recorder takes the note by.
                    (tool_use.get("toolUseId") if isinstance(tool_use, dict) else None)
                    or (result.get("toolUseId") if isinstance(result, dict) else None)
                    or ""
                ),
                before - after,
            )
        if after < before or handle:
            fields: dict[str, Any] = {"before_chars": before, "after_chars": after}
            if handle:
                fields["memory_handle"] = handle
            self._log(PHASE_BOUNDED, tool=name, **fields)

    # -- the edit ----------------------------------------------------------------------------

    def _sink_for(self) -> MemorySink | None:
        return self.sink if self.sink is not None else _default_sink

    @staticmethod
    def _to_sink(
        sink: MemorySink, name: str, tool_use_id: str, text: str, bounded: str
    ) -> tuple[str, str | None]:
        """`bounded` with the handle appended, and the handle - or `bounded` as it was and `None`
        when the sink declines or fails. A sink failure must cost at most the handle."""
        try:
            handle = sink(name, tool_use_id, text)
        except Exception:  # noqa: BLE001 - see *The sink* in the module docstring
            return bounded, None
        if not isinstance(handle, str) or not handle:
            return bounded, None
        return bounded + HANDLE_NOTE.format(handle=handle), handle

    def _bound_result(self, event: Any, name: str) -> tuple[int, int, str | None]:
        """Rewrite every text block of the result through the tool family's function, in place.

        Returns `(chars before, chars after, memory handle)` over the blocks it rewrote - the handle
        the sink gave for the original text of a shrunk block (several blocks: comma-joined), `None`
        without a sink or when nothing shrank. A result that is not a dict, has no `content` list, or
        carries no text block is left alone and counts as `(0, 0, None)`. The result dict is edited
        rather than replaced because `event.result` is what the executor appends; a fresh dict would
        work too (`result` is writable) but the in-place edit keeps `toolUseId` and `status` exactly
        as the tool set them.
        """
        if name in LOREKEEPER_COMPACT_TOOLS:

            def rewrite(text: str) -> str:
                return compact_lorekeeper_result(name, text)

        elif name in SHELL_TOOLS:
            rewrite = compact_shell_result
        elif name in DOCUMENT_TOOLS:
            rewrite = cap_text
        elif name in SHARED_READ_TOOLS or name in BLAST_RADIUS_TOOLS:
            rewrite = cap_shared_read
        else:
            return 0, 0, None
        result = getattr(event, "result", None)
        if not isinstance(result, dict):
            return 0, 0, None
        content = result.get("content")
        if not isinstance(content, list):
            return 0, 0, None
        sink = self._sink_for()
        tool_use = getattr(event, "tool_use", None)
        tool_use_id = str(
            result.get("toolUseId")
            or (tool_use.get("toolUseId") if isinstance(tool_use, dict) else None)
            or ""
        )
        before = after = 0
        handles: list[str] = []
        for block in content:
            if not isinstance(block, dict):
                continue
            text = block.get("text")
            if not isinstance(text, str):
                continue
            bounded = rewrite(text)
            if not isinstance(bounded, str):
                continue
            if sink is not None and len(bounded) < len(text):
                bounded, handle = self._to_sink(sink, name, tool_use_id, text, bounded)
                if handle:
                    handles.append(handle)
            block["text"] = bounded
            before += len(text)
            after += len(bounded)
        return before, after, ", ".join(handles) if handles else None

    # -- the record -------------------------------------------------------------------------------

    def _log(self, phase: str, **fields: Any) -> None:
        log_audit_event(
            self.ledger, {"node": TRACE_NODE, "phase": phase, "role": self.role, **fields}
        )
