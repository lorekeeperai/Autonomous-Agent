"""Per-role tool and model call counts, so arm X is instrumented like arm B.

**The asymmetry this closes.** Arm B of the benchmark is a subprocess emitting `stream-json`, so
counting its behaviour is free: `autonomous_agent/harness/accounting.py::parse_stream` walks the transcript and
counts `tool_use` blocks, pairs them with `tool_result` blocks, and reads `permission_denials` off
the terminal event. Arm X runs in-process and has no transcript, so this module counts for it: a
`0` beside arm B's `37` would read as "the pipeline used no tools".

**Why a hook and not the graph's own results.** Every role is a graph node — one Business, one
Solutions-Architect, one Developer, and the Executer when the run implements code — so
`EventLoopMetrics.tool_metrics` is in principle reachable for all of them via
`GraphResult.results[node].get_agent_results()`. It is still the wrong source, for two reasons.
First, `tool_metrics` counts calls that **completed**: a call the
`Guardrail` refused raises out of the before-hook and appears in no per-tool counter, so a reader
built on it cannot see a denial at all - see the next paragraph, which is the whole basis of
`denied_tool_calls`. Second, a `GraphResult` only exists when the invocation returns, and the runs
worth instrumenting include the ones that do not: `cli._drive_or_halt` catches, writes `HALT.md` and
re-raises without a result object, having just persisted `ledger.json`. Counting into the ledger
means the numbers survive exactly the failures a benchmark most needs to describe, and survive the
checkpoint that `resume` reads back.

**Attempts and completions are counted separately, and that is how denials are derived.** The
`Guardrail` refuses by raising `GuardrailViolation` from its own `BeforeToolCallEvent` callback,
so a refused call never reaches an after-hook - it cannot be counted where it completes, because
it does not complete. Counting both ends gives `denied = attempted - completed` without the
guardrail having to report anything, and it matches the discipline the harness already states:
"attempts are counted separately from completions, for every capability an arm is granted,
because a permission layer that silently refuses a tool turns an instrumented arm into an
uninstrumented one that still looks busy."

Everything lands in `ledger["activity_by_role"]` as `{role: {counter: int}}` - a plain
`{str: {str: int}}` map, because the ledger is handed to Strands as `invocation_state` and must
stay JSON-serializable across a checkpoint.

**The counters are aggregates, and that is why there is also a per-call log.** An aggregate cannot
be recounted: when a classifier is found wrong, the numbers it already produced stand as recorded.
Arm B's `stream-json` transcript is a per-call record, so its tool counts can be re-derived after
the fact. `RoleActivityRecorder` therefore also appends one line per tool call to
the run's `trace.jsonl`, and `recount_events` / `recount_from_trace` re-derive the same counter set
from it. The log records the **raw tool name and nothing about its classification**, so a
classifier fix can recount an old log correctly.

**Precedence, when the two disagree.** The live counters are authoritative for a completed run: they
are incremented at the moment of the call, they survive a halt, and they are what the benchmark
reports. The log is the audit trail - used to *verify* those counters, and to *recover* them when one
is later found wrong. A disagreement is a finding to report, never something to silently reconcile:
the value of both records is that neither is quietly rewritten to match the other. (One asymmetry that is
not a disagreement: `activity_totals` returns `{}` for a ledger that never saw a recorder, while a
recount over an empty log returns zeros. `{}` beside zeros means "nothing was instrumented", not
"the log contradicts the counters".)
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Iterable
from contextlib import suppress
from typing import Any

from strands.hooks import (
    AfterInvocationEvent,
    AfterModelCallEvent,
    AfterToolCallEvent,
    BeforeModelCallEvent,
    BeforeToolCallEvent,
    HookProvider,
    HookRegistry,
)

from autonomous_agent.config import role_family
from autonomous_agent.grounding.lorekeeper import LOREKEEPER_READ_TOOLS
from autonomous_agent.ledger import RunLedger, append_trace, read_trace, stamp_trace_event

#: The ledger key holding `{role: {counter: count}}`.
ACTIVITY_KEY = "activity_by_role"

#: The ledger key holding `{role: {token key: count}}` - token usage, harvested live for the reason
#: the counters are. Named to mirror `ACTIVITY_KEY` because the two are read the same way and by the
#: same caller (`autonomous_agent/harness/abx_harness.py`, after its `try/except`, where a crashed trial still has a
#: ledger). The token keys are Strands' own spellings (`inputTokens`, `cacheReadInputTokens`, …),
#: copied rather than renamed - see `_harvest_usage`.
USAGE_KEY = "usage_by_role"

#: Per-role context-window observations: `{role: {"peak_tokens", "last_tokens", "calls"}}`.
#:
#: A second key beside `USAGE_KEY` rather than more fields in it: that one holds a
#: *cumulative* total, replaced on every harvest, and the question this answers is the
#: opposite shape — how large was the **single largest prompt** this role sent, which a cumulative total
#: cannot express.
#:
#: The Developer's conversation grows monotonically and nothing evicts from it: every
#: `file_editor` write carries the whole file text as an argument, so the code it produces accumulates
#: in its own prompt. The failure mode is a late `MaxTokensReachedException` or a context-length refusal
#: after the money is spent.
CONTEXT_KEY = "context_by_role"

#: The three usage keys that make up one request's prompt. Summed rather than taking `inputTokens`
#: alone, because most of a role's input is cache reads — `inputTokens` by itself
#: reports the *uncached* remainder and would understate the prompt.
#: `totalTokens` is not used: it includes output.
_CONTEXT_INPUT_KEYS = ("inputTokens", "cacheReadInputTokens", "cacheWriteInputTokens")

#: Prefix identifying a Lorekeeper call **under the Claude Code CLI's naming convention**, which is
#: arm B's (`mcp__lorekeeper__search_code`). Not the only test - see
#: `_is_lorekeeper_call`.
MCP_PREFIX = "mcp__"

#: Counters, named to match `autonomous_agent/harness/accounting.py::Metrics` so the harness needs no mapping
#: table. `tool_calls_attempted` has no arm-B counterpart and is the input to `denied_tool_calls`.
TOOL_CALLS = "tool_calls"
TOOL_CALLS_ATTEMPTED = "tool_calls_attempted"
MCP_EXECUTED = "mcp_calls_executed"
MCP_FAILED = "mcp_calls_failed"
MODEL_CALLS = "model_calls"

#: The audit log's three event shapes, written to the run's `trace.jsonl` by `append_trace`:
#:
#:     {"node": "tool",  "phase": "attempt", "role": r, "seq": n, "tool": name, "args": {...}}
#:     {"node": "tool",  "phase": "result",  "role": r, "seq": n, "tool": name, "ok": bool,
#:                                                                 "error": "...", "exit_code": n,
#:                                                                 "masked_exit": n,
#:                                                                 "printed_exits": [n, …],
#:                                                                 "editor_note": "..."}
#:     {"node": "model", "phase": "call",    "role": r}
#:
#: Every line also carries `at` (`ledger.stamp_trace_event`), a `result`
#: line `chars` / `chars_before` (`RESULT_CHARS_KEY`) and a `call` line `usage` (`USAGE_EVENT_KEY`).
#:
#: `error` is the one **optional** key, present only on a failure and only when the result carried
#: readable text - see `_error_text`; it is a key on the `result` shape rather than a
#: fourth phase, so the two filters below do not see it.
#:
#: **`phase` is `attempt`/`result`/`call` and never `exit`, and `node` is never
#: `guidance`.** `trace.jsonl` is shared with the run report, which filters it: `nodes/terminal.py`
#: (`_joins`) skips every event whose `phase` is not `"exit"`, and
#: (`_guidance_section`) keeps only `node == "guidance"` with `phase == "exit"`, so these events are
#: invisible to the traceability matrix and to the guidance table. A fourth phase must keep to
#: those two filters.
TRACE_NODE_TOOL = "tool"
TRACE_NODE_MODEL = "model"
PHASE_ATTEMPT = "attempt"
PHASE_RESULT = "result"
PHASE_CALL = "call"

#: A fourth writer's shape, written by
#: `guardrails/hooks.py::Guardrail` through `log_audit_event` when a read-only tool call named a path
#: outside the run workspace and the guardrail corrected it to the file's location inside the worktree
#: instead of refusing:
#:
#:     {"node": "guardrail", "phase": "relocated", "role": r, "seq": n, "tool": name,
#:                                                 "command": c, "from": raw, "to": relative}
#:
#: `seq` is the role's `tool_calls_attempted` at that moment - the recorder's own number for the
#: `attempt` event it wrote just before (it is registered ahead of the guardrail), so the audit
#: (`autonomous_agent/harness/arm_isolation.py`) can pair the two. Same two rules as every shape here: never
#: `phase == "exit"`, never `node == "guidance"`; and `recount_events` ignores the node, so a
#: relocation moves no counter.
TRACE_NODE_GUARDRAIL = "guardrail"
PHASE_RELOCATED = "relocated"

#: The same node, one more phase: a soft
#: `Guardrail` refused a tool call and cancelled it (or, on the N-th, raised) instead of ending the role:
#:
#:     {"node": "guardrail", "phase": "refused", "role": r, "seq": n, "tool": name, "command": c,
#:      "sub": "stash" | None, "path": raw | None, "count": k, "of": N | None, "hard": bool,
#:      "cause": "GuardrailViolation"}
#:
#: `command` is the whole line with heredoc bodies elided (capped at
#: `guardrails/hooks.py::REFUSED_COMMAND_CHARS`), so a refusal can be replayed.
#: `sub` is the tree-mutating git subcommand (`guardrails/hooks.py::tree_mutating_git`) when the refusal
#: was the workspace git guard's, `path` the refused path when it was the jail's; `count` is the k-th
#: refusal of this guard, `of` its bound (`None` unbounded), `hard` true on the one that raised. `cause`
#: carries the exception's type name so a reader counting `GuardrailViolation` in `trace.jsonl` counts
#: soft refusals too. Same rules as `relocated`: never `phase == "exit"`, never `node == "guidance"`, and
#: `recount_events` ignores the node, so a refusal moves no counter.
PHASE_REFUSED = "refused"

#: The same node, one more phase: the `Guardrail`
#: rewrote a file editor's `path` holding a `..` segment to its `posixpath.normpath` form before its
#: own checks and before the SDK editor's `..` refusal:
#:
#:     {"node": "guardrail", "phase": "path_normalised", "role": r, "seq": n, "tool": name,
#:      "from": raw, "to": normal}
#:
#: Same rules as `relocated`: never `phase == "exit"`, never `node == "guidance"`, no counter moves.
PHASE_PATH_NORMALISED = "path_normalised"

#: The same node, one more phase: a soft
#: `Guardrail` answered a call to a tool name the SDK's registry does not hold with "no such tool" and
#: the role's tool list, without counting it against the soft-refusal bound:
#:
#:     {"node": "guardrail", "phase": "unknown_tool", "role": r, "seq": n, "tool": name, "tools": [...]}
#:
#: Not `refused`, so a reader counting refusals does not count it. Same rules as `relocated`.
PHASE_UNKNOWN_TOOL = "unknown_tool"

#: One request's prompt size, recorded per model call. `node` is `model`, so `recount_events` sees it
#: and counts **nothing**: that function counts `model` events only at `phase == PHASE_CALL`, so a
#: context observation cannot invent a turn. Same rule, and same reason, as `model`/`retry`.
PHASE_CONTEXT = "context"

# **This log has two more writers, and neither is in this module.** All three writers go through
# `log_audit_event` - which is where the never-raise and 8 KB guarantees live.
#
# `history.py` appends `{"node": "history", "phase": "malformed" | "repaired" | "unrepaired", ...}`
# when a role's own conversation history reaches a model call with a `toolUse` that no `toolResult`
# answers.
#
# `nodes/integration.py` appends `{"node": "integration", "phase": "unfinished", "role", "error", "cause",
# "tool", "path"}` when an exception escapes the Executer role and the stage reports that it did not
# finish instead of ending the run.
#
# Both obey the same two rules for the same reason (never `phase == "exit"`, never
# `node == "guidance"`), and `recount_events` below ignores both because neither `"history"` nor
# `"integration"` is a `node` above - so a synthesised `toolResult` is not counted as a tool call, and a
# stage that reported its own failure moves no counter: a refusal that ends a stage is already
# counted exactly once as a `denied_tool_calls`,
# through `attempt` minus `result`, and an event that counted would double it.

#: Argument keys whose value is replaced wholesale. Cheap insurance rather than a security control -
#: the benchmark harness passes a GitHub `authorization_token` to its injected `clone_repository`,
#: which is a tool a role calls, so a credential is one hook away from the log by construction.
#: Matched with `search` on the lowercased key, so `authorization_token`, `API_KEY` and `credentials`
#: all hit.
_REDACT_KEY = re.compile(r"token|secret|password|credential|authorization|api_key", re.IGNORECASE)

#: The redaction and truncation markers. Chosen to be unmistakably not-data: guillemets and a real
#: ellipsis do not occur in a tool argument the pipeline generates, so a reader (or a grep) can tell
#: a truncated value from a value that happens to end in dots.
REDACTED = "«redacted»"
DEPTH_LIMITED = "«nested»"

#: Per-value limits. 512 chars is the load-bearing one: `file_editor`'s `file_text` is an entire
#: source file, and `read_trace` loads the whole log into one string, so logging writes verbatim
#: would make the audit trail larger than everything else the run records put together. 20 items
#: bounds the other shape a tool argument grows in (a list of paths or component ids), and depth 4
#: bounds nesting - below it a placeholder, because no tool this pipeline grants takes a structure
#: deeper than that and an unbounded recursion here runs on the path of a paid call.
MAX_STRING_CHARS = 512
MAX_LIST_ITEMS = 20
MAX_DEPTH = 4

#: The whole-event budget, checked after redaction. Per-value limits bound one value, not their sum:
#: forty capped strings still make 20 KB. Over budget, `args` is dropped entirely and replaced by
#: `args_omitted: "oversize"` - the line keeps its identity (`node`, `phase`, `role`, `seq`, `tool`),
#: which is all the recount reads, and loses only the part that was for a human.
MAX_EVENT_BYTES = 8192

#: The value of `args_omitted` when the budget above is exceeded. A reason string rather than a
#: `true`, so a second reason can be added later without changing the field's type.
OVERSIZE = "oversize"


def truncate(value: str, limit: int = MAX_STRING_CHARS) -> str:
    """One string, bounded, carrying a count of what was dropped. Never raises.

    Public because `history.py` writes to the same
    `trace.jsonl` and needs the same bound on the same kind of value - a provider-supplied tool name
    or `toolUseId` lands in its events. The **marker** is shared as well as
    the limit: this log is read with `grep`, and two spellings of "truncated here" would be two
    things a reader has to know about.
    """
    if len(value) <= limit:
        return value
    return value[:limit] + f"…(+{len(value) - limit} more chars)"


def _redact(value: Any, depth: int = 0) -> Any:
    """Redact, truncate and depth-bound one argument value. Never raises.

    Applied to `args` only, and to the arguments **as the model asked for them**: the recorder is
    registered before the `Guardrail`, which rewrites `event.tool_use["input"]` in its own
    before-hook, so what is logged is the request rather than the sanitised version of it. That is
    the more useful record for an audit - a path the jail rewrote is a thing worth being able to see.
    """
    if isinstance(value, str):
        return truncate(value)
    if isinstance(value, bool | int | float) or value is None:
        return value
    if isinstance(value, dict):
        if depth >= MAX_DEPTH:
            return DEPTH_LIMITED
        out: dict[str, Any] = {}
        for key, item in value.items():
            # Keys are coerced to `str` because they land in JSON: `json.dumps` refuses a tuple key
            # outright and silently stringifies an int one, and this log must not be the thing that
            # makes a serialisation raise.
            name = key if isinstance(key, str) else str(key)
            out[name] = REDACTED if _REDACT_KEY.search(name) else _redact(item, depth + 1)
        return out
    if isinstance(value, list | tuple):
        if depth >= MAX_DEPTH:
            return DEPTH_LIMITED
        items = [_redact(item, depth + 1) for item in list(value)[:MAX_LIST_ITEMS]]
        dropped = len(value) - MAX_LIST_ITEMS
        if dropped > 0:
            items.append(f"…(+{dropped} more items)")
        return items
    # Anything else - a Path, a Pydantic model, whatever a future tool takes - becomes its `str`,
    # truncated by the branch above. JSON-serializability of the event is not negotiable.
    return _redact(str(value), depth)


def _fit_to_budget(event: dict[str, Any]) -> dict[str, Any]:
    """Return `event`, or a copy with `args` dropped if the serialised line is over budget.

    Measured on the finished line rather than estimated from the parts, because the budget exists to
    bound the file and only the finished line has a size.

    `args` is the only remedy this has, so an event that carries none - `history.py`'s, and the
    `model`/`call` line above - is returned unshortened with an `args_omitted` marker that names a
    field it never had: those events are bounded at construction instead.
    See `history._loggable`, which states the same bound from its end.
    """
    try:
        if len(json.dumps(event).encode()) <= MAX_EVENT_BYTES:
            return event
    except TypeError, ValueError:
        # Not serializable despite `_redact`. Dropping `args` is the same remedy, and it is the only
        # field that can carry an exotic value.
        pass
    trimmed = {key: value for key, value in event.items() if key != "args"}
    trimmed["args_omitted"] = OVERSIZE
    return trimmed


#: A trace sink: called with every event `log_audit_event` wrote, after the write.
TraceSink = Callable[[dict[str, Any]], None]

#: The registered sinks, in registration order. **Empty by default and nothing in this package fills
#: it**: the one registrar is `extensions.agentcore.observability.install_bridge`, called by the
#: AgentCore servers, which forwards each event as a `logging` record for the OTel log exporter.
#: The registry is here rather than an OTel emitter because
#: `autonomous_agent/` imports nothing from `extensions/` and because `trace.jsonl` stays the
#: record of truth with `append_trace` its one writer - a sink observes the write, it is not a second
#: one. Process-global like the counters' ledger key: a sink is installed once per process, not once
#: per role.
_TRACE_SINKS: list[TraceSink] = []


def register_trace_sink(sink: TraceSink) -> None:
    """Call `sink(event)` after every event `log_audit_event` writes. Registering the same callable
    twice registers it once, so a server that installs its bridge from two places does not double its
    log records.
    """
    if sink not in _TRACE_SINKS:
        _TRACE_SINKS.append(sink)


def unregister_trace_sink(sink: TraceSink) -> None:
    """Stop calling `sink`. Unknown sinks are ignored: unregistering is a cleanup, never a failure."""
    if sink in _TRACE_SINKS:
        _TRACE_SINKS.remove(sink)


def log_audit_event(ledger: RunLedger | None, event: dict[str, Any]) -> None:
    """Append one audit event to the run's `trace.jsonl`, within budget. **Never raises.**

    One function for every writer of the log - this module's recorder, `history.py` and
    `nodes/integration.py`'s `unfinished` event - so the never-raise and the 8 KB budget are
    stated once and inherited.

    `append_trace` performs a file open and write **per call**, so unlike a dict update it can fail
    for reasons that have nothing to do with the caller: a full disk, a network mount that rejects
    the write. A lost log line must never become a lost run - the live
    counters remain correct, and they are the authoritative record for a completed run anyway.

    `ledger is None` is the ledger-less build path (`build_roles(ledger=None)`, i.e. the dry run):
    there is no run directory to write into, so nothing is recorded and nothing fails.

    The registered `_TRACE_SINKS` are called **after** a successful write
    with the fitted event - the dict that went to disk, `args_omitted` and all - each inside its own
    `try`, so a sink that raises costs nothing but its own call. A failed write calls no sink: the
    sinks mirror the file, and a line the file never got must not be reported elsewhere.
    """
    if ledger is None:
        return
    try:
        # Stamped before the fit, so the budget is the written line's and a sink sees `at`.
        fitted = _fit_to_budget(stamp_trace_event(event))
        append_trace(ledger, fitted)
    except Exception:  # noqa: BLE001 - see `RoleActivityRecorder`; losing a run is worse
        return
    for sink in tuple(_TRACE_SINKS):
        # A sink is an observer: whatever it raises is its own loss, never the run's and never the
        # next sink's. Same posture as the `except Exception: return` above, one sink at a time.
        with suppress(Exception):
            sink(fitted)


#: The usage of one model call on its `model`/`call` event: the response's own
#: counters under short names, a counter the response lacks absent. `model`/`context` stays: it is
#: written one call late (see `_record_context`) and its readers pair it by `call`; this is the same
#: call's figures on the same line as its `elapsed_s` and stop reason, with cache read and cache
#: write apart.
USAGE_EVENT_KEY = "usage"
_CALL_USAGE_KEYS: dict[str, str] = {
    "inputTokens": "input",
    "outputTokens": "output",
    "cacheReadInputTokens": "cache_read",
    "cacheWriteInputTokens": "cache_write",
}
#: The size of a tool result on its `tool`/`result` event: the characters of its text
#: blocks as the recorder saw them - after the `ContextBounder`, which runs first - and, when the
#: bounder shrank it, the size before (`chars` plus what the bounding removed).
RESULT_CHARS_KEY = "chars"
RESULT_CHARS_BEFORE_KEY = "chars_before"
#: What the bounder removed from a result, by tool-use id, until the recorder of the same call
#: takes it. Process-global like `_TRACE_SINKS`: the two hooks share the call, not an object.
_BOUNDED_RESULTS: dict[str, int] = {}
#: The most notes kept: a call whose recorder never ran must not grow the map for ever.
MAX_BOUNDED_NOTES = 256


def note_bounded_result(tool_use_id: str, removed_chars: int) -> None:
    """`ContextBounder`'s note that it removed `removed_chars` from the result of `tool_use_id`.
    Never raises; the oldest note goes when `MAX_BOUNDED_NOTES` are held."""
    try:
        if not tool_use_id or removed_chars <= 0:
            return
        while len(_BOUNDED_RESULTS) >= MAX_BOUNDED_NOTES:
            _BOUNDED_RESULTS.pop(next(iter(_BOUNDED_RESULTS)))
        _BOUNDED_RESULTS[tool_use_id] = int(removed_chars)
    except Exception:  # noqa: BLE001 - an observation on the path of a paid call
        return


def take_bounded_result(tool_use_id: str | None) -> int | None:
    """The note for `tool_use_id`, removed; `None` without one. Never raises."""
    try:
        return _BOUNDED_RESULTS.pop(tool_use_id, None) if tool_use_id else None
    except Exception:  # noqa: BLE001 - see `note_bounded_result`
        return None


def _result_chars(result: Any) -> int | None:
    """The characters of a tool result's text blocks (a string `content`: its length); `None` for
    a result with no `content` list or string, or no text block. Never raises."""
    try:
        content = result.get("content") if isinstance(result, dict) else None
        if isinstance(content, str):
            return len(content)
        if not isinstance(content, list):
            return None
        sizes = [
            len(block["text"])
            for block in content
            if isinstance(block, dict) and isinstance(block.get("text"), str)
        ]
        return sum(sizes) if sizes else None
    except Exception:  # noqa: BLE001 - a result is model- or server-supplied
        return None


def _call_usage_of(event: Any) -> dict[str, int] | None:
    """The usage of the model call an `AfterModelCallEvent` closes, or `None`. Never raises.

    The SDK attaches `{"usage": ..., "metrics": ...}` to the assistant message as `metadata` before
    it runs the after-model callbacks, so - unlike the agent's accumulated total, which is updated
    after them - this is the call's own. Read defensively: a response without it (an older SDK, a
    failed call) writes no key."""
    try:
        message = getattr(getattr(event, "stop_response", None), "message", None)
        metadata = message.get("metadata") if isinstance(message, dict) else None
        raw = metadata.get("usage") if isinstance(metadata, dict) else None
        if not isinstance(raw, dict):
            return None
        usage: dict[str, int] = {}
        for key, name in _CALL_USAGE_KEYS.items():
            count = _as_int(raw.get(key))
            if count is not None:
                usage[name] = count
        return usage or None
    except Exception:  # noqa: BLE001 - see the docstring
        return None


def current_attempt_seq(ledger: RunLedger | None, role: str) -> int:
    """`role`'s `tool_calls_attempted`, read back from the ledger - the number the recorder stamps on
    the `attempt` event it writes from `BeforeToolCallEvent`, and the number a
    `Guardrail` registered *after* it stamps on a `relocated` event about the same call, so the two can
    be paired. **No new state**: the counter is already monotonic per role and already lives in the
    ledger. `0` without a ledger or before any attempt. Never raises: see `RoleActivityRecorder._seq`
    for the known imprecision under a concurrent tool executor and why it is a reader's convenience
    rather than a key.
    """
    if ledger is None:
        return 0
    try:
        by_role = ledger.get(ACTIVITY_KEY) or {}
        return int((by_role.get(role) or {}).get(TOOL_CALLS_ATTEMPTED, 0))
    except Exception:  # noqa: BLE001 - see `RoleActivityRecorder`; losing a run is worse
        return 0


def _is_lorekeeper_call(name: str) -> bool:
    """Whether a tool call reached Lorekeeper, under **either** naming convention.

    A call counts if the name is one of the Lorekeeper tools a run
    grants, **or** it carries the `mcp__` prefix. Both halves are load-bearing.
    `mcp__lorekeeper__search_code` is the Claude Code CLI's convention, so the prefix is what arm B's
    subprocess emits; the pipeline never goes through the CLI, and Strands' `MCPClient` advertises
    the server's **raw** names - `search_code`, `get_component`, `trace_dependencies` - which the
    frozenset holds. Keeping both makes
    the two arms' figures comparable rather than merely identically named - and covers any
    prefixed tool. Nothing else counts: `file_editor`, the harness-injected `clone_repository`, the
    SDK's `sandbox_shell`/`sandbox_file_editor`, and a role's structured-output tool (named after
    its Pydantic model) are tool calls that never touch the graph.

    `LOREKEEPER_READ_TOOLS` is imported rather than copied because it is the set the tools are
    *scoped* from (`AUTHORITY_TOOLS` aliases it, `IMPLEMENTER_TOOLS` is a subset), so a tool the
    server gains cannot be granted to a role and silently uncounted. The import is module-level:
    it drags `mcp` and
    `strands.tools.mcp` into this module's chain, but both are already hard dependencies imported by
    `roles/factory.py`, which is what builds the recorder in the first place, so nothing new is
    loaded in any process that constructs one. There is no cycle - `grounding/lorekeeper.py` imports
    `config`, this module imports `ledger`, and neither reaches the other - and a function-scoped
    import would only move the cost onto a hook that fires on every single tool call.
    """
    return name in LOREKEEPER_READ_TOOLS or name.startswith(MCP_PREFIX)


def context_tokens(usage: dict[str, int]) -> int:
    """The prompt size one request sent, from a cumulative or per-call usage mapping. Never raises.

    Public because a reader of a finished run wants the same arithmetic the recorder used.
    """
    total = 0
    for key in _CONTEXT_INPUT_KEYS:
        count = _as_int(usage.get(key)) if isinstance(usage, dict) else None
        if count is not None:
            total += count
    return total


def _as_int(value: Any) -> int | None:
    """One token count as an `int`, or `None` when it is not one. Never raises.

    A function rather than an inline `try` because it is applied both on the hook path and in the
    readers, and both must fail the same way: the offending key is dropped and the rest survive. A
    `bool` is rejected rather than counted as its `int` - `True` tokens is a shape error, not one
    token - and so is `None`, which `int()` would refuse anyway.
    """
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except Exception:  # noqa: BLE001 - a token count that is not a number is dropped, never raised
        return None


#: The in-band error test: an `"error"` key **with something in it**. Shared with arm B's
#: `autonomous_agent/harness/accounting.py::parse_stream` by import rather than by copy, so the two arms cannot drift
#: into disagreeing about what a failure is — which is the property `_is_error_result` exists to hold.
#:
#: The value is captured rather than merely located, because presence is not the question.
_IN_BAND_ERROR_RE = re.compile(
    r'"error"\s*:\s*("(?:[^"\\]|\\.)*"|null|\[[^\]]*\]|\{[^}]*\}|[^,}\s]+)'
)

#: How much of a payload the in-band test reads: 8,192, matching `MAX_EVENT_BYTES`.
#:
#: **Why bounded at all, rather than scanning the whole payload.** A result body can legitimately contain
#: the literal — a Lorekeeper `get_component` returns source text, and source can hold `"error": "..."`
#: — so an unbounded scan would over-count on exactly the tool this predicate
#: exists to judge. 8,192 is the cap an event is already truncated to
#: (`MAX_EVENT_BYTES`), so the window is not the thing that decides: past it there is nothing
#: recorded to have read.
_IN_BAND_SCAN_CHARS = MAX_EVENT_BYTES

#: Values of an `"error"` key that mean "nothing went wrong", and the set is **short**.
#:
#: `""` is the shape a successful shell result carries (`{"…", "error": ""}`). `null` is
#: here because JSON null is unambiguously "absent". Whitespace-only collapses to `""` before the
#: comparison, so `"error": "   "` is covered too.
#:
#: **`[]` and `{}` are *not* here.** An empty container is a plausible way for a server to say
#: "an error, details omitted"; an empty *string* is not. Without evidence, this errs towards
#: counting a failure.
_EMPTY_ERROR_VALUES = frozenset({"null", '""', "''"})


def has_in_band_error(payload: str) -> bool:
    """True when a tool payload carries an `"error"` key whose value says something. Never raises.

    The test is on the key's **value**, not its presence: a tool whose successful JSON output
    carries an empty `error` field - a `sandbox_shell` result of the shape
    `{"output": "created\\n", "error": ""}` - has not failed.

    **Why the payload is read at all.** Arm B's `parse_stream` checks the
    `is_error` flag **and** the payload, because some servers signal an error in-band
    with `is_error` unset, Lorekeeper being one of them: a failed
    graph lookup that sets no flag must still count as a failure, or the two arms stop being comparable.
    Arm B applies the test only to `mcp__`-prefixed tools; arm X applies it to *every* tool.

    `recount_events` reads the `ok` **stored** in each event, so an old trace recounts to what it
    recorded.

    **The bound:** only the first `_IN_BAND_SCAN_CHARS` characters of the payload are examined - see
    that constant.
    """
    try:
        match = _IN_BAND_ERROR_RE.search(payload[:_IN_BAND_SCAN_CHARS])
        if match is None:
            return False
        value = "".join(match.group(1).split())
        return value not in _EMPTY_ERROR_VALUES
    except Exception:  # noqa: BLE001 - see the class docstring; a lost verdict beats a lost run
        return False


#: The key a sandbox shell's tool result carries its command's exit code under
#: (`roles.sandbox.make_exit_shell`). On the tool result, beside `content`; the Bedrock request
#: formatter drops the key. A status that is not zero is also stated in the
#: content, as the first line of `error` (`roles.sandbox.exit_status_line`).
EXIT_CODE_KEY = "exit_code"
#: The key a sandbox shell's tool result carries the exit status its command line *printed* under
#: (`build_commands.masked_exit`): `<run> > log 2>&1; echo exit=$?` exits 0
#: whatever the run did. Beside `EXIT_CODE_KEY`,
#: on the result and on the `tool`/`result` event; a non-zero one is a failure to `_is_error_result`.
MASKED_EXIT_KEY = "masked_exit"
#: The key a sandbox shell's tool result carries **every** status its command line printed under,
#: in the order of the output (`build_commands.printed_exits`), when the line
#: printed more than one: `MASKED_EXIT_KEY` is the last, so `<lint>; echo lint=$?; <tests>; echo
#: test=$?` with a failed lint reads `masked_exit: 0`. A short
#: list (`build_commands.MAX_PRINTED_EXITS`), on the result and on the `tool`/`result` event;
#: `_is_error_result` does not read it.
PRINTED_EXITS_KEY = "printed_exits"


#: The key an editor answer the product rewrote carries its kind under
#: (`roles.editor`): on the tool result beside `content` for an answer, on the raised error for a
#: refusal - `_editor_note_of` copies either onto the `tool`/`result` event, so the rewritten
#: answers can be counted.
EDITOR_NOTE_KEY = "editor_note"


def _is_error_result(result: Any) -> bool:
    """Whether a completed tool call reported failure, by arm B's own two tests.

    A result that carries an integer `EXIT_CODE_KEY` - a sandbox shell's - is
    judged on it: 0 is ok whatever stderr holds, anything else is a failure (the shell puts stderr in
    the payload's `error` field, so a zero-exit command that logged a warning must not read as
    failed). An `error` status still wins, and a result without the key keeps the rule below.

    `parse_stream` checks the `is_error` flag **and** looks at the payload, because "some servers signal
    an error in-band with `is_error` unset". Lorekeeper is one of them, so applying only the flag here
    would classify a failed graph lookup as a success and the two arms' numbers would stop being
    comparable.

    The structured tests (`status == "error"`, `is_error`) are the reliable half. The
    in-band half is `has_in_band_error`.
    """
    if isinstance(result, dict):
        if result.get("status") == "error" or result.get("is_error"):
            return True
        exit_code = result.get(EXIT_CODE_KEY)
        if isinstance(exit_code, int) and not isinstance(exit_code, bool):
            # A line that exits 0 and printed its command's non-zero status
            # (`…; echo exit=$?`) failed.
            return exit_code != 0 or bool(_masked_exit_of(result))
        return has_in_band_error(str(result.get("content")))
    return False


def _exit_code_of(result: Any) -> int | None:
    """The integer `EXIT_CODE_KEY` of a tool result, else None. Never raises.

    Copied onto the `tool`/`result` event, so a flagged shell result is told apart in the trace.
    A bool is not an exit code.
    """
    try:
        value = result.get(EXIT_CODE_KEY) if isinstance(result, dict) else None
    except Exception:  # noqa: BLE001 - an observer on the path of a paid call never raises
        return None
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _masked_exit_of(result: Any) -> int | None:
    """The integer `MASKED_EXIT_KEY` of a tool result, else None. Never raises; a bool is
    not a status."""
    try:
        value = result.get(MASKED_EXIT_KEY) if isinstance(result, dict) else None
    except Exception:  # noqa: BLE001 - an observer on the path of a paid call never raises
        return None
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _printed_exits_of(result: Any) -> list[int] | None:
    """The `PRINTED_EXITS_KEY` of a tool result as a list of integers, else None. Never
    raises; a list that holds anything but statuses is not one."""
    try:
        value = result.get(PRINTED_EXITS_KEY) if isinstance(result, dict) else None
        if not isinstance(value, list | tuple) or not value:
            return None
        if any(isinstance(item, bool) or not isinstance(item, int) for item in value):
            return None
        return list(value)
    except Exception:  # noqa: BLE001 - an observer on the path of a paid call never raises
        return None


def _editor_note_of(event: Any, result: Any) -> str | None:
    """The `EDITOR_NOTE_KEY` of a tool result, else of the error the tool raised, else None.
    Never raises."""
    try:
        note = result.get(EDITOR_NOTE_KEY) if isinstance(result, dict) else None
        if note is None:
            note = getattr(getattr(event, "exception", None), EDITOR_NOTE_KEY, None)
    except Exception:  # noqa: BLE001 - an observer on the path of a paid call never raises
        return None
    return truncate(note) if isinstance(note, str) and note else None


def _stop_reason_of(event: Any) -> str | None:
    """`event.stop_response.stop_reason` when it is a string; None otherwise. Never raises.

    `AfterModelCallEvent.stop_response` is `None` on the exception path and absent on the stand-ins
    the tests hand in; a `ModelStopResponse` carries `stop_reason` (`end_turn`, `tool_use`,
    `max_tokens`, `content_filtered`, ...) and `message`. Only the string is copied.
    """
    try:
        value = getattr(getattr(event, "stop_response", None), "stop_reason", None)
    except Exception:  # noqa: BLE001 - an observer on the path of a paid call never raises
        return None
    return value if isinstance(value, str) else None


def _error_text(result: Any) -> str | None:
    """The message a failed tool result carries, bounded. `None` when it carries none. Never raises.

    **What it is for.** The run's own audit trail says that a tool call failed; this keeps why. The
    case that matters most is a structured-output emission rejected by Pydantic validation **inside
    the SDK**: `strands/tools/structured_output/structured_output_tool.py` catches `ValidationError`
    and returns a `ToolResult` of `{"toolUseId", "status": "error", "content": [{"text": ...}]}` whose
    text is one `Field '<path>': <msg>` line per failure, which the SDK feeds back so the model can
    retry. That text is the diagnosis, and this is the only place the run can keep a copy of it.

    **A key on the `result` event, not an event kind of its own.** `trace.jsonl`'s three
    filtering consumers all ignore it by construction - `recount_events` reads `node`/`phase`/`tool`/
    `ok`, `nodes/terminal.py` filters on `phase == "exit"` and `node == "guidance"`, and
    `autonomous_agent/harness/abx_harness.py::_counter_audit` iterates `AUDITED_COUNTERS` rather than event keys.
    Spelled `error` to match `nodes/integration.py`'s `unfinished` event, which records
    an exception under that name in this same log; `reason` is reserved in this codebase for
    enumerated values and `detail` for the free text of a refusal payload, and this is neither.

    **Extracted defensively, because a tool result is model- or server-supplied.** Never
    `content[0]`: `ToolResult.content` is a *list* of blocks by contract, so a server free to split a
    message across two of them would have half of it dropped with nothing saying so. A block with no
    `text`, a `text` that is not a string, a `content` that is not a list and a `result` that is not a
    dict are all shapes this must survive rather than shapes it may assume away - and none of them may
    render as the string `"None"`, which is what a bare `str()` of an absent value would write.

    **Bounded at construction with `truncate`, and that is required rather than tidy.**
    `_fit_to_budget`'s only remedy is dropping `args`, and a result event has none, so an oversize
    string would be written unshortened and merely stamped `args_omitted: "oversize"` - a marker
    naming a field the line never had. The cap keeps the **front** of the message, which is where the
    SDK puts the failing field path.

    **The bound on what is in here.** This is SDK- or server-supplied free text, and `_REDACT_KEY`
    matches dict *keys* only, so a tool that echoes one of its own argument *values* into its error
    message has that value truncated but **not** scrubbed. Consistent with the `error` fields
    `nodes/integration.py` already writes, and the reason this one is capped.

    **Nothing is returned for a successful result**, because the caller only asks when the call
    failed: an `error` key on a successful line would be a field a reader has to interpret, on the
    majority of lines in the log, for a value that says nothing.
    """
    if not isinstance(result, dict):
        return None
    content = result.get("content")
    if content is None:
        return None
    if isinstance(content, list):
        texts = [
            str(block["text"])
            for block in content
            if isinstance(block, dict) and block.get("text") is not None
        ]
        text = "\n".join(texts)
    else:
        # A string, or whatever else a tool put there: recorded as its `str` for the same reason
        # `_redact` falls back to one - a shape error is still worth seeing.
        text = str(content)
    text = text.strip()
    # Empty in, nothing out. `{"status": "error"}` with no readable text must produce **no key**
    # rather than `null` or `""`: "the tool said nothing" and "the tool said this" are different
    # findings, and the same distinction `usage_by_role` returns `{}` to preserve.
    if not text:
        return None
    return truncate(text)


class RoleActivityRecorder(HookProvider):
    """Counts one role's tool and model calls into the ledger.

    One instance per role Agent. It holds the role name and the ledger, never any counter of its
    own: the ledger is the record, it is what `activity_totals` and `resume` read back, and a count
    kept on the instance would be lost with the Agent - which is rebuilt from scratch on a resume,
    and discarded entirely when a run halts.

    **No callback here may raise.** These are observers on the path of a paid model call, and an
    exception would turn an accounting failure into a lost run - the same reason
    `autonomous_agent/harness/accounting.py::token_log_line` is wrapped whole.
    """

    def __init__(
        self, role: str, ledger: RunLedger | None, *, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.role = role
        self.ledger = ledger
        # The wall clock of an open tool call per `seq` and of the model call in
        # flight, so `tool`/`result` and `model`/`call` carry `elapsed_s`. In-memory on purpose: a
        # duration is a property of this process's call, not of the run, so a resume loses nothing
        # it could have used. `clock` is injectable for the tests.
        self._clock = clock
        # Keyed by the call's tool-use id, with the attempt's `seq` beside the
        # stamp. Tool calls of one turn run concurrently, so `seq` - read back from the
        # ledger at result time, after a later attempt has bumped it - is not a key that pairs a
        # result with its own stamp. A call without an id keeps the `seq` key.
        self._tool_started: dict[str | int, tuple[float, int]] = {}
        self._model_started: float | None = None

    def register_hooks(self, registry: HookRegistry, **kwargs: Any) -> None:
        # `BeforeToolCallEvent` is shared with `Guardrail`, which refuses by raising. Registration
        # order therefore decides what this sees: registered *before* the guardrail it counts
        # every attempt including the refused ones, which is what makes the subtraction below
        # meaningful. `roles/factory.py` places it accordingly.
        registry.add_callback(BeforeToolCallEvent, self._before_tool_call)
        registry.add_callback(AfterToolCallEvent, self._after_tool_call)
        # The start stamp for `model`/`call`'s `elapsed_s`; it records nothing itself.
        registry.add_callback(BeforeModelCallEvent, self._before_model_call)
        registry.add_callback(AfterModelCallEvent, self._after_model_call)
        # Usage only, and for one reason: `AfterModelCallEvent` fires *before* the call it describes
        # is accumulated. See `_after_invocation`.
        registry.add_callback(AfterInvocationEvent, self._after_invocation)

    def _bump(self, counter: str, by: int = 1) -> None:
        if self.ledger is None or by == 0:
            return
        try:
            by_role: dict[str, dict[str, int]] = self.ledger.setdefault(ACTIVITY_KEY, {})
            counts = by_role.setdefault(self.role, {})
            counts[counter] = counts.get(counter, 0) + by
        except Exception:  # noqa: BLE001 - see the class docstring; losing a run is worse
            return

    def _store_usage(self, usage: dict[str, int]) -> None:
        """Store one role's **running total** of token usage. Never raises.

        A store and not an addition: `EventLoopMetrics.accumulated_usage` is already cumulative
        across every model invocation that agent has made
        (`strands/telemetry/metrics.py::_accumulate_usage`), so summing successive harvests would
        count every turn but the first again - a role with eight turns would report something like
        36x its input tokens. The alternative, subtracting a remembered previous value, needs state
        on this instance, and this instance is rebuilt on a resume and discarded on a halt: the same
        reasoning that makes `_seq` read its number back out of the ledger.

        Empty in, nothing written. `{}` in the ledger would claim a measurement of zero where none
        was taken, which is the distinction `usage_by_role` exists to preserve.

        **The one gap this shape has.** A `resume` builds a fresh
        `Agent` whose `accumulated_usage` starts at zero, so a role that runs on both sides of an
        interrupt has its pre-interrupt total *replaced* by its post-resume one. Choosing the larger,
        or carrying the old value forward, would invent an arithmetic and
        would hide a genuine SDK reset; a reader that cares compares against
        `model_calls`. Only the interactive Business Agent can interrupt.
        """
        if self.ledger is None or not usage:
            return
        try:
            by_role: dict[str, dict[str, int]] = self.ledger.setdefault(USAGE_KEY, {})
            by_role[self.role] = usage
        except Exception:  # noqa: BLE001 - see the class docstring; losing a run is worse
            return

    def _harvest_usage(self, event: Any, *, final: bool = False) -> None:
        """Copy `event.agent.event_loop_metrics.accumulated_usage` into the ledger. Never raises.

        **Why from the agent.** `AfterModelCallEvent`'s fields are `agent`, `invocation_state`,
        `stop_response`, `exception` and `retry`, and `stop_response` carries only `message` and
        `stop_reason` - no usage anywhere on the event itself. The agent's `EventLoopMetrics` is the
        only place a hook can read tokens from, and they are read here rather than off the
        `GraphResult` at the end because a trial that raises produces no
        `GraphResult`: its spend would read `0` while the roles had already searched Lorekeeper,
        written a requirements document and produced a design.

        **Whatever keys are there are copied, and this is where the cache tokens come from.**
        `Usage` is a `TypedDict` of `inputTokens`,
        `outputTokens`, `totalTokens`, `cacheReadInputTokens` and `cacheWriteInputTokens`;
        `_accumulate_usage` carries the last two whenever the source usage holds them; and
        `BedrockModel` passes the Converse response's `usage` dict through verbatim. The **graph**
        level drops them - it sums exactly three keys into `GraphState.accumulated_usage` -
        so harvesting per agent is strictly more information than the end-of-run path has.
        Nothing is enumerated here so a
        sixth key Strands adds arrives on its own.

        Coerced to `int` per key, and a key that will not coerce is dropped alone: the ledger is
        handed to Strands as `invocation_state` and is JSON-serialized across a checkpoint, and one
        odd value must not cost the other four.
        """
        try:
            metrics = getattr(getattr(event, "agent", None), "event_loop_metrics", None)
            raw = getattr(metrics, "accumulated_usage", None)
            if not isinstance(raw, dict):
                return
            usage: dict[str, int] = {}
            for key, value in raw.items():
                count = _as_int(value)
                if isinstance(key, str) and count is not None:
                    usage[key] = count
        except Exception:  # noqa: BLE001 - see the class docstring; losing a run is worse
            return
        # Read before the store, because the store *replaces* the running total: the value already in
        # the ledger is this role's cumulative usage through the previous call, so the difference is
        # one call's own. No state on this instance: the ledger is the
        # same place `_seq` reads its number back out of, for the same reason.
        previous = self._stored_usage()
        self._store_usage(usage)
        # Last and guarded separately, so a defect in the observation cannot cost the harvest beside
        # it: the tokens must survive; the peak is a nicety next to them.
        self._record_context(previous, usage, final=final)

    def _stored_usage(self) -> dict[str, int]:
        """This role's cumulative usage as last stored, or `{}`. Never raises."""
        if self.ledger is None:
            return {}
        try:
            by_role = self.ledger.get(USAGE_KEY) or {}
            stored = by_role.get(self.role)
            return dict(stored) if isinstance(stored, dict) else {}
        except Exception:  # noqa: BLE001 - see the class docstring; losing a run is worse
            return {}

    def _record_context(
        self, previous: dict[str, int], usage: dict[str, int], *, final: bool
    ) -> None:
        """Record one model call's prompt size, and this role's running peak. **Never raises.**

        **The one-call lag is in the data rather than in a caveat.**
        The SDK runs the after-model callbacks
        *before* `event_loop_metrics.update_usage`, so the total read
        during call N is the total **through call N-1**. So this is its own event and carries `call`, the
        ordinal of the call the figure actually belongs to: `model_calls - 1` from `_after_model_call`,
        and `model_calls` from the final harvest in `_after_invocation`, which is what closes the lag.

        A non-positive delta is not recorded. That covers the first call, where nothing has accumulated
        yet, and a second harvest that saw no new billing — writing a zero there would claim a prompt of
        no tokens, which is the "a zero must stay distinguishable from not measured" rule this module
        exists to enforce.

        **This arithmetic is correct only while one recorder owns the key.** The delta comes from
        `_stored_usage()`,
        so two recorders sharing `self.role` difference *each other's* cumulative counters and every
        figure below becomes a gap between two agents rather than one agent's prompt - too small a
        peak, dropped negative deltas, or invented observations under `asyncio.gather`. **`max()` does
        not protect any of this**: it maxes a set of numbers none of which is a prompt size.

        So the precondition is that peers get distinct keys, which is `config.role_label`'s job.
        Nothing here can detect a shared
        key, and nothing tries: a hook on the path of a paid model call is the wrong place to police its
        caller's naming.
        """
        try:
            size = context_tokens(usage) - context_tokens(previous)
            if size <= 0:
                return
            output = (_as_int(usage.get("outputTokens")) or 0) - (
                _as_int(previous.get("outputTokens")) or 0
            )
            calls = self._model_calls()
            ordinal = calls if final else calls - 1
            if self.ledger is not None:
                by_role: dict[str, dict[str, int]] = self.ledger.setdefault(CONTEXT_KEY, {})
                seen = by_role.setdefault(self.role, {})
                seen["peak_tokens"] = max(int(seen.get("peak_tokens", 0)), size)
                seen["last_tokens"] = size
                seen["calls"] = int(seen.get("calls", 0)) + 1
            self._log(
                {
                    "node": TRACE_NODE_MODEL,
                    "phase": PHASE_CONTEXT,
                    "role": self.role,
                    "call": ordinal,
                    "context_tokens": size,
                    "output_tokens": max(output, 0),
                }
            )
        except Exception:  # noqa: BLE001 - a lost observation must not become a lost run
            return

    def _model_calls(self) -> int:
        """This role's model-call counter as last bumped, or 0. Never raises."""
        if self.ledger is None:
            return 0
        try:
            by_role = self.ledger.get(ACTIVITY_KEY) or {}
            return int((by_role.get(self.role) or {}).get(MODEL_CALLS, 0))
        except Exception:  # noqa: BLE001 - see the class docstring; losing a run is worse
            return 0

    @staticmethod
    def _tool_name(event: Any) -> str:
        tool_use = getattr(event, "tool_use", None) or {}
        name = tool_use.get("name") if isinstance(tool_use, dict) else None
        return str(name or "")

    @staticmethod
    def _tool_args(event: Any) -> Any:
        # `input` is where Strands' `ToolUse` TypedDict keeps a call's arguments, and the same key
        # `guardrails/hooks.py` reads and rewrites.
        tool_use = getattr(event, "tool_use", None) or {}
        return (tool_use.get("input") if isinstance(tool_use, dict) else None) or {}

    @staticmethod
    def _tool_use_id(event: Any) -> str | None:
        """The call's `toolUseId` (Strands' `ToolUse`), or `None`. Never raises."""
        tool_use = getattr(event, "tool_use", None) or {}
        use_id = tool_use.get("toolUseId") if isinstance(tool_use, dict) else None
        return use_id if isinstance(use_id, str) and use_id else None

    def _seq(self) -> int:
        """This role's `tool_calls_attempted`, read back from the ledger.

        **No new state.** The counter is already monotonic per role and already lives in the ledger,
        so it is a sequence number that a resume cannot restart - which an instance attribute could
        not promise, since the Agent is rebuilt from scratch on resume and discarded on a halt.

        **A known imprecision, stated because it is visible in the log.** Strands defaults to
        `ConcurrentToolExecutor` (`strands/agent/agent.py:505`), so two tool calls in one turn can
        interleave, and a result read here after a second attempt has bumped the counter will carry
        that later number - two lines sharing a `seq`. `seq` is therefore a reader's convenience for
        pairing, not a key: **`recount_events` never joins on it**, it counts events by phase, so an
        imprecise pairing cannot move a single counter. Making it exact would need a
        `toolUseId -> seq` map held per Agent, which is state that a resume would restart and a halt
        would lose - a worse trade for a nicety.
        """
        # The body is `current_attempt_seq`, so the `Guardrail`, which is
        # registered after this recorder, stamps the same number on its `relocated` event.
        return current_attempt_seq(self.ledger, self.role)

    def _log(self, event: dict[str, Any]) -> None:
        """Append one audit event to the run's `trace.jsonl`. Never raises.

        The body is `log_audit_event`, shared with the log's other writers. The method stays because
        every call site below reads
        better with this instance's ledger implied than with it passed.
        """
        log_audit_event(self.ledger, event)

    def _now(self) -> float | None:
        """This recorder's clock, or `None` when it fails. Never raises."""
        try:
            return float(self._clock())
        except Exception:  # noqa: BLE001 - a clock that fails costs the duration, not the line
            return None

    def _elapsed_since(self, started: float | None) -> float | None:
        """Seconds since `started` on this recorder's clock, rounded to the millisecond; `None` when
        nothing was stamped. Never raises."""
        if started is None:
            return None
        try:
            return round(self._clock() - started, 3)
        except Exception:  # noqa: BLE001 - a clock that fails costs the duration, not the line
            return None

    def _before_tool_call(self, event: BeforeToolCallEvent) -> None:
        self._bump(TOOL_CALLS_ATTEMPTED)
        seq = self._seq()
        started = self._now()
        if started is not None:
            self._tool_started[self._tool_use_id(event) or seq] = (started, seq)
        self._log(
            {
                "node": TRACE_NODE_TOOL,
                "phase": PHASE_ATTEMPT,
                "role": self.role,
                # After the bump, so the attempt and its result share a number.
                "seq": seq,
                # **The raw name, unclassified.** See the module docstring: recording whether this
                # counted as MCP would freeze the current classifier into the audit trail.
                "tool": self._tool_name(event),
                "args": _redact(self._tool_args(event)),
            }
        )

    def _after_tool_call(self, event: AfterToolCallEvent) -> None:
        self._bump(TOOL_CALLS)
        # Guarded because this runs for every tool, since `ok` is recorded for all of them.
        # `_is_error_result` reaches into
        # a model- or server-supplied object (`.get`, `str()`), so a pathological result from a tool
        # nobody counted must not be the thing that raises out of a hook.
        try:
            result = getattr(event, "result", None)
            failed = _is_error_result(result)
        except Exception:  # noqa: BLE001 - see the class docstring; losing a run is worse
            result, failed = None, False
        # Guarded **separately** and only after `failed` is settled, so a defect in the extraction
        # can cost the message and never the verdict beside it or a counter. `_error_text` is
        # written not to raise; this is a second guard, on the path of a paid call.
        error: str | None = None
        if failed:
            try:
                error = _error_text(result)
            except Exception:  # noqa: BLE001 - a lost log line must not become a lost run
                error = None
        seq = self._seq()
        # This call's own stamp and `seq`, by its tool-use id; the counter as read now for
        # a call that carries no id or was attempted in another process.
        stamped = self._tool_started.pop(self._tool_use_id(event) or seq, None)
        if stamped is not None:
            seq = stamped[1]
        entry: dict[str, Any] = {
            "node": TRACE_NODE_TOOL,
            "phase": PHASE_RESULT,
            "role": self.role,
            "seq": seq,
            "tool": self._tool_name(event),
            # `ok` is logged for every tool, not just Lorekeeper ones, because the recount
            # decides MCP-ness itself and must be able to split a re-derived set by outcome.
            "ok": not failed,
        }
        # The wall clock since this call's `attempt`, when one was stamped in this process.
        elapsed = self._elapsed_since(stamped[0] if stamped is not None else None)
        if elapsed is not None:
            entry["elapsed_s"] = elapsed
        # **Omitted rather than `null` or `""`**, which is why this is a conditional and not a key in
        # the literal above: an absent field and an empty one are different findings here, and `ok`
        # already carries the fact that the call failed. See `_error_text` for what the field is worth
        # - it is the only copy this run keeps of *why*.
        if error is not None:
            entry["error"] = error
        # The command's exit code where the result carries one (a sandbox shell's), on a
        # passing and on a failing event alike; omitted otherwise, like `error`.
        exit_code = _exit_code_of(result)
        if exit_code is not None:
            entry[EXIT_CODE_KEY] = exit_code
        # The status the command line printed (`…; echo exit=$?`), when it printed one.
        masked_exit = _masked_exit_of(result)
        if masked_exit is not None:
            entry[MASKED_EXIT_KEY] = masked_exit
        # Every status the line printed, when it printed more than one.
        printed_exits = _printed_exits_of(result)
        if printed_exits is not None:
            entry[PRINTED_EXITS_KEY] = printed_exits
        # Which of the editor's rewritten answers this was, when it was one.
        editor_note = _editor_note_of(event, result)
        if editor_note is not None:
            entry[EDITOR_NOTE_KEY] = editor_note
        # The result's size as it enters the conversation, and before the bounder cut it.
        removed = take_bounded_result(self._tool_use_id(event))
        chars = _result_chars(result)
        if chars is not None:
            entry[RESULT_CHARS_KEY] = chars
            if removed:
                entry[RESULT_CHARS_BEFORE_KEY] = chars + removed
        self._log(entry)
        if not _is_lorekeeper_call(self._tool_name(event)):
            return
        self._bump(MCP_FAILED if failed else MCP_EXECUTED)

    def _before_model_call(self, event: BeforeModelCallEvent) -> None:
        """Stamp the start of the model call `_after_model_call` will record. Never raises."""
        self._model_started = self._now()

    def _after_model_call(self, event: AfterModelCallEvent) -> None:
        # Arm B's `turns` is `num_turns` off the CLI's result event, i.e. its assistant messages.
        # The in-process analogue is one model call per turn. Named `model_calls` in the ledger
        # rather than `turns` so the two are not silently equated: they measure the same loop from
        # two different sides and could diverge under a retry, which `roles/retry.py` performs.
        self._bump(MODEL_CALLS)
        # No `seq` and no arguments: a model call has neither a paired event nor an argument list
        # worth auditing, and the prompt is already the largest thing in the run. The stop reason is
        # the one word worth keeping: `content_filtered` explains an empty turn.
        entry: dict[str, Any] = {"node": TRACE_NODE_MODEL, "phase": PHASE_CALL, "role": self.role}
        stop_reason = _stop_reason_of(event)
        if stop_reason is not None:
            entry["stop_reason"] = stop_reason
        # The wall clock since `_before_model_call` stamped this call, when it did.
        elapsed = self._elapsed_since(self._model_started)
        self._model_started = None
        if elapsed is not None:
            entry["elapsed_s"] = elapsed
        # This call's own tokens, cache read and cache write apart, when the response has them.
        usage = _call_usage_of(event)
        if usage is not None:
            entry[USAGE_EVENT_KEY] = usage
        self._log(entry)
        # Last, and after both other effects: the counter and the audit line
        # must not depend on the harvest beside them succeeding.
        self._harvest_usage(event)

    def _after_invocation(self, event: AfterInvocationEvent) -> None:
        """Harvest usage once more when the role's invocation ends, however it ends.

        **The one-call lag this closes**:
        the SDK's event loop invokes the after-model callbacks *before* it calls
        `event_loop_metrics.update_usage(usage)`, so a harvest taken in `_after_model_call`
        is the running total **through the previous call**. That is exactly the wrong call to miss -
        a role may die in the middle of its heaviest request.
        `AfterInvocationEvent` is invoked from a `finally`, so it fires while
        the invocation is unwinding on the exception that ends the run, by which time the SDK has
        accumulated everything it managed to bill.

        Harvesting twice is safe *because* the stored value is a replaced running total: two reads of
        one agent's cumulative counter cannot double-count. Nothing else is recorded here - no
        counter, no audit line - so `model_calls` still means one model call.

        **`final=True`**, because this is the harvest that closes the lag described
        above: the context observation it produces belongs to the **last** call rather than the one
        before it, and `_record_context` needs to be told which so the `call` ordinal it writes is the
        right one.
        """
        self._harvest_usage(event, final=True)


def activity_totals(ledger: RunLedger) -> dict[str, int]:
    """Flat totals across roles, in `Metrics`' vocabulary.

    `denied_tool_calls` is `attempted - completed`, clamped at zero. For arm X the only thing
    that refuses a tool call is the `Guardrail`, so in practice the difference *is* the guardrail
    refusals - but the derivation is stated rather than assumed, because a future tool that
    raised instead of returning an error result would also land here.
    """
    # **An absent key returns `{}`, not zeros.** A ledger that never saw a recorder was not
    # instrumented, and reporting `tool_calls: 0` for it would assert a measurement nobody took -
    # the same conflation `Usage.cache_unmeasured` exists to prevent. A caller can therefore distinguish
    # "no calls" (key present, counters zero) from "not measured" (no key) by emptiness.
    if ACTIVITY_KEY not in ledger:
        return {}
    by_role = ledger.get(ACTIVITY_KEY) or {}
    if not isinstance(by_role, dict):
        return {}
    totals: dict[str, int] = {}
    for counts in by_role.values():
        if not isinstance(counts, dict):
            continue
        for counter, value in counts.items():
            totals[counter] = totals.get(counter, 0) + int(value or 0)
    attempted = totals.get(TOOL_CALLS_ATTEMPTED, 0)
    completed = totals.get(TOOL_CALLS, 0)
    return {
        "tool_calls": completed,
        "tool_calls_attempted": attempted,
        "denied_tool_calls": max(0, attempted - completed),
        "mcp_calls_executed": totals.get(MCP_EXECUTED, 0),
        "mcp_calls_failed": totals.get(MCP_FAILED, 0),
        "turns": totals.get(MODEL_CALLS, 0),
    }


def usage_by_role(ledger: RunLedger) -> dict[str, dict[str, int]]:
    """Each role's token usage, in Strands' own key spellings. `{}` when nothing was harvested.

    **A second function of this name exists**: `autonomous_agent/harness/accounting.py::usage_by_role`, which takes
    a Strands `GraphResult` and reads per-*node* usage off it. Same question, two instruments —
    that one only exists once a run has finished, this one is written
    to the ledger as each model call completes and therefore survives a crash. They also disagree on
    spelling: this returns Strands' `inputTokens`/`cacheReadInputTokens`, that one this project's
    snake_case. `autonomous_agent/harness/abx_harness.py` holds both at once and imports this one under an alias
    (`harvested_by_role`) for exactly that reason.

    The per-role split is deliberately not flattened here, for the reason
    `accounting.attribute_to_configured_model` needs: a mixed-tier `[models.<role>]` config prices
    exactly per role and cannot be priced at all from an aggregate, since one bucket at two rates can
    only be charged at one of them.

    **`{}` means "not measured", and zeros mean "measured as zero".** The same distinction
    `activity_totals` makes. A ledger from a run that never built a recorder has
    no key; a role that spent nothing has a key full of zeros.

    **Keyed by *recorder*, not by role**: a fan-out child records under
    `config.role_label(role, slice)`, so this can hold
    `developer[S1]`…`developer[S5]` as well as one `developer`. That is the finer
    measurement; `usage_by_role_family` is the reader for a consumer that must not see it.
    """
    return _clean_by_role(ledger, USAGE_KEY)


def usage_by_role_family(ledger: RunLedger) -> dict[str, dict[str, int]]:
    """`usage_by_role` with every labelled instance folded into its role, and its figures summed.

    **What it is for.** `usage_by_role` answers "what did each *recorder* spend", which under a
    per-story fan-out is one entry per story (`developer[S1]`…). Some consumers want that — a reader
    asking which story cost what, and the journal that keeps the detail. Others must not have it: a
    consumer that resolves a role to something else, a model id in
    `harness/accounting.attribute_to_configured_model` above all, looks the role up and finds
    nothing, and "found nothing" there means the tokens are silently dropped from the priced figure.
    So this is the reader for the second kind, and the raw one stays for the first.

    **Not folded in `usage_by_role` itself.** The per-instance split is the *point* of
    the labels — it is what makes per-story attribution possible at all — and a reader that folded by
    default would make the finer measurement unreachable while looking like the only one. The cost of
    two readers is that a consumer has to pick; every consumer that must fold is named in
    `config.role_family`'s docstring.

    Summed per key, so a key one instance reports and another does not is carried rather than dropped —
    the same rule `_harvest_usage` follows for a sixth key Strands has not added yet. `{}` for a ledger
    that harvested nothing, exactly as `usage_by_role` returns it: "not measured" must stay
    distinguishable from a measured zero.
    """
    return _fold_families(usage_by_role(ledger), _sum_counts)


def context_by_role(ledger: RunLedger) -> dict[str, dict[str, int]]:
    """Each role's context-window observations - `peak_tokens`, `last_tokens`, `calls`. `{}` if none.

    The reader for `CONTEXT_KEY`, written for the same reason `usage_by_role` exists for `USAGE_KEY`:
    the ledger is JSON that a checkpoint round-trips, so a caller reading the key directly has to
    repeat the coercion and the "absent means not measured" rule, and two copies of those is how they
    come apart. Junk values are dropped per key rather than raising.
    """
    return _clean_by_role(ledger, CONTEXT_KEY)


def context_by_role_family(ledger: RunLedger) -> dict[str, dict[str, int]]:
    """`context_by_role` folded per role: the peak is the largest, `calls` the sum, `last` dropped.

    **`peak_tokens` is a `max` and `calls` is a sum, and neither is a stylistic choice.** The question
    this key exists to answer is "how close did this role come to filling its window", and under N
    concurrent instances the answer is the largest single prompt *any* of them sent — adding five peaks
    together would report a prompt that was never sent, on a figure whose whole purpose is comparison
    against a fixed ceiling. `calls` is a count of observations and counts add.

    **`last_tokens` is deliberately absent from the folded view, rather than merged.** "The most
    recent" is a fact about one agent's own sequence, and a family has no sequence: nothing in the
    ledger records which instance finished last, so any value put under that name would be an ordering
    claim nothing here can support. An absent key is the honest form of "this question does not have an
    answer at this level" — the same reason `_record_context` writes no zero for a harvest that saw no
    new billing.

    An unlabelled role folds to itself, so with one instance per role this returns `context_by_role`
    minus `last_tokens` — which is why the raw reader is the one a report should use while there is
    one instance per role.
    """
    return _fold_families(context_by_role(ledger), _merge_context)


#: The context keys whose family-level merge is a maximum rather than a sum, and the one that has no
#: family-level answer at all. Stated as data so `_merge_context` cannot grow a fourth rule silently:
#: a key added to `_record_context` and not to either of these is summed, which is right for a count
#: and wrong for anything measured against a ceiling — so this pair is what a reader of that function
#: has to come and look at.
_CONTEXT_PEAK_KEYS = ("peak_tokens",)
_CONTEXT_UNMERGEABLE_KEYS = ("last_tokens",)


def _clean_by_role(ledger: RunLedger, key: str) -> dict[str, dict[str, int]]:
    """`{role: {name: int}}` from one ledger key, junk dropped per value. Never raises.

    Shared by `usage_by_role` and `context_by_role`: two spellings of
    "read a per-role int map out of the ledger" is two places for the absent-versus-zero rule to lapse.
    """
    if key not in ledger:
        return {}
    by_role = ledger.get(key) or {}
    if not isinstance(by_role, dict):
        return {}
    out: dict[str, dict[str, int]] = {}
    for role, counts in by_role.items():
        if not isinstance(counts, dict):
            continue
        clean: dict[str, int] = {}
        for name, value in counts.items():
            count = _as_int(value)
            if count is not None:
                clean[str(name)] = count
        out[str(role)] = clean
    return out


def _sum_counts(into: dict[str, int], counts: dict[str, int]) -> None:
    for key, value in counts.items():
        into[key] = into.get(key, 0) + value


def _merge_context(into: dict[str, int], counts: dict[str, int]) -> None:
    for key, value in counts.items():
        if key in _CONTEXT_UNMERGEABLE_KEYS:
            continue
        if key in _CONTEXT_PEAK_KEYS:
            into[key] = max(into[key], value) if key in into else value
        else:
            into[key] = into.get(key, 0) + value


def _fold_families(
    by_role: dict[str, dict[str, int]],
    merge: Callable[[dict[str, int], dict[str, int]], None],
) -> dict[str, dict[str, int]]:
    """Group a per-role map by `config.role_family` and combine each group with `merge`.

    The grouping is shared and the combination is not, because the two per-role keys this module owns
    disagree about what combining means: usage adds, and a peak takes the largest. Order of the result
    follows first appearance, so a family's key sits where its first instance did rather than where an
    alphabetical sort would put it — the ledger's own order is the order the roles ran in.
    """
    out: dict[str, dict[str, int]] = {}
    for role, counts in by_role.items():
        merge(out.setdefault(role_family(role), {}), counts)
    return out


def usage_totals(ledger: RunLedger) -> dict[str, int]:
    """`usage_by_role` summed across roles. `{}` when nothing was harvested.

    Summed across roles and never across one *recorder's* own harvests: each entry is one agent's
    cumulative counter, so adding two harvests of the same agent would count every turn but the first
    again. Summing across entries is safe however many entries a role has, which is what makes this
    function correct without a fold — a role that recorded under five labels contributes five distinct
    agents' totals, and `usage_by_role_family` is only needed where the *split* has to survive.
    The property it needs is one entry per agent; `config.role_label` keeps that true.

    The keys are Strands' (`inputTokens`, `outputTokens`, `totalTokens`, `cacheReadInputTokens`,
    `cacheWriteInputTokens`, and whatever it adds next) rather than `Metrics`' snake_case names -
    unlike `activity_totals`, which translates. The mapping belongs to the harness that prices
    tokens, because it is the harness that knows that a cache write is billed at a different rate
    from a cache read; this module's job is to lose nothing.
    """
    by_role = usage_by_role(ledger)
    if not by_role:
        return {}
    totals: dict[str, int] = {}
    for counts in by_role.values():
        for key, value in counts.items():
            totals[key] = totals.get(key, 0) + value
    return totals


def recount_events(events: Iterable[dict[str, Any]]) -> dict[str, int]:
    """Re-derive `activity_totals`' counters from the per-call audit log.

    **Why this exists.** The counters are aggregates, so a counter found wrong cannot be corrected
    from them. Arm B's `stream-json` transcript is a per-call record from which its tool counts can
    be re-derived. This function is arm X's equivalent,
    and the reason the log stores a raw `tool` name and no verdict about it: **the classification is
    re-derived here, by whatever `_is_lorekeeper_call` is current**, so a classifier fix salvages an
    old log instead of inheriting the bug that wrote it.

    The same key set as `activity_totals`, so the two are comparable without a mapping table, and the
    same derivations:

    - `tool_calls` counts `result` events, and `denied_tool_calls` is `attempt` minus `result` - the
      identical subtraction, because a call the `Guardrail` refuses raises out of the before-hook and
      so writes an attempt line and never a result line, exactly as it bumps the attempt counter and
      never the completion counter.
    - `mcp_calls_executed` / `mcp_calls_failed` come from each result event's `tool` name and `ok`
      flag. `ok` is recorded for every tool, so this split does not depend on what the writer thought
      was MCP.
    - `turns` counts `model`/`call` events.

    Pure, and keyed off `node` **and** `phase`, because `trace.jsonl` is shared with the gates, the
    guidance records and the artifact writer - counting lines would let a gate exit inflate a tool
    count. Junk is skipped rather than raising: a caller auditing a run of a paid trial is the wrong
    place to discover that one line of the log was malformed.

    **`role` is never read, so a labelled role needs no fold here.** These are flat
    totals: five `developer[S1]`…`developer[S5]` instances contribute their events to the same five
    counters exactly as one `developer` would, and the arithmetic is a `+` rather than a store, so
    nothing collides.

    **Precedence:** the live counters win for a completed run; this is the audit trail that verifies
    them or recovers them. A disagreement is a finding to report, never a thing to silently
    reconcile - see the module docstring.
    """
    attempts = results = mcp_executed = mcp_failed = turns = 0
    for event in events:
        if not isinstance(event, dict):
            continue
        node, phase = event.get("node"), event.get("phase")
        if node == TRACE_NODE_MODEL:
            if phase == PHASE_CALL:
                turns += 1
        elif node != TRACE_NODE_TOOL:
            continue
        elif phase == PHASE_ATTEMPT:
            attempts += 1
        elif phase == PHASE_RESULT:
            results += 1
            if _is_lorekeeper_call(str(event.get("tool") or "")):
                if event.get("ok"):
                    mcp_executed += 1
                else:
                    mcp_failed += 1
    return {
        "tool_calls": results,
        "tool_calls_attempted": attempts,
        "denied_tool_calls": max(0, attempts - results),
        "mcp_calls_executed": mcp_executed,
        "mcp_calls_failed": mcp_failed,
        "turns": turns,
    }


def recount_from_trace(ledger: RunLedger) -> dict[str, int]:
    """`recount_events` over the run's whole `trace.jsonl`.

    **This one may raise, unlike everything above it.** `read_trace` parses each line, so a log
    truncated by a crash mid-write fails here - and that is the right failure: this is an offline
    audit path, not a hook on a paid call, and a corrupt audit trail must be visible rather than
    silently recounted as a smaller number. The caller deciding whether a counter can be trusted is
    exactly the caller who needs to know the log is damaged.

    Returns zeros for a run with no log, where `activity_totals` returns `{}` for a ledger with no
    counters. The difference is deliberate and documented in the module docstring: `{}` means "not
    instrumented", and zeros beside it are not a disagreement.
    """
    return recount_events(read_trace(ledger))
