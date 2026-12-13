"""`context_window`: bound a child's context by clearing old tool results, keeping every id.

**Why.** About half of a fan-out child's context growth is tool text it rarely reads twice - shell
output, file views and edits, shared pages - while its Lorekeeper results carry component ids the
child cites verbatim and must keep; every model call re-sends the whole conversation.

**What this module does.** `clear_old_tool_results` edits a
Strands `agent.messages` list **in place**: every `toolResult` block that answers a `toolUse` made
more than `keep_turns` assistant turns ago has its text content replaced by one stub line naming the
tool and the chars it replaced, so the model knows what to call again. It never clears a protected
tool's result (every Lorekeeper read tool, the two research tools, the output tools whose results
are the role's own artifact round-trip), never clears the most recent `view` of each file path, and
never touches a block that is already a stub. Every `toolUse` block, every `toolResult` block, their
ids and statuses stay exactly where they are, so `history.find_orphaned_tool_uses` reads the same
pairing before and after and Bedrock's "each `tool_use` must have a corresponding `tool_result` in
the next message" rule is as satisfied as it was.

**Why a clearing of old turns is allowed here and not in `context_hook.py`.** The `ContextBounder`
edits only the tail of the history, because rewriting an older message moves the prompt-cache
boundary. This module rewrites older messages on purpose - but it is called by a hook that fires
**once per threshold crossing** (`ContextWindow`), not on every turn, so the cache is
invalidated once per step rather than continuously. The pure function here knows nothing of that:
it is called with a history and a `keep_turns`, and returns what it did.

**Shapes.** The module reads the block shapes `history.py` reads - `{"toolUse": {"toolUseId",
"name", "input"}}` in an assistant message and `{"toolResult": {"toolUseId", "status", "content":
[{"text": …}, …]}}` in the user message after it - through `history`'s own readers, and tolerates
what they tolerate: anything that is not shaped like a message or a block is skipped, never raised
on. A `toolResult` whose `toolUse` cannot be found has no tool name for its stub and is left alone.
Only `{"text": …}` blocks of a result are replaced; any other block kind (`json`, `image`, …) is
kept in place after the stub.

The hook class, `ContextWindow`, follows the pure part below; its two settings are
`config.Settings.child_context_clear_at` / `child_context_keep_turns`.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Any, NamedTuple

from strands.hooks import AfterModelCallEvent, BeforeModelCallEvent, HookProvider, HookRegistry

from autonomous_agent.activity import context_tokens, log_audit_event
from autonomous_agent.conversation import drop_reasoning
from autonomous_agent.grounding.lorekeeper import LOREKEEPER_READ_TOOLS
from autonomous_agent.history import _content_blocks, _tool_uses
from autonomous_agent.ledger import RunLedger

#: The one line that replaces a cleared result. `{tool}` is the paired `toolUse.name`, `{chars}` the
#: text chars it replaced. Its prefix up to the first placeholder is how an already-cleared block is
#: recognised, so a custom `stub` must keep a literal prefix before its first `{`.
CLEARABLE_STUB = (
    "[cleared to bound context: {tool} result, {chars} chars — call the tool again if you need it]"
)

#: Tools whose results are never cleared, at any age: the Lorekeeper read tools (component ids the
#: role cites verbatim), the two research tools of the Architect family, and the output tools whose
#: `toolResult` is the role's own artifact round-trip.
PROTECTED_TOOLS: frozenset[str] = LOREKEEPER_READ_TOOLS | frozenset(
    {
        "blast_radius_of",
        "dispatch_research",
        "PlanSketch",
        "TaskDetails",
        "StoryDetails",
        "DesignSketch",
        "TaskPlan",
        "Design",
        "RequirementSet",
        "IntegrationReport",
    }
)

#: The file readers whose `view` results are kept per path: the latest view of a file is what the
#: model believes the file holds, and clearing it would make the next edit blind.
VIEW_TOOLS: frozenset[str] = frozenset({"file_editor", "sandbox_file_editor"})
VIEW_COMMAND = "view"


class ClearReport(NamedTuple):
    """What one call to `clear_old_tool_results` did. `chars_*` count the text of every `toolResult`
    in the history before and after, so their difference is the saving; `kept_*` count the **old**
    results that were spared by the two exemptions."""

    results: int
    chars_before: int
    chars_after: int
    kept_latest_views: int
    kept_protected: int
    #: `reasoningContent` blocks dropped from the messages after the first one this pass edited:
    #: the provider binds a reasoning block to everything before it.
    reasoning_dropped: int = 0

    def as_dict(self) -> dict[str, int]:
        return dict(self._asdict())


EMPTY_REPORT = ClearReport(0, 0, 0, 0, 0)


def _stub_prefix(stub: str) -> str:
    return stub.split("{", 1)[0]


def _text_blocks(result: dict[str, Any]) -> list[dict[str, Any]] | None:
    """The `{"text": …}` blocks of one `toolResult`, or `None` when its content is not a list."""
    content = result.get("content")
    if not isinstance(content, list):
        return None
    return [b for b in content if isinstance(b, dict) and isinstance(b.get("text"), str)]


def _text_chars(result: dict[str, Any]) -> int:
    blocks = _text_blocks(result)
    return sum(len(b["text"]) for b in blocks) if blocks else 0


def _tool_results(message: Any) -> list[dict[str, Any]]:
    """Every well-formed `toolResult` dict of `message` (a string `toolUseId`), in order."""
    results: list[dict[str, Any]] = []
    for block in _content_blocks(message):
        if not isinstance(block, dict):
            continue
        result = block.get("toolResult")
        if isinstance(result, dict) and isinstance(result.get("toolUseId"), str):
            results.append(result)
    return results


def _view_path(message: Any, tool_use_id: str) -> str | None:
    """The `input.path` of a `file_editor`/`sandbox_file_editor` `view` call, or `None`."""
    for block in _content_blocks(message):
        if not isinstance(block, dict):
            continue
        use = block.get("toolUse")
        if not isinstance(use, dict) or use.get("toolUseId") != tool_use_id:
            continue
        if use.get("name") not in VIEW_TOOLS:
            return None
        inputs = use.get("input")
        if not isinstance(inputs, dict) or inputs.get("command") != VIEW_COMMAND:
            return None
        path = inputs.get("path")
        return path if isinstance(path, str) and path else None
    return None


def clear_old_tool_results(
    messages: list[Any],
    *,
    keep_turns: int,
    protected_tools: Collection[str] = PROTECTED_TOOLS,
    stub: str = CLEARABLE_STUB,
) -> ClearReport:
    """Replace the text of old `toolResult` blocks in `messages` with one stub line each, in place.

    A "turn" is one assistant message. The last `keep_turns` assistant messages and everything after
    the first of them are untouched; a result is old when the `toolUse` it answers sits in an earlier
    assistant message. `keep_turns` below 1 is read as 1, because the turn the model has not yet
    answered must never be cleared. Spared among the old results: a tool in `protected_tools`, the
    most recent `view` per file path (`VIEW_TOOLS`, `input.command == "view"`, keyed by
    `input.path`), a block already holding `stub`'s prefix, and a result whose `toolUse` is not in
    the history (no name for the stub). `toolUse` blocks, `toolResult` ids and statuses are never
    changed. When a message was edited, the `reasoningContent` blocks of every message after the
    first edited one are dropped (`reasoning_dropped`): the provider refuses a reasoning
    block replayed after anything before it changed.

    Pure, no I/O, never raises: a `messages` that is not a `list` (a tuple, `None`, a string) or a
    history with nothing old returns a report of what was counted and touches nothing; malformed
    messages and blocks are skipped.
    """
    if not isinstance(messages, list) or not messages:
        return EMPTY_REPORT
    try:
        return _clear(messages, max(int(keep_turns), 1), frozenset(protected_tools), stub)
    except Exception:  # noqa: BLE001 - a history this cannot read is left as it is
        return EMPTY_REPORT


def _clear(
    messages: list[Any], keep_turns: int, protected: frozenset[str], stub: str
) -> ClearReport:
    assistant_indices = [
        i
        for i, m in enumerate(messages)
        if isinstance(m, dict)
        and m.get("role") == "assistant"
        and isinstance(m.get("content"), list)
    ]
    chars_before = sum(_text_chars(r) for m in messages for r in _tool_results(m))
    if len(assistant_indices) <= keep_turns:
        return ClearReport(0, chars_before, chars_before, 0, 0)
    cutoff = assistant_indices[-keep_turns]

    # Every `toolUse` by id -> (tool name, index of its assistant message); the latest `view` per path.
    uses: dict[str, tuple[str, int]] = {}
    latest_view: dict[str, str] = {}
    for index in assistant_indices:
        for tool_use_id, name in _tool_uses(messages[index]):
            uses[tool_use_id] = (name, index)
            path = _view_path(messages[index], tool_use_id)
            if path is not None:
                latest_view[path] = tool_use_id
    latest_view_ids = frozenset(latest_view.values())

    prefix = _stub_prefix(stub)
    cleared = kept_views = kept_protected = 0
    first_edited: int | None = None
    for index, message in enumerate(messages):
        if index >= cutoff:
            break
        for result in _tool_results(message):
            use = uses.get(result["toolUseId"])
            if use is None or use[1] >= cutoff:
                continue
            name, _ = use
            if name in protected:
                kept_protected += 1
                continue
            if result["toolUseId"] in latest_view_ids:
                kept_views += 1
                continue
            texts = _text_blocks(result)
            if not texts:
                continue
            if len(texts) == 1 and texts[0]["text"].startswith(prefix):
                continue  # already a stub
            chars = sum(len(b["text"]) for b in texts)
            others = [b for b in result["content"] if not any(b is t for t in texts)]
            result["content"] = [{"text": stub.format(tool=name, chars=chars)}, *others]
            cleared += 1
            if first_edited is None:
                first_edited = index

    # An edited message changes what precedes every reasoning block after it, and the
    # provider refuses a request replaying such a block - so they go in the same pass, from the
    # rewritten point onward (the valid form of a rewrite; see `conversation.py`).
    dropped = 0 if first_edited is None else drop_reasoning(messages, start=first_edited + 1)
    chars_after = sum(_text_chars(r) for m in messages for r in _tool_results(m))
    return ClearReport(cleared, chars_before, chars_after, kept_views, kept_protected, dropped)


# --- The hook: one clearing per threshold crossing -------------------------------------------------

#: The `node` of the hook's trace event, and its one phase. `context`/`cleared` sits beside
#: `context_hook.py`'s `context`/`bounded` (a result compacted as it landed): both are the same node's
#: story of a role's context, told by two writers.
TRACE_NODE = "context"
PHASE_CLEARED = "cleared"


class ContextWindow(HookProvider):
    """Clears a child's old tool results **once per crossing** of a context-size threshold.

    One instance per fan-out Developer child, constructed `(role, ledger, *, clear_at, keep_turns)` and
    registered by `roles/factory.py::build_developer` after `RoleHistoryRepair` when `story is not None`
    - the repair walks the history first, this rewrites it second, and the Agent deep-copies
    `agent.messages` into the request after both (`event_loop.py:543`), so a clearing here reaches the
    wire. `clear_at <= 0` is off: both callbacks return at once and the history is never touched, which
    is the default (`Settings.child_context_clear_at = 0`).

    **Two events, one decision.** `AfterModelCallEvent` is where the size is read: the SDK attaches the
    call's own `usage` to the assistant message before the hook fires (`event_loop.py:585-598`,
    `stop_response.message["metadata"]["usage"]`), and `activity.context_tokens` of it is the prompt
    this call sent - the same arithmetic `RoleActivityRecorder` records as `model`/`context`. When a
    message carries no usage (a provider that attaches none, the stand-ins in the tests), the size is
    the delta of `agent.event_loop_metrics.accumulated_usage` against the last observation, which is the
    recorder's reader and one call behind (the SDK accumulates after the hooks ran, `event_loop.py:652`).
    `BeforeModelCallEvent` is where the decision is taken, because that is the last moment before the
    history is copied into the request.

    **A step, not a rolling window.** The first request after the size
    reached `clear_at` is cleared; the next ones are not, however large, until an observation **below**
    the threshold re-arms the hook and the size reaches it again. Clearing an old message moves the
    prompt-cache boundary to that message, so every clearing is paid once in cache writes; a rolling
    window would pay it on every turn.
    A crossing is armed again only by a fall below the threshold, not by the clearing itself, so a
    history whose remaining results are all protected is attempted once per crossing rather than on
    every call.

    **The event is written only when something was cleared** - `RoleHistoryRepair`'s posture: a
    `cleared` line with `results: 0` would assert an action that did not happen. The size that
    triggered it rides along as `context_tokens`, so a reader can line the clearing up with the
    `model`/`context` events around it.

    **Never raises.** Both callbacks are wrapped whole: a hook on the path of a paid model call that
    raises loses the run (`strands/hooks/registry.py` catches only `InterruptException`), and a bound
    on the context is worth less than the run it bounds. `log_audit_event` swallows its own failures
    and writes nothing for a `ledger` of `None`, so a ledger-less child is still cleared.
    """

    def __init__(
        self, role: str, ledger: RunLedger | None, *, clear_at: int, keep_turns: int
    ) -> None:
        self.role = role
        self.ledger = ledger
        self.clear_at = int(clear_at)
        self.keep_turns = max(int(keep_turns), 1)
        #: The prompt size of the last model call observed, in tokens; 0 until one was.
        self._last_size = 0
        #: The cumulative `context_tokens` as last read off `accumulated_usage` (the fallback reader).
        self._accumulated = 0
        #: True once this crossing has been cleared; reset by an observation below `clear_at`.
        self._cleared_this_crossing = False

    def register_hooks(self, registry: HookRegistry, **kwargs: Any) -> None:
        registry.add_callback(AfterModelCallEvent, self._after_model_call)
        registry.add_callback(BeforeModelCallEvent, self._before_model_call)

    def _after_model_call(self, event: Any) -> None:
        """Remember this call's prompt size; re-arm when it is below the threshold. Never raises."""
        try:
            if self.clear_at <= 0:
                return
            size = self._size_of(event)
            if size is None:
                return
            self._last_size = size
            if size < self.clear_at:
                self._cleared_this_crossing = False
        except Exception:  # noqa: BLE001 - a lost observation must not become a lost run
            return

    def _before_model_call(self, event: Any) -> None:
        """Clear once when the last size reached the threshold and this crossing is still armed."""
        try:
            if self.clear_at <= 0 or self._cleared_this_crossing or self._last_size < self.clear_at:
                return
            messages = getattr(getattr(event, "agent", None), "messages", None)
            if not isinstance(messages, list):
                return  # an event without a history consumes nothing: the crossing stays armed
            self._cleared_this_crossing = True
            report = clear_old_tool_results(messages, keep_turns=self.keep_turns)
            if report.results <= 0:
                return
            log_audit_event(
                self.ledger,
                {
                    "node": TRACE_NODE,
                    "phase": PHASE_CLEARED,
                    "role": self.role,
                    "context_tokens": self._last_size,
                    **report.as_dict(),
                },
            )
        except Exception:  # noqa: BLE001 - see the class docstring; losing a run is worse
            return

    def _size_of(self, event: Any) -> int | None:
        """The prompt size of the call `event` describes, or `None` when nothing readable says."""
        message = getattr(getattr(event, "stop_response", None), "message", None)
        metadata = message.get("metadata") if isinstance(message, dict) else None
        usage = metadata.get("usage") if isinstance(metadata, dict) else None
        if isinstance(usage, dict):
            size = context_tokens(usage)
            if size > 0:
                return size
        metrics = getattr(getattr(event, "agent", None), "event_loop_metrics", None)
        accumulated = getattr(metrics, "accumulated_usage", None)
        if not isinstance(accumulated, dict):
            return None
        total = context_tokens(accumulated)
        delta = total - self._accumulated
        self._accumulated = total
        return delta if delta > 0 else None
