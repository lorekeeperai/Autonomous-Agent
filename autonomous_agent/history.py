"""An orphaned `toolUse` in a role's own conversation history: detected, recorded, and repaired.

**What this exists for.** Bedrock refuses a request whose assistant message carries a `tool_use`
block that the next message does not answer with a matching `tool_result`:

    messages.44: `tool_use` ids were found without `tool_result` blocks immediately after:
    tooluse_Dy9KcqhFD8YS76ylX82IDb. Each `tool_use` block must have a corresponding `tool_result`
    block in the next message.

A role that dies there loses its deliverable, and the loss is **invisible in every other record the
run keeps**: tool attempts and results balance, `denied_tool_calls` is 0, live counters and trace
recount agree. This
module is the instrument that makes that visible, plus the repair that lets the call go out anyway.

**The mechanism** (against `strands-agents 1.52.0`):

1. On a well-behaved stream the forced structured-output re-call
   (`strands/event_loop/event_loop.py:365-385`, which appends "You must format the previous response
   as structured output." and calls the model again) is **clean**: zero orphans. Forced
   mode is not the cause. It is the *delivery mechanism*.
2. On a stream whose `messageStop` arrives before the final `contentBlockStop`,
   `handle_message_stop` (`streaming.py:359-381`) reads a content list that does not yet hold the
   `toolUse`, so it never overrides `end_turn` -> `tool_use`; the block is flushed into the message
   afterwards and **the tool is never dispatched**. The forced call then goes out with an assistant
   `toolUse` followed by the forced-mode prompt - two consecutive model calls in the trace, balanced
   tool counters, and no artifact.

**What the provider does with the shapes involved** (`us.anthropic.claude-opus-5` in `us-east-1`,
non-streaming `converse` calls carrying a `toolConfig` that declares only the output model, i.e. the
forced-structured-output shape):

1. `[user text][assistant toolUse][user text]` is refused with the `ValidationException` above.
2. **The provider's index names the message that *should* have carried the result, not the one holding
   the orphan**: an orphan at index 1 is reported as `messages.2`.
3. **Two adjacent `user` turns are accepted**, and so is the fully
   alternating form. That is the safety case for the repaired shape, and
   `repair_orphaned_tool_uses` is where it is spent.

**The bound:** one model, one region, one shape, one request,
non-streaming. Nothing above is a statement about any other model, and the fallback below stays.

**The corruption is in `agent.messages`, which is why a hook can act on it.** The chain is
`agent.messages` -> `copy.deepcopy` at `event_loop.py:543` ->
`streaming.py:522-534`'s normalise-and-whitelist -> `BedrockModel.format_request`: adjacency is
preserved, and neither index-shifting mechanism
(`_separate_tool_result_turns`, an empty message dropped) applies. Nothing between the stored
history and the wire adds, drops or moves a block.

**What a false positive would cost, and why one is unlikely.** Inserting a `toolResult` for a call
that *is* about to be answered would trade this 400 for a different one, so the check is deliberately
no stricter than the rule the provider states, and the two SDK paths that could plausibly present an
unanswered `toolUse` to this hook do not reach it: `event_loop.py:291` **skips the model call
entirely** when the latest message holds a `toolUse` (it dispatches the tools instead), and `:287`
replays a stored `tool_use_message` on an interrupt resume rather than calling the model. So in 1.52.0
an orphan that reaches a model call is one the loop has already walked past. Both are `elif`
branches of one `if`.

**What the repair does and does not buy.** It makes the failure survivable, not absent. It does not
stop a provider stream from disagreeing with itself, and it does **not** recover the artifact: the
repaired call still has to produce one, and the other outcome
is a `StructuredOutputException` with the same deliverable lost. Keeping a role out of forced
mode is not this module's job.

**Three properties are load-bearing, in descending order of how expensive it would be to lose them.**

- **Nothing here may raise.** These callbacks sit on the path of a paid model call, and Strands'
  `invoke_callbacks_async` catches exactly one exception type - `InterruptException`
  (`strands/hooks/registry.py:329-345`) - so anything else a callback throws propagates and turns a
  diagnostic failure into a lost run. Same rule `activity.py` states for its own hooks and
  `handoffs.py` for its writes: every entry point catches broadly and degrades to a trace event, or
  to `logger.debug` when even the trace is unwritable.
- **The trace events never use `phase == "exit"` and never `node == "guidance"`.** `trace.jsonl` has
  two other consumers that select by filter: `nodes/terminal.py::_joins` skips every event whose
  `phase` is not `"exit"` for the traceability matrix, and `_guidance_section` keeps only
  `node == "guidance"` for the provenance table. `activity.py::recount_events` ignores this module's
  events for the complementary reason - `"history"` is neither of the two `node` values it counts -
  so a synthesised `toolResult` **is not counted as a tool call** and a repair is not counted as a
  turn.
- **Silence is the normal case.** Nothing is written when a history is
  well-formed, so the log stays the size it was.

**Blast radius: nothing about what a role may reach changes.** No tool is granted, no allowlist
widens, no path check moves, no mount appears; `Guardrail.check_paths` and `check_tool_name` are
untouched. What this writes is one in-memory `toolResult` per orphan into the role's own conversation -
either as a new message or appended to the all-`toolResult` message already there, which is
`repair_orphaned_tool_uses`' whole subject - and one line into the run's own `trace.jsonl`. What it *is*
exposed to is a maintenance liability: `BeforeModelCallEvent._can_write` permits only `cancel`
(`strands/hooks/events.py:325-326`), so the repair reaches through `event.agent.messages` - an
**unsanctioned mutation of SDK state**, against a dependency `pyproject.toml:9` pins to no version at
all. Every line number in this docstring is a statement about 1.52.0 and about no other version.

**The sanctioned alternative is worse.** Setting `event.cancel` - the only write
the event permits - turns the call into a synthetic `end_turn` (`event_loop.py:501-525`), which on
this path re-enters the forced branch with `force_attempted` already true and raises
`StructuredOutputException`. That trades a provider 400 for a named halt and loses the same
deliverable, which is cosmetic.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from typing import Any, NamedTuple

from strands.hooks import BeforeModelCallEvent, HookProvider, HookRegistry

from autonomous_agent.activity import MAX_LIST_ITEMS, log_audit_event, truncate
from autonomous_agent.ledger import RunLedger

#: This module's `node` value in `trace.jsonl`. Deliberately not `"tool"` and not `"model"`: those
#: are what `activity.py::recount_events` counts, and a synthesised `toolResult` is not a tool call.
TRACE_NODE = "history"

#: The three phases. `malformed` is the observation
#: and is written **before** anything is changed, so a crash between the two leaves the finding on
#: disk; `repaired` is the action; `unrepaired` exists because "the repair did not happen" must be a
#: statement in the log rather than something a reader infers from a missing line.
PHASE_MALFORMED = "malformed"
PHASE_REPAIRED = "repaired"
PHASE_UNREPAIRED = "unrepaired"

#: How a synthesised result reached the message after the orphan, recorded per id in the `repaired`
#: event. Two values because two of the three neighbour shapes are repairable and the two repairs are
#: **not** interchangeable - see `repair_orphaned_tool_uses`: the wrong one *creates*
#: orphans. A folded result is deliberately not logged as an inserted one: `messages` grows by a message
#: in one case and not in the other, and a reader reconciling a length against this log must be able to
#: tell which happened.
MODE_INSERTED = "inserted"
MODE_FOLDED = "folded"

#: Why an orphan was left alone, recorded per id in the `unrepaired` event. `_REASON_DETAIL` turns the
#: set of reasons in one call into the event's human-readable `detail`, so the log carries both the
#: machine-comparable token and the sentence explaining it.
REASON_MIXED = "mixed_next_message"
REASON_OUT_OF_RANGE = "index_out_of_range"
REASON_UNUSABLE = "unusable_record"

_REASON_DETAIL = {
    REASON_MIXED: (
        "the message after the orphan carries toolResult blocks *and* conversation blocks, a turn "
        "Bedrock refuses in its own right - folding would add to an already-invalid turn and "
        "inserting would orphan the results it already holds, so neither repair is safe"
    ),
    REASON_OUT_OF_RANGE: (
        "the recorded orphan index is not a position in this message list, so there is nothing to "
        "repair adjacent to"
    ),
    REASON_UNUSABLE: (
        "the orphan record carried no usable index or toolUseId - the ids that were readable are in "
        "the malformed event, which is written first for exactly this reason"
    ),
}

#: What the message *after* an orphan looks like, which is what decides between folding and inserting.
#: Internal: the values never reach the log, and what does is a `MODE_`/`REASON_` above.
_SHAPE_NO_RESULT = "no_result"
_SHAPE_ONLY_RESULTS = "only_results"
_SHAPE_MIXED = "mixed"

#: What the model is told about a call whose result was synthesised here.
#:
#: **Every clause is chosen to be true whatever mechanism produced the orphan.** Under the known
#: one the tool was never dispatched, so "no result was recorded" understates it - but an orphan
#: arriving another way could in principle belong to a call that *did* run (`concurrent.py:80-86`
#: discards a whole batch's results when one sibling raises), and this text must not tell the model
#: that nothing happened when something might have. "Do not assume it succeeded" is the instruction
#: that is safe either way; a repaired run proceeding on a false premise is the one thing worse than
#: the 400 it avoids.
#:
#: It opens with the SDK's own wording (`strands/tools/_tool_helpers.py:19-30`
#: `generate_missing_tool_result_content` produces "Tool was interrupted.") so that a `grep` for
#: either finds both.
SYNTHESISED_RESULT_TEXT = (
    "Tool was interrupted: no result was recorded for this call. Do not assume it succeeded."
)

#: How much of a message's block list is recorded, and how much of one kind. Local and much tighter
#: than `activity.MAX_STRING_CHARS`/`MAX_LIST_ITEMS` because these strings are dict *keys* off the
#: provider's stream rather than a tool argument: the longest real one is `reasoningContent`, so 64
#: characters is already generous and 8 kinds already say what a message is. See `_block_kinds`.
MAX_BLOCK_KINDS = 8
MAX_BLOCK_KIND_CHARS = 64

#: The one place to report a failure once `trace.jsonl` itself is unwritable, exactly as
#: `handoffs.py` does it. A swallowed exception with no record anywhere would be worse than the
#: inconsistency.
logger = logging.getLogger(__name__)


def _content_blocks(message: Any) -> list[Any]:
    """One message's content blocks, or `[]` for anything that is not shaped like a message.

    Every access below goes through here, and that is the whole of this module's tolerance for a
    surprising shape: `agent.messages` is a plain `list` attribute (`strands/agent/agent.py:334`)
    that a caller can seed with anything, hooks upstream of this one may have rewritten it, and the
    SDK's own bookkeeping can go wrong.
    """
    if not isinstance(message, dict):
        return []
    content = message.get("content")
    return content if isinstance(content, list) else []


def _tool_uses(message: Any) -> list[tuple[str, str]]:
    """`(toolUseId, name)` for every `toolUse` block in `message`, in order.

    A block whose id is missing or not a string is **skipped, not reported**: a `toolResult` is
    matched to a `toolUse` by id, so a block without one cannot be given a partner and there is
    nothing here to repair. It is also a shape neither side produces - `streaming.py:307-316` drops a
    `toolUse` with no id or name from the message before it is appended, and Bedrock's own complaint
    names an id - so guessing at it would be inventing a case to handle.
    """
    uses: list[tuple[str, str]] = []
    for block in _content_blocks(message):
        if not isinstance(block, dict):
            continue
        use = block.get("toolUse")
        if not isinstance(use, dict):
            continue
        tool_use_id = use.get("toolUseId")
        if not isinstance(tool_use_id, str) or not tool_use_id:
            continue
        name = use.get("name")
        uses.append((tool_use_id, name if isinstance(name, str) else ""))
    return uses


def _tool_result_ids(message: Any) -> set[str]:
    """The `toolUseId` of every `toolResult` block in `message`."""
    ids: set[str] = set()
    for block in _content_blocks(message):
        if not isinstance(block, dict):
            continue
        result = block.get("toolResult")
        if not isinstance(result, dict):
            continue
        tool_use_id = result.get("toolUseId")
        if isinstance(tool_use_id, str):
            ids.add(tool_use_id)
    return ids


def _tool_result_shape(blocks: Sequence[Any]) -> str:
    """Classify one message's block list as carrying no `toolResult`, only `toolResult`s, or a mix.

    The three cases are the three repairs `repair_orphaned_tool_uses` has - insert, fold, decline - so
    this is where the safety of that choice is decided, and it is deliberately biased towards
    declining: anything it cannot recognise as *purely* tool results is `_SHAPE_MIXED`, because that is
    the one answer under which nothing is written.

    A block that carries `toolResult` **beside** another key counts as mixed even though a Bedrock
    `ContentBlock` is a one-key union: a shape neither side is supposed to produce is exactly the shape
    this module exists to cope with, and treating it as pure would fold results into a turn that also
    carries conversation blocks.
    """
    if not blocks:
        return _SHAPE_NO_RESULT
    carriers = [b for b in blocks if isinstance(b, dict) and "toolResult" in b]
    if not carriers:
        return _SHAPE_NO_RESULT
    if len(carriers) == len(blocks) and all(set(b) == {"toolResult"} for b in carriers):
        return _SHAPE_ONLY_RESULTS
    return _SHAPE_MIXED


def _block_kinds(message: Any) -> list[str]:
    """The block kinds of one message - `['toolUse']`, `['text']`, `['reasoningContent', 'text']`.

    Recorded for the message that *should* have carried the result: a neighbour reading `['text']`
    identifies the forced-mode
    prompt, and a neighbour reading `['toolResult']` means something else entirely.

    Bounded at the source rather than in `_loggable`, which trims only the top-level strings of a
    record: a content block is a dict whose keys come off the provider's stream, so both how many
    there are and how long each is are outside this product's control. The limits are deliberately
    far tighter than the log's general ones - the longest real kind is `reasoningContent` at 16
    characters, and a message with more than a handful of blocks has already told the reader what it
    is.
    """
    kinds: list[str] = []
    for block in _content_blocks(message):
        if isinstance(block, dict):
            kinds.extend(truncate(str(key), MAX_BLOCK_KIND_CHARS) for key in block)
        else:
            kinds.append(type(block).__name__)
        if len(kinds) >= MAX_BLOCK_KINDS:
            return kinds[:MAX_BLOCK_KINDS]
    return kinds


def _length(value: Any) -> int | None:
    """`len(value)`, or `None` when it has none. Never raises."""
    try:
        return len(value)
    except Exception:  # noqa: BLE001 - a history whose length cannot be read is still recorded
        return None


def find_orphaned_tool_uses(messages: Any) -> list[dict[str, Any]]:
    """Every `toolUse` in `messages` whose id is not answered in the **next** message.

    **Bedrock's rule, applied exactly as Bedrock words it** - "each `tool_use` block must have a
    corresponding `tool_result` block in the next message" - and deliberately no stricter. Being
    stricter is the dangerous direction here: a false positive makes the repair insert a duplicate
    `toolResult`, which trades this 400 for a different one. So the pairing is by id in the following
    message and nothing else is required of that message, not its role and not what else it carries.

    Returns one record per orphan, in message order, each holding the **raw** id (the repair builds a
    `toolResult` from it, so it must not be a truncated copy), the tool's name, and the neighbour it
    was checked against. Never raises: on an unexpected shape mid-walk it returns what it found so
    far, because a partial finding is still a finding and a partial repair can only ever add
    correctly-paired results.

    **The record is appended before it is enriched, and that ordering is load-bearing.**
    The neighbour fields come off objects nothing here controls, so
    reading them can throw - and a record built as one dict literal would lose the
    *whole* finding to such a throw, so the caller would write no `malformed` event at all.
    Appending first costs a hostile neighbour its `next_*` detail and keeps
    the id, which is the field the repair and a human both need. The residual: a throw still ends
    the walk, so orphans **after** it are not reported.

    Cost is one walk of the history per model call, bounded by the context window rather than by
    the run's length.
    """
    found: list[dict[str, Any]] = []
    # `str`/`bytes` are Sequences and would iterate character by character. Excluded first because
    # `agent.messages` being a string is exactly the sort of shape that reaches this module.
    if isinstance(messages, str | bytes) or not isinstance(messages, Sequence):
        return found
    try:
        total = len(messages)
        for index in range(total):
            uses = _tool_uses(messages[index])
            if not uses:
                continue
            has_next = index + 1 < total
            following = messages[index + 1] if has_next else None
            answered = _tool_result_ids(following)
            for tool_use_id, name in uses:
                if tool_use_id in answered:
                    continue
                # Appended first with the fields that cannot throw, then enriched in place with the
                # ones read off the neighbour. See the docstring.
                record: dict[str, Any] = {
                    "index": index,
                    "tool_use_id": tool_use_id,
                    "tool": name,
                    "next_index": index + 1 if has_next else None,
                }
                found.append(record)
                record["next_role"] = following.get("role") if isinstance(following, dict) else None
                record["next_blocks"] = _block_kinds(following)
    except Exception:  # noqa: BLE001 - see the docstring; a partial finding is still a finding
        return found
    return found


def synthesised_tool_result_blocks(tool_use_ids: Sequence[str]) -> list[dict[str, Any]]:
    """One error `toolResult` content block per id. **No tool produced these.**

    The repair has two destinations for the same blocks: they are either wrapped in a new `user`
    message and inserted, or
    appended to the all-`toolResult` message that already follows the orphan. One builder, so the two
    paths cannot drift into synthesising two different things.

    The shape is the SDK's own, and this is the precedent that matters most for the whole idea:
    `agent/agent.py:1576-1589` appends exactly this - via
    `tools/_tool_helpers.py:19-30 generate_missing_tool_result_content` - when an *invocation* starts
    on a message whose `toolUse` is unanswered. So synthesising an error result for an orphan is what
    Strands itself does. What it does not do is look for one **mid-loop**, before a model call it is
    about to make: that check runs once, at invocation start, only when `prompt is not None`, and only
    against `self.messages[-1]`. An orphan in the middle of the message list, in the middle of
    an invocation, is the gap this module covers.

    Rebuilt here rather than imported: `tools/_tool_helpers` is a private module of a dependency
    `pyproject.toml:9` pins to no version, so importing it puts a start-up `ImportError` between this
    product and every run, and the block is four lines. The text differs deliberately - see
    `SYNTHESISED_RESULT_TEXT`.

    `status: "error"` rather than `success`, because the truthful thing to tell the model is that the
    call did not deliver, and because a success-shaped result invites it to carry on as though the
    work were done.

    Nothing marks a block as synthesised. It could carry an extra key - `streaming.py:522-534`
    whitelists `role` and `content` on the *message*, so a marker inside a block would in fact reach
    the provider, which is worse than merely useless - and a reader is better served by the trace event
    that names the id. The marker lives in the log, and in this text.
    """
    return [
        {
            "toolResult": {
                "toolUseId": tool_use_id,
                "status": "error",
                "content": [{"text": SYNTHESISED_RESULT_TEXT}],
            }
        }
        for tool_use_id in tool_use_ids
    ]


def synthesised_tool_result_message(tool_use_ids: Sequence[str]) -> dict[str, Any]:
    """`synthesised_tool_result_blocks` wrapped in one `user` message, for the insertion path.

    `user` because that is the only role a `toolResult` may travel in, and one message for the whole
    batch because adjacency allows exactly one: a message holding two `toolUse` blocks is answered by
    one message holding both results (`event_loop.py:858-861` builds it that way).
    """
    return {"role": "user", "content": synthesised_tool_result_blocks(tool_use_ids)}


class RepairOutcome(NamedTuple):
    """What one repair pass did, split by whether it wrote anything.

    Two lists rather than one, because the hook writes a different trace phase for each and "the
    repair did not happen" must be a line in the log rather than an absence: `repaired` feeds the
    `repaired` event, `declined` feeds `unrepaired`. Every id the caller handed in lands in exactly one
    of them, so `len(repaired) + len(declined)` is the `malformed` event's `count` - which is the
    cheapest way for a reader to see that nothing was quietly dropped.

    Not a dict, and not JSON: it never reaches the log as-is. The records inside it do, which is why
    those are plain dicts.
    """

    repaired: list[dict[str, Any]]
    declined: list[dict[str, Any]]


def repair_orphaned_tool_uses(
    messages: list[Any], orphans: Iterable[dict[str, Any]]
) -> RepairOutcome:
    """Give each orphan a `toolResult` in the message *after* it - by folding into it, or inserting one.

    **Adjacency is the rule, so where the result lands is the whole design of this function.** Bedrock
    requires the result "in the next message", so a result appended at the end of the history
    repairs nothing: in the known shape the orphan is followed directly by the forced-mode prompt,
    so the result
    has to land *between* them. That is also why `agent._append_messages` is not used - it appends, it
    is `async`, and this callback is neither.

    **Which of the two is decided by the shape of the message that follows the orphan, and choosing
    wrongly creates orphans.** All three branches:

    - **It carries no `toolResult` at all** - the known shape, where the neighbour is the forced-mode
      prompt and `next_blocks` reads `['text']`, and the case where there is no next message at all:
      **insert** a new `user` message between the two. Safe by construction, which is the point of
      restricting insertion to this shape: a neighbour holding no `toolResult` has no pairing for the
      insertion to break, and inserting at `i+1` shifts every message from `i+1` on by one, so every
      *other* adjacent pair in the list stays adjacent.
    - **It carries nothing but `toolResult` blocks: fold** the missing results into it. Inserting here
      would create orphans: a batch answered only in part - which is exactly what
      `concurrent.py:80-86` produces, discarding a whole batch's results when one sibling raises - keeps
      the answers it *did* get in that next message, so an insertion pushes them one message further
      away and the ids that were correctly paired become the orphans, on every model call in turn.
      Folding has no adjacency problem - the results join the message that already answers
      their siblings, and no position moves.
    - **It mixes `toolResult` with conversation blocks: neither.** That turn is invalid in its own right
      - "Conversation blocks and tool result blocks cannot be provided in the same turn." - so folding
      would add to an already-broken message and inserting would orphan the results it holds. Left
      untouched and returned in `declined`, so the log says why rather than reporting a repair that
      made things worse.

    **The insertion leaves two adjacent `user` turns.**
    The provider accepts
    `[user text][assistant toolUse][user toolResult][user text]` and refuses the unrepaired shape.
    So the repair does **not** depend on
    `BedrockModel`'s own recovery for that error string (`models/bedrock.py:1172-1190` catches it,
    inserts a neutral assistant turn via `_separate_tool_result_turns`, `:698-723`, and resends once).
    That stays the fallback for a model which *does* reject two adjacent `user` turns, and the
    fully alternating shape it produces is accepted too.
    **The bound: one model (`us.anthropic.claude-opus-5`), one region (`us-east-1`),
    one shape, one non-streaming request.** A model that refuses it is a case this function relies on
    the SDK for.

    Mutates `messages` in place, because the request is built from `agent.messages` after this hook
    returns (`event_loop.py:494-499` fires the hook, `:543` deep-copies the list). That is also what
    makes idempotence a property rather than a check - but only for what it actually repaired:
    an orphan in `repaired` is paired in the stored history, so the next
    call finds nothing to repair for it and cannot write a second copy; an orphan in `declined` is
    re-detected and re-declined on every subsequent call, which costs one `malformed` and one
    `unrepaired` line per call and inserts **nothing**, so the history does not grow.

    May raise, unlike the detector - `_block_kinds` reads dict keys off the provider's stream - and the
    hook wraps it for that reason. Each id's mutation completes before the next begins, so a raise
    mid-walk leaves the earlier repairs applied and well-formed, and unreported.

    Returns a `RepairOutcome`, one record per id in each half: a repaired one carries the id, where the
    orphan sat, where the result landed and which `MODE_` put it there, a declined one carries the id,
    where the orphan sat and the `REASON_` it was left alone. `orphan_index` and `result_index` are
    named rather than reusing `index` because they are post-mutation positions while the `malformed`
    event's `index` is a pre-mutation one - one word doing both jobs across two events is how a log
    starts lying, and it is the same reason a folded result is not reported as an inserted one.
    """
    by_index: dict[int, list[str]] = {}
    declined: list[dict[str, Any]] = []
    for record in orphans:
        index = record.get("index") if isinstance(record, dict) else None
        tool_use_id = record.get("tool_use_id") if isinstance(record, dict) else None
        # `bool` is an `int` and `True` is not an index. Same rejection `activity._as_int` makes.
        # Counted as declined rather than skipped: a `repaired` event must not read `count: 0`
        # while every record was thrown away.
        if (
            isinstance(index, bool)
            or not isinstance(index, int)
            or not isinstance(tool_use_id, str)
            or not tool_use_id
        ):
            declined.append(
                {
                    "tool_use_id": tool_use_id if isinstance(tool_use_id, str) else None,
                    "reason": REASON_UNUSABLE,
                }
            )
            continue
        by_index.setdefault(index, []).append(tool_use_id)

    repaired: list[dict[str, Any]] = []
    # Ascending with a running offset, because every *insertion* shifts every later index by one. The
    # simpler-looking descending walk gets the mutation right and the *reported* indices wrong, since
    # a later insertion at a lower index moves a message already recorded as being somewhere.
    offset = 0
    for index in sorted(by_index):
        orphan_index = index + offset
        ids = by_index[index]
        if not 0 <= orphan_index < len(messages):
            declined.extend(
                {
                    "tool_use_id": tool_use_id,
                    "orphan_index": orphan_index,
                    "reason": REASON_OUT_OF_RANGE,
                }
                for tool_use_id in ids
            )
            continue
        result_index = orphan_index + 1
        following = messages[result_index] if result_index < len(messages) else None
        # The real block list when there is one, so `.extend` below reaches the stored message rather
        # than a copy of it.
        blocks = _content_blocks(following)
        shape = _tool_result_shape(blocks)
        if shape == _SHAPE_MIXED:
            # Described once for the whole batch and copied per record: `_block_kinds` is the one call
            # in this function that can raise, so calling it once keeps the failure ahead of every
            # record rather than part-way through them, and a list shared between records would be one
            # object two log lines could disagree about later.
            kinds = _block_kinds(following)
            declined.extend(
                {
                    "tool_use_id": tool_use_id,
                    "orphan_index": orphan_index,
                    "next_blocks": list(kinds),
                    "reason": REASON_MIXED,
                }
                for tool_use_id in ids
            )
            continue
        if shape == _SHAPE_ONLY_RESULTS:
            blocks.extend(synthesised_tool_result_blocks(ids))
            mode = MODE_FOLDED
        else:
            messages.insert(result_index, synthesised_tool_result_message(ids))
            # Only here. A fold adds no message, so bumping the offset for one would mis-report - and
            # mis-repair - every orphan after it.
            offset += 1
            mode = MODE_INSERTED
        repaired.extend(
            {
                "tool_use_id": tool_use_id,
                "orphan_index": orphan_index,
                "result_index": result_index,
                "mode": mode,
            }
            for tool_use_id in ids
        )
    return RepairOutcome(repaired, declined)


def _loggable(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The records as they go into `trace.jsonl`: strings bounded, the list capped.

    Bounded because the values are provider- and model-supplied - a `toolUseId` is 22 characters
    and a tool name is short, but neither is this module's to promise - and `truncate` is
    imported from `activity` rather than reimplemented so the log has one truncation marker.

    Capped at `MAX_LIST_ITEMS` with **no marker**: the event carries `count`, the true number found,
    so `count > len(orphans)` already says the list was cut. The raw records are what the repair
    reads; only this copy is trimmed.

    **One residual bound.** `activity._fit_to_budget` keeps a line
    under `MAX_EVENT_BYTES` by dropping `args`, and these events have no `args`, so the 8 KB budget is
    not enforceable for them. A real event is ~200 bytes; the worst case this trimming allows is 20
    orphans whose ids and names are 512 characters each, i.e. tens of KB on one line - which needs a
    provider emitting tool-use ids an order of magnitude longer than its own API produces (22
    characters) and names longer than Bedrock's 64-character limit permits. A bounded overrun
    on purpose: an oversize diagnostic beats a lost finding.
    """
    trimmed: list[dict[str, Any]] = []
    for record in records[:MAX_LIST_ITEMS]:
        trimmed.append(
            {
                key: truncate(value) if isinstance(value, str) else value
                for key, value in record.items()
            }
        )
    return trimmed


def _declined_detail(declined: Sequence[dict[str, Any]]) -> str:
    """The `unrepaired` event's human-readable reason: one sentence per distinct `REASON_`.

    Sorted, so two runs that declined for the same reasons produce the same line and a `grep` over a
    Sorted, so two runs that declined for the same reasons produce the same line.
    Deliberately **not** truncated as a whole: the sentences are this
    module's own and there are at most three of them, so the only value that could be unbounded is a
    reason string this module did not write - which is bounded on its own. The machine-comparable
    tokens stay per-record in `declined`; this field is for the human.
    """
    reasons = sorted({str(record.get("reason")) for record in declined})
    return "; ".join(_REASON_DETAIL.get(reason) or truncate(reason) for reason in reasons)


class RoleHistoryRepair(HookProvider):
    """Checks one role's conversation for an orphaned `toolUse` before every model call.

    One instance per role Agent, constructed `(role, ledger)` exactly like `RoleActivityRecorder` and
    registered beside it in `roles/factory.py`. It holds no state of its own for the same reason that
    one does not: the Agent is rebuilt from scratch on a resume and discarded when a run halts, so the
    record has to be the ledger's `trace.jsonl`.

    It observes `BeforeModelCallEvent`, which neither of the hooks it sits beside touches, so its
    position in that list is not load-bearing the way `RoleActivityRecorder`-before-`Guardrail` is.
    Two orderings that *are* worth knowing, both read out of the installed SDK: the hook fires at
    `event_loop.py:494-499` and the request is deep-copied from `agent.messages` at `:543`, so a
    repair here reaches the wire; and the Agent registers its `conversation_manager` as a
    `BeforeModelCallEvent` provider too (`agent/agent.py:500`), which could in principle trim
    messages after this runs - it is a no-op in this product's configuration (`per_turn=False`, no
    compression threshold) and if that ever changes, a trim after a repair is still a well-formed
    history minus messages, not an orphan.

    **A ledger-less role still gets the repair.** `log_audit_event` writes nothing when `ledger is
    None` (the dry-run path has no run directory), and surviving a malformed history is not something
    that should depend on being able to account for it. On every real run the ledger is present.
    """

    def __init__(self, role: str, ledger: RunLedger | None) -> None:
        self.role = role
        self.ledger = ledger

    def register_hooks(self, registry: HookRegistry, **kwargs: Any) -> None:
        registry.add_callback(BeforeModelCallEvent, self._before_model_call)

    def _note(self, phase: str, **fields: Any) -> None:
        """One line into the run's `trace.jsonl`. Never raises - `log_audit_event` swallows.

        `node`/`phase`/`role` lead, in that order, matching the events `activity.py` writes so every
        writer of this log reads as one file. A new event shape is checked against the log's
        **consumers**, listed in `activity.py`'s block.
        """
        log_audit_event(
            self.ledger, {"node": TRACE_NODE, "phase": phase, "role": self.role, **fields}
        )

    def _before_model_call(self, event: BeforeModelCallEvent) -> None:
        """Detect, record, repair - in that order, and never raise.

        The order is the point. The `malformed` event is written **before** the history is touched,
        so a failure in the repair cannot cost the finding; the repair is then wrapped on its own, so
        a failure in it is reported as `unrepaired` rather than inferred from a missing line; and the
        whole body is wrapped again, because a hook that raises on the path of a paid model call
        loses the run (`strands/hooks/registry.py:329-345` catches only `InterruptException`).

        **`repaired` is written only when something was**: a
        call whose every orphan record was rejected must not produce `{"phase":"repaired","count":0}` - a line
        asserting an action that did not happen, which is the one thing the third phase exists to
        prevent. The reachable case is a history whose only orphan has a mixed neighbour, which
        the repair declines. Both lines can appear for one call: a history with two orphaned messages
        can have one repaired and one declined, and `count` on the two events sums to the `malformed`
        one's, so a reader can see that no id went missing between observation and action.

        One asymmetry is deliberate: if the repair itself **raises**, `unrepaired` counts every orphan,
        including any it had already paired before it threw. The alternative is trusting a partial
        result out of a function that did not finish building it, and the count is a diagnostic while
        the history is the thing that matters - which the raise has left well-formed for those ids.

        Silence when the history is well-formed: no event, no counter, nothing. That is the normal
        case.
        """
        try:
            messages = getattr(getattr(event, "agent", None), "messages", None)
            orphans = find_orphaned_tool_uses(messages)
            if not orphans:
                return
            self._note(
                PHASE_MALFORMED,
                messages=_length(messages),
                count=len(orphans),
                orphans=_loggable(orphans),
            )
            # Detection reads any sequence; the repair has to write into the history, so it needs the
            # real list. A tuple here is not a corrupt history, it is a caller that seeded the Agent
            # with one - reported rather than worked around, because silently copying the messages into
            # a new list would repair a history the Agent does not use.
            if not isinstance(messages, list):
                self._note(
                    PHASE_UNREPAIRED,
                    count=len(orphans),
                    detail=(
                        f"agent.messages is a {type(messages).__name__}, not a list, "
                        "so nothing can be written into it"
                    ),
                )
                return
            try:
                outcome = repair_orphaned_tool_uses(messages, orphans)
            except Exception as exc:  # noqa: BLE001 - the finding is already recorded; report why
                self._note(
                    PHASE_UNREPAIRED,
                    count=len(orphans),
                    detail=truncate(f"{type(exc).__name__}: {exc}"),
                )
                return
            if outcome.repaired:
                self._note(
                    PHASE_REPAIRED,
                    count=len(outcome.repaired),
                    # **The one field a reader must not miss.** These `toolResult`s were manufactured
                    # here; no tool ran, no tool was asked to, and `recount_events` does not count
                    # them.
                    synthesised=True,
                    text=SYNTHESISED_RESULT_TEXT,
                    # Named `results` and not `inserted`: a folded result is not
                    # inserted, and the per-record `mode` is what says which happened.
                    results=_loggable(outcome.repaired),
                )
            if outcome.declined:
                self._note(
                    PHASE_UNREPAIRED,
                    count=len(outcome.declined),
                    detail=_declined_detail(outcome.declined),
                    declined=_loggable(outcome.declined),
                )
        # See the module docstring: this must never raise. No `noqa` needed - BLE001 exempts a blind
        # except that logs.
        except Exception:
            logger.debug("history check failed for role %r", self.role, exc_info=True)
