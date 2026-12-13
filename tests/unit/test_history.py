"""An orphaned `toolUse` must be seen, recorded, and repaired before the request goes out.

The failure under test is a provider 400 -

    messages.44: `tool_use` ids were found without `tool_result` blocks immediately after:
    tooluse_Dy9KcqhFD8YS76ylX82IDb.

- which costs the role its deliverable and is invisible in every counter a run keeps (as many tool
results as attempts, 0 denials).

**What these tests can prove.** `test_the_stream_shape_that_killed_b5_...` drives a **real**
`strands.Agent` - real event loop, real hook registry, real `StructuredOutputContext`, this repo's
real `Guardrail` and `RoleActivityRecorder` - through the one stream shape that produces it:
a `messageStop` arriving before the
final `contentBlockStop`, which leaves an assistant `toolUse` in the stored history under a stop
reason of `end_turn`, never dispatched, and sends it on the forced structured-output re-call. The
same test asserts, with the hook removed, that the provider really is handed an unmatched `toolUse` -
so the assertion that it is *not* handed one with the hook in place is falsifiable rather than
decorative. A check which can only ever produce one value is a defect rather than an observation.

**What the provider accepts.** Bedrock refuses the orphaned shape with a `ValidationException` and
accepts both the shape the repair produces and the SDK's separated fallback, so `_unpaired` below
restates a rule the provider applies, and the two adjacent `user` turns the repair leaves behind
are acceptable to it.

**What these tests cannot prove, stated plainly.**

- **No test here reproduces a real 400**: the tests imitate
  the *shape* the provider rejects, checked against the rule the provider's own error states ("each
  `tool_use` block must have a corresponding `tool_result` block in the next message"). Nothing in this
  file calls Bedrock. `BedrockModel.format_request` carries the shape through unaltered.
- **Detection and repair are tested separately.** The repair section exercises all three shapes
  of the message that follows an orphan, because that message is what the repair branches on.
- **The one thing the repair provably does not do is recover the deliverable.** The scripted forced
  call here answers in prose, so the run ends in `StructuredOutputException` - asserted, and
  the honest statement of what a repair buys: the failure becomes visible and survivable, not absent.
- **The model provider is a stand-in, and it is the only one.** That is the seam this suite is allowed
  to fake, because it is the process boundary; the hook, the messages, the event loop and the hooks
  beside it are all the shipped objects. A test that constructed the message list by hand and called
  the callback directly would have passed against a hook registered on the wrong event, or on no
  event at all - which is why the shape tests below are the *companions* of the scripted one and not
  a substitute for it.
"""

from __future__ import annotations

import copy
import json
import pathlib
from collections.abc import AsyncIterable
from types import SimpleNamespace
from typing import Any

import pytest
from strands import Agent, tool
from strands.models.model import Model
from strands.types.exceptions import StructuredOutputException

from autonomous_agent.activity import ACTIVITY_KEY, RoleActivityRecorder, recount_events
from autonomous_agent.contracts import TaskPlan
from autonomous_agent.grounding.lorekeeper import LOREKEEPER_READ_TOOLS
from autonomous_agent.guardrails.hooks import Guardrail
from autonomous_agent.history import (
    MODE_FOLDED,
    MODE_INSERTED,
    PHASE_MALFORMED,
    PHASE_REPAIRED,
    PHASE_UNREPAIRED,
    REASON_MIXED,
    REASON_OUT_OF_RANGE,
    REASON_UNUSABLE,
    SYNTHESISED_RESULT_TEXT,
    TRACE_NODE,
    RoleHistoryRepair,
    find_orphaned_tool_uses,
    repair_orphaned_tool_uses,
    synthesised_tool_result_message,
)
from autonomous_agent.ledger import read_trace
from autonomous_agent.roles.factory import developer_allowed_tools
from tests.unit.role_factory_source import hook_lists

#: The tool-use id of the provider's error message. Used verbatim so a reader of a failure
#: here lands on the same string the provider named.
B5_ORPHAN_ID = "tooluse_Dy9KcqhFD8YS76ylX82IDb"


# --------------------------------------------------------------------------------------------
# Helpers: a message history, and Bedrock's rule applied to one.
# --------------------------------------------------------------------------------------------


def _use(tool_use_id: str, name: str = "file_editor") -> dict[str, Any]:
    return {"toolUse": {"toolUseId": tool_use_id, "name": name, "input": {"path": "a.py"}}}


def _result(tool_use_id: str) -> dict[str, Any]:
    return {"toolResult": {"toolUseId": tool_use_id, "status": "success", "content": []}}


def _text(text: str = "hello") -> dict[str, Any]:
    return {"text": text}


def _assistant(*blocks: dict[str, Any]) -> dict[str, Any]:
    return {"role": "assistant", "content": list(blocks)}


def _user(*blocks: dict[str, Any]) -> dict[str, Any]:
    return {"role": "user", "content": list(blocks)}


def _unpaired(messages: list[dict[str, Any]]) -> list[str]:
    """Bedrock's rule, restated independently of the code under test.

    Deliberately a second implementation rather than a call to `find_orphaned_tool_uses`: a test that
    checks a function against itself checks nothing. Written the way the provider words it - a
    `toolResult` in the *next* message, not anywhere in the list.
    """
    missing: list[str] = []
    for index, message in enumerate(messages):
        ids = [b["toolUse"]["toolUseId"] for b in message.get("content", []) if "toolUse" in b]
        following = messages[index + 1] if index + 1 < len(messages) else {"content": []}
        answered = {
            b["toolResult"]["toolUseId"] for b in following.get("content", []) if "toolResult" in b
        }
        missing.extend(i for i in ids if i not in answered)
    return missing


def _run_ledger(tmp_path: pathlib.Path) -> dict[str, Any]:
    """The minimum a ledger needs for `append_trace`: a `run_dir` that exists."""
    (tmp_path / "run").mkdir(exist_ok=True)
    return {"run_dir": str(tmp_path / "run")}


def _history_events(ledger: dict[str, Any]) -> list[dict[str, Any]]:
    return [e for e in read_trace(ledger) if e.get("node") == TRACE_NODE]


def _fire(hook: RoleHistoryRepair, messages: Any) -> None:
    """Invoke the callback the way Strands does: with an event carrying the agent.

    `SimpleNamespace` because a `BeforeModelCallEvent` needs a real `Agent` to construct and this
    part of the file is about the walk over the message list. The scripted test at the end of the
    file is what proves the callback is wired to the event at all.
    """
    hook._before_model_call(SimpleNamespace(agent=SimpleNamespace(messages=messages)))


# --------------------------------------------------------------------------------------------
# The walk: what counts as an orphan, and what must not.
# --------------------------------------------------------------------------------------------


def test_a_tool_use_with_no_result_in_the_next_message_is_found() -> None:
    """The orphan sits mid-list with the forced-mode prompt already after it.

    Which is why "append a result at the end" is not the repair - the rule is adjacency.
    """
    messages = [
        _user(_text("build it")),
        _assistant(_use("tooluse_001")),
        _user(_result("tooluse_001")),
        _assistant(_text("all done")),
        _assistant(_use(B5_ORPHAN_ID)),
        _user(_text("You must format the previous response as structured output.")),
    ]
    found = find_orphaned_tool_uses(messages)
    assert [o["tool_use_id"] for o in found] == [B5_ORPHAN_ID]
    assert found[0]["index"] == 4
    assert found[0]["next_index"] == 5
    assert found[0]["next_role"] == "user"
    assert found[0]["next_blocks"] == ["text"], "the neighbour that should have carried the result"
    assert found[0]["tool"] == "file_editor"


def test_a_well_formed_history_yields_nothing_however_long() -> None:
    """The negative half, and the reason the positive half means anything.

    Includes a two-`toolUse` assistant message paired with one two-`toolResult` user message, which
    is how a concurrent tool cycle really looks (`event_loop.py:858-861` builds one message for the
    whole batch) and the shape an adjacency check is most likely to get wrong.
    """
    messages = [
        _user(_text("go")),
        _assistant(_use("tooluse_001"), _use("tooluse_002")),
        _user(_result("tooluse_001"), _result("tooluse_002")),
        _assistant({"reasoningContent": {}}, _use("tooluse_003")),
        _user(_result("tooluse_003")),
        _assistant(_text("done")),
    ]
    assert find_orphaned_tool_uses(messages) == []
    assert _unpaired(messages) == []


def test_a_result_two_messages_later_is_still_an_orphan() -> None:
    """ "In the next message" is the rule, and a set-membership check would pass this."""
    messages = [
        _assistant(_use("tooluse_001")),
        _user(_text("interrupting text")),
        _user(_result("tooluse_001")),
    ]
    assert [o["tool_use_id"] for o in find_orphaned_tool_uses(messages)] == ["tooluse_001"]


def test_a_partially_answered_batch_reports_only_the_missing_id() -> None:
    """`concurrent.py:80-86` discards a whole batch's results when one sibling raises.

    The mirror image is a batch where only some ids come back, and the repair must synthesise a
    result for exactly the ones that did not - a duplicate `toolResult` for an answered call trades
    this 400 for a different one.

    Detection only. The repair on this same shape is
    `test_a_partially_answered_batch_is_folded_into_the_message_that_answered_the_rest`.
    """
    messages = [
        _assistant(_use("tooluse_005"), _use("tooluse_006")),
        _user(_result("tooluse_005")),
    ]
    assert [o["tool_use_id"] for o in find_orphaned_tool_uses(messages)] == ["tooluse_006"]


def test_a_trailing_tool_use_is_found_even_with_no_next_message() -> None:
    """A `GuardrailViolation` from `BeforeToolCallEvent` kills the invocation
    with the `toolUse` message last and nothing after it (`_executor.py:168-170`, outside its own
    `try`). Unreachable through a model call in 1.52.0 - `event_loop.py:291` dispatches tools instead
    of calling the model when the latest message holds a `toolUse` - and recorded here because the
    walk must not depend on that remaining true.
    """
    messages = [_assistant(_use("tooluse_005"), _use("tooluse_006"))]
    found = find_orphaned_tool_uses(messages)
    assert [o["tool_use_id"] for o in found] == ["tooluse_005", "tooluse_006"]
    assert found[0]["next_index"] is None and found[0]["next_blocks"] == []


@pytest.mark.parametrize(
    "messages",
    [
        None,
        "not a list at all",
        b"bytes",
        42,
        [],
        [None, 3, "x"],
        [{"role": "assistant"}],
        [{"role": "assistant", "content": "not a list"}],
        [{"role": "assistant", "content": [None, 7, "x"]}],
        [{"role": "assistant", "content": [{"toolUse": "not a dict"}]}],
        [{"role": "assistant", "content": [{"toolUse": {}}]}],
        [{"role": "assistant", "content": [{"toolUse": {"toolUseId": None}}]}],
        [{"content": [_use("x")]}, {"content": [{"toolResult": "not a dict"}]}],
        [{"content": [_use("x")]}, "the next message is not a message"],
    ],
)
def test_a_surprising_shape_never_raises(messages: Any) -> None:
    """`agent.messages` is a plain list attribute (`agent/agent.py:334`) a caller can seed with
    anything, an upstream hook may have rewritten it, and the *reason this code exists* is that the
    SDK's own bookkeeping can go wrong. A walker that raised here would sit on the path of a paid
    model call and turn a diagnostic into a lost run.
    """
    assert isinstance(find_orphaned_tool_uses(messages), list)


def test_a_tool_use_with_no_id_is_skipped_rather_than_reported() -> None:
    """There is nothing to pair it with: a `toolResult` is matched by id.

    `streaming.py:307-316` drops such a block before the message is appended, and Bedrock's error
    names an id - so this is a shape neither side produces, and inventing a repair for it would mean
    inserting a `toolResult` that answers nothing.
    """
    messages = [{"role": "assistant", "content": [{"toolUse": {"name": "file_editor"}}]}]
    assert find_orphaned_tool_uses(messages) == []


class _KeyThatCannotBeStringified:
    """A content-block key whose `str()` throws - `_block_kinds` stringifies every key it finds.

    `__str__` only, deliberately: a raising `__repr__` would break pytest's own failure rendering, and
    the read under test is `str(key)`.
    """

    def __str__(self) -> str:
        raise RuntimeError("this key cannot be rendered")


class _MessageThatRefusesItsRole(dict[str, Any]):
    """A message whose `.get("role")` throws while `.get("content")` works.

    A `dict` subclass so `isinstance(message, dict)` still holds, i.e. the enrichment really does take
    the branch that reads the role. Nothing produces this; it is the narrowest object that isolates
    the read of the role.
    """

    def get(self, key: Any, default: Any = None) -> Any:
        if key == "role":
            raise RuntimeError("this message will not say what role it is")
        return super().get(key, default)


@pytest.mark.parametrize(
    ("following", "kept", "lost"),
    [
        (
            {"role": "user", "content": [{_KeyThatCannotBeStringified(): 1}]},
            {"index", "tool_use_id", "tool", "next_index", "next_role"},
            {"next_blocks"},
        ),
        (
            _MessageThatRefusesItsRole(content=[_text("forced")]),
            {"index", "tool_use_id", "tool", "next_index"},
            {"next_role", "next_blocks"},
        ),
    ],
    ids=["hostile-block-key", "hostile-message-get"],
)
def test_a_neighbour_that_cannot_be_described_costs_the_detail_and_not_the_finding(
    following: Any, kept: set[str], lost: set[str]
) -> None:
    """The record is appended before it is enriched, so a throw costs the `next_*` fields only.

    Both neighbours here throw while being *described*, not while being checked for results. Were
    the record built as one dict literal, the throw would discard the whole record, the caller
    would see an empty list, and no `malformed` event would be written at all: an orphan would go
    unrecorded because a *diagnostic* field could not be computed. A partial finding is still a
    finding.
    """
    found = find_orphaned_tool_uses([_assistant(_use(B5_ORPHAN_ID)), following])

    assert len(found) == 1, "the finding survived"
    assert found[0]["tool_use_id"] == B5_ORPHAN_ID, "and it still names the id the repair needs"
    assert kept <= set(found[0]) and not (lost & set(found[0]))


def test_a_hostile_neighbour_is_still_recorded_and_still_repaired(tmp_path: pathlib.Path) -> None:
    """Through the hook: the partial finding reaches `trace.jsonl` and the repair still runs.

    The two halves are asserted together because the value of appending first is not the tidy record -
    it is that the run survives *and* leaves evidence. A neighbour whose blocks cannot be named still
    carries no `toolResult`, so it is the measured shape and the synthesised result is inserted.
    """
    ledger = _run_ledger(tmp_path)
    messages = [
        _assistant(_use(B5_ORPHAN_ID)),
        {"role": "user", "content": [{_KeyThatCannotBeStringified(): 1}]},
    ]
    _fire(RoleHistoryRepair("developer", ledger), messages)

    events = _history_events(ledger)
    assert [e["phase"] for e in events] == [PHASE_MALFORMED, PHASE_REPAIRED]
    assert events[0]["orphans"] == [
        {
            "index": 0,
            "tool_use_id": B5_ORPHAN_ID,
            "tool": "file_editor",
            "next_index": 1,
            "next_role": "user",
        }
    ], "everything up to the field that threw"
    assert events[1]["results"][0]["mode"] == MODE_INSERTED
    assert _unpaired(messages) == [] and len(messages) == 3


# --------------------------------------------------------------------------------------------
# The repair: a synthesised result, adjacent, labelled, and idempotent.
# --------------------------------------------------------------------------------------------


def test_the_repaired_history_satisfies_the_pairing_rule() -> None:
    messages = [
        _user(_text("build it")),
        _assistant(_use("tooluse_001")),
        _user(_result("tooluse_001")),
        _assistant(_use(B5_ORPHAN_ID)),
        _user(_text("You must format the previous response as structured output.")),
    ]
    assert _unpaired(messages) == [B5_ORPHAN_ID], "the shape the provider rejected"

    outcome = repair_orphaned_tool_uses(messages, find_orphaned_tool_uses(messages))

    assert _unpaired(messages) == [], "every tool_use now has its result in the NEXT message"
    assert len(messages) == 6, "one message inserted, none replaced"
    assert messages[4] == synthesised_tool_result_message([B5_ORPHAN_ID])
    assert messages[5]["content"] == [
        _text("You must format the previous response as structured output.")
    ], "the forced-mode prompt is still last, and untouched"
    assert outcome.repaired == [
        {
            "tool_use_id": B5_ORPHAN_ID,
            "orphan_index": 3,
            "result_index": 4,
            "mode": MODE_INSERTED,
        },
    ], "the neighbour carries no toolResult, so a message is added between the two"
    assert outcome.declined == []


def test_the_synthesised_result_is_an_error_and_says_it_produced_nothing() -> None:
    """The text goes to the model, so it has to be true under any mechanism that orphans a call.

    Under the measured one the tool was never dispatched; another route could in principle orphan a
    call that *did* run, so the wording says only that no result was recorded and tells the model not
    to assume success. A repaired run proceeding on a false premise is worse than the 400 it avoids.
    """
    message = synthesised_tool_result_message(["tooluse_001"])
    assert message["role"] == "user"
    result = message["content"][0]["toolResult"]
    assert result["toolUseId"] == "tooluse_001"
    assert result["status"] == "error", "a success-shaped result invites the model to carry on"
    assert result["content"] == [{"text": SYNTHESISED_RESULT_TEXT}]
    assert "Tool was interrupted" in SYNTHESISED_RESULT_TEXT, (
        "shares the SDK's own wording (`tools/_tool_helpers.py:19-30`) so a grep for either "
        "finds both"
    )
    assert "Do not assume it succeeded" in SYNTHESISED_RESULT_TEXT


def test_one_message_with_two_orphans_gets_one_two_block_result() -> None:
    """The batch shape again, from the repair's side: two `toolUse` blocks in one assistant message
    are answered by one user message carrying both results, because that is what adjacency allows.
    """
    messages = [_assistant(_use("tooluse_005"), _use("tooluse_006")), _user(_text("next"))]
    repair_orphaned_tool_uses(messages, find_orphaned_tool_uses(messages))
    assert len(messages) == 3
    assert [b["toolResult"]["toolUseId"] for b in messages[1]["content"]] == [
        "tooluse_005",
        "tooluse_006",
    ]
    assert _unpaired(messages) == []


def test_two_orphaned_messages_are_both_repaired_and_the_indices_reported_are_final() -> None:
    """Every insertion shifts every later index by one, which is why the walk carries an offset.

    Not a shape anything has produced - it is here because the descending-order implementation gets
    the mutation right and the *reported* positions wrong, and a log that misreports where it wrote
    is worse than one that says nothing.
    """
    messages = [
        _assistant(_use("tooluse_001")),
        _user(_text("a")),
        _assistant(_use("tooluse_002")),
        _user(_text("b")),
    ]
    outcome = repair_orphaned_tool_uses(messages, find_orphaned_tool_uses(messages))
    assert _unpaired(messages) == []
    assert [(m["role"], next(iter(m["content"][0]))) for m in messages] == [
        ("assistant", "toolUse"),
        ("user", "toolResult"),
        ("user", "text"),
        ("assistant", "toolUse"),
        ("user", "toolResult"),
        ("user", "text"),
    ]
    assert outcome.repaired == [
        {
            "tool_use_id": "tooluse_001",
            "orphan_index": 0,
            "result_index": 1,
            "mode": MODE_INSERTED,
        },
        {
            "tool_use_id": "tooluse_002",
            "orphan_index": 3,
            "result_index": 4,
            "mode": MODE_INSERTED,
        },
    ]


def test_a_second_call_finds_nothing_left_to_repair() -> None:
    """Idempotence, and it is a property of mutating the real list rather than a check.

    The hook fires once per model call, and the loop makes several: a repair that left the history
    unchanged - or that worked on a copy - would insert a fresh synthesised result on every call for
    the rest of the role's run.
    """
    messages = [_assistant(_use(B5_ORPHAN_ID)), _user(_text("forced"))]
    repair_orphaned_tool_uses(messages, find_orphaned_tool_uses(messages))
    assert find_orphaned_tool_uses(messages) == []
    assert repair_orphaned_tool_uses(messages, find_orphaned_tool_uses(messages)) == ([], [])
    assert len(messages) == 3


def test_a_partially_answered_batch_is_folded_into_the_message_that_answered_the_rest() -> None:
    """A partially answered batch is folded: inserting here would make orphans.

    A batch answered only
    in part keeps the answers it *did* get in the message after the orphan, so an insertion would push
    them one message further away and the correctly-paired id would become the orphan. `[tooluse_B]`
    before the repair, `[tooluse_A]` after it, `[tooluse_B]` after a second pass - oscillating forever,
    adding a message and a `{"phase":"repaired","synthesised":true}` line per model call while every
    request still carried the same 400 the repair exists to avoid.

    Folding has no adjacency problem: the synthesised result joins the message that already answers its
    sibling. Nothing is inserted, so the history does not grow, and the second pass finds nothing.
    """
    messages = [
        _assistant(_use("tooluse_A"), _use("tooluse_B")),
        _user(_result("tooluse_A")),
    ]
    assert _unpaired(messages) == ["tooluse_B"], "the batch shape `concurrent.py:80-86` produces"

    outcome = repair_orphaned_tool_uses(messages, find_orphaned_tool_uses(messages))

    assert _unpaired(messages) == [], "and NOT ['tooluse_A'], which is what inserting produced"
    assert len(messages) == 2, "folded, so no message was added"
    assert [b["toolResult"]["toolUseId"] for b in messages[1]["content"]] == [
        "tooluse_A",
        "tooluse_B",
    ], "the real result first, the synthesised one appended after it"
    assert messages[1]["content"][1]["toolResult"]["status"] == "error"
    assert messages[1]["content"][0]["toolResult"]["status"] == "success", "not overwritten"
    assert outcome.repaired == [
        {"tool_use_id": "tooluse_B", "orphan_index": 0, "result_index": 1, "mode": MODE_FOLDED}
    ]
    assert outcome.declined == []

    assert find_orphaned_tool_uses(messages) == [], "true idempotence, not an oscillation"
    assert repair_orphaned_tool_uses(messages, find_orphaned_tool_uses(messages)) == ([], [])
    assert _unpaired(messages) == [] and len(messages) == 2


def test_a_next_message_mixing_results_with_prose_is_declined_rather_than_made_worse() -> None:
    """The third shape, and the only one where the answer is "do nothing".

    That turn is invalid in its own right - "Conversation blocks and tool result blocks cannot be
    provided in the same turn." - so folding would add to an already-broken message and inserting would
    orphan the results it holds. Declined, with the reason in the record,
    because a repair that makes a request worse is not a repair.
    """
    messages = [
        _assistant(_use("tooluse_A"), _use("tooluse_B")),
        _user(_result("tooluse_A"), _text("and here is some prose")),
    ]
    before = copy.deepcopy(messages)

    outcome = repair_orphaned_tool_uses(messages, find_orphaned_tool_uses(messages))

    assert outcome.repaired == []
    assert outcome.declined == [
        {
            "tool_use_id": "tooluse_B",
            "orphan_index": 0,
            "next_blocks": ["toolResult", "text"],
            "reason": REASON_MIXED,
        }
    ]
    assert messages == before, "untouched: neither folded into nor inserted after"
    assert _unpaired(messages) == ["tooluse_B"], "still malformed, and honestly reported as such"


def test_an_orphan_record_the_repair_cannot_use_is_declined_rather_than_dropped() -> None:
    """Every id handed in comes back in exactly one list, which is what makes the counts reconcilable.

    The records here cannot come from `find_orphaned_tool_uses` - it never emits a non-dict, a `True`
    index or an index past the end - so this is the repair validating its input, which it must, because
    an orphan list is the one argument it takes. Skipping them silently would let the caller
    write `{"phase":"repaired","count":0}`: a line asserting an action that did not happen.
    """
    messages = [_assistant(_use("tooluse_A")), _user(_text("forced"))]
    outcome = repair_orphaned_tool_uses(
        messages,
        [
            None,  # type: ignore[list-item]
            {"index": True, "tool_use_id": "tooluse_bool"},
            {"index": 0},
            {"index": 0, "tool_use_id": ""},
            {"index": 9, "tool_use_id": "tooluse_far"},
        ],
    )

    assert outcome.repaired == [], "nothing was written, so nothing is reported as written"
    assert [r["reason"] for r in outcome.declined] == [
        REASON_UNUSABLE,
        REASON_UNUSABLE,
        REASON_UNUSABLE,
        REASON_UNUSABLE,
        REASON_OUT_OF_RANGE,
    ]
    assert outcome.declined[1]["tool_use_id"] == "tooluse_bool", "a readable id is still named"
    assert outcome.declined[-1] == {
        "tool_use_id": "tooluse_far",
        "orphan_index": 9,
        "reason": REASON_OUT_OF_RANGE,
    }
    assert len(messages) == 2, "and the history is untouched"


# --------------------------------------------------------------------------------------------
# The hook: what lands in `trace.jsonl`, and that nothing lands anywhere else.
# --------------------------------------------------------------------------------------------


def test_the_hook_records_the_role_the_index_and_the_id(tmp_path: pathlib.Path) -> None:
    """The minimum a human needs to act on an orphan: the role, the index and the id."""
    ledger = _run_ledger(tmp_path)
    messages = [_assistant(_use(B5_ORPHAN_ID)), _user(_text("forced"))]
    _fire(RoleHistoryRepair("developer", ledger), messages)

    events = _history_events(ledger)
    assert [e["phase"] for e in events] == [PHASE_MALFORMED, PHASE_REPAIRED], (
        "the finding is written before the history is touched, so a failure in the repair "
        "cannot cost the finding"
    )
    malformed, repaired = events
    assert malformed["role"] == "developer"
    assert malformed["count"] == 1
    assert malformed["messages"] == 2, "the length before the repair"
    assert malformed["orphans"] == [
        {
            "index": 0,
            "tool_use_id": B5_ORPHAN_ID,
            "tool": "file_editor",
            "next_index": 1,
            "next_role": "user",
            "next_blocks": ["text"],
        }
    ]
    assert repaired["role"] == "developer"
    assert repaired["count"] == 1
    assert repaired["synthesised"] is True, (
        "the field that stops a reader taking this for a tool result: no tool ran, and none was "
        "asked to"
    )
    assert repaired["text"] == SYNTHESISED_RESULT_TEXT
    assert repaired["results"] == [
        {
            "tool_use_id": B5_ORPHAN_ID,
            "orphan_index": 0,
            "result_index": 1,
            "mode": MODE_INSERTED,
        }
    ], "`results` and a per-record `mode`, because a folded result was never inserted"


def test_a_well_formed_history_writes_nothing_at_all(tmp_path: pathlib.Path) -> None:
    """Silence is the normal case: a well-formed history on every model call.

    Paired with the test above, this is what makes the detector two-valued.
    """
    ledger = _run_ledger(tmp_path)
    messages = [_assistant(_use("tooluse_001")), _user(_result("tooluse_001"))]
    before = copy.deepcopy(messages)
    _fire(RoleHistoryRepair("developer", ledger), messages)
    assert read_trace(ledger) == []
    assert messages == before, "a well-formed history is not touched"


@pytest.mark.parametrize(
    "messages",
    [
        None,
        "not a list",
        [{"role": "assistant", "content": [{"toolUse": {"toolUseId": "x"}}]}, object()],
        [_assistant(_use("x"))],
    ],
)
def test_the_hook_never_raises_whatever_it_is_handed(tmp_path: pathlib.Path, messages: Any) -> None:
    """`invoke_callbacks_async` catches only `InterruptException` (`hooks/registry.py:329-345`), so
    anything else this callback throws propagates - in front of a paid model call. A diagnostic that
    can end a run is worse than no diagnostic.
    """
    hook = RoleHistoryRepair("developer", _run_ledger(tmp_path))
    hook._before_model_call(SimpleNamespace(agent=SimpleNamespace(messages=messages)))
    hook._before_model_call(SimpleNamespace())  # no `agent` attribute at all
    hook._before_model_call(SimpleNamespace(agent=None))


def test_a_history_that_cannot_be_repaired_says_so_rather_than_going_quiet(
    tmp_path: pathlib.Path,
) -> None:
    """Detection reads any sequence; insertion needs the real `list`.

    A tuple gets here from a caller that seeded the Agent with one, not from a corrupt history - and
    it is reported rather than worked around, because copying the messages into a new list would
    repair a history the Agent does not use. `unrepaired` exists so that "the repair did not happen"
    is a line in the log instead of something a reader infers from a missing one.
    """
    ledger = _run_ledger(tmp_path)
    _fire(RoleHistoryRepair("developer", ledger), (_assistant(_use("tooluse_001")), _user(_text())))

    events = _history_events(ledger)
    assert [e["phase"] for e in events] == [PHASE_MALFORMED, PHASE_UNREPAIRED]
    assert events[1]["count"] == 1
    assert "tuple" in events[1]["detail"] and "not a list" in events[1]["detail"]


def test_a_call_that_repairs_nothing_logs_unrepaired_and_not_a_repair_of_zero(
    tmp_path: pathlib.Path,
) -> None:
    """`repaired` is written only for a repair, so this history must not produce `count: 0`.

    A line saying `{"phase":"repaired","count":0,"synthesised":true}` asserts an action that did not
    happen, which is the one thing having a third phase is *for*. The shape is the mixed neighbour the
    repair declines - reachable through the hook, unlike a malformed orphan record.
    """
    ledger = _run_ledger(tmp_path)
    messages = [
        _assistant(_use("tooluse_A"), _use("tooluse_B")),
        _user(_result("tooluse_A"), _text("prose in the same turn")),
    ]
    _fire(RoleHistoryRepair("developer", ledger), messages)

    events = _history_events(ledger)
    assert [e["phase"] for e in events] == [PHASE_MALFORMED, PHASE_UNREPAIRED]
    assert not any(e["phase"] == PHASE_REPAIRED for e in events)
    assert events[1]["count"] == 1
    assert events[1]["declined"] == [
        {
            "tool_use_id": "tooluse_B",
            "orphan_index": 0,
            "next_blocks": ["toolResult", "text"],
            "reason": REASON_MIXED,
        }
    ]
    assert "conversation blocks" in events[1]["detail"], "the sentence, beside the reason token"


def test_one_call_can_log_both_a_repair_and_a_refusal_and_the_counts_reconcile(
    tmp_path: pathlib.Path,
) -> None:
    """Two orphans, one repairable and one not, so both phases are written for one model call.

    The property worth pinning is the arithmetic: `repaired` + `unrepaired` counts sum to the
    `malformed` one's, so a reader can see that no id was quietly dropped between observation and
    action. It also pins that a declined orphan does not block a repairable one in the same history,
    and that the offset stays right across the two - the second orphan's `orphan_index` is 3 because
    the first repair inserted a message ahead of it.
    """
    ledger = _run_ledger(tmp_path)
    messages = [
        _assistant(_use("tooluse_A")),
        _user(_text("the forced-mode prompt: no toolResult at all")),
        _assistant(_use("tooluse_B")),
        _user(_result("tooluse_C"), _text("results mixed with prose")),
    ]
    _fire(RoleHistoryRepair("developer", ledger), messages)

    malformed, repaired, unrepaired = _history_events(ledger)
    assert [e["phase"] for e in (malformed, repaired, unrepaired)] == [
        PHASE_MALFORMED,
        PHASE_REPAIRED,
        PHASE_UNREPAIRED,
    ]
    assert malformed["count"] == 2
    assert repaired["count"] + unrepaired["count"] == malformed["count"]
    assert repaired["results"] == [
        {
            "tool_use_id": "tooluse_A",
            "orphan_index": 0,
            "result_index": 1,
            "mode": MODE_INSERTED,
        }
    ]
    assert unrepaired["declined"][0]["tool_use_id"] == "tooluse_B"
    assert [m["role"] for m in messages] == ["assistant", "user", "user", "assistant", "user"]
    assert _unpaired(messages) == ["tooluse_B"], "the repairable one is fixed, the other is named"


def test_a_repair_of_zero_is_unrepaired_even_when_no_record_is_usable(
    tmp_path: pathlib.Path, monkeypatch: Any
) -> None:
    """A record the detector cannot emit, which is the reason for the monkeypatch.

    `find_orphaned_tool_uses` never produces a record without a usable index and id, so the only way to
    exercise the hook's branch for one is to hand it one - and the branch has to exist, because the
    repair validates the list it is given. What must not happen is a `repaired` line: nothing was
    written into the history, so nothing may be reported as written.
    """
    from autonomous_agent import history

    monkeypatch.setattr(
        history,
        "find_orphaned_tool_uses",
        lambda _messages: [{"index": None, "tool_use_id": None}],
    )
    ledger = _run_ledger(tmp_path)
    messages = [_assistant(_use("tooluse_001")), _user(_result("tooluse_001"))]
    _fire(RoleHistoryRepair("developer", ledger), messages)

    events = _history_events(ledger)
    assert [e["phase"] for e in events] == [PHASE_MALFORMED, PHASE_UNREPAIRED]
    assert events[1]["count"] == 1
    assert events[1]["declined"] == [{"tool_use_id": None, "reason": REASON_UNUSABLE}]
    assert "no usable index" in events[1]["detail"]
    assert len(messages) == 2, "and nothing was written into the history"


def test_a_ledger_less_role_is_still_repaired() -> None:
    """The dry-run path (`build_roles(ledger=None)`) has no run directory to write into.

    Surviving a malformed history must not depend on being able to account for it; every real run has
    a ledger, and `log_audit_event` already degrades to writing nothing.
    """
    messages = [_assistant(_use("tooluse_001")), _user(_text("forced"))]
    _fire(RoleHistoryRepair("developer", None), messages)
    assert _unpaired(messages) == []


def test_a_trace_write_that_fails_costs_the_line_and_not_the_repair(
    tmp_path: pathlib.Path, monkeypatch: Any
) -> None:
    """`append_trace` opens and writes a file per call: full disks and NFS mounts are real.
    The repair is the part that keeps the run alive, so it must not be
    downstream of the logging succeeding.
    """
    from autonomous_agent import activity

    def boom(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("[Errno 28] No space left on device")

    monkeypatch.setattr(activity, "append_trace", boom)
    ledger = _run_ledger(tmp_path)
    messages = [_assistant(_use("tooluse_001")), _user(_text("forced"))]
    _fire(RoleHistoryRepair("developer", ledger), messages)

    assert read_trace(ledger) == []
    assert _unpaired(messages) == []


def test_a_flood_of_orphans_is_bounded_in_the_log_and_the_count_says_so(
    tmp_path: pathlib.Path,
) -> None:
    """`read_trace` loads the whole log into one string, so a pathological history must not be able to
    write an unbounded line. `count` is the true number, so a trimmed list is self-describing without
    a second truncation marker - and all 50 are still repaired, because only the log copy is trimmed.
    """
    ledger = _run_ledger(tmp_path)
    ids = [f"tooluse_{n:03d}" for n in range(50)]
    messages = [_assistant(*[_use(i) for i in ids]), _user(_text("forced"))]
    _fire(RoleHistoryRepair("developer", ledger), messages)

    malformed = _history_events(ledger)[0]
    assert malformed["count"] == 50
    assert len(malformed["orphans"]) == 20, "capped; `count` reports what was found"
    assert _unpaired(messages) == [], "and every one of the 50 was answered"


def test_a_hostile_content_block_cannot_write_an_unbounded_block_list(
    tmp_path: pathlib.Path,
) -> None:
    """`next_blocks` is built from dict keys off the provider's stream, so it is bounded at the source.

    `_loggable` trims a record's top-level strings and cannot reach inside a list, which is why the
    caps live in `_block_kinds`: the longest real kind is `reasoningContent` at 16 characters.
    """
    ledger = _run_ledger(tmp_path)
    hostile = {"role": "user", "content": [{"k" * 500: 1}, *({f"b{n}": 1} for n in range(50))]}
    _fire(RoleHistoryRepair("developer", ledger), [_assistant(_use("tooluse_001")), hostile])

    kinds = _history_events(ledger)[0]["orphans"][0]["next_blocks"]
    assert len(kinds) == 8, "capped at MAX_BLOCK_KINDS"
    assert kinds[0].endswith("more chars)") and len(kinds[0]) < 500


def test_a_hostile_tool_name_is_truncated_in_the_log_but_not_in_the_repair(
    tmp_path: pathlib.Path,
) -> None:
    """The name and the id come off the provider's stream, so neither is this product's to promise.

    The truncation is `activity.truncate` - imported, not reimplemented, so the log has one marker -
    and it applies to the *log copy* only: a truncated id in the repair would build a `toolResult`
    that answers nothing.
    """
    ledger = _run_ledger(tmp_path)
    long_id = "tooluse_" + "z" * 900
    messages = [_assistant(_use(long_id, "n" * 900)), _user(_text("forced"))]
    _fire(RoleHistoryRepair("developer", ledger), messages)

    logged = _history_events(ledger)[0]["orphans"][0]
    assert logged["tool_use_id"].endswith("more chars)") and len(logged["tool_use_id"]) < len(
        long_id
    )
    assert messages[1]["content"][0]["toolResult"]["toolUseId"] == long_id
    assert _unpaired(messages) == []


# --------------------------------------------------------------------------------------------
# The shared log: `trace.jsonl` has three other readers, and none of them may see these events.
# --------------------------------------------------------------------------------------------


def test_the_events_are_invisible_to_the_two_readers_that_filter_the_log(
    tmp_path: pathlib.Path,
) -> None:
    """`nodes/terminal.py` selects `phase == "exit"` for the traceability matrix and
    `node == "guidance"` for the provenance table. Both are recomputed either side of the write
    rather than argued about, which is the same test `activity.py`'s own events carry.
    """
    from autonomous_agent.nodes import terminal

    ledger = _run_ledger(tmp_path)
    ledger["requirement_ids"] = []
    before = (terminal._joins(ledger), terminal._guidance_section(ledger))

    _fire(
        RoleHistoryRepair("developer", ledger),
        [_assistant(_use(B5_ORPHAN_ID)), _user(_text("forced"))],
    )

    events = read_trace(ledger)
    assert events, "the events really were written"
    assert not any(e.get("phase") == "exit" for e in events)
    assert not any(e.get("node") == "guidance" for e in events)
    assert (terminal._joins(ledger), terminal._guidance_section(ledger)) == before


def test_a_synthesised_result_is_not_counted_as_a_tool_call_or_a_turn(
    tmp_path: pathlib.Path,
) -> None:
    """The repair manufactures a `toolResult`, and `recount_events` must not read it as a tool call.

    The recount re-derives the counters from this log, so
    an event kind it mistook for a tool call would inflate a paid trial's `tool_calls` - and the
    counter it is checked against would then be the one reported as wrong.
    """
    ledger = _run_ledger(tmp_path)
    recorder = RoleActivityRecorder("developer", ledger)
    recorder._before_tool_call(SimpleNamespace(tool_use={"name": "search_code", "input": {}}))
    recorder._after_tool_call(
        SimpleNamespace(tool_use={"name": "search_code", "input": {}}, result={"content": "{}"})
    )
    recorder._after_model_call(SimpleNamespace())
    baseline = recount_events(read_trace(ledger))

    _fire(
        RoleHistoryRepair("developer", ledger),
        [_assistant(_use(B5_ORPHAN_ID)), _user(_text("forced"))],
    )

    assert recount_events(read_trace(ledger)) == baseline
    assert baseline["tool_calls"] == 1 and baseline["turns"] == 1
    assert ledger[ACTIVITY_KEY]["developer"]["tool_calls"] == 1, "and no live counter moved either"


def test_the_hook_is_registered_on_every_role_beside_the_activity_recorder() -> None:
    """Read out of `roles/factory.py`'s source, for the reason
    `test_activity.py::test_the_recorder_is_registered_before_the_guardrail_on_every_role` states:
    the order and presence of entries in the `hooks=[...]` literal is what decides the behaviour, and
    reading them back off a constructed Agent costs a `BedrockModel` each (~1 s of boto3 setup)
    to assert the same thing.

    Every `hooks=[` literal in the source is checked, whether or not a run builds that Agent.
    """
    # Parsed, not cut at the first `],`: see `role_factory_source.hook_lists`.
    blocks = hook_lists()
    # Five Agents with hooks, each with the same recorder-before-guardrail order: among them the
    # researcher `research_factory` builds for the Architect's `dispatch_research` tool, the test
    # preflight, and `build_developer`'s - the one `hooks=[` the whole-run Developer, every story
    # child and the integration pass share.
    assert len(blocks) == 5, f"expected 5 Agents with hooks, found {len(blocks)}"
    for code in blocks:
        assert "RoleHistoryRepair" in code, f"a role Agent has no history check:\n{code}"
        assert "RoleActivityRecorder" in code, f"a role Agent has no recorder:\n{code}"


# --------------------------------------------------------------------------------------------
# The scripted stream: the out-of-order stream, through the real event loop.
#
# The provider is the only stand-in. `RecordingModel` and `_chunks` use the chunk shapes
# `event_loop/streaming.py:418-497` parses.
# --------------------------------------------------------------------------------------------


@tool
def search_code(query: str = "") -> str:
    """Lorekeeper: search code. A stub body; the calls are what matter."""
    return json.dumps([{"component": "seat.service.AllocationService", "query": query}])


class RecordingModel(Model):
    """A scripted provider that records every request the event loop hands it.

    `calls` is the point: each entry is the deep-copied `messages` list plus the declared tool names
    and the `tool_choice` - what a real provider would have received, captured after
    `stream_messages` has normalised and whitelisted it (`streaming.py:522-534`) off the
    `copy.deepcopy` taken at `event_loop.py:543`. So an assertion about `calls[-1]["messages"]` is an
    assertion about the request, not about `agent.messages`.
    """

    def __init__(self, script: list[dict[str, Any]]) -> None:
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []

    def get_config(self) -> dict[str, Any]:
        return {"model_id": "recording-fake"}

    def update_config(self, **model_config: Any) -> None:
        return None

    async def structured_output(  # type: ignore[override]
        self, output_model: Any, prompt: Any, system_prompt: str | None = None, **kwargs: Any
    ) -> AsyncIterable[dict[str, Any]]:
        raise AssertionError(
            "Model.structured_output must not be reached: the event loop's structured output goes "
            "through the injected tool, so a call here would mean this test took a different path "
            "from the product."
        )
        yield {}  # pragma: no cover - unreachable; keeps the async generator type

    async def stream(  # type: ignore[override]
        self,
        messages: Any,
        tool_specs: Any = None,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterable[dict[str, Any]]:
        self.calls.append(
            {
                "messages": copy.deepcopy(messages),
                "tool_specs": [s.get("name") for s in (tool_specs or [])],
                "tool_choice": copy.deepcopy(kwargs.get("tool_choice")),
            }
        )
        assert self.script, f"the loop made an unscripted {len(self.calls)}th model call"
        for chunk in _chunks(self.script.pop(0)):
            yield chunk


def _chunks(step: dict[str, Any]) -> list[dict[str, Any]]:
    """Canned Bedrock stream chunks, in the shapes `event_loop/streaming.py` parses.

    `stop_before_block_stop` is the whole mechanism: the provider's `messageStop` arrives *before*
    the final `contentBlockStop`, so `handle_message_stop` (`streaming.py:359-381`) reads a content
    list that does not yet hold the `toolUse` and therefore does **not** override
    `end_turn` -> `tool_use`. The block is flushed into the message afterwards, at
    `handle_content_block_stop`. Result: an assistant message carrying a `toolUse` under a stop
    reason of `end_turn` - so the tool is never dispatched, no `BeforeToolCallEvent` fires, and the
    call is invisible in every counter.
    """
    out: list[dict[str, Any]] = [{"messageStart": {"role": "assistant"}}]
    tail: list[dict[str, Any]] = []
    for use in step.get("tool_uses", []):
        block = [
            {
                "contentBlockStart": {
                    "start": {"toolUse": {"toolUseId": use["id"], "name": use["name"]}}
                }
            },
            {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(use["input"])}}}},
            {"contentBlockStop": {}},
        ]
        if step.get("stop_before_block_stop"):
            tail = block
        else:
            out.extend(block)
    if step.get("text"):
        out.append({"contentBlockDelta": {"delta": {"text": step["text"]}}})
        out.append({"contentBlockStop": {}})
    out.append({"messageStop": {"stopReason": step["stop"]}})
    out.extend(tail)
    out.append(
        {
            "metadata": {
                "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
                "metrics": {"latencyMs": 1},
            }
        }
    )
    return out


def _developer(
    script: list[dict[str, Any]], ledger: dict[str, Any], *, with_history_hook: bool
) -> Agent:
    """A real Agent wired the way `roles/factory.py::build_developer` wires the Developer.

    Same hook order, same `output_model` exemption, same `read_only_tools`, same
    `structured_output_model` - because the question is what this product's Developer does, and a
    plainer Agent would answer a different one. `NodeInputRecorder` is left off: it needs an
    artifacts root and only reads `event.messages`.

    `with_history_hook=False` is the control, and it is what makes the repaired assertion falsifiable.
    """
    hooks: list[Any] = [RoleActivityRecorder("developer", ledger)]
    if with_history_hook:
        hooks.append(RoleHistoryRepair("developer", ledger))
    hooks.append(
        Guardrail(
            role="developer",
            allowed_tools=developer_allowed_tools({"search_code"}, implement_code=True),
            workspace=pathlib.Path(ledger["run_dir"]),
            output_model=TaskPlan,
            read_only_tools=set(LOREKEEPER_READ_TOOLS),
        )
    )
    return Agent(
        name="developer",
        model=RecordingModel(script),
        system_prompt="stand-in developer prompt",
        tools=[search_code],
        hooks=hooks,
        structured_output_model=TaskPlan,
        callback_handler=None,
    )


#: One dispatched tool cycle, then the turn whose stream is out of order, then whatever the forced
#: re-call answers. Two `toolUse` blocks in the first cycle because a batch answered by one
#: multi-block `toolResult` message is the shape an adjacency check is most likely to misread.
def _b5_shaped_script(*, out_of_order: bool) -> list[dict[str, Any]]:
    return [
        {
            "tool_uses": [
                {"id": "tooluse_001", "name": "search_code", "input": {"query": "allocation"}},
                {"id": "tooluse_002", "name": "search_code", "input": {"query": "proportion"}},
            ],
            "stop": "tool_use",
        },
        {
            "text": "I have written the code. Here is a summary in prose.",
            "tool_uses": (
                [{"id": B5_ORPHAN_ID, "name": "file_editor", "input": {"path": "x.java"}}]
                if out_of_order
                else []
            ),
            "stop": "end_turn",
            "stop_before_block_stop": out_of_order,
        },
        # The forced re-call. It answers in prose again, which raises `StructuredOutputException`
        # (`event_loop.py:365-369`, `force_attempted` already true) - deliberately, so this test does
        # not need a schema-valid `TaskPlan` and so the honest outcome is the asserted one: the
        # repair makes the failure survivable and does not recover the deliverable.
        {"text": "still prose", "stop": "end_turn"},
    ]


async def test_the_stream_shape_that_killed_b5_reaches_the_provider_unrepaired(
    tmp_path: pathlib.Path,
) -> None:
    """The control, and the reason the next test proves anything: **without** the hook, the request
    really does carry an unmatched `toolUse`.

    Without this control nothing in the suite could fail on the shape: the next test's
    assertion would hold with or without the hook.
    """
    ledger = _run_ledger(tmp_path)
    agent = _developer(_b5_shaped_script(out_of_order=True), ledger, with_history_hook=False)

    with pytest.raises(StructuredOutputException):
        await agent.invoke_async("Write the code and then produce tasks.md")

    model: RecordingModel = agent.model  # type: ignore[assignment]
    assert len(model.calls) == 3, "cycle, prose turn, forced re-call"
    forced = model.calls[-1]
    assert forced["tool_specs"] == ["TaskPlan"], "the forced call declares only the output tool"
    assert forced["tool_choice"] == {
        "any": {}
    }, "…and forces it (`_structured_output_context.py:87`)"
    assert _unpaired(forced["messages"]) == [
        B5_ORPHAN_ID
    ], "the provider is handed exactly the defect Bedrock named, with b5's own id"
    assert read_trace(ledger) == [] or not _history_events(ledger), "and nothing recorded it"


async def test_the_hook_repairs_that_history_before_the_provider_sees_it(
    tmp_path: pathlib.Path,
) -> None:
    """The same run with the hook registered: the request goes out well-formed, and the trace says
    what was done to it.

    Four things are asserted together because each one alone would pass against a broken fix: the
    request is repaired (not just `agent.messages`), the synthesised result is adjacent to its
    orphan, the trace labels it as synthesised, and the tool was never dispatched - so no counter
    moved and the repair invented no activity.
    """
    ledger = _run_ledger(tmp_path)
    agent = _developer(_b5_shaped_script(out_of_order=True), ledger, with_history_hook=True)

    with pytest.raises(StructuredOutputException):
        await agent.invoke_async("Write the code and then produce tasks.md")

    model: RecordingModel = agent.model  # type: ignore[assignment]
    forced = model.calls[-1]["messages"]
    assert _unpaired(forced) == [], "the request the provider received is well-formed"
    assert [m["role"] for m in forced] == ["user", "assistant", "user", "assistant", "user", "user"]
    assert [b["toolUse"]["toolUseId"] for b in forced[3]["content"] if "toolUse" in b] == [
        B5_ORPHAN_ID
    ], "message 3 is the prose turn that carried the undispatched toolUse"
    answer = forced[4]["content"][0]["toolResult"]
    assert answer["toolUseId"] == B5_ORPHAN_ID
    assert answer["status"] == "error"
    assert answer["content"] == [{"text": SYNTHESISED_RESULT_TEXT}]
    assert forced[5]["content"][0]["text"].startswith("You must format the previous response")

    events = _history_events(ledger)
    assert [e["phase"] for e in events] == [PHASE_MALFORMED, PHASE_REPAIRED]
    assert events[0]["orphans"][0]["tool_use_id"] == B5_ORPHAN_ID
    assert events[0]["orphans"][0]["next_blocks"] == ["text"], "the forced-mode prompt"
    assert events[1]["synthesised"] is True

    counters = ledger[ACTIVITY_KEY]["developer"]
    assert counters["tool_calls_attempted"] == 2 and counters["tool_calls"] == 2, (
        "the orphaned call was never dispatched, so it is invisible in the counters - b5's 35/35 "
        "with `denied_tool_calls: 0`, and the reason the repair must not fabricate a tool call"
    )
    assert recount_events(read_trace(ledger))["tool_calls"] == 2


async def test_a_well_behaved_stream_is_left_completely_alone(tmp_path: pathlib.Path) -> None:
    """The other half of the instrument: on a clean stream the forced
    call's message list is already well-formed, so the hook must write nothing and change nothing.

    Without this, "the trace holds two events" above would be consistent with a hook that fires on
    every call of every run.
    """
    ledger = _run_ledger(tmp_path)
    agent = _developer(_b5_shaped_script(out_of_order=False), ledger, with_history_hook=True)

    with pytest.raises(StructuredOutputException):
        await agent.invoke_async("Write the code and then produce tasks.md")

    model: RecordingModel = agent.model  # type: ignore[assignment]
    assert len(model.calls) == 3, "the forced re-call still happens; it just carries no orphan"
    assert model.calls[-1]["tool_specs"] == ["TaskPlan"]
    assert _unpaired(model.calls[-1]["messages"]) == []
    assert _history_events(ledger) == []
    assert not any(
        SYNTHESISED_RESULT_TEXT in json.dumps(call["messages"]) for call in model.calls
    ), "nothing was synthesised into any request"
