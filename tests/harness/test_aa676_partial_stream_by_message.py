"""A timed-out arm's token record counts each message once.

The agent CLI writes one ``assistant`` stream event per content block, and every event of a message
repeats that message's usage. A stream cut before its ``result`` event (a timeout) is read by
``parse_stream``'s fallback, which must not count the cache read and write of a message once per
block, nor take the placeholders the stream carries until a message ends as ``output_tokens``:

* the accumulation is keyed on ``message.id``, the last usage of an id winning (an event without an
  id is a message of its own);
* ``usage.output_estimated`` says whether the output count is an estimate: with no final usage on a
  message its output is estimated from the lengths of what the stream holds - text, tool input and
  thinking at ``OUTPUT_CHARS_PER_TOKEN``, a hidden thinking block's signature at
  ``SIGNATURE_CHARS_PER_TOKEN`` - never below the placeholder;
* the dump's ``arms[<arm>]`` carries ``bedrock_cost_estimate_usd``, ``usage_partial`` and
  ``usage_output_estimated``, and the report cell reads as an estimate.

A completed arm is untouched: its ``result`` event replaces the accumulation, and on a complete
stream the per-message sum equals that event's input and cache counters.

Hermetic; synthetic streams.
"""

from __future__ import annotations

import json
import math
from typing import Any

from autonomous_agent.harness import flow_facts
from autonomous_agent.harness.abx_harness import PRICING_BASIS_ESTIMATE, Trial, record_bedrock_cost
from autonomous_agent.harness.accounting import (
    OUTPUT_CHARS_PER_TOKEN,
    SIGNATURE_CHARS_PER_TOKEN,
    TOKEN_SOURCE_STREAM_ACCUMULATION,
    Metrics,
    Usage,
    parse_stream,
)
from autonomous_agent.harness.arm_run import ESTIMATE_LABEL, _bedrock_cost_cell


def _usage(read: int, write: int, out: int = 3, inp: int = 2) -> dict[str, Any]:
    return {
        "input_tokens": inp,
        "output_tokens": out,
        "cache_read_input_tokens": read,
        "cache_creation_input_tokens": write,
    }


def _assistant(
    message_id: str | None, block: dict[str, Any], usage: dict[str, Any], **message: Any
) -> str:
    body: dict[str, Any] = {"role": "assistant", "content": [block], "usage": usage, **message}
    if message_id is not None:
        body["id"] = message_id
    return json.dumps({"type": "assistant", "message": body})


TEXT = {"type": "text", "text": "x" * 90}
TOOL = {"type": "tool_use", "id": "tu_1", "name": "Read", "input": {"file_path": "/ws/a.txt"}}
HIDDEN = {"type": "thinking", "thinking": "", "signature": "s" * 900}

#: Three messages in six events: the first spans three blocks, the second two, the third one.
EVENTS = [
    _assistant("msg_1", HIDDEN, _usage(1000, 200)),
    _assistant("msg_1", TEXT, _usage(1000, 200)),
    _assistant("msg_1", TOOL, _usage(1000, 200)),
    _assistant("msg_2", TEXT, _usage(1300, 50)),
    _assistant("msg_2", TOOL, _usage(1300, 50)),
    _assistant("msg_3", TEXT, _usage(1400, 10)),
]
RESULT = json.dumps(
    {
        "type": "result",
        "num_turns": 3,
        "total_cost_usd": 0.5,
        "modelUsage": {
            "model-one": {
                "inputTokens": 6,
                "outputTokens": 700,
                "cacheReadInputTokens": 3700,
                "cacheCreationInputTokens": 260,
            }
        },
    }
)


# --- the accumulation -----------------------------------------------------------------------------


def test_a_truncated_stream_counts_each_message_once() -> None:
    m = parse_stream(EVENTS)
    u = m.usage
    assert (u.input_tokens, u.cache_read_tokens, u.cache_creation_tokens) == (6, 3700, 260)
    assert u.partial is True and u.token_source == TOKEN_SOURCE_STREAM_ACCUMULATION
    assert m.turns == 6, "the event count is what it was"


def test_the_per_message_sum_of_a_complete_stream_equals_its_result_usage() -> None:
    truncated = parse_stream(EVENTS).usage
    complete = parse_stream([*EVENTS, RESULT]).usage
    for counter in ("input_tokens", "cache_read_tokens", "cache_creation_tokens"):
        assert getattr(truncated, counter) == getattr(complete, counter), counter


def test_a_completed_arm_is_what_its_result_event_says() -> None:
    m = parse_stream([*EVENTS, RESULT])
    u = m.usage
    assert (u.input_tokens, u.output_tokens, u.cache_read_tokens, u.cache_creation_tokens) == (
        6,
        700,
        3700,
        260,
    )
    assert (u.partial is False, u.token_source) == (True, "")
    assert u.output_estimated is None
    assert "output_estimated" not in u.as_dict(), "a complete row keeps its shape"
    assert m.cost_usd == 0.5 and m.turns == 3


def test_the_last_usage_of_a_message_wins() -> None:
    events = [
        _assistant("msg_1", TEXT, _usage(1000, 200, out=1)),
        _assistant("msg_1", TOOL, _usage(1000, 200, out=450), stop_reason="tool_use"),
    ]
    u = parse_stream(events).usage
    assert (u.cache_read_tokens, u.cache_creation_tokens) == (1000, 200)
    assert u.output_tokens == 450, "a final usage is taken as it is"
    assert u.output_estimated is False


def test_events_without_a_message_id_are_messages_of_their_own() -> None:
    events = [_assistant(None, TEXT, _usage(100, 10)), _assistant(None, TEXT, _usage(100, 10))]
    u = parse_stream(events).usage
    assert (u.cache_read_tokens, u.cache_creation_tokens, u.input_tokens) == (200, 20, 4)


# --- the output share -----------------------------------------------------------------------------


def test_output_is_estimated_from_what_the_stream_holds() -> None:
    u = parse_stream(EVENTS).usage
    tool_chars = len(json.dumps(TOOL["input"]))
    expected = (
        math.ceil((90 + tool_chars) / OUTPUT_CHARS_PER_TOKEN + 900 / SIGNATURE_CHARS_PER_TOKEN)
        + math.ceil((90 + tool_chars) / OUTPUT_CHARS_PER_TOKEN)
        + math.ceil(90 / OUTPUT_CHARS_PER_TOKEN)
    )
    assert u.output_tokens == expected
    assert u.output_tokens > 9, "not the sum of the placeholders"
    assert u.output_estimated is True
    assert u.as_dict()["output_estimated"] is True


def test_visible_thinking_counts_as_text_and_its_signature_does_not() -> None:
    shown = {"type": "thinking", "thinking": "t" * 450, "signature": "s" * 900}
    u = parse_stream([_assistant("msg_1", shown, _usage(1, 1))]).usage
    assert u.output_tokens == math.ceil(450 / OUTPUT_CHARS_PER_TOKEN)


def test_an_estimate_never_reads_below_the_placeholder() -> None:
    u = parse_stream(
        [_assistant("msg_1", {"type": "text", "text": "ok"}, _usage(1, 1, out=40))]
    ).usage
    assert u.output_tokens == 40 and u.output_estimated is False


def test_the_flag_round_trips_through_the_journal() -> None:
    m = parse_stream(EVENTS)
    again = Metrics.from_dict(json.loads(json.dumps(m.as_dict())))
    assert again.usage.output_estimated is True
    assert again.usage.output_tokens == m.usage.output_tokens
    older = Metrics.from_dict({"usage": {"input_tokens": 1, "partial": True}})
    assert older.usage.output_estimated is None, "a row from before the key does not say"


# --- the row, the dump, the report ----------------------------------------------------------------


def _timed_out_trial() -> Trial:
    trial = Trial(task_id="tiny-task", arm="a", trial=1, status="timeout")
    trial.metrics = parse_stream(EVENTS)
    record_bedrock_cost(trial, model=None)
    return trial


def test_the_row_is_an_estimate_over_the_per_message_record() -> None:
    trial = _timed_out_trial()
    assert trial.bedrock_cost_usd is None
    assert trial.pricing_basis == PRICING_BASIS_ESTIMATE
    assert trial.bedrock_cost_estimate_usd is not None and trial.bedrock_cost_estimate_usd > 0
    per_event = Usage(
        input_tokens=12, output_tokens=18, cache_read_tokens=7300, cache_creation_tokens=710
    )
    assert trial.metrics.usage.cache_read_tokens < per_event.cache_read_tokens


def test_the_dump_carries_the_estimate_and_the_flags() -> None:
    row = json.loads(json.dumps(_timed_out_trial().as_dict()))
    facts = flow_facts._trial_facts(row)
    assert facts["bedrock_cost_usd"] is None
    assert facts["bedrock_cost_estimate_usd"] == row["bedrock_cost_estimate_usd"]
    assert facts["usage_partial"] is True
    assert facts["usage_output_estimated"] is True


def test_the_dump_of_a_complete_row_says_neither() -> None:
    trial = Trial(task_id="tiny-task", arm="b", trial=1, status="ok")
    trial.metrics = parse_stream([*EVENTS, RESULT])
    facts = flow_facts._trial_facts(json.loads(json.dumps(trial.as_dict())))
    assert facts["bedrock_cost_estimate_usd"] is None
    assert facts["usage_partial"] is None and facts["usage_output_estimated"] is None


def test_the_report_cell_reads_as_an_estimate() -> None:
    cell = _bedrock_cost_cell(_timed_out_trial())
    assert cell.startswith("~$") and ESTIMATE_LABEL in cell
