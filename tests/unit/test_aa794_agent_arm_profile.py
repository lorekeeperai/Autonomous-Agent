"""The dump carries a cost and time profile of an agent arm (`arms[<arm>].profile`).

Read from the arm's CLI stream and its trial row: the turns, the mean and peak context of one
turn, the dollars by token kind with their shares, model time against tool time, the tool calls
and result characters by tool (the store's tools as one group) and the compaction events. A
field the record does not hold reads `{"not_applicable": <reason>}`, the whole block on an arm
without a stream.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import flow_facts
from autonomous_agent.harness.accounting import Usage, aggregate_cost_usd

MODEL = "us.anthropic.claude-fable-5-2"


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _assistant(
    message_id: str, content: list[dict[str, Any]], usage: dict[str, int] | None
) -> dict[str, Any]:
    message: dict[str, Any] = {"id": message_id, "role": "assistant", "content": content}
    if usage is not None:
        message["usage"] = usage
    return {"type": "assistant", "message": message, "parent_tool_use_id": None}


def _usage(uncached: int, read: int, written: int, output: int) -> dict[str, int]:
    return {
        "input_tokens": uncached,
        "cache_read_input_tokens": read,
        "cache_creation_input_tokens": written,
        "output_tokens": output,
    }


def _result(tool_use_id: str, content: Any) -> dict[str, Any]:
    return {"type": "tool_result", "tool_use_id": tool_use_id, "content": content}


def _use(tool_use_id: str, name: str) -> dict[str, Any]:
    return {"type": "tool_use", "id": tool_use_id, "name": name, "input": {"q": "x"}}


FIRST = _usage(10, 0, 1000, 50)
STREAM: list[dict[str, Any]] = [
    {"type": "system", "subtype": "init", "model": MODEL, "session_id": "s-1"},
    # One turn arrives as several records of one message id: it is one turn, counted once.
    _assistant("m1", [{"type": "thinking", "thinking": ""}], FIRST),
    _assistant("m1", [_use("t1", "Bash")], FIRST),
    {"type": "user", "message": {"role": "user", "content": [_result("t1", "x" * 400)]}},
    _assistant(
        "m2",
        [_use("t2", "mcp__lorekeeper__search_code"), _use("t3", "Read")],
        _usage(5, 1000, 500, 100),
    ),
    {
        "type": "user",
        "message": {
            "role": "user",
            "content": [
                _result("t2", [{"type": "text", "text": "y" * 300}]),
                _result("t3", "z" * 100),
            ],
        },
    },
    {
        "type": "system",
        "subtype": "compact_boundary",
        "compact_metadata": {"trigger": "auto", "pre_tokens": 1505, "post_tokens": 300},
    },
    _assistant("m3", [{"type": "text", "text": "done"}], _usage(5, 200, 300, 20)),
    {
        "type": "result",
        "subtype": "success",
        "duration_ms": 100_000,
        "duration_api_ms": 60_000,
        "num_turns": 3,
        "usage": _usage(20, 1200, 1800, 170),
    },
]

ROW: dict[str, Any] = {
    "task_id": "synthetic-task",
    "arm": "b",
    "trial": 1,
    "status": "ok",
    "context_bound": 200_000,
    "metrics": {
        "wall_clock_s": 110.0,
        "usage": {
            "input_tokens": 20,
            "output_tokens": 170,
            "cache_read_tokens": 1200,
            "cache_creation_tokens": 1800,
            "models": [{"model_id": MODEL}],
        },
    },
}


def _run(tmp_path: Path, stream: list[dict[str, Any]] | None, row: dict[str, Any] | None) -> Path:
    run = tmp_path / "benchmark-synthetic-task-01012026T0000"
    run.mkdir()
    if stream is not None:
        _write_jsonl(run / "stream-b-1.jsonl", stream)
    if row is not None:
        _write_jsonl(run / "trials.jsonl", [row])
    return run


def _profile(run: Path) -> dict[str, Any]:
    profile = flow_facts.collect(run)["arms"]["b"]["profile"]
    assert isinstance(profile, dict)
    return profile


def test_a_recorded_agent_stream_gives_the_profile(tmp_path: Path) -> None:
    profile = _profile(_run(tmp_path, STREAM, ROW))

    assert profile["turns"] == 3
    assert profile["context_mean_tokens"] == round((1010 + 1505 + 505) / 3)
    assert profile["context_peak_tokens"] == 1505
    assert profile["context_matches_usage"] is True

    def priced(**counters: int) -> float:
        return float(aggregate_cost_usd(Usage(**counters), MODEL))

    parts = {
        "cache_read": priced(cache_read_tokens=1200),
        "cache_write": priced(cache_creation_tokens=1800),
        "output": priced(output_tokens=170),
        "input": priced(input_tokens=20),
    }
    whole = sum(parts.values())
    assert profile["cost_source"] == "trials.jsonl"
    assert profile["cost_usd"] == pytest.approx(whole, abs=1e-4)
    assert profile["cost_by_kind"] == {
        name: pytest.approx(part, abs=1e-4) for name, part in parts.items()
    }
    assert profile["cost_share"] == {
        name: pytest.approx(part / whole, abs=1e-3) for name, part in parts.items()
    }
    assert sum(profile["cost_share"].values()) == pytest.approx(1.0, abs=0.005)

    assert profile["time"] == {"wall_s": 100.0, "model_s": 60.0, "tool_s": 40.0, "model_share": 0.6}
    assert profile["tools"] == {
        "Bash": {"calls": 1, "result_chars": 400},
        "Read": {"calls": 1, "result_chars": 100},
        "store": {
            "calls": 1,
            "result_chars": 300,
            "by_tool": {"search_code": {"calls": 1, "result_chars": 300}},
        },
    }
    assert profile["tool_calls"] == 3
    assert profile["result_chars"] == 800
    assert profile["compactions"] == {
        "count": 1,
        "events": [{"trigger": "auto", "pre_tokens": 1505, "post_tokens": 300}],
    }
    assert profile["context_bound"] == 200_000


def test_the_stream_alone_prices_the_profile_when_no_row_was_journalled(tmp_path: Path) -> None:
    profile = _profile(_run(tmp_path, STREAM, None))
    assert profile["cost_source"] == "stream result"
    assert profile["cost_share"]["cache_write"] > profile["cost_share"]["cache_read"]
    assert profile["context_bound"] == {"not_applicable": flow_facts.NO_ARM_ROW}


def test_a_stream_without_usage_reads_not_applicable_with_its_reason(tmp_path: Path) -> None:
    bare = [
        {"type": "system", "subtype": "init", "model": MODEL},
        _assistant("m1", [_use("t1", "Bash")], None),
        {"type": "user", "message": {"role": "user", "content": [_result("t1", "x" * 40)]}},
    ]
    profile = _profile(_run(tmp_path, bare, None))

    assert profile["turns"] == 1
    for key in ("context_mean_tokens", "context_peak_tokens", "context_matches_usage"):
        assert profile[key] == {"not_applicable": flow_facts.NO_TURN_USAGE}
    for key in ("cost_usd", "cost_by_kind", "cost_share"):
        assert profile[key] == {"not_applicable": flow_facts.NO_ARM_USAGE}
    assert profile["time"] == {"not_applicable": flow_facts.NO_STREAM_RESULT}
    # What the stream does hold is still read.
    assert profile["tools"] == {"Bash": {"calls": 1, "result_chars": 40}}
    assert profile["compactions"] == {"count": 0, "events": []}


def test_an_agent_arm_without_a_stream_has_no_profile_and_says_why(tmp_path: Path) -> None:
    assert _profile(_run(tmp_path, None, ROW)) == {"not_applicable": flow_facts.NO_ARM_STREAM}


def test_the_pipeline_arm_keeps_its_own_profile_block(tmp_path: Path) -> None:
    run = _run(tmp_path, None, {**ROW, "arm": "x"})
    assert "profile" not in flow_facts.collect(run)["arms"]["x"]


def test_a_model_without_a_rate_card_is_not_priced(tmp_path: Path) -> None:
    stream = [dict(record) for record in STREAM]
    stream[0] = {"type": "system", "subtype": "init", "model": "synthetic-model-without-a-card"}
    profile = _profile(_run(tmp_path, stream, None))
    assert profile["cost_share"] == {"not_applicable": flow_facts.NO_ARM_CARD}
    assert profile["context_peak_tokens"] == 1505
