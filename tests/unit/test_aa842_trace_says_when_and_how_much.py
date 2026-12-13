"""The trace says when and how much.

Every event written through the ledger carries `at` - epoch seconds, the key and the clock the
session record's rows (`launches.jsonl`) are stamped with - whichever backend ran the role; a
`model`/`call` event carries the usage of that call (input, output, cache read, cache write) when
the model response has it; a `tool`/`result` event carries the size of the result in characters,
and the size before bounding when the bounder shrank it.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent import activity
from autonomous_agent import ledger as ledger_module
from autonomous_agent.activity import (
    RESULT_CHARS_BEFORE_KEY,
    RESULT_CHARS_KEY,
    USAGE_EVENT_KEY,
    RoleActivityRecorder,
    log_audit_event,
    register_trace_sink,
    unregister_trace_sink,
)
from autonomous_agent.context_hook import ContextBounder
from autonomous_agent.ledger import TRACE_STAMP_KEY, append_trace, read_trace

ROLE = "developer[S-1]"


def _ledger(tmp_path: Path) -> dict[str, Any]:
    (tmp_path / "run").mkdir(exist_ok=True)
    return {"run_dir": str(tmp_path / "run")}


@pytest.fixture
def frozen(monkeypatch: pytest.MonkeyPatch) -> float:
    monkeypatch.setattr(ledger_module, "trace_clock", lambda: 1_700_000_000.26)
    return 1_700_000_000.3


@pytest.fixture(autouse=True)
def _no_bounding_notes_of_other_tests() -> None:
    # The notes are keyed by tool-use id, unique in a run; the tests of this suite reuse a few.
    activity._BOUNDED_RESULTS.clear()


# --- when -----------------------------------------------------------------------------------


def test_the_stamp_key_is_the_session_records(tmp_path: Path) -> None:
    assert TRACE_STAMP_KEY == "at"


def test_an_event_written_through_the_ledger_is_stamped(tmp_path: Path, frozen: float) -> None:
    ledger = _ledger(tmp_path)
    append_trace(ledger, {"node": "n", "phase": "p"})  # type: ignore[arg-type]
    log_audit_event(ledger, {"node": "tool", "phase": "attempt", "role": ROLE})  # type: ignore[arg-type]
    assert read_trace(ledger) == [  # type: ignore[arg-type]
        {"node": "n", "phase": "p", "at": frozen},
        {"node": "tool", "phase": "attempt", "role": ROLE, "at": frozen},
    ]


def test_an_event_that_has_a_stamp_keeps_it(tmp_path: Path, frozen: float) -> None:
    # A session's event the dispatcher tails into the run's trace: the session's stamp, not the
    # moment of the copy.
    ledger = _ledger(tmp_path)
    log_audit_event(ledger, {"node": "n", "at": 12.5, "container": "c", "run_seq": 1})  # type: ignore[arg-type]
    assert read_trace(ledger) == [{"node": "n", "at": 12.5, "container": "c", "run_seq": 1}]  # type: ignore[arg-type]


def test_the_caller_s_event_is_not_mutated(tmp_path: Path, frozen: float) -> None:
    event = {"node": "n"}
    append_trace(_ledger(tmp_path), event)  # type: ignore[arg-type]
    assert event == {"node": "n"}


def test_a_sink_sees_the_stamped_line(tmp_path: Path, frozen: float) -> None:
    seen: list[dict[str, Any]] = []
    register_trace_sink(seen.append)
    try:
        log_audit_event(_ledger(tmp_path), {"node": "n"})  # type: ignore[arg-type]
    finally:
        unregister_trace_sink(seen.append)
    assert seen == [{"node": "n", "at": frozen}]


def test_an_oversize_event_keeps_its_stamp(tmp_path: Path, frozen: float) -> None:
    ledger = _ledger(tmp_path)
    log_audit_event(ledger, {"node": "tool", "args": {"text": "x" * 20_000}})  # type: ignore[arg-type]
    (event,) = read_trace(ledger)  # type: ignore[arg-type]
    assert "args" not in event and event["at"] == frozen


def test_a_failing_clock_costs_the_stamp_not_the_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken() -> float:
        raise OSError("no clock")

    monkeypatch.setattr(ledger_module, "trace_clock", broken)
    ledger = _ledger(tmp_path)
    append_trace(ledger, {"node": "n"})  # type: ignore[arg-type]
    assert read_trace(ledger) == [{"node": "n"}]  # type: ignore[arg-type]


# --- how much: the model call ---------------------------------------------------------------


def _model_event(usage: Any = None, *, metadata: bool = True, response: bool = True) -> Any:
    message: dict[str, Any] = {"role": "assistant", "content": []}
    if metadata:
        message["metadata"] = {"usage": usage}
    stop = SimpleNamespace(message=message, stop_reason="tool_use") if response else None
    return SimpleNamespace(agent=None, stop_response=stop)


def _calls(ledger: dict[str, Any]) -> list[dict[str, Any]]:
    return [e for e in read_trace(ledger) if e.get("phase") == "call"]  # type: ignore[arg-type]


def test_a_model_call_event_carries_its_own_usage(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    rec = RoleActivityRecorder(ROLE, ledger)  # type: ignore[arg-type]
    rec._after_model_call(
        _model_event(
            {
                "inputTokens": 12,
                "outputTokens": 340,
                "totalTokens": 352,
                "cacheReadInputTokens": 41_000,
                "cacheWriteInputTokens": 1_500,
            }
        )
    )
    (event,) = _calls(ledger)
    assert event[USAGE_EVENT_KEY] == {
        "input": 12,
        "output": 340,
        "cache_read": 41_000,
        "cache_write": 1_500,
    }
    assert event["stop_reason"] == "tool_use"


def test_a_response_without_cache_counters_carries_the_two_it_has(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    rec = RoleActivityRecorder(ROLE, ledger)  # type: ignore[arg-type]
    rec._after_model_call(_model_event({"inputTokens": 7, "outputTokens": 9, "totalTokens": 16}))
    (event,) = _calls(ledger)
    assert event[USAGE_EVENT_KEY] == {"input": 7, "output": 9}


@pytest.mark.parametrize("usage", [None, {}, "n/a", {"inputTokens": "many"}, {"totalTokens": 3}])
def test_a_response_without_usage_writes_no_key(tmp_path: Path, usage: Any) -> None:
    ledger = _ledger(tmp_path)
    rec = RoleActivityRecorder(ROLE, ledger)  # type: ignore[arg-type]
    rec._after_model_call(_model_event(usage))
    rec._after_model_call(_model_event(metadata=False))
    rec._after_model_call(_model_event(metadata=False, response=False))
    events = _calls(ledger)
    assert len(events) == 3
    assert all(USAGE_EVENT_KEY not in event for event in events)


def test_the_context_event_is_still_written(tmp_path: Path) -> None:
    # Readers depend on `model`/`context`: the per-call usage is beside it, not instead of it.
    ledger = _ledger(tmp_path)
    rec = RoleActivityRecorder(ROLE, ledger)  # type: ignore[arg-type]
    totals: dict[str, int] = {}
    agent = SimpleNamespace(event_loop_metrics=SimpleNamespace(accumulated_usage=totals))
    for size in (100, 250):
        event = _model_event({"inputTokens": size, "outputTokens": 5})
        event.agent = agent
        rec._after_model_call(event)
        # The SDK accumulates after the callbacks ran.
        totals["inputTokens"] = totals.get("inputTokens", 0) + size
        totals["outputTokens"] = totals.get("outputTokens", 0) + 5
    closing: Any = SimpleNamespace(agent=agent)
    rec._after_invocation(closing)
    events = read_trace(ledger)  # type: ignore[arg-type]
    contexts = [e for e in events if e.get("phase") == "context"]
    assert [(e["call"], e["context_tokens"]) for e in contexts] == [(1, 100), (2, 250)]
    assert [e[USAGE_EVENT_KEY]["input"] for e in _calls(ledger)] == [100, 250]


# --- how much: the tool result --------------------------------------------------------------


def _tool_event(name: str, result: Any, use_id: str | None = "t-1") -> Any:
    tool_use: dict[str, Any] = {"name": name, "input": {}}
    if use_id is not None:
        tool_use["toolUseId"] = use_id
    return SimpleNamespace(tool_use=tool_use, result=result)


def _results(ledger: dict[str, Any]) -> list[dict[str, Any]]:
    return [e for e in read_trace(ledger) if e.get("phase") == "result"]  # type: ignore[arg-type]


def test_a_tool_result_event_carries_its_size(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    rec = RoleActivityRecorder(ROLE, ledger)  # type: ignore[arg-type]
    result = {"status": "success", "content": [{"text": "abcde"}, {"json": {}}, {"text": "fgh"}]}
    rec._after_tool_call(_tool_event("search_code", result))
    (event,) = _results(ledger)
    assert event[RESULT_CHARS_KEY] == 8
    assert RESULT_CHARS_BEFORE_KEY not in event


@pytest.mark.parametrize("result", [None, object(), {"status": "success"}, {"content": 3}])
def test_a_result_without_text_writes_no_size(tmp_path: Path, result: Any) -> None:
    ledger = _ledger(tmp_path)
    rec = RoleActivityRecorder(ROLE, ledger)  # type: ignore[arg-type]
    rec._after_tool_call(_tool_event("search_code", result))
    (event,) = _results(ledger)
    assert RESULT_CHARS_KEY not in event and RESULT_CHARS_BEFORE_KEY not in event


def test_a_bounded_result_carries_both_sizes(tmp_path: Path) -> None:
    # The bounder runs first on `AfterToolCallEvent` (reverse callback order), as in a role.
    ledger = _ledger(tmp_path)
    text = "\n".join(f"line {n} of a long build log" for n in range(4_000))
    result = {"toolUseId": "t-9", "status": "success", "content": [{"text": text}]}
    event = _tool_event("sandbox_shell", result, use_id="t-9")
    ContextBounder(ROLE, ledger)._after_tool_call(event)  # type: ignore[arg-type]
    RoleActivityRecorder(ROLE, ledger)._after_tool_call(event)  # type: ignore[arg-type]
    events = read_trace(ledger)  # type: ignore[arg-type]
    bounded = next(e for e in events if e.get("phase") == "bounded")
    (written,) = _results(ledger)
    assert written[RESULT_CHARS_KEY] == len(result["content"][0]["text"]) < len(text)  # type: ignore[index]
    assert written[RESULT_CHARS_BEFORE_KEY] == len(text) == bounded["before_chars"]
    assert written[RESULT_CHARS_KEY] == bounded["after_chars"]


def test_another_call_s_bounding_is_not_this_call_s(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    activity.note_bounded_result("t-other", 500)
    rec = RoleActivityRecorder(ROLE, ledger)  # type: ignore[arg-type]
    rec._after_tool_call(
        _tool_event("sandbox_shell", {"status": "success", "content": [{"text": "ok"}]})
    )
    (event,) = _results(ledger)
    assert event[RESULT_CHARS_KEY] == 2 and RESULT_CHARS_BEFORE_KEY not in event
    assert activity.take_bounded_result("t-other") == 500
    assert activity.take_bounded_result("t-other") is None


def test_the_notes_of_calls_nobody_recorded_are_bounded() -> None:
    for n in range(activity.MAX_BOUNDED_NOTES + 50):
        activity.note_bounded_result(f"leak-{n}", 1)
    assert len(activity._BOUNDED_RESULTS) <= activity.MAX_BOUNDED_NOTES
    assert activity.take_bounded_result(f"leak-{activity.MAX_BOUNDED_NOTES + 49}") == 1
    activity._BOUNDED_RESULTS.clear()


def test_the_added_keys_cost_few_bytes_per_event(tmp_path: Path, frozen: float) -> None:
    ledger = _ledger(tmp_path)
    append_trace(ledger, {"node": "n"})  # type: ignore[arg-type]
    line = (tmp_path / "run" / "trace.jsonl").read_text(encoding="utf-8").strip()
    assert len(line) - len(json.dumps({"node": "n"})) <= 20
