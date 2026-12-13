"""What a wait over the cache's lifetime costs each role is on the profile of every run -
`x.profile.cold_calls` (`autonomous_agent/harness/cold_calls.py`).

A session that waits over five minutes on a build or a test run writes its whole prefix again on
its next call. The reader covers every pipeline role: per role the calls made after a wait over
the lifetime, the tokens they wrote to the cache, their dollars and the tool that was waited on.
Synthetic records; no behaviour of a run changes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autonomous_agent.harness import cold_calls, flow_facts


def _call(role: str, at: float, *, read: int, write: int, s: float = 5.0, box: str = "") -> Any:
    return {
        "node": "model",
        "phase": "call",
        "role": role,
        "elapsed_s": s,
        "usage": {"input": 3, "output": 100, "cache_read": read, "cache_write": write},
        "at": at,
        **({"container": box} if box else {}),
    }


def _tool(role: str, at: float, tool: str, s: float) -> Any:
    return {"node": "tool", "phase": "result", "role": role, "tool": tool, "elapsed_s": s, "at": at}


def _price(counters: Any) -> float:
    return round(int(counters.get("cache_creation_tokens") or 0) * 10 / 1_000_000, 6)


def _trace() -> list[Any]:
    child, other, whole, first = (
        "developer[S-1]",
        "developer[S-2]",
        "developer[integration]",
        "developer[test_preflight]",
    )
    return [
        # A story session: a build of 400 s, then a call that writes its prefix again.
        _call(child, 100.0, read=0, write=20_000),
        _call(child, 110.0, read=20_000, write=500),
        _tool(child, 120.0, "sandbox_file_editor", 0.2),
        _tool(child, 520.0, "sandbox_shell", 400.0),
        _call(child, 530.0, read=0, write=41_000),
        # A second one: a wait under the lifetime is not counted, whatever it read.
        _call(other, 100.0, read=0, write=20_000),
        _tool(other, 380.0, "sandbox_shell", 270.0),
        _call(other, 390.0, read=0, write=30_000),
        # The whole-tree pass: two long runs, the second after a short call.
        _call(whole, 1000.0, read=0, write=10_000),
        _tool(whole, 1700.0, "sandbox_shell", 690.0),
        _call(whole, 1710.0, read=0, write=12_000),
        _tool(whole, 2100.0, "sandbox_shell", 380.0),
        _call(whole, 2110.0, read=2_000, write=13_000),
        # The preflight: a long shell run.
        _call(first, 10.0, read=0, write=5_000),
        _tool(first, 330.0, "sandbox_shell", 310.0),
        _call(first, 340.0, read=0, write=6_000),
        # A design role waiting for its researchers.
        _call("architect_design", 50.0, read=0, write=9_000),
        _tool("architect_design", 420.0, "dispatch_research", 360.0),
        _call("architect_design", 430.0, read=0, write=70_000),
        # A researcher and a requirements role that never waited.
        _call("business[research-1.1]", 60.0, read=0, write=4_000),
        _call("business[research-1.1]", 70.0, read=4_000, write=100),
        _call("business", 20.0, read=0, write=4_000),
        {"node": "tool", "phase": "attempt", "role": child, "tool": "sandbox_shell", "at": 121.0},
    ]


def test_each_role_has_its_calls_tokens_dollars_and_the_tool_waited_on() -> None:
    found = cold_calls.cold_calls(_trace(), _price)
    assert found["ttl_s"] == 300
    assert found["calls"] == 5
    assert found["cache_write_tokens"] == 41_000 + 12_000 + 13_000 + 6_000 + 70_000
    assert found["cost_usd"] == 1.42
    roles = found["roles"]
    assert roles["developer_children"] == {
        "calls": 1,
        "cache_write_tokens": 41_000,
        "cost_usd": 0.41,
        "tools": {"sandbox_shell": 1},
    }
    assert roles["integration"]["calls"] == 2
    assert roles["integration"]["cache_write_tokens"] == 25_000
    assert roles["test_preflight"]["tools"] == {"sandbox_shell": 1}
    assert roles["architect"] == {
        "calls": 1,
        "cache_write_tokens": 70_000,
        "cost_usd": 0.7,
        "tools": {"dispatch_research": 1},
    }
    assert roles["business"]["calls"] == 0 and roles["researchers"]["calls"] == 0
    assert set(roles) == set(cold_calls.ROLES)


def test_a_row_names_the_agent_the_wait_and_the_tool() -> None:
    rows = cold_calls.cold_calls(_trace(), _price)["rows"]
    assert rows[0] == {
        "role": "developer[test_preflight]",
        "group": "test_preflight",
        "call": 2,
        "wait_s": 325.0,
        "tool": "sandbox_shell",
        "tool_s": 310.0,
        "cache_read_tokens": 0,
        "cache_write_tokens": 6_000,
        "cost_usd": 0.06,
    }
    assert [row["role"] for row in rows] == [
        "developer[test_preflight]",
        "architect_design",
        "developer[S-1]",
        "developer[integration]",
        "developer[integration]",
    ], "in the order the run made them"
    assert rows[2]["tool"] == "sandbox_shell", "the longest tool of the wait, not the last"


def test_a_short_tool_inside_a_long_wait_is_not_the_tool_waited_on() -> None:
    """A role waiting for agents of its own: the listing it made in between explains nothing."""
    events = [
        _call("architect_design", 100.0, read=0, write=1_000),
        _tool("architect_design", 101.0, "shared_list", 0.1),
        _call("architect_design", 600.0, read=0, write=28_000),
    ]
    (row,) = cold_calls.cold_calls(events, _price)["rows"]
    assert row["tool"] is None and row["tool_s"] is None
    assert cold_calls.cold_calls(events, _price)["roles"]["architect"]["tools"] == {}


def test_two_launches_under_one_label_are_two_agents() -> None:
    """A second attempt's first call follows no wait of its own."""
    events = [
        _call("developer[S-1]", 100.0, read=0, write=1_000, box="child-1"),
        _call("developer[S-1]", 900.0, read=0, write=1_000, box="child-2"),
    ]
    assert cold_calls.cold_calls(events, _price)["calls"] == 0


def test_without_a_price_the_tokens_stand_and_the_dollars_say_why() -> None:
    found = cold_calls.cold_calls(_trace(), None)
    assert found["cache_write_tokens"] == 142_000
    assert found["cost_usd"] is None
    assert found["roles"]["architect"]["cost_usd"] is None


def test_a_trace_without_timed_calls_is_not_applicable() -> None:
    assert cold_calls.cold_calls([], _price) == {"not_applicable": cold_calls.NO_TIMED_CALLS}
    untimed = [{"node": "model", "phase": "call", "role": "business", "usage": {"input": 1}}]
    assert "not_applicable" in cold_calls.cold_calls(untimed, _price)
    assert "not_applicable" in cold_calls.cold_calls(["not an event", None], _price)


def test_the_rows_are_bounded() -> None:
    events: list[Any] = []
    for n in range(40):
        events.append(_call("developer[integration]", 1000.0 * n, read=0, write=10))
    found = cold_calls.cold_calls(events, _price)
    assert found["calls"] == 39 and len(found["rows"]) == cold_calls.ROWS_MAX
    assert found["rows"][0]["tool"] is None, "a wait no tool of the agent explains names none"


def test_the_profile_of_a_run_carries_it() -> None:
    source = Path(flow_facts.__file__).read_text(encoding="utf-8")
    assert '"cold_calls": cold_calls.cold_calls(' in source
    assert "x.profile.cold_calls" in (flow_facts.__doc__ or "")
