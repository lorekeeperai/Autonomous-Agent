"""`x.profile.design.reads` - what the design stage reads, per call.

Measure only. The design profile adds a phase's calls up; this gives the figure per call or per
agent: what one call costs once the research digests are in the role's context, how many calls a
detail agent makes through the shell against the store, and whether any agent reads the same text
twice. `autonomous_agent/harness/design_reads.py` answers them from the trace:
`per_call` by phase, `segments` per agent with the tool calls by kind, `repeats` (the same tool
with the same arguments and the same result size: within one agent, across detail agents, and a
read the design role itself had made), `first_calls` and `cold_calls` (a call that read no cached
token, with the wait before it against the cache's lifetime). Synthetic names only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autonomous_agent.harness import design_reads, flow_facts
from autonomous_agent.harness.design_reads import CACHE_TTL_S, NO_DESIGN_USAGE, reads

MODEL = "us.anthropic.claude-fable-5-2"
ROLE = "architect_design"
SEG1, SEG2 = f"{ROLE}[segment-1]", f"{ROLE}[segment-2]"
T0 = 1_800_000_000.0


def _call(role: str, at: float, *, read: int, write: int, out: int = 100, s: float = 5.0) -> Any:
    return {
        "node": "model",
        "phase": "call",
        "role": role,
        "elapsed_s": s,
        "usage": {"input": 4, "output": out, "cache_read": read, "cache_write": write},
        "at": T0 + at,
    }


def _tool(role: str, seq: int, at: float, tool: str, args: Any, chars: int) -> list[Any]:
    base = {"node": "tool", "role": role, "seq": seq, "tool": tool}
    return [
        base | {"phase": "attempt", "args": args, "at": T0 + at},
        base | {"phase": "result", "ok": True, "elapsed_s": 1.0, "chars": chars, "at": T0 + at + 1},
    ]


def _trace() -> list[Any]:
    return [
        {"node": "role", "phase": "settings", "role": ROLE, "model_id": MODEL, "at": T0},
        _call(ROLE, 10, read=0, write=1000),
        *_tool(ROLE, 1, 10, "list_parts", {}, 4000),
        *_tool(ROLE, 2, 10, "shared_read", {"path": "notes/a.md"}, 700),
        _call(ROLE, 20, read=1000, write=1200, out=3000),
        *_tool(ROLE, 3, 20, "DesignSketch", {"stories": []}, 53),
        # Two detail agents start together: neither reads what the other writes.
        _call(SEG1, 30, read=0, write=900),
        *_tool(SEG1, 1, 30, "list_parts", {}, 4000),
        *_tool(SEG1, 2, 30, "shared_read", {"path": "notes/a.md"}, 700),
        *_tool(SEG1, 3, 30, "bash", {"command": "grep -rn Ledger part-a/src"}, 300),
        _call(SEG2, 30, read=0, write=950),
        *_tool(SEG2, 1, 30, "list_parts", {}, 4000),
        *_tool(SEG2, 2, 30, "search_code", {"query": "ledger"}, 500),
        _call(SEG1, 40, read=900, write=1300),
        *_tool(SEG1, 4, 40, "bash", {"command": "grep -rn Ledger part-a/src"}, 300),
        *_tool(SEG1, 5, 40, "bash", {"command": "grep -rn Ledger part-a/src"}, 310),
        _call(SEG1, 50, read=2200, write=400, out=2000),
        *_tool(SEG1, 6, 50, "StoryDetails", {"stories": []}, 53),
        _call(SEG2, 45, read=950, write=1100, out=1500),
        *_tool(SEG2, 3, 45, "StoryDetails", {"stories": []}, 53),
        # A lone ask on the first agent, another output tool: nothing cached is read.
        _call(SEG1, 60, read=0, write=300, out=900),
        *_tool(SEG1, 7, 60, "DescriptionRewrite", {"description": "x"}, 53),
        # The role's one look after the detail calls, past the cache's lifetime.
        _call(ROLE, 20 + CACHE_TTL_S + 60, read=0, write=2500),
    ]


def test_detail_agents_are_counted_per_agent_and_by_the_kind_of_tool() -> None:
    got = reads(_trace())["segments"]
    assert got["agents"] == 2
    assert got["model_calls"] == 6 and got["model_calls_per_agent"] == 3.0
    assert got["tool_calls"] == {"shell": 3, "store": 3, "shared": 1, "files": 0}
    assert got["shell_calls_per_agent"] == 1.5 and got["store_calls_per_agent"] == 1.5


def test_a_repeat_is_the_same_tool_arguments_and_result_size() -> None:
    got = reads(_trace())["repeats"]
    # The same command with the same result once more; the third run returned another size.
    assert got["within_agent"] == {"calls": 1, "result_chars": 300, "by_tool": {"bash": 1}}
    # The parts list was fetched by both agents: one fetch beyond the first.
    assert got["across_agents"] == {"calls": 1, "result_chars": 4000, "by_tool": {"list_parts": 1}}
    # What a detail agent read that the role itself had read: its own copy, not a repeat it holds.
    assert got["held_by_role"] == {
        "calls": 3,
        "result_chars": 8700,
        "by_tool": {"list_parts": 2, "shared_read": 1},
    }
    assert "StoryDetails" not in json.dumps(got), "an answer is not a read"


def test_a_call_that_read_no_cache_is_listed_with_the_wait_before_it() -> None:
    got = reads(_trace())
    assert got["first_calls"] == {
        "segment": {"agents": 2, "read_some": 0, "cache_read_tokens": 0, "cache_write_tokens": 1850}
    }
    cold = got["cold_calls"]
    assert cold["ttl_s"] == CACHE_TTL_S and cold["calls"] == 2 and cold["over_ttl"] == 1
    assert cold["cache_write_tokens"] == 2800
    lone, look = cold["rows"]
    assert lone == {
        "role": SEG1,
        "call": 4,
        "wait_s": 5.0,
        "previous_request_tokens": 2604,
        "cache_write_tokens": 300,
        "previous_output_tool": "StoryDetails",
        "output_tool": "DescriptionRewrite",
    }
    assert look["role"] == ROLE and look["wait_s"] == CACHE_TTL_S + 55.0
    assert look["previous_output_tool"] == "DesignSketch" and look["output_tool"] is None


def test_per_call_figures_come_from_the_profiles_phases() -> None:
    phases = {
        "explore_before_research": {"calls": 4, "cache_read_tokens": 200_000, "cost_usd": 0.4},
        "explore_after_research": {"calls": 2, "cache_read_tokens": 500_000, "cost_usd": 0.7},
        "sketch": {"calls": 1, "cache_read_tokens": 9, "cost_usd": {"not_applicable": "no card"}},
    }
    assert reads(_trace(), phases)["per_call"] == {
        "explore_before_research": {
            "calls": 4,
            "cache_read_tokens_per_call": 50_000,
            "cost_usd_per_call": 0.1,
        },
        "explore_after_research": {
            "calls": 2,
            "cache_read_tokens_per_call": 250_000,
            "cost_usd_per_call": 0.35,
        },
        "sketch": {"calls": 1, "cache_read_tokens_per_call": 9, "cost_usd_per_call": None},
    }


def test_another_roles_agents_and_a_trace_without_usage_are_not_read() -> None:
    other = [
        _call("developer[S-1]", 10, read=0, write=10),
        *_tool("developer[S-1]", 1, 10, "bash", {"command": "ls"}, 5),
    ]
    assert reads(other) == {"not_applicable": NO_DESIGN_USAGE}
    bare = [{"node": "model", "phase": "call", "role": ROLE, "at": T0}]
    assert reads(bare) == {"not_applicable": NO_DESIGN_USAGE}
    assert reads([None, {"node": 3}, "x"]) == {"not_applicable": NO_DESIGN_USAGE}  # type: ignore[list-item]


def test_the_rows_are_bounded() -> None:
    events: list[Any] = [_call(ROLE, 0, read=0, write=10)]
    events += [_call(ROLE, 10 * n, read=0, write=10) for n in range(1, 40)]
    cold = reads(events)["cold_calls"]
    assert cold["calls"] == 39 and len(cold["rows"]) == design_reads.COLD_ROWS_MAX


def test_the_design_profile_carries_the_reads(tmp_path: Path) -> None:
    (tmp_path / "trace.jsonl").write_text("".join(json.dumps(e) + "\n" for e in _trace()))
    profile = flow_facts.design_profile(tmp_path)
    assert profile["reads"]["segments"]["agents"] == 2
    assert profile["reads"]["cold_calls"]["over_ttl"] == 1
    per_call = profile["reads"]["per_call"]
    assert set(per_call) == set(profile["phases"])
    seg = profile["phases"]["detail_segments"]
    assert per_call["detail_segments"]["cost_usd_per_call"] == round(seg["cost_usd"] / 6, 4)
    # A generator of events is read as a list of them.
    again = flow_facts.design_profile(tmp_path, iter(_trace()))
    assert again["reads"] == profile["reads"]
