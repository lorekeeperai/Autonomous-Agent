"""The dump reads the stamps and the call usage of the trace.

`x.profile.critical_path` is exact on a run whose roles ran in-process when the events carry `at`
(`source: events`); a role's and a story's figures come from the usage each `model`/`call` event
carries, with cache read and cache write apart (`call_usage`); a session's events recorded twice
in a run directory are read once (`trace_events`). A trace without them reads from the artifacts
and the context events, the key `not_applicable`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import flow_facts
from tests.unit.test_aa793_dump_cost_profile import T0, TRACE, _priced, _run, _write_jsonl


def _stamped(trace: list[dict[str, Any]], at: dict[str, float]) -> list[dict[str, Any]]:
    """`trace` with every event stamped: a role's events at `at[role]`, one second apart."""
    seen: dict[str, int] = {}
    out = []
    for event in trace:
        role = str(event.get("role") or event.get("node"))
        seen[role] = seen.get(role, 0) + 1
        out.append({**event, "at": T0 + at.get(role, 0.0) + seen[role]})
    return out


# --- when -----------------------------------------------------------------------------------


def test_stamped_events_give_the_exact_critical_path_of_an_in_process_run(tmp_path: Path) -> None:
    trace = _stamped(TRACE, {"developer[S-1]": 1700.0, "developer[S-2]": 1650.0})
    done = next(e for e in trace if e.get("node") == "test_preflight")
    done["at"] = T0 + 95.5
    run_dir, x_dir = _run(tmp_path, trace=trace)

    profile = flow_facts._x(run_dir, x_dir)["profile"]

    # The artifacts say 1500 (design.json): the design gate ran after it, and the events know.
    assert profile["critical_path"] == {
        "preflight_end": flow_facts.iso(T0 + 95.5),
        "first_child_start": flow_facts.iso(T0 + 1651.0),
        "slack_s": 1555.5,
        "on_critical_path": False,
        "source": "events",
    }
    assert profile["stages"]["test_preflight"]["on_critical_path"] is False


def test_an_unstamped_trace_keeps_the_artifacts_lower_bound(tmp_path: Path) -> None:
    run_dir, x_dir = _run(tmp_path)
    path = flow_facts._x(run_dir, x_dir)["profile"]["critical_path"]
    assert path["source"] == "artifacts" and path["slack_s"] == 1410.0


def test_a_stamped_preflight_without_a_stamped_child_falls_back(tmp_path: Path) -> None:
    trace = [dict(e) for e in TRACE]
    next(e for e in trace if e.get("node") == "test_preflight")["at"] = T0 + 95.5
    run_dir, x_dir = _run(tmp_path, trace=trace)
    assert flow_facts._x(run_dir, x_dir)["profile"]["critical_path"]["source"] == "artifacts"


def test_sessions_still_give_the_path_where_the_run_recorded_them(tmp_path: Path) -> None:
    trace = _stamped(TRACE, {"developer[S-1]": 1700.0, "developer[S-2]": 1650.0})
    run_dir, x_dir = _run(tmp_path, trace=trace)
    rows = []
    for name, kind, label, story, start, seconds in (
        ("demo-preflight-1", "preflight", "developer[test_preflight]", None, 0, 80.0),
        ("demo-child-S-1-1", "child", "developer[S-1]", "S-1", 1350, 300.0),
    ):
        base = {"name": name, "kind": kind, "label": label, "story": story}
        rows.append({**base, "status": "launched", "at": T0 + start})
        rows.append({**base, "status": "exited", "at": T0 + start + seconds, "elapsed_s": seconds})
    _write_jsonl(x_dir / "launches.jsonl", rows)
    path = flow_facts._x(run_dir, x_dir)["profile"]["critical_path"]
    # A child's launch precedes its first event: the session record is the start.
    assert path["source"] == "containers" and path["slack_s"] == 1270.0


# --- how much -------------------------------------------------------------------------------


def _with_usage(trace: list[dict[str, Any]], role: str, usages: list[dict[str, int]]) -> None:
    calls = [e for e in trace if e.get("role") == role and e.get("phase") == "call"]
    assert len(calls) == len(usages)
    for event, usage in zip(calls, usages, strict=True):
        event["usage"] = usage


def test_per_call_usage_gives_the_cache_split_and_the_context_figures(tmp_path: Path) -> None:
    trace = [dict(e) for e in TRACE]
    _with_usage(
        trace,
        "business",
        [
            {"input": 10, "output": 200, "cache_write": 990},
            {"input": 20, "output": 200, "cache_read": 990, "cache_write": 2990},
        ],
    )
    # The lagged context events of the role are dropped: the calls alone carry the sizes.
    trace = [e for e in trace if not (e.get("role") == "business" and e.get("phase") == "context")]
    run_dir, x_dir = _run(tmp_path, trace=trace)

    roles = flow_facts._x(run_dir, x_dir)["profile"]["roles"]

    business = roles["business"]
    assert business["call_usage"] == {
        "calls": 2,
        "input_tokens": 30,
        "output_tokens": 400,
        "cache_read_tokens": 990,
        "cache_write_tokens": 3980,
        "cache_read_share": 0.198,
    }
    assert business["context_mean_tokens"] == 2500 and business["context_peak_tokens"] == 4000
    # A role whose calls carry no usage reads from its context events, the key with its reason.
    architect = roles["architect"]
    assert set(architect["call_usage"]) == {"not_applicable"}
    assert architect["context_peak_tokens"] == 8000 and architect["context_mean_tokens"] == 6000


def test_a_role_with_usage_on_some_calls_only_keeps_the_context_events(tmp_path: Path) -> None:
    trace = [dict(e) for e in TRACE]
    calls = [e for e in trace if e.get("role") == "business" and e.get("phase") == "call"]
    calls[0]["usage"] = {"input": 5, "output": 1, "cache_read": 7, "cache_write": 9}
    run_dir, x_dir = _run(tmp_path, trace=trace)

    business = flow_facts._x(run_dir, x_dir)["profile"]["roles"]["business"]

    assert business["context_mean_tokens"] == 2000 and business["context_peak_tokens"] == 3000
    assert business["call_usage"]["calls"] == 1
    assert business["call_usage"]["cache_read_tokens"] == 7


def test_a_story_of_an_in_process_run_is_priced_from_its_calls(tmp_path: Path) -> None:
    trace = [dict(e) for e in TRACE]
    _with_usage(
        trace,
        "developer[S-1]",
        [
            {"input": 0, "output": 100, "cache_read": 0, "cache_write": 2000},
            {"input": 0, "output": 300, "cache_read": 2000, "cache_write": 4000},
        ],
    )
    run_dir, x_dir = _run(tmp_path, trace=trace)

    stories = flow_facts._x(run_dir, x_dir)["profile"]["roles"]["developer_children"]["stories"]

    assert stories["S-1"]["cost_source"] == "calls"
    assert stories["S-1"]["cost_usd"] == pytest.approx(
        _priced(output_tokens=400, cache_read_tokens=2000, cache_creation_tokens=6000), abs=0.0001
    )
    assert stories["S-1"]["call_usage"]["cache_write_tokens"] == 6000
    # The story whose calls carry none keeps the estimate.
    assert stories["S-2"]["cost_source"] == "estimate"
    assert set(stories["S-2"]["call_usage"]) == {"not_applicable"}


# --- once -----------------------------------------------------------------------------------


def _hosted(tmp_path: Path) -> Path:
    """A run directory of sessions: each session's events in its own trace and, tailed, in the
    run's (with `container` and `run_seq`); one session whose events were never tailed."""
    x_dir = tmp_path / "run" / "aa-runs" / "demo-x-1"
    own: dict[str, Any] = {"node": "pipeline", "phase": "started"}
    first: list[dict[str, Any]] = [
        {"node": "model", "phase": "call", "role": "business", "elapsed_s": 1.0},
        {"node": "model", "phase": "call", "role": "business", "elapsed_s": 1.0},
        {"node": "tool", "phase": "attempt", "role": "business", "seq": 1, "args": {"q": "x"}},
    ]
    second = [{"node": "model", "phase": "call", "role": "business[research-1.1]"}]
    merged: list[dict[str, Any]] = [own]
    for seq, event in enumerate(first, start=1):
        merged.append({**event, "container": "session-abc", "run_seq": seq})
    # The copy of an oversize event lost its arguments on the way.
    merged[-1] = {k: v for k, v in merged[-1].items() if k != "args"} | {"args_omitted": "oversize"}
    _write_jsonl(x_dir / "trace.jsonl", merged)
    _write_jsonl(x_dir / "agents" / "role-business-1" / "trace.jsonl", first)
    (x_dir / "agents" / "role-business-1" / "launch.json").write_text(
        json.dumps({"launch_id": "session-abc"}), encoding="utf-8"
    )
    _write_jsonl(x_dir / "agents" / "researcher-business-1-1" / "trace.jsonl", second)
    return x_dir


def test_a_session_s_events_recorded_twice_are_read_once(tmp_path: Path) -> None:
    x_dir = _hosted(tmp_path)

    read = list(flow_facts.trace_events(x_dir))

    # 1 of the run's own + 3 of the tailed session + 1 of the session nobody tailed; a glob over
    # every trace file of the directory reads 8.
    assert len(read) == 5
    assert [agent for agent, _ in read] == [
        None,
        "role-business-1",
        "role-business-1",
        "role-business-1",
        "researcher-business-1-1",
    ]
    # Two identical events of one session are two events.
    assert sum(1 for _, e in read if e.get("phase") == "call" and e.get("role") == "business") == 2
    assert read[-1][1] == {"node": "model", "phase": "call", "role": "business[research-1.1]"}


def test_a_run_of_in_process_roles_reads_its_one_trace(tmp_path: Path) -> None:
    _run_dir, x_dir = _run(tmp_path)
    assert [event for _, event in flow_facts.trace_events(x_dir)] == TRACE
    assert list(flow_facts.trace_events(tmp_path / "nowhere")) == []


def test_the_profile_counts_a_session_nobody_tailed(tmp_path: Path) -> None:
    x_dir = _hosted(tmp_path)
    roles = flow_facts._x(x_dir.parents[1], x_dir)["profile"]["roles"]
    assert roles["business"]["model_calls"] == 2
    assert roles["researchers"]["model_calls"] == 1


def test_the_new_keys_are_documented_where_the_dump_keys_are_listed() -> None:
    text = flow_facts.__doc__ or ""
    for key in ("call_usage", "cache_read_share", "source: events", "trace_events"):
        assert key in text, key
