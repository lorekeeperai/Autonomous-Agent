"""The dump carries a cost and time profile of arm X (`x.profile`).

Per role the model calls, the mean and peak prompt size of one call, the role's dollars and how
they split over cache read, cache write and output, its wall and shell seconds, its re-asks and
refusals; per stage the wall time and its share of the arm's wall; and the five largest of each.
A run recorded without a field reads `{"not_applicable": <reason>}` there.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import flow_facts
from autonomous_agent.harness.accounting import Usage, aggregate_cost_usd

MODEL = "us.anthropic.claude-fable-5-2"
T0 = 1_800_000_000.0


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _calls(role: str, sizes: list[tuple[int, int, float]]) -> list[dict[str, Any]]:
    """One `model`/`call` and one `model`/`context` event per (prompt tokens, output tokens, s)."""
    out: list[dict[str, Any]] = []
    for ordinal, (context, output, seconds) in enumerate(sizes, start=1):
        out.append({"node": "model", "phase": "call", "role": role, "elapsed_s": seconds})
        out.append(
            {
                "node": "model",
                "phase": "context",
                "role": role,
                "call": ordinal,
                "context_tokens": context,
                "output_tokens": output,
            }
        )
    return out


def _shell(role: str, seq: int, seconds: float) -> dict[str, Any]:
    return {
        "node": "tool",
        "phase": "result",
        "role": role,
        "seq": seq,
        "tool": "sandbox_shell",
        "ok": True,
        "elapsed_s": seconds,
    }


TRACE: list[dict[str, Any]] = [
    *_calls("developer[test_preflight]", [(1000, 100, 5.0)]),
    {
        "node": "test_preflight",
        "phase": "done",
        "role": "developer[test_preflight]",
        "elapsed_s": 90.0,
    },
    *_calls("business", [(1000, 200, 10.0), (3000, 200, 20.0)]),
    {"node": "business", "phase": "scope_reask", "role": "business", "reasked": ["a term"]},
    *_calls("business[research-1.1]", [(500, 50, 4.0)]),
    *_calls("business[research-2.1]", [(700, 50, 6.0)]),
    *_calls("architect_design", [(4000, 400, 30.0)]),
    *_calls("architect_design[segment-1]", [(6000, 600, 40.0), (8000, 200, 20.0)]),
    {"node": "architect_design", "phase": "scope_reask", "round": 1, "taken": True},
    {"node": "segment", "phase": "story_reask", "role": "architect_design", "segment": 1},
    *_calls("developer[S-1]", [(2000, 100, 10.0), (6000, 300, 10.0)]),
    _shell("developer[S-1]", 1, 12.5),
    *_calls("developer[S-2]", [(1000, 100, 10.0), (1000, 100, 10.0), (4000, 200, 15.0)]),
    _shell("developer[S-2]", 1, 7.5),
    {"node": "guardrail", "phase": "refused", "role": "developer[S-2]", "seq": 2, "rule": "find"},
    *_calls("developer[integration]", [(9000, 900, 60.0)]),
    _shell("developer[integration]", 1, 100.0),
]

BY_ROLE = {
    "business": {"input_tokens": 0, "output_tokens": 400, "cache_read_tokens": 3000, "cache_creation_tokens": 1000},
    "architect_design": {"input_tokens": 0, "output_tokens": 1200, "cache_read_tokens": 2000, "cache_creation_tokens": 16000},
    "researchers": {"input_tokens": 0, "output_tokens": 100, "cache_read_tokens": 200, "cache_creation_tokens": 1000},
    "developer": {"input_tokens": 0, "output_tokens": 800, "cache_read_tokens": 10000, "cache_creation_tokens": 4000},
    "developer[integration]": {"input_tokens": 0, "output_tokens": 900, "cache_read_tokens": 0, "cache_creation_tokens": 9000},
    "developer[test_preflight]": {"input_tokens": 0, "output_tokens": 100, "cache_read_tokens": 0, "cache_creation_tokens": 1000},
}  # fmt: skip

#: The stage artifacts and the second each was written at, counted from the prompt.
ARTIFACT_AT = {
    "prompt.md": 0,
    "requirements.json": 600,
    "design.json": 1500,
    "tasks.json": 2400,
    "status.md": 3000,
}


def _run(tmp_path: Path, *, journal: bool = True, trace: list[dict[str, Any]] | None = None) -> Any:
    run_dir = tmp_path / "run"
    x_dir = run_dir / "aa-runs" / "demo-x-1"
    _write_jsonl(x_dir / "trace.jsonl", TRACE if trace is None else trace)
    for name, at in ARTIFACT_AT.items():
        (x_dir / name).write_text("{}", encoding="utf-8")
        os.utime(x_dir / name, (T0 + at, T0 + at))
    if journal:
        usage = {"models_configured": [MODEL], "by_role": BY_ROLE}
        row = {"arm": "x", "trial": 1, "metrics": {"wall_clock_s": 3200.0, "usage": usage}}
        _write_jsonl(run_dir / "trials.jsonl", [row])
    return run_dir, x_dir


def _priced(**counters: int) -> float:
    return aggregate_cost_usd(Usage(**counters), MODEL)


def test_a_recorded_trace_gives_the_profile_per_role_and_per_stage(tmp_path: Path) -> None:
    run_dir, x_dir = _run(tmp_path)

    profile = flow_facts._x(run_dir, x_dir)["profile"]

    roles = profile["roles"]
    assert list(roles) == list(flow_facts.PROFILE_ROLES)
    business = roles["business"]
    assert business["model_calls"] == 2
    assert business["context_mean_tokens"] == 2000
    assert business["context_peak_tokens"] == 3000
    assert business["context_matches_usage"] is True
    assert business["reasks"] == 1 and business["refusals"] == 0
    # The same rates `role_usage` prices the row with, one counter at a time.
    parts = {
        "cache_read": _priced(cache_read_tokens=3000),
        "cache_write": _priced(cache_creation_tokens=1000),
        "output": _priced(output_tokens=400),
    }
    whole = sum(parts.values())
    assert business["cost_usd"] == flow_facts._role_usage(run_dir)["business"]["cost_usd"]
    assert business["cost_share"] == {
        "cache_read": round(parts["cache_read"] / whole, 3),
        "cache_write": round(parts["cache_write"] / whole, 3),
        "output": round(parts["output"] / whole, 3),
        "input": 0.0,
    }
    # In-process roles: the working time is the trace's call and tool seconds.
    assert business["wall_s"] == 30.0 and business["wall_source"] == "trace"
    # The Architect is its own calls and its segments'; a re-ask event without a role is its node's.
    architect = roles["architect"]
    assert architect["model_calls"] == 3
    assert architect["context_peak_tokens"] == 8000 and architect["context_mean_tokens"] == 6000
    assert architect["reasks"] == 2
    assert roles["researchers"]["model_calls"] == 2
    assert roles["researchers"]["context_mean_tokens"] == 600
    assert roles["integration"]["shell_s"] == 100.0 and roles["integration"]["shell_calls"] == 1
    assert roles["test_preflight"]["model_calls"] == 1

    children = roles["developer_children"]
    assert children["model_calls"] == 5 and children["context_peak_tokens"] == 6000
    assert children["shell_s"] == 20.0 and children["refusals"] == 1
    stories = children["stories"]
    assert list(stories) == ["S-1", "S-2"]
    assert stories["S-1"]["model_calls"] == 2 and stories["S-1"]["context_mean_tokens"] == 4000
    assert stories["S-2"]["context_peak_tokens"] == 4000 and stories["S-2"]["refusals"] == 1
    assert stories["S-1"]["shell_s"] == 12.5 and stories["S-1"]["wall_s"] == 32.5
    # No record prices a story of an in-process run: the group's dollars are shared out by the
    # story's prompt and output tokens, and the figure says it is an estimate.
    assert stories["S-1"]["cost_source"] == stories["S-2"]["cost_source"] == "estimate"
    assert stories["S-1"]["cost_usd"] > stories["S-2"]["cost_usd"] > 0
    assert stories["S-1"]["cost_usd"] + stories["S-2"]["cost_usd"] == pytest.approx(
        children["cost_usd"], abs=0.0002
    )

    stages = profile["stages"]
    assert list(stages) == list(flow_facts.PROFILE_STAGES)
    assert profile["wall_s"] == 3200.0
    assert stages["test_preflight"]["wall_s"] == 90.0
    assert stages["business"] == {"wall_s": 600.0, "share": 0.188, "source": "artifacts"}
    assert stages["architect"]["wall_s"] == 900.0
    assert stages["fan_out"]["wall_s"] == 900.0 and stages["integration"]["wall_s"] == 600.0
    assert "not_applicable" in stages["design_gate"]

    top = profile["top"]
    assert [entry["name"] for entry in top["cost"]] == sorted(
        (entry["name"] for entry in top["cost"]),
        key=lambda name: -next(e["cost_usd"] for e in top["cost"] if e["name"] == name),
    )
    assert len(top["cost"]) == len(top["wall"]) == flow_facts.PROFILE_TOP
    assert top["cost"][0]["name"] == "architect" and top["cost"][0]["kind"] == "role"
    assert {"S-1", "S-2"} & {e["name"] for e in top["cost"] if e["kind"] == "story"}
    assert top["wall"][0] == {"name": "architect", "kind": "stage", "wall_s": 900.0}


def test_sessions_time_the_roles_and_the_stages_where_the_run_recorded_them(tmp_path: Path) -> None:
    run_dir, x_dir = _run(tmp_path)
    rows: list[dict[str, Any]] = []
    for name, kind, label, story, start, seconds in (
        ("demo-preflight-1", "preflight", "developer[test_preflight]", None, 0, 80.0),
        ("demo-role-business-1", "role", "business", None, 0, 500.0),
        ("demo-researcher-business-1-1", "researcher", "business[research-1.1]", None, 50, 60.0),
        ("demo-researcher-business-2-1", "researcher", "business[research-2.1]", None, 50, 70.0),
        ("demo-role-architect_design-1", "role", "architect_design", None, 520, 800.0),
        ("demo-child-S-1-1", "child", "developer[S-1]", "S-1", 1350, 300.0),
        ("demo-child-S-2-1", "child", "developer[S-2]", "S-2", 1400, 400.0),
        ("demo-role-integration-1", "role", "developer[integration]", None, 1810, 700.0),
    ):
        base = {"name": name, "kind": kind, "label": label, "story": story}
        rows.append({**base, "status": "launched", "at": T0 + start})
        rows.append({**base, "status": "exited", "at": T0 + start + seconds, "elapsed_s": seconds})
    _write_jsonl(x_dir / "launches.jsonl", rows)
    usage = {"inputTokens": 0, "outputTokens": 400, "cacheReadInputTokens": 7000, "cacheWriteInputTokens": 1000}  # fmt: skip
    for directory, role, counters in (
        ("child-S-1-1", "developer[S-1]", usage),
        ("child-S-2-1", "developer[S-2]", {**usage, "cacheReadInputTokens": 3000}),
    ):
        agent = x_dir / "agents" / directory
        agent.mkdir(parents=True)
        (agent / "usage.json").write_text(json.dumps({"usage_by_role": {role: counters}}))

    profile = flow_facts._x(run_dir, x_dir)["profile"]

    roles, stages = profile["roles"], profile["stages"]
    assert roles["business"]["wall_s"] == 500.0 and roles["business"]["wall_source"] == "containers"
    assert roles["researchers"]["wall_s"] == 130.0 and roles["researchers"]["sessions"] == 2
    assert roles["developer_children"]["wall_s"] == 700.0
    story = roles["developer_children"]["stories"]["S-1"]
    assert story["wall_s"] == 300.0 and story["cost_source"] == "usage.json"
    assert story["cost_usd"] == _priced(
        output_tokens=400, cache_read_tokens=7000, cache_creation_tokens=1000
    )
    # The preflight runs beside Business - its stage says so and whether it held the arm.
    assert stages["test_preflight"] == {
        "wall_s": 80.0,
        "share": 0.025,
        "source": "containers",
        "overlapped": True,
        "on_critical_path": False,
    }
    assert stages["architect"]["wall_s"] == 800.0
    # From the Architect's exit to the first child's launch; from there to the last child's exit.
    assert stages["design_gate"]["wall_s"] == 30.0
    assert stages["fan_out"]["wall_s"] == 450.0
    assert stages["integration"]["wall_s"] == 700.0


def test_a_run_recorded_without_a_field_reads_not_applicable_with_its_reason(
    tmp_path: Path,
) -> None:
    trace = [e for e in TRACE if e.get("phase") != "context" and e.get("node") != "test_preflight"]
    run_dir, x_dir = _run(tmp_path, journal=False, trace=trace)
    (x_dir / "tasks.json").unlink()

    profile = flow_facts._x(run_dir, x_dir)["profile"]

    business = profile["roles"]["business"]
    assert business["model_calls"] == 2
    for field in ("context_mean_tokens", "context_peak_tokens", "cost_usd", "cost_share"):
        reason = business[field]["not_applicable"]
        assert isinstance(reason, str) and reason, field
    assert "context" in business["context_peak_tokens"]["not_applicable"]
    assert "trials.jsonl" in business["cost_usd"]["not_applicable"]
    assert business["shell_s"] == 0.0 and business["shell_calls"] == 0
    assert set(profile["wall_s"]) == {"not_applicable"}
    stages = profile["stages"]
    assert stages["business"]["wall_s"] == 600.0
    assert set(stages["business"]["share"]) == {"not_applicable"}
    assert set(stages["test_preflight"]) == {"not_applicable"}
    assert "tasks.json" in stages["fan_out"]["not_applicable"]
    assert profile["top"]["cost"] == {"not_applicable": business["cost_usd"]["not_applicable"]}
    assert [e["kind"] for e in profile["top"]["wall"]][:1] == ["stage"]

    # No trace at all: the block says so once.
    empty = tmp_path / "empty" / "aa-runs" / "demo-x-1"
    empty.mkdir(parents=True)
    assert set(flow_facts._x(tmp_path / "empty", empty)["profile"]) == {"not_applicable"}


def test_the_profile_is_documented_where_the_dump_keys_are_listed() -> None:
    text = flow_facts.__doc__ or ""
    assert "x.profile" in text
    for key in ("context_peak_tokens", "cost_share", "design_gate", "top"):
        assert key in text, key
