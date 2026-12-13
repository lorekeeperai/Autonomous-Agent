"""`x.profile.design` - the design stage's calls, tokens, dollars and seconds by phase.

The design role's model calls are attributed, from the usage each `model`/`call` event carries, to
the phases of a design: what it read before it sent its researchers, what it read after their
digests came back, the sketch, each scope round, the detail segments and the researchers. A trace
whose calls carry no usage of their own reads `not_applicable` with the reason.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import flow_facts

MODEL = "us.anthropic.claude-fable-5-2"
ROLE = "design_role_x"
T0 = 1_800_000_000.0


def _call(
    role: str, at: float, *, out: int, read: int, write: int, s: float = 5.0
) -> dict[str, Any]:
    return {
        "node": "model",
        "phase": "call",
        "role": role,
        "elapsed_s": s,
        "usage": {"input": 2, "output": out, "cache_read": read, "cache_write": write},
        "at": T0 + at,
    }


def _tool(role: str, at: float, tool: str, chars: int, s: float = 1.0) -> dict[str, Any]:
    return {
        "node": "tool",
        "phase": "result",
        "role": role,
        "tool": tool,
        "ok": True,
        "elapsed_s": s,
        "chars": chars,
        "at": T0 + at,
    }


def _trace(role: str = "architect_design") -> list[dict[str, Any]]:
    seg, res = f"{role}[segment-1]", f"{role}[research-1.1]"
    return [
        {"node": "role", "phase": "settings", "role": role, "model_id": MODEL, "at": T0}
        | {"tools_held": 3, "tool_definition_chars": 900},
        # Before the researchers: two calls, the second sends them.
        _call(role, 10, out=100, read=0, write=1000),
        _tool(role, 11, "shared_read", 400),
        _call(role, 20, out=300, read=1000, write=200),
        {"node": "research", "phase": "dispatch", "role": role, "dispatch": 1, "at": T0 + 20},
        # The researcher: two calls of its own, beside nothing else.
        _call(res, 30, out=50, read=0, write=500),
        _tool(res, 31, "search_code", 700),
        _call(res, 60, out=150, read=500, write=100),
        {"node": "research", "phase": "job", "role": role, "label": res, "status": "done"}
        | {"output_tokens": 200, "notes_chars": 640, "at": T0 + 60},
        {"node": "research", "phase": "done", "role": role, "elapsed_s": 40.0, "at": T0 + 60},
        _tool(role, 60, "dispatch_research", 5000, s=40.0),
        # After the digests: one call that reads, then the sketch.
        _call(role, 70, out=80, read=1200, write=1500),
        _tool(role, 72, "bash", 300, s=2.0),
        _tool(role, 73, "bash", 200, s=1.0),
        _call(role, 100, out=4000, read=2700, write=150, s=28.0),
        _tool(role, 100, "DesignSketch", 53, s=0.0),
        {"node": "architect_design", "phase": "shape", "round": 1, "at": T0 + 100},
        # One scope round, then the evidence round, which looks something up first.
        _call(role, 130, out=3900, read=2850, write=4100, s=29.0),
        _tool(role, 130, "DesignSketch", 53, s=0.0),
        {"node": "architect_design", "phase": "scope_reask", "round": 1, "at": T0 + 130},
        _call(role, 135, out=60, read=6950, write=3950),
        _tool(role, 136, "get_component", 250),
        _call(role, 160, out=3800, read=10900, write=310, s=24.0),
        _tool(role, 160, "DesignSketch", 53, s=0.0),
        {"node": "architect_design", "phase": "scope_reask", "round": 2, "kind": "evidence"}
        | {"at": T0 + 160},
        # One detail segment with a lone re-ask.
        {"node": "role", "phase": "settings", "role": seg, "model_id": MODEL, "at": T0 + 161},
        _call(seg, 170, out=20, read=0, write=900),
        _tool(seg, 171, "shared_read", 800),
        _call(seg, 200, out=2000, read=900, write=800, s=29.0),
        _tool(seg, 200, "StoryDetails", 53, s=0.0),
        _call(seg, 206, out=90, read=300, write=600),
        {"node": "segment", "phase": "story_reask", "role": role, "segment": 1}
        | {"alone": [{"story": "S-1", "output_tokens": 90, "elapsed_s": 5.0}], "at": T0 + 206},
        {"node": "segment", "phase": "exit", "role": role, "segment": 1, "at": T0 + 206},
        # Another role's call is not the design's.
        _call("developer[S-1]", 300, out=999, read=999, write=999),
    ]


def _x_dir(tmp_path: Path, trace: list[dict[str, Any]]) -> Path:
    x_dir = tmp_path / "aa-runs" / "demo-x-1"
    x_dir.mkdir(parents=True)
    (x_dir / "trace.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in trace), encoding="utf-8"
    )
    return x_dir


def test_the_design_calls_are_attributed_to_phases(tmp_path: Path) -> None:
    design = flow_facts.design_profile(_x_dir(tmp_path, _trace()))
    phases = design["phases"]

    assert list(phases) == [
        "explore_before_research",
        "explore_after_research",
        "sketch",
        "scope_round_1",
        "scope_evidence",
        "detail_segments",
        "researchers",
    ]
    counts = {
        name: (p["calls"], p["cache_write_tokens"], p["output_tokens"])
        for name, p in phases.items()
    }
    assert counts == {
        "explore_before_research": (2, 1200, 400),
        "explore_after_research": (1, 1500, 80),
        "sketch": (1, 150, 4000),
        "scope_round_1": (1, 4100, 3900),
        # The call that looked something up before the answer is the round's.
        "scope_evidence": (2, 4260, 3860),
        "detail_segments": (3, 2300, 2110),
        "researchers": (2, 600, 200),
    }
    total = design["total"]
    assert total["calls"] == 12
    assert total["cache_write_tokens"] == sum(c[1] for c in counts.values())
    assert total["cache_read_tokens"] == 1000 + 1200 + 2700 + 2850 + 6950 + 10900 + 900 + 300 + 500


def test_each_phase_is_priced_at_the_role_model_card_and_the_shares_add_up(tmp_path: Path) -> None:
    design = flow_facts.design_profile(_x_dir(tmp_path, _trace()))
    price = flow_facts._price_at(MODEL)
    sketch = design["phases"]["sketch"]

    assert design["model_id"] == MODEL
    assert sketch["cost_usd"] == pytest.approx(
        price(
            {
                "input_tokens": 2,
                "output_tokens": 4000,
                "cache_read_tokens": 2700,
                "cache_creation_tokens": 150,
            }
        ),
        abs=1e-4,
    )
    costs = [p["cost_usd"] for p in design["phases"].values()]
    assert sum(costs) == pytest.approx(design["total"]["cost_usd"], abs=1e-3)
    assert sum(p["cost_share"] for p in design["phases"].values()) == pytest.approx(1.0, abs=0.01)


def test_seconds_tools_and_the_wait_on_the_researchers(tmp_path: Path) -> None:
    phases = flow_facts.design_profile(_x_dir(tmp_path, _trace()))["phases"]

    before, after = phases["explore_before_research"], phases["explore_after_research"]
    # From the role's first event to the digests' return, less the 40 s it waited for them.
    assert before["span_s"] == 20.0 and before["research_wait_s"] == 40.0
    assert before["model_s"] == 10.0
    assert before["tools"]["by_tool"] == {
        "shared_read": {"calls": 1, "result_chars": 400},
        "dispatch_research": {"calls": 1, "result_chars": 5000},
    }
    assert after["tools"] == {
        "calls": 2,
        "result_chars": 500,
        "by_tool": {"bash": {"calls": 2, "result_chars": 500}},
    }
    assert after["span_s"] == 13.0 and after["tool_s"] == 3.0
    assert phases["sketch"]["span_s"] == 27.0 and phases["sketch"]["model_s"] == 28.0
    assert phases["scope_evidence"]["tools"]["by_tool"]["get_component"]["calls"] == 1
    # Sessions that run side by side: first event to last.
    assert phases["researchers"]["span_s"] == 30.0
    assert phases["detail_segments"]["span_s"] == 45.0


def test_researchers_segments_and_first_requests(tmp_path: Path) -> None:
    design = flow_facts.design_profile(_x_dir(tmp_path, _trace()))

    assert design["research"] == {
        "jobs": 1,
        "output_tokens": 200,
        "notes_chars": 640,
        "digest_chars": 5000,
    }
    assert design["segments"] == {
        "segments": 1,
        "reasks": 1,
        "reask_output_tokens": 90,
        "reask_s": 5.0,
    }
    assert design["first_request_tokens"] == {"design": 1002, "segment": 902, "researcher": 502}
    assert design["tool_definition_chars"] == 900


def test_another_roles_researchers_are_not_the_designs(tmp_path: Path) -> None:
    trace = _trace() + [_call("business[research-1.1]", 5, out=7, read=7, write=7)]
    design = flow_facts.design_profile(_x_dir(tmp_path, trace))
    assert design["phases"]["researchers"]["calls"] == 2


def test_a_design_without_researchers_or_scope_rounds(tmp_path: Path) -> None:
    role = "architect_design"
    trace = [
        _call(role, 10, out=100, read=0, write=1000),
        _call(role, 40, out=4000, read=1000, write=100),
        _tool(role, 40, "DesignSketch", 53),
        # A second sketch no scope event names: a re-ask of the sketch.
        _call(role, 70, out=4000, read=1100, write=4000),
        _tool(role, 70, "DesignSketch", 53),
    ]
    design = flow_facts.design_profile(_x_dir(tmp_path, trace))

    assert list(design["phases"]) == ["explore_before_research", "sketch", "sketch_reask"]
    assert design["research"] == {
        "jobs": 0,
        "output_tokens": 0,
        "notes_chars": 0,
        "digest_chars": 0,
    }
    # No settings event names the model: counted, not priced.
    assert design["phases"]["sketch"]["cost_usd"] == {"not_applicable": flow_facts.NO_DESIGN_MODEL}
    assert design["phases"]["sketch"]["cost_share"] == {
        "not_applicable": flow_facts.NO_DESIGN_MODEL
    }


def test_a_trace_recorded_before_per_call_usage_is_not_applicable(tmp_path: Path) -> None:
    trace = [{k: v for k, v in event.items() if k != "usage"} for event in _trace()]
    assert flow_facts.design_profile(_x_dir(tmp_path, trace)) == {
        "not_applicable": flow_facts.NO_DESIGN_CALL_USAGE
    }


def test_a_run_without_a_design_role_is_not_applicable(tmp_path: Path) -> None:
    trace = [_call("developer[S-1]", 300, out=9, read=9, write=9)]
    assert flow_facts.design_profile(_x_dir(tmp_path, trace)) == {
        "not_applicable": flow_facts.NO_DESIGN_CALLS
    }


def test_the_dump_carries_the_block(tmp_path: Path) -> None:
    x_dir = _x_dir(tmp_path, _trace())
    profile = flow_facts._x(tmp_path, x_dir)["profile"]
    assert profile["design"]["total"]["calls"] == 12
    assert "x.profile.design" in (flow_facts.__doc__ or "")
