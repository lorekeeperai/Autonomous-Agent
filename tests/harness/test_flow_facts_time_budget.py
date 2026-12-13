"""The dump carries the time budget's record — `x.shape`, `x.budget`, the fan-out's `held_by` (and
each story's `waited_for`), the research cap and refusals, `effort_note` on `role_settings`,
`truncated` under `output_tools` — and the operator's documents name the settings and the defaults.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autonomous_agent.harness import flow_facts
from tests.harness.test_flow_facts import X_DIR, synthetic_run

ROOT = Path(__file__).resolve().parents[2]


def _append(path: Path, events: list[dict[str, Any]]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        for event in events:
            handle.write(json.dumps(event) + "\n")


def _trace_of(run: Path) -> Path:
    return run / "aa-runs" / X_DIR / "trace.jsonl"


def _text(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


def test_x_exposes_shape_budget_held_by_research_refused(tmp_path: Path) -> None:
    run = synthetic_run(tmp_path)
    bare = flow_facts.collect(run)["x"]
    assert bare["shape"] is None and bare["budget"] == []

    _append(
        _trace_of(run),
        [
            {
                "node": "architect_design",
                "phase": "shape",
                "round": 1,
                "depth": 5,
                "p0_count": 2,
                "p0_files": 9,
                "findings": ["depth: S-1 → S-2 → S-3 → S-4 → S-5 is 5 stories deep (max 3)", "x"],
            },
            {
                "node": "architect_design",
                "phase": "shape",
                "round": 2,
                "depth": 3,
                "p0_count": 1,
                "p0_files": 4,
                "findings": [],
                "taken": True,
            },
            {
                "node": "design_gate",
                "phase": "shape",
                "depth": 3,
                "p0_count": 1,
                "p0_files": 4,
                "findings": ["p0_files: S-1 writes under 6 paths (max 5)"],
                "reasked": True,
            },
            {"node": "task_gate", "phase": "shape", "task_findings": ["story_tasks: S-2 has 13"]},
            {
                "node": "budget",
                "phase": "phase",
                "elapsed": 3100,
                "remaining": 5600,
                "extended_to": 8700,
                "ceiling": 12600,
                "reason": "fan-out",
            },
            {
                "node": "budget",
                "phase": "phase",
                "elapsed": 9000,
                "remaining": 300,
                "extended_to": 9900,
                "ceiling": 12600,
                "reason": "integration floor",
            },
            {
                "node": "developer",
                "phase": "fanout",
                "role": "developer",
                "assigned": ["S-1", "S-2"],
                "wave": ["S-1"],
                "tail": ["S-2"],
                "held_by": {"S-2": ["dependency", "write_set"]},
                "budget_stopped": False,
                "not_run_budget": [],
            },
            {
                "node": "research",
                "phase": "dispatch",
                "role": "architect_design",
                "dispatch": 1,
                "jobs": 8,
                "cap": 8,
            },
            {
                "node": "research",
                "phase": "refused",
                "role": "architect_design",
                "dispatch": 2,
                "requested": 10,
                "admitted": 0,
                "reason": "research dispatches capped at 1 per run",
            },
        ],
    )
    x = flow_facts.collect(run)["x"]

    shape = x["shape"]
    assert (shape["depth"], shape["p0_count"], shape["p0_files"]) == (3, 1, 4)
    assert shape["findings"] == ["p0_files: S-1 writes under 6 paths (max 5)"]
    assert shape["reasked"] is True
    assert shape["task_findings"] == ["story_tasks: S-2 has 13"]
    assert [r["round"] for r in shape["rounds"]] == [1, 2]
    assert shape["rounds"][0]["findings"] and shape["rounds"][1]["taken"] is True
    assert shape["row"] == "shape: depth 3 · p0 1 · findings 1 · re-asked yes"

    assert [b["extended_to"] for b in x["budget"]] == [8700, 9900]
    assert x["budget"][1] == {
        "elapsed": 9000,
        "remaining": 300,
        "extended_to": 9900,
        "ceiling": 12600,
        "reason": "integration floor",
    }

    fanout = x["trace"]["fanout"]
    assert fanout["held_by"] == {"S-2": ["dependency", "write_set"]}
    assert fanout["budget_stopped"] is False and fanout["not_run_budget"] == []
    waited = {s["id"]: s["waited_for"] for s in x["stories"]}
    assert waited == {"S-1": "", "S-2": "dependency, write_set"}

    research = x["trace"]["research"]["architect_design"]
    assert research["cap"] == 8 and research["dispatches"] == 1
    assert research["refused"] == [
        {
            "dispatch": 2,
            "requested": 10,
            "admitted": 0,
            "reason": "research dispatches capped at 1 per run",
        }
    ]


def test_x_shape_without_the_gate_and_held_by_absent(tmp_path: Path) -> None:
    """A run that stopped before the design gate still shows the Architect's rounds; a `fanout` event
    without `held_by` reads `held_by` `{}` and every story's `waited_for` `None` (not recorded)."""
    run = synthetic_run(tmp_path)
    _append(
        _trace_of(run),
        [
            {
                "node": "architect_design",
                "phase": "shape",
                "round": 1,
                "depth": 2,
                "p0_count": 1,
                "p0_files": 2,
                "findings": [],
            },
            {"node": "developer", "phase": "fanout", "role": "developer", "assigned": ["S-1"]},
        ],
    )
    x = flow_facts.collect(run)["x"]
    assert x["shape"]["row"] == "shape: depth 2 · p0 1 · findings 0 · re-asked no"
    assert x["shape"]["task_findings"] is None
    assert x["trace"]["fanout"]["held_by"] == {}
    assert {s["waited_for"] for s in x["stories"]} == {None}


def test_role_settings_keep_effort_note(tmp_path: Path) -> None:
    run = synthetic_run(tmp_path)
    meta_path = run / "run-meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["role_settings"] = {
        "business": {
            "model_id": "us.anthropic.claude-haiku-4-5-20251001-v1:0",
            "effort": "",
            "effort_note": "effort_unsupported: haiku",
        }
    }
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    event = {
        "node": "role",
        "phase": "settings",
        "role": "business",
        "model_id": "us.anthropic.claude-haiku-4-5-20251001-v1:0",
        "effort": "",
        "effort_note": "effort_unsupported: haiku",
        "max_tokens": 80000,
        "read_timeout": 1454,
        "thinking_display": "summarized",
        "context_clear_at": 0,
        "context_keep_turns": 8,
    }
    _append(_trace_of(run), [event])
    facts = flow_facts.collect(run)
    business = [r for r in facts["x"]["role_settings"] if r.get("role") == "business"]
    assert business[-1] == event
    assert facts["meta"]["role_settings"]["business"]["effort_note"] == "effort_unsupported: haiku"


def test_output_tools_count_truncated(tmp_path: Path) -> None:
    run = synthetic_run(tmp_path)
    _append(
        _trace_of(run),
        [
            {"node": "tool", "phase": "result", "role": "architect_design", "tool": "StoryDetails"},
            {
                "node": "segment",
                "phase": "description_truncated",
                "role": "architect_design",
                "segment": 2,
                "stories": ["S-4", "S-5"],
            },
            {
                "node": "segment",
                "phase": "description_truncated",
                "role": "architect_design",
                "segment": 3,
                "stories": ["S-7"],
            },
        ],
    )
    tools = flow_facts.collect(run)["x"]["trace"]["output_tools"]
    assert tools["StoryDetails"] == {"ok": 1, "failed": 0, "truncated": 3}
    assert "truncated" not in tools["PlanSketch"], "only a tool that truncated carries the key"


def test_docs_name_the_new_settings_and_defaults() -> None:
    guide = _text("docs/operator-guide.md")
    assert "--model" in guide

    gotchas = _text("docs/gotchas.md")
    for needle in ("export_role_models", "DEFAULT_MAX_TOKENS", "execution_timeout"):
        assert needle in gotchas, needle
    assert "12,900 s" in gotchas and "12,600 s" in gotchas
