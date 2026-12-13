"""`autonomous_agent/harness/plan_measures.py` — the plan-measures table, read from an arm-X
run record.

Free: the synthetic record is built under `tmp_path` and every expected number is computed by hand in
the test from the artifact it writes. The pinned read goes through `recorded_runs.pinned_run` and skips
when the pinned run is not in this checkout.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness.accounting import Usage, aggregate_cost_usd
from autonomous_agent.harness.plan_measures import (
    BEFORE_FIRST_EDIT,
    CHILD_MODEL_MINUTES,
    DESCRIPTION_BUDGET,
    EDIT_COMMANDS,
    PLAN_WINDOW,
    ROLE_COUNTERS,
    ROWS,
    STEP_BUDGET,
    main,
    measure_run,
    render_role_rows,
    render_table,
    role_usage,
)
from tests.harness.recorded_runs import pinned_run

BEFORE_RUN = "benchmark-mojaloop-2-binding-price-04112026T1435"
BEFORE_AA_RUN = "aa-runs/mojaloop-2-binding-price-x-1"

NOTE = (
    "# Quote price\n\n`QuotePriceModel.insert(quote)` writes `quotePrice`; `npm run test:unit`.\n"
)
S1_DESCRIPTION = (
    "Add `QuotePriceModel.insert(quote)` over the `quotePrice` table; raise `FSPIOPError` on a "
    "duplicate."
)
S2_DESCRIPTION = (
    "Expose `GET /quotes/{id}/price`." + " x" * 700
)  # 1,431 chars: over the 1,200 budget


def _story(sid: str, description: str, test_plan: list[str]) -> dict[str, Any]:
    return {
        "id": sid,
        "requirement_ids": ["R-1"],
        "title": f"Story {sid}",
        "description": description,
        "test_plan": test_plan,
        "measurable_done": "the test passes",
    }


def _task(tid: str, story: str, title: str, steps: list[str]) -> dict[str, Any]:
    return {
        "id": tid,
        "title": title,
        "requirement_ids": ["R-1"],
        "story_ids": [story],
        "steps": steps,
    }


def _guidance() -> dict[str, Any]:
    return {
        "queries": ["conventions"],
        "sources": ["standards@main::docs"],
        "fallback_used": False,
        "fallback_file": None,
        "summary": "the house template",
    }


def _blast_radius() -> dict[str, Any]:
    return {"changed": [], "traced": [], "impacts": [], "summary": "purely additive"}


def _deviation(n: int) -> dict[str, Any]:
    return {"design_said": f"S-1 test_plan[{n}]", "built": "a route", "why": "the schema differs"}


LONG_STEP = "replace the handler body with the new model call and the error mapping " * 3  # > 160

TASKS = [
    _task(
        "T-1", "S-1", "add QuotePriceModel.insert", ["add QuotePriceModel.insert over quotePrice"]
    ),
    _task("T-2", "S-1", "test it", ["tape test under test/unit", LONG_STEP]),
    _task("T-3", "S-2", "route", []),
]


def _model(role: str, elapsed: float) -> dict[str, Any]:
    return {"node": "model", "phase": "call", "role": role, "elapsed_s": elapsed}


def _attempt(role: str, tool: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"node": "tool", "phase": "attempt", "role": role, "tool": tool, "args": args or {}}


#: Child S-1: 60 s before its first edit (the 10 + 20 + 30 calls), then the PlanSketch's own call
#: (40) and the calls up to the last TaskDetails (50, 60) make the window 150 s; 70 s after. Child
#: S-2: 6 s, never edits (all of it "before the first edit"), writes its plan in the 2 + 3 window; a
#: `view` is not an edit. The integration pass, the preflight, a researcher and the Architect are not
#: children; a `context` event and a call without `elapsed_s` count nothing.
TRACE: list[dict[str, Any]] = [
    _model("architect_design", 1000.0),
    _model("developer[test_preflight]", 500.0),
    _model("developer[integration]", 400.0),
    _model("business[research-1.1]", 300.0),
    _model("developer[S-1]", 10.0),
    _attempt("developer[S-1]", "sandbox_file_editor", {"command": "view", "path": "/w/a.js"}),
    _model("developer[S-1]", 20.0),
    _attempt("developer[S-1]", "sandbox_shell", {"command": "ls"}),
    _model("developer[S-1]", 30.0),
    _attempt(
        "developer[S-1]", "sandbox_file_editor", {"command": "str_replace", "path": "/w/a.js"}
    ),
    _model("developer[S-1]", 40.0),
    _attempt("developer[S-1]", "PlanSketch", {"markdown": "..."}),
    _model("developer[S-1]", 50.0),
    _attempt("developer[S-1]", "TaskDetails", {"tasks": []}),
    _model("developer[S-1]", 60.0),
    _attempt("developer[S-1]", "TaskDetails", {"tasks": []}),
    _model("developer[S-1]", 70.0),
    {"node": "model", "phase": "context", "role": "developer[S-1]", "context_tokens": 1},
    _model("developer[S-2]", 1.0),
    _attempt("developer[S-2]", "sandbox_file_editor", {"command": "view", "path": "/w/b.js"}),
    _model("developer[S-2]", 2.0),
    _attempt("developer[S-2]", "PlanSketch", {"markdown": "..."}),
    _model("developer[S-2]", 3.0),
    _attempt("developer[S-2]", "TaskDetails", {"tasks": []}),
    {"node": "model", "phase": "call", "role": "developer[S-2]", "elapsed_s": None},
]


def _write_run(run_dir: Path) -> None:
    design = {
        "markdown": "## Overview\n\nOne model.",
        "stories": [
            _story("S-1", S1_DESCRIPTION, ["Unit: `QuotePriceModel.insert` writes one row."]),
            _story("S-2", S2_DESCRIPTION, ["Unit: 404 on an unknown id."]),
        ],
        "guidance": _guidance(),
        "blast_radius": _blast_radius(),
    }
    plan = {
        "markdown": "Three tasks.",
        "tasks": TASKS,
        "guidance": _guidance(),
        "blast_radius": _blast_radius(),
        "deviations": [_deviation(1), _deviation(2)],
    }
    run_dir.mkdir(parents=True)
    (run_dir / "design.json").write_text(json.dumps(design), encoding="utf-8")
    (run_dir / "tasks.json").write_text(json.dumps(plan), encoding="utf-8")
    notes = run_dir / "shared" / "design" / "notes"
    notes.mkdir(parents=True)
    (notes / "quote-price.md").write_text(NOTE, encoding="utf-8")
    (run_dir / "trace.jsonl").write_text(
        "\n".join(json.dumps(event) for event in TRACE) + "\n", encoding="utf-8"
    )


def test_measure_run_on_a_synthetic_record(tmp_path: Path) -> None:
    run_dir = tmp_path / "x-1"
    _write_run(run_dir)
    got = measure_run(run_dir)

    # Stories: the description lengths, median and max, count over the 1,200 budget.
    lengths = sorted([len(S1_DESCRIPTION), len(S2_DESCRIPTION)])
    assert got["stories"] == 2
    assert got["description_median"] == pytest.approx(sum(lengths) / 2)
    assert got["description_max"] == lengths[-1]
    assert DESCRIPTION_BUDGET == 1_200 and got["description_over_budget"] == 1

    # Story vs notes: S-1's four fragments (three in the description, one in the test plan) — three in
    # the note (`QuotePriceModel.insert(quote)`, `quotePrice`, `QuotePriceModel.insert`); S-2's one, not.
    assert (got["story_notes_matched"], got["story_notes_total"]) == (3, 5)
    assert got["story_notes_share"] == pytest.approx(3 / 5)

    # Task vs story: S-1's tasks' step tokens against S-1's text; S-2's task has no steps.
    s1_tokens = {
        "QuotePriceModel.insert",
        "over",
        "quotePrice",
        "tape",
        "test",
        "under",
        "unit",
        "replace",
        "handler",
        "body",
        "with",
        "model",
        "call",
        "error",
        "mapping",
    }
    assert got["task_story_total"] == len(s1_tokens)
    assert got["task_story_matched"] == 3  # QuotePriceModel.insert, over, quotePrice
    assert got["task_story_share"] == pytest.approx(3 / len(s1_tokens))
    task_chars = sum(len(t["title"]) + sum(len(s) for s in t["steps"]) for t in TASKS)
    s1_chars = sum(len(t["title"]) + sum(len(s) for s in t["steps"]) for t in TASKS[:2])
    s2_chars = len(TASKS[2]["title"])
    s1_story = len(S1_DESCRIPTION) + len("Unit: `QuotePriceModel.insert` writes one row.")
    s2_story = len(S2_DESCRIPTION) + len("Unit: 404 on an unknown id.")
    assert got["task_story_ratio"] == pytest.approx((s1_chars + s2_chars) / (s1_story + s2_story))

    # Tasks, steps, chars, long steps; notes; deviations.
    assert (got["tasks"], got["steps"], got["task_chars"]) == (3, 3, task_chars)
    assert STEP_BUDGET == 160 and got["steps_over_budget"] == 1
    assert got["notes_chars"] == len(NOTE)
    assert got["deviations"] == 2

    # The trace: child model seconds only, the share before the first edit, the plan-writing window.
    child_seconds = 10 + 20 + 30 + 40 + 50 + 60 + 70 + 1 + 2 + 3
    assert got["child_model_minutes"] == pytest.approx(child_seconds / 60)
    assert got["children"] == 2
    # S-2 never edits, so all of its model time is before its (absent) first edit.
    assert got["before_first_edit_share"] == pytest.approx(
        (10 + 20 + 30 + 1 + 2 + 3) / child_seconds
    )
    assert got["plan_window_share"] == pytest.approx((40 + 50 + 60 + 2 + 3) / child_seconds)
    assert EDIT_COMMANDS == frozenset({"create", "str_replace", "insert", "write"})

    # Every figure is a plain number or None, and every row of the table names one of them.
    for key, value in got.items():
        assert value is None or isinstance(value, (int, float)), key
        assert not isinstance(value, bool), key
    assert [key for _, key in ROWS] and all(key in got for _, key in ROWS)
    table = render_table(got)
    assert table.splitlines()[0] == "| measure | value |"
    assert f"| {CHILD_MODEL_MINUTES} | {child_seconds / 60:.1f} |" in table
    assert f"| {BEFORE_FIRST_EDIT} | 23% |" in table  # 66 of 286 s
    assert f"| {PLAN_WINDOW} | 54% |" in table  # 155 of 286 s
    assert "| stories | 2 |" in table


def test_a_child_that_never_plans_or_edits_reads_none(tmp_path: Path) -> None:
    """No children at all: the minutes are 0 and the two shares `None`, not a division error."""
    run_dir = tmp_path / "x-2"
    _write_run(run_dir)
    (run_dir / "trace.jsonl").write_text(
        json.dumps(_model("architect_design", 5.0)) + "\n", encoding="utf-8"
    )
    got = measure_run(run_dir)
    assert got["children"] == 0 and got["child_model_minutes"] == 0
    assert got["before_first_edit_share"] is None and got["plan_window_share"] is None
    assert "| n/a |" in render_table(got)


def test_main_prints_the_table(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run_dir = tmp_path / "x-3"
    _write_run(run_dir)
    assert main([str(run_dir)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("| measure | value |\n|---|---|\n")
    assert "| deviations | 2 |" in out


def test_main_refuses_a_directory_without_a_record(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([str(tmp_path)]) == 2
    assert "design.json" in capsys.readouterr().err


def test_measure_run_on_the_before_record() -> None:
    """A pinned recorded run (a local arm X), figure by figure.

    Skips when the run is not in this checkout. Four counts (7 stories, 45 tasks /
    342 steps, 72 steps over 160, 9 deviations) are the run's task file's; the others are
    `python -m autonomous_agent.harness.plan_measures`'s output, pinned as printed.
    """
    run_dir = pinned_run(BEFORE_RUN).artifact(BEFORE_AA_RUN)
    got = measure_run(run_dir)
    assert got["stories"] == 7
    assert got["description_median"] == 1921
    assert got["description_max"] == 2589
    assert got["description_over_budget"] == 7
    assert (got["tasks"], got["steps"], got["steps_over_budget"]) == (45, 342, 72)
    assert got["deviations"] == 9
    for key, expected in BEFORE_FIGURES.items():
        assert got[key] == pytest.approx(expected, rel=1e-3), key


#: The remaining rows of the pinned run as `python -m autonomous_agent.harness.plan_measures` prints them:
#: story vs notes 57% (129 of 226), task vs story 35% (605 of 1,725) at 2.12× the story's
#: length, 47,626 task chars, 33,635 notes chars, 7 children for 68.0 model-minutes of which 26% before
#: the first edit and 23% inside the plan-writing window.
BEFORE_FIGURES: dict[str, float | int] = {
    "story_notes_share": 0.5708,
    "story_notes_matched": 129,
    "story_notes_total": 226,
    "task_story_share": 0.3507,
    "task_story_matched": 605,
    "task_story_total": 1725,
    "task_story_ratio": 2.122,
    "task_chars": 47626,
    "notes_chars": 33635,
    "children": 7,
    "child_model_minutes": 68.03,
    "before_first_edit_share": 0.2583,
    "plan_window_share": 0.2254,
}


# --- per-role tokens and $ from `trials.jsonl` --------------------------------------------------------

MODEL_ID = "us.anthropic.claude-fable-5-1"
BY_ROLE: dict[str, dict[str, int]] = {
    "architect_design": {
        "input_tokens": 452,
        "output_tokens": 129_184,
        "cache_read_tokens": 22_748_228,
        "cache_creation_tokens": 518_855,
    },
    "business": {
        "input_tokens": 24,
        "output_tokens": 19_584,
        "cache_read_tokens": 937_237,
        "cache_creation_tokens": 136_946,
    },
    "developer[integration]": {
        "input_tokens": 0,
        "output_tokens": 1_000,
        "cache_read_tokens": 10_000,
        "cache_creation_tokens": 100,
    },
}


def _usage(counters: dict[str, int]) -> Usage:
    return Usage(
        input_tokens=counters["input_tokens"],
        output_tokens=counters["output_tokens"],
        cache_read_tokens=counters["cache_read_tokens"],
        cache_creation_tokens=counters["cache_creation_tokens"],
    )


def _trial(arm: str, *, by_role: dict[str, Any] | None, models: list[str]) -> dict[str, Any]:
    usage: dict[str, Any] = {
        "input_tokens": 1,
        "output_tokens": 2,
        "cache_read_tokens": 3,
        "cache_creation_tokens": 4,
        "models_configured": models,
    }
    if by_role is not None:
        usage["by_role"] = by_role
    return {"task_id": "t", "arm": arm, "trial": 1, "metrics": {"usage": usage}}


def _write_trials(path: Path, *records: dict[str, Any]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return path


def test_role_usage_reads_tokens_and_cost_per_role(tmp_path: Path) -> None:
    """Each role's four counters as `metrics.usage.by_role` records them, priced at the run's one
    configured model with the harness's own card arithmetic (`accounting.aggregate_cost_usd`)."""
    trials = _write_trials(
        tmp_path / "trials.jsonl",
        _trial("a", by_role=None, models=[MODEL_ID]),
        _trial("x", by_role=BY_ROLE, models=[MODEL_ID]),
    )
    got = role_usage(trials)
    assert list(got) == sorted(BY_ROLE), "one entry per role, sorted"
    assert ROLE_COUNTERS == (
        "input_tokens",
        "output_tokens",
        "cache_read_tokens",
        "cache_creation_tokens",
    )
    for role, counters in BY_ROLE.items():
        row = got[role]
        for key in ROLE_COUNTERS:
            assert row[key] == counters[key], (role, key)
        expected = aggregate_cost_usd(_usage(counters), MODEL_ID)
        assert row["cost_usd"] == pytest.approx(expected), role
        assert row["cost_usd"] is not None and row["cost_usd"] > 0
    # The row the model's card prices: cache read at Fable's 0.025x, write at 1.25x (the card's).
    architect = got["architect_design"]
    assert architect["cost_usd"] == pytest.approx(
        aggregate_cost_usd(_usage(BY_ROLE["architect_design"]), MODEL_ID)
    )
    # Rendered: one row per role carrying the four counts and the $, in the table's own shape.
    rows = render_role_rows(got).splitlines()
    assert len(rows) == len(BY_ROLE)
    assert rows[0].startswith(
        "| architect_design tokens in / out / cache read / cache write / $ | "
    )
    assert "452 / 129,184 / 22,748,228 / 518,855 / " in rows[0]
    assert rows[0].endswith(f"{architect['cost_usd']:.2f} |")


def test_role_usage_without_one_model_reports_tokens_only(tmp_path: Path) -> None:
    """Two configured models (or none) leave `cost_usd` None - tokens are reported, nothing is priced
    at another model's card; a recorded `cost_usd` on the role's row is read as is."""
    priced = {**BY_ROLE["business"], "cost_usd": 1.25}
    trials = _write_trials(
        tmp_path / "trials.jsonl",
        _trial(
            "x",
            by_role={"business": priced, "architect_design": BY_ROLE["architect_design"]},
            models=[MODEL_ID, "us.anthropic.claude-opus-5"],
        ),
    )
    got = role_usage(trials)
    assert got["architect_design"]["cost_usd"] is None
    assert got["business"]["cost_usd"] == 1.25, "the record's own figure wins"
    assert "/ n/a |" in render_role_rows(got)


def test_role_usage_refuses_a_journal_without_the_arm(tmp_path: Path) -> None:
    trials = _write_trials(tmp_path / "trials.jsonl", _trial("a", by_role=None, models=[MODEL_ID]))
    with pytest.raises(ValueError, match="no row of arm 'x' with metrics.usage.by_role"):
        role_usage(trials)
    with pytest.raises(FileNotFoundError):
        role_usage(tmp_path / "absent.jsonl")


def test_main_appends_the_role_rows_with_trials(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_dir = tmp_path / "x-4"
    _write_run(run_dir)
    trials = _write_trials(
        tmp_path / "trials.jsonl", _trial("x", by_role=BY_ROLE, models=[MODEL_ID])
    )
    assert main([str(run_dir), "--trials", str(trials)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("| measure | value |\n|---|---|\n")
    table_rows = [line for line in out.splitlines() if line.startswith("| ")]
    # The role rows are followed by one row checking them against the cost.
    assert table_rows[-len(BY_ROLE) - 1 : -1] == render_role_rows(role_usage(trials)).splitlines()
    assert table_rows[-1].startswith("| cost $ = `bedrock_cost_usd`")
    assert main([str(run_dir), "--trials", str(tmp_path / "absent.jsonl")]) == 2
    assert "absent.jsonl" in capsys.readouterr().err


def test_child_context_peaks_are_read_from_the_context_events(tmp_path: Path) -> None:
    """The per-child
    peak is the largest `context_tokens` of its `model`/`context` events; the row group is the max and
    the median over the children's peaks. Only `developer[S-<n>]` roles count; `None` without any.
    """
    from autonomous_agent.harness.plan_measures import (
        CHILD_CONTEXT_PEAK_MAX,
        CHILD_CONTEXT_PEAK_MEDIAN,
        child_trace_figures,
    )

    def _context(role: str, tokens: int) -> dict[str, Any]:
        return {"node": "model", "phase": "context", "role": role, "context_tokens": tokens}

    events = [
        _context("architect_design", 300_000),
        _context("developer[integration]", 250_000),
        _context("developer[S-1]", 40_000),
        _context("developer[S-1]", 120_000),
        _context("developer[S-1]", 90_000),
        _context("developer[S-2]", 70_000),
        _context("developer[S-3]", 100_000),
        {"node": "model", "phase": "context", "role": "developer[S-3]", "context_tokens": None},
        _model("developer[S-4]", 1.0),  # a child with no context event has no peak
    ]
    got = child_trace_figures(events)
    assert got["children"] == 4
    assert got["child_context_peak_max"] == 120_000
    assert got["child_context_peak_median"] == 100_000  # peaks 120,000 / 70,000 / 100,000
    assert child_trace_figures([_context("architect_design", 1)])["child_context_peak_max"] is None
    assert child_trace_figures([])["child_context_peak_median"] is None

    run_dir = tmp_path / "x-5"
    _write_run(run_dir)
    figures = measure_run(run_dir)
    assert figures["child_context_peak_max"] == 1 and figures["child_context_peak_median"] == 1
    table = render_table(figures)
    assert f"| {CHILD_CONTEXT_PEAK_MAX} | 1 |" in table
    assert f"| {CHILD_CONTEXT_PEAK_MEDIAN} | 1 |" in table
    keys = [key for _, key in ROWS]
    assert keys.index("child_context_peak_max") == keys.index("plan_window_share") + 1
    assert keys.index("child_context_peak_median") == keys.index("child_context_peak_max") + 1
