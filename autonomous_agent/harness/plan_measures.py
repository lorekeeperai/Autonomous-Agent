"""A table of plan and trace measures read from an arm-X run record.

`measure_run(run_dir)` reads `design.json`, `tasks.json`, `shared/design/notes/*.md` and `trace.jsonl`
of one `aa-runs/<run>` directory and returns a flat dict of plain numbers (or `None` where there was
nothing to measure); `python -m autonomous_agent.harness.plan_measures <aa-run dir>` prints them as a markdown
table.

**The artifact figures.** `stories` is `len(design.stories)`; `description_median` / `description_max`
are over `len(story.description)`; `description_over_budget` counts descriptions over
`DESCRIPTION_BUDGET` = 1,200 (`verbosity.FIELD_BUDGETS`' value, the target the 2,400 cap of
`authoring.py` doubles). The two overlap figures come from `autonomous_agent.overlap` — the same two
functions `design_gate` and `task_gate` call — so this table and the run's `status.md` cannot disagree:
`story_notes_*` is `story_notes_overlap(design, notes)` with the notes read sorted by file name as the
gate reads them; `task_story_*` is `task_story_overlap(design, plan)`. `tasks` is `len(plan.tasks)`,
`steps` the total step count, `task_chars` `sum(len(title) + sum(len(steps)))`, `steps_over_budget`
the steps over `STEP_BUDGET` = 160; `notes_chars` the summed `len()` of the notes' texts; `deviations`
is `len(plan.deviations)`.

**The trace figures, read exactly so.** `trace.jsonl` events carry no timestamps; a `model` event with
`phase: call` carries `elapsed_s` (the model call's wall time), a `tool` event with `phase: attempt`
carries `tool` and `args`, and both carry `role`. A **child** is a role matching `developer[S-<n>]`
(`CHILD_ROLE`): `developer[integration]`, `developer[test_preflight]`, the plan-only `developer`, the
researchers and the Architect are excluded. Per child, in trace order:

- *child model seconds* — the sum of `elapsed_s` over its `model`/`call` events (a missing or
  non-numeric `elapsed_s` counts 0); `child_model_minutes` is the sum over children divided by 60.
- *before the first edit* — the child's model seconds before its first **edit attempt**: a
  `tool`/`attempt` whose `tool` ends in `file_editor` (`sandbox_file_editor`, `file_editor`) and whose
  `args.command` is in `EDIT_COMMANDS` = {`create`, `str_replace`, `insert`, `write`}; a `view` is not
  an edit. A child that never edits contributes all of its model seconds (everything it did came
  before a first edit that never happened). `before_first_edit_share` is the sum over children divided
  by the total child model seconds; `None` when that total is 0.
- *the plan-writing window* — from the child's first `PlanSketch` attempt to its last `TaskDetails`
  attempt, inclusive: the `model`/`call` event immediately preceding the `PlanSketch` attempt belongs
  to the window (it is the call that produced the sketch), as does every `model`/`call` event up to the
  last `TaskDetails` attempt. A child with a `PlanSketch` and no `TaskDetails` counts only the
  sketch's call; a child without a `PlanSketch` contributes 0. `plan_window_share` is the sum over
  children divided by the total child model seconds; `None` when that total is 0.
- *child context peak* — per child, the largest `context_tokens` of its `model`/`context` events (the prompt size of
  one call, as `activity.RoleActivityRecorder` records it; a missing or non-integer value is skipped);
  `child_context_peak_max` is the largest peak over the children and `child_context_peak_median` the
  median of their peaks, both `None` when no child has a `context` event. A child with model calls
  and no `context` event has no peak and is left out of both.

**The per-role row.** `role_usage(trials_path, arm)`
reads the harness journal `trials.jsonl` beside the aa-run directory: the first row of `arm` (default
`x`) whose `metrics.usage.by_role` is present, and returns `{role: {input_tokens, output_tokens,
cache_read_tokens, cache_creation_tokens, cost_usd}}`, roles sorted. The four counters are the row's
own (`accounting.usage_by_role` wrote them; a missing one reads 0). `cost_usd` is the role's row's own
`cost_usd` when the record carries one; otherwise the four counters priced with the harness's card
arithmetic — `accounting.aggregate_cost_usd` at the run's **one** configured model
(`metrics.usage.models_configured`, or the one `models[].model_id`) — and `None` when the run names no
single model, because pricing a role at another model's card is the mixed-list error `accounting.py`
exists to refuse; the row then reports tokens only and prints `n/a`. `--trials <path>` appends one row
per role to the table — `| <role> tokens in / out / cache read / cache write / $ | a / b / c / d / e |`.
The journal, not `trace.jsonl`: the trace's `model`/`call` events carry no token counts.

Every figure is a plain number: `int`, `float` or `None`. Reading the record raises (`FileNotFoundError`,
`ValueError`) — this is a tool over a finished run, not a gate — and `main` turns that into
exit code 2 with the reason on stderr.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from autonomous_agent.contracts import Design, TaskPlan
from autonomous_agent.harness.accounting import UnknownModelRate, Usage, aggregate_cost_usd
from autonomous_agent.overlap import story_notes_overlap, task_story_overlap
from autonomous_agent.verbosity import FIELD_BUDGETS

#: The `description` target (`verbosity.FIELD_BUDGETS[Design]`), which the 2,400 cap doubles.
DESCRIPTION_BUDGET: int = FIELD_BUDGETS[Design.__name__]["description"]
#: The per-step target (`verbosity.FIELD_BUDGETS[TaskPlan]`).
STEP_BUDGET: int = FIELD_BUDGETS[TaskPlan.__name__]["steps"]
#: Where the Architect's notes live under the run's `shared/` (`design_gate.NOTES_DIR`).
NOTES_DIR = "shared/design/notes"
#: A Developer child's role label: `developer[S-<n>]`. Nothing else is a child.
CHILD_ROLE = re.compile(r"^developer\[S-\d+\]$")
#: The `args.command` values of a `*file_editor` attempt that change a file.
EDIT_COMMANDS: frozenset[str] = frozenset({"create", "str_replace", "insert", "write"})
#: The two structured-output tools of a child's plan-writing (the segmented Developer path).
PLAN_SKETCH_TOOL = "PlanSketch"
TASK_DETAILS_TOOL = "TaskDetails"

CHILD_MODEL_MINUTES = "child model-minutes"
BEFORE_FIRST_EDIT = "child model time before the first edit"
PLAN_WINDOW = "child model time in the plan-writing window"
CHILD_CONTEXT_PEAK_MAX = "child context peak max (tokens)"
CHILD_CONTEXT_PEAK_MEDIAN = "child context peak median (tokens)"

#: The table's rows: `(label, key)`, in the order they print. A `%`-suffixed key renders as a
#: whole-number percentage, a ratio with two decimals, minutes with one.
ROWS: tuple[tuple[str, str], ...] = (
    ("stories", "stories"),
    ("description median (chars)", "description_median"),
    ("description max (chars)", "description_max"),
    (f"descriptions over {DESCRIPTION_BUDGET:,}", "description_over_budget"),
    ("story vs notes (fragments in notes)", "story_notes_share"),
    ("story vs notes matched", "story_notes_matched"),
    ("story vs notes total", "story_notes_total"),
    ("task vs story (identifiers in story)", "task_story_share"),
    ("task vs story matched", "task_story_matched"),
    ("task vs story total", "task_story_total"),
    ("tasks/story length", "task_story_ratio"),
    ("tasks", "tasks"),
    ("steps", "steps"),
    ("task chars (title + steps)", "task_chars"),
    (f"steps over {STEP_BUDGET}", "steps_over_budget"),
    ("notes chars", "notes_chars"),
    ("deviations", "deviations"),
    ("children", "children"),
    (CHILD_MODEL_MINUTES, "child_model_minutes"),
    (BEFORE_FIRST_EDIT, "before_first_edit_share"),
    (PLAN_WINDOW, "plan_window_share"),
    (CHILD_CONTEXT_PEAK_MAX, "child_context_peak_max"),
    (CHILD_CONTEXT_PEAK_MEDIAN, "child_context_peak_median"),
)
_SHARES = frozenset(
    {"story_notes_share", "task_story_share", "before_first_edit_share", "plan_window_share"}
)
_RATIOS = frozenset({"task_story_ratio"})
_MINUTES = frozenset({"child_model_minutes"})

#: The four counters of one `by_role` row, in the order the per-role table row prints them.
ROLE_COUNTERS: tuple[str, ...] = (
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "cache_creation_tokens",
)
#: The per-role row's label suffix; the value is the four counts and the $ in the same order.
ROLE_ROW_LABEL = "tokens in / out / cache read / cache write / $"


def _load(run_dir: Path, name: str, model: type[Design | TaskPlan]) -> Any:
    path = run_dir / name
    if not path.is_file():
        raise FileNotFoundError(f"{path} is not a file: not an aa-run directory")
    try:
        return model.model_validate_json(path.read_text(encoding="utf-8"))
    except ValidationError as exc:
        raise ValueError(f"{path} does not parse as {model.__name__}: {exc}") from exc


def read_notes(run_dir: Path) -> list[str]:
    """The texts of `shared/design/notes/*.md`, sorted by file name as `design_gate` reads them."""
    notes_dir = run_dir / NOTES_DIR
    if not notes_dir.is_dir():
        return []
    return [path.read_text(encoding="utf-8") for path in sorted(notes_dir.glob("*.md"))]


def read_trace(run_dir: Path) -> list[dict[str, Any]]:
    """Every parseable JSON object of `trace.jsonl`, in order; `[]` without the file."""
    path = run_dir / "trace.jsonl"
    if not path.is_file():
        return []
    events: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


def _elapsed(event: dict[str, Any]) -> float:
    value = event.get("elapsed_s")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    return float(value)


def _is_model_call(event: dict[str, Any]) -> bool:
    return event.get("node") == "model" and event.get("phase") == "call"


def _is_attempt(event: dict[str, Any], tool: str | None = None) -> bool:
    if event.get("node") != "tool" or event.get("phase") != "attempt":
        return False
    return tool is None or event.get("tool") == tool


def _is_edit(event: dict[str, Any]) -> bool:
    if not _is_attempt(event):
        return False
    tool = event.get("tool")
    if not isinstance(tool, str) or not tool.endswith("file_editor"):
        return False
    args = event.get("args")
    return isinstance(args, dict) and args.get("command") in EDIT_COMMANDS


def _is_context(event: dict[str, Any]) -> bool:
    return event.get("node") == "model" and event.get("phase") == "context"


def _context_tokens(event: dict[str, Any]) -> int | None:
    value = event.get("context_tokens")
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def child_trace_figures(events: Iterable[dict[str, Any]]) -> dict[str, float | int | None]:
    """`children`, `child_model_minutes`, `before_first_edit_share`, `plan_window_share`,
    `child_context_peak_max`, `child_context_peak_median` as the module docstring reads them."""
    per_child: dict[str, list[dict[str, Any]]] = {}
    for event in events:
        role = event.get("role")
        if isinstance(role, str) and CHILD_ROLE.match(role):
            per_child.setdefault(role, []).append(event)
    total = 0.0
    before_edit = 0.0
    window = 0.0
    peaks: list[int] = []
    for own in per_child.values():
        sizes = [t for e in own if _is_context(e) and (t := _context_tokens(e)) is not None]
        if sizes:
            peaks.append(max(sizes))
        seconds = [_elapsed(e) if _is_model_call(e) else 0.0 for e in own]
        total += sum(seconds)
        first_edit = next((i for i, e in enumerate(own) if _is_edit(e)), len(own))
        before_edit += sum(seconds[:first_edit])
        sketch = next((i for i, e in enumerate(own) if _is_attempt(e, PLAN_SKETCH_TOOL)), None)
        if sketch is None:
            continue
        start = next((i for i in range(sketch - 1, -1, -1) if _is_model_call(own[i])), sketch)
        details = [i for i, e in enumerate(own) if _is_attempt(e, TASK_DETAILS_TOOL) and i > sketch]
        end = details[-1] if details else sketch
        window += sum(seconds[start : end + 1])
    return {
        "children": len(per_child),
        "child_model_minutes": total / 60,
        "before_first_edit_share": before_edit / total if total else None,
        "plan_window_share": window / total if total else None,
        "child_context_peak_max": max(peaks) if peaks else None,
        "child_context_peak_median": statistics.median(peaks) if peaks else None,
    }


def measure_run(run_dir: Path) -> dict[str, float | int | None]:
    """The table's figures for one `aa-runs/<run>` directory; see the module docstring for each."""
    design = _load(run_dir, "design.json", Design)
    plan = _load(run_dir, "tasks.json", TaskPlan)
    notes = read_notes(run_dir)
    lengths = [len(story.description) for story in design.stories]
    story_notes = story_notes_overlap(design, notes)
    task_story = task_story_overlap(design, plan)
    steps = [step for task in plan.tasks for step in task.steps]
    figures: dict[str, float | int | None] = {
        "stories": len(design.stories),
        "description_median": statistics.median(lengths) if lengths else None,
        "description_max": max(lengths) if lengths else None,
        "description_over_budget": sum(1 for n in lengths if n > DESCRIPTION_BUDGET),
        "story_notes_share": story_notes.share,
        "story_notes_matched": story_notes.matched,
        "story_notes_total": story_notes.total,
        "task_story_share": task_story.share,
        "task_story_matched": task_story.matched,
        "task_story_total": task_story.total,
        "task_story_ratio": task_story.ratio,
        "tasks": len(plan.tasks),
        "steps": len(steps),
        "task_chars": sum(len(task.title) + sum(len(s) for s in task.steps) for task in plan.tasks),
        "steps_over_budget": sum(1 for step in steps if len(step) > STEP_BUDGET),
        "notes_chars": sum(len(note) for note in notes),
        "deviations": len(plan.deviations),
    }
    figures.update(child_trace_figures(read_trace(run_dir)))
    return figures


def _int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return int(value)


def _one_model(usage: dict[str, Any]) -> str | None:
    """The run's one model id, or None when it configured several or recorded none."""
    configured = usage.get("models_configured")
    ids: list[str] = []
    if isinstance(configured, list):
        ids = [m for m in configured if isinstance(m, str)]
    if not ids:
        models = usage.get("models")
        if isinstance(models, list):
            ids = [
                m["model_id"]
                for m in models
                if isinstance(m, dict) and isinstance(m.get("model_id"), str)
            ]
    distinct = sorted(set(ids))
    return distinct[0] if len(distinct) == 1 else None


def _usage_of(counters: dict[str, int]) -> Usage:
    return Usage(
        input_tokens=counters["input_tokens"],
        output_tokens=counters["output_tokens"],
        cache_read_tokens=counters["cache_read_tokens"],
        cache_creation_tokens=counters["cache_creation_tokens"],
    )


def _role_cost(row: dict[str, Any], counters: dict[str, int], model_id: str | None) -> float | None:
    recorded = row.get("cost_usd")
    if isinstance(recorded, (int, float)) and not isinstance(recorded, bool):
        return float(recorded)
    if model_id is None:
        return None
    try:
        return aggregate_cost_usd(_usage_of(counters), model_id)
    except UnknownModelRate:
        return None


def role_usage(
    trials_path: Path, arm: str = "x", trial: int | None = None
) -> dict[str, dict[str, float | int | None]]:
    """`{role: {the four counters, cost_usd}}` from the first `arm` row of `trials.jsonl` that carries
    `metrics.usage.by_role`; see the module docstring for the pricing rule. `trial` reads
    the rows of that trial only - a run with several trials of the arm."""
    if not trials_path.is_file():
        raise FileNotFoundError(f"{trials_path} is not a file: not a trials.jsonl")
    for line in trials_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(record, dict) or record.get("arm") != arm:
            continue
        if trial is not None and record.get("trial") != trial:
            continue
        metrics = record.get("metrics")
        usage = metrics.get("usage") if isinstance(metrics, dict) else None
        by_role = usage.get("by_role") if isinstance(usage, dict) else None
        if not isinstance(usage, dict) or not isinstance(by_role, dict) or not by_role:
            continue
        model_id = _one_model(usage)
        out: dict[str, dict[str, float | int | None]] = {}
        for role in sorted(by_role):
            row = by_role[role]
            if not isinstance(row, dict):
                continue
            counters = {key: _int(row.get(key)) for key in ROLE_COUNTERS}
            figures: dict[str, float | int | None] = dict(counters)
            figures["cost_usd"] = _role_cost(row, counters, model_id)
            out[role] = figures
        return out
    raise ValueError(f"{trials_path}: no row of arm {arm!r} with metrics.usage.by_role")


#: A cent: per-role rows priced one by one and summed may differ from the row's own cost by rounding.
ROLE_CHECK_TOLERANCE_USD = 0.01


def role_rows_check(trials_path: Path, arm: str = "x") -> dict[str, Any]:
    """Do the per-role rows add up to the cost the journal reports?

    `{"rows_usd", "reported_usd", "difference_usd", "basis", "adds_up"}` over the same row
    `role_usage` reads: `rows_usd` is the sum of the rows' `cost_usd` (None when a row has none),
    `reported_usd` the row's `bedrock_cost_usd`, `basis` its `pricing_basis` - the record that cost is
    priced over (`role_harvest`: the ledger harvest, which holds the researchers; `graph_result`: the
    `GraphResult`) - `difference_usd` rows minus reported, and `adds_up` whether they are within
    `ROLE_CHECK_TOLERANCE_USD`; None when either side is missing. Raises as `role_usage` does.
    """
    roles = role_usage(trials_path, arm)
    record: dict[str, Any] = {}
    for line in trials_path.read_text(encoding="utf-8").splitlines():
        try:
            candidate = json.loads(line) if line.strip() else None
        except json.JSONDecodeError:
            continue
        usage = (candidate or {}).get("metrics", {}) if isinstance(candidate, dict) else {}
        usage = usage.get("usage") if isinstance(usage, dict) else None
        if (
            isinstance(candidate, dict)
            and candidate.get("arm") == arm
            and isinstance(usage, dict)
            and usage.get("by_role")
        ):
            record = candidate
            break
    costs = [figures.get("cost_usd") for figures in roles.values()]
    rows_usd = None if any(c is None for c in costs) else float(sum(c or 0 for c in costs))
    reported = record.get("bedrock_cost_usd")
    reported_usd = (
        float(reported)
        if isinstance(reported, (int, float)) and not isinstance(reported, bool)
        else None
    )
    difference = None if rows_usd is None or reported_usd is None else rows_usd - reported_usd
    return {
        "rows_usd": rows_usd,
        "reported_usd": reported_usd,
        "difference_usd": difference,
        "basis": record.get("pricing_basis"),
        "adds_up": None if difference is None else abs(difference) <= ROLE_CHECK_TOLERANCE_USD,
    }


def render_role_check(check: dict[str, Any]) -> str:
    """One table row stating which figure is the cost and whether the per-role rows add up to it."""
    rows, reported = check.get("rows_usd"), check.get("reported_usd")
    basis = check.get("basis") or "unrecorded"
    if check.get("adds_up") is None:
        verdict = "not checked: the row has no priced rows or no reported cost"
    elif check["adds_up"]:
        verdict = "the rows add up to it"
    else:
        verdict = f"the rows do not add up to it (rows - reported = {check['difference_usd']:+.2f})"
    cell = lambda value: "n/a" if value is None else f"{float(value):.2f}"
    return (
        f"| cost $ = `bedrock_cost_usd`, priced over `{basis}` / sum of the role rows $ | "
        f"{cell(reported)} / {cell(rows)} — {verdict} |"
    )


def render_role_rows(roles: dict[str, dict[str, float | int | None]]) -> str:
    """One table row per role: `| <role> tokens in / out / cache read / cache write / $ | … |`."""
    lines = []
    for role, figures in roles.items():
        counts = " / ".join(f"{_int(figures.get(key)):,}" for key in ROLE_COUNTERS)
        cost = figures.get("cost_usd")
        dollars = "n/a" if cost is None else f"{float(cost):.2f}"
        lines.append(f"| {role} {ROLE_ROW_LABEL} | {counts} / {dollars} |")
    return "\n".join(lines)


def _cell(key: str, value: float | None) -> str:
    if value is None:
        return "n/a"
    if key in _SHARES:
        return f"{value:.0%}"
    if key in _RATIOS:
        return f"{value:.2f}"
    if key in _MINUTES:
        return f"{value:.1f}"
    if isinstance(value, float) and not value.is_integer():
        return f"{value:.1f}"
    return f"{int(value)}"


def render_table(figures: dict[str, float | int | None]) -> str:
    """The figures as a two-column markdown table, one row per `ROWS` entry."""
    lines = ["| measure | value |", "|---|---|"]
    lines += [f"| {label} | {_cell(key, figures.get(key))} |" for label, key in ROWS]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """`python -m autonomous_agent.harness.plan_measures <aa-run dir>`: print the table, exit 0; 2 on an unreadable record."""
    parser = argparse.ArgumentParser(
        prog="python -m autonomous_agent.harness.plan_measures",
        description="Print the One-job-per-layer verification table of one aa-run directory.",
    )
    parser.add_argument("run_dir", type=Path, help="an arm-X run directory (aa-runs/<run>)")
    parser.add_argument(
        "--trials",
        type=Path,
        default=None,
        help="the run's trials.jsonl: append one tokens-and-$ row per role (metrics.usage.by_role)",
    )
    parser.add_argument("--arm", default="x", help="the arm whose by_role row to read (default x)")
    args = parser.parse_args(argv)
    try:
        figures = measure_run(args.run_dir)
        roles = None if args.trials is None else role_usage(args.trials, args.arm)
        check = role_rows_check(args.trials, args.arm) if roles else None
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"plan_measures: {exc}", file=sys.stderr)
        return 2
    print(render_table(figures))
    if roles:
        print(render_role_rows(roles))
        if check is not None:
            print(render_role_check(check))
    return 0


if __name__ == "__main__":  # pragma: no cover - the module form is the operator's entry point
    sys.exit(main())
