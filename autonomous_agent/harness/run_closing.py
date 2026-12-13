"""The last lines of a run's console: how long each arm took and what it cost, what its gate
verified when that is less than the arm changed, the stages of arm X, and the documents the
Business, Architect and Developer roles produced.

`closing_lines(run_dir)` reads the run directory through `autonomous_agent.harness.abx_flow.collect`, so the
figures are the flow document's. The local run prints the lines; the orchestrator stores them in
the invocation state, where the client reads them when the flow ends.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from autonomous_agent.harness.durations import wall_clock_text

ROLE_BUSINESS = "Business"
ROLE_ARCHITECT = "Architect"
ROLE_DEVELOPER = "Developer"

STORIES_DIR = "design_tasks"

#: The documents of a trial's run directory, in reading order; the story files follow the backlog.
_BEFORE_STORIES: tuple[tuple[str, str], ...] = (
    (ROLE_BUSINESS, "requirements.md"),
    (ROLE_ARCHITECT, "design.md"),
    (ROLE_ARCHITECT, "DESIGN_BACKLOG.md"),
)
_AFTER_STORIES: tuple[tuple[str, str], ...] = ((ROLE_DEVELOPER, "tasks.md"),)

DOCUMENTS_HEADER = "arm X documents:"
SUMMARY_HEADER = "summary:"
BLANK = "—"


def _story_key(path: Path) -> tuple[int, str]:
    digits = re.findall(r"\d+", path.stem)
    return (int(digits[-1]) if digits else 0, path.stem)


def pipeline_documents(aa_run_dir: Path) -> list[dict[str, str]]:
    """`[{"role", "path"}]` for the documents that exist in a trial's run directory: the
    requirements, the design, the design backlog, one file per story, the tasks."""
    directory = Path(aa_run_dir)
    found: list[dict[str, str]] = []

    def add(pairs: Iterable[tuple[str, str]]) -> None:
        for role, name in pairs:
            if (directory / name).is_file():
                found.append({"role": role, "path": str(directory / name)})

    add(_BEFORE_STORIES)
    try:
        stories = sorted((directory / STORIES_DIR).glob("*.md"), key=_story_key)
    except OSError:
        stories = []
    add((ROLE_ARCHITECT, f"{STORIES_DIR}/{story.name}") for story in stories)
    add(_AFTER_STORIES)
    return found


def document_lines(documents: Sequence[Mapping[str, str]] | None) -> list[str]:
    """The header and one `role  path` line per document; nothing without documents."""
    if not documents:
        return []
    return [DOCUMENTS_HEADER] + [f"  {d['role']:<9}  {d['path']}" for d in documents]


def _trial_directory(run_dir: Path, recorded: str | None) -> Path | None:
    """The trial's run directory: under this run directory first, as recorded second."""
    if not recorded or not Path(recorded).name:
        return None
    for directory in (Path(run_dir) / "aa-runs" / Path(recorded).name, Path(recorded)):
        if directory.is_dir():
            return directory
    return None


def _cost(arm: Any) -> float | None:
    for value in (getattr(arm, "bedrock_cost_usd", None), getattr(arm, "cost_usd", None)):
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


def _cost_text(cost: float | None) -> str:
    return f"list cost ${cost:.2f}" if cost is not None else "cost not recorded"


def _seconds(start: Any, end: Any, fallback: Any = None) -> float | None:
    if isinstance(start, (int, float)) and isinstance(end, (int, float)):
        return float(end) - float(start)
    return float(fallback) if isinstance(fallback, (int, float)) else None


def _names(value: Any) -> list[str]:
    return [str(name) for name in value] if isinstance(value, (list, tuple)) else []


def gate_coverage_note(score: Any) -> str | None:
    """`gate verified <k> of <n> changed repositories (unmeasured: ...; no tests: ...)` from the
    coverage a trial's score recorded for its gate, when the gate verified fewer repositories than
    the arm changed; `None` for a fully verified change, a gate that did not run and a score
    without a recorded coverage."""
    detail = getattr(score, "detail", None)
    gate = detail.get("gate") if isinstance(detail, Mapping) else None
    coverage = gate.get("coverage") if isinstance(gate, Mapping) else None
    if not isinstance(coverage, Mapping):
        return None
    changed, verified = coverage.get("changed"), coverage.get("verified")
    if not isinstance(changed, int) or not isinstance(verified, int) or verified >= changed:
        return None
    named = [
        f"{label}: {', '.join(names)}"
        for label, names in (
            ("unmeasured", _names(coverage.get("unmeasured"))),
            ("no tests", _names(coverage.get("no_tests"))),
        )
        if names
    ]
    note = f"gate verified {verified} of {changed} changed repositories"
    return f"{note} ({'; '.join(named)})" if named else note


def gate_coverage_notes(run_dir: Path, arms: Iterable[Any]) -> dict[str, str]:
    """The note of each arm's last recorded trial, by the arm's letter; an arm whose gate verified
    all it changed, or recorded no coverage, has none."""
    from autonomous_agent.harness.abx_harness import load_journal

    last = {trial.arm: trial for trial in load_journal(Path(run_dir))}
    notes: dict[str, str] = {}
    for arm in arms:
        trial = last.get(str(getattr(arm, "arm", "")))
        note = gate_coverage_note(trial.score) if trial is not None else None
        if note is not None:
            notes[arm.letter] = note
    return notes


def summary_lines(
    inventory: Any,
    stages_of: Callable[[Any, Any, Any], Iterable[Any]],
    gate_notes: Mapping[str, str] | None = None,
) -> list[str]:
    """Per arm its status, duration and cost - followed by its entry of `gate_notes`, what the
    gate verified of the change - the timed stages of arm X above its line, and the run's total;
    nothing for a run without an arm."""
    arms = list(getattr(inventory, "arms", ()) or ())
    if not arms:
        return []
    lines = [SUMMARY_HEADER]
    costs: list[float] = []
    for arm in arms:
        x = getattr(arm, "x", None)
        if x is not None:
            timed = [
                s for s in stages_of(x, arm, inventory) if s.start is not None and s.end is not None
            ]
            if timed:
                lines.append(f"  arm {arm.letter} stages:")
                names = [re.sub(r"[*`]", "", str(s.name)) for s in timed]
                width = max(len(name) for name in names)
                lines += [
                    f"    {name:<{width}}  {wall_clock_text(s.end - s.start)}"
                    for name, s in zip(names, timed, strict=True)
                ]
        cost = _cost(arm)
        if cost is not None:
            costs.append(cost)
        took = _seconds(arm.started_at, arm.finished_at, getattr(arm, "wall_clock_s", None))
        note = (gate_notes or {}).get(arm.letter)
        lines.append(
            f"  arm {arm.letter}: {arm.status or 'not recorded'} in {wall_clock_text(took)}, "
            f"{_cost_text(cost)}" + (f" - {note}" if note else "")
        )
    total = _seconds(
        getattr(inventory, "started_at", None), getattr(inventory, "journal_end", None)
    )
    lines.append(f"  total: {wall_clock_text(total)}, {_cost_text(sum(costs) if costs else None)}")
    return lines


def closing_lines(run_dir: Path) -> list[str]:
    """The summary and arm X's documents of the run at `run_dir`. Never raises: these lines follow
    a verdict already given."""
    try:
        from autonomous_agent.harness import abx_flow

        inventory = abx_flow.collect(Path(run_dir))
        try:
            notes = gate_coverage_notes(Path(run_dir), inventory.arms)
        except Exception:  # noqa: BLE001 - an unreadable journal leaves the summary as it is
            notes = {}
        lines = summary_lines(inventory, abx_flow.stages, notes)
        for arm in inventory.arms:
            if arm.x is None:
                continue
            directory = _trial_directory(Path(run_dir), arm.x.aa_run_dir)
            if directory is not None:
                lines += document_lines(pipeline_documents(directory))
        return lines
    except Exception as exc:  # noqa: BLE001 - a closing line never costs the run
        return [f"summary: not available ({type(exc).__name__}: {exc})"]
