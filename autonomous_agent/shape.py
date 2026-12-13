"""The design's shape.

A deep, wide design's waves can outrun the run's time budget. This
module measures the shape - the longest `depends_on` chain, the P0's size, the tasks per story -
against `config.ShapeThresholds` and reports findings, never refusals:

* `shape_report(stories, thresholds)`: `depth`, `p0_count`, `p0_files` and the findings `depth`,
  `p0_count`, `p0_files`; reads `.id`, `.depends_on`, `.priority`, `.writes_under` by `getattr`, so it
  takes a `UserStory` and a segments `StorySkeleton` alike. Never raises: unknown ids are ignored,
  cycles are cut.
* `plan_shape(tasks_by_story, p0_ids, thresholds)`: the task-count findings `p0_tasks`, `story_tasks`.
* `reask_prompt(report, thresholds)`: the one re-ask of the sketch.

Every finding is one string `<kind>: <text>`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from autonomous_agent.config import ShapeThresholds

__all__ = [
    "SHAPE",
    "SHAPE_RULE",
    "ShapeReport",
    "ShapeThresholds",
    "plan_shape",
    "reask_prompt",
    "shape_report",
]

#: The trace phase and the ledger key, one word for one fact.
SHAPE = "shape"

SHAPE_RULE = (
    "Depend on the foundation only; depend on a sibling only when you read a file it writes; "
    "keep the P0 to the contracts others need."
)

#: How many findings the re-ask quotes - keeps it within 120 words.
REASK_FINDINGS_MAX = 4


@dataclass(frozen=True)
class ShapeReport:
    stories: int
    depth: int
    p0_count: int
    p0_ids: list[str] = field(default_factory=list)
    p0_files: int = 0
    findings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _ids(value: Any) -> list[str]:
    return [str(v) for v in value] if isinstance(value, (list, tuple)) else []


def _longest_chain(deps: Mapping[str, list[str]]) -> list[str]:
    """The longest chain foundation-first; a back edge (cycle) is cut. Never raises."""
    memo: dict[str, list[str]] = {}

    def chain(sid: str, path: frozenset[str]) -> list[str]:
        if sid in memo:
            return memo[sid]
        best: list[str] = []
        for dep in deps.get(sid, []):
            if dep not in deps or dep in path or dep == sid:
                continue
            candidate = chain(dep, path | {sid})
            if len(candidate) > len(best):
                best = candidate
        memo[sid] = [*best, sid]
        return memo[sid]

    longest: list[str] = []
    for sid in deps:
        candidate = chain(sid, frozenset())
        if len(candidate) > len(longest):
            longest = candidate
    return longest


def shape_report(stories: Iterable[Any], thresholds: ShapeThresholds) -> ShapeReport:
    items = list(stories)
    deps: dict[str, list[str]] = {}
    for story in items:
        deps.setdefault(str(getattr(story, "id", "")), _ids(getattr(story, "depends_on", [])))
    longest = _longest_chain(deps)
    p0 = [s for s in items if getattr(s, "priority", None) == "P0"]
    p0_ids = [str(getattr(s, "id", "")) for s in p0]
    p0_paths = {sid: len(_ids(getattr(s, "writes_under", []))) for sid, s in zip(p0_ids, p0)}
    findings: list[str] = []
    if len(longest) > thresholds.max_depth:
        findings.append(
            f"depth: {' → '.join(longest)} is {len(longest)} stories deep "
            f"(max {thresholds.max_depth})"
        )
    if len(p0_ids) > thresholds.max_p0:
        findings.append(
            f"p0_count: {len(p0_ids)} P0 stories {', '.join(p0_ids)} (max {thresholds.max_p0})"
        )
    for sid, n in p0_paths.items():
        if n > thresholds.p0_max_files:
            findings.append(
                f"p0_files: {sid} writes under {n} paths (max {thresholds.p0_max_files})"
            )
    return ShapeReport(
        stories=len(items),
        depth=len(longest),
        p0_count=len(p0_ids),
        p0_ids=p0_ids,
        p0_files=sum(p0_paths.values()),
        findings=findings,
    )


def plan_shape(
    plan_tasks_by_story: Mapping[str, int], p0_ids: Sequence[str], thresholds: ShapeThresholds
) -> list[str]:
    """`p0_tasks` per P0 story over `p0_max_tasks`, then `story_tasks` per story over `max_tasks`."""
    p0 = [
        f"p0_tasks: {sid} has {n} tasks (max {thresholds.p0_max_tasks})"
        for sid, n in plan_tasks_by_story.items()
        if sid in p0_ids and n > thresholds.p0_max_tasks
    ]
    story = [
        f"story_tasks: {sid} has {n} tasks (max {thresholds.max_tasks})"
        for sid, n in plan_tasks_by_story.items()
        if n > thresholds.max_tasks
    ]
    return p0 + story


def reask_prompt(report: ShapeReport, thresholds: ShapeThresholds) -> str:
    """The findings, the rule and the thresholds; asks for the sketch again. At most 120 words."""
    quoted = [f"- {f}" for f in report.findings[:REASK_FINDINGS_MAX]]
    if len(report.findings) > REASK_FINDINGS_MAX:
        quoted.append(f"- (+{len(report.findings) - REASK_FINDINGS_MAX} more)")
    return "\n".join(
        [
            "The sketch's shape crosses its thresholds:",
            *quoted,
            f"Rule: {SHAPE_RULE}",
            (
                f"Thresholds: depth at most {thresholds.max_depth} stories, at most "
                f"{thresholds.max_p0} P0, at most {thresholds.p0_max_files} paths per P0."
            ),
            "Call the sketch tool again with the corrected stories.",
        ]
    )
