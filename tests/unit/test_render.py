"""`nodes/render.py`: the three documents, rendered from the structured artifacts.

The property under test: the rendered document is *derived*, so it cannot
disagree with the artifact. A requirement heading exists for every id because the loop is over
`rs.requirements`; a box is ticked exactly when `Task.done` is; every story, every evidence string and
every blast-radius id is in the text because the renderer copies it. `annotate_requirements` is imported
here — and only here — to prove the heading shape it anchors on is the one `render_requirements` emits;
the module itself must not import `nodes.terminal`, which imports the gates.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from pydantic import ValidationError

import autonomous_agent.nodes.render as render_module
from autonomous_agent.contracts import (
    BlastRadius,
    Design,
    Deviation,
    GuidanceRecord,
    Impact,
    Implementation,
    IntegrationPoint,
    Requirement,
    RequirementSet,
    Task,
    TaskPlan,
    Unfinished,
    UserStory,
)
from autonomous_agent.nodes.render import (
    DESIGN_MARKDOWN_STAND_IN,
    OVERVIEW_SOFT_LIMIT_CHARS,
    REQUIREMENTS_MARKDOWN_STAND_IN,
    render_design,
    render_requirements,
    render_tasks,
)
from autonomous_agent.nodes.terminal import (
    _REQUIREMENT_HEADING,
    Fulfilment,
    annotate_requirements,
)

# The recorded corpus, read through the one module allowed to touch it (see `recorded_runs.RULE`).
from tests.harness.recorded_runs import measure, sweep, sweep_designs, sweep_plans

# --- fixtures ------------------------------------------------------------------------------------

ORDER_LOOKUP = "ts-order-service@master::order.service.OrderServiceImpl.getOrderById#1:3f2a1c"
CANCEL_CALLER = "ts-cancel-service@master::cancel.service.CancelServiceImpl.cancelOrder#2:9ab1c0"
REACH_ROUTE = "reporting@main::app.routes.reach"
POINTS_ROUTE = "ts-rewards-service@master::rewards.controller.RewardsController.getPoints#1:77aa01"


def _guidance(**kw: Any) -> GuidanceRecord:
    base: dict[str, Any] = {
        "queries": ["how to write a requirements document", "EARS acceptance criteria"],
        "sources": [],
        "fallback_used": True,
        "fallback_file": "autonomous_agent/guidance/steering/requirements.md",
        "summary": "No organisational guidance in Lorekeeper; the steering file was used.",
    }
    base.update(kw)
    return GuidanceRecord(**base)


def _requirement(rid: str, statement: str, **kw: Any) -> Requirement:
    base: dict[str, Any] = {
        "id": rid,
        "statement": statement,
        "input": "a campaign id",
        "logic": "join the three reach tables and deduplicate on customer id",
        "measurable_output": "one deduplicated reach count per campaign",
        "acceptance_criteria": [
            "WHEN a known campaign is requested THE Service SHALL return a non-zero count",
            "IF the campaign is unknown THEN THE Service SHALL return not-found",
        ],
        "existing_surfaces": [REACH_ROUTE],
        "assumption": None,
    }
    base.update(kw)
    return Requirement(**base)


def _requirement_set(
    *requirements: Requirement, markdown: str = "We need reach."
) -> RequirementSet:
    return RequirementSet(
        status="validated",
        requirements=list(requirements),
        markdown=markdown,
        guidance=_guidance(),
    )


def _story(sid: str, title: str, **kw: Any) -> UserStory:
    base: dict[str, Any] = {
        "id": sid,
        "requirement_ids": ["1"],
        "title": title,
        "description": "Expose a new read-only endpoint on the reporting service.",
        "depends_on": [],
        "integration_points": [],
        "test_plan": ["returns 200 for a known campaign", "returns 404 for an unknown one"],
        "measurable_done": "p95 under 400 ms on the fixture corpus",
        "writes_under": [],
    }
    base.update(kw)
    return UserStory(**base)


def _design(*stories: UserStory, **kw: Any) -> Design:
    base: dict[str, Any] = {
        "markdown": "The reach feature reads three tables and adds one endpoint.",
        "stories": list(stories),
        "guidance": _guidance(fallback_file="autonomous_agent/guidance/steering/design.md"),
        "blast_radius": BlastRadius(summary="purely additive: no existing component is changed"),
    }
    base.update(kw)
    return Design(**base)


def _task(tid: str, title: str, **kw: Any) -> Task:
    base: dict[str, Any] = {
        "id": tid,
        "title": title,
        "requirement_ids": ["1.1"],
        "story_ids": ["S-1"],
        "steps": ["add the route", "wire the handler"],
        "depends_on": [],
        "optional": False,
        "done": False,
    }
    base.update(kw)
    return Task(**base)


def _plan(*tasks: Task, **kw: Any) -> TaskPlan:
    base: dict[str, Any] = {
        "markdown": "Build the endpoint bottom-up: store, model, route, tests.",
        "tasks": list(tasks),
        "guidance": _guidance(fallback_file="autonomous_agent/guidance/steering/tasks.md"),
        "blast_radius": BlastRadius(summary="purely additive: no existing component is changed"),
    }
    base.update(kw)
    return TaskPlan(**base)


def _checklist(text: str) -> dict[str, bool]:
    """`{task id: ticked}` read back from the rendered `## Tasks` checklist."""
    boxes: dict[str, bool] = {}
    for line in text.split("\n"):
        match = re.match(r"^- \[(?P<box>[ x])\] (?P<id>\S+)\. ", line)
        if match:
            boxes[match["id"]] = match["box"] == "x"
    return boxes


def _section(text: str, heading: str) -> str:
    """The body of the **last** `## ` section under `heading`, up to the next `## ` heading; `""` when
    absent. The last, because a recorded Overview may be a whole authored document with
    its own `## Tasks` inside it, and such an Overview is rendered as it came, not deduplicated;
    the rendered section always follows the Overview."""
    matches = re.findall(
        rf"^{re.escape(heading)}\n(.*?)(?=^## |\Z)", text, re.MULTILINE | re.DOTALL
    )
    return str(matches[-1]) if matches else ""


# --- requirements ---------------------------------------------------------------------------------


def test_requirements_render_one_heading_per_id_that_annotate_requirements_resolves() -> None:
    """One `### Requirement <id>: <title>` per requirement, in order, and `annotate_requirements`
    anchors on every one of them — the heading shape is `terminal._REQUIREMENT_HEADING`'s, verified by
    the function that consumes it rather than by a second copy of the regex."""
    long_statement = (
        "Surface cross-company reach for every campaign the operator can see, deduplicated across "
        "the three companies that share a customer base. Nothing else changes."
    )
    rs = _requirement_set(
        _requirement("1", "Surface cross-company reach. Nothing else changes.", assumption=None),
        _requirement(
            "2",
            long_statement,
            existing_surfaces=[],
            assumption="Reach is counted per customer id, not per device.",
        ),
        markdown="# My own title\n\nThe operator wants reach across companies.\n",
    )
    text = render_requirements(rs)

    headings = [m for m in map(_REQUIREMENT_HEADING.match, text.split("\n")) if m]
    assert [m["id"] for m in headings] == ["1", "2"], "one heading per id, in artifact order"
    assert headings[0]["title"].strip() == "Surface cross-company reach"
    assert len(headings[1]["title"].strip()) <= 80, "the title is cut at 80 chars"
    assert headings[1]["title"].strip().startswith("Surface cross-company reach for every")

    fulfilment = [
        Fulfilment("1", [("T1", True)], "reported done (1 of 1 tasks)"),
        Fulfilment("2", [], "not covered"),
    ]
    annotated = annotate_requirements(text, fulfilment, implementing=True)
    assert annotated is not None, "annotate_requirements anchored on no heading"
    _, ids = annotated
    assert ids == ["1", "2"], "every id annotated exactly once"

    assert text.startswith("# Requirements Document\n")
    intro = _section(text, "## Introduction")
    assert "The operator wants reach across companies." in intro
    assert "# My own title" in intro, "the Overview is the role's markdown, verbatim"
    body = _section(text, "## Requirements")
    for label in ("Statement", "Input", "Logic", "Measurable output", "Acceptance criteria"):
        assert f"**{label}:**" in body, label
    assert "1.1" in body and "1.2" in body and "2.1" in body, "criteria numbered <id>.<n>"
    assert "WHEN a known campaign is requested" in body
    assert REACH_ROUTE in body, "existing surfaces are listed"
    assert "Reach is counted per customer id" in body, "the assumption, when set"
    req1 = body.split("### Requirement 2")[0]
    assert "**Assumption:**" not in req1, "no Assumption line when none was recorded"

    source = Path(render_module.__file__).read_text(encoding="utf-8")
    assert (
        "nodes.terminal" not in source and "from autonomous_agent.nodes import" not in source
    ), "render.py must not import terminal (it imports the gates); only the test may"


# --- design -----------------------------------------------------------------------------------------


def test_design_render_names_every_story_and_every_evidence_and_the_blast_radius() -> None:
    """Every story id is a heading, every integration point's `evidence` is in the text verbatim, and
    the blast radius carries every `changed` and `traced` id, every impact with its `repaired_by`, and
    the summary. Nothing is paraphrased: these are the ids a reader looks up in Lorekeeper."""
    design = _design(
        _story(
            "S-1",
            "Add the reach endpoint",
            requirement_ids=["1", "2.1"],
            integration_points=[
                IntegrationPoint(
                    service="reporting", api="GET /v1/reach", direction="pull", evidence=REACH_ROUTE
                ),
                IntegrationPoint(
                    service="ts-rewards-service",
                    api="GET /api/v1/rewards/points/{id}",
                    direction="push",
                    evidence=POINTS_ROUTE,
                ),
            ],
            writes_under=["reporting/app/routes.py", "reporting/tests/"],
        ),
        _story(
            "S-2",
            "Repair the cancel caller",
            requirement_ids=["2"],
            depends_on=["S-1"],
            description="The order lookup gains a `points` field; the cancel caller re-reads it.",
        ),
        blast_radius=BlastRadius(
            changed=[ORDER_LOOKUP],
            traced=[ORDER_LOOKUP, REACH_ROUTE],
            impacts=[
                Impact(
                    component=CANCEL_CALLER,
                    service="ts-cancel-service",
                    files=["ts-cancel-service/src/main/java/cancel/service/CancelServiceImpl.java"],
                    effect="The response drops `orderStatus`, which this caller reads.",
                    repaired_by="S-2",
                )
            ],
            summary="getOrderById gains a `points` field; one caller in ts-cancel-service breaks.",
        ),
    )
    text = render_design(design)

    assert text.startswith("# Design Document\n")
    assert "The reach feature reads three tables" in _section(text, "## Overview")
    stories = _section(text, "## Stories")
    assert "### S-1: Add the reach endpoint" in stories
    assert "### S-2: Repair the cancel caller" in stories
    assert REACH_ROUTE in stories and POINTS_ROUTE in stories, "every evidence, verbatim"
    assert "GET /api/v1/rewards/points/{id}" in stories and "push" in stories
    assert "reporting/app/routes.py" in stories, "writes_under is listed"
    assert "returns 404 for an unknown one" in stories, "the test plan is listed"
    assert "p95 under 400 ms" in stories, "measurable done is listed"
    assert re.search(r"\*\*Depends on:\*\*.*S-1", stories), "depends_on is stated"

    coverage = _section(text, "## Requirements coverage summary")
    for rid in ("1", "2.1", "2"):
        assert re.search(
            rf"^\| {re.escape(rid)} \|", coverage, re.MULTILINE
        ), f"requirement {rid} has a row"
    assert re.search(r"^\| 2 \| S-2 \|", coverage, re.MULTILINE)

    radius = _section(text, "## Blast radius")
    assert ORDER_LOOKUP in radius, "changed and traced ids, verbatim"
    assert CANCEL_CALLER in radius and "S-2" in radius, "the impact and what repairs it"
    assert "getOrderById gains a `points` field" in radius, "the summary"

    guidance = _section(text, "## Guidance")
    assert "how to write a requirements document" in guidance
    assert "autonomous_agent/guidance/steering/design.md" in guidance


# --- tasks ------------------------------------------------------------------------------------------


def test_tasks_render_ticks_exactly_the_done_tasks_and_lists_unfinished_and_deviations() -> None:
    """The box is `done`, read off the structured task: the checklist read back from the document is
    exactly `{task id: done}`. `(optional)` marks the optional task, the steps are indented under it,
    `depends_on` is stated, and the Developer's two accounts render as their own sections."""
    plan = _plan(
        _task("1", "Add the store helpers", done=True),
        _task("1.1", "Property test for the average", done=True, optional=True, depends_on=["1"]),
        _task(
            "2",
            "Wire the endpoint",
            story_ids=["S-2"],
            requirement_ids=["2.1", "2.2"],
            steps=["add the route", "return not-found for an unknown id"],
            depends_on=["1"],
        ),
        implementation=Implementation(
            requirement_ids=["1.1"],
            files_added=["reporting/app/store.py"],
            files_modified=["reporting/app/main.py"],
            tests_added=["reporting/tests/test_store.py"],
            test_command="pytest -q reporting/tests",
        ),
        unfinished=[
            Unfinished(story_id="S-2", reason="Not started: the budget ran out after S-1."),
        ],
        deviations=[
            Deviation(
                design_said="`GET /v1/reach` returns `{reach: int}`",
                built="`GET /v1/reach` returns `{reach: int, companies: int}`",
                why="The one existing consumer reads `companies` off the same response.",
            )
        ],
    )
    text = render_tasks(plan)

    assert text.startswith("# Implementation Plan\n")
    assert "Build the endpoint bottom-up" in _section(text, "## Overview")
    assert "purely additive" in _section(text, "## Blast radius")

    tasks = _section(text, "## Tasks")
    assert _checklist(tasks) == {
        t.id: t.done for t in plan.tasks
    }, "the box is `done`, nothing else"
    assert "- [x] 1. Add the store helpers — stories S-1 — requirements 1.1" in tasks
    assert "- [ ] 2. Wire the endpoint — stories S-2 — requirements 2.1, 2.2" in tasks
    assert "Property test for the average (optional)" in tasks
    assert re.search(
        r"^\s+1\. add the route$", tasks, re.MULTILINE
    ), "steps are an indented numbered list"
    assert re.search(r"^\s+2\. return not-found for an unknown id$", tasks, re.MULTILINE)
    assert re.search(r"^\s+.*[Dd]epends on:? 1$", tasks, re.MULTILINE), "depends_on is stated"

    unfinished = _section(text, "## Unfinished")
    assert re.search(
        r"^\| S-2 \| Not started: the budget ran out after S-1\. \|", unfinished, re.MULTILINE
    )
    deviations = _section(text, "## Deviations")
    assert "`GET /v1/reach` returns `{reach: int}`" in deviations
    assert "`{reach: int, companies: int}`" in deviations
    assert "reads `companies` off the same response" in deviations
    implementation = _section(text, "## Implementation")
    assert "reporting/app/store.py" in implementation
    assert "reporting/app/main.py" in implementation
    assert "reporting/tests/test_store.py" in implementation
    assert "pytest -q reporting/tests" in implementation

    plan_only = _plan(_task("1", "Add the store helpers"), _task("2", "Wire the endpoint"))
    text = render_tasks(plan_only)
    assert "- [x]" not in text, "a plan-only run ticks nothing"
    assert _checklist(_section(text, "## Tasks")) == {"1": False, "2": False}
    for heading in ("## Unfinished", "## Deviations", "## Implementation"):
        assert heading not in text, f"{heading} is rendered only when there is something to say"


# --- the recorded corpus --------------------------------------------------------------------------------


@sweep("designs", "plans")
def test_render_never_raises_on_the_recorded_artifacts() -> None:
    """Every recorded `requirements.json`, `design.json` and `tasks.json` that validates against today's
    contract renders — and the rendered requirements still anchor `annotate_requirements` on every id.
    An artifact that lacks a required field (`blast_radius`, `unfinished`)
    does not validate and is not rendered: the renderers' promise is over validated artifacts. What was
    rendered and what was left out is measured, never asserted."""
    rendered = {"requirements": 0, "designs": 0, "plans": 0}
    not_validating = 0
    for design_record in sweep_designs():
        if design_record.payload is None:
            continue
        try:
            design = Design.model_validate(design_record.payload)
        except ValidationError:
            not_validating += 1
            continue
        text = render_design(design)
        assert text.startswith("# Design Document\n"), design_record.path
        for story in design.stories:
            assert f"### {story.id}: " in text, (design_record.path, story.id)
        rendered["designs"] += 1
    for plan_record in sweep_plans():
        if plan_record.payload is not None:
            try:
                plan = TaskPlan.model_validate(plan_record.payload)
            except ValidationError:
                not_validating += 1
            else:
                text = render_tasks(plan)
                assert text.startswith("# Implementation Plan\n"), plan_record.path
                boxes = _checklist(_section(text, "## Tasks"))
                assert boxes == {t.id: t.done for t in plan.tasks}, plan_record.path
                rendered["plans"] += 1
        if plan_record.requirements is not None:
            try:
                rs = RequirementSet.model_validate(plan_record.requirements)
            except ValidationError:
                not_validating += 1
                continue
            text = render_requirements(rs)
            assert text.startswith("# Requirements Document\n"), plan_record.path
            fulfilment = [Fulfilment(r.id, [], "not covered") for r in rs.requirements]
            annotated = annotate_requirements(text, fulfilment, implementing=False)
            assert annotated is not None, plan_record.path
            assert annotated[1] == [r.id for r in rs.requirements], plan_record.path
            rendered["requirements"] += 1
    note = measure("render", **rendered, not_validating=not_validating)
    assert sum(rendered.values()), note


# --- the constants ---------------------------------------------------------------------------------------


def test_stand_ins_are_one_sentence_and_non_empty() -> None:
    """The two stand-ins replace `markdown` in the hand-off payloads: one sentence each, saying
    the document is on disk and rendered from these fields. The soft limit is a finding's
    threshold, never a refusal's."""
    for stand_in in (REQUIREMENTS_MARKDOWN_STAND_IN, DESIGN_MARKDOWN_STAND_IN):
        assert stand_in.strip() == stand_in and stand_in, "non-empty, no stray whitespace"
        assert "\n" not in stand_in
        assert stand_in.endswith("."), "a sentence"
        assert len(re.findall(r"[.!?](?:\s|$)", stand_in)) == 1, "exactly one sentence"
        assert "rendered" in stand_in and "field" in stand_in, "says where the document came from"
    assert "requirements.md" in REQUIREMENTS_MARKDOWN_STAND_IN
    assert "design.md" in DESIGN_MARKDOWN_STAND_IN
    assert REQUIREMENTS_MARKDOWN_STAND_IN != DESIGN_MARKDOWN_STAND_IN
    assert OVERVIEW_SOFT_LIMIT_CHARS == 6_000
