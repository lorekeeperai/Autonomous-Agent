"""Shared conventions in the structured design: a cross-story decision is a field of the story,
surfaced to the child, checked by the gates as findings, and recorded.

1. A ``Design`` with and without the field validates and round-trips; ``AuthoredStory`` carries it;
   ``design.md`` prints the table.
2. ``story_page`` prints the section at its slot for an owner and a consumer and ``none`` otherwise;
   the gate writes ``design/conventions.md``; the note sentence and the disclosure name it;
   ``design_tasks/<id>.md`` prints it.
3. On a fixture design the gate's event and stash carry one ``convention_conflict``, one
   ``convention_without_owner``, ≥ 1 ``convention_in_prose_only``, and the gate accepts; the task gate
   records ``convention_unplanned`` for an owner's silent plan and ``convention_unused`` for a consumer's;
   ``status.md`` renders ``## Conventions``; the brief names ``design/conventions.md`` and
   ``IntegrationReport`` loads ``convention_divergences``.
4. ``flow_facts`` exposes ``x.conventions``; the gotchas carry the names.
"""

from __future__ import annotations

import json
from pathlib import Path

from autonomous_agent.authoring import AuthoredStory
from autonomous_agent.contracts import Design, IntegrationReport, SharedConvention, UserStory
from autonomous_agent.conventions import (
    CONVENTION_CONFLICT,
    CONVENTION_IN_PROSE_ONLY,
    CONVENTION_UNPLANNED,
    CONVENTION_UNUSED,
    CONVENTION_WITHOUT_OWNER,
    CONVENTIONS,
    conventions_report,
    plan_conventions,
)
from autonomous_agent.harness import flow_facts
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.design_backlog import BacklogRow, DesignBacklog, render_design_task
from autonomous_agent.nodes.design_gate import DESIGN_KEY, build_design_gate
from autonomous_agent.nodes.dev_pool import _story_note
from autonomous_agent.nodes.render import render_design
from autonomous_agent.nodes.shared_pages import SHARED_PATHS, conventions_page, story_page
from autonomous_agent.nodes.task_gate import build_task_gate
from autonomous_agent.nodes.terminal import CONVENTIONS_HEADING, build_run_report
from autonomous_agent.roles.factory import _developer_story_section, integration_brief, load_prompt
from tests.harness.test_flow_facts import synthetic_run
from tests.unit.test_consumers import _design, _story
from tests.unit.test_conventions_gates import _fixture_design, _ledger
from tests.unit.test_task_gate import plan as make_plan
from tests.unit.test_task_gate import task as make_task

ROOT = Path(__file__).resolve().parents[2]
FEATURE = "Shared conventions in the structured design"
DOCS = ("docs/gotchas.md",)
CACHE_KEYS = SharedConvention(
    name="cacheKeys",
    kind="key_prefix",
    value="returns:req:<transferId>",
    owner="S-1",
    shared_with=["S-3"],
)


async def test_exit_criteria_shared_conventions(tmp_path: Path) -> None:
    # 1. the field
    owner = _story("S-1", shared_conventions=[CACHE_KEYS])
    consumer = _story("S-3")
    design = _design(owner, consumer)
    again = Design.model_validate(json.loads(design.model_dump_json()))
    assert (
        again.stories[0].shared_conventions == [CACHE_KEYS]
        and again.stories[1].shared_conventions == []
    )
    assert (
        UserStory.model_validate(
            {**consumer.model_dump(), "shared_conventions": None}
        ).shared_conventions
        == []
    )
    assert "shared_conventions" in AuthoredStory.model_json_schema()["properties"]
    rendered = render_design(design)
    assert rendered.count("## Shared conventions") == 1 and "| cacheKeys | key_prefix |" in rendered
    assert "## Shared conventions" in load_prompt("architect_design")

    # 2. surfacing
    page = story_page(owner, None, design=design)
    headings = [ln for ln in page.splitlines() if ln.startswith("## ")]
    assert headings[headings.index("## Integration Points") + 1] == "## Shared Conventions"
    assert headings[headings.index("## Shared Conventions") + 1] == "## Test Plan"
    assert "| owner | cacheKeys |" in page
    assert "| consumer | cacheKeys |" in story_page(consumer, None, design=design)
    bare = story_page(_story("S-9"), None)
    assert (
        bare[bare.index("## Shared Conventions") : bare.index("## Test Plan")].splitlines()[2]
        == "none"
    )
    assert "## S-1" in conventions_page(design)
    note = _story_note(consumer, design, ["R1"])
    assert (
        "shared conventions you own and the ones you consume" in note
        and SHARED_PATHS.design_conventions in note
    )
    assert "`design/conventions.md`" in _developer_story_section("S-3")
    task_doc = render_design_task(
        DesignBacklog(rows=[BacklogRow(id="S-3", title="t")]), consumer, [], stories=design.stories
    )
    assert "- Shared conventions: design/conventions.md - consumes cacheKeys" in task_doc

    # 3. the gates
    led, _settings = _ledger(tmp_path / "design")
    result = await build_design_gate(led).invoke_async(_fixture_design().model_dump_json(), led)
    assert "# Hand-off from design_gate" in str(result)
    event = next(
        e for e in read_trace(led) if e["node"] == "design_gate" and e.get("phase") == CONVENTIONS
    )
    kinds = event["finding_kinds"]
    assert (
        kinds[CONVENTION_CONFLICT] == 1
        and kinds[CONVENTION_WITHOUT_OWNER] >= 1
        and kinds[CONVENTION_IN_PROSE_ONLY] >= 1
    )
    assert led[CONVENTIONS]["design"]["finding_kinds"] == kinds
    assert (Path(led["shared"]) / SHARED_PATHS.design_conventions).is_file()
    report = conventions_report(_fixture_design())
    assert report.finding_kinds == kinds

    led2, settings2 = _ledger(tmp_path / "plan", "R-1")
    led2["story_ids"] = ["S-1", "S-3"]
    led2[DESIGN_KEY] = design.model_dump(mode="json")
    led2[CONVENTIONS] = {"design": conventions_report(design).as_dict()}
    plan = make_plan(
        make_task("T-1", stories=["S-1"], steps=["wallet"]),
        make_task("T-2", stories=["S-3"], steps=["ui"]),
    )
    by_story = plan_conventions(design, plan)
    assert [f.kind for f in by_story["S-1"]] == [CONVENTION_UNPLANNED]
    assert [f.kind for f in by_story["S-3"]] == [CONVENTION_UNUSED]
    await build_task_gate(led2, settings2).invoke_async(plan.model_dump_json(), led2)
    plan_event = next(
        e for e in read_trace(led2) if e["node"] == "task_gate" and e.get("phase") == CONVENTIONS
    )
    assert plan_event["stories"]["S-1"]["unplanned"] == ["cacheKeys"]
    await build_run_report(led2).invoke_async("{}", led2)
    status = (Path(led2["run_dir"]) / "status.md").read_text(encoding="utf-8")
    assert CONVENTIONS_HEADING in status and f"{CONVENTION_UNPLANNED} ×1: cacheKeys (S-1)" in status
    brief = integration_brief()
    assert (
        "`design/conventions.md`" in brief
        and "`convention_divergences`" in brief
        and len(brief.split()) < 640
    )
    assert IntegrationReport.model_validate(
        {
            "build_ok": True,
            "tests_passed": 0,
            "tests_failed": 0,
            "status_markdown": "s",
            "convention_divergences": ["x"],
        }
    ).convention_divergences == ["x"]

    # 4. the record and the documents
    run = synthetic_run(tmp_path / "facts")
    trace = run / "aa-runs" / "demo-task-x-1" / "trace.jsonl"
    with trace.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps({"node": "design_gate", "phase": CONVENTIONS, **report.as_dict()}) + "\n"
        )
        handle.write(
            json.dumps(
                {"node": "task_gate", "phase": CONVENTIONS, "role": "developer", **plan_event}
            )
            + "\n"
        )
    facts = flow_facts.collect(run)["x"]["conventions"]
    assert (
        facts["conventions"] == report.conventions
        and facts["conflicts"] == 1
        and facts["unplanned"] == 1
    )
    assert facts["row"].startswith("shared conventions: ")
    for doc in DOCS:
        text = (ROOT / doc).read_text(encoding="utf-8")
        assert FEATURE in text and "shared_conventions" in text, doc
