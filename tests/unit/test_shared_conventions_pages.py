"""The conventions reach the child - on its story page, on `design/conventions.md`, in its note's guidance,
in the developer prompt's disclosure and on the `design_tasks/<id>.md` record.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.contracts import BlastRadius, SharedConvention
from autonomous_agent.nodes.design_backlog import BacklogRow, DesignBacklog, render_design_task
from autonomous_agent.nodes.design_gate import build_design_gate
from autonomous_agent.nodes.dev_pool import _story_note
from autonomous_agent.nodes.shared_pages import (
    SHARED_PATHS,
    conventions_page,
    story_page,
)
from autonomous_agent.roles.factory import _developer_story_section
from tests.unit.test_consumers import _design, _ledger, _story

CACHE_KEYS = SharedConvention(
    name="cacheKeys",
    kind="key_prefix",
    value="cacheKeys.returnRequest(transferId) -> `returns:req:<transferId>`",
    owner="S-1",
    shared_with=["S-3", "S-4"],
)
ERRORS = SharedConvention(
    name="ReturnErrors",
    kind="error_code",
    value="ReturnErrors.<CODE>(detail?)",
    owner="S-1",
    shared_with=[],
    note="one family for every return error",
)
STORE = SharedConvention(
    name="ReturnStore",
    kind="interface",
    value="new ReturnStore({ cache, ttl = 0 })",
    owner="S-3",
    shared_with=["S-4"],
)


def _three() -> tuple:
    s1 = _story("S-1", shared_conventions=[CACHE_KEYS, ERRORS])
    s3 = _story("S-3", shared_conventions=[STORE])
    s4 = _story("S-4")
    return s1, s3, s4


def test_story_page_section_sits_between_integration_points_and_test_plan() -> None:
    s1, s3, s4 = _three()
    design = _design(s1, s3, s4)
    radius = BlastRadius(summary="purely additive")

    owner = story_page(s1, radius, design=design)
    headings = [ln for ln in owner.splitlines() if ln.startswith("## ")]
    assert headings.index("## Shared Conventions") == headings.index("## Integration Points") + 1
    assert headings.index("## Test Plan") == headings.index("## Shared Conventions") + 1
    section = owner[owner.index("## Shared Conventions") : owner.index("## Test Plan")]
    assert "| Role | Name | Kind | Value | Owner | Shared with |" in section
    assert (
        "| owner | cacheKeys | key_prefix | cacheKeys.returnRequest(transferId) -> `returns:req:<transferId>` | S-1 | S-3, S-4 |"
        in section
    )
    assert (
        "| owner | ReturnErrors | error_code | ReturnErrors.<CODE>(detail?) | S-1 | every story |"
        in section
    )
    assert "ReturnStore" not in section, "S-1 neither owns nor is named by S-3's convention"

    consumer = story_page(s4, radius, design=design)
    section = consumer[consumer.index("## Shared Conventions") : consumer.index("## Test Plan")]
    assert "| consumer | cacheKeys | key_prefix |" in section
    assert (
        "| consumer | ReturnErrors | error_code |" in section
    ), "an empty shared_with is every story"
    assert (
        "| consumer | ReturnStore | interface | new ReturnStore({ cache, ttl = 0 }) | S-3 | S-4 |"
        in section
    )
    assert "| owner |" not in section

    # Without a design the renderer still prints the slot - the story's own entries as owner rows, or none.
    alone = story_page(s4, radius)
    assert (
        alone[alone.index("## Shared Conventions") : alone.index("## Test Plan")].splitlines()[2]
        == "none"
    )
    own = story_page(s1, None)
    assert "| owner | cacheKeys |" in own


def test_conventions_page_groups_by_owner() -> None:
    s1, s3, s4 = _three()
    page = conventions_page(_design(s1, s3, s4))
    assert page.startswith("# Shared conventions")
    assert page.index("## S-1") < page.index("## S-3")
    s1_block = page[page.index("## S-1") : page.index("## S-3")]
    assert "| Name | Kind | Value | Shared with | Note |" in s1_block
    assert "| cacheKeys | key_prefix |" in s1_block and "| ReturnErrors | error_code |" in s1_block
    assert "one family for every return error" in s1_block
    assert "## S-4" not in page, "a story that owns nothing has no block"
    assert "none" in conventions_page(_design(s4))


@pytest.mark.asyncio
async def test_the_gate_writes_the_page_and_the_story_pages_carry_the_rows(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    s1, s3, s4 = _three()
    await build_design_gate(led).invoke_async(_design(s1, s3, s4).model_dump_json(), led)
    shared = Path(led["run_dir"]) / "shared"
    page = (shared / SHARED_PATHS.design_conventions).read_text(encoding="utf-8")
    assert "## S-1" in page and "## S-3" in page
    s4_page = (shared / "stories" / "S-4.md").read_text(encoding="utf-8")
    assert (
        "| consumer | ReturnStore |" in s4_page
    ), "the gate renders the page with the whole design"
    assert SHARED_PATHS.design_conventions == "design/conventions.md"


def test_story_note_and_disclosure_name_the_page() -> None:
    s1, s3, s4 = _three()
    note = _story_note(s4, _design(s1, s3, s4), ["R1"])
    assert "shared conventions you own and the ones you consume" in note
    assert "implement owned ones exactly as written" in note
    assert "use consumed ones verbatim" in note
    assert f"`{SHARED_PATHS.design_conventions}`" in note
    section = _developer_story_section("S-4")
    assert "not the architect's `design.md`" in section, "the disclosure is kept"
    assert "shared conventions" in section and "`design/conventions.md`" in section


def test_design_task_prints_the_section() -> None:
    s1, s3, s4 = _three()
    backlog = DesignBacklog(rows=[BacklogRow(id="S-4", title="t")])
    text = render_design_task(backlog, s4, [], stories=[s1, s3, s4])
    context = text.split("## Context")[1].split("## Steps")[0]
    assert (
        f"- Shared conventions: {SHARED_PATHS.design_conventions} - "
        "consumes cacheKeys, ReturnErrors, ReturnStore"
    ) in context
    assert "returns:req" not in context and "new ReturnStore" not in context
    owner_text = render_design_task(backlog, s1, [], stories=[s1, s3, s4])
    assert (
        f"- Shared conventions: {SHARED_PATHS.design_conventions} - owns cacheKeys, ReturnErrors"
        in owner_text
    )
    assert "Shared convention" not in render_design_task(backlog, s4, [])
