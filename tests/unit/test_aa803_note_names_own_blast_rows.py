"""The hand-off note names the story's own blast-radius rows and the page's path for the rest.

The design names one to five impact rows per story as that story's repair, and most stories none.
The note carries those rows; `design/blast_radius.md` is named for the rest and is not on the
read-first list; the counts named are on the `first_message` event.
"""

from typing import Any

from autonomous_agent.contracts import BlastRadius, Design, GuidanceRecord, Impact, UserStory
from autonomous_agent.nodes import dev_pool
from autonomous_agent.nodes.shared_pages import story_note
from autonomous_agent.roles.factory import _developer_story_section

_PAGE = "design/blast_radius.md"


def _story(sid: str) -> UserStory:
    return UserStory.model_validate(
        {
            "id": sid,
            "title": f"Story {sid}",
            "description": f"TEXT-{sid}",
            "requirement_ids": ["R1"],
            "priority": "P0",
            "integration_points": [],
            "test_plan": ["assert it"],
            "measurable_done": "it holds",
            "writes_under": [f"svc-{sid.lower()}/src/"],
        }
    )


def _impact(component: str, repaired_by: str, effect: str) -> Impact:
    return Impact.model_validate(
        {
            "component": component,
            "service": component.split("@", 1)[0],
            "files": [],
            "effect": effect,
            "repaired_by": repaired_by,
        }
    )


def _radius() -> BlastRadius:
    changed = "svc-a@main::a.Lookup.find"
    return BlastRadius.model_validate(
        {
            "changed": [changed],
            "traced": [changed],
            "impacts": [
                _impact(
                    "svc-b@main::b.Caller.read", "S-1", "EFFECT-ONE: the shape it reads changes"
                ),
                _impact("svc-c@main::c.Report.sum", "S-2", "EFFECT-TWO: a column is added"),
                _impact("svc-d@main::d.Export.row", "S-1", "EFFECT-THREE: a field is renamed"),
            ],
            "summary": "one lookup, three dependents",
        }
    )


def _design() -> Design:
    return Design(
        markdown="# Design",
        stories=[_story("S-1"), _story("S-2"), _story("S-3")],
        guidance=GuidanceRecord(queries=["q"], sources=["s"], summary="g", fallback_used=False),
        blast_radius=_radius(),
    )


def _section(note: str, heading: str) -> str:
    return note.split(heading, 1)[1].split("\n## ", 1)[0]


def test_the_note_names_the_rows_the_story_repairs_and_the_path_for_the_rest() -> None:
    note = story_note(_story("S-1"), ["R1"], ["Plan only this story."], radius=_radius())
    rows = _section(note, "## Blast radius: the rows your story repairs")
    assert "2 of the design's 3 impact rows" in rows
    assert "`svc-b@main::b.Caller.read`" in rows and "EFFECT-ONE" in rows
    assert "`svc-d@main::d.Export.row`" in rows and "EFFECT-THREE" in rows
    assert "svc-c@main" not in note and "EFFECT-TWO" not in note, "a sibling's row is not handed"
    assert f"- `{_PAGE}` — " in rows and "only when" in rows
    first = _section(note, "## Read these first")
    assert _PAGE not in first, "the whole page is no longer read first"
    # Nor is the whole run's delivery page.
    assert "delivery.md" not in first and "- `stories/S-1.md` — " in first

    # A story no row names: said in one line, with the path.
    none = story_note(_story("S-3"), ["R1"], [], radius=_radius())
    rows = _section(none, "## Blast radius: the rows your story repairs")
    assert "No impact row of the design names story S-3" in rows and "|" not in rows
    assert f"- `{_PAGE}` — " in rows

    # Without the design's record the page is among the pages to read.
    old = story_note(_story("S-1"), ["R1"], [])
    assert f"- `{_PAGE}` — " in _section(old, "## Read these first")
    assert "## Blast radius: the rows" not in old


def test_the_child_note_no_longer_orders_the_whole_page_read() -> None:
    note = dev_pool._story_note(_story("S-1"), _design(), ["R1"])
    assert "EFFECT-ONE" in note and "EFFECT-TWO" not in note
    assert "The delivery order and the blast radius are in the named files" not in note
    guidance = _section(note, "## Guidance for you")
    # The delivery page is named with when to open it, not as a read.
    assert "`delivery.md`" in guidance and "before planning" not in guidance
    assert "the rows above" in guidance and f"`{_PAGE}`" in guidance
    assert dev_pool.impact_counts(_story("S-1"), _design()) == {
        "impacts_named": 2,
        "impacts_total": 3,
    }
    assert dev_pool.impact_counts(_story("S-3"), _design())["impacts_named"] == 0


def test_the_child_brief_says_where_its_rows_are() -> None:
    section = _developer_story_section("S-4")
    assert "rows your story repairs" in section and f"`{_PAGE}`" in section
    assert "only when" in section


def test_the_first_message_event_carries_the_counts(tmp_path: Any) -> None:
    from autonomous_agent.ledger import read_trace

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    ledger: dict[str, Any] = {"run_dir": str(run_dir)}
    dev_pool.child_first_message(
        [{"text": "Original Task: do it"}],
        None,
        "NOTE",
        story="S-1",
        baseline=None,
        writes_under=[],
        ledger=ledger,  # type: ignore[arg-type]
        facts=dev_pool.impact_counts(_story("S-1"), _design()),
    )
    events = [e for e in read_trace(ledger) if e.get("phase") == "first_message"]  # type: ignore[arg-type]
    assert len(events) == 1
    assert (events[0]["impacts_named"], events[0]["impacts_total"]) == (2, 3)
