"""A child's note names the pre-fetched blast-radius pages of its story's own surfaces, and
the path of the list for the rest.

The pages a child needs are those of the surfaces its own story names (its write paths, its
integration points, the impact rows it repairs). A child is handed the lines of its own surfaces'
pages and the directory that lists the rest; the counts are on its `first_message` event.
"""

from pathlib import Path
from typing import Any

from autonomous_agent.config import Settings
from autonomous_agent.contracts import BlastRadius, Design, GuidanceRecord, UserStory
from autonomous_agent.grounding.prefetch import (
    PAGES_PREFIX,
    prefetch_lines,
    story_prefetch_lines,
)
from autonomous_agent.ledger import new_run, read_trace
from autonomous_agent.nodes import dev_pool
from autonomous_agent.nodes.dev_pool import child_first_message, without_lines


def _stash(spaces: int = 8) -> dict[str, Any]:
    pages = [
        {
            "page": f"blast_radius/svc-{n}@main.{direction}.md",
            "space_id": f"svc-{n}@main",
            "direction": direction,
            "affected_services": [f"svc-{m}@main" for m in range(1, n)],
            "state": "fetched",
        }
        for n in range(1, spaces + 1)
        for direction in ("upstream", "downstream")
    ]
    return {"pages": pages, "affected": [f"svc-{m}@main" for m in range(1, spaces)]}


def _story(sid: str, writes: list[str], calls: list[str] = ()) -> UserStory:  # type: ignore[assignment]
    return UserStory.model_validate(
        {
            "id": sid,
            "title": f"Story {sid}",
            "description": f"TEXT-{sid}",
            "requirement_ids": ["R1"],
            "priority": "P0",
            "integration_points": [
                {
                    "service": service,
                    "api": "GET /things",
                    "direction": "pull",
                    "evidence": f"{service}@main::a.Things.list",
                }
                for service in calls
            ],
            "test_plan": ["assert it"],
            "measurable_done": "it holds",
            "writes_under": writes,
        }
    )


def _design() -> Design:
    changed = "svc-2@main::a.Lookup.find"
    return Design(
        markdown="# Design",
        stories=[
            _story("S-1", ["svc-2/src/"], ["svc-3"]),
            _story("S-2", ["svc-7/src/"]),
            _story("S-3", ["docs/"]),
        ],
        guidance=GuidanceRecord(queries=["q"], sources=["s"], summary="g", fallback_used=False),
        blast_radius=BlastRadius.model_validate(
            {
                "changed": [changed],
                "traced": [changed],
                "impacts": [
                    {
                        "component": "svc-5@main::b.Caller.read",
                        "service": "svc-5",
                        "effect": "the shape it reads changes",
                        "repaired_by": "S-1",
                    }
                ],
                "summary": "one lookup, one dependent",
            }
        ),
    )


def test_a_story_with_surfaces_gets_the_lines_of_its_own_pages() -> None:
    stash = _stash()
    whole = prefetch_lines(stash)
    lines, counts = story_prefetch_lines(stash, {"svc-2", "svc-5"})
    assert counts == {"pages_named": 4, "pages_listed": 16}
    # The page lines are the list's own lines, so the affected services stay on each.
    named = [line for line in lines if line.startswith("- `blast_radius/")]
    assert named == [
        line for line in whole if "`blast_radius/svc-2@" in line or "`blast_radius/svc-5@" in line
    ]
    assert len(named) == 4
    text = "\n".join(lines)
    assert "svc-7@main.upstream.md" not in text
    assert "12 other" in text and f'`shared_list("{PAGES_PREFIX}")`' in text
    assert "`blast_radius_of`" in text
    # A fraction of the whole list.
    assert len(text) < 0.45 * len("\n".join(whole))


def test_a_story_with_no_surface_of_a_page_gets_the_path_of_the_list() -> None:
    stash = _stash()
    for surfaces in (set(), {"docs", "no-such-space"}):
        lines, counts = story_prefetch_lines(stash, surfaces)
        assert counts == {"pages_named": 0, "pages_listed": 16}
        assert len(lines) == 1
        assert "16 blast radius pages" in lines[0]
        assert f'`shared_list("{PAGES_PREFIX}")`' in lines[0] and "`blast_radius_of`" in lines[0]
        assert "svc-1@main" not in lines[0]
    # Nothing fetched: nothing said, nothing counted.
    assert story_prefetch_lines(None, {"svc-2"}) == ([], {})
    assert story_prefetch_lines({"pages": [{"state": "error", "page": "p"}]}, {"svc-2"}) == ([], {})
    # Every page is the story's: no rest to point at.
    lines, counts = story_prefetch_lines(_stash(1), {"svc-1"})
    assert counts == {"pages_named": 2, "pages_listed": 2}
    assert not any("other" in line for line in lines)


def test_a_storys_surfaces_are_its_writes_its_integration_points_and_its_impact_rows() -> None:
    design = _design()
    assert dev_pool.story_page_surfaces(design, "S-1") == {"svc-2", "svc-3", "svc-5"}
    assert dev_pool.story_page_surfaces(design, "S-2") == {"svc-7"}
    assert dev_pool.story_page_surfaces(design, "S-9") == set()


def test_without_lines_drops_every_occurrence_and_edits_nothing() -> None:
    blocks = [{"text": "a\n- drop me\nb"}, {"text": "- - drop  me\nc"}, {"other": 1}]
    out, dropped, chars = without_lines(blocks, ["drop me"])
    assert [b.get("text") for b in out] == ["a\nb", "c", None]
    assert dropped == 2 and chars == len("- drop me\n") + len("- - drop  me\n")
    assert blocks[0]["text"] == "a\n- drop me\nb"
    assert without_lines(blocks, []) == (blocks, 0, 0)
    # A block named by `skip` is passed through unchanged.
    out, dropped, _ = without_lines(blocks, ["drop me"], skip=0)
    assert out[0] is blocks[0] and dropped == 1


def test_a_childs_first_message_holds_its_own_pages_and_the_event_says_so(tmp_path: Path) -> None:
    settings = Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_AUTHORITY_MODEL": "a",
            "AA_IMPLEMENTER_MODEL": "i",
        }
    )
    ledger = new_run(settings, "r1")
    stash, design = _stash(), _design()
    whole = prefetch_lines(stash)
    bullets = "\n".join(f"- {line}" for line in whole)
    blocks = [
        {"text": "Original Task: do it"},
        {"text": f"# Hand-off\n\n- Build every story.\n{bullets}\n\n## Files\n\n- `delivery.md`"},
    ]
    kept = [dict(block) for block in blocks]
    story = design.stories[0]
    own, counts = story_prefetch_lines(stash, dev_pool.story_page_surfaces(design, story.id))
    note = dev_pool._story_note(story, design, ["R1"], prefetch=stash, own_pages=own)
    task = child_first_message(
        blocks,
        None,
        note,
        story=story.id,
        baseline=None,
        writes_under=story.writes_under,
        ledger=ledger,
        once=whole,
        withheld=whole,
        facts=counts,
    )
    text = "\n".join(block["text"] for block in task)
    # Its own surfaces' pages (it writes svc-2, calls svc-3, repairs a row of svc-5), once each.
    for space in ("svc-2", "svc-3", "svc-5"):
        for direction in ("upstream", "downstream"):
            assert text.count(f"`blast_radius/{space}@main.{direction}.md`") == 1, space
    # No other page's line, and not the sentence telling it to read them all.
    for space in ("svc-1", "svc-4", "svc-6", "svc-7", "svc-8"):
        assert f"`blast_radius/{space}@main" not in text, space
    assert whole[0] not in text and whole[-1] not in text
    assert f'`shared_list("{PAGES_PREFIX}")`' in text and "10 other" in text
    # The rest of the hand-off note stands, and the node's blocks are the ones it was handed.
    assert task[1]["text"] == "# Hand-off\n\n- Build every story.\n\n## Files\n\n- `delivery.md`"
    assert blocks == kept

    events = [e for e in read_trace(ledger) if e.get("phase") == "first_message"]
    assert len(events) == 1
    event = events[0]
    assert event["pages_named"] == 6 and event["pages_listed"] == 16
    assert event["page_lines_withheld"] == len(whole)
    assert event["page_chars_withheld"] > 1_500
    assert event["chars"] == sum(len(block["text"]) for block in task)

    # Without `own_pages` the story note carries the whole list.
    assert whole[1] in dev_pool._story_note(story, design, ["R1"], prefetch=stash)
