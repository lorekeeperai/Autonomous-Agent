"""The run's answer to "how are tasks written here" is on the design's guidance page once.

When the design's guidance record fell back to the checked-in guidelines, the design gate's
guidance page carries the answer for the stories' Developers, a child's note says the page
settles it, a child's brief says not to repeat the search when the page does, and the child's
`first_message` event records `guidance_handed`. A design whose record names organisational
sources hands nothing: page, note and event carry no answer.
"""

from pathlib import Path
from typing import Any

from autonomous_agent.config import Settings
from autonomous_agent.contracts import BlastRadius, Design, GuidanceRecord, UserStory
from autonomous_agent.grounding.guidance import (
    HANDED_HEADING,
    HANDED_QUERY,
    ROLE_GUIDANCE,
    guidance_answer,
    guidance_findings,
    guidance_section,
)
from autonomous_agent.ledger import new_run, read_trace
from autonomous_agent.nodes import dev_pool
from autonomous_agent.nodes.shared_pages import SHARED_PATHS, guidance_page, story_note
from autonomous_agent.roles.factory import build_roles

_FILE = ROLE_GUIDANCE["developer"].steering_file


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


def _fell_back() -> GuidanceRecord:
    return GuidanceRecord(
        queries=["search_docs: design document template"],
        fallback_used=True,
        fallback_file=ROLE_GUIDANCE["architect_design"].steering_file,
        summary="The store holds no template or convention page.",
    )


def _grounded() -> GuidanceRecord:
    return GuidanceRecord(
        queries=["search_docs: design document template"],
        sources=["wiki: How we write designs"],
        fallback_used=False,
        summary="The house template was followed.",
    )


def _design(record: GuidanceRecord) -> Design:
    return Design(
        markdown="# Design",
        stories=[_story("S-1"), _story("S-2")],
        guidance=record,
        blast_radius=BlastRadius.model_validate(
            {"changed": ["svc-a@main::a.B.c"], "traced": ["svc-a@main::a.B.c"], "summary": "one"}
        ),
    )


def _ledger(tmp_path: Path) -> Any:
    settings = Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_AUTHORITY_MODEL": "a",
            "AA_IMPLEMENTER_MODEL": "i",
            "AA_IMPLEMENT_CODE": "1",
        }
    )
    return settings, new_run(settings, "r1")


def test_a_record_that_fell_back_is_the_runs_answer_and_a_grounded_one_is_not() -> None:
    answer = guidance_answer(_fell_back(), page=SHARED_PATHS.design_guidance)
    assert answer is not None
    text = " ".join(answer)
    assert "make no search" in text
    assert f"`{HANDED_QUERY}`" in text and f"`{_FILE}`" in text
    assert "`fallback_used` is true" in text
    # The conventions of the code itself are read from the code.
    assert "the conventions of the code you change" in text
    assert HANDED_QUERY == f"handed: {SHARED_PATHS.design_guidance}"
    assert guidance_answer(_grounded(), page=SHARED_PATHS.design_guidance) is None
    assert guidance_answer(None, page=SHARED_PATHS.design_guidance) is None
    # The record the answer asks for is one the schema and the gate's check accept.
    record = GuidanceRecord(
        queries=[HANDED_QUERY], fallback_used=True, fallback_file=_FILE, summary="As handed."
    )
    assert guidance_findings("developer", record) == []


def test_the_designs_guidance_page_carries_the_answer_once() -> None:
    plain = guidance_page(_fell_back(), "architect")
    assert HANDED_HEADING not in plain
    answer = guidance_answer(_fell_back(), page=SHARED_PATHS.design_guidance)
    page = guidance_page(_fell_back(), "architect", answer=answer)
    assert page.startswith(plain.rstrip("\n"))
    assert page.count(HANDED_HEADING) == 1
    assert all(line in page for line in answer or ())
    # No answer, no section on the page.
    assert guidance_page(_grounded(), "architect", answer=None) == guidance_page(
        _grounded(), "architect"
    )


def test_a_handed_childs_note_says_the_page_settles_it() -> None:
    args: tuple[Any, ...] = (_story("S-1"), ["R1"], ["Plan only this story."])
    before = story_note(*args)
    handed = story_note(*args, guidance_handed=True)
    line = next(ln for ln in handed.splitlines() if SHARED_PATHS.design_guidance in ln)
    assert "this run's answer to how tasks are written here" in line
    assert "make no search of your own" in line
    assert line not in before
    assert "make no search" not in before
    # Nothing else of the note moves.
    old = next(ln for ln in before.splitlines() if SHARED_PATHS.design_guidance in ln)
    assert handed.replace(line, old) == before


def test_a_childs_brief_does_not_repeat_a_search_the_page_settled(tmp_path: Path) -> None:
    settings, ledger = _ledger(tmp_path)
    roles = build_roles(
        settings,
        lorekeeper_tools=[],
        ledger=ledger,
        require_sandbox=False,
        lorekeeper_full_scope=True,
    )
    assert roles.developer_factory is not None
    child = roles.developer_factory("S-1", ["svc-a/src"]).system_prompt or ""
    assert f"`{HANDED_HEADING}`" in child
    assert "do not run it again" in child
    # Without the section a child searches: the instruction stands, after the condition.
    assert child.index("do not run it again") < child.index("**search Lorekeeper**")
    # The whole-run Developer and the other roles are not told of a page they write or precede.
    assert HANDED_HEADING not in (roles.developer.system_prompt or "")
    for role in ("business", "architect_design", "developer"):
        assert HANDED_HEADING not in guidance_section(role)
    assert HANDED_HEADING in guidance_section("developer", child=True)


def test_the_first_message_records_whether_the_answer_was_handed(tmp_path: Path) -> None:
    _, ledger = _ledger(tmp_path)
    for record, expected in ((_fell_back(), True), (_grounded(), False)):
        design = _design(record)
        assert dev_pool.guidance_handed(design) is expected
        note = dev_pool._story_note(
            design.stories[0], design, ["R1"], guidance_handed=dev_pool.guidance_handed(design)
        )
        assert ("make no search of your own" in note) is expected
        dev_pool.child_first_message(
            [{"text": "the node's input"}],
            None,
            note,
            story="S-1",
            baseline=None,
            writes_under=["svc-s-1/src/"],
            ledger=ledger,
            facts={"guidance_handed": dev_pool.guidance_handed(design)},
        )
    events = [e for e in read_trace(ledger) if e.get("phase") == "first_message"]
    assert [e["guidance_handed"] for e in events] == [True, False]
