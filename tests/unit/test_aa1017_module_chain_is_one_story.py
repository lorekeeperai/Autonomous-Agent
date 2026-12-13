"""A dependency chain inside one module is one story.

`story_merge.merge_module_chains` reads the sketch's skeletons: stories that each depend on the
previous one, all writing under one repository or module tree, with nothing outside resting on an
inner member, become the first story of the chain. The segmented design authoring merges the
accepted sketch before any story is written out, records the merge and keeps it on the ledger.
"""

from __future__ import annotations

import dataclasses
import itertools
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.config import Settings
from autonomous_agent.contracts import BlastRadius, Design, Impact
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.segments import (
    DESIGN_SEGMENTS,
    DesignSketch,
    StoryDetails,
    StorySkeleton,
    author_in_segments,
)
from autonomous_agent.nodes.story_merge import (
    STORY_MERGE_KEY,
    STORY_MERGE_NODE,
    STORY_MERGE_PHASE,
    MergedChains,
    merge_module_chains,
    merged_sketch,
)
from tests.unit.test_segments import StubAgent, _story_details
from tests.unit.test_task_gate import GUIDANCE, _ledger

pytestmark = pytest.mark.unit

BILLING = "billing-service/src/main/java/billing/"
ORDERS = "orders-service/src/main/java/orders/"


def sk(
    ident: str,
    *,
    after: tuple[str, ...] = (),
    writes: tuple[str, ...] = (BILLING,),
    reqs: tuple[str, ...] = ("R1",),
    priority: str = "P1",
    effort: str | None = None,
) -> StorySkeleton:
    return StorySkeleton(
        id=ident,
        title=f"story {ident}",
        requirement_ids=list(reqs),
        depends_on=list(after),
        writes_under=list(writes),
        intent=f"build {ident}",
        priority=priority,
        effort=effort,
    )


def _ids(result: MergedChains) -> list[str]:
    return [s.id for s in result.skeletons]


def _by_id(result: MergedChains) -> dict[str, StorySkeleton]:
    return {s.id: s for s in result.skeletons}


# --- which stories are a chain --------------------------------------------------------------------


def test_a_chain_in_one_tree_becomes_its_first_story() -> None:
    result = merge_module_chains(
        [sk("S-1"), sk("S-2", after=("S-1",)), sk("S-3", after=("S-2",))], 3
    )
    assert _ids(result) == ["S-1"]
    assert result.merged == [["S-1", "S-2", "S-3"]]
    assert result.renamed == {"S-2": "S-1", "S-3": "S-1"}


def test_the_chain_is_found_whatever_the_order_of_the_sketch() -> None:
    result = merge_module_chains(
        [sk("S-3", after=("S-2",)), sk("S-1"), sk("S-2", after=("S-1",))], 3
    )
    assert result.merged == [["S-1", "S-2", "S-3"]]
    assert _ids(result) == ["S-1"], "the survivor is the chain's first story, at its own place"


def test_a_dependency_stated_twice_along_the_chain_is_still_the_chain() -> None:
    result = merge_module_chains(
        [sk("S-1"), sk("S-2", after=("S-1",)), sk("S-3", after=("S-1", "S-2"))], 3
    )
    assert result.merged == [["S-1", "S-2", "S-3"]]
    assert _by_id(result)["S-1"].depends_on == []


def test_stories_in_two_trees_are_not_a_chain() -> None:
    stories = [sk("S-1"), sk("S-2", after=("S-1",), writes=(ORDERS,))]
    result = merge_module_chains(stories, 3)
    assert result.merged == [] and result.skeletons == stories


def test_a_story_writing_two_trees_is_never_merged() -> None:
    stories = [sk("S-1"), sk("S-2", after=("S-1",), writes=(BILLING, ORDERS))]
    assert merge_module_chains(stories, 3).merged == []


def test_a_story_that_states_no_path_is_never_merged() -> None:
    stories = [sk("S-1", writes=()), sk("S-2", after=("S-1",), writes=())]
    assert merge_module_chains(stories, 3).merged == []


def test_the_tree_is_the_one_the_developer_pool_reads() -> None:
    """A clone of the estate is one tree per repository under the scratch directory."""
    one = [
        sk("S-1", writes=("scratch/billing-service/src/a/",)),
        sk("S-2", after=("S-1",), writes=("scratch/billing-service/test/",)),
    ]
    assert merge_module_chains(one, 3).merged == [["S-1", "S-2"]]
    two = [
        sk("S-1", writes=("scratch/billing-service/src/",)),
        sk("S-2", after=("S-1",), writes=("scratch/orders-service/src/",)),
    ]
    assert merge_module_chains(two, 3).merged == []


def test_an_outside_story_resting_on_an_inner_member_stops_the_chain_there() -> None:
    stories = [
        sk("S-1"),
        sk("S-2", after=("S-1",)),
        sk("S-3", after=("S-2",)),
        sk("S-9", after=("S-2",), writes=(ORDERS,)),
    ]
    result = merge_module_chains(stories, 3)
    assert result.merged == [["S-1", "S-2"]], "S-2 may only be the last: S-9 waits on it"
    assert _ids(result) == ["S-1", "S-3", "S-9"]
    assert _by_id(result)["S-3"].depends_on == ["S-1"]
    assert _by_id(result)["S-9"].depends_on == ["S-1"]


def test_an_outside_story_may_rest_on_the_chains_last() -> None:
    stories = [
        sk("S-1"),
        sk("S-2", after=("S-1",)),
        sk("S-9", after=("S-2",), writes=(ORDERS,)),
    ]
    result = merge_module_chains(stories, 3)
    assert result.merged == [["S-1", "S-2"]]
    assert _by_id(result)["S-9"].depends_on == ["S-1"]


def test_stories_that_can_run_at_the_same_time_are_never_merged() -> None:
    """Two stories of one tree resting on the same story are siblings, not a chain."""
    stories = [sk("S-1"), sk("S-2", after=("S-1",)), sk("S-3", after=("S-1",))]
    result = merge_module_chains(stories, 3)
    assert result.merged == [] and result.skeletons == stories
    independent = [sk("S-1"), sk("S-2")]
    assert merge_module_chains(independent, 3).merged == []


def test_at_most_limit_stories_are_merged_into_one() -> None:
    chain = [sk("S-1")] + [sk(f"S-{n}", after=(f"S-{n - 1}",)) for n in range(2, 6)]
    result = merge_module_chains(chain, 3)
    assert result.merged == [["S-1", "S-2", "S-3"], ["S-4", "S-5"]]
    assert _ids(result) == ["S-1", "S-4"]
    assert _by_id(result)["S-4"].depends_on == ["S-1"]
    assert all(len(ids) <= 3 for ids in result.merged)


@pytest.mark.parametrize("limit", [0, 1, -2])
def test_a_limit_below_two_merges_nothing(limit: int) -> None:
    stories = [sk("S-1"), sk("S-2", after=("S-1",))]
    result = merge_module_chains(stories, limit)
    assert result.merged == [] and result.renamed == {} and result.skeletons == stories


# --- what the merged story carries ----------------------------------------------------------------


def test_the_merged_story_carries_every_members_fields() -> None:
    stories = [
        sk("S-0", writes=(ORDERS,)),
        sk("S-1", reqs=("R1", "R2"), writes=(BILLING + "api/",), priority="P2", effort="~30m"),
        sk(
            "S-2",
            after=("S-1", "S-0"),
            reqs=("R2", "R3"),
            writes=(BILLING + "api/", BILLING + "store/"),
            priority="P0",
            effort="~1h",
        ),
        sk("S-3", after=("S-2", "S-7"), reqs=("R4",), priority="P3", effort="~45m"),
    ]
    merged = _by_id(merge_module_chains(stories, 3))["S-1"]
    assert merged.title == "story S-1"
    assert merged.requirement_ids == ["R1", "R2", "R3", "R4"], "union, order kept, no duplicate"
    assert merged.writes_under == [BILLING + "api/", BILLING + "store/", BILLING]
    assert merged.depends_on == ["S-0", "S-7"], "the chain's outside dependencies only"
    assert merged.priority == "P0", "the highest of the chain"
    assert merged.effort == "~135m", "summed"
    for member in ("S-1", "S-2", "S-3"):
        assert f"build {member}" in merged.intent
    assert merged.intent.index("build S-1") < merged.intent.index("build S-3")


def test_effort_sums_to_hours_when_whole_and_is_absent_when_no_member_states_one() -> None:
    hours = [sk("S-1", effort="~90m"), sk("S-2", after=("S-1",), effort="~1.5h")]
    assert _by_id(merge_module_chains(hours, 3))["S-1"].effort == "~3h"
    part = [sk("S-1"), sk("S-2", after=("S-1",), effort="~20m")]
    assert _by_id(merge_module_chains(part, 3))["S-1"].effort == "~20m"
    none = [sk("S-1"), sk("S-2", after=("S-1",))]
    assert _by_id(merge_module_chains(none, 3))["S-1"].effort is None


def test_the_input_is_not_changed() -> None:
    stories = [sk("S-1"), sk("S-2", after=("S-1",))]
    before = [s.model_dump() for s in stories]
    merge_module_chains(stories, 3)
    assert [s.model_dump() for s in stories] == before


# --- nothing is lost ------------------------------------------------------------------------------


def _reaches(stories: list[StorySkeleton]) -> set[tuple[str, str]]:
    """Every (story, story it must be built after) pair, transitively."""
    after = {s.id: set(s.depends_on) for s in stories}
    pairs: set[tuple[str, str]] = set()
    for start, direct in after.items():
        seen: set[str] = set()
        todo = list(direct)
        while todo:
            dep = todo.pop()
            if dep in seen:
                continue
            seen.add(dep)
            todo.extend(after.get(dep, ()))
        pairs.update((start, dep) for dep in seen)
    return pairs


def _designs() -> list[list[StorySkeleton]]:
    """Every dependency shape over four stories in two trees, earlier stories only."""
    out: list[list[StorySkeleton]] = []
    edges = [(a, b) for b in range(4) for a in range(b)]
    for mask in range(2 ** len(edges)):
        chosen = [edge for bit, edge in enumerate(edges) if mask >> bit & 1]
        for trees in itertools.product((BILLING, ORDERS), repeat=2):
            layout = (BILLING, BILLING, *trees)
            out.append(
                [
                    sk(
                        f"S-{n}",
                        after=tuple(f"S-{a}" for a, b in chosen if b == n),
                        writes=(f"{layout[n]}part{n}/",),
                        reqs=(f"R{n}", "R9"),
                    )
                    for n in range(4)
                ]
            )
    return out


def test_no_requirement_write_path_or_dependency_is_lost() -> None:
    merged_any = 0
    for stories in _designs():
        for limit in (2, 3, 4):
            result = merge_module_chains(stories, limit)
            merged_any += bool(result.merged)
            name = {s.id: result.renamed.get(s.id, s.id) for s in stories}
            after = result.skeletons
            ids = [s.id for s in after]
            assert len(ids) == len(set(ids))
            assert {s.id for s in stories} == set(ids) | set(result.renamed)
            assert {r for s in stories for r in s.requirement_ids} == {
                r for s in after for r in s.requirement_ids
            }
            for story in stories:
                survivor = next(s for s in after if s.id == name[story.id])
                assert set(story.requirement_ids) <= set(survivor.requirement_ids)
                assert set(story.writes_under) <= set(survivor.writes_under)
            # Every ordering the sketch stated still holds, and no story waits on itself.
            now = _reaches(after)
            for story, dep in _reaches(stories):
                assert name[story] == name[dep] or (name[story], name[dep]) in now
            assert all(a != b for a, b in now), "a merge never makes a cycle"
            assert not any(s.id in s.depends_on for s in after)
            assert not any(set(s.depends_on) & set(result.renamed) for s in after)
            assert all(2 <= len(chain) <= limit for chain in result.merged)
    assert merged_any, "the sweep holds designs with a chain"


# --- every id the sketch names --------------------------------------------------------------------


def _impact(repaired_by: str) -> Impact:
    return Impact(
        component=f"billing-service@main::billing.Ledger{repaired_by[-1]}.get#1:aaaa",
        service="billing-service",
        effect="the caller reads a field the change drops",
        repaired_by=repaired_by,
    )


def _sketch(*stories: StorySkeleton, repaired_by: tuple[str, ...] = ()) -> DesignSketch:
    return DesignSketch(
        markdown="## Overview\n\nOne service.\n",
        stories=list(stories),
        guidance=GUIDANCE,
        blast_radius=BlastRadius(
            impacts=[_impact(ident) for ident in repaired_by],
            summary="one caller of each changed route breaks",
        ),
    )


CHAIN = (
    sk("S-1"),
    sk("S-2", after=("S-1",)),
    sk("S-3", after=("S-2",)),
    sk("S-4", after=("S-3",), writes=(ORDERS,)),
)


def test_every_story_id_the_sketch_names_is_the_surviving_one() -> None:
    sketch = _sketch(*CHAIN, repaired_by=("S-2", "S-3", "S-4"))
    merged, result = merged_sketch(sketch, 3)
    assert [s.id for s in merged.stories] == ["S-1", "S-4"]
    assert merged.stories[1].depends_on == ["S-1"]
    assert [i.repaired_by for i in merged.blast_radius.impacts] == ["S-1", "S-1", "S-4"]
    assert result.merged == [["S-1", "S-2", "S-3"]]
    # The merged sketch is a sketch the contract accepts, and the rest of it is untouched.
    DesignSketch.model_validate(merged.model_dump())
    assert merged.markdown == sketch.markdown and merged.guidance == sketch.guidance
    assert merged.scope_decisions == sketch.scope_decisions


def test_the_story_ids_of_a_sketch_live_in_the_fields_the_merge_rewrites() -> None:
    """A field of the sketch that names a story id and is not rewritten would dangle: the ids of a
    merged chain appear nowhere in the merged sketch but in the joined intent's own text."""
    sketch = _sketch(*CHAIN, repaired_by=("S-2", "S-3"))
    merged, _ = merged_sketch(sketch, 3)
    dump = merged.model_dump(mode="json")
    for story in dump["stories"]:
        del story["intent"], story["title"]
    text = repr(dump)
    assert "S-2" not in text and "S-3" not in text
    # The fields of the sketch are the ones this test knows: a new one is looked at here.
    assert set(DesignSketch.model_fields) == {
        "markdown",
        "stories",
        "guidance",
        "blast_radius",
        "scope_decisions",
    }
    assert set(StorySkeleton.model_fields) == {
        "id",
        "title",
        "requirement_ids",
        "depends_on",
        "writes_under",
        "intent",
        "priority",
        "effort",
    }


def test_a_sketch_without_a_chain_is_returned_as_it_is() -> None:
    sketch = _sketch(sk("S-1"), sk("S-2", writes=(ORDERS,)))
    merged, result = merged_sketch(sketch, 3)
    assert merged is sketch and result.merged == []


# --- the design authoring -------------------------------------------------------------------------


def _settings(limit: int) -> Settings:
    base = Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_CONFIG": "/no-such/project.toml"})
    return dataclasses.replace(base, merge_module_chain_max=limit)


def _merge_events(ledger: Any) -> list[dict[str, Any]]:
    return [e for e in read_trace(ledger) if e.get("phase") == STORY_MERGE_PHASE]


async def test_the_accepted_sketch_is_merged_before_the_details_are_written(
    tmp_path: Path,
) -> None:
    # Four stories deep is over the shape threshold: the sketch is asked for once more, the
    # Architect keeps its chain, and the merge works on the sketch that round accepted.
    sketch = _sketch(*CHAIN, repaired_by=("S-3",))
    agent = StubAgent([sketch, sketch, _story_details("S-1", "S-4")])
    led, _ = _ledger(tmp_path)
    design = await author_in_segments(
        agent, DESIGN_SEGMENTS, "the brief", size=4, ledger=led, settings=_settings(3)
    )
    assert isinstance(design, Design)
    assert [s.id for s in design.stories] == ["S-1", "S-4"]
    assert [i.repaired_by for i in design.blast_radius.impacts] == ["S-1"]
    details = [c for c in agent.calls if c.output_model is StoryDetails]
    assert len(details) == 1, "one detail call: the merged story is written once"
    prompt = str(details[0].prompt)
    assert "build S-2" in prompt and "build S-3" in prompt, "the joined intent reaches the call"
    assert '"S-2"' not in prompt and '"S-3"' not in prompt, "no skeleton of a merged story"

    events = _merge_events(led)
    assert len(events) == 1
    assert events[0]["node"] == STORY_MERGE_NODE == "design"
    assert events[0]["merged"] == [["S-1", "S-2", "S-3"]]
    assert events[0]["kept"] == "S-1"
    assert led[STORY_MERGE_KEY] == [{"merged": ["S-1", "S-2", "S-3"], "kept": "S-1"}]


async def test_the_setting_at_zero_leaves_the_sketch_alone(tmp_path: Path) -> None:
    sketch = _sketch(*CHAIN)
    agent = StubAgent([sketch, sketch, _story_details("S-1", "S-2", "S-3", "S-4")])
    led, _ = _ledger(tmp_path)
    design = await author_in_segments(
        agent, DESIGN_SEGMENTS, "the brief", size=4, ledger=led, settings=_settings(0)
    )
    assert [s.id for s in design.stories] == ["S-1", "S-2", "S-3", "S-4"]
    assert _merge_events(led) == [] and STORY_MERGE_KEY not in led


async def test_a_sketch_without_a_chain_records_nothing(tmp_path: Path) -> None:
    agent = StubAgent(
        [_sketch(sk("S-1"), sk("S-2", writes=(ORDERS,))), _story_details("S-1", "S-2")]
    )
    led, _ = _ledger(tmp_path)
    design = await author_in_segments(
        agent, DESIGN_SEGMENTS, "the brief", size=4, ledger=led, settings=_settings(3)
    )
    assert [s.id for s in design.stories] == ["S-1", "S-2"]
    assert _merge_events(led) == [] and STORY_MERGE_KEY not in led


def test_the_default_merges_three() -> None:
    assert Settings(lorekeeper_python=Path("/x")).merge_module_chain_max == 3
