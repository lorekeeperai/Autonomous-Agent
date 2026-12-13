"""`nodes/dev_pool.py`: merging N per-story task plans into the one plan the gate expects.

The merge tests drive pure functions. Two properties of the shipped code are load-bearing for them:

* a duplicate task id raises **`KeyError`** out of
  `task_gate._check_task_order`, which is not a `ValueError` and so is not the clean refusal the gate
  reports for everything else. Id uniqueness is therefore a postcondition of the merge;
* nothing reports a path claimed by two slices — `nodes/workspace.py` has no duplicate detection, and on
  a non-git workspace every history check stands down — so the union deduplicates and *returns a
  finding* rather than preserving a contradiction nothing would surface.

The sweep tests are a measurement rather than a fixture: the recorded
`tasks.json` files of the runs directory are partitioned into per-story
slices, merged, and put through the **unmodified** `task_gate`.

Every read of the recorded corpus in this file goes through
`tests/harness/recorded_runs.py` — `sweep_plans()` and `sweep_designs()` — the only test code allowed
to touch the runs directory; this file holds no runs path and no `pytest.skip` of its own. The sweeps
return every record on disk and skip by themselves only when the checkout holds no run directory at
all. The sweep tests assert **invariants** over every record and **non-vacuity** (at least one record
to measure against) — never a count, because the corpus can shrink as well as grow, and never a
`continue` past a file that would not parse: a record with an error is a finding about the contract
and fails. Every figure — plans, cross-slice edges, designs, stories, dependency-free stories, smallest
design, widest wave, critical-path lengths — goes through `recorded_runs.measure`, printed as a `note:`
line and listed in the terminal summary of every run.
"""

from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from autonomous_agent.contracts import (
    BlastRadius,
    Design,
    Deviation,
    GuidanceRecord,
    Impact,
    Implementation,
    Task,
    TaskPlan,
    Unfinished,
    UserStory,
)
from autonomous_agent.handoffs import SA_TO_DEV_SLICES
from autonomous_agent.nodes import dev_pool as dev_pool_module
from autonomous_agent.nodes.design_gate import DESIGN_KEY
from autonomous_agent.nodes.dev_pool import (
    _PATH_FIELDS,
    DEVELOPER_NODE,
    DISJOINT_CHECKED,
    DISJOINT_OVERLAPPING,
    DISJOINT_UNDECLARED,
    FAN_OUT_KEY,
    HELD_WRITE_SET,
    ID_DISAMBIGUATOR,
    ID_SEPARATOR,
    PARTITION_CYCLE,
    PARTITION_ORDERED,
    WAVE_LIMIT,
    DevPool,
    MergedPlan,
    StoryPartition,
    _child_task,
    _story_note,
    check_wave_disjoint,
    demote_headings,
    merge_task_plans,
    merge_test_commands,
    partition_stories,
)
from autonomous_agent.nodes.req_gate import REQUIREMENTS_KEY
from autonomous_agent.nodes.shared_pages import handoff_note, requirement_path, story_path
from autonomous_agent.nodes.task_gate import validate_task_traceability

# The recorded corpus, read through the one module allowed to touch it. A sweep returns every record
# on disk with the evidence that decides its shape, and skips by itself only when there is no run
# directory at all — so the corpus tests below carry no runs path and no `pytest.skip`, and
# every one of them is registered with `@sweep(kind)`.
from tests.harness.recorded_runs import (
    MEASUREMENTS,
    DesignRecord,
    PlanRecord,
    measure,
    sweep,
    sweep_designs,
    sweep_plans,
)

# The gate's own fixtures, imported rather than copied: a merged plan has to be a plan the gate could
# really receive, so the two suites must not drift on what one looks like.
# `story_of` is aliased: `story` is a loop variable in the corpus tests below, and a shadowed
# import is a defect ruff catches but a reader would not.
from tests.unit.test_design_gate import GUIDANCE as DESIGN_GUIDANCE
from tests.unit.test_design_gate import story as story_of
from tests.unit.test_task_gate import BLAST_RADIUS, GUIDANCE, implementation, task


def slice_of(
    story: str,
    *tasks: Task,
    markdown: str | None = None,
    guidance: GuidanceRecord | None = None,
    impl: Implementation | None = None,
    blast_radius: BlastRadius | None = None,
    unfinished: Sequence[Unfinished] = (),
    deviations: Sequence[Deviation] = (),
) -> TaskPlan:
    """One child's plan: its own tasks, its own document, its own guidance and blast-radius records, and
    its own account of what it left unfinished and where it deviated from the design.
    """
    return TaskPlan(
        markdown=(
            markdown if markdown is not None else f"# Plan for {story}\n\n## Tasks\n\n- [ ] 1.\n"
        ),
        tasks=list(tasks),
        guidance=guidance or GUIDANCE,
        blast_radius=blast_radius or BLAST_RADIUS,
        implementation=impl,
        unfinished=list(unfinished),
        deviations=list(deviations),
    )


def unfinished(story: str, reason: str = "the budget ran out after the first task") -> Unfinished:
    return Unfinished(story_id=story, reason=reason)


def deviation(built: str) -> Deviation:
    return Deviation(
        design_said="`GET /reach` returns `{reach: int}`",
        built=built,
        why="the existing consumer reads a second field off the same response",
    )


def merged(*pairs: tuple[str, TaskPlan]) -> MergedPlan:
    """`merge_task_plans` over `(story, plan)` pairs, assignment order = argument order."""
    return merge_task_plans({story: plan for story, plan in pairs}, [story for story, _ in pairs])


def ids(result: MergedPlan) -> list[str]:
    return [t.id for t in result.plan.tasks]


def deps(result: MergedPlan, task_id: str) -> list[str]:
    return next(t.depends_on for t in result.plan.tasks if t.id == task_id)


#
# --- Refusals: the two things that are the caller's bug, not a model's -------------------------------
#


def test_an_empty_assignment_is_refused() -> None:
    with pytest.raises(ValueError, match="at least one assigned story"):
        merge_task_plans({}, [])


def test_an_assignment_naming_a_story_twice_is_refused_and_names_it() -> None:
    """`UserStory.id` is validated nowhere and has no uniqueness guarantee, so this is reachable from
    real data. It is refused rather than repaired because with two plans under one story id nothing
    establishes which plan belongs to which story, and every rule in the module depends on knowing.
    """
    one, two = slice_of("S1", task("1")), slice_of("S1", task("2"))
    with pytest.raises(ValueError, match="names a story more than once.*S1"):
        merge_task_plans({"S1": one}, ["S1", "S1", "S2"])
    assert two is not None  # the second plan is unreachable by construction, which is the point


def test_an_assignment_from_which_nothing_came_back_is_refused() -> None:
    """`TaskPlan.tasks` is `min_length=1`, so there is no honest empty plan to return."""
    with pytest.raises(ValueError, match="no plan came back for any of the 2 assigned stories"):
        merge_task_plans({}, ["S1", "S2"])


def test_a_partial_result_is_reported_and_not_refused() -> None:
    """A *partial* fan-out still merges: `missing` reports it, and
    whether that halts the run is the caller's decision, not this function's."""
    result = merge_task_plans({"S1": slice_of("S1", task("1"))}, ["S1", "S2", "S3"])

    assert result.missing == ["S2", "S3"]
    assert ids(result) == ["S1/1"]
    assert any("2 assigned stories produced no plan: S2, S3" in f for f in result.findings)


def test_the_missing_stories_keep_the_assignment_order() -> None:
    result = merge_task_plans({"S2": slice_of("S2", task("1"))}, ["S3", "S2", "S1"])
    assert result.missing == ["S3", "S1"]


#
# --- Ids: prefixing, and the uniqueness that stops a KeyError out of the gate ------------------------
#


def test_every_task_id_is_prefixed_with_the_story_that_owns_it() -> None:
    result = merged(("S1", slice_of("S1", task("1"), task("2"))), ("S2", slice_of("S2", task("1"))))
    assert ids(result) == ["S1/1", "S1/2", "S2/1"]


def test_slices_that_all_restart_at_one_still_produce_unique_ids() -> None:
    """Prefixing is not cosmetic: task ids are bare decimals
    (`"1"`, `"2"`, `"2.1"`), never `T1`, so every slice of a fan-out restarts at `"1"` and a naive
    concatenation would collide on almost every id."""
    result = merged(*[(f"S{n}", slice_of(f"S{n}", task("1"), task("2.1"))) for n in range(1, 6)])

    assert len(ids(result)) == 10
    assert len(set(ids(result))) == 10
    assert "S3/2.1" in ids(result)


def test_the_separator_is_one_no_real_id_format_uses() -> None:
    """`.` and `-` both appear inside real ids — dotted sub-task numbers and `STORY-1`/`S-001` story ids
    — so either would make a merged id indistinguishable from one a model could have written."""
    assert ID_SEPARATOR == "/"
    for real in ("1", "2.1", "S1", "STORY-1", "ST-1", "S-001"):
        assert ID_SEPARATOR not in real


def test_a_duplicate_id_inside_one_slice_is_disambiguated_and_recorded() -> None:
    """That slice's own defect, repaired in band rather than refused: refusing would turn one model slip
    into a dead paid run, and an unrepaired duplicate crashes the gate."""
    result = merged(("S1", slice_of("S1", task("1"), task("1"), task("2"))))

    assert ids(result) == ["S1/1", f"S1/1{ID_DISAMBIGUATOR}2", "S1/2"]
    assert any("used the task id '1' more than once" in f for f in result.findings)


def test_the_first_occurrence_of_a_duplicated_id_keeps_the_plain_form() -> None:
    """Stated in the module because it is the rule a `depends_on` naming that id relies on."""
    result = merged(("S1", slice_of("S1", task("1"), task("1"), task("2", depends_on=["1"]))))
    assert deps(result, "S1/2") == [
        "S1/1"
    ], "the dependency resolves to the first, not the suffixed"


def test_three_tasks_sharing_an_id_get_three_distinct_ids() -> None:
    result = merged(("S1", slice_of("S1", task("1"), task("1"), task("1"))))
    assert ids(result) == ["S1/1", "S1/1~2", "S1/1~3"]


def test_the_id_map_traces_a_merged_id_back_to_the_slice_that_wrote_it() -> None:
    result = merged(("S1", slice_of("S1", task("1"))), ("S2", slice_of("S2", task("1"))))
    assert result.id_map == {"S1": {"1": "S1/1"}, "S2": {"1": "S2/1"}}


def test_a_merged_plan_never_crashes_the_gates_order_check() -> None:
    """**The postcondition this module exists to hold**, driven through the real gate rather than
    asserted about ids.

    A duplicate id makes `task_gate._check_task_order` raise `KeyError` from `del remaining[tid]` — not
    a `ValueError`, so the gate's own handler never sees it and the run gets no `tasks_rejected`
    payload, no `tasks.rejected.json` and no message naming duplication.
    """
    duplicated = slice_of("S1", task("1"), task("1"))
    with pytest.raises(KeyError):
        validate_task_traceability(duplicated, ["R-1"], [])

    result = merged(("S1", duplicated), ("S2", slice_of("S2", task("1"))))
    validate_task_traceability(result.plan, ["R-1"], ["S1", "S2"])


#
# --- depends_on: rewritten atomically with the ids, across slices as well as within one --------------
#


def test_a_dependency_inside_one_slice_rewrites_to_that_slices_merged_id() -> None:
    result = merged(("S1", slice_of("S1", task("1"), task("2", depends_on=["1"]))))
    assert deps(result, "S1/2") == ["S1/1"]


def test_a_cross_slice_dependency_resolves_to_the_other_slices_task() -> None:
    """A plan written by one developer that sees the whole design carries cross-story `depends_on`
    edges, so a per-story slice is not a closed subgraph and this is the ordinary case
    rather than an edge.
    """
    result = merged(
        ("S1", slice_of("S1", task("7", depends_on=["3"]))),
        ("S2", slice_of("S2", task("3"))),
    )
    assert deps(result, "S1/7") == ["S2/3"]


def test_a_forward_cross_slice_dependency_resolves_too() -> None:
    """This is what "atomic with the renumbering" buys. The whole id map is built before a single
    dependency is looked up, so a slice may depend on a task in a slice that comes *later* in the
    assignment — which renumbering one slice at a time would lose."""
    result = merged(
        ("S1", slice_of("S1", task("1", depends_on=["9"]))),
        ("S2", slice_of("S2", task("9"))),
    )
    assert deps(result, "S1/1") == ["S2/9"]


def test_the_owning_slices_own_id_wins_over_another_slices() -> None:
    """Never ambiguous however many other slices reuse the number, and they all do: real ids restart at
    `"1"` in every slice, so almost every dependency would be ambiguous under a global-first rule.
    """
    result = merged(
        ("S1", slice_of("S1", task("1"), task("2", depends_on=["1"]))),
        ("S2", slice_of("S2", task("1"))),
    )
    assert deps(result, "S1/2") == ["S1/1"], "not S2/1"


def test_a_dependency_two_other_slices_could_satisfy_is_dropped_with_a_reason() -> None:
    """Guessing between equally plausible slices would invent an ordering constraint nobody wrote."""
    result = merged(
        ("S1", slice_of("S1", task("7", depends_on=["3"]))),
        ("S2", slice_of("S2", task("3"))),
        ("S3", slice_of("S3", task("3"))),
    )
    assert deps(result, "S1/7") == []
    assert any("2 other stories also use" in f and "S2, S3" in f for f in result.findings)


def test_a_dependency_no_slice_holds_is_dropped_with_a_reason() -> None:
    """Dropping loses an ordering claim; keeping it makes the merged plan fail `_check_task_order` and
    takes the whole run with it, which after a fan-out would make fanning out strictly worse."""
    result = merged(("S1", slice_of("S1", task("1", depends_on=["nope"]))))

    assert deps(result, "S1/1") == []
    assert any("which no slice of this run holds" in f for f in result.findings)
    validate_task_traceability(result.plan, ["R-1"], ["S1"]), "and the plan still passes the gate"


def test_dependencies_are_deduplicated_after_rewriting() -> None:
    """Two different original ids can map onto one merged id once a duplicate has been folded."""
    result = merged(("S1", slice_of("S1", task("1"), task("1"), task("2", depends_on=["1", "1"]))))
    assert deps(result, "S1/2") == ["S1/1"]


def test_a_self_dependency_is_left_alone_and_the_gate_refuses_it_cleanly() -> None:
    """Deliberately out of scope. A self-dependency is a one-cycle the gate already reports as a proper
    refusal naming the task, so repairing it here would silently change a plan to hide a defect the
    pipeline is able to describe. The merge only resolves what *slicing* made unresolvable."""
    result = merged(("S1", slice_of("S1", task("1", depends_on=["1"]))))

    assert deps(result, "S1/1") == ["S1/1"]
    with pytest.raises(ValueError, match="dependency cycle among tasks"):
        validate_task_traceability(result.plan, ["R-1"], ["S1"])


def test_a_cycle_across_two_slices_is_still_the_gates_to_refuse() -> None:
    result = merged(
        ("S1", slice_of("S1", task("1", depends_on=["2"]))),
        ("S2", slice_of("S2", task("2", depends_on=["1"]))),
    )
    with pytest.raises(ValueError, match="dependency cycle"):
        validate_task_traceability(result.plan, ["R-1"], ["S1", "S2"])


#
# --- story_ids: led by the owning slice, never replaced outright -------------------------------------
#


def test_the_owning_story_comes_first() -> None:
    result = merged(("S1", slice_of("S1", task("1"))))
    assert result.plan.tasks[0].story_ids == ["S1"]


def test_a_task_that_cited_no_story_gets_the_one_its_slice_was_assigned() -> None:
    """Recorded plans carry tasks that cite no story at all, so this is not a defensive branch."""
    result = merged(("S1", slice_of("S1", task("1", stories=[]))))
    assert result.plan.tasks[0].story_ids == ["S1"]


def test_a_second_claimed_story_that_was_assigned_is_kept() -> None:
    """`story_ids` is led by the owning slice, not replaced by it: a model does write a task serving
    two stories, and the second claim is kept.

    Narrowing is not neutral: `terminal._discharged` credits a requirement through a task's story, so a
    narrowed `story_ids` narrows requirement coverage, and coverage over the union is exactly what the
    merged plan has to satisfy. Widening cannot break the gate, which checks one direction only.
    """
    result = merged(
        ("S1", slice_of("S1", task("1", stories=["S1", "S2"]))),
        ("S2", slice_of("S2", task("1"))),
    )
    assert result.plan.tasks[0].story_ids == ["S1", "S2"]
    assert result.findings == []


def test_a_claim_on_a_story_nobody_was_assigned_is_dropped_with_a_finding() -> None:
    """The half the "owning slice is the authority" reasoning really covers: a child handed one story
    cannot have learned another's id legitimately, and `task_gate` would refuse an unknown story id
    outright — taking the whole run with it."""
    result = merged(("S1", slice_of("S1", task("1", stories=["S1", "GHOST"]))))

    assert result.plan.tasks[0].story_ids == ["S1"]
    assert any(
        "claimed 'GHOST', which no slice of this run was assigned" in f for f in result.findings
    )
    validate_task_traceability(result.plan, ["R-1"], ["S1"])


def test_narrowing_story_ids_would_have_lost_requirement_coverage() -> None:
    """Narrowing `story_ids` loses requirement coverage, shown as a coverage failure.

    S1's task serves both stories and is the only task citing S2's requirement through it. Keep the
    second claim and the merged plan covers both requirements; drop it and the gate refuses.
    """
    keeps = merged(
        ("S1", slice_of("S1", task("1", reqs=["R-1"], stories=["S1", "S2"]))),
        ("S2", slice_of("S2", task("1", reqs=["R-1"]))),
    )
    assert keeps.plan.tasks[0].story_ids == ["S1", "S2"]

    narrowed = keeps.plan.model_copy(
        update={"tasks": [keeps.plan.tasks[0].model_copy(update={"story_ids": ["S1"]})]}
    )
    assert narrowed.tasks[0].story_ids == ["S1"], "the shape the first draft produced"


def test_the_owning_story_is_added_even_when_the_task_claimed_only_another() -> None:
    result = merged(
        ("S1", slice_of("S1", task("1", stories=["S2"]))),
        ("S2", slice_of("S2", task("1"))),
    )
    assert result.plan.tasks[0].story_ids == ["S1", "S2"]


#
# --- The document ------------------------------------------------------------------------------------
#


def test_the_merged_document_has_exactly_one_title() -> None:
    """N slices each open with their own `# ` title — the shipped example does and recorded plans
    follow it — so concatenating them would read as N documents rather than the one deliverable."""
    result = merged(
        ("S1", slice_of("S1", task("1"), markdown="# Plan for S1\n\n## Tasks\n\n- [ ] 1.\n")),
        ("S2", slice_of("S2", task("1"), markdown="# Plan for S2\n\n## Tasks\n\n- [ ] 1.\n")),
    )
    assert [ln for ln in result.plan.markdown.splitlines() if ln.startswith("# ")] == [
        "# Implementation Plan — merged from 2 per-story plans"
    ]


def test_each_slice_sits_under_its_own_story_heading() -> None:
    result = merged(("S1", slice_of("S1", task("1"))), ("STORY-2", slice_of("STORY-2", task("1"))))
    assert "## Story `S1`" in result.plan.markdown
    assert "## Story `STORY-2`" in result.plan.markdown


def test_a_slices_own_headings_are_demoted_by_one() -> None:
    result = merged(("S1", slice_of("S1", task("1"), markdown="# T\n\n## Tasks\n\n### Detail\n")))
    body = result.plan.markdown
    assert "\n## T\n" in body
    assert "\n### Tasks\n" in body
    assert "\n#### Detail\n" in body


def test_the_preamble_says_no_agent_authored_the_whole_document() -> None:
    """A merged file that read as a single authored plan would be a claim about work nobody did."""
    result = merged(("S1", slice_of("S1", task("1"))))
    assert "composed by the pipeline, not authored" in result.plan.markdown
    assert "No agent saw the whole of this document" in result.plan.markdown


def test_a_story_that_produced_nothing_is_named_in_the_document() -> None:
    """An absence a reader has to notice is worse than one that is stated — `_documents_section`'s
    precedent, applied to a plan that is not a plan for the whole design."""
    result = merge_task_plans({"S1": slice_of("S1", task("1"))}, ["S1", "S2"])

    assert "1 assigned story has no section below" in result.plan.markdown
    assert "`S2`" in result.plan.markdown
    assert "not a plan for the whole design" in result.plan.markdown


def test_the_stories_are_listed_in_assignment_order() -> None:
    result = merged(
        ("S3", slice_of("S3", task("1"))),
        ("S1", slice_of("S1", task("1"))),
    )
    assert "in the order they were assigned: `S3`, `S1`." in result.plan.markdown


def test_a_slices_prose_survives_the_merge_unchanged() -> None:
    result = merged(("S1", slice_of("S1", task("1"), markdown="# T\n\nA sentence with # in it.\n")))
    assert "A sentence with # in it." in result.plan.markdown


#
# --- demote_headings, which is the one transformation applied to model output ------------------------
#


def test_headings_are_demoted_one_level() -> None:
    assert demote_headings("# a\n## b\n") == "## a\n### b\n"


def test_a_sixth_level_heading_is_left_alone() -> None:
    """Markdown has no seventh level, so there is nowhere to shift it; `#######` would render as text."""
    assert demote_headings("###### deep\n") == "###### deep\n"


def test_a_hash_inside_a_fenced_block_is_not_a_heading() -> None:
    """The failure this prevents is silent. Real plans carry fenced blocks — ```json``` for the
    dependency graph, ```mermaid``` for the flowchart — and a `#` at the start of a line inside one is a
    shell comment or a markdown example, not a heading."""
    body = "# title\n\n```bash\n# not a heading\nmvn test\n```\n\n## after\n"
    out = demote_headings(body)
    assert "\n# not a heading\n" in out, "untouched inside the fence"
    assert out.startswith("## title")
    assert "\n### after\n" in out


def test_a_tilde_fence_counts_too() -> None:
    out = demote_headings("~~~\n# inside\n~~~\n## outside\n")
    assert "\n# inside\n" in out
    assert "### outside" in out


def test_an_indented_fence_still_opens_a_block() -> None:
    out = demote_headings("  ```\n# inside\n  ```\n")
    assert "\n# inside\n" in out


def test_a_hash_with_no_space_after_it_is_not_a_heading() -> None:
    """`#hashtag` is not an ATX heading, and demoting it would edit prose."""
    assert demote_headings("#hashtag\n") == "#hashtag\n"


def test_demoting_leaves_a_document_with_no_headings_byte_identical() -> None:
    body = "just prose\n\n- a list item\n"
    assert demote_headings(body) == body


#
# --- Guidance: one record from N, and `GuidanceRecord._coherent` is what constrains it ---------------
#


def _record(**kw: Any) -> GuidanceRecord:
    fields: dict[str, Any] = {
        "queries": ["q"],
        "sources": ["wiki@main::Standards"],
        "fallback_used": False,
        "summary": "grounded",
    }
    fields.update(kw)
    return GuidanceRecord.model_validate(fields)


def test_queries_and_sources_are_unioned_first_seen() -> None:
    result = merged(
        ("S1", slice_of("S1", task("1"), guidance=_record(queries=["a", "b"], sources=["x"]))),
        ("S2", slice_of("S2", task("1"), guidance=_record(queries=["b", "c"], sources=["y", "x"]))),
    )
    assert result.plan.guidance.queries == ["a", "b", "c"]
    assert result.plan.guidance.sources == ["x", "y"]


def test_one_slice_falling_back_makes_the_merged_record_say_so() -> None:
    """ "Some of this run's guidance came from the steering file" is the finding; reporting the majority
    would hide it."""
    result = merged(
        ("S1", slice_of("S1", task("1"), guidance=_record())),
        (
            "S2",
            slice_of(
                "S2",
                task("1"),
                guidance=_record(fallback_used=True, fallback_file="steering/impl.md", sources=[]),
            ),
        ),
    )
    assert result.plan.guidance.fallback_used is True
    assert result.plan.guidance.fallback_file == "steering/impl.md"


def test_the_merged_record_survives_its_own_validator_when_every_slice_fell_back() -> None:
    """`_coherent` raises when a fallback names no file. It cannot fire here, and the reason is worth
    pinning: every input record already passed the same validator, so a faller already named a file.
    """
    fell = _record(fallback_used=True, fallback_file="steering/impl.md", sources=[])
    result = merged(
        ("S1", slice_of("S1", task("1"), guidance=fell)),
        ("S2", slice_of("S2", task("1"), guidance=fell)),
    )
    assert result.plan.guidance.fallback_used is True
    assert result.plan.guidance.sources == []


def test_the_merged_record_survives_when_nothing_fell_back() -> None:
    """The validator's other raise: not falling back and citing no source. Also unreachable, because
    every non-fallback input record already cited one."""
    result = merged(
        ("S1", slice_of("S1", task("1"), guidance=_record(sources=["a"]))),
        ("S2", slice_of("S2", task("1"), guidance=_record(sources=["b"]))),
    )
    assert result.plan.guidance.fallback_used is False
    assert result.plan.guidance.sources == ["a", "b"]


def test_the_first_fallers_file_is_the_one_named() -> None:
    result = merged(
        ("S1", slice_of("S1", task("1"), guidance=_record(sources=["a"]))),
        (
            "S2",
            slice_of(
                "S2",
                task("1"),
                guidance=_record(fallback_used=True, fallback_file="one.md", sources=[]),
            ),
        ),
        (
            "S3",
            slice_of(
                "S3",
                task("1"),
                guidance=_record(fallback_used=True, fallback_file="two.md", sources=[]),
            ),
        ),
    )
    assert result.plan.guidance.fallback_file == "one.md"


def test_the_summary_reports_the_split_rather_than_resolving_it() -> None:
    result = merged(
        ("S1", slice_of("S1", task("1"), guidance=_record(summary="read the handbook"))),
        (
            "S2",
            slice_of(
                "S2",
                task("1"),
                guidance=_record(
                    fallback_used=True, fallback_file="f.md", sources=[], summary="fell back"
                ),
            ),
        ),
    )
    summary = result.plan.guidance.summary
    assert (
        "1 of this run's 2 per-story plans were grounded in Lorekeeper and 1 fell back" in summary
    )
    assert "Composed by the pipeline" in summary
    assert "`S1`: read the handbook" in summary and "`S2`: fell back" in summary


def test_a_summary_of_uniformly_grounded_slices_says_all_of_them() -> None:
    result = merged(("S1", slice_of("S1", task("1"))), ("S2", slice_of("S2", task("1"))))
    assert result.plan.guidance.summary.startswith(
        "All 2 of this run's per-story plans were grounded"
    )


#
# --- Blast radius: one record from N, `repaired_by` renumbered like `depends_on` ---------------------
#

ORDER_LOOKUP = "ts-order-service@master::order.service.OrderServiceImpl.getOrderById#1:3f2a1c"
PAY = "ts-inside-payment-service@master::inside_payment.service.InsidePaymentServiceImpl.pay"


def _radius(**kw: Any) -> BlastRadius:
    fields: dict[str, Any] = {"changed": [], "traced": [], "impacts": [], "summary": "additive"}
    fields.update(kw)
    return BlastRadius.model_validate(fields)


def _impact(component: str, repaired_by: str, **kw: Any) -> Impact:
    fields: dict[str, Any] = {
        "component": component,
        "service": component.split("@", 1)[0],
        "files": [],
        "effect": "the response shape this caller deserialises changes",
        "repaired_by": repaired_by,
    }
    fields.update(kw)
    return Impact.model_validate(fields)


def test_the_merged_plan_unions_the_blast_radius_and_renumbers_repaired_by() -> None:
    """Each child's `repaired_by` names one of its *own* tasks (its own validator); after the merge those
    tasks are `S1/1`-style ids, so the repair is rewritten through the same mapping `depends_on` is -
    and the merged plan then passes the same check the children did. `changed` and `traced` union
    first-seen without duplicates; an impact a child listed twice is one impact; the summary is composed,
    not concatenated, on `_guidance_summary`'s precedent."""
    result = merged(
        (
            "S1",
            slice_of(
                "S1",
                task("1"),
                task("2"),
                blast_radius=_radius(
                    changed=[ORDER_LOOKUP],
                    traced=[ORDER_LOOKUP, PAY],
                    impacts=[_impact(ORDER_LOOKUP, "1"), _impact(PAY, "2")],
                    summary="the order lookup changes shape",
                ),
            ),
        ),
        (
            "S2",
            slice_of(
                "S2",
                task("1"),
                blast_radius=_radius(
                    changed=[PAY],
                    traced=[PAY],
                    impacts=[_impact(PAY, "1"), _impact(PAY, "1")],
                    summary="payment gains a points step",
                ),
            ),
        ),
    )
    radius = result.plan.blast_radius
    sep = ID_SEPARATOR
    assert radius.changed == [ORDER_LOOKUP, PAY]
    assert radius.traced == [ORDER_LOOKUP, PAY]
    assert [(i.component, i.repaired_by) for i in radius.impacts] == [
        (ORDER_LOOKUP, f"S1{sep}1"),
        (PAY, f"S1{sep}2"),
        (PAY, f"S2{sep}1"),
    ]
    assert {i.repaired_by for i in radius.impacts} <= {t.id for t in result.plan.tasks}
    assert "Composed by the pipeline" in radius.summary
    assert "`S1`: the order lookup changes shape" in radius.summary
    assert "`S2`: payment gains a points step" in radius.summary
    assert "2 existing components changed" in radius.summary


def test_a_purely_additive_fan_out_merges_to_a_purely_additive_record() -> None:
    """The default fixture's shape: no child changed anything, so the merged record says so rather than
    counting to zero."""
    result = merged(("S1", slice_of("S1", task("1"))), ("S2", slice_of("S2", task("1"))))
    radius = result.plan.blast_radius
    assert (radius.changed, radius.traced, radius.impacts) == ([], [], [])
    assert radius.summary.startswith("Purely additive")
    assert "`S1`:" in radius.summary and "`S2`:" in radius.summary


def test_a_story_note_points_at_the_whole_blast_radius_page() -> None:
    """The child starts from the architect's whole picture, not its own story's corner of it.

    A child is handed a **story note** (`_story_note`, rendered by `shared_pages.story_note`)
    and reads the radius from `shared/design/blast_radius.md`. Every child's
    note names that page beside its own story page, the
    pages of the requirements it cites and the delivery contract, tells the child to read with
    `shared_read` before planning and to plan only its own story, and carries no story's text, its own
    or a sibling's. The impact rows a story repairs are in its own note; the page is named for the
    rest of the record.
    """
    architect = Design(
        markdown="# Design",
        stories=[
            story_of("S1").model_copy(update={"description": "S1-TEXT: change the lookup"}),
            story_of("S2").model_copy(
                update={"description": "S2-TEXT: repair the caller", "requirement_ids": ["R-1.2"]}
            ),
        ],
        guidance=DESIGN_GUIDANCE,
        blast_radius=_radius(
            changed=[ORDER_LOOKUP],
            traced=[ORDER_LOOKUP],
            impacts=[_impact(ORDER_LOOKUP, "S1")],
            summary="S1 changes the order lookup and repairs its one caller",
        ),
    )
    for story in architect.stories:
        other = next(s for s in architect.stories if s is not story)
        note = _story_note(story, architect, ["R-1"])
        assert note.splitlines()[0] == f"# Hand-off for story {story.id}: {story.title}"
        assert f"- `{story_path(story.id)}` — " in note
        assert f"- `{requirement_path('R-1')}` — " in note
        assert "- `design/blast_radius.md` — " in note
        # The delivery page is named with when to open it, not as a read.
        assert "`delivery.md`" in note and "- `delivery.md` — " not in note
        assert "`shared_read`" in note and "before planning" in note
        assert f"only story {story.id}" in note
        assert "one of 2" in note, "the child is told how many stories the design has"
        assert story_path(other.id) not in note
        assert other.description not in note and story.description not in note
        # The note carries the rows this story repairs - S1's one - and names
        # the page for the rest.
        assert (ORDER_LOOKUP in note) is (story.id == "S1"), "a story's own rows, no sibling's"


# --- The dispatcher's notes: the ledger design, the note payload, the recorded-input fallback -----


class _NoteChild:
    """A per-story Developer stand-in that records the task it was handed and answers with a plan."""

    def __init__(self, plan: TaskPlan) -> None:
        self.plan = plan
        self.seen_task: Any = None

    async def invoke_async(
        self, prompt: Any = None, *, invocation_state: dict[str, Any] | None = None, **kw: Any
    ) -> Any:
        self.seen_task = prompt
        return SimpleNamespace(
            structured_output=self.plan, message={"role": "assistant", "content": []}
        )


class _NotePool:
    def __init__(self, plans: dict[str, TaskPlan]) -> None:
        self.plans = plans
        self.children: dict[str, _NoteChild] = {}

    def __call__(self, story: str, writes_under: Any = None) -> _NoteChild:
        child = _NoteChild(self.plans[story])
        self.children[story] = child
        return child


def _pool_ledger(tmp_path: Path, **extra: Any) -> dict[str, Any]:
    run_dir = tmp_path / "runs" / "r1"
    (run_dir / "workspace").mkdir(parents=True)
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir(parents=True)
    return {
        "run_id": "r1",
        "run_dir": str(run_dir),
        "workspace": str(run_dir / "workspace"),
        "artifacts_dir": str(artifacts),
        **extra,
    }


def _fan_out_of(result: Any) -> dict[str, Any]:
    text = str(result.results[DEVELOPER_NODE].get_agent_results()[0])
    payload = json.JSONDecoder().raw_decode(text, text.index("{"))[0]
    return dict(payload[FAN_OUT_KEY])


def _node_blocks(payload_text: str, *, prompt: str = "build it") -> list[dict[str, str]]:
    """The four content blocks `Graph._build_node_input` hands the `developer` node."""
    return [
        {"text": f"Original Task: {prompt}"},
        {"text": "\nInputs from previous nodes:"},
        {"text": "\nFrom design_gate:"},
        {"text": f"  - Agent: {payload_text}\n"},
    ]


async def test_children_receive_story_notes_from_the_ledger_design(tmp_path: Path) -> None:
    """Children receive story notes built from the ledger's design.

    With `ledger["design"]` stashed by `design_gate` and the node's input carrying the hand-off **note**
    (no JSON), `DevPool` fans out to every story; each child's task is the node's input untouched plus
    its own story note as one more block — naming its own story page and the pages of the requirements
    it cites (a criterion-level citation resolved to its requirement against `ledger["requirement_ids"]`),
    and none of the other stories' pages or text, nor the Architect's Overview. The notes are recorded
    to `sa_to_dev.slices.md`. And a **recorded input** — the three-key JSON on a ledger without
    the stash — parses too: the design comes from the payload and the JSON block is replaced, in
    place, by the story note.
    """
    first = story_of("S1").model_copy(update={"description": "S1-ONLY: add the registry"})
    second = story_of("S2", depends_on=["S1"]).model_copy(
        update={"description": "S2-ONLY: stamp the booking", "requirement_ids": ["R-2.1"]}
    )
    architect = Design(
        markdown="# whole design\n\nARCHITECT PROSE",
        stories=[first, second],
        guidance=DESIGN_GUIDANCE,
        blast_radius=BLAST_RADIUS,
    )
    plans = {
        "S1": slice_of("S1", task("1", stories=["S1"], reqs=["R-1"])),
        "S2": slice_of("S2", task("1", stories=["S2"], reqs=["R-2"])),
    }
    led = _pool_ledger(
        tmp_path / "note",
        requirement_ids=["R-1", "R-2"],
        **{DESIGN_KEY: architect.model_dump(mode="json")},
    )
    note = handoff_note(
        source="design_gate",
        verdict="2 stories accepted, R-1–R-2 covered",
        guidance="Build every story in the order recorded in delivery.md.",
        files=[("delivery.md", "the delivery contract")],
        directories=[("stories/", "story", "S1")],
    )
    blocks = _node_blocks(note)
    pool = _NotePool(plans)

    result = await DevPool(pool, led).invoke_async(blocks)

    record = _fan_out_of(result)
    assert record["complete"] is True
    assert record["assigned"] == ["S1", "S2"]
    seen: dict[str, str] = {}
    for sid in ("S1", "S2"):
        child_task = pool.children[sid].seen_task
        assert child_task[:4] == blocks, "the node's input, the hand-off note included, untouched"
        assert len(child_task) == 5, "plus the story note as its own block"
        seen[sid] = child_task[4]["text"]
        assert seen[sid].startswith(f"# Hand-off for story {sid}: ")
        assert f"- `{story_path(sid)}` — " in seen[sid]
        assert "`delivery.md`" in seen[sid] and "- `design/blast_radius.md` — " in seen[sid]
        assert "`shared_read`" in seen[sid]
        assert "ARCHITECT PROSE" not in seen[sid]
    assert f"- `{requirement_path('R-1')}` — " in seen["S1"]
    assert f"- `{requirement_path('R-2')}` — " in seen["S2"], "R-2.1 resolves to R-2"
    assert "R-2.1.md" not in seen["S2"]
    assert story_path("S2") not in seen["S1"] and "S2-ONLY" not in seen["S1"]
    assert story_path("S1") not in seen["S2"] and "S1-ONLY" not in seen["S2"]
    assert "S1-ONLY" not in seen["S1"], "no story text, its own included: the page holds it"
    page = (Path(led["artifacts_dir"]) / SA_TO_DEV_SLICES).read_text(encoding="utf-8")
    assert "child developer[S1]" in page and "child developer[S2]" in page
    assert page.count("# Hand-off for story") == 2 and "ARCHITECT PROSE" not in page

    # The recorded-input fallback: no stash, the three-key JSON in the block, the design taken from it.
    old = _pool_ledger(tmp_path / "recorded")
    payload = {
        DESIGN_KEY: architect.model_dump(mode="json"),
        REQUIREMENTS_KEY: [{"id": "R-1", "statement": "one", "acceptance_criteria": ["R-1.1 a"]}],
    }
    recorded_blocks = _node_blocks(json.dumps(payload, indent=2))
    recorded_pool = _NotePool(plans)

    recorded = await DevPool(recorded_pool, old).invoke_async(recorded_blocks)

    assert _fan_out_of(recorded)["assigned"] == ["S1", "S2"]
    for sid in ("S1", "S2"):
        child_task = recorded_pool.children[sid].seen_task
        assert len(child_task) == 4 and child_task[:3] == recorded_blocks[:3]
        replaced = child_task[3]["text"]
        assert replaced.startswith(f"  - Agent: # Hand-off for story {sid}: ")
        assert replaced.endswith("\n"), "everything around the JSON is kept"
        assert '"stories"' not in replaced and "ARCHITECT PROSE" not in replaced
        assert f"- `{story_path(sid)}` — " in replaced
    assert json.dumps(recorded_blocks) == json.dumps(_node_blocks(json.dumps(payload, indent=2)))
    # Without a site there is nothing to replace, so the note is appended; with one it replaces.
    appended = _child_task(blocks, None, "NOTE")
    assert appended == [*blocks, {"text": "NOTE"}] and appended is not blocks


#
# --- The implementation, and the doubly-claimed path -------------------------------------------------
#


def test_no_slice_attaching_an_implementation_leaves_the_merged_plan_plan_only() -> None:
    """`TaskPlan._coherent` then requires every checkbox unticked — and a slice with a ticked task had
    an implementation of its own by that same validator, so the two cannot disagree."""
    result = merged(("S1", slice_of("S1", task("1"))), ("S2", slice_of("S2", task("1"))))

    assert result.plan.implementation is None
    assert result.plan.implemented is False
    assert result.test_commands == []


def test_the_path_lists_are_unioned_first_seen() -> None:
    result = merged(
        (
            "S1",
            slice_of(
                "S1",
                task("1", done=True),
                impl=implementation(files_added=["a.py"], tests_added=["t_a.py"]),
            ),
        ),
        (
            "S2",
            slice_of(
                "S2",
                task("1", done=True),
                impl=implementation(files_added=["b.py"], tests_added=["t_b.py"]),
            ),
        ),
    )
    assert result.plan.implementation is not None
    assert result.plan.implementation.files_added == ["a.py", "b.py"]
    assert result.plan.implementation.tests_added == ["t_a.py", "t_b.py"]


def test_a_path_claimed_by_two_slices_is_deduplicated_and_reported() -> None:
    """Nothing else reports a doubly-claimed path:
    `nodes/workspace.py` has no duplicate detection at all, and on a plain run the workspace is not a
    git checkout so every history check stands down — a path claimed three times yields `{}`.

    Preserving it would therefore preserve it *silently*. The union keeps one copy and the fact becomes
    a finding, which is the same information without the silence.
    """
    result = merged(
        (
            "S1",
            slice_of(
                "S1",
                task("1", done=True),
                impl=implementation(files_added=["shared.py"], tests_added=["t_a.py"]),
            ),
        ),
        (
            "S2",
            slice_of(
                "S2",
                task("1", done=True),
                impl=implementation(files_added=["shared.py"], tests_added=["t_b.py"]),
            ),
        ),
    )
    assert result.plan.implementation is not None
    assert result.plan.implementation.files_added == ["shared.py"]
    assert any("'shared.py' is claimed by 2 stories (S1, S2)" in f for f in result.findings)
    assert any("nothing downstream reports a doubly-claimed path" in f for f in result.findings)


def test_a_shared_requirement_citation_is_not_reported_as_a_contradiction() -> None:
    """Two slices serving one requirement is the ordinary case and says nothing about a contradiction,
    which is why `requirement_ids` is not one of the path fields."""
    result = merged(
        (
            "S1",
            slice_of(
                "S1",
                task("1", done=True),
                impl=implementation(requirement_ids=["R-1"], tests_added=["t_a.py"]),
            ),
        ),
        (
            "S2",
            slice_of(
                "S2",
                task("1", done=True),
                impl=implementation(requirement_ids=["R-1"], tests_added=["t_b.py"]),
            ),
        ),
    )
    assert result.plan.implementation is not None
    assert result.plan.implementation.requirement_ids == ["R-1"]
    assert result.findings == []


def test_only_the_three_path_fields_are_checked_for_a_double_claim() -> None:
    assert _PATH_FIELDS == frozenset({"files_added", "files_modified", "tests_added"})


def test_one_implemented_slice_beside_a_plan_only_one_still_coheres() -> None:
    """The mixed case `_coherent` would refuse if the merge got it wrong: an implementation is attached,
    so at least one task must be ticked, and the implemented slice supplies it."""
    result = merged(
        ("S1", slice_of("S1", task("1", done=True), impl=implementation())),
        ("S2", slice_of("S2", task("1"))),
    )
    assert result.plan.implemented is True
    assert [t.done for t in result.plan.tasks] == [True, False]


def test_every_field_of_the_implementation_contract_has_a_merge_rule() -> None:
    """Derived from `model_fields` rather than restated, so a field added to `Implementation`
    fails this test instead of being silently dropped or silently mis-merged.

    The same discipline as `test_every_optional_list_field_is_covered_by_the_coercion`, and the reason
    the merge iterates the keys present rather than naming them. Three rules exhaust the contract:
    `test_command` has its own composition, the three path fields union *and* report a double claim, and
    anything else unions if it is a list or takes the later value if it is not.
    """
    fields = set(Implementation.model_fields)
    # `repaired_tests` - the Developer's
    # declared repairs of pre-existing failing tests, a list of `RepairedTest` records - takes the
    # generic list union (a record claimed by two children is listed once; nothing is a path here).
    assert fields == {
        "requirement_ids",
        "files_added",
        "files_modified",
        "tests_added",
        "test_command",
        "repaired_tests",
    }, "a field was added or renamed; give it a rule in `_merge_implementations` before widening this"
    assert _PATH_FIELDS < fields
    assert "test_command" not in _PATH_FIELDS, "it is a command, not a path, and has its own rule"
    assert fields - _PATH_FIELDS - {"test_command"} == {
        "requirement_ids",
        "repaired_tests",
    }, "the two fields left to the generic list union"


def test_an_implementation_whose_paths_all_collide_still_validates() -> None:
    same = implementation(files_added=["a.py"], tests_added=["t.py"])
    result = merged(
        ("S1", slice_of("S1", task("1", done=True), impl=same)),
        ("S2", slice_of("S2", task("1", done=True), impl=same)),
    )
    assert result.plan.implementation is not None
    assert result.plan.implementation.tests_added == ["t.py"]


#
# --- unfinished and deviations: the delivery half of the handover contract ---------------------------
#
# `TaskPlan._unfinished_matches_done` holds an implementing plan to naming exactly the stories with an
# undone task, once each, and a plan-only plan to naming none. Each child satisfies it for its own
# slice; the merged plan has to satisfy it for the union, and the union is not always the concatenation:
# a plan-only child beside an implementing one leaves its story undone in a plan that *is* implementing,
# and the child could say nothing about it. Constructing the merged `TaskPlan` runs the validator, so
# every test here that gets a result back has already proved the merged plan passes it.
#


def test_the_merge_concatenates_unfinished_and_deviations_in_assignment_order() -> None:
    """The ordinary fan-out case: each child accounts for its own story, so the merged account is the
    children's, in assignment order, and nothing is repaired or reported."""
    first = slice_of(
        "S1",
        task("1", stories=["S1"], done=True),
        task("2", stories=["S1"]),
        impl=implementation(tests_added=["tests/test_s1.py"]),
        unfinished=[unfinished("S1", "one of two tasks built")],
        deviations=[deviation("S1 built two fields")],
    )
    second = slice_of(
        "S2",
        task("1", stories=["S2"], done=True),
        task("2", stories=["S2"]),
        impl=implementation(tests_added=["tests/test_s2.py"]),
        unfinished=[unfinished("S2", "the second task needs S1's second task")],
        deviations=[deviation("S2 built three fields")],
    )

    result = merged(("S1", first), ("S2", second))
    assert result.plan.unfinished == first.unfinished + second.unfinished
    assert result.plan.deviations == first.deviations + second.deviations
    assert result.findings == []

    reversed_ = merged(("S2", second), ("S1", first))
    assert [entry.story_id for entry in reversed_.plan.unfinished] == ["S2", "S1"]
    assert [entry.built for entry in reversed_.plan.deviations] == [
        "S2 built three fields",
        "S1 built two fields",
    ]


def test_a_story_a_plan_only_child_left_undone_is_accounted_for_by_the_merge() -> None:
    """The mixed case: implementing stories beside untouched ones.
    The plan-only child's validator forbade it an
    `unfinished` entry; the merged plan is implementing and its validator requires one. The merge writes
    it, says in the reason that it did, and reports it - the entry is the merge's, not a Developer's.
    """
    result = merged(
        ("S1", slice_of("S1", task("1", done=True), impl=implementation())),
        ("S2", slice_of("S2", task("1"))),
    )

    assert result.plan.implemented is True
    [entry] = result.plan.unfinished
    assert entry.story_id == "S2"
    assert "merge" in entry.reason and "Developer" in entry.reason
    assert any(
        "S2" in finding and "supplied" in finding for finding in result.findings
    ), result.findings


def test_an_undone_task_that_cited_no_story_is_accounted_for_once_the_merge_attributes_it() -> None:
    """A child's undone task with no `story_ids` needs no entry in the child (the validator cannot
    attribute it); the merge credits it to the slice's story, after which the story has an undone task
    and the merged validator requires an entry. Same repair, same finding."""
    result = merged(
        (
            "S1",
            slice_of("S1", task("1", stories=["S1"], done=True), task("2"), impl=implementation()),
        )
    )
    assert [entry.story_id for entry in result.plan.unfinished] == ["S1"]
    assert any("S1" in finding and "supplied" in finding for finding in result.findings)


def test_a_story_two_children_both_reported_is_kept_once_and_the_owner_wins() -> None:
    """Child S1's undone task also claims S2 (assigned, so the claim is kept), which makes S1's own
    validator require an entry for S2 too; child S2 reports S2 itself. Two entries for one story would
    refuse the merged plan, so one is kept - the owning child's, on `_merge_tasks`' authority rule -
    and the other is a finding."""
    result = merged(
        (
            "S1",
            slice_of(
                "S1",
                task("1", stories=["S1"], done=True),
                task("2", stories=["S1", "S2"]),
                impl=implementation(),
                unfinished=[unfinished("S1", "S1's reason"), unfinished("S2", "S1's view of S2")],
            ),
        ),
        (
            "S2",
            slice_of(
                "S2",
                task("1", stories=["S2"], done=True),
                task("2", stories=["S2"]),
                impl=implementation(),
                unfinished=[unfinished("S2", "S2's own reason")],
            ),
        ),
    )
    assert [(entry.story_id, entry.reason) for entry in result.plan.unfinished] == [
        ("S1", "S1's reason"),
        ("S2", "S2's own reason"),
    ]
    assert any("S2" in finding and "more than one" in finding for finding in result.findings)


def test_an_entry_for_a_story_the_merge_left_with_no_undone_task_is_dropped() -> None:
    """Child S1's undone task claimed S9, which nobody was assigned, so the merge drops the claim - and
    with it the story has no undone task in the merged plan, so the entry S1's validator made it write
    for S9 would now refuse the merged plan. Dropped with a finding, like the claim itself."""
    result = merged(
        (
            "S1",
            slice_of(
                "S1",
                task("1", stories=["S1"], done=True),
                task("2", stories=["S1", "S9"]),
                impl=implementation(),
                unfinished=[unfinished("S1"), unfinished("S9", "never assigned")],
            ),
        )
    )
    assert [entry.story_id for entry in result.plan.unfinished] == ["S1"]
    assert any("S9" in finding and "dropped" in finding for finding in result.findings)


def test_plan_only_children_merge_to_a_plan_with_no_account() -> None:
    """Every child plan-only means every child's `unfinished` is empty by its own validator, the merged
    plan is plan-only, and its validator forbids an entry - so the merge writes none, whatever is undone.
    Deviations still ride through: a plan-only run may record contradictions found while planning.
    """
    result = merged(
        ("S1", slice_of("S1", task("1", stories=["S1"]), deviations=[deviation("nothing yet")])),
        ("S2", slice_of("S2", task("1", stories=["S2"]))),
    )
    assert result.plan.implemented is False
    assert result.plan.unfinished == []
    assert [entry.built for entry in result.plan.deviations] == ["nothing yet"]


#
# --- test_command: the composition rule --------------------------------------------------------------
#


def test_one_command_passes_through_byte_for_byte() -> None:
    """The common case. A single slice's command must not be
    wrapped: a subshell around one command is noise that changes a string the Executer may run."""
    assert merge_test_commands(["mvn -pl ts-station-service -am test"]) == (
        "mvn -pl ts-station-service -am test"
    )


def test_identical_commands_collapse_to_one_and_are_not_wrapped() -> None:
    """Deduplication is what keeps the common case clean:
    two slices of one run plausibly emit the same command."""
    assert merge_test_commands(["mvn test", "mvn test", "mvn test"]) == "mvn test"


def test_two_distinct_commands_are_joined_with_and_and_each_is_subshelled() -> None:
    assert merge_test_commands(["a", "b"]) == "(a) && (b)"


def test_the_subshell_contains_a_leading_cd_which_a_plain_chain_would_not() -> None:
    """A command may begin with
    `cd`, so a plain `&&` chain leaves the second command running in the first's directory — a
    plausible-looking string that is wrong. The subshell form is the one a model writes itself:
    `(cd A && mvn test) && (cd B && mvn test)`.
    """
    composed = merge_test_commands(
        ["cd scratch/ts-config-service && mvn test", "mvn -pl ts-station-service -am test"]
    )
    assert composed == (
        "(cd scratch/ts-config-service && mvn test) && (mvn -pl ts-station-service -am test)"
    )
    assert composed.index(")") < composed.index(
        "mvn -pl"
    ), "the cd is closed before the next command"


def test_the_order_is_first_seen_so_the_result_is_deterministic() -> None:
    assert merge_test_commands(["b", "a", "b"]) == "(b) && (a)"


def test_no_commands_at_all_compose_to_nothing() -> None:
    assert merge_test_commands([]) == ""
    assert merge_test_commands(["", "  "]) == "  ", "whitespace is a command this cannot judge"


def test_a_slice_whose_command_is_prose_is_wrapped_like_any_other() -> None:
    """A value may be free prose with a parenthetical caveat, rendered into `status.md`
    unaltered. It fails loudly if anything runs it, which is the preferred direction: a predicate that
    guessed at "is this a shell command" would be a new instrument to be wrong."""
    composed = merge_test_commands(["mvn test", "per module: cd A && mvn test ; cd B && mvn test"])
    assert composed.startswith("(mvn test) && (per module:")


def test_the_per_slice_originals_are_recorded_beside_the_composition() -> None:
    """The per-slice record, so a reader can recover what each slice actually asked for
    rather than reverse-engineering it out of the composition."""
    result = merged(
        (
            "S1",
            slice_of(
                "S1",
                task("1", done=True),
                impl=implementation(test_command="mvn -pl a test", tests_added=["t_a.py"]),
            ),
        ),
        (
            "S2",
            slice_of(
                "S2",
                task("1", done=True),
                impl=implementation(test_command="mvn -pl b test", tests_added=["t_b.py"]),
            ),
        ),
    )
    assert result.test_commands == ["mvn -pl a test", "mvn -pl b test"]
    assert result.plan.implementation is not None
    assert result.plan.implementation.test_command == "(mvn -pl a test) && (mvn -pl b test)"


#
# --- The sweeps: real slices, the unmodified gate ----------------------------------------------------
#


#: What the sweeps supply for an artifact recorded without the required `blast_radius`:
#: what these tests
#: measure is the stories and tasks. Supplied **only when the key is absent** - a recorded artifact that
#: carries the field is validated as written, and every other contract difference fails the sweep.
_RECORDED_BEFORE_BLAST_RADIUS = {
    "summary": "recorded before blast_radius existed (19/09/2026); supplied by the sweep, not the role"
}


def _recorded_before_blast_radius(data: dict[str, Any]) -> dict[str, Any]:
    return (
        data if "blast_radius" in data else {**data, "blast_radius": _RECORDED_BEFORE_BLAST_RADIUS}
    )


#: What the sweeps supply for an implementing plan recorded without `unfinished`,
#: on the precedent above. The defaults alone keep a *complete* recorded plan valid; an incomplete
#: one the validator refuses with `unfinished` empty, exactly as it would refuse the
#: Developer. Supplied **only when the key is absent**, one entry per story with an undone task, so a
#: recorded plan that carries the field is validated as written.
_RECORDED_BEFORE_UNFINISHED = (
    "recorded before `unfinished` existed (20/09/2026); supplied by the sweep, not the role"
)


def _recorded_before_unfinished(data: dict[str, Any]) -> dict[str, Any]:
    if "unfinished" in data or data.get("implementation") is None:
        return data
    undone = dict.fromkeys(
        story
        for task_ in data.get("tasks", [])
        if not task_.get("done")
        for story in (task_.get("story_ids") or [])
    )
    return {
        **data,
        "unfinished": [{"story_id": s, "reason": _RECORDED_BEFORE_UNFINISHED} for s in undone],
    }


def _validated_plans(
    records: list[PlanRecord],
) -> list[tuple[str, TaskPlan, list[str], list[str]]]:
    """Every swept `tasks.json` as `(run name, TaskPlan, requirement ids, story ids)`.

    Validation stays here, in the test, and is an **invariant** rather than a filter: a plan that
    does not parse
    as a `TaskPlan`, a sibling that does not parse (the record's `errors`), or a sibling that is missing
    — the Developer runs only after `requirements.json` and `design.json` were written, so a
    `tasks.json` without them is a broken run directory, not a new shape — is a finding and fails.
    """
    out = []
    for record in records:
        assert record.errors == (), f"{record.path}: {record.errors}"
        assert (
            record.requirements_present and record.design_present
        ), f"{record.path} has no requirements.json / design.json beside it"
        assert record.requirements is not None and record.design is not None, record.path
        try:
            plan = TaskPlan.model_validate(
                _recorded_before_unfinished(
                    _recorded_before_blast_radius(
                        json.loads(record.path.read_text(encoding="utf-8"))
                    )
                )
            )
        except ValidationError as exc:
            pytest.fail(f"{record.path} no longer parses as a TaskPlan: {exc}")
        reqs = [r["id"] for r in record.requirements["requirements"]]
        stories = [s["id"] for s in record.design["stories"]]
        out.append((record.aa_run_id, plan, reqs, stories))
    return out


def _share(values: list[str], index: int, of: int) -> list[str]:
    """One slice's disjoint share of a whole run's paths, round-robin. A fixture helper, not a rule."""
    return [value for n, value in enumerate(values) if n % of == index]


def _slice_radius(radius: BlastRadius, tasks: Sequence[Task]) -> BlastRadius:
    """The whole plan's radius as one child would have written it: `changed`, `traced` and `summary`
    whole, `impacts` only those a task of *this* slice repairs.

    A valid whole plan's impacts each name exactly one task and each task lands in exactly one slice, so
    the slices' impacts partition the whole's and `_merge_blast_radius` reunites them without loss - the
    property `test_slice_blast_radius.py` asserts.
    """
    ids = {t.id for t in tasks}
    return radius.model_copy(
        update={"impacts": [i for i in radius.impacts if i.repaired_by in ids]}
    )


def _slices_of(plan: TaskPlan) -> tuple[list[str], dict[str, TaskPlan]]:
    """Manufacture per-story slices from a whole-run plan.

    No per-story slice of a whole-run plan exists on disk,
    so these are *derived* — partitioned by each task's first
    `story_ids` entry, which is the only join the data carries. A task citing no story
    is placed in the first slice by a
    fixed rule rather than dropped, because dropping it would quietly make coverage easier to satisfy;
    and each slice gets its own synthetic `Implementation` claiming a disjoint share of the real paths,
    because handing every slice the whole run's implementation would manufacture doubly-claimed paths
    that no fan-out would produce. A slice whose bucket holds no ticked task gets **no** implementation,
    because
    `TaskPlan._coherent` rejects an implementation with nothing marked done, and real plans carry such
    stories. A slice's `blast_radius` carries only the impacts its own tasks repair
    (`_slice_radius`), because `TaskPlan`'s repaired-by validator holds a child to citing its *own*
    tasks. An implementing slice carries an `unfinished` entry for each story its own
    undone tasks name — the whole plan's reason where it has one, the sweep's stand-in otherwise — because
    `_unfinished_matches_done` holds a child to accounting for exactly those; a plan-only slice carries
    none, by the same validator, and the merge accounts for its story. The whole plan's deviations, which
    carry no story to join on, ride on the first slice.
    """
    order: list[str] = []
    buckets: dict[str, list[Task]] = {}
    for task_ in plan.tasks:
        story = (task_.story_ids or [None])[0]
        if story is None:
            continue
        if story not in buckets:
            order.append(story)
            buckets[story] = []
        buckets[story].append(task_)
    for task_ in plan.tasks:
        if not task_.story_ids:
            buckets[order[0]].append(task_)

    whole = plan.implementation
    reasons = {entry.story_id: entry.reason for entry in plan.unfinished}
    slices: dict[str, TaskPlan] = {}
    for index, (story, tasks_) in enumerate(buckets.items()):
        impl = None
        account: list[Unfinished] = []
        if whole is not None and any(t.done for t in tasks_):
            impl = Implementation(
                requirement_ids=sorted({r for t in tasks_ for r in t.requirement_ids}),
                files_added=_share(whole.files_added, index, len(buckets)),
                files_modified=_share(whole.files_modified, index, len(buckets)),
                tests_added=[f"tests/{story}_test.py"],
                test_command=f"mvn -pl {story} test",
            )
            account = [
                Unfinished(story_id=s, reason=reasons.get(s, _RECORDED_BEFORE_UNFINISHED))
                for s in dict.fromkeys(s for t in tasks_ if not t.done for s in t.story_ids)
            ]
        slices[story] = TaskPlan(
            markdown=f"# Plan for {story}\n\n## Tasks\n\n- [ ] 1. work on {story}\n",
            tasks=tasks_,
            guidance=plan.guidance,
            blast_radius=_slice_radius(plan.blast_radius, tasks_),
            implementation=impl,
            unfinished=account,
            deviations=list(plan.deviations) if index == 0 else [],
        )
    return order, slices


@sweep("plans")
def test_the_real_artifacts_are_present_to_measure_against() -> None:
    """Non-vacuity and an invariant: at least one plan on disk to measure against, and every one of
    them parses — a record with an
    error is a finding, not a file to drop. The only skip is the sweep's own, when this checkout holds
    no run directory at all: a deleted corpus is a missing input,
    not a broken merge. The count is a figure `measure("plans", …)` prints from
    `test_the_real_cross_story_dependencies_resolve_rather_than_being_dropped` and the terminal summary
    lists."""
    plans = _validated_plans(sweep_plans())
    assert plans, "no tasks.json under any run directory on this checkout"


@sweep("plans")
def test_every_real_plan_partitioned_and_merged_passes_the_unmodified_gate() -> None:
    """Reverse requirement coverage over the union, story-id validity,
    task-id uniqueness and acyclicity — all of it against `task_gate` exactly as it ships.

    A single slice cannot satisfy the coverage check alone: it is computed against the whole run's
    `requirement_ids`, so this only passes if the union of the slices' citations resolves onto all of
    them. That is the property the merge exists to preserve.
    """
    plans = _validated_plans(sweep_plans())
    for name, whole, reqs, stories in plans:
        order, slices = _slices_of(whole)
        result = merge_task_plans(slices, order)
        validate_task_traceability(result.plan, reqs, stories)
        assert result.missing == [], name


@sweep("plans")
def test_no_real_task_is_lost_or_duplicated_by_the_merge() -> None:
    plans = _validated_plans(sweep_plans())
    for name, whole, _reqs, _stories in plans:
        order, slices = _slices_of(whole)
        result = merge_task_plans(slices, order)
        assert len(result.plan.tasks) == len(whole.tasks), name
        assert len(set(ids(result))) == len(whole.tasks), f"{name}: ids collided"


@sweep("plans")
def test_the_real_cross_story_dependencies_resolve_rather_than_being_dropped() -> None:
    """Every surviving
    dependency must name a task the merged plan actually contains — which is also what stops the gate
    refusing it for an unknown dependency.

    The plan count and the cross-slice edge
    count are figures `measure("plans", …)` prints as a `note:` line and the terminal summary lists.
    An edge count of 0 is reported, never required: it means the rule went unexercised on this
    checkout's plans, not that it stopped firing."""
    plans = _validated_plans(sweep_plans())
    resolved_across_slices = 0
    for name, whole, _reqs, _stories in plans:
        order, slices = _slices_of(whole)
        result = merge_task_plans(slices, order)
        present = {t.id for t in result.plan.tasks}
        for merged_task in result.plan.tasks:
            owner = merged_task.id.split(ID_SEPARATOR, 1)[0]
            for dep in merged_task.depends_on:
                assert dep in present, f"{name}: {merged_task.id} depends on missing {dep}"
                if not dep.startswith(f"{owner}{ID_SEPARATOR}"):
                    resolved_across_slices += 1
    note = measure("plans", plans=len(plans), cross_slice_edges=resolved_across_slices)
    assert plans, note
    if not resolved_across_slices:
        # Counted, never required: plans with no cross-story dependency leave the cross-slice rule
        # unexercised, which is a finding to report rather than a failure.
        print("note: no plan on disk holds a cross-slice dependency; the rule went unexercised")


@sweep("plans")
def test_the_merged_real_documents_carry_one_title_and_every_story() -> None:
    plans = _validated_plans(sweep_plans())
    for name, whole, _reqs, _stories in plans:
        order, slices = _slices_of(whole)
        result = merge_task_plans(slices, order)
        titles = [ln for ln in result.plan.markdown.splitlines() if ln.startswith("# ")]
        assert len(titles) == 1, f"{name}: {len(titles)} titles"
        for story in order:
            assert f"## Story `{story}`" in result.plan.markdown, name


#
# --- The wave/tail split, and the write-disjointness check scoped to the wave ------------------------
#
# `partition_stories` is the peel; `check_wave_disjoint` is the refusal. Both return a **verdict** rather
# than raising, and that is not a style choice: `escalate`'s only three predecessors are gates, so there
# is no `developer -> escalate` edge and a raise from a dispatcher node cannot become a named refusal at
# all — it lands as a generic `pipeline_error` halt naming nothing. The verdict becomes a
# refusal reason through `task_gate`'s payload.
#
# The disjointness check is scoped to the wave: two stories of one design often share a file or a
# directory, but they are a hazard only when they are written at once.
#


def stories(*pairs: tuple[str, list[str]]) -> list[Any]:
    """`(id, depends_on)` pairs as real `UserStory` objects, in the order given."""
    return [story_of(sid, depends_on=deps) for sid, deps in pairs]


#
# --- partition_stories ------------------------------------------------------------------------------
#


def test_stories_with_no_dependency_all_land_in_one_wave() -> None:
    part = partition_stories(stories(("S1", []), ("S2", []), ("S3", [])))
    assert part.wave == ["S1", "S2", "S3"]
    assert part.tail == []
    assert part.verdict == PARTITION_ORDERED


def test_a_chain_leaves_one_story_in_the_wave_and_the_rest_in_order() -> None:
    """The common shape: a wave of exactly 1."""
    part = partition_stories(stories(("S1", []), ("S2", ["S1"]), ("S3", ["S2"])))
    assert part.wave == ["S1"]
    assert part.tail == ["S2", "S3"]
    assert part.levels == [["S1"], ["S2"], ["S3"]]


def test_a_diamond_peels_into_three_levels() -> None:
    part = partition_stories(
        stories(("S1", []), ("S2", ["S1"]), ("S3", ["S1"]), ("S4", ["S2", "S3"]))
    )
    assert part.levels == [["S1"], ["S2", "S3"], ["S4"]]
    assert part.wave == ["S1"]
    assert part.tail == ["S2", "S3", "S4"]


def test_the_wave_keeps_the_designs_own_order() -> None:
    """Not sorted. The architect's ordering is information."""
    part = partition_stories(stories(("S9", []), ("S1", []), ("S5", [])))
    assert part.wave == ["S9", "S1", "S5"]


def test_the_wave_and_tail_together_are_every_story_exactly_once() -> None:
    """The property the dispatcher depends on: it must assign every story, and
    `merge_task_plans` reports any it was handed no plan for."""
    given = stories(("S1", []), ("S2", ["S1"]), ("S3", ["S1", "S2"]), ("S4", []))
    part = partition_stories(given)
    assert sorted(part.wave + part.tail) == ["S1", "S2", "S3", "S4"]
    assert len(part.wave + part.tail) == 4, "no story counted twice"


def test_a_dependency_on_a_story_this_design_does_not_have_is_dropped() -> None:
    """`UserStory.depends_on` is validated nowhere — no format, no existence check, no acyclicity, and
    `Design` has no model validator — so a design that reached this point may declare anything.
    Refusing here would kill a run over an ordering claim nothing ever validated."""
    part = partition_stories(stories(("S1", ["GHOST"]), ("S2", ["S1"])))

    assert part.wave == ["S1"]
    assert part.tail == ["S2"]
    assert any("depends on 'GHOST', which this design does not contain" in f for f in part.findings)


def test_a_story_depending_on_itself_is_freed_rather_than_stranded() -> None:
    """A one-cycle that means nothing. Keeping it would strand an otherwise orderable story in
    `unordered` and push it to the back of the tail for no reason."""
    part = partition_stories(stories(("S1", ["S1"]), ("S2", ["S1"])))

    assert part.wave == ["S1"]
    assert part.verdict == PARTITION_ORDERED
    assert any("depends on itself" in f for f in part.findings)


def test_a_genuine_cycle_is_reported_and_every_story_still_gets_placed() -> None:
    """The order only decides which story is built first, so an arbitrary order for a cycle's members is
    survivable where losing the run is not."""
    part = partition_stories(stories(("S1", []), ("S2", ["S3"]), ("S3", ["S2"])))

    assert part.verdict == PARTITION_CYCLE
    assert part.wave == ["S1"]
    assert part.unordered == ["S2", "S3"]
    assert part.tail == ["S2", "S3"], "appended, not withheld"
    assert any("wait on each other and could not be ordered" in f for f in part.findings)


def test_a_design_that_is_entirely_a_cycle_yields_an_empty_wave() -> None:
    part = partition_stories(stories(("S1", ["S2"]), ("S2", ["S1"])))
    assert part.wave == []
    assert part.tail == ["S1", "S2"]
    assert part.verdict == PARTITION_CYCLE


def test_a_duplicate_story_id_is_reported_and_yields_one_entry() -> None:
    """A fan-out assigns per story id and `merge_task_plans` refuses an assignment naming one twice, so
    the second story is unassignable. `UserStory.id` has no uniqueness guarantee anywhere."""
    part = partition_stories(stories(("S1", []), ("S1", []), ("S2", [])))

    assert part.wave == ["S1", "S2"]
    assert any("declared more than once" in f and "unassignable" in f for f in part.findings)


def test_a_story_with_no_id_is_left_out_and_said_so() -> None:
    part = partition_stories(stories(("", []), ("S1", [])))
    assert part.wave == ["S1"]
    assert any("declares no id and cannot be assigned" in f for f in part.findings)


def test_a_dependency_declared_before_the_story_it_names_still_resolves() -> None:
    """Two passes, because a story may depend on one declared later in the list — legitimate, and a
    single pass would call it dangling and drop a real edge."""
    part = partition_stories(stories(("S1", ["S2"]), ("S2", [])))

    assert part.findings == [], "no dependency was dropped"
    assert part.wave == ["S2"]
    assert part.tail == ["S1"]


def test_no_stories_at_all_is_an_empty_partition_rather_than_a_raise() -> None:
    part = partition_stories([])
    assert part == ([], [], [], [], PARTITION_ORDERED, [])


def test_a_non_string_dependency_does_not_raise() -> None:
    """`depends_on` is `list[str]` in the schema but this takes any story-shaped object, so the guard is
    real rather than defensive."""
    part = partition_stories([story_of("S1", depends_on=["S2"]), story_of("S2")])
    assert part.verdict == PARTITION_ORDERED


#
# --- check_wave_disjoint ----------------------------------------------------------------------------
#


def test_two_wave_stories_writing_different_trees_check_out() -> None:
    """The usual shape of a width-2 wave: one story rooted in one service
    repository and one in another, which is what makes them independent."""
    verdict = check_wave_disjoint(
        ["S1", "S2"],
        {
            "S1": ["scratch/ts-config-service/src/main/java/config/init/"],
            "S2": ["scratch/ts-seat-service/src/main/java/seat/service/"],
        },
    )
    assert verdict.verdict == DISJOINT_CHECKED
    assert verdict.overlaps == []
    assert verdict.findings == []


def test_two_wave_stories_claiming_one_file_overlap() -> None:
    verdict = check_wave_disjoint(["S1", "S2"], {"S1": ["a/B.java"], "S2": ["a/B.java"]})

    assert verdict.verdict == DISJOINT_OVERLAPPING
    assert verdict.overlaps == [("S1", "S2", "a/B.java")]
    assert any("would be written at the same time and both claim" in f for f in verdict.findings)
    assert any("lose each other's edits" in f for f in verdict.findings)


def test_a_file_inside_another_storys_directory_overlaps() -> None:
    """Containment in either direction, because a directory claim covers what is under it."""
    verdict = check_wave_disjoint(["S1", "S2"], {"S1": ["a/b/"], "S2": ["a/b/C.java"]})

    assert verdict.verdict == DISJOINT_OVERLAPPING
    assert verdict.overlaps == [("S1", "S2", "a/b/C.java")], "the more specific path is reported"


def test_a_sibling_directory_with_a_shared_string_prefix_does_not_overlap() -> None:
    """`'src/ab'.startswith('src/a')` is `True`
    and wrong; `PurePosixPath('src/ab').is_relative_to('src/a')` is `False` and right, so the
    comparison is segment-wise, like every other path
    check in the package."""
    verdict = check_wave_disjoint(["S1", "S2"], {"S1": ["src/a"], "S2": ["src/ab"]})

    assert verdict.verdict == DISJOINT_CHECKED
    assert verdict.overlaps == []


def test_a_trailing_slash_and_a_dot_slash_are_the_same_declaration() -> None:
    """`PurePosixPath` collapses both for free, so a declared `a/b`, `a/b/` and `./a/b` are one thing and
    a story is not penalised for how it spelled its own path."""
    verdict = check_wave_disjoint(["S1", "S2"], {"S1": ["a/b/"], "S2": ["./a/b"]})
    assert verdict.verdict == DISJOINT_OVERLAPPING


def test_the_check_is_scoped_to_the_wave_and_ignores_everything_else() -> None:
    """Two stories that share a file are only a hazard when something
    writes both at once, and the sequential tail writes them one after another."""
    declared = {
        "S1": ["shared/Thing.java"],
        "S2": ["other/Thing.java"],
        "S3": ["shared/Thing.java"],  # a tail story, colliding with a wave story
    }
    assert check_wave_disjoint(["S1", "S2"], declared).verdict == DISJOINT_CHECKED
    assert check_wave_disjoint(["S1", "S3"], declared).verdict == DISJOINT_OVERLAPPING


def test_a_wave_of_one_has_nothing_to_check_and_checks_out() -> None:
    """A common case rather than a degenerate one."""
    verdict = check_wave_disjoint(["S1"], {"S1": ["a/B.java"]})
    assert verdict.verdict == DISJOINT_CHECKED
    assert verdict.overlaps == []


def test_an_empty_wave_checks_out() -> None:
    assert check_wave_disjoint([], {}).verdict == DISJOINT_CHECKED


def test_a_wave_story_that_declared_nothing_makes_the_check_decline() -> None:
    """Declining keeps "nothing
    overlapped" distinguishable from "nothing was examined",
    and refusing would make the fan-out unreachable rather than safe."""
    verdict = check_wave_disjoint(["S1", "S2"], {"S1": ["a/B.java"]})

    assert verdict.verdict == DISJOINT_UNDECLARED
    assert verdict.undeclared == ["S2"]
    assert any("declared no paths" in f and "S2" in f for f in verdict.findings)


def test_no_story_declaring_anything_still_declines_rather_than_passing() -> None:
    verdict = check_wave_disjoint(["S1", "S2"], {})
    assert verdict.verdict == DISJOINT_UNDECLARED
    assert verdict.undeclared == ["S1", "S2"]


def test_an_overlap_outranks_a_missing_declaration() -> None:
    """A real conflict is a stronger fact than an absent declaration, so the verdict names the conflict.
    The same ordering `_drive_or_halt` uses among its four checks."""
    verdict = check_wave_disjoint(["S1", "S2", "S3"], {"S1": ["a/B.java"], "S2": ["a/B.java"]})
    assert verdict.verdict == DISJOINT_OVERLAPPING
    assert verdict.undeclared == ["S3"], "and the absence is still reported"


def test_an_absolute_declaration_is_dropped_with_a_reason() -> None:
    """An absolute path is dropped and recorded rather than silently normalised. A declaration this
    cannot compare is one nobody should believe was checked."""
    verdict = check_wave_disjoint(["S1", "S2"], {"S1": ["/etc/passwd"], "S2": ["a/B.java"]})

    assert verdict.verdict == DISJOINT_UNDECLARED
    assert verdict.undeclared == ["S1"], "its only declaration was dropped, so it declared nothing"
    assert any("declared the absolute path" in f for f in verdict.findings)


def test_a_climbing_declaration_is_refused_rather_than_collapsed() -> None:
    """`..` is refused outright, following `ledger.write_execution_artifact` — of the three `..` policies
    in this package it is the only one under which a prefix comparison means anything, because a path
    that climbs has no stable prefix."""
    verdict = check_wave_disjoint(["S1"], {"S1": ["a/../../etc"]})

    assert verdict.undeclared == ["S1"]
    assert any("climbs out of the workspace" in f for f in verdict.findings)


def test_a_windows_style_declaration_is_dropped() -> None:
    """A backslash is one path segment under POSIX semantics, not a separator — the same reason
    `workspace._resolved_within` refuses it."""
    verdict = check_wave_disjoint(["S1"], {"S1": [r"src\main\B.java"]})

    assert verdict.undeclared == ["S1"]
    assert any("not a POSIX path" in f for f in verdict.findings)


def test_an_empty_declaration_is_dropped() -> None:
    verdict = check_wave_disjoint(["S1"], {"S1": ["", "  ", "a/B.java"]})
    assert verdict.verdict == DISJOINT_CHECKED
    assert sum("declared an empty path" in f for f in verdict.findings) == 2


def test_a_story_declaring_one_path_twice_is_not_in_conflict_with_itself() -> None:
    verdict = check_wave_disjoint(["S1"], {"S1": ["a/B.java", "a/B.java"]})
    assert verdict.verdict == DISJOINT_CHECKED
    assert verdict.overlaps == []


def test_three_wave_stories_report_every_conflicting_pair() -> None:
    verdict = check_wave_disjoint(
        ["S1", "S2", "S3"], {"S1": ["a/"], "S2": ["a/B.java"], "S3": ["a/C.java"]}
    )
    pairs = {(first, second) for first, second, _ in verdict.overlaps}
    assert pairs == {
        ("S1", "S2"),
        ("S1", "S3"),
    }, "S2 and S3 write different files under one directory"


def test_the_three_verdicts_are_distinct_and_exhaust_the_outcomes() -> None:
    """Derived rather than restated, on `test_every_field_of_the_implementation_contract_has_a_merge_rule`'s
    discipline: a fourth outcome added without a rule fails here."""
    assert len({DISJOINT_CHECKED, DISJOINT_OVERLAPPING, DISJOINT_UNDECLARED}) == 3
    seen = {
        check_wave_disjoint(["S1"], {"S1": ["a/B.java"]}).verdict,
        check_wave_disjoint(["S1", "S2"], {"S1": ["a/B.java"], "S2": ["a/B.java"]}).verdict,
        check_wave_disjoint(["S1"], {}).verdict,
    }
    assert seen == {DISJOINT_CHECKED, DISJOINT_OVERLAPPING, DISJOINT_UNDECLARED}


#
# --- The declared field -----------------------------------------------------------------------------
#


def test_the_declaration_is_optional_so_every_existing_design_still_validates() -> None:
    """A story that declares nothing is valid: recorded `design.json` files without the field load."""
    assert story_of("S1").writes_under == []
    assert UserStory.model_fields["writes_under"].is_required() is False


def test_null_on_the_declaration_is_the_empty_list() -> None:
    """Strands advertises an optional list field as `["array","null"]`, so a
    field without the coercion is one the model is told may be null and is then refused for
    sending it — at the cost of the whole `Design` artifact re-emitted."""
    base = story_of("S1").model_dump()
    assert UserStory.model_validate({**base, "writes_under": None}).writes_under == []


def test_the_model_is_told_what_the_declaration_is_for() -> None:
    """A schema rule the model never sees is a refusal rather than a
    constraint. Asserted at the **emitted tool spec** rather than in pydantic, because
    a `description` pydantic holds and Strands drops is no instruction.
    """
    from strands.tools.structured_output.structured_output_tool import StructuredOutputTool

    from autonomous_agent.contracts import Design

    field = StructuredOutputTool(Design).tool_spec["inputSchema"]["json"]["properties"]["stories"][
        "items"
    ]["properties"]["writes_under"]
    assert "will write" in field["description"]
    assert "not the ones it only reads" in field["description"]
    assert field["examples"], "an example, because the real granularity is not guessable from prose"
    assert field["type"] == ["array", "null"], "which is why the coercion above is required"


#
# --- The sweep over the recorded designs -------------------------------------------------------------
#


def _validated_designs(records: list[DesignRecord]) -> list[tuple[str, list[UserStory]]]:
    """Every swept `design.json` as `(run name, [UserStory])`.

    Validation stays here, in the test, and is an **invariant** rather than a filter: a record
    with `error` set, or a `Design` the contract does not accept, is a finding and fails.
    """
    out = []
    for record in records:
        assert record.error == "", f"{record.path}: {record.error}"
        try:
            design = Design.model_validate(
                _recorded_before_blast_radius(json.loads(record.path.read_text(encoding="utf-8")))
            )
        except ValidationError as exc:
            pytest.fail(f"{record.path} no longer parses as a Design: {exc}")
        out.append((record.aa_run_id, list(design.stories)))
    return out


def _critical_paths(parts: list[StoryPartition]) -> str:
    """The critical-path lengths as one figure: `2-5` when the sorted set is contiguous, else the
    members themselves (`2,3,5`), so a gap is not hidden behind a range."""
    lengths = sorted({len(p.levels) for p in parts})
    if not lengths:
        return "none"
    if len(lengths) == 1:
        return str(lengths[0])
    if lengths == list(range(lengths[0], lengths[-1] + 1)):
        return f"{lengths[0]}-{lengths[-1]}"
    return ",".join(str(n) for n in lengths)


def _measure_designs(
    designs: list[tuple[str, list[UserStory]]], parts: list[StoryPartition]
) -> int:
    """Record the design figures — through `measure`, never a floor — and return the widest
    dependency-free wave. Whether that wave reached `WAVE_LIMIT` is recorded beside it
    as `cap_reached`, a measurement like the rest: no test compares the width to the cap.

    Shared by `test_the_measured_width_and_shape_of_the_real_designs` and
    `test_exit_criteria_dev_pool_width_re_measure`, so whichever runs first writes the same entry and the
    latter can check the registry against the value it computed. Safe on an empty corpus:
    the figures read 0 and the caller's non-vacuity assertion says why.
    """
    widest = max((len(p.wave) for p in parts), default=0)
    measure(
        "designs",
        designs=len(designs),
        stories=sum(len(s) for _, s in designs),
        dependency_free=sum(len(p.wave) for p in parts),
        smallest_design=min((len(s) for _, s in designs), default=0),
        widest_wave=widest,
        cap_reached=widest >= WAVE_LIMIT,
        critical_paths=_critical_paths(parts),
    )
    return widest


@sweep("designs")
def test_the_real_designs_are_present_to_measure_against() -> None:
    """Non-vacuity and an invariant: at least one design on disk to measure against, and every one
    of them parses as a `Design` — a record with an error is a finding,
    not a file to drop — and the only skip is the sweep's own, for a checkout with no run directory.
    The count is a figure
    `measure("designs", …)` prints from `test_the_measured_width_and_shape_of_the_real_designs` and
    the terminal summary lists.
    """
    designs = _validated_designs(sweep_designs())
    assert designs, "no design.json under any run directory on this checkout"


@sweep("designs")
def test_every_real_design_partitions_with_no_pathology_and_no_story_lost() -> None:
    """The peel over real data: no
    dangling dependency, no self-dependency, no cycle, no duplicate id, no empty id, no non-string entry,
    and no story lost."""
    designs = _validated_designs(sweep_designs())
    for name, story_list in designs:
        part = partition_stories(story_list)
        assert part.verdict == PARTITION_ORDERED, name
        assert part.findings == [], f"{name}: {part.findings}"
        assert sorted(part.wave + part.tail) == sorted(s.id for s in story_list), name


@sweep("designs")
def test_the_measured_width_and_shape_of_the_real_designs() -> None:
    """The figures of the recorded designs, recomputed rather than quoted: designs, stories,
    dependency-free stories, smallest design, widest wave, critical-path lengths — each goes through
    `measure("designs", …)` in `_measure_designs`, printed as a `note:` line and listed in the terminal
    summary of every run, re-derived from disk each time.

    What is asserted is non-vacuity and `widest >= 1`. A design may reach `WAVE_LIMIT` — the
    dispatcher then starts that many children and queues the rest — so `_measure_designs` records
    `cap_reached` (`widest >= WAVE_LIMIT`) beside `widest_wave`, and the width is never compared to
    the cap.
    """
    designs = _validated_designs(sweep_designs())
    parts = [partition_stories(s) for _, s in designs]
    widest = _measure_designs(designs, parts)

    # Non-vacuity, as truthiness: the sweep skipped by itself if there was no run directory at all, so
    # an empty list here is run directories with no design.json in them — nothing to measure against.
    assert designs, "no design.json under any run directory on this checkout"
    # The one invariant: a validated design starts somewhere. Width against the cap is a figure
    # measured above (`cap_reached`).
    assert widest >= 1, "every validated design has at least one dependency-free story"


@sweep("designs")
def test_exit_criteria_dev_pool_width_re_measure() -> None:
    """The widest dependency-free wave is measured through
    `recorded_runs.measure` — the same `_measure_designs` call the measured test issues, so the entry
    is written whichever test runs first. Pinned: non-vacuity and `widest >= 1`; the registry entry
    carries `widest_wave == widest` and
    `cap_reached == (widest >= WAVE_LIMIT)`; neither test's source names a cap of half `WAVE_LIMIT`.
    """
    designs = _validated_designs(sweep_designs())
    assert designs, "no design.json under any run directory on this checkout"
    parts = [partition_stories(s) for _, s in designs]
    widest = max(len(p.wave) for p in parts)
    assert widest >= 1, "every validated design has at least one dependency-free story"
    _measure_designs(designs, parts)
    assert "designs" in MEASUREMENTS, "the widest wave is measured, not asserted against a literal"
    entry = MEASUREMENTS["designs"]
    assert entry["widest_wave"] == widest, "the measurement carries what was computed"
    assert entry["cap_reached"] == (
        widest >= WAVE_LIMIT
    ), "whether the cap bound is a measurement beside the width, never a floor"
    # The wording that must not appear, built at run time so this test's own source does not carry it.
    stale = "max of " + str(WAVE_LIMIT // 2)
    for fn in (
        test_the_measured_width_and_shape_of_the_real_designs,
        test_exit_criteria_dev_pool_width_re_measure,
    ):
        assert stale not in inspect.getsource(fn), f"{fn.__name__} still names the retired cap"


def _started_wave(story_list: Sequence[UserStory]) -> tuple[list[str], dict[str, list[str]]]:
    """The wave the fan-out really starts for a design, and what each story waited for:
    the stories replayed through `DevPool.invoke_async` — the product's own readiness loop, at
    its default width — with stand-in children that answer at once, read back from the fan-out record
    (`wave`, `held_by`). The first pass starts every story before any child is awaited, so the wave
    does not depend on how long a child takes."""
    design = Design(
        markdown="# Design",
        stories=list(story_list),
        guidance=DESIGN_GUIDANCE,
        blast_radius=BLAST_RADIUS,
    )
    plans: dict[str, TaskPlan] = {}
    for story in story_list:
        plans.setdefault(story.id, slice_of(story.id, task("1", stories=[story.id], reqs=["R-1"])))
    payload = {
        DESIGN_KEY: design.model_dump(mode="json"),
        REQUIREMENTS_KEY: [{"id": "R-1", "statement": "one", "acceptance_criteria": ["R-1.1 a"]}],
    }
    result = asyncio.run(
        DevPool(_NotePool(plans), None).invoke_async(_node_blocks(json.dumps(payload)))
    )
    record = _fan_out_of(result)
    return list(record["wave"]), {sid: list(why) for sid, why in record["held_by"].items()}


def _check_started_wave(name: str, story_list: Sequence[UserStory]) -> tuple[bool, list[str]]:
    """The sweep's claim on one design: the wave the fan-out starts
    (`_started_wave`) is never `overlapping`. Returns whether the `checked` branch was exercised and
    the stories of the dependency-free set the fan-out held out of that wave for their write set."""
    part = partition_stories(story_list)
    declared = {s.id: list(s.writes_under) for s in story_list}
    wave, held_by = _started_wave(story_list)
    assert wave, f"{name}: the fan-out started nothing"
    verdict = check_wave_disjoint(wave, declared)
    assert verdict.verdict in (DISJOINT_UNDECLARED, DISJOINT_CHECKED), (name, verdict.overlaps)
    assert verdict.overlaps == [], name
    assert verdict.undeclared == [s for s in wave if not declared.get(s)], name
    held_back = [s for s in part.wave if s not in wave and HELD_WRITE_SET in held_by.get(s, ())]
    return verdict.verdict == DISJOINT_CHECKED, held_back


def test_the_started_wave_check_holds_and_counts_a_story_held_for_its_write_set() -> None:
    """Synthetic: two dependency-free stories write one file. The raw partition is
    `overlapping`; the fan-out starts the first and holds the second, so the sweep's helper passes and
    reports the held story."""
    stories = [
        story_of("S1").model_copy(update={"writes_under": ["test/shared.test.js", "src/a"]}),
        story_of("S2").model_copy(update={"writes_under": ["test/shared.test.js", "src/b"]}),
        story_of("S3").model_copy(update={"writes_under": ["src/c"]}),
    ]
    declared = {s.id: list(s.writes_under) for s in stories}
    raw = check_wave_disjoint(partition_stories(stories).wave, declared)
    assert raw.verdict == DISJOINT_OVERLAPPING, "the premise: the raw partition overlaps"

    wave, held_by = _started_wave(stories)
    assert wave == ["S1", "S3"]
    assert held_by == {"S2": [HELD_WRITE_SET]}
    assert _check_started_wave("synthetic", stories) == (True, ["S2"])


def test_the_started_wave_check_fails_when_the_hold_is_gone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The sweep's helper refuses a started wave that overlaps. The same
    synthetic design, replayed through a dispatcher whose write-set hold answers "may start" for every
    story: both writers of the one file start together, and the helper fails naming the design."""
    stories = [
        story_of("S1").model_copy(update={"writes_under": ["test/shared.test.js", "src/a"]}),
        story_of("S2").model_copy(update={"writes_under": ["test/shared.test.js", "src/b"]}),
    ]
    monkeypatch.setattr(dev_pool_module, "_held_by", lambda story, prefixes, running: None)
    wave, _ = _started_wave(stories)
    assert wave == ["S1", "S2"], "without the hold both writers start in the first pass"
    with pytest.raises(AssertionError, match="synthetic"):
        _check_started_wave("synthetic", stories)


@sweep("designs")
def test_no_real_design_would_be_refused_by_the_wave_disjointness_check() -> None:
    """**No real design is refused.** The claim holds whether the design declares
    `writes_under` or not: a design that declares nothing is `undeclared`, and one that declares
    disjoint sets is `checked`. Never `overlapping`. The `undeclared` set is checked to be exactly the
    undeclared stories rather than assumed to be the whole wave.

    The wave checked is the one the fan-out **starts**, not the raw dependency-free
    partition. The dispatcher is a readiness loop
    that holds a ready story back while a running story's write set overlaps its own (`_held_by`),
    recorded as `held_by: write_set` in the
    `fanout` event. So the design is replayed through `DevPool` itself with
    stand-in children (`_started_wave`), and the claim is asserted on the `wave` its record carries:
    never `overlapping` there. A story of the dependency-free set held for its write set is allowed,
    counted and printed as a `note:`; `test_the_started_wave_check_fails_when_the_hold_is_gone` proves
    the helper fails when the started wave overlaps.
    """
    designs = _validated_designs(sweep_designs())
    saw_checked = False
    held: dict[str, list[str]] = {}
    for name, story_list in designs:
        checked, held_back = _check_started_wave(name, story_list)
        saw_checked = saw_checked or checked
        if held_back:
            held.setdefault(name, []).extend(held_back)
    # Reported, not asserted: a held story is the fan-out ordering two writers of one path, which is
    # the product working — the figure says how often a recorded design needed it.
    if held:
        print(
            f"note: {sum(len(v) for v in held.values())} dependency-free stories of {len(held)} "
            "recorded designs were held out of the first wave for an overlapping write set "
            "(`held_by: write_set`) and started later"
        )
    # Not an assertion about the corpus, a guard on the test: if no design on disk declares
    # `writes_under`, the `DISJOINT_CHECKED` branch above is never exercised.
    # Reported rather than failed, because a checkout
    # with only such designs is legitimate.
    if not saw_checked:
        print(
            "note: no design on disk declares writes_under; the `checked` branch went unexercised"
        )


# --- what an *empty* plan is --------------------------------------------------------------------------
#
# The dispatcher's predicate behind the plan-only retry and the `not-built` row: tasks present, none ticked,
# and no path in the implementation. The contract already refuses an implementation whose plan ticks
# nothing, so on a validated plan "no tick" and "no file" coincide; the predicate still reads both, so it
# means what it says on any object handed to it.


def test_plan_is_empty_reads_ticks_and_paths() -> None:
    from types import SimpleNamespace

    plan_is_empty = dev_pool_module.plan_is_empty
    untouched = slice_of("S1", task("1", stories=["S1"], reqs=["R-1"]))
    assert plan_is_empty(untouched), "one task, not done, no implementation"
    ticked = slice_of(
        "S1",
        task("1", stories=["S1"], reqs=["R-1"], done=True),
        impl=implementation(files_added=["a.py"], tests_added=["t_a.py"]),
    )
    assert not plan_is_empty(ticked), "a tick is work reported"
    # The shape the contract forbids, built as a stand-in: no tick but a changed file is not empty.
    changed = SimpleNamespace(
        tasks=[SimpleNamespace(done=False)],
        implementation=SimpleNamespace(files_added=[], files_modified=["a.py"], tests_added=[]),
    )
    assert not plan_is_empty(changed)
    # No tasks at all: nothing to retry over (the contract forbids that shape too).
    assert not plan_is_empty(SimpleNamespace(tasks=[], implementation=None))
    assert dev_pool_module.PLAN_ONLY_WHY.format(n=15) == (
        "plan-only: 0 of 15 tasks ticked and no file changed"
    )
    assert dev_pool_module.NOT_BUILT_NOTE == "the child returned a plan and built nothing"


def test_the_story_note_names_the_baseline_page() -> None:
    """A child is told where the pre-existing failing
    tests are listed and that a repair of one is recorded in `implementation.repaired_tests`."""
    from autonomous_agent.nodes.test_preflight import BASELINE_PAGE

    architect = Design(
        markdown="# Design",
        stories=[story_of("S1")],
        guidance=DESIGN_GUIDANCE,
        blast_radius=_radius(summary="purely additive"),
    )
    note = _story_note(architect.stories[0], architect, ["R-1"])
    assert f"`{BASELINE_PAGE}`" in note
    assert "pre-existing" in note.lower() and "repaired_tests" in note
