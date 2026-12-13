"""Segment plan account reconciled.

On the segmented Developer path the delivery account (`PlanSketch.unfinished`) is authored in the sketch
call, *before any batch ticks a task*, and the ticks are authored in fresh detail conversations that never
see the account - so `TaskPlan._unfinished_matches_done` would check two halves written apart. The
assembly reconciles them the way `dev_pool._merge_unfinished` does between children: a missing entry is
supplied, a surplus one dropped, each a finding and one `segment/reconciled` event; the validator and the
one-shot path are untouched.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.contracts import Implementation, TaskPlan, Unfinished
from autonomous_agent.nodes.dev_pool import _SUPPLIED_REASON, merge_task_plans
from autonomous_agent.nodes.segments import (
    ASSEMBLY_SUPPLIED_REASON,
    PLAN_ONLY_DROPPED_FINDING,
    PLAN_SEGMENTS,
    REASON_EXCERPT_CHARS,
    SEGMENT_DONE,
    SEGMENT_RECONCILED,
    AccountRepair,
    TaskDetails,
    assemble_plan,
    author_in_segments,
    reconcile_unfinished,
)
from tests.unit.test_segment_ceiling_scope import _settings
from tests.unit.test_segment_retry import _led
from tests.unit.test_segments import (
    StubAgent,
    _plan_sketch_of,
    _segment_events,
    plan_sketch,
    task_skeleton,
)
from tests.unit.test_task_gate import BLAST_RADIUS, GUIDANCE, task

ROOT = Path(__file__).resolve().parents[2]
DOCS = ("README.md", "docs/architecture.md", "docs/gotchas.md", "docs/operator-guide.md")

IMPL = Implementation(
    requirement_ids=["R-1"],
    files_added=["a.py"],
    tests_added=["test_a.py"],
    test_command="pytest",
)


def _sketch(*, unfinished: tuple[Unfinished, ...] = (), implementing: bool = True) -> Any:
    """Two tasks on two stories; the account and the implementation as the test wants them."""
    sketch = plan_sketch(task_skeleton("t1", "S-1"), task_skeleton("t2", "S-2"))
    return sketch.model_copy(
        update={"implementation": IMPL if implementing else None, "unfinished": list(unfinished)}
    )


def _batches(*, t2_done: bool, t1_done: bool = True) -> list[list[Any]]:
    """One batch per story, as `group_by_story` sends them."""
    return [
        [task("t1", stories=["S-1"], done=t1_done)],
        [task("t2", stories=["S-2"], done=t2_done)],
    ]


def test_a_missing_account_is_supplied_by_the_assembly() -> None:
    """S-2: an unticked task and no entry - supplied, and said to be."""
    sketch = _sketch(unfinished=())
    batches = _batches(t2_done=False)
    # The premise: handed to the validator as-is, this is refused.
    with pytest.raises(ValueError, match="stories with an undone task and no entry: S-2"):
        TaskPlan(
            markdown=sketch.markdown,
            tasks=[t for b in batches for t in b],
            guidance=sketch.guidance,
            blast_radius=sketch.blast_radius,
            implementation=IMPL,
            unfinished=[],
        )
    findings: list[AccountRepair] = []
    plan = assemble_plan(sketch, batches, findings=findings)
    assert isinstance(plan, TaskPlan) and plan.implemented
    assert [e.story_id for e in plan.unfinished] == ["S-2"]
    assert plan.unfinished[0].reason == ASSEMBLY_SUPPLIED_REASON.format(story="S-2")
    assert (
        "assembly" in plan.unfinished[0].reason and "not a Developer" in plan.unfinished[0].reason
    )
    assert [(f.kind, f.story) for f in findings] == [("supplied", "S-2")]
    assert "S-2" in findings[0].text


def test_a_surplus_entry_is_dropped_by_the_assembly() -> None:
    sketch = _sketch(unfinished=(Unfinished(story_id="S-2", reason="budget"),))
    findings: list[AccountRepair] = []
    plan = assemble_plan(sketch, _batches(t2_done=True), findings=findings)
    assert plan.unfinished == []
    assert [(f.kind, f.story) for f in findings] == [("dropped", "S-2")]


def test_an_agreeing_account_is_untouched_and_round_trips() -> None:
    entry = Unfinished(story_id="S-2", reason="budget: stopped at the story boundary")
    sketch = _sketch(unfinished=(entry,))
    findings: list[AccountRepair] = []
    plan = assemble_plan(sketch, _batches(t2_done=False), findings=findings)
    assert plan.unfinished == [entry] and findings == []
    # A recorded implementing plan whose account agrees with its ticks round-trips byte-equal, as the
    # `sweep("plans")` test asserts over the corpus.
    again = assemble_plan(_plan_sketch_of(plan), [[t] for t in plan.tasks], findings=findings)
    assert again.model_dump_json() == plan.model_dump_json() and findings == []


def test_a_plan_only_sketch_with_no_entries_is_not_reconciled() -> None:
    """A plan-only sketch owes no entry and none is supplied; a plan-only entry is dropped with a finding
    (`test_a_plan_only_sketch_that_names_stories_is_dropped_with_its_reason_kept`).
    """
    findings: list[AccountRepair] = []
    plan = assemble_plan(
        _sketch(implementing=False), _batches(t1_done=False, t2_done=False), findings=findings
    )
    assert plan.unfinished == [] and findings == [] and not plan.implemented
    plan = assemble_plan(
        _sketch(implementing=False, unfinished=(Unfinished(story_id="S-2", reason="x"),)),
        _batches(t1_done=False, t2_done=False),
        findings=findings,
    )
    assert plan.unfinished == [] and not plan.implemented
    assert [(f.kind, f.story) for f in findings] == [("dropped", "S-2")]


def test_reconcile_unfinished_keeps_the_first_of_a_repeated_entry() -> None:
    first = Unfinished(story_id="S-2", reason="first")
    second = Unfinished(story_id="S-2", reason="second")
    tasks = [task("t2", stories=["S-2"], done=False)]
    out = reconcile_unfinished([first, second], tasks, implementing=True)
    assert out.entries == [first]
    assert out.supplied == [] and out.dropped == []
    assert [f.kind for f in out.findings] == ["repeated"]


async def test_the_engine_records_one_reconciled_event(tmp_path: Path) -> None:
    """Through `author_in_segments` with the plan spec: the plan assembles and the repair is traced."""
    settings = _settings(tmp_path / "engine")
    agent = StubAgent(
        [
            _sketch(unfinished=()),
            TaskDetails(tasks=[task("t1", stories=["S-1"], done=True, steps=[])]),
            TaskDetails(tasks=[task("t2", stories=["S-2"], done=False, steps=[])]),
        ]
    )
    led = _led(tmp_path, "led-engine")
    plan = await author_in_segments(
        agent, PLAN_SEGMENTS, "brief", size=1, ledger=led, settings=settings
    )
    assert isinstance(plan, TaskPlan)
    assert [e.story_id for e in plan.unfinished] == ["S-2"]
    events = _segment_events(led)
    assert [e["phase"] for e in events] == [SEGMENT_DONE, SEGMENT_DONE, SEGMENT_RECONCILED]
    reconciled = events[-1]
    assert reconciled["role"] == PLAN_SEGMENTS.role
    assert reconciled["supplied"] == ["S-2"] and reconciled["dropped"] == []
    assert len(reconciled["findings"]) == 1 and "S-2" in reconciled["findings"][0]

    # Nothing to reconcile: no event.
    agent = StubAgent(
        [
            _sketch(unfinished=(Unfinished(story_id="S-2", reason="budget"),)),
            TaskDetails(tasks=[task("t1", stories=["S-1"], done=True, steps=[])]),
            TaskDetails(tasks=[task("t2", stories=["S-2"], done=False, steps=[])]),
        ]
    )
    led = _led(tmp_path, "led-quiet")
    await author_in_segments(agent, PLAN_SEGMENTS, "brief", size=1, ledger=led, settings=settings)
    assert [e["phase"] for e in _segment_events(led)] == [SEGMENT_DONE, SEGMENT_DONE]


async def test_exit_criteria_segment_plan_account_reconciled(tmp_path: Path) -> None:
    # --- 1. missing entry supplied ---------------------------------------------------------------------------
    findings: list[AccountRepair] = []
    plan = assemble_plan(_sketch(), _batches(t2_done=False), findings=findings)
    assert [e.story_id for e in plan.unfinished] == ["S-2"], "criterion 1"
    assert plan.unfinished[0].reason == ASSEMBLY_SUPPLIED_REASON.format(story="S-2")
    assert [(f.kind, f.story) for f in findings] == [("supplied", "S-2")]

    # --- 2. surplus entry dropped ----------------------------------------------------------------------------
    findings = []
    plan = assemble_plan(
        _sketch(unfinished=(Unfinished(story_id="S-2", reason="budget"),)),
        _batches(t2_done=True),
        findings=findings,
    )
    assert plan.unfinished == [] and [(f.kind, f.story) for f in findings] == [("dropped", "S-2")]

    # --- 3. agreement untouched; round-trip byte-equal ------------------------------------------------------
    entry = Unfinished(story_id="S-2", reason="budget")
    findings = []
    plan = assemble_plan(_sketch(unfinished=(entry,)), _batches(t2_done=False), findings=findings)
    assert plan.unfinished == [entry] and findings == [], "criterion 3"
    again = assemble_plan(_plan_sketch_of(plan), [[t] for t in plan.tasks], findings=findings)
    assert again.model_dump_json() == plan.model_dump_json() and findings == []

    # --- 4. plan-only: an entry is dropped, not refused ------------------------------------------------------
    findings = []
    plan = assemble_plan(
        _sketch(implementing=False), _batches(t1_done=False, t2_done=False), findings=findings
    )
    assert plan.unfinished == [] and findings == [], "criterion 4"
    plan = assemble_plan(
        _sketch(implementing=False, unfinished=(entry,)),
        _batches(t1_done=False, t2_done=False),
        findings=findings,
    )
    assert plan.unfinished == [] and [(f.kind, f.story) for f in findings] == [("dropped", "S-2")]

    # --- 5. the engine: one `reconciled` event, none when there is nothing to reconcile ---------------------
    settings = _settings(tmp_path / "c5")
    agent = StubAgent(
        [
            _sketch(),
            TaskDetails(tasks=[task("t1", stories=["S-1"], done=True, steps=[])]),
            TaskDetails(tasks=[task("t2", stories=["S-2"], done=False, steps=[])]),
        ]
    )
    led = _led(tmp_path, "led-c5")
    plan = await author_in_segments(
        agent, PLAN_SEGMENTS, "brief", size=1, ledger=led, settings=settings
    )
    assert [e.story_id for e in plan.unfinished] == ["S-2"]
    events = _segment_events(led)
    assert [e["phase"] for e in events] == [SEGMENT_DONE, SEGMENT_DONE, SEGMENT_RECONCILED]
    assert events[-1]["supplied"] == ["S-2"] and events[-1]["dropped"] == []
    agent = StubAgent(
        [
            _sketch(unfinished=(entry,)),
            TaskDetails(tasks=[task("t1", stories=["S-1"], done=True, steps=[])]),
            TaskDetails(tasks=[task("t2", stories=["S-2"], done=False, steps=[])]),
        ]
    )
    led = _led(tmp_path, "led-c5b")
    await author_in_segments(agent, PLAN_SEGMENTS, "brief", size=1, ledger=led, settings=settings)
    assert SEGMENT_RECONCILED not in [e["phase"] for e in _segment_events(led)], "criterion 5"

    # --- 6. the documents -----------------------------------------------------------------------------------
    for name in DOCS:
        if name == "docs/operator-guide.md":
            continue
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "reconciled" in text, f"criterion 6: {name} names the phase"


# --- a plan-only sketch that names stories is reconciled too ---------------------------------------------
#
# A sketch with `implementation` None, `unfinished` [S-5] and every detail task unticked is a plan-only
# account that names a story. The same sketch with an empty list is accepted, and the merge writes S-5's
# entry itself. The ticks are the authority: the entries are dropped, the sketch's reason survives as a
# finding, the merge supplies the entry.

S5_REASON = (
    "S-5 is not started: the cross-company trip search needs the company-scoped fare lookups S-4 is "
    "still writing in ts-common; one field was renamed and the four travel modules still build."
)


def _t0413_tasks() -> list[Any]:
    """21 tasks, every one citing S-5, none ticked."""
    return [task(str(n), stories=["S-5"], done=False, steps=[]) for n in range(1, 22)]


def _t0413_sketch(*entries: Unfinished) -> Any:
    """The refused shape: the 21 skeletons, no implementation, the account as given."""
    sketch = plan_sketch(*(task_skeleton(str(n), "S-5") for n in range(1, 22)))
    return sketch.model_copy(update={"implementation": None, "unfinished": list(entries)})


def _t0413_batches() -> list[list[Any]]:
    """Seven batches of three, as `group` cuts 21 skeletons at the default batch size."""
    tasks = _t0413_tasks()
    return [tasks[i : i + 3] for i in range(0, 21, 3)]


def _sibling_s4() -> TaskPlan:
    """An implementing sibling: S-4, one task, ticked, the implementation attached."""
    return TaskPlan(
        markdown="## Overview\n\nS-4 built.\n",
        tasks=[task("s4-1", stories=["S-4"], done=True)],
        guidance=GUIDANCE,
        blast_radius=BLAST_RADIUS,
        implementation=IMPL,
        unfinished=[],
    )


def test_a_plan_only_sketch_that_names_stories_is_dropped_with_its_reason_kept() -> None:
    entry = Unfinished(story_id="S-5", reason=S5_REASON)
    out = reconcile_unfinished([entry], _t0413_tasks(), implementing=False)
    assert out.entries == [] and out.dropped == ["S-5"] and out.supplied == []
    [finding] = out.findings
    assert finding.kind == "dropped" and finding.story == "S-5"
    assert finding.text == PLAN_ONLY_DROPPED_FINDING.format(story="S-5", reason=S5_REASON)
    assert S5_REASON in finding.text, "the sketch's own account survives in the record"
    assert "no implementation" in finding.text and "plan-only" in finding.text
    assert "merge" in finding.text, "the reader is told who writes the entry instead"


def test_a_plan_only_sketch_with_no_entries_is_untouched() -> None:
    out = reconcile_unfinished([], _t0413_tasks(), implementing=False)
    assert (out.entries, out.supplied, out.dropped, out.findings) == ([], [], [], [])
    findings: list[AccountRepair] = []
    plan = assemble_plan(_t0413_sketch(), _t0413_batches(), findings=findings)
    assert plan.unfinished == [] and not plan.implemented and findings == []


def test_a_plan_only_story_named_twice_gets_one_finding_with_its_first_reason() -> None:
    out = reconcile_unfinished(
        [
            Unfinished(story_id="S-5", reason="first"),
            Unfinished(story_id="S-6", reason="sixth"),
            Unfinished(story_id="S-5", reason="second"),
        ],
        _t0413_tasks(),
        implementing=False,
    )
    assert out.entries == [] and out.dropped == ["S-5", "S-6"] and out.supplied == []
    assert [(f.kind, f.story) for f in out.findings] == [("dropped", "S-5"), ("dropped", "S-6")]
    assert "first" in out.findings[0].text and "second" not in out.findings[0].text
    assert "sixth" in out.findings[1].text


def test_a_long_plan_only_reason_is_cut_with_an_ellipsis() -> None:
    assert REASON_EXCERPT_CHARS == 300
    head = "x" * (REASON_EXCERPT_CHARS - 1)
    reason = head + "E" + "y" * 100
    out = reconcile_unfinished(
        [Unfinished(story_id="S-5", reason=reason)], _t0413_tasks(), implementing=False
    )
    [finding] = out.findings
    assert head + "E\u2026" in finding.text and "y" * 100 not in finding.text
    short = reconcile_unfinished(
        [Unfinished(story_id="S-5", reason="x" * REASON_EXCERPT_CHARS)],
        _t0413_tasks(),
        implementing=False,
    )
    assert "\u2026" not in short.findings[0].text, "a reason at the limit is not cut"


def test_the_t0413_shape_assembles_as_a_plan_only_plan() -> None:
    entry = Unfinished(story_id="S-5", reason=S5_REASON)
    sketch = _t0413_sketch(entry)
    batches = _t0413_batches()
    # The premise: handed to the validator as-is, this is refused.
    with pytest.raises(ValueError, match="plan-only run builds nothing"):
        TaskPlan(
            markdown=sketch.markdown,
            tasks=[t for b in batches for t in b],
            guidance=sketch.guidance,
            blast_radius=sketch.blast_radius,
            implementation=None,
            unfinished=[entry],
        )
    findings: list[AccountRepair] = []
    plan = assemble_plan(sketch, batches, findings=findings)
    assert isinstance(plan, TaskPlan) and plan.implemented is False
    assert plan.unfinished == [] and len(plan.tasks) == 21
    assert not any(t.done for t in plan.tasks)
    assert [(f.kind, f.story) for f in findings] == [("dropped", "S-5")]
    assert S5_REASON in findings[0].text


def test_the_t0413_shape_merged_beside_an_implementing_sibling_names_the_story_once() -> None:
    """The merge's first documented case writes the entry the child could not."""
    plan5 = assemble_plan(
        _t0413_sketch(Unfinished(story_id="S-5", reason=S5_REASON)), _t0413_batches()
    )
    assert plan5.unfinished == [] and not plan5.implemented
    merged = merge_task_plans({"S-4": _sibling_s4(), "S-5": plan5}, ["S-4", "S-5"])
    assert merged.plan.implemented is True
    assert [e.story_id for e in merged.plan.unfinished] == ["S-5"]
    assert merged.plan.unfinished[0].reason == _SUPPLIED_REASON.format(story="S-5")
    assert sum(1 for f in merged.findings if "S-5" in f and "supplied" in f) == 1, merged.findings


async def test_the_engine_records_a_dropped_only_reconciliation(tmp_path: Path) -> None:
    """Through `author_in_segments`: seven batches, then one `reconciled` event carrying only `dropped`."""
    settings = _settings(tmp_path / "engine-t0413")
    agent = StubAgent(
        [
            _t0413_sketch(Unfinished(story_id="S-5", reason=S5_REASON)),
            *(TaskDetails(tasks=batch) for batch in _t0413_batches()),
        ]
    )
    led = _led(tmp_path, "led-t0413")
    plan = await author_in_segments(
        agent, PLAN_SEGMENTS, "brief", size=3, ledger=led, settings=settings
    )
    assert isinstance(plan, TaskPlan) and plan.unfinished == [] and not plan.implemented
    events = _segment_events(led)
    assert [e["phase"] for e in events] == [SEGMENT_DONE] * 7 + [SEGMENT_RECONCILED]
    reconciled = events[-1]
    assert reconciled["role"] == PLAN_SEGMENTS.role
    assert reconciled["dropped"] == ["S-5"] and reconciled["supplied"] == []
    assert len(reconciled["findings"]) == 1 and S5_REASON in reconciled["findings"][0]


async def test_exit_criteria_plan_only_account_reconciled(tmp_path: Path) -> None:
    entry = Unfinished(story_id="S-5", reason=S5_REASON)

    # --- 1. the shape assembles: plan-only, no entries, one dropped finding with the reason ------------------
    findings: list[AccountRepair] = []
    plan5 = assemble_plan(_t0413_sketch(entry), _t0413_batches(), findings=findings)
    assert plan5.unfinished == [] and plan5.implemented is False, "criterion 1"
    assert [(f.kind, f.story) for f in findings] == [("dropped", "S-5")]
    assert S5_REASON in findings[0].text

    # --- 2. merged beside an implementing sibling, the account names S-5 once, the merge's reason ----------
    merged = merge_task_plans({"S-4": _sibling_s4(), "S-5": plan5}, ["S-4", "S-5"])
    assert [e.story_id for e in merged.plan.unfinished] == ["S-5"], "criterion 2"
    assert merged.plan.unfinished[0].reason == _SUPPLIED_REASON.format(story="S-5")
    assert sum(1 for f in merged.findings if "S-5" in f and "supplied" in f) == 1

    # --- 3. the engine: one reconciled event, dropped only ------------------------------------------------
    settings = _settings(tmp_path / "c3")
    agent = StubAgent(
        [_t0413_sketch(entry), *(TaskDetails(tasks=batch) for batch in _t0413_batches())]
    )
    led = _led(tmp_path, "led-c3")
    await author_in_segments(agent, PLAN_SEGMENTS, "brief", size=3, ledger=led, settings=settings)
    events = _segment_events(led)
    assert [e["phase"] for e in events][-1] == SEGMENT_RECONCILED, "criterion 3"
    assert events[-1]["dropped"] == ["S-5"] and events[-1]["supplied"] == []

    # --- 4. nothing to reconcile: no finding, no event; the implementing cases unchanged ---------------------
    findings = []
    plan = assemble_plan(_t0413_sketch(), _t0413_batches(), findings=findings)
    assert plan.unfinished == [] and findings == [], "criterion 4"
    agent = StubAgent([_t0413_sketch(), *(TaskDetails(tasks=b) for b in _t0413_batches())])
    led = _led(tmp_path, "led-c4")
    await author_in_segments(agent, PLAN_SEGMENTS, "brief", size=3, ledger=led, settings=settings)
    assert SEGMENT_RECONCILED not in [e["phase"] for e in _segment_events(led)]
    findings = []
    plan = assemble_plan(_sketch(), _batches(t2_done=False), findings=findings)
    assert [e.story_id for e in plan.unfinished] == ["S-2"]
    assert plan.unfinished[0].reason == ASSEMBLY_SUPPLIED_REASON.format(story="S-2")
    findings = []
    plan = assemble_plan(
        _sketch(unfinished=(Unfinished(story_id="S-2", reason="budget"),)),
        _batches(t2_done=True),
        findings=findings,
    )
    assert plan.unfinished == [] and [(f.kind, f.story) for f in findings] == [("dropped", "S-2")]

    # --- 5. the documents -----------------------------------------------------------------------------------
    for name in DOCS:
        if name == "docs/operator-guide.md":
            continue
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "reconciled" in text, f"criterion 5: {name} names the phase"
