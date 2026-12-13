"""`nodes/delivery.py`: the pure schedule and the pure account.

Two functions, no ledger, no model, no raise. The schedule tests fix the layering (independent, chained,
diamond), the design-order ties, two pathologies (an undeclared dependency, a cycle ->
one last level plus a finding) and the two left to the `partition_stories` precedent (a self-dependency
dropped, a duplicate id placed once). The account tests fix the three verdicts, `prefix`, `stopped_at`,
the reason join and the unattributed tasks.

The one sweep test reads the recorded designs through `tests/harness/recorded_runs.py` (the only test
code allowed to touch the runs directory) and asserts the fan-out-readiness property:
`waves[0]` is exactly `partition_stories(...).wave` on every design whose schedule has no findings. What
it counts it measures; the only count it asserts is non-vacuity.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent.contracts import Deviation, Implementation, Task, TaskPlan, Unfinished
from autonomous_agent.nodes.delivery import (
    BUILT,
    DELIVERY_ACCOUNT_KEY,
    DELIVERY_KEY,
    NOT_BUILT,
    PARTIAL,
    SCOPE_EVERY_STORY,
    DeliveryAccount,
    DeliverySchedule,
    delivery_account,
    delivery_schedule,
)
from autonomous_agent.nodes.dev_pool import partition_stories
from tests.harness.recorded_runs import measure, sweep, sweep_designs
from tests.unit.test_design_gate import design, story
from tests.unit.test_task_gate import BLAST_RADIUS, GUIDANCE

# --- fixtures ------------------------------------------------------------------------------------


def _task(tid: str, stories: list[str] | None = None, *, done: bool = False) -> Task:
    return Task(
        id=tid,
        title=f"do {tid}",
        requirement_ids=["R-1"],
        story_ids=[] if stories is None else stories,
        steps=["s"],
        done=done,
    )


def _plan(
    *tasks: Task,
    unfinished: list[Unfinished] | None = None,
    deviations: list[Deviation] | None = None,
) -> TaskPlan:
    """A valid plan: implementing iff any task is done, with the entries the validator then requires."""
    implementing = any(t.done for t in tasks)
    if unfinished is None and implementing:
        undone = list(dict.fromkeys(s for t in tasks if not t.done for s in t.story_ids))
        unfinished = [Unfinished(story_id=s, reason=f"budget ran out before {s}") for s in undone]
    return TaskPlan(
        markdown="# Tasks\n\n- [ ] T-1\n",
        tasks=list(tasks),
        guidance=GUIDANCE,
        blast_radius=BLAST_RADIUS,
        implementation=(
            Implementation(
                requirement_ids=["R-1"], tests_added=["tests/test_a.py"], test_command="pytest -q"
            )
            if implementing
            else None
        ),
        unfinished=unfinished or [],
        deviations=deviations or [],
    )


def _schedule(*order: str) -> DeliverySchedule:
    return DeliverySchedule(
        scope=SCOPE_EVERY_STORY, order=list(order), waves=[list(order)], findings=[]
    )


def _flatten(waves: list[list[str]]) -> list[str]:
    return [sid for wave in waves for sid in wave]


# --- the schedule --------------------------------------------------------------------------------


def test_the_constants_are_the_spec_literals() -> None:
    assert DELIVERY_KEY == "delivery"
    assert DELIVERY_ACCOUNT_KEY == "delivery_account"
    assert SCOPE_EVERY_STORY == "every story"
    assert (BUILT, PARTIAL, NOT_BUILT) == ("built", "partial", "not_built")


def test_independent_stories_form_one_wave_in_design_order() -> None:
    schedule = delivery_schedule(design(story("S-2"), story("S-1"), story("S-3")))
    assert schedule.waves == [["S-2", "S-1", "S-3"]]
    assert schedule.order == ["S-2", "S-1", "S-3"]
    assert schedule.findings == []


def test_a_chain_forms_one_wave_per_story() -> None:
    schedule = delivery_schedule(design(story("S-3", ["S-2"]), story("S-2", ["S-1"]), story("S-1")))
    assert schedule.waves == [["S-1"], ["S-2"], ["S-3"]]
    assert schedule.order == ["S-1", "S-2", "S-3"]


def test_a_diamond_forms_three_waves_and_order_is_the_flattened_waves() -> None:
    schedule = delivery_schedule(
        design(
            story("S-1"),
            story("S-2", ["S-1"]),
            story("S-3", ["S-1"]),
            story("S-4", ["S-2", "S-3"]),
        )
    )
    assert schedule.waves == [["S-1"], ["S-2", "S-3"], ["S-4"]]
    assert schedule.order == _flatten(schedule.waves)


def test_ties_inside_a_wave_keep_the_designs_order() -> None:
    schedule = delivery_schedule(
        design(story("S-1"), story("S-9", ["S-1"]), story("S-2", ["S-1"]), story("S-5", ["S-1"]))
    )
    assert schedule.waves[1] == ["S-9", "S-2", "S-5"]


def test_an_unknown_dependency_puts_the_story_in_a_last_level_with_a_finding() -> None:
    schedule = delivery_schedule(
        design(story("S-1"), story("S-7", ["S-99"]), story("S-2", ["S-1"]), story("S-8", ["S-7"]))
    )
    # S-7 cannot be placed, and S-8 waits on it, so both are the last level, in design order.
    assert schedule.waves == [["S-1"], ["S-2"], ["S-7", "S-8"]]
    assert schedule.order == ["S-1", "S-2", "S-7", "S-8"]
    assert "S-7 depends on S-99, which the design does not declare" in schedule.findings
    assert len(schedule.findings) == 1, schedule.findings


def test_a_cycle_puts_its_members_in_the_last_level_with_a_finding() -> None:
    schedule = delivery_schedule(
        design(story("S-1"), story("S-3", ["S-5"]), story("S-4", ["S-1"]), story("S-5", ["S-3"]))
    )
    assert schedule.waves == [["S-1"], ["S-4"], ["S-3", "S-5"]]
    assert "S-3, S-5 form a cycle" in schedule.findings
    assert len(schedule.findings) == 1, schedule.findings


def test_a_self_dependency_is_dropped_with_a_finding_and_the_story_keeps_its_place() -> None:
    schedule = delivery_schedule(design(story("S-1", ["S-1"]), story("S-2", ["S-1"])))
    assert schedule.waves == [["S-1"], ["S-2"]]
    assert schedule.findings == ["S-1 depends on itself; the dependency is dropped"]


def test_a_duplicate_story_id_is_placed_once_with_a_finding() -> None:
    schedule = delivery_schedule(design(story("S-1"), story("S-1"), story("S-2", ["S-1"])))
    assert schedule.order == ["S-1", "S-2"]
    assert len(schedule.findings) == 1
    assert "S-1" in schedule.findings[0] and "more than once" in schedule.findings[0]


def test_the_schedule_never_raises_and_round_trips_through_a_dict() -> None:
    garbage = SimpleNamespace(
        stories=[
            SimpleNamespace(id="S-1", depends_on=None),
            SimpleNamespace(id="", depends_on=["S-1"]),
            SimpleNamespace(id="S-2", depends_on=[3, None, "S-1"]),
            "not a story",
        ]
    )
    schedule = delivery_schedule(garbage)  # type: ignore[arg-type]
    assert schedule.order == ["S-1", "S-2"]
    assert schedule.waves == [["S-1"], ["S-2"]]
    # Four pathologies, four findings, no raise: the empty id, the two non-string dependencies, the
    # object that is not a story.
    assert len(schedule.findings) == 4, schedule.findings
    as_dict = schedule.as_dict()
    json.dumps(as_dict)
    assert DeliverySchedule.from_dict(as_dict) == schedule
    # A ledger that holds nothing usable still yields a schedule, empty and saying nothing false.
    empty = DeliverySchedule.from_dict({"order": "S-1", "waves": None})
    assert empty.order == [] and empty.waves == []
    assert DeliverySchedule.from_dict(None).scope == SCOPE_EVERY_STORY  # type: ignore[arg-type]
    assert delivery_schedule(None).order == []  # type: ignore[arg-type]


def test_the_scope_is_the_literal_every_story() -> None:
    schedule = delivery_schedule(design(story("S-1")))
    assert schedule.scope == SCOPE_EVERY_STORY
    assert schedule.as_dict() == {
        "scope": "every story",
        "order": ["S-1"],
        "waves": [["S-1"]],
        "findings": [],
    }


@sweep("designs")
def test_the_first_wave_equals_partition_stories_wave_on_every_recorded_design_without_findings() -> (
    None
):
    """The fan-out-readiness property: `waves[0]` is the single wave `dev_pool.partition_stories`
    already computes, on every recorded design whose schedule has no findings; and `order` is a
    permutation of the distinct story ids on every design. Counted, never asserted as a figure."""
    checked = 0
    with_findings = 0
    for record in sweep_designs():
        stories_raw = (record.payload or {}).get("stories") if record.payload else None
        if not isinstance(stories_raw, list):
            continue
        stories = [
            SimpleNamespace(id=s.get("id"), depends_on=s.get("depends_on"))
            for s in stories_raw
            if isinstance(s, dict)
        ]
        schedule = delivery_schedule(SimpleNamespace(stories=stories))  # type: ignore[arg-type]
        ids = list(dict.fromkeys(str(s.id) for s in stories if s.id))
        assert sorted(schedule.order) == sorted(ids), record.path
        assert schedule.order == _flatten(schedule.waves), record.path
        if schedule.findings:
            with_findings += 1
            continue
        assert schedule.waves[0] == partition_stories(stories).wave, record.path
        checked += 1
    note = measure(
        "delivery schedules", designs=checked + with_findings, with_findings=with_findings
    )
    assert checked + with_findings, note


# --- the account ---------------------------------------------------------------------------------


def test_verdicts_built_partial_and_not_built_from_the_ticks() -> None:
    plan = _plan(
        _task("1", ["S-1"], done=True),
        _task("2", ["S-1"], done=True),
        _task("3", ["S-2"], done=True),
        _task("4", ["S-2"]),
        _task("5", ["S-3"]),
    )
    account = delivery_account(plan, _schedule("S-1", "S-2", "S-3"))
    assert [(v.story_id, v.verdict, v.tasks_done, v.tasks_total) for v in account.stories] == [
        ("S-1", BUILT, 2, 2),
        ("S-2", PARTIAL, 1, 2),
        ("S-3", NOT_BUILT, 0, 1),
    ]
    assert (account.built, account.partial, account.not_built) == (1, 1, 1)
    assert (account.tasks_done, account.tasks_total) == (3, 5)
    assert not account.complete


def test_a_story_with_no_task_is_not_built() -> None:
    plan = _plan(_task("1", ["S-1"], done=True))
    account = delivery_account(plan, _schedule("S-1", "S-2"))
    assert account.stories[1].verdict == NOT_BUILT
    assert (account.stories[1].tasks_done, account.stories[1].tasks_total) == (0, 0)
    assert account.not_built == 1


def test_prefix_and_stopped_at_for_an_in_order_stop() -> None:
    plan = _plan(
        _task("1", ["S-1"], done=True), _task("2", ["S-2"], done=True), _task("3", ["S-3"])
    )
    account = delivery_account(plan, _schedule("S-1", "S-2", "S-3", "S-4"))
    assert account.prefix is True
    assert account.stopped_at == "S-3"


def test_a_built_story_after_an_unfinished_one_is_not_a_prefix() -> None:
    plan = _plan(
        _task("1", ["S-1"], done=True), _task("2", ["S-2"]), _task("3", ["S-3"], done=True)
    )
    account = delivery_account(plan, _schedule("S-1", "S-2", "S-3"))
    assert account.prefix is False
    assert account.stopped_at == "S-2"
    assert (account.built, account.not_built) == (2, 1)


def test_a_complete_plan_has_no_stopped_at_and_is_complete() -> None:
    plan = _plan(_task("1", ["S-1"], done=True), _task("2", ["S-2"], done=True))
    account = delivery_account(plan, _schedule("S-1", "S-2"))
    assert account.complete is True
    assert account.stopped_at == ""
    assert account.prefix is True
    assert (account.built, account.partial, account.not_built) == (2, 0, 0)


def test_the_reason_comes_from_the_unfinished_entry_and_is_empty_when_built() -> None:
    plan = _plan(
        _task("1", ["S-1"], done=True),
        _task("2", ["S-2"]),
        unfinished=[Unfinished(story_id="S-2", reason="blocked: the schema migration failed")],
    )
    account = delivery_account(plan, _schedule("S-1", "S-2"))
    assert account.stories[0].reason == ""
    assert account.stories[1].reason == "blocked: the schema migration failed"


def test_unattributed_tasks_and_the_deviation_count() -> None:
    plan = _plan(
        _task("1", ["S-1"], done=True),
        _task("2", [], done=False),
        _task("3", []),
        deviations=[
            Deviation(design_said="GET /a", built="GET /b", why="the caller reads /b"),
            Deviation(design_said="int", built="long", why="overflow"),
        ],
    )
    account = delivery_account(plan, _schedule("S-1"))
    assert account.unattributed_tasks == ["2", "3"]
    assert account.deviations == 2
    # The unattributed tasks still count in the totals: nothing built is hidden by having no story.
    assert (account.tasks_done, account.tasks_total) == (1, 3)
    assert account.built == 1 and account.complete is True


def test_a_plan_only_plan_is_accounted_as_nothing_built() -> None:
    plan = _plan(_task("1", ["S-1"]), _task("2", ["S-2"]))
    account = delivery_account(plan, _schedule("S-1", "S-2"))
    assert (account.built, account.partial, account.not_built) == (0, 0, 2)
    assert account.stopped_at == "S-1" and account.prefix is True
    assert [v.reason for v in account.stories] == ["", ""]


def test_the_account_is_json_serialisable() -> None:
    plan = _plan(_task("1", ["S-1"], done=True), _task("2", ["S-2"]))
    account = delivery_account(plan, _schedule("S-1", "S-2"))
    as_dict = account.as_dict()
    json.dumps(as_dict)
    assert set(as_dict) == {
        "stories",
        "built",
        "partial",
        "not_built",
        "tasks_done",
        "tasks_total",
        "prefix",
        "stopped_at",
        "unattributed_tasks",
        "deviations",
    }
    assert as_dict["stories"][0] == {
        "story_id": "S-1",
        "verdict": "built",
        "tasks_done": 1,
        "tasks_total": 1,
        "reason": "",
    }
    assert isinstance(account, DeliveryAccount)


@pytest.mark.parametrize("bad", [None, "plan", SimpleNamespace(tasks=None, unfinished=None)])
def test_the_account_never_raises_on_a_plan_shaped_object(bad: Any) -> None:
    account = delivery_account(bad, _schedule("S-1"))
    assert account.stories[0].verdict == NOT_BUILT
    assert account.tasks_total == 0
