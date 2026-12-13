"""Round-trip helper carries verification.

`assemble_plan` takes the plan-level `verification` from the sketch (the fourth plan-level record
beside `implementation`, `unfinished` and `deviations`), and the recorded-plan sweep in `test_segments.py`
rebuilds that sketch with `_plan_sketch_of`, which has to copy it: a recorded plan whose children
built their own modules carries a verification that is not the None-shaped default. These tests pin
the round-trip on a synthetic verified plan, so the property holds
off the box too; the recorded sweep itself stays the on-box check.
"""

from __future__ import annotations

from pathlib import Path

from autonomous_agent.contracts import Implementation, Task, TaskPlan, Verification, VerifiedRepair
from autonomous_agent.nodes.segments import DEFAULT_SEGMENT_BATCH, PLAN_SEGMENTS, assemble_plan
from tests.unit.test_segments import BLAST_RADIUS, GUIDANCE, _plan_sketch_of

GOTCHAS = Path(__file__).resolve().parents[2] / "docs" / "gotchas.md"


def _round_trip(plan: TaskPlan) -> TaskPlan:
    """Exactly what the sweep does: the sketch, the real story-grouped batches, the assembly."""
    sketch = _plan_sketch_of(plan)
    by_id = {t.id: t for t in plan.tasks}
    batches = [
        [by_id[t.id] for t in group]
        for group in PLAN_SEGMENTS.group(sketch.tasks, DEFAULT_SEGMENT_BATCH)
    ]
    return assemble_plan(sketch, batches)


def _task(ident: str, story: str) -> Task:
    return Task(
        id=ident,
        title=f"task {ident}",
        requirement_ids=["R-1"],
        story_ids=[story],
        steps=[f"do {ident}"],
        done=True,
    )


def _verification() -> Verification:
    """Non-default in every field."""
    return Verification(
        built=True,
        tests_run=20,
        tests_failed=9,
        failing=["contacts.service.ContactsServiceImplTest#testModify1"],
        repaired=[
            VerifiedRepair(
                test="contacts.service.ContactsServiceImplTest#testCreate1",
                reason="Directly covers the create path this story edits.",
                related_file="ts-contacts-service/src/main/java/contacts/service/ContactsServiceImpl.java",
            )
        ],
        module_scope=["ts-contacts-service", "ts-admin-basic-info-service"],
    )


def _verified_plan() -> TaskPlan:
    """An implementing plan (every task ticked, so `unfinished` is empty) carrying the verification above."""
    return TaskPlan(
        markdown="## Overview\n\nOne plan, built and tested by its Developer.\n",
        tasks=[_task("S-1/1", "S-1"), _task("S-1/2", "S-1"), _task("S-2/1", "S-2")],
        guidance=GUIDANCE,
        blast_radius=BLAST_RADIUS,
        implementation=Implementation(
            requirement_ids=["R-1"],
            files_modified=[
                "ts-contacts-service/src/main/java/contacts/service/ContactsServiceImpl.java"
            ],
            tests_added=["ts-contacts-service/src/test/java/contacts/service/ContactsCapTest.java"],
            test_command="mvn -o -q -pl ts-contacts-service -am test",
        ),
        verification=_verification(),
    )


def test_an_implementing_plan_with_a_verification_round_trips_byte_equal() -> None:
    """The verification comes back as it went in, not as the None-shaped default."""
    plan = _verified_plan()
    assert plan.verification.ran, "the fixture must carry a verification"
    assembled = _round_trip(plan)
    assert assembled.verification == plan.verification
    assert assembled.model_dump_json() == plan.model_dump_json()


def test_the_helper_and_the_reading_rule_are_dated() -> None:
    """gotchas.md names the pattern beside its two precedents."""
    text = GOTCHAS.read_text(encoding="utf-8")
    paragraph = next(
        (p for p in text.split("\n- **") if p.startswith("A paid run grows the unit-test corpus")),
        "",
    )
    assert paragraph, "the paid-run paragraph of docs/gotchas.md is gone"


def test_exit_criteria_round_trip_helper_carries_verification() -> None:
    """The round trip and the gotchas paragraph, in one test."""
    plan = _verified_plan()
    assembled = _round_trip(plan)
    assert assembled.model_dump_json() == plan.model_dump_json()
    for field in ("built", "tests_run", "tests_failed", "failing", "repaired", "module_scope"):
        assert getattr(assembled.verification, field) == getattr(plan.verification, field), field
    assert "\n- **A paid run grows the unit-test corpus" in GOTCHAS.read_text(encoding="utf-8")
