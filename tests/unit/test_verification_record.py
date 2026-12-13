"""Verification through the fan-out.

A child's own account of what it built and tested travels with its plan: `contracts.Verification` on
`PlanSketch` and `TaskPlan`, authored in the sketch call like `unfinished`, copied by `assemble_plan`;
`merge_task_plans` aggregates it and the fan-out record carries one per story; a `done` row's Comment shows
`built ✓ / ✗ / —` and `n repaired`; `tasks.md` gains `## Verification`; `status.md` gains the
`**Story verification:**` line; the integration pass's classification unions the children's
`verification.repaired` into `declared` and `repaired`. Nothing here verifies the claims - the gate and the
integration pass are the verdicts.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from autonomous_agent.contracts import TaskPlan, Verification, VerifiedRepair
from autonomous_agent.ledger import append_trace, read_trace
from autonomous_agent.nodes.dev_pool import (
    FAN_OUT_KEY,
    LEDGER_FAN_OUT,
    DevPool,
    _plan_comment,
    merge_task_plans,
)
from autonomous_agent.nodes.integration import build_integration
from autonomous_agent.nodes.render import render_tasks
from autonomous_agent.nodes.segments import PlanSketch, assemble_plan
from autonomous_agent.nodes.test_preflight import (
    BASELINE_KEY,
    TEST_REPAIRS_KEY,
    declared_repairs,
)
from tests.unit.test_dev_pool import slice_of
from tests.unit.test_dev_pool_node import (
    Pool,
    design_of,
    node_input,
    payload_of_result,
    plan_for,
    story_of,
)
from tests.unit.test_preflight_gate import TASK, IntegrationReport, _baseline, _Done, _Role
from tests.unit.test_segments import plan_sketch, task_skeleton
from tests.unit.test_task_gate import implementation, task
from tests.unit.test_test_repair_renderings import _ledger as _status_ledger
from tests.unit.test_test_repair_renderings import _status

REPAIR = VerifiedRepair(
    test="com.x.BarTest#b",
    reason="its class under test is in my change",
    related_file="svc/src/main/java/com/x/Foo.java",
)
VERIFIED = Verification(
    built=True,
    tests_run=5,
    tests_failed=1,
    failing=["com.x.BazTest#c"],
    repaired=[REPAIR],
    module_scope=["svc-a"],
)


def _implemented(story: str, verification: Verification | None = None) -> TaskPlan:
    plan = slice_of(
        story,
        task("1", stories=[story], reqs=["R-1"], done=True),
        impl=implementation(files_added=[f"{story}/A.java"], tests_added=[f"{story}/ATest.java"]),
    )
    return plan if verification is None else plan.model_copy(update={"verification": verification})


def test_verification_defaults_to_the_none_shape_and_every_recorded_plan_still_validates() -> None:
    """The default is "ran nothing": `built` None, zero counts, empty lists; a plan dumped before the
    field existed - no key, or `null` - validates to that shape, so every recorded `tasks.json` keeps
    loading."""
    none = Verification()
    assert none.built is None and none.tests_run == 0 and none.tests_failed == 0
    assert none.failing == [] and none.repaired == [] and none.module_scope == []
    assert none.ran is False and VERIFIED.ran is True
    assert Verification(built=False).ran is True and Verification(module_scope=["a"]).ran is True
    plan = _implemented("S-1")
    assert plan.verification == none
    dumped = plan.model_dump(mode="json")
    assert "verification" in dumped
    del dumped["verification"]
    assert TaskPlan.model_validate(dumped).verification == none
    dumped["verification"] = None
    assert TaskPlan.model_validate(dumped).verification == none
    assert (
        Verification.model_validate({"built": True, "failing": None, "repaired": None}).failing
        == []
    )
    repair = VerifiedRepair(test="A#b", reason="why")
    assert repair.related_file == ""
    assert (
        TaskPlan.model_validate(_implemented("S-1", VERIFIED).model_dump(mode="json")).verification
        == VERIFIED
    )


def test_the_sketchs_verification_is_copied_into_the_assembled_plan() -> None:
    """Like `unfinished` and `implementation`, `verification` is the sketch's: the call that did the work
    authors it, `assemble_plan` copies it, a detail batch never sees it."""
    sketch = plan_sketch(task_skeleton("1", "S-1")).model_copy(update={"verification": VERIFIED})
    assembled = assemble_plan(sketch, [[task("1", stories=["S-1"])]])
    assert assembled.verification == VERIFIED
    bare = plan_sketch(task_skeleton("1", "S-1"))
    assert bare.verification == Verification()
    assert assemble_plan(bare, [[task("1", stories=["S-1"])]]).verification == Verification()
    assert (
        PlanSketch.model_validate(
            {**bare.model_dump(mode="json"), "verification": None}
        ).verification
        == Verification()
    )


async def test_merge_aggregates_the_childrens_verification_and_records_one_per_story() -> None:
    """`built` is None when no child built, False when any reported false, else True; the counts sum;
    `failing`, `module_scope` and `repaired` are unions (repairs by test); the fan-out record carries
    each story's own verification for the gate, the backlog and the report."""
    plans = {
        "S1": _implemented("S1", VERIFIED),
        "S2": _implemented(
            "S2",
            Verification(
                built=False,
                tests_run=2,
                tests_failed=2,
                failing=["com.x.BazTest#c", "com.x.QuxTest#d"],
                repaired=[REPAIR, VerifiedRepair(test="com.x.FooTest#a", reason="r")],
                module_scope=["svc-b"],
            ),
        ),
        "S3": _implemented("S3"),
    }
    merged = merge_task_plans(plans, ["S1", "S2", "S3"])
    aggregate = merged.plan.verification
    assert aggregate.built is False
    assert aggregate.tests_run == 7 and aggregate.tests_failed == 3
    assert aggregate.failing == ["com.x.BazTest#c", "com.x.QuxTest#d"]
    assert [r.test for r in aggregate.repaired] == ["com.x.BarTest#b", "com.x.FooTest#a"]
    assert aggregate.module_scope == ["svc-a", "svc-b"]
    assert set(merged.verification) == {"S1", "S2", "S3"}
    assert merged.verification["S1"] == VERIFIED.model_dump(mode="json")
    assert merged.verification["S3"]["built"] is None
    assert (
        merge_task_plans({"S1": _implemented("S1", VERIFIED)}, ["S1"]).plan.verification.built
        is True
    )
    assert merge_task_plans({"S3": _implemented("S3")}, ["S3"]).plan.verification.built is None
    # Through the pool: the record beside the plan carries the per-story verification.
    pool = Pool(plans={"S1": plans["S1"], "S2": plans["S2"]})
    node = DevPool(pool, None)
    result = await node.invoke_async(node_input(design_of(story_of("S1"), story_of("S2"))))
    record = payload_of_result(result)[FAN_OUT_KEY]
    assert (
        record["verification"]["S1"]["built"] is True
        and record["verification"]["S2"]["built"] is False
    )
    assert record["verification"]["S2"]["repaired"][1]["test"] == "com.x.FooTest#a"


def test_the_done_rows_comment_shows_built_and_repairs() -> None:
    """`DESIGN_BACKLOG.md`'s Comment cell for a `done` row: the ticks and files, then the
    build verdict (`built ✓ / ✗ / —`) and the repairs the child declared."""
    assert (
        _plan_comment(_implemented("S1", VERIFIED))
        == "1/1 tasks ticked · 2 files · built ✓ · 1 repaired"
    )
    assert _plan_comment(
        _implemented("S1", Verification(built=False, tests_run=3, tests_failed=3))
    ) == ("1/1 tasks ticked · 2 files · built ✗")
    assert _plan_comment(_implemented("S1")) == "1/1 tasks ticked · 2 files · built —"
    assert _plan_comment(plan_for("S1")) == "0/1 tasks ticked · 0 files · built —"


def test_tasks_md_and_status_md_render_the_verification(tmp_path: Path) -> None:
    """`tasks.md` gains `## Verification` - the plan's own figures and one row per story from the fan-out
    record - and `status.md` the `**Story verification:**` line under the build line."""
    text = render_tasks(_implemented("S1", VERIFIED))
    assert "## Verification" in text
    section = text.split("## Verification", 1)[1].split("\n## ", 1)[0]
    assert (
        "**Built:** yes" in section and "**Tests run:** 5" in section and "**Failed:** 1" in section
    )
    assert "`com.x.BazTest#c`" in section and "`svc-a`" in section
    assert "`com.x.BarTest#b`" in section and "its class under test is in my change" in section
    assert "## Verification" not in render_tasks(_implemented("S1")), "the None shape says nothing"
    per_story = {
        "S1": VERIFIED.model_dump(mode="json"),
        "S2": Verification(built=False, tests_run=2, tests_failed=2).model_dump(mode="json"),
        "S3": Verification().model_dump(mode="json"),
    }
    table = render_tasks(_implemented("S1"), story_verification=per_story)
    section = table.split("## Verification", 1)[1].split("\n## ", 1)[0]
    assert "| Story | Built | Tests run | Failed | Repaired | Modules |" in section
    assert "| S1 | ✓ | 5 | 1 | 1 | `svc-a` |" in section
    assert "| S2 | ✗ | 2 | 2 | 0 | — |" in section
    assert "| S3 | — | 0 | 0 | 0 | — |" in section
    # status.md, on a fan-out: n of m stories built, k repairs declared by children.
    led = _status_ledger(tmp_path)
    led[LEDGER_FAN_OUT] = {"assigned": ["S1", "S2", "S3"], "verification": per_story}
    status = _status(
        led,
        {
            "build_ok": True,
            "compiled": True,
            "workspace_present": True,
            "tests_passed": 9,
            "tests_failed": 0,
            "status_markdown": "green",
        },
    )
    assert (
        "**Story verification:** 1 of 3 stories built and tested by their Developers · 1 repair declared by children"
        in status
    )
    # Without a fan-out: the plan's own verification, from the task gate's exit event.
    led2 = _status_ledger(tmp_path / "single")
    append_trace(
        led2,
        {
            "node": "task_gate",
            "phase": "exit",
            "tasks": [],
            "implemented": True,
            "implementation": None,
            "verification": VERIFIED.model_dump(mode="json"),
        },
    )
    status2 = _status(
        led2,
        {
            "build_ok": True,
            "compiled": True,
            "workspace_present": True,
            "tests_passed": 9,
            "tests_failed": 0,
            "status_markdown": "green",
        },
    )
    assert (
        "**Story verification:** the Developer built and tested its modules (5 tests run, 1 failed) · 1 repair declared"
        in status2
    )
    # Nothing recorded: no line.
    led3 = _status_ledger(tmp_path / "none")
    assert "**Story verification:**" not in _status(
        led3,
        {
            "build_ok": True,
            "compiled": True,
            "workspace_present": True,
            "tests_passed": 1,
            "tests_failed": 0,
            "status_markdown": "g",
        },
    )


def test_the_classification_unions_the_childrens_repairs_with_the_reports(tmp_path: Path) -> None:
    """`declared_repairs` reads the children's `verification.repaired` beside `implementation.repaired_tests`
    off the task gate's exit event, and the classification unions them with the report's `repaired_tests`
    and the surefire reading - so `baseline_repairs.declared` is the Developers' union and `repaired` the
    aggregate."""
    from autonomous_agent.config import Settings
    from autonomous_agent.ledger import new_run

    settings = Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path / "runs")})
    ledger = new_run(settings, "r1")
    workspace = Path(ledger["workspace"])
    (workspace / "svc" / "src" / "main" / "java" / "com" / "x").mkdir(parents=True)
    (workspace / "svc" / "src" / "main" / "java" / "com" / "x" / "Foo.java").write_text(
        "class Foo {}"
    )
    baseline = _baseline()
    ledger[BASELINE_KEY] = baseline.as_dict()
    append_trace(
        ledger,
        {
            "node": "task_gate",
            "phase": "exit",
            "tasks": [{"id": "T1", "done": True}],
            "implemented": True,
            "implementation": {
                "requirement_ids": ["R1"],
                "files_added": [],
                "files_modified": ["svc/src/main/java/com/x/Foo.java"],
                "tests_added": [],
                "test_command": "mvn test",
                "repaired_tests": [],
            },
            "verification": {
                "built": True,
                "tests_run": 3,
                "tests_failed": 1,
                "failing": ["com.x.BazTest#c"],
                "repaired": [
                    REPAIR.model_dump(mode="json"),
                    {"test": "com.x.FooTest#a", "reason": "r", "related_file": ""},
                ],
                "module_scope": ["svc"],
            },
        },
    )
    declared = declared_repairs(ledger)
    assert [d["test"] for d in declared] == ["com.x.BarTest#b", "com.x.FooTest#a"]
    assert declared[0]["related_file"] == "svc/src/main/java/com/x/Foo.java"
    report = IntegrationReport(
        build_ok=True,
        compiled=True,
        workspace_present=True,
        tests_passed=9,
        tests_failed=1,
        status_markdown="one left",
        baseline_failing=["com.x.BazTest#c"],
        repaired_tests=[],
    )
    # No surefire report newer than the pass: the children's repairs are what the classification knows.
    role = _Role(report, workspace=workspace, cases=None)
    node = build_integration(role, ledger, preflight=_Done(baseline))
    asyncio.run(node.invoke_async(TASK, invocation_state={}))
    repairs = ledger[TEST_REPAIRS_KEY]
    assert repairs["related"] == ["com.x.BarTest#b", "com.x.FooTest#a"]
    assert repairs["repaired"] == 2 and repairs["baseline_failing_now"] == ["com.x.BazTest#c"]
    assert [d["test"] for d in repairs["declared"]] == ["com.x.BarTest#b", "com.x.FooTest#a"]
    assert repairs["integration_report"] == "present"
    events = [e for e in read_trace(ledger) if e.get("node") == "test_repairs"]
    assert events and events[-1]["repaired"] == 2
