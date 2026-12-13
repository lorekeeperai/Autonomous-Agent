"""The merged plan of a fan-out says each thing once: one test figure per repository instead of a
sum of overlapping runs, each file listed once with a test marker, one guidance sentence when every
story used the same fallback, and a Log note that says a child built when it did.
"""

from __future__ import annotations

from pathlib import Path

from autonomous_agent.contracts import GuidanceRecord, TaskPlan, Verification
from autonomous_agent.nodes.dev_pool import (
    BUILT_NOTE,
    NOT_BUILT_NOTE,
    RETURNED_NOTE,
    DevPool,
    merge_task_plans,
)
from autonomous_agent.nodes.render import SELECTION_MARK, render_tasks
from tests.unit.test_dev_pool import slice_of
from tests.unit.test_dev_pool_node import (
    Pool,
    _ledger,
    _settings_retrying,
    design_of,
    node_input,
    plan_for,
    story_of,
)
from tests.unit.test_task_gate import implementation, task


def _built(
    story: str,
    verification: Verification | None = None,
    *,
    files: tuple[str, ...] = (),
    tests: tuple[str, ...] = (),
    guidance: GuidanceRecord | None = None,
) -> TaskPlan:
    plan = slice_of(
        story,
        task("1", stories=[story], reqs=["R-1"], done=True),
        impl=implementation(
            files_added=list(files or (f"billing-service/src/{story}.py",)),
            tests_added=list(tests or (f"billing-service/tests/test_{story}.py",)),
        ),
        guidance=guidance,
    )
    return plan if verification is None else plan.model_copy(update={"verification": verification})


def _run(
    tests_run: int, *modules: str, failed: int = 0, failing: tuple[str, ...] = ()
) -> Verification:
    return Verification(
        built=True,
        tests_run=tests_run,
        tests_failed=failed,
        failing=list(failing),
        module_scope=list(modules),
    )


def _section(text: str, heading: str) -> str:
    return text.split(heading, 1)[1].split("\n## ", 1)[0]


# --- (1) the verification header ------------------------------------------------------------------


def test_runs_of_one_repository_are_not_summed() -> None:
    plans = {
        "S1": _built("S1", _run(25, "billing-service", failed=2, failing=("a.T#one", "a.T#two"))),
        "S2": _built("S2", _run(75, "billing-service")),
        "S3": _built("S3", _run(98, "billing-service", failed=1, failing=("a.T#three",))),
    }
    merged = merge_task_plans(plans, ["S1", "S2", "S3"])
    aggregate = merged.plan.verification
    assert aggregate.tests_run == 98, "the run with the most tests, not 25 + 75 + 98"
    assert aggregate.tests_failed == 1 and aggregate.failing == ["a.T#three"]
    assert aggregate.module_scope == ["billing-service"]


def test_equal_runs_of_one_repository_keep_the_latest_story() -> None:
    plans = {
        "S1": _built("S1", _run(40, "orders", failed=3, failing=("o.T#a", "o.T#b", "o.T#c"))),
        "S2": _built("S2", _run(40, "orders")),
    }
    aggregate = merge_task_plans(plans, ["S1", "S2"]).plan.verification
    assert (aggregate.tests_run, aggregate.tests_failed, aggregate.failing) == (40, 0, [])


def test_runs_of_different_repositories_add_up_and_the_header_counts_them() -> None:
    plans = {
        "S1": _built("S1", _run(25, "scratch/billing-service")),
        "S2": _built("S2", _run(98, "scratch/billing-service/api")),
        "S3": _built("S3", _run(12, "scratch/orders")),
    }
    merged = merge_task_plans(plans, ["S1", "S2", "S3"])
    assert merged.plan.verification.tests_run == 110
    text = render_tasks(merged.plan, story_verification=merged.verification)
    section = _section(text, "## Verification")
    assert "**Tests run:** 110 across 2 repositories" in section
    # The per-story table is unchanged below the header.
    assert "| Story | Built | Tests run | Failed | Repaired | Modules |" in section
    assert "| S1 | ✓ | 25 | 0 | 0 | `scratch/billing-service` |" in section
    assert "| S2 | ✓ | 98 | 0 | 0 | `scratch/billing-service/api` |" in section
    assert "| S3 | ✓ | 12 | 0 | 0 | `scratch/orders` |" in section


def test_one_repository_reads_singular_and_a_single_plan_keeps_its_plain_figure() -> None:
    plans = {
        "S1": _built("S1", _run(25, "orders")),
        "S2": _built("S2", _run(30, "orders")),
    }
    merged = merge_task_plans(plans, ["S1", "S2"])
    section = _section(
        render_tasks(merged.plan, story_verification=merged.verification), "## Verification"
    )
    assert "**Tests run:** 30 across 1 repository ·" in section
    alone = _section(render_tasks(_built("S1", _run(25, "orders"))), "## Verification")
    assert "**Tests run:** 25 ·" in alone and "across" not in alone


def test_a_story_that_names_no_module_is_placed_by_the_repository_it_wrote_in() -> None:
    plans = {
        "S1": _built(
            "S1", _run(20), files=("billing-service/a.py",), tests=("billing-service/t.py",)
        ),
        "S2": _built(
            "S2", _run(31), files=("billing-service/b.py",), tests=("billing-service/u.py",)
        ),
        "S3": _built("S3", _run(7), files=("orders/c.py",), tests=("orders/v.py",)),
    }
    merged = merge_task_plans(plans, ["S1", "S2", "S3"])
    assert merged.plan.verification.tests_run == 38
    assert merged.plan.verification.module_scope == ["billing-service", "orders"]
    section = _section(
        render_tasks(merged.plan, story_verification=merged.verification), "## Verification"
    )
    assert "**Tests run:** 38 across 2 repositories" in section


def test_a_selection_is_marked_in_its_row_and_loses_to_a_whole_suite_run() -> None:
    plans = {
        "S1": _built("S1", _run(60, "orders")),
        "S2": _built("S2", _run(90, f"orders {SELECTION_MARK}")),
        "S3": _built("S3", _run(4, "billing-service", "selection")),
    }
    merged = merge_task_plans(plans, ["S1", "S2", "S3"])
    assert merged.plan.verification.tests_run == 64, "60 of orders' whole suite, 4 of billing"
    section = _section(
        render_tasks(merged.plan, story_verification=merged.verification), "## Verification"
    )
    assert "**Tests run:** 64 across 2 repositories" in section
    assert "| S1 | ✓ | 60 | 0 |" in section
    assert f"| S2 | ✓ | 90 {SELECTION_MARK} | 0 |" in section
    assert f"| S3 | ✓ | 4 {SELECTION_MARK} | 0 |" in section


# --- (2) each file once ---------------------------------------------------------------------------


def test_each_file_is_listed_once_with_a_test_marker() -> None:
    plan = slice_of(
        "S1",
        task("1", stories=["S1"], reqs=["R-1"], done=True),
        impl=implementation(
            files_added=["billing-service/app/store.py", "billing-service/tests/test_store.py"],
            files_modified=["billing-service/app/main.py", "billing-service/tests/test_main.py"],
            tests_added=[
                "billing-service/tests/test_store.py",
                "billing-service/tests/test_main.py::test_route",
                "billing-service/tests/test_only_here.py",
            ],
        ),
    )
    section = _section(render_tasks(plan), "## Implementation")
    assert "Tests added" not in section
    lines = section.splitlines()
    assert "- billing-service/app/store.py" in lines
    assert "- billing-service/tests/test_store.py (test)" in lines
    assert "- billing-service/app/main.py" in lines
    assert "- billing-service/tests/test_main.py (test)" in lines
    # A test file named nowhere else is still listed, once, as added.
    added = section.split("**Files added:**", 1)[1].split("**Files modified:**", 1)[0]
    assert "- billing-service/tests/test_only_here.py (test)" in added.splitlines()
    for path in ("test_store.py", "test_main.py", "test_only_here.py", "store.py", "main.py"):
        assert sum(1 for line in lines if line.startswith("- ") and f"/{path}" in line) == 1
    assert plan.implementation is not None and len(plan.implementation.tests_added) == 3


# --- (3) one guidance sentence --------------------------------------------------------------------


def _fallback(summary: str, file: str = "steering/developer.md") -> GuidanceRecord:
    return GuidanceRecord(
        queries=["coding standards"],
        sources=[],
        fallback_used=True,
        fallback_file=file,
        summary=summary,
    )


def test_the_same_fallback_is_said_once_followed_by_the_story_ids() -> None:
    plans = {
        story: _built(story, guidance=_fallback(f"{story} found nothing and fell back"))
        for story in ("S1", "S2", "S3")
    }
    summary = merge_task_plans(plans, ["S1", "S2", "S3"]).plan.guidance.summary
    assert summary == (
        "All 3 of this run's per-story plans fell back to the steering file "
        "`steering/developer.md`: `S1`, `S2`, `S3`. "
        "Composed by the pipeline from each story's own record."
    )
    text = render_tasks(merge_task_plans(plans, ["S1", "S2", "S3"]).plan)
    assert _section(text, "## Guidance").count("fell back") == 1


def test_different_fallbacks_and_a_mixed_run_keep_each_storys_own_sentence() -> None:
    two_files = {
        "S1": _built("S1", guidance=_fallback("first", "steering/a.md")),
        "S2": _built("S2", guidance=_fallback("second", "steering/b.md")),
    }
    summary = merge_task_plans(two_files, ["S1", "S2"]).plan.guidance.summary
    assert "`S1`: first" in summary and "`S2`: second" in summary
    mixed = {"S1": _built("S1"), "S2": _built("S2", guidance=_fallback("second"))}
    summary = merge_task_plans(mixed, ["S1", "S2"]).plan.guidance.summary
    assert "1 fell back to the steering file." in summary and "`S2`: second" in summary


# --- (4) the Log note -----------------------------------------------------------------------------


def _log(ledger: object, story: str) -> str:
    return (Path(ledger["run_dir"]) / "design_tasks" / f"{story}.md").read_text(  # type: ignore[index]
        encoding="utf-8"
    )


async def test_a_child_that_built_is_logged_as_built_and_reported(tmp_path: Path) -> None:
    assert BUILT_NOTE == "the child built and reported"
    assert RETURNED_NOTE == "the child returned a plan"
    ledger = _ledger(tmp_path)
    node = DevPool(
        Pool(plans={"S1": _built("S1")}),
        ledger,
        settings=_settings_retrying(0, implement_code=True),
    )
    await node.invoke_async(node_input(design_of(story_of("S1"))))
    log = _log(ledger, "S1")
    assert "— done — the child built and reported" in log
    assert "returned a plan" not in log


async def test_a_child_that_built_nothing_is_still_logged_as_a_returned_plan(
    tmp_path: Path,
) -> None:
    plan_only = _ledger(tmp_path / "plan-only")
    node = DevPool(
        Pool(plans={"S1": plan_for("S1")}),
        plan_only,
        settings=_settings_retrying(0, implement_code=False),
    )
    await node.invoke_async(node_input(design_of(story_of("S1"))))
    log = _log(plan_only, "S1")
    assert "— done — the child returned a plan" in log and "built and reported" not in log

    implementing = _ledger(tmp_path / "implementing")
    node = DevPool(
        Pool(plans={"S1": plan_for("S1")}),
        implementing,
        settings=_settings_retrying(0, implement_code=True),
    )
    await node.invoke_async(node_input(design_of(story_of("S1"))))
    log = _log(implementing, "S1")
    assert f"— not-built — {NOT_BUILT_NOTE}" in log and "built and reported" not in log
