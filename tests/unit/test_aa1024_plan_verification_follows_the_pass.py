"""`tasks.md` is re-issued at run end with the integration pass's result per repository, and the
status page lists each file of the implementation once.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autonomous_agent.config import Settings
from autonomous_agent.contracts import Verification
from autonomous_agent.ledger import RunLedger, append_trace, new_run, read_trace, write_artifact
from autonomous_agent.nodes.dev_pool import merge_task_plans
from autonomous_agent.nodes.render import render_tasks
from autonomous_agent.nodes.terminal import (
    BUILD_FAILED_COMPILED,
    BUILD_OK,
    INTEGRATION_PASS_LABEL,
    NOT_ITEMISED,
    STORIES_OWN_RUNS,
    build_run_report,
    reissue_tasks,
)
from tests.unit.test_dev_pool import slice_of
from tests.unit.test_task_gate import implementation, task

PLAN_ONLY_SECTION = """\
**Built:** yes · **Tests run:** 110 across 2 repositories · **Failed:** 0 · **Modules:** `orders`

**Still failing:** none

**Repaired pre-existing tests:** none

| Story | Built | Tests run | Failed | Repaired | Modules |
| --- | --- | --- | --- | --- | --- |
| S1 | ✓ | 98 | 0 | 0 | `billing-service` |
| S2 | ✓ | 12 | 0 | 0 | `orders` |"""

TASKS_MD = f"""\
# Implementation Plan

## Overview

The plan.

## Tasks

- [x] 1. Add the endpoint — stories S1 — requirements R1

## Verification

{PLAN_ONLY_SECTION}

## Implementation

**Files added:**

- billing-service/src/a.py

## Guidance

**Fallback:** not used
"""


def _report(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "build_ok": True,
        "compiled": True,
        "tests_passed": 120,
        "tests_failed": 0,
        "failures": [],
        "by_repository": {
            "billing-service": {
                "build_ok": True,
                "tests_passed": 100,
                "tests_failed": 0,
                "failures": [],
            },
            "orders": {"build_ok": True, "tests_passed": 20, "tests_failed": 0, "failures": []},
        },
    }
    data.update(overrides)
    return data


def _section(text: str) -> str:
    return text.split("## Verification\n", 1)[1].split("\n## ", 1)[0]


def _ledger(tmp_path: Path) -> RunLedger:
    led = new_run(
        Settings.from_env(
            {"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path), "AA_IMPLEMENT_CODE": "1"}
        ),
        "r1",
    )
    append_trace(
        led,
        {"node": "req_gate", "phase": "exit", "status": "validated", "requirement_ids": ["R1"]},
    )
    append_trace(led, {"node": "design_gate", "phase": "exit", "stories": {"S1": ["R1"]}})
    append_trace(
        led,
        {
            "node": "task_gate",
            "phase": "exit",
            "tasks": [
                {
                    "id": "1",
                    "title": "Add the endpoint",
                    "requirement_ids": ["R1"],
                    "story_ids": ["S1"],
                    "done": True,
                    "optional": False,
                }
            ],
            "implemented": True,
            "implementation": {
                "requirement_ids": ["R1"],
                "files_added": ["src/a.py", "tests/test_a.py"],
                "files_modified": ["src/b.py", "src/a.py", "tests/test_b.py"],
                "tests_added": ["tests/test_a.py", "tests/test_b.py::test_it", "tests/test_c.py"],
                "test_command": "pytest -q",
            },
            "unverified": {},
            "deviations": [],
        },
    )
    return led


def _tasks_md(led: RunLedger) -> str:
    return (Path(led["run_dir"]) / "tasks.md").read_text(encoding="utf-8")


# --- the re-issue ---------------------------------------------------------------------------------


async def test_the_run_report_re_issues_the_plan_when_a_pass_reported(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    write_artifact(led, "tasks.md", TASKS_MD)

    await build_run_report(led).invoke_async(json.dumps(_report()), led)

    text = _tasks_md(led)
    assert f"{INTEGRATION_PASS_LABEL} {BUILD_OK} · **Tests run:** 120 · **Failed:** 0" in text
    deliverable = Path(led["artifacts_dir"]) / "tasks.md"
    assert INTEGRATION_PASS_LABEL in deliverable.read_text(encoding="utf-8"), "both roots"
    event = next(e for e in read_trace(led) if e["node"] == "tasks_verification")
    assert event["phase"] == "exit" and event["repositories"] == ["billing-service", "orders"]


def test_the_header_is_the_pass_with_one_row_per_repository() -> None:
    failing = ["orders.CartTest#total", "orders.CartTest#empty"]
    data = _report(
        build_ok=False,
        tests_passed=118,
        tests_failed=2,
        failures=failing,
        by_repository={
            "billing-service": {"build_ok": True, "tests_passed": 100, "tests_failed": 0},
            "orders": {
                "build_ok": False,
                "tests_passed": 18,
                "tests_failed": 2,
                "failures": failing,
            },
        },
    )

    section = _section(reissue_tasks(TASKS_MD, data, BUILD_FAILED_COMPILED) or "")

    assert section.lstrip("\n").startswith(
        f"{INTEGRATION_PASS_LABEL} {BUILD_FAILED_COMPILED} · **Tests run:** 120 · **Failed:** 2"
    )
    assert "**Built:**" not in section, "the plan's own header is replaced, not kept beside it"
    assert "| Repository | Build | Tests run | Failed | Failing tests |" in section
    assert "| billing-service | ok | 100 | 0 | — |" in section
    assert "| orders | failed | 20 | 2 | `orders.CartTest#total`, `orders.CartTest#empty` |" in (
        section
    )
    assert "**Still failing:** `orders.CartTest#total`, `orders.CartTest#empty`" in section


def test_the_stories_own_table_follows_under_its_sub_heading() -> None:
    section = _section(reissue_tasks(TASKS_MD, _report(), BUILD_OK) or "")

    assert STORIES_OWN_RUNS == "### Stories' own runs (self-reported, may overlap)"
    own = section.split(STORIES_OWN_RUNS, 1)[1]
    assert "| Story | Built | Tests run | Failed | Repaired | Modules |" in own
    assert "| S1 | ✓ | 98 | 0 | 0 | `billing-service` |" in own
    assert "| S2 | ✓ | 12 | 0 | 0 | `orders` |" in own
    assert section.index("| Repository |") < section.index(STORIES_OWN_RUNS)
    assert "**Repaired pre-existing tests:** none" in section


def test_a_rendered_plan_is_re_issued_and_the_rest_of_it_is_untouched() -> None:
    def built(story: str, tests_run: int, module: str) -> Any:
        plan = slice_of(
            story,
            task("1", stories=[story], reqs=["R-1"], done=True),
            impl=implementation(files_added=[f"{module}/src/{story}.py"]),
        )
        record = Verification(built=True, tests_run=tests_run, module_scope=[module])
        return plan.model_copy(update={"verification": record})

    merged = merge_task_plans(
        {"S1": built("S1", 98, "billing-service"), "S2": built("S2", 12, "orders")}, ["S1", "S2"]
    )
    rendered = render_tasks(merged.plan, story_verification=merged.verification)

    reissued = reissue_tasks(rendered, _report(), BUILD_OK) or ""

    before, after = rendered.split("## Verification\n", 1), reissued.split("## Verification\n", 1)
    assert after[0] == before[0], "everything above the section is carried byte for byte"
    assert after[1].split("\n## ", 1)[1] == before[1].split("\n## ", 1)[1], "and everything below"
    assert "across 2 repositories" not in _section(reissued)
    assert "| S1 | ✓ | 98 | 0 | 0 | `billing-service` |" in _section(reissued)


def test_a_build_that_is_not_ok_never_reads_failed_zero_or_still_failing_none() -> None:
    listed = _report(build_ok=False, tests_failed=0, failures=["the orders module did not link"])
    section = _section(reissue_tasks(TASKS_MD, listed, BUILD_FAILED_COMPILED) or "")
    header = section.split(STORIES_OWN_RUNS, 1)[0]
    assert "**Failed:** 0" not in header and "**Still failing:** none" not in header
    assert "**Failed:** 1" in header
    assert "**Still failing:** `the orders module did not link`" in header

    silent = _report(
        build_ok=False,
        tests_failed=0,
        by_repository={"orders": {"build_ok": False, "tests_passed": 0, "tests_failed": 0}},
    )
    section = _section(reissue_tasks(TASKS_MD, silent, BUILD_FAILED_COMPILED) or "")
    header = section.split(STORIES_OWN_RUNS, 1)[0]
    assert NOT_ITEMISED == "failed - not itemised by the pass"
    assert f"**Failed:** {NOT_ITEMISED}" in header
    assert f"**Still failing:** {NOT_ITEMISED}" in header
    assert f"| orders | failed | 0 | {NOT_ITEMISED} | {NOT_ITEMISED} |" in header
    assert "**Failed:** 0" not in header and "**Still failing:** none" not in header


def test_a_green_pass_may_read_failed_zero() -> None:
    header = _section(reissue_tasks(TASKS_MD, _report(), BUILD_OK) or "")
    assert "**Failed:** 0" in header and "**Still failing:** none" in header


async def test_without_an_integration_report_the_plan_is_left_as_the_gate_wrote_it(
    tmp_path: Path,
) -> None:
    led = _ledger(tmp_path)
    write_artifact(led, "tasks.md", TASKS_MD)

    await build_run_report(led).invoke_async("{}", led)

    assert _tasks_md(led) == TASKS_MD
    assert not [e for e in read_trace(led) if e["node"] == "tasks_verification"]


async def test_the_re_issue_is_idempotent(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    write_artifact(led, "tasks.md", TASKS_MD)
    payload = json.dumps(_report(build_ok=False, tests_failed=1, failures=["orders.T#one"]))

    await build_run_report(led).invoke_async(payload, led)
    first = _tasks_md(led)
    await build_run_report(led).invoke_async(payload, led)

    assert _tasks_md(led) == first
    assert first.count(INTEGRATION_PASS_LABEL) == 1 and first.count(STORIES_OWN_RUNS) == 1
    assert first.count("## Verification") == 1 and first.count("| Story |") == 1


def test_a_plan_without_a_verification_section_gains_one_before_the_implementation() -> None:
    bare = TASKS_MD.replace(f"## Verification\n\n{PLAN_ONLY_SECTION}\n\n", "")
    assert "## Verification" not in bare

    reissued = reissue_tasks(bare, _report(), BUILD_OK) or ""

    assert reissued.index("## Tasks") < reissued.index("## Verification")
    assert reissued.index("## Verification") < reissued.index("## Implementation")
    assert STORIES_OWN_RUNS not in reissued, "no story table, no sub-heading"
    assert reissue_tasks(reissued, _report(), BUILD_OK) == reissued


async def test_an_unreadable_plan_costs_the_re_issue_and_never_the_status_page(
    tmp_path: Path,
) -> None:
    led = _ledger(tmp_path)
    (Path(led["run_dir"]) / "tasks.md").mkdir()

    result = await build_run_report(led).invoke_async(json.dumps(_report()), led)

    assert (Path(led["run_dir"]) / "status.md").is_file() and result is not None
    event = next(e for e in read_trace(led) if e["node"] == "tasks_verification")
    assert event["phase"] == "failed"


# --- the status page lists each file once -----------------------------------------------------------


async def test_the_status_page_lists_each_file_once_with_the_test_marker(tmp_path: Path) -> None:
    led = _ledger(tmp_path)

    await build_run_report(led).invoke_async(json.dumps(_report()), led)

    status = (Path(led["run_dir"]) / "status.md").read_text(encoding="utf-8")
    section = status.split("## Implementation\n", 1)[1].split("\n## ", 1)[0]
    assert "- **Files added:** `src/a.py`, `tests/test_a.py` (test), `tests/test_c.py` (test)" in (
        section
    )
    assert "- **Files modified:** `src/b.py`, `tests/test_b.py` (test)" in section
    assert "Tests added" not in section
