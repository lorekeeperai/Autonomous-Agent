"""Waits and failed landings in the story record.

- A story's row gains **one** dated log line the first time it is held, with the reasons
  (`held: dependency, p0_repository`), so a reader of `DESIGN_BACKLOG.md` or the story's task file sees
  why it waited, not only the `fanout` event's `held_by`.
- A story whose patch did not land (`ledger["partial"]["landing"]`) is counted **once, as partial**,
  everywhere: the merged plan leaves its tasks unticked with a `partial:` reason, the delivery account
  reads it `partial`, the harness's completion moves it out of `built`, and the backlog row stays
  `not-built` (no new `design_backlog` status) with the reserved `partial:` Comment prefix.

Fixtures only; no model, no container, no network.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from strands.multiagent import GraphBuilder

from autonomous_agent import cli
from autonomous_agent.config import Settings
from autonomous_agent.contracts import Implementation, TaskPlan
from autonomous_agent.harness.abx_harness import delivery_completion
from autonomous_agent.ledger import RunLedger, new_run
from autonomous_agent.nodes.delivery import (
    DELIVERY_ACCOUNT_KEY,
    PARTIAL,
    PARTIAL_PREFIX,
    delivery_account,
    delivery_schedule,
)
from autonomous_agent.nodes.design_backlog import (
    DESIGN_BACKLOG_KEY,
    HELD_DEPENDENCY,
    HELD_P0_REPOSITORY,
    NOT_BUILT,
    STATUSES,
    DesignBacklog,
)
from autonomous_agent.nodes.design_gate import DESIGN_KEY
from autonomous_agent.nodes.dev_pool import PARTIAL_LANDING_NOTE, DevPool, note_partial
from autonomous_agent.nodes.task_gate import build_task_gate
from tests.unit.test_design_gate import design as design_of
from tests.unit.test_design_gate import story as story_of
from tests.unit.test_dev_pool import slice_of
from tests.unit.test_dev_pool_node import Pool, node_input, payload_of_result
from tests.unit.test_dev_pool_node import _ledger as pool_ledger
from tests.unit.test_task_gate import task
from tests.unit.test_write_set_readiness import _stories as readiness_stories

pytestmark = pytest.mark.unit


def _row_log(ledger: RunLedger, sid: str) -> list[str]:
    return list(DesignBacklog.from_dict(ledger[DESIGN_BACKLOG_KEY]).row(sid).log)


def built_plan(sid: str) -> TaskPlan:
    """An implementing child's plan: every task ticked, one file, one test."""
    return slice_of(
        sid,
        task(f"{sid}/1", stories=[sid], reqs=["R-1"], done=True),
        task(f"{sid}/2", stories=[sid], reqs=["R-1"], done=True),
        impl=Implementation(
            requirement_ids=["R-1"],
            files_modified=[f"src/{sid}.py"],
            tests_added=[f"tests/test_{sid}.py"],
            test_command="pytest",
        ),
    )


class LandingPool(Pool):
    """`Pool` whose child for each story in `unlanded` records a failed landing on return, the way
    `AgentCoreDispatcher.land` does for an `efs/landed applied: false`."""

    def __init__(self, ledger: RunLedger, unlanded: set[str], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.ledger = ledger
        self.unlanded = unlanded

    def __call__(self, story: str, writes_under: Any = None) -> Any:
        child = super().__call__(story, writes_under)
        inner = child.invoke_async

        async def landed(prompt: Any = None, *, invocation_state: Any = None, **kw: Any) -> Any:
            out = await inner(prompt, invocation_state=invocation_state, **kw)
            if story in self.unlanded:
                note_partial(
                    self.ledger,
                    landing={"story": story, "error": "error: patch failed: src/a.py:3"},
                )
            return out

        child.invoke_async = landed  # type: ignore[method-assign]
        return child


async def test_first_hold_writes_one_log_line_with_the_reasons(tmp_path: Path) -> None:
    stories = readiness_stories()
    ledger = pool_ledger(tmp_path)
    pool = Pool(plans={s.id: built_plan(s.id) for s in stories}, steps={"S-1": 12})
    await DevPool(pool, ledger).invoke_async(node_input(design_of(*stories)))

    s2 = _row_log(ledger, "S-2")
    held = [line for line in s2 if "— held: " in line]
    assert held == [held[0]] and held[0].endswith(
        f"— not-started — held: {HELD_DEPENDENCY}, {HELD_P0_REPOSITORY}"
    ), s2
    assert s2.index(held[0]) < next(i for i, line in enumerate(s2) if "— started —" in line)
    s3 = [line for line in _row_log(ledger, "S-3") if "— held: " in line]
    assert len(s3) == 1 and s3[0].endswith(f"held: {HELD_P0_REPOSITORY}"), s3
    # Never held: no line.
    for free in ("S-1", "S-6", "S-7"):
        assert not [line for line in _row_log(ledger, free) if "— held: " in line]


async def test_failed_landing_is_partial_in_the_delivery_account(tmp_path: Path) -> None:
    design = design_of(story_of("S-1"), story_of("S-2"))
    ledger = pool_ledger(tmp_path)
    pool = LandingPool(ledger, {"S-2"}, plans={s: built_plan(s) for s in ("S-1", "S-2")})
    result = await DevPool(pool, ledger).invoke_async(node_input(design))

    plan = TaskPlan.model_validate(payload_of_result(result)["plan"])
    s2_tasks = [t for t in plan.tasks if "S-2" in t.story_ids]
    assert s2_tasks and not any(t.done for t in s2_tasks), "a patch that did not land is not done"
    assert [(u.story_id, u.reason) for u in plan.unfinished] == [("S-2", PARTIAL_LANDING_NOTE)]
    assert PARTIAL_LANDING_NOTE.startswith(PARTIAL_PREFIX) and PARTIAL_PREFIX == "partial:"

    account = delivery_account(plan, delivery_schedule(design))
    verdicts = {v.story_id: (v.verdict, v.reason) for v in account.stories}
    assert verdicts["S-2"] == (PARTIAL, PARTIAL_LANDING_NOTE)
    assert (account.built, account.partial, account.not_built) == (1, 1, 0)

    row = DesignBacklog.from_dict(ledger[DESIGN_BACKLOG_KEY]).row("S-2")
    assert row.status == NOT_BUILT
    assert row.comment.startswith(PARTIAL_PREFIX), row.comment
    assert "2/2 tasks ticked" in row.comment, "what the child reported stays beside the prefix"
    # The S-1 row is untouched by the rule.
    assert DesignBacklog.from_dict(ledger[DESIGN_BACKLOG_KEY]).row("S-1").status == "done"


def _account(**counts: Any) -> dict[str, Any]:
    account: dict[str, Any] = {
        "built": 2,
        "partial": 0,
        "not_built": 0,
        "tasks_done": 4,
        "tasks_total": 4,
        "deviations": 0,
    }
    account.update(counts)
    return account


def _verdict(sid: str, verdict: str) -> dict[str, Any]:
    return {"story_id": sid, "verdict": verdict, "tasks_done": 0, "tasks_total": 2, "reason": ""}


def _counts(ledger: dict[str, Any]) -> tuple[Any, ...]:
    c = delivery_completion(ledger, None)
    return (c.stories_built, c.stories_partial, c.stories_not_built, c.complete)


def test_stories_partial_counts_the_landing_once() -> None:
    landing = {"partial": {"landing": [{"story": "S-2", "error": "e"}]}}
    # An account that ticked the landing story `built`: moved, not added.
    ticked = _account(stories=[_verdict("S-1", "built"), _verdict("S-2", "built")])
    assert _counts({DELIVERY_ACCOUNT_KEY: ticked, **landing}) == (1, 1, 0, False)
    # The account already reads it partial: counted once, nothing moves.
    read = _account(
        built=1, partial=1, stories=[_verdict("S-1", "built"), _verdict("S-2", PARTIAL)]
    )
    assert _counts({DELIVERY_ACCOUNT_KEY: read, **landing}) == (1, 1, 0, False)
    # The account read it not built: moved from not built.
    unbuilt = _account(
        built=1, not_built=1, stories=[_verdict("S-1", "built"), _verdict("S-2", "not_built")]
    )
    assert _counts({DELIVERY_ACCOUNT_KEY: unbuilt, **landing}) == (1, 1, 0, False)
    # No per-story verdicts: taken from `built` first, the total kept.
    assert _counts({DELIVERY_ACCOUNT_KEY: _account(), **landing}) == (1, 1, 0, False)
    # The same story recorded twice is one story.
    twice = {
        "partial": {"landing": [{"story": "S-2", "error": "a"}, {"story": "S-2", "error": "b"}]}
    }
    assert _counts({DELIVERY_ACCOUNT_KEY: ticked, **twice}) == (1, 1, 0, False)
    # A budget story beside it is still at least not built; without a landing record nothing moves.
    budget = {"partial": {"stories": ["S-3"], "why": "budget"}}
    three = _account(built=2, not_built=1)
    assert _counts({DELIVERY_ACCOUNT_KEY: three, **budget}) == (2, 0, 1, False)
    assert _counts({DELIVERY_ACCOUNT_KEY: _account()}) == (2, 0, 0, True)


async def test_exit_criteria_story_record_waits_and_landings(tmp_path: Path) -> None:
    """Through the graph: the dispatcher, then `task_gate`, then the harness's completion reading."""
    settings = Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_RUNS_DIR": str(tmp_path),
            "AA_SEGMENT_AUTHORING": "0",
            "AA_IMPLEMENT_CODE": "1",
        }
    )
    ledger = new_run(settings, "r1")
    for sid in ("S-1", "S-2"):  # what each child reports, on disk for the gate's path check
        for rel in (f"src/{sid}.py", f"tests/test_{sid}.py"):
            path = Path(ledger["workspace"]) / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("x = 1\n", encoding="utf-8")
    design = design_of(story_of("S-1", reqs=["R-1"]), story_of("S-2", ["S-1"], reqs=["R-1"]))
    ledger["requirement_ids"] = ["R-1"]
    ledger["story_ids"] = ["S-1", "S-2"]
    ledger[DESIGN_KEY] = design.model_dump(mode="json")
    pool = LandingPool(ledger, {"S-2"}, plans={s: built_plan(s) for s in ("S-1", "S-2")})

    builder = GraphBuilder()
    builder.add_node(DevPool(pool, ledger, settings=settings), "developer")
    builder.add_node(build_task_gate(ledger, settings), "task_gate")
    builder.add_edge("developer", "task_gate")
    builder.set_entry_point("developer")
    await cli._drive_or_halt(builder.build(), "build it", ledger, lambda i: "1")

    # S-2 waited for S-1, and its row says so once.
    held = [line for line in _row_log(ledger, "S-2") if "— held: " in line]
    assert len(held) == 1 and held[0].endswith(f"held: {HELD_DEPENDENCY}"), held
    # One name for the landing failure, everywhere a reader looks.
    account = ledger[DELIVERY_ACCOUNT_KEY]
    assert (account["built"], account["partial"], account["not_built"]) == (1, 1, 0)
    assert _counts(ledger) == (1, 1, 0, False)
    row = DesignBacklog.from_dict(ledger[DESIGN_BACKLOG_KEY]).row("S-2")
    assert row.status == NOT_BUILT and row.comment.startswith(PARTIAL_PREFIX)
    # No new backlog status.
    assert STATUSES == ("not-started", "started", "done", "not-built", "error")
