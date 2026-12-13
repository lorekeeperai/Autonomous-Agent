"""Readiness by write set.

`design_backlog.ready(backlog, writes=…)` holds a non-P0 story behind an open P0 one only when the two
share a repository (`p0_repository`) or a nested path (`p0_path`), or when either declares no write set
(`p0_gate_global`); a story in another repository starts beside the P0. Without `writes` the predicate is
priority and dependencies alone. `ready_with_reasons` names every hold; the dispatcher accumulates them as the
fan-out record's `held_by`, adding `write_set` when a running story's write set holds an offered one.

The fixture is the shape of a recorded polyrepo design, made synthetic: one P0 in repository `alpha`,
a dependant and an independent sibling in `alpha`, a story each in `beta` and `gamma`, one story that
declares no write set.
"""

from __future__ import annotations

from typing import Any

import pytest

from autonomous_agent.nodes.design_backlog import (
    DONE,
    ERROR,
    HELD_DEPENDENCY,
    HELD_P0_GATE_GLOBAL,
    HELD_P0_PATH,
    HELD_P0_REPOSITORY,
    HELD_WRITE_SET,
    NOT_BUILT,
    NOT_STARTED,
    STARTED,
    BacklogRow,
    DesignBacklog,
    ready,
    ready_with_reasons,
)
from autonomous_agent.nodes.dev_pool import DevPool, _blocked_by_failure, _offer_when_stuck
from tests.unit.test_design_gate import design as design_of
from tests.unit.test_design_gate import story as story_of
from tests.unit.test_dev_pool_node import Pool, fan_out_of, node_input, plan_for, writes

pytestmark = pytest.mark.unit

#: story -> (priority, depends_on, writes_under)
SHAPE: dict[str, tuple[str, list[str], list[str]]] = {
    "S-1": ("P0", [], ["scratch/alpha/src/contracts"]),
    "S-2": ("P1", ["S-1"], ["scratch/alpha/src/handlers"]),
    "S-3": ("P1", [], ["scratch/alpha/src/models"]),
    "S-6": ("P1", [], ["scratch/beta/src"]),
    "S-7": ("P1", [], ["scratch/gamma/lib"]),
}
WRITES = {sid: paths for sid, (_, _, paths) in SHAPE.items()}


def _backlog(statuses: dict[str, str] | None = None, shape: Any = None) -> DesignBacklog:
    shape = shape or SHAPE
    statuses = statuses or {}
    return DesignBacklog(
        rows=[
            BacklogRow(
                id=sid,
                title=sid,
                priority=priority,
                depends_on=deps,
                status=statuses.get(sid, NOT_STARTED),
            )
            for sid, (priority, deps, _) in shape.items()
        ]
    )


def _stories(shape: Any = None) -> list[Any]:
    shape = shape or SHAPE
    out = []
    for sid, (priority, deps, paths) in shape.items():
        story = writes(story_of(sid, depends_on=deps), *paths)
        out.append(story.model_copy(update={"priority": priority}))
    return out


def test_without_writes_ready_is_unchanged() -> None:
    """No `writes`: the plain predicate — while a P0 is open only P0 rows, every dependency settled."""
    open_p0 = _backlog()
    assert ready(open_p0) == ready(open_p0, writes=None) == ["S-1"]
    running = _backlog({"S-1": STARTED})
    assert ready(running) == ready(running, writes=None) == []
    built = _backlog({"S-1": DONE})
    assert ready(built) == ready(built, writes=None) == ["S-2", "S-3", "S-6", "S-7"]
    failed = _backlog({"S-1": ERROR})
    assert ready(failed, writes=None) == []


def test_other_repositories_start_beside_the_p0() -> None:
    """The P0 and the stories in other repositories are offered together; the P0's repository waits."""
    assert ready(_backlog(), writes=WRITES) == ["S-1", "S-6", "S-7"]
    # The P0 running: the other repositories still start; nothing in `alpha` does.
    assert ready(_backlog({"S-1": STARTED}), writes=WRITES) == ["S-6", "S-7"]
    assert ready(_backlog({"S-1": DONE}), writes=WRITES) == ["S-2", "S-3", "S-6", "S-7"]


async def test_other_repositories_run_beside_the_p0_in_the_dev_pool() -> None:
    """Measured on the stand-in children: S-6 and S-7 are in flight while the P0 is."""
    stories = _stories()
    pool = Pool(plans={s.id: plan_for(s.id) for s in stories}, steps={"S-1": 12})
    node = DevPool(pool, None)
    result = await node.invoke_async(node_input(design_of(*stories)))
    assert pool.together("S-1", "S-6") and pool.together("S-1", "S-7"), pool.order()
    assert not pool.together("S-1", "S-3") and not pool.together("S-1", "S-2"), pool.order()
    record = fan_out_of(result)
    assert record["wave"] == ["S-1", "S-6", "S-7"]
    assert record["complete"] is True


def test_the_p0_sibling_and_dependant_wait_with_reasons() -> None:
    offered, held = ready_with_reasons(_backlog(), WRITES)
    assert offered == ["S-1", "S-6", "S-7"]
    assert held == {
        "S-2": [HELD_DEPENDENCY, HELD_P0_REPOSITORY],
        "S-3": [HELD_P0_REPOSITORY],
    }
    assert (HELD_DEPENDENCY, HELD_P0_REPOSITORY, HELD_P0_PATH) == (
        "dependency",
        "p0_repository",
        "p0_path",
    )
    # A nested path is reported as `p0_path`, in preference to the repository it also shares.
    nested = {**WRITES, "S-3": ["scratch/alpha/src/contracts/v2"]}
    _, held = ready_with_reasons(_backlog(), nested)
    assert held["S-3"] == [HELD_P0_PATH]
    # A settled P0 holds nothing; the dependant's reason goes with it.
    offered, held = ready_with_reasons(_backlog({"S-1": DONE}), WRITES)
    assert offered == ["S-2", "S-3", "S-6", "S-7"] and held == {}
    # `not-started` rows only: a started or finished row has no reason.
    _, held = ready_with_reasons(_backlog({"S-1": STARTED, "S-3": STARTED}), WRITES)
    assert set(held) == {"S-2"}


async def test_no_writes_under_falls_back_to_the_global_gate_with_a_finding() -> None:
    shape = {**SHAPE, "S-9": ("P1", [], [])}
    writes_map = {sid: paths for sid, (_, _, paths) in shape.items()}
    offered, held = ready_with_reasons(_backlog(shape=shape), writes_map)
    assert "S-9" not in offered
    assert held["S-9"] == [HELD_P0_GATE_GLOBAL] == ["p0_gate_global"]
    # An open P0 that declares nothing holds every non-P0 story globally.
    blind = {**writes_map, "S-1": []}
    offered, held = ready_with_reasons(_backlog(shape=shape), blind)
    assert offered == ["S-1"]
    assert all(HELD_P0_GATE_GLOBAL in reasons for reasons in held.values()), held
    # A story missing from the mapping is a story without a write set.
    _, held = ready_with_reasons(_backlog(), {k: v for k, v in WRITES.items() if k != "S-7"})
    assert held["S-7"] == [HELD_P0_GATE_GLOBAL]

    stories = _stories(shape)
    pool = Pool(plans={s.id: plan_for(s.id) for s in stories})
    result = await DevPool(pool, None).invoke_async(node_input(design_of(*stories)))
    record = fan_out_of(result)
    assert HELD_P0_GATE_GLOBAL in record["held_by"]["S-9"]
    gate = [f for f in record["findings"] if f.startswith("p0_gate_global:")]
    assert gate == ["p0_gate_global: S-9"], record["findings"]


async def test_fanout_record_carries_held_by_with_write_set() -> None:
    """S-8 nests under S-6's path in `beta`: offered beside it, held by the running set (`write_set`)."""
    shape = {**SHAPE, "S-8": ("P1", [], ["scratch/beta/src/client"])}
    stories = _stories(shape)
    pool = Pool(plans={s.id: plan_for(s.id) for s in stories})
    result = await DevPool(pool, None).invoke_async(node_input(design_of(*stories)))
    record = fan_out_of(result)
    assert record["held_by"] == {
        "S-2": [HELD_DEPENDENCY, HELD_P0_REPOSITORY],
        "S-3": [HELD_P0_REPOSITORY],
        "S-8": [HELD_WRITE_SET],
    }
    assert HELD_WRITE_SET == "write_set"
    assert not any(f.startswith("p0_gate_global:") for f in record["findings"])
    assert record["complete"] is True


async def test_not_built_settles_and_a_failed_p0_blocks_only_its_repository() -> None:
    # A `not-built` P0 is settled for its dependants and its repository.
    assert ready(_backlog({"S-1": NOT_BUILT}), writes=WRITES) == ["S-2", "S-3", "S-6", "S-7"]

    failed = _backlog({"S-1": ERROR})
    assert ready(failed, writes=WRITES) == ["S-6", "S-7"]
    blocked = _blocked_by_failure(failed, WRITES)
    assert set(blocked) == {"S-2", "S-3"}, blocked
    # Without a write set every non-P0 story is blocked.
    assert set(_blocked_by_failure(failed)) == {"S-2", "S-3", "S-6", "S-7"}
    # Stuck with the other repositories already done: nothing the failure blocks is forced.
    stuck = _backlog({"S-1": ERROR, "S-6": DONE, "S-7": DONE})
    tasks = dict.fromkeys(SHAPE)
    assert _offer_when_stuck(stuck, tasks, WRITES) == ([], None)

    stories = _stories()
    pool = Pool(
        plans={s.id: plan_for(s.id) for s in stories if s.id != "S-1"},
        raises={"S-1": RuntimeError("the provider refused")},
        steps={"S-6": 1, "S-7": 1},
    )
    result = await DevPool(pool, None).invoke_async(node_input(design_of(*stories)))
    assert sorted(pool.entered()) == ["S-1", "S-6", "S-7"], pool.order()
    record = fan_out_of(result)
    assert sorted(record["missing"]) == ["S-1", "S-2", "S-3"]
