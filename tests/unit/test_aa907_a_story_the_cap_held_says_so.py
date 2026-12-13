"""A story that was ready while no slot was free - held by the concurrency
cap alone - says so in its waited-for record: the `fanout` event's `held_by` (`cap`), one
`held: cap` line on its backlog row (`DESIGN_BACKLOG.md`, the story's task file) and the dump's
`waited_for`.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from autonomous_agent.harness.flow_facts import _note_waited_for
from autonomous_agent.nodes.design_backlog import (
    DESIGN_BACKLOG_KEY,
    HELD_CAP,
    HELD_DEPENDENCY,
    DesignBacklog,
)
from autonomous_agent.nodes.dev_pool import DevPool
from tests.unit.test_design_gate import design as design_of
from tests.unit.test_design_gate import story as story_of
from tests.unit.test_dev_pool_node import (
    Pool,
    _ledger,
    _settings_capped,
    fan_out_of,
    node_input,
    plan_for,
    trace_events,
    writes,
)

pytestmark = pytest.mark.unit


def _held_lines(ledger: dict, sid: str) -> list[str]:  # type: ignore[type-arg]
    log = DesignBacklog.from_dict(ledger[DESIGN_BACKLOG_KEY]).row(sid).log
    return [line.split("— held: ")[1] for line in log if "— held: " in line]


async def test_every_story_the_cap_held_carries_the_reason(tmp_path: Path) -> None:
    names = [f"S{i}" for i in range(1, 8)]
    stories = [writes(story_of(sid), f"src/{sid}") for sid in names]
    ledger = _ledger(tmp_path)
    pool = Pool(plans={sid: plan_for(sid) for sid in names})
    node = DevPool(pool, ledger, settings=_settings_capped(3))
    result = await node.invoke_async(node_input(design_of(*stories)))
    record = fan_out_of(result)
    assert record["wave"] == ["S1", "S2", "S3"] and record["complete"] is True
    # Every story that was ready behind the cap - not only the first one a round stopped at.
    assert record["held_by"] == {sid: [HELD_CAP] for sid in ("S4", "S5", "S6", "S7")}
    (event,) = [e for e in trace_events(ledger) if e.get("phase") == "fanout"]
    assert event["held_by"] == record["held_by"]
    # One line on the row the first time, none on a story that never waited.
    for sid in ("S4", "S7"):
        assert _held_lines(ledger, sid) == [HELD_CAP]
    assert _held_lines(ledger, "S1") == []
    # The finding names the cap.
    assert "S4 was ready but the cap of 3 was reached" in json.dumps(record)
    # The dump's column reads it.
    rows = [{"id": sid} for sid in ("S1", "S4")]
    _note_waited_for(rows, [event])
    assert rows == [{"id": "S1", "waited_for": ""}, {"id": "S4", "waited_for": HELD_CAP}]


async def test_a_story_held_by_a_dependency_and_then_the_cap_names_both(tmp_path: Path) -> None:
    stories = [
        writes(story_of("S1"), "src/a"),
        writes(story_of("S2"), "src/b"),
        writes(story_of("S3", depends_on=["S1"]), "src/c"),
    ]
    ledger = _ledger(tmp_path)
    # A cap of one: `S2` waits for the slot, `S3` for its dependency and then for the slot.
    pool = Pool(plans={sid: plan_for(sid) for sid in ("S1", "S2", "S3")})
    node = DevPool(pool, ledger, settings=_settings_capped(1))
    record = fan_out_of(await node.invoke_async(node_input(design_of(*stories))))
    assert record["held_by"]["S2"] == [HELD_CAP]
    assert record["held_by"]["S3"] == [HELD_DEPENDENCY, HELD_CAP]
    assert _held_lines(ledger, "S3") == [HELD_DEPENDENCY], "one line, at the first hold"


async def test_a_run_the_cap_never_held_records_none(tmp_path: Path) -> None:
    stories = [writes(story_of("S1"), "src/a"), writes(story_of("S2"), "src/b")]
    ledger = _ledger(tmp_path)
    pool = Pool(plans={"S1": plan_for("S1"), "S2": plan_for("S2")})
    node = DevPool(pool, ledger, settings=_settings_capped(3))
    record = fan_out_of(await node.invoke_async(node_input(design_of(*stories))))
    assert record["held_by"] == {}
