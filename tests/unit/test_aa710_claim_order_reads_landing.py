"""Two ordered stories listing one path are ordered only when the earlier one's patch landed.

A claim is `ordered: true` when the two stories are never in flight together (or one depends on the
other) and the earlier one's patch landed. A story whose patch did not land
(`ledger["partial"]["landing"]`) leaves nothing for the later story to edit: such a claim reads
`ordered: false` with a `reason` and the stories whose patch is missing (`not_landed`), and is a
finding as a claim of stories that ran together is.
"""

from __future__ import annotations

import asyncio
from typing import Any

from autonomous_agent.nodes.dev_pool import (
    CLAIMED_TWICE_MARK,
    ORDERED_BY_DEPENDS_ON,
    ORDERED_BY_FANOUT,
    PATH_EDITED_IN_ORDER,
    UNORDERED_NO_SCHEDULE,
    UNORDERED_NOT_LANDED,
    UNORDERED_TOGETHER,
    DevPool,
    claim_order,
    claim_reading,
    claimed_files,
    note_partial,
)
from autonomous_agent.standing import PATH_CLAIMED_TWICE, standing_findings
from tests.unit.test_design_gate import design as design_of
from tests.unit.test_design_gate import story as story_of
from tests.unit.test_dev_pool import slice_of
from tests.unit.test_dev_pool_node import Pool, fan_out_of, node_input, writes
from tests.unit.test_task_gate import implementation, task

SHARED = "svc/src/Shared.java"


def _claim(path: str, *stories: str) -> str:
    return (
        f"{path!r}{CLAIMED_TWICE_MARK}{len(stories)} stories ({', '.join(stories)}); the merged "
        "implementation lists it once, and nothing downstream reports a doubly-claimed path"
    )


def _fan_out(stories: tuple[Any, ...], unlanded: tuple[str, ...] = ()) -> dict[str, Any]:
    """Fan the stories out with a ledger whose partial record names `unlanded`; the record, with the
    ledger under `"_ledger"`."""
    pool = Pool(
        plans={
            s.id: slice_of(
                s.id,
                task("1", stories=[s.id], reqs=["R-1"], done=True),
                impl=implementation(files_modified=[SHARED], tests_added=[f"tests/{s.id}_test.py"]),
            )
            for s in stories
        }
    )
    ledger: dict[str, Any] = {}
    for sid in unlanded:
        note_partial(ledger, landing={"story": sid, "error": "error: patch failed"})
    node = DevPool(pool, ledger)  # type: ignore[arg-type]
    record = fan_out_of(asyncio.run(node.invoke_async(node_input(design_of(*stories)))))
    return {**record, "_ledger": ledger}


def test_an_earlier_patch_that_did_not_land_leaves_the_claim_unordered() -> None:
    """The pure reading, no fixtures: a pair the schedule ordered, the first-started one not landed."""
    schedule: set[frozenset[str]] = set()
    started = ["S-1", "S-2"]
    assert claim_reading(["S-1", "S-2"], {}, schedule, unlanded=["S-1"], started=started) == (
        False,
        None,
        UNORDERED_NOT_LANDED,
        ["S-1"],
    )
    # Landed: ordered by the fan-out.
    assert claim_reading(["S-1", "S-2"], {}, schedule, unlanded=[], started=started) == (
        True,
        ORDERED_BY_FANOUT,
        None,
        [],
    )
    # Only the earlier story's landing matters: the later one's own patch is its own partial.
    assert claim_reading(["S-1", "S-2"], {}, schedule, unlanded=["S-2"], started=started)[0] is True
    # The start order decides which is earlier, whatever order the claim names them in.
    assert (
        claim_reading(["S-2", "S-1"], {}, schedule, unlanded=["S-1"], started=started)[0] is False
    )
    assert claim_reading(["S-1", "S-2"], {}, schedule, unlanded=["S-1"], started=["S-2", "S-1"])[
        0
    ], "S-2 started first and landed"
    entries, kept = claimed_files(
        [_claim("a.py", "S-1", "S-2")], {}, schedule, unlanded=["S-1"], started=started
    )
    assert entries == [
        {
            "path": "a.py",
            "stories": ["S-1", "S-2"],
            "ordered": False,
            "by": None,
            "reason": UNORDERED_NOT_LANDED,
            "not_landed": ["S-1"],
        }
    ]
    assert kept == [_claim("a.py", "S-1", "S-2")], "an unordered claim is a finding"


def test_the_same_landing_fact_applies_under_depends_on() -> None:
    """The later story is built on the landed patches whatever ordered the two: a dependency whose
    patch did not land was not there to edit."""
    depends = {"S-2": ["S-1"], "S-3": ["S-2"]}
    assert claim_reading(["S-1", "S-2"], depends, None, unlanded=["S-1"]) == (
        False,
        None,
        UNORDERED_NOT_LANDED,
        ["S-1"],
    )
    assert claim_reading(["S-3", "S-1"], depends, None, unlanded=["S-1"])[0] is False, "transitive"
    assert claim_reading(["S-1", "S-2"], depends, None, unlanded=["S-2"]) == (
        True,
        ORDERED_BY_DEPENDS_ON,
        None,
        [],
    )
    # With every patch landed the pair is ordered by `depends_on`.
    assert claim_order(["S-1", "S-2"], depends, None) == (True, ORDERED_BY_DEPENDS_ON)
    assert claim_reading(["S-1", "S-2"], depends, None) == (True, ORDERED_BY_DEPENDS_ON, None, [])


def test_every_unordered_claim_carries_its_reason() -> None:
    together = {frozenset(("S-4", "S-5"))}
    assert claim_reading(["S-4", "S-5"], {}, together) == (False, None, UNORDERED_TOGETHER, [])
    assert claim_reading(["S-4", "S-5"], {}, None) == (False, None, UNORDERED_NO_SCHEDULE, [])
    # A pair that ran together is the reason even when another pair's earlier patch is missing.
    assert claim_reading(["S-1", "S-4", "S-5"], {}, together, unlanded=["S-1"]) == (
        False,
        None,
        UNORDERED_TOGETHER,
        [],
    )
    # `claim_order` gives a two-part answer and reads the landing too.
    assert claim_order(["S-1", "S-2"], {}, set(), unlanded=["S-1"]) == (False, None)
    entries, _ = claimed_files([_claim("b.py", "S-4", "S-5")], {}, together)
    assert entries[0]["reason"] == UNORDERED_TOGETHER and "not_landed" not in entries[0]
    ordered, _ = claimed_files([_claim("b.py", "S-1", "S-4")], {}, together)
    assert "reason" not in ordered[0], "an ordered entry is what it was"
    assert (UNORDERED_TOGETHER, UNORDERED_NO_SCHEDULE, UNORDERED_NOT_LANDED) == (
        "in flight together",
        "no schedule recorded",
        "earlier patch did not land",
    )


def test_the_fan_out_reads_the_ledger_for_a_pair_it_serialised() -> None:
    """Nested write sets, no `depends_on`: one after the other. The first one's patch did not land."""
    stories = (writes(story_of("S-1"), "svc/src"), writes(story_of("S-2"), "svc/src/deep"))
    record = _fan_out(stories, unlanded=("S-1",))
    assert record["claimed_files"] == [
        {
            "path": SHARED,
            "stories": ["S-1", "S-2"],
            "ordered": False,
            "by": None,
            "reason": UNORDERED_NOT_LANDED,
            "not_landed": ["S-1"],
        }
    ]
    assert record[PATH_EDITED_IN_ORDER] == 0 and record[PATH_CLAIMED_TWICE] == 1
    assert len([f for f in record["findings"] if CLAIMED_TWICE_MARK in f]) == 1
    assert (
        "developer",
        PATH_CLAIMED_TWICE,
    ) in [(f["node"], f["kind"]) for f in standing_findings(record["_ledger"])]


def test_the_fan_out_keeps_a_landed_pair_ordered() -> None:
    stories = (writes(story_of("S-1"), "svc/src"), writes(story_of("S-2"), "svc/src/deep"))
    for unlanded in ((), ("S-2",)):
        record = _fan_out(stories, unlanded=unlanded)
        assert record["claimed_files"] == [
            {"path": SHARED, "stories": ["S-1", "S-2"], "ordered": True, "by": "fanout"}
        ], unlanded
        assert record[PATH_EDITED_IN_ORDER] == 1 and record[PATH_CLAIMED_TWICE] == 0
        assert not [f for f in record["findings"] if CLAIMED_TWICE_MARK in f]


def test_the_fan_out_reads_the_ledger_for_a_depends_on_pair_too() -> None:
    stories = (
        writes(story_of("S-1"), "svc/a"),
        writes(story_of("S-2", depends_on=["S-1"]), "svc/b"),
    )
    landed = _fan_out(stories)
    assert landed["claimed_files"] == [
        {"path": SHARED, "stories": ["S-1", "S-2"], "ordered": True, "by": "depends_on"}
    ]
    record = _fan_out(stories, unlanded=("S-1",))
    assert record["claimed_files"][0]["ordered"] is False
    assert record["claimed_files"][0]["reason"] == UNORDERED_NOT_LANDED
    assert record[PATH_EDITED_IN_ORDER] == 0 and record[PATH_CLAIMED_TWICE] == 1
