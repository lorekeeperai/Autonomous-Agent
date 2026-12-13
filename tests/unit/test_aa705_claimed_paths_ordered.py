"""A path two stories list says whether the stories were ordered.

Two stories that list one path are ordered - by the design's `depends_on`, directly or through
another story, or by the dispatcher never running them at the same time - or ran side by side. A
later story editing a file an earlier one created is expected; only a claim of stories that ran
together is a finding. Every claim is in the record (`claimed_files`: `path`, `stories`, `ordered`,
`by`); the ordered ones are counted apart (`path_edited_in_order`), never listed under
`path_claimed_twice`.
"""

from __future__ import annotations

import asyncio
from typing import Any

from autonomous_agent.nodes.dev_pool import (
    CLAIMED_TWICE_MARK,
    ORDERED_BY_DEPENDS_ON,
    ORDERED_BY_FANOUT,
    PATH_EDITED_IN_ORDER,
    DevPool,
    claim_order,
    claimed_files,
    note_claimed_paths,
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


def _fan_out(*stories: Any) -> tuple[Pool, dict[str, Any], dict[str, Any]]:
    """Fan the stories out, each child listing `SHARED` among its files; the record and a ledger."""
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
    node = DevPool(pool, None)
    result = asyncio.run(node.invoke_async(node_input(design_of(*stories))))
    record = fan_out_of(result)
    note_claimed_paths(ledger, record["findings"])
    return pool, record, ledger


def test_claim_order_reads_depends_on_then_the_schedule() -> None:
    depends = {"S-1": [], "S-2": ["S-1"], "S-3": ["S-2"], "S-4": [], "S-5": []}
    together = {frozenset(("S-4", "S-5"))}
    assert claim_order(["S-1", "S-2"], depends, together) == (True, ORDERED_BY_DEPENDS_ON)
    assert claim_order(["S-3", "S-1"], depends, together) == (
        True,
        ORDERED_BY_DEPENDS_ON,
    ), "transitive"
    assert claim_order(["S-1", "S-4"], depends, together) == (True, ORDERED_BY_FANOUT)
    assert claim_order(["S-1", "S-2", "S-4"], depends, together) == (True, ORDERED_BY_FANOUT)
    assert claim_order(["S-4", "S-5"], depends, together) == (False, None)
    assert claim_order(["S-1", "S-2", "S-4", "S-5"], depends, together) == (False, None)
    # No schedule was recorded (the stories never went through the dispatcher): nothing proves an order.
    assert claim_order(["S-1", "S-4"], depends, None) == (False, None)
    assert claim_order(["S-1", "S-2"], depends, None) == (True, ORDERED_BY_DEPENDS_ON)
    # A dependency cycle or an unknown id never raises; a cycle orders nothing.
    assert claim_order(["A", "B"], {"A": ["B"], "B": ["A"]}, None) == (False, None)
    assert claim_order(["X", "Y"], {}, set()) == (True, ORDERED_BY_FANOUT)


def test_claimed_files_keeps_every_claim_and_only_the_unordered_findings() -> None:
    findings = [
        _claim("a.py", "S-1", "S-2"),
        "S-2 was ready but the cap of 1 was reached",
        _claim("it's.py", "S-4", "S-5"),
    ]
    entries, kept = claimed_files(findings, {"S-2": ["S-1"]}, {frozenset(("S-4", "S-5"))})
    assert entries == [
        {"path": "a.py", "stories": ["S-1", "S-2"], "ordered": True, "by": "depends_on"},
        {
            "path": "it's.py",
            "stories": ["S-4", "S-5"],
            "ordered": False,
            "by": None,
            "reason": "in flight together",  # an unordered claim says why
        },
    ]
    assert (
        kept == findings[1:]
    ), "the ordered claim is no longer a finding; the rest keep their order"
    assert (ORDERED_BY_DEPENDS_ON, ORDERED_BY_FANOUT) == ("depends_on", "fanout")
    assert PATH_EDITED_IN_ORDER == "path_edited_in_order"


def test_an_ordered_pair_editing_one_file_is_not_a_finding() -> None:
    """Two stories the design orders by `depends_on` list one file: recorded `ordered: true`, no
    finding, nothing left standing."""
    stories = (
        writes(story_of("S-1"), "svc/a"),
        writes(story_of("S-2", depends_on=["S-1"]), "svc/b"),
    )
    pool, record, ledger = _fan_out(*stories)
    assert not pool.together("S-1", "S-2")
    assert record["claimed_files"] == [
        {"path": SHARED, "stories": ["S-1", "S-2"], "ordered": True, "by": "depends_on"}
    ]
    assert record[PATH_EDITED_IN_ORDER] == 1 and record[PATH_CLAIMED_TWICE] == 0
    assert not [f for f in record["findings"] if CLAIMED_TWICE_MARK in f]
    assert standing_findings(ledger) == []


def test_a_pair_the_fan_out_serialised_is_ordered_by_the_fan_out() -> None:
    """No `depends_on`; the declared write sets nest, so the dispatcher runs one after the other."""
    stories = (writes(story_of("S-1"), "svc/src"), writes(story_of("S-2"), "svc/src/deep"))
    pool, record, ledger = _fan_out(*stories)
    assert not pool.together("S-1", "S-2")
    assert record["claimed_files"] == [
        {"path": SHARED, "stories": ["S-1", "S-2"], "ordered": True, "by": "fanout"}
    ]
    assert record[PATH_EDITED_IN_ORDER] == 1 and record[PATH_CLAIMED_TWICE] == 0
    assert standing_findings(ledger) == []


def test_a_concurrent_claim_is_unordered_and_a_finding() -> None:
    """Disjoint declared write sets, no dependency: the two ran together and both list the file."""
    stories = (writes(story_of("S-1"), "svc/a"), writes(story_of("S-2"), "svc/b"))
    pool, record, ledger = _fan_out(*stories)
    assert pool.together("S-1", "S-2")
    assert record["claimed_files"] == [
        {
            "path": SHARED,
            "stories": ["S-1", "S-2"],
            "ordered": False,
            "by": None,
            "reason": "in flight together",
        }
    ]
    assert record[PATH_EDITED_IN_ORDER] == 0 and record[PATH_CLAIMED_TWICE] == 1
    assert len([f for f in record["findings"] if CLAIMED_TWICE_MARK in f]) == 1
    assert [(f["node"], f["kind"]) for f in standing_findings(ledger)] == [
        ("developer", PATH_CLAIMED_TWICE)
    ]
