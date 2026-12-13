"""The fan-out record carries a shape version.

A zero count is omitted from the record to save bytes of its trace line (`finding_counts` writes
`path_match` only when a claim met a recorded landing path). The record says its shape: a
versioned record without the count reads zero, an unversioned one reads a recount of a whole
list, not applicable when the list was cut.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from autonomous_agent.harness.flow_facts import PATH_MATCH_FROM_CAPPED, _standing_findings
from autonomous_agent.nodes.dev_pool import (
    FINDING_COUNTS,
    LEDGER_FAN_OUT,
    PHASE_FANOUT,
    RECORD_SHAPE,
    RECORD_SHAPE_VERSION,
    DevPool,
    finding_counts,
)
from tests.unit.test_aa711_fan_out_exact_counts import _plan
from tests.unit.test_design_gate import design as design_of
from tests.unit.test_design_gate import story as story_of
from tests.unit.test_dev_pool_node import Pool, _ledger, node_input, trace_events, writes

ZEROS = {"exact": 0, "repository": 0, "trailing": 0}


def _event(shape: int | None, files: list[Any]) -> dict[str, Any]:
    """A fan-out event whose counts hold no `path_match`, with or without a shape version."""
    counts = finding_counts({"findings": [], "claimed_files": [], "claimed_paths": []})
    assert "path_match" not in counts
    event: dict[str, Any] = {
        "node": "developer",
        "phase": "fanout",
        "findings": [],
        "claimed_files": files,
        FINDING_COUNTS: counts,
    }
    if shape is not None:
        event[RECORD_SHAPE] = shape
    return event


CUT = [{"path": "a", "stories": ["S-1", "S-2"], "ordered": True, "by": "fanout"}, "«30 more»"]


def test_a_versioned_record_without_the_count_reads_zero() -> None:
    assert RECORD_SHAPE == "shape" and RECORD_SHAPE_VERSION >= 1
    findings = _standing_findings([_event(RECORD_SHAPE_VERSION, CUT)])
    assert findings["path_match"] == ZEROS
    assert "path_match" not in findings["not_applicable"]


def test_an_unversioned_record_without_the_count_reads_not_applicable() -> None:
    findings = _standing_findings([_event(None, CUT)])
    assert findings["path_match"] is None
    assert findings["not_applicable"]["path_match"] == PATH_MATCH_FROM_CAPPED
    # Not a version: a flag, a string, a zero.
    for shape in (True, "1", 0):
        event = _event(None, CUT)
        event[RECORD_SHAPE] = shape
        assert _standing_findings([event])["path_match"] is None, shape


def test_an_unversioned_record_with_a_whole_list_is_recounted_as_before() -> None:
    files = [{"path": "a", "stories": ["S-1", "S-2"], "ordered": False, "path_match": "trailing"}]
    findings = _standing_findings([_event(None, files)])
    assert findings["path_match"] == {**ZEROS, "trailing": 1}


def test_the_fan_out_writes_its_shape_on_the_line_and_in_the_ledger(tmp_path: Path) -> None:
    stories = (writes(story_of("S-1"), "svc/a"), writes(story_of("S-2"), "svc/b"))
    pool = Pool(
        plans={"S-1": _plan("S-1", ["svc/a/one.py"]), "S-2": _plan("S-2", ["svc/b/two.py"])}
    )
    led = _ledger(tmp_path)
    asyncio.run(DevPool(pool, led).invoke_async(node_input(design_of(*stories))))
    event = next(e for e in trace_events(led) if e.get("phase") == PHASE_FANOUT)
    assert event[RECORD_SHAPE] == RECORD_SHAPE_VERSION
    assert led[LEDGER_FAN_OUT][RECORD_SHAPE] == RECORD_SHAPE_VERSION
    assert "path_match" not in event[FINDING_COUNTS]
    assert _standing_findings([event])["path_match"] == ZEROS
