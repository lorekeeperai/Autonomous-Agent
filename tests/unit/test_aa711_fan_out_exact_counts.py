"""The fan-out event carries exact counts beside its capped lists, the dump reads them, and
`status.md` has a line for edits made in order.

Every list of the fan-out trace line is capped at 20 entries. The record carries `finding_counts` -
the true length of each list and the claims by what ordered them and by why they are unordered - and
the dump prefers it to recounting the capped lists.
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Any

from autonomous_agent.harness import flow_facts
from autonomous_agent.nodes.dev_pool import (
    FINDING_COUNTS,
    LEDGER_FAN_OUT,
    PATH_EDITED_IN_ORDER,
    PHASE_FANOUT,
    UNORDERED_NOT_LANDED,
    UNORDERED_TOGETHER,
    DevPool,
    finding_counts,
)
from autonomous_agent.nodes.terminal import EDITED_IN_ORDER_LABEL, _edited_in_order_line
from autonomous_agent.standing import PATH_CLAIMED_TWICE
from tests.unit.test_design_gate import design as design_of
from tests.unit.test_design_gate import story as story_of
from tests.unit.test_dev_pool import slice_of
from tests.unit.test_dev_pool_node import Pool, _ledger, node_input, trace_events, writes
from tests.unit.test_task_gate import implementation, task
from tests.unit.test_test_repair_renderings import _ledger as _status_ledger
from tests.unit.test_test_repair_renderings import _status

TOGETHER = [f"svc/shared/T{i}.java" for i in range(25)]
IN_ORDER = [f"svc/shared/O{i}.java" for i in range(22)]
GREEN = {
    "build_ok": True,
    "compiled": True,
    "workspace_present": True,
    "tests_passed": 9,
    "tests_failed": 0,
    "status_markdown": "green",
}


def _plan(sid: str, files: list[str]) -> Any:
    return slice_of(
        sid,
        task("1", stories=[sid], reqs=["R-1"], done=True),
        impl=implementation(files_modified=files, tests_added=[f"tests/{sid}_test.py"]),
    )


def _fan_out(tmp_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """S-1 and S-2 run together and both list 25 files; S-3 depends on S-1 and lists 22 of its files.
    The ledger and the fan-out trace event."""
    stories = (
        writes(story_of("S-1"), "svc/a"),
        writes(story_of("S-2"), "svc/b"),
        writes(story_of("S-3", depends_on=["S-1"]), "svc/c"),
    )
    pool = Pool(
        plans={
            "S-1": _plan("S-1", [*TOGETHER, *IN_ORDER]),
            "S-2": _plan("S-2", TOGETHER),
            "S-3": _plan("S-3", IN_ORDER),
        }
    )
    led = _ledger(tmp_path)
    asyncio.run(DevPool(pool, led).invoke_async(node_input(design_of(*stories))))
    event = next(e for e in trace_events(led) if e.get("phase") == PHASE_FANOUT)
    return dict(led), event


def test_finding_counts_is_pure_and_counts_every_list() -> None:
    files = [
        {"path": "a", "stories": ["S-1", "S-2"], "ordered": True, "by": "depends_on"},
        {"path": "b", "stories": ["S-1", "S-3"], "ordered": True, "by": "fanout"},
        {"path": "c", "stories": ["S-1", "S-3"], "ordered": True, "by": "fanout"},
        {"path": "d", "stories": ["S-4", "S-5"], "ordered": False, "reason": UNORDERED_TOGETHER},
        {"path": "e", "stories": ["S-1", "S-6"], "ordered": False, "reason": UNORDERED_NOT_LANDED},
    ]
    record = {"findings": ["x", "y", "z"], "claimed_files": files, "claimed_paths": [{}]}
    assert finding_counts(record) == {
        "findings": 3,
        "claimed_files": 5,
        "claimed_paths": 1,
        PATH_CLAIMED_TWICE: 2,
        PATH_EDITED_IN_ORDER: 3,
        "ordered_by": {"depends_on": 1, "fanout": 2},
        "unordered_by": {UNORDERED_TOGETHER: 1, UNORDERED_NOT_LANDED: 1},
    }
    assert finding_counts({}) == {
        "findings": 0,
        "claimed_files": 0,
        "claimed_paths": 0,
        PATH_CLAIMED_TWICE: 0,
        PATH_EDITED_IN_ORDER: 0,
        "ordered_by": {},
        "unordered_by": {},
    }
    assert FINDING_COUNTS == "finding_counts"


def test_the_event_carries_exact_counts_beside_its_capped_lists(tmp_path: Path) -> None:
    led, event = _fan_out(tmp_path)
    assert len(event["claimed_files"]) == 21 and "claimed_files (47)" in event["truncated_here"]
    counts = event[FINDING_COUNTS]
    assert counts["claimed_files"] == 47
    assert counts[PATH_CLAIMED_TWICE] == 25 and counts[PATH_EDITED_IN_ORDER] == 22
    assert counts["ordered_by"] == {"depends_on": 22}
    assert counts["unordered_by"] == {UNORDERED_TOGETHER: 25}
    assert counts["findings"] == len(led[LEDGER_FAN_OUT]["findings"]) > 20
    assert led[LEDGER_FAN_OUT][FINDING_COUNTS] == counts, "the ledger copy carries them too"


def test_the_dump_reads_the_true_counts_of_a_capped_event(tmp_path: Path) -> None:
    _, event = _fan_out(tmp_path)
    findings = flow_facts._standing_findings([event])
    listed = [f for f in findings["standing"] if f["kind"] == PATH_CLAIMED_TWICE]
    assert len(listed) < 25, "the trace line lists at most its cap"
    assert findings["kinds"][PATH_CLAIMED_TWICE] == 25
    assert findings["path_claimed_twice"] == 25 and findings["path_edited_in_order"] == 22
    assert findings["counts"] == event[FINDING_COUNTS]
    assert findings["counts_exact"] is True
    assert "counts" not in findings["not_applicable"]


def test_the_dump_recounts_an_event_without_the_counts_and_says_so() -> None:
    files = [
        {"path": f"svc/F{i}.java", "stories": ["S-1", "S-2"], "ordered": False, "by": None}
        for i in range(20)
    ]
    claims = [f"'svc/F{i}.java' is claimed by 2 stories (S-1, S-2); …" for i in range(20)]
    capped = {
        "node": "developer",
        "phase": "fanout",
        "findings": [*claims, "«7 more»"],
        "claimed_files": [*files, "«5 more»"],
        "truncated_here": "this trace line caps each list at 20; …",
    }
    findings = flow_facts._standing_findings([capped])
    assert findings["counts_exact"] is False
    assert findings["counts"]["findings"] == 27 and findings["counts"]["claimed_files"] == 25
    assert findings["counts"]["claimed_paths"] is None
    assert findings["counts"]["unordered_by"] == {"not recorded": 20}
    assert "capped" in findings["not_applicable"]["counts"]
    # An event whose lists are whole is exact without the field.
    whole = {"node": "developer", "phase": "fanout", "findings": claims[:2], "claimed_files": []}
    exact = flow_facts._standing_findings([whole])
    assert exact["counts_exact"] is True and exact["counts"]["findings"] == 2
    assert "counts" not in exact["not_applicable"]
    # No fan-out event: nothing to count.
    none = flow_facts._standing_findings([])
    assert none["counts"] is None and none["counts_exact"] is None
    assert "no fan-out event" in none["not_applicable"]["counts"]


def test_status_md_prints_the_ordered_edit_count_only_when_it_is_not_zero(tmp_path: Path) -> None:
    assert _edited_in_order_line({}) == ""  # type: ignore[arg-type]
    assert _edited_in_order_line({LEDGER_FAN_OUT: {PATH_EDITED_IN_ORDER: 0}}) == ""  # type: ignore[arg-type]
    assert _edited_in_order_line({LEDGER_FAN_OUT: {PATH_EDITED_IN_ORDER: True}}) == ""  # type: ignore[arg-type]
    one = _edited_in_order_line({LEDGER_FAN_OUT: {PATH_EDITED_IN_ORDER: 1}})  # type: ignore[arg-type]
    assert one == (
        f"{EDITED_IN_ORDER_LABEL} 1 path a later story edited after an earlier one "
        "(expected, not a finding)"
    )
    # The whole document: byte-identical at zero and without the key, one more line otherwise.
    payload = {"assigned": ["S-1", "S-2"]}
    led = _status_ledger(tmp_path / "none")
    led[LEDGER_FAN_OUT] = dict(payload)
    led_zero = _status_ledger(tmp_path / "zero")
    led_zero[LEDGER_FAN_OUT] = {**payload, PATH_EDITED_IN_ORDER: 0}
    led_some = _status_ledger(tmp_path / "some")
    led_some[LEDGER_FAN_OUT] = {**payload, PATH_EDITED_IN_ORDER: 22}

    def rendered(ledger: Any, name: str) -> str:
        """The document with what differs between two run directories made the same."""
        text = _status(ledger, GREEN).replace(str(tmp_path / name), "<root>")
        return re.sub(r"\d{8}T\d{4}", "<stamp>", text)

    before, zero, some = (
        rendered(led, "none"),
        rendered(led_zero, "zero"),
        rendered(led_some, "some"),
    )
    assert EDITED_IN_ORDER_LABEL not in before
    assert zero == before
    line = (
        f"{EDITED_IN_ORDER_LABEL} 22 paths a later story edited after an earlier one "
        "(expected, not a finding)"
    )
    assert some.replace(f"\n\n{line}", "", 1) == before and some != before
