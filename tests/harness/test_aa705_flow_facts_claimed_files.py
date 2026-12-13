"""The facts dump's `x.findings` carries the fan-out's `claimed_files` and both counts - the claims
of stories that ran together (`path_claimed_twice`, the finding) and the ones edited in order
(`path_edited_in_order`) - and `not_applicable` with the reason on a run recorded without the field.
"""

from __future__ import annotations

from typing import Any

from autonomous_agent.harness import flow_facts

UNORDERED = "'svc/Shared.java' is claimed by 2 stories (S-3, S-4); the merged implementation …"
FILES = [
    {"path": "svc/Base.java", "stories": ["S-1", "S-2"], "ordered": True, "by": "depends_on"},
    {"path": "svc/Util.java", "stories": ["S-1", "S-3"], "ordered": True, "by": "fanout"},
    {"path": "svc/Shared.java", "stories": ["S-3", "S-4"], "ordered": False, "by": None},
]


def _fanout(**fields: Any) -> dict[str, Any]:
    return {"node": "developer", "phase": "fanout", "role": "developer", **fields}


def test_the_dump_counts_the_ordered_and_the_unordered_claims() -> None:
    findings = flow_facts._standing_findings([_fanout(findings=[UNORDERED], claimed_files=FILES)])
    assert findings["claimed_files"] == FILES
    assert findings["path_claimed_twice"] == 1
    assert findings["path_edited_in_order"] == 2
    assert [f["kind"] for f in findings["standing"]] == ["path_claimed_twice"]
    assert findings["kinds"] == {"path_claimed_twice": 1}
    assert findings["not_applicable"] == {}


def test_a_record_before_the_field_reads_not_applicable() -> None:
    """An older fan-out event: every claim is a finding, as it was written; the order is unknown."""
    findings = flow_facts._standing_findings([_fanout(findings=[UNORDERED], claimed_paths=[])])
    assert findings["claimed_files"] is None
    assert findings["path_claimed_twice"] == 1
    assert findings["path_edited_in_order"] is None
    # And no list to count the landing-path matches of.
    assert set(findings["not_applicable"]) == {
        "claimed_files",
        "path_edited_in_order",
        "path_match",
    }
    assert "AA-705" in findings["not_applicable"]["path_edited_in_order"]


def test_a_run_without_a_fan_out_reads_not_applicable_too() -> None:
    findings = flow_facts._standing_findings(None)
    assert findings["claimed_files"] is None and findings["path_claimed_twice"] == 0
    assert findings["path_edited_in_order"] is None
    assert "no fan-out event" in findings["not_applicable"]["path_edited_in_order"]


def test_the_events_own_counts_win_over_its_capped_lists() -> None:
    capped = [*FILES[:1], "«40 more»"]
    event = _fanout(
        findings=[], claimed_files=capped, path_claimed_twice=3, path_edited_in_order=38
    )
    findings = flow_facts._standing_findings([event])
    assert findings["claimed_files"] == FILES[:1]
    assert (findings["path_claimed_twice"], findings["path_edited_in_order"]) == (3, 38)
