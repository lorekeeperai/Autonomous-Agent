"""The fan-out record's trace line is capped as a whole.

Each list of the record is capped at twenty entries, and a wide fan-out with every list full
would still pass the event byte budget. The line is held to the budget itself: when the per-list
cap is not enough the heaviest list keeps fewer entries, each cut list still ends with the count it
dropped, and the line says which lists the budget shortened. A line that fits is not shortened.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from autonomous_agent.activity import MAX_EVENT_BYTES, OVERSIZE, log_audit_event
from autonomous_agent.harness import flow_facts
from autonomous_agent.nodes.dev_pool import (
    FINDING_COUNTS,
    LEDGER_FAN_OUT,
    _capped_for_trace,
    finding_counts,
)

ENVELOPE = {"node": "developer", "phase": "fanout", "role": "developer"}
MARK = re.compile(r"^«(\d+) more»$")


def _wide(extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """A fan-out of thirty stories with every list longer than the per-list cap."""
    stories = [f"S-{n}" for n in range(1, 31)]
    files = [
        {
            "path": f"unit-{n % 3}/src/main/pkg/module_{n:02d}/handler_of_things.py",
            "stories": [stories[n % 30], stories[(n + 1) % 30]],
            "ordered": n % 2 == 0,
            **({"by": "depends_on"} if n % 2 == 0 else {"reason": "ran together"}),
        }
        for n in range(40)
    ]
    record: dict[str, Any] = {
        "assigned": stories,
        "complete": True,
        "missing": [],
        "findings": [
            f"unit-{n % 3}/src/main/pkg/module_{n:02d}/handler_of_things.py is claimed by 2 "
            f"stories ({stories[n % 30]}, {stories[(n + 1) % 30]}); they ran together"
            for n in range(40)
        ],
        "claimed_files": files,
        "claimed_paths": [
            {"path": f"unit-{n % 3}/src/main/pkg/module_{n:02d}", "stories": stories[n : n + 2]}
            for n in range(28)
        ],
        "test_commands": [
            f"runner --only unit-{n}/tests/test_module_{n:02d}.py" for n in range(30)
        ],
        "verification": {story: {"ran": 3, "passed": 3, "command": "runner"} for story in stories},
        **(extra or {}),
    }
    record[FINDING_COUNTS] = finding_counts(record)
    return record


def _line(capped: dict[str, Any]) -> int:
    return len(json.dumps({**ENVELOPE, **capped}).encode())


def test_a_wide_fan_out_line_stays_under_the_budget_and_says_what_it_cut() -> None:
    record = _wide()
    capped = _capped_for_trace(record, ENVELOPE)
    assert _line(capped) <= MAX_EVENT_BYTES
    # Every cut list ends with the number it dropped, and the two add up to the record's list.
    for key in ("assigned", "findings", "claimed_files", "claimed_paths", "test_commands"):
        mark = MARK.match(str(capped[key][-1]))
        assert mark is not None, key
        assert len(capped[key]) - 1 + int(mark[1]) == len(record[key]), key
        assert capped[key][:-1] == record[key][: len(capped[key]) - 1], key
        assert f"{key} ({len(record[key])})" in capped["truncated_here"]
    assert str(MAX_EVENT_BYTES) in capped["truncated_here"], "the line names its byte budget"
    assert LEDGER_FAN_OUT in capped["truncated_here"]
    # The exact counts are never cut: the reader needs no list to be whole.
    assert capped[FINDING_COUNTS] == record[FINDING_COUNTS]
    assert capped["complete"] is True


def test_a_new_key_cannot_push_the_line_past_the_budget(tmp_path: Path) -> None:
    record = _wide({"a_key_added_later": {"note": "n" * 600}, "another": list(range(15))})
    capped = _capped_for_trace(record, ENVELOPE)
    assert _line(capped) <= MAX_EVENT_BYTES
    assert capped["a_key_added_later"] == record["a_key_added_later"]
    ledger: Any = {"run_dir": str(tmp_path)}
    log_audit_event(ledger, {**ENVELOPE, **capped})
    written = json.loads((tmp_path / "trace.jsonl").read_text(encoding="utf-8"))
    assert written.get("args_omitted") != OVERSIZE


def test_a_line_within_the_budget_is_what_the_per_list_cap_made_it() -> None:
    narrow = {"assigned": ["S-1", "S-2"], "complete": True, "findings": ["one"], "missing": []}
    assert _capped_for_trace(narrow, ENVELOPE) == narrow
    assert _capped_for_trace(narrow) == narrow
    # Longer than the per-list cap and far under the budget: twenty entries and the mark.
    longer: dict[str, Any] = {"assigned": [f"S-{n}" for n in range(30)], "complete": True}
    capped = _capped_for_trace(longer, ENVELOPE)
    assert capped["assigned"] == [*longer["assigned"][:20], "«10 more»"]
    assert capped["truncated_here"].startswith(
        "this trace line caps each list at 20; assigned (30)"
    )
    assert str(MAX_EVENT_BYTES) not in capped["truncated_here"]


def test_the_dump_reads_a_line_the_budget_shortened() -> None:
    record = _wide()
    event = {**ENVELOPE, **_capped_for_trace(record, ENVELOPE)}
    findings = flow_facts._standing_findings([event])
    assert findings["counts"] == record[FINDING_COUNTS] and findings["counts_exact"] is True
    kept = len(event["claimed_files"]) - 1
    assert findings["cut"]["claimed_files"] == 40 - kept
    assert len(findings["claimed_files"]) == kept
