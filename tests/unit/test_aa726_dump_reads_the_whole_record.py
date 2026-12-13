"""The facts dump reads what the record already holds.

* The `segment`/`story_reask` and `segment`/`emits_not_identifiers` events carry once-per-entry
  totals (`not_identifiers`, `entries`, `reasked`). `trace.segment_findings.emits_not_identifiers`
  has `entries_distinct` and `stories_reasked`, `trace.story_reask` has `not_identifiers` and
  `stories_reasked` - read from the event, `not_applicable` with the reason on a trace whose
  events carry no totals.
* When the fan-out trace line was cut, `x.findings.standing`, `claimed_files` and `claimed_paths`
  are completed from the record `texts` is read from, each with its `*_source`; without a record
  they stay the capped lists and `x.findings.capped` says why.
* The reason names the run whose arm row was never journalled.

Synthetic run directories under `tmp_path`; synthetic names only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autonomous_agent.harness.flow_facts import (
    LIST_CUT_NO_RECORD,
    NO_ONCE_PER_ENTRY_TOTALS,
    TEXTS_CUT_NO_RECORD,
    _segment_findings,
    _standing_findings,
    _story_reask,
    _x,
)

CAP = 20
TEXTS = [
    f"'svc/File{n}.java' is claimed by 2 stories (S-{n}, S-{n + 1}); the merged implementation …"
    for n in range(1, 26)
]
FILES = [
    {
        "path": f"svc/File{n}.java",
        "stories": [f"S-{n}", f"S-{n + 1}"],
        "ordered": n > 23,
        "by": None,
    }
    for n in range(1, 26)
]
PATHS = [f"svc/File{n}.java: S-{n} -> S-{n + 1}" for n in range(1, 26)]


def _cut(values: list[Any]) -> list[Any]:
    return [*values[:CAP], f"«{len(values) - CAP} more»"]


def _fanout(**fields: Any) -> dict[str, Any]:
    return {"node": "developer", "phase": "fanout", "role": "developer", **fields}


def _reask(**fields: Any) -> dict[str, Any]:
    return {
        "node": "segment",
        "phase": "story_reask",
        "role": "architect",
        "segment": 1,
        # One story refused on both fields; `shared.topic` is an entry of both.
        "stories": [
            {"story": "S-1", "field": "emits", "taken": False},
            {"story": "S-1", "field": "api", "taken": False},
        ],
        "taken": 0,
        "held": [],
        "emits_not_identifiers": 1,
        "api_not_identifiers": 1,
        "description_truncated": 0,
        **fields,
    }


def _kept(**fields: Any) -> dict[str, Any]:
    return {
        "node": "segment",
        "phase": "emits_not_identifiers",
        "role": "architect",
        "segment": 1,
        "stories": [
            {"story": "S-1", "entries": 1},
            {"story": "S-1", "entries": 1, "field": "api"},
        ],
        **fields,
    }


# --- 1. the once-per-entry totals ---------------------------------------------------------------


def test_an_entry_in_both_fields_counts_one_in_the_segment_finding() -> None:
    emits = _segment_findings([_kept(entries=1, reasked=1)])["emits_not_identifiers"]
    # The per-field keys: the per-field rows and their sum.
    assert (emits["events"], emits["stories"], emits["entries"]) == (1, 2, 2)
    assert emits["entries_distinct"] == 1
    assert emits["stories_reasked"] == 1
    two = _segment_findings([_kept(entries=1, reasked=1), _kept(segment=2, entries=3, reasked=2)])
    assert two["emits_not_identifiers"]["entries_distinct"] == 4
    assert two["emits_not_identifiers"]["stories_reasked"] == 3


def test_a_segment_event_before_the_totals_reads_not_applicable() -> None:
    emits = _segment_findings([_kept()])["emits_not_identifiers"]
    assert emits["entries"] == 2
    assert emits["entries_distinct"] == {"not_applicable": NO_ONCE_PER_ENTRY_TOTALS}
    assert emits["stories_reasked"] == {"not_applicable": NO_ONCE_PER_ENTRY_TOTALS}
    # One event without totals among events with them: the sum would be short, so it is not given.
    mixed = _segment_findings([_kept(entries=1, reasked=1), _kept()])["emits_not_identifiers"]
    assert mixed["entries_distinct"] == {"not_applicable": NO_ONCE_PER_ENTRY_TOTALS}
    # A trace without the event: zeros, as the other keys.
    none = _segment_findings([])["emits_not_identifiers"]
    assert (none["entries_distinct"], none["stories_reasked"]) == (0, 0)
    assert "AA-718" in NO_ONCE_PER_ENTRY_TOTALS


def test_the_reask_block_reads_the_once_per_entry_totals() -> None:
    block = _story_reask([_reask(not_identifiers=1, reasked=1)])
    row = block["segments"][0]
    # The per-field keys: two `{story, field}` rows, one entry counted under each field.
    assert (row["asked"], row["emits_not_identifiers"], row["api_not_identifiers"]) == (2, 1, 1)
    assert row["not_identifiers"] == 1 and row["stories_reasked"] == 1
    assert block["totals"]["not_identifiers"] == 1 and block["totals"]["stories_reasked"] == 1
    assert block["by_role"]["architect"]["stories_reasked"] == 1
    two = _story_reask(
        [
            _reask(not_identifiers=1, reasked=1),
            _reask(segment=2, not_identifiers=2, reasked=1),
            _reask(role="business", not_identifiers=0, reasked=1),
        ]
    )
    assert two["totals"]["not_identifiers"] == 3 and two["totals"]["stories_reasked"] == 3
    assert two["by_role"]["architect"]["stories_reasked"] == 2


def test_a_reask_event_before_the_totals_reads_not_applicable() -> None:
    block = _story_reask([_reask(), _reask(role="business", not_identifiers=2, reasked=1)])
    old, new = block["segments"]
    reason = {"not_applicable": NO_ONCE_PER_ENTRY_TOTALS}
    assert old["not_identifiers"] == reason and old["stories_reasked"] == reason
    assert new["not_identifiers"] == 2 and new["stories_reasked"] == 1
    assert block["by_role"]["architect"]["stories_reasked"] == reason
    assert block["by_role"]["business"]["stories_reasked"] == 1
    assert block["totals"]["not_identifiers"] == reason
    assert block["totals"]["stories_reasked"] == reason
    # A boolean is not a count.
    odd = _story_reask([_reask(not_identifiers=True, reasked="1")])["segments"][0]
    assert odd["not_identifiers"] == reason and odd["stories_reasked"] == reason


# --- 2. the capped lists of the fan-out ---------------------------------------------------------


def _run(tmp_path: Path) -> tuple[Path, Path]:
    run_dir = tmp_path / "run"
    x_dir = run_dir / "aa-runs" / "task-x-1"
    x_dir.mkdir(parents=True)
    event = _fanout(findings=_cut(TEXTS), claimed_files=_cut(FILES), claimed_paths=_cut(PATHS))
    (x_dir / "trace.jsonl").write_text(json.dumps(event) + "\n", encoding="utf-8")
    return run_dir, x_dir


RECORD = {"findings": TEXTS, "claimed_files": FILES, "claimed_paths": PATHS}


def test_a_cut_fan_out_line_with_a_record_yields_the_three_full_lists(tmp_path: Path) -> None:
    run_dir, x_dir = _run(tmp_path)
    (x_dir / "ledger.json").write_text(json.dumps({"developer_fan_out": RECORD}), encoding="utf-8")
    findings = _x(run_dir, x_dir)["findings"]
    assert findings["claimed_files"] == FILES and findings["claimed_files_source"] == "ledger.json"
    assert findings["claimed_paths"] == PATHS and findings["claimed_paths_source"] == "ledger.json"
    assert len(findings["standing"]) == 25 and findings["standing_source"] == "ledger.json"
    assert findings["standing"][-1] == {
        "node": "developer",
        "kind": "path_claimed_twice",
        "text": TEXTS[-1].split(";", 1)[0],
    }
    assert findings["capped"] == {}
    assert findings["path_edited_in_order"] == 2


def test_the_journal_row_completes_the_lists_too(tmp_path: Path) -> None:
    run_dir, x_dir = _run(tmp_path)
    (run_dir / "trials.jsonl").write_text(
        json.dumps({"arm": "x", "developer_fan_out": RECORD}) + "\n", encoding="utf-8"
    )
    findings = _x(run_dir, x_dir)["findings"]
    assert findings["claimed_files"] == FILES and findings["claimed_files_source"] == "trials.jsonl"
    assert findings["claimed_paths_source"] == "trials.jsonl"
    assert findings["standing_source"] == "trials.jsonl" and len(findings["standing"]) == 25


def test_without_a_record_the_lists_stay_capped_and_say_why(tmp_path: Path) -> None:
    run_dir, x_dir = _run(tmp_path)
    findings = _x(run_dir, x_dir)["findings"]
    assert findings["claimed_files"] == FILES[:CAP]
    # One shape for the capped lists - no cut mark; `cut` says what the line dropped.
    assert findings["claimed_paths"] == PATHS[:CAP]
    assert findings["cut"] == dict.fromkeys(("standing", "claimed_files", "claimed_paths"), 5)
    assert len(findings["standing"]) == CAP
    assert findings["standing_source"] == "trace"
    assert findings["claimed_files_source"] == "trace"
    assert findings["claimed_paths_source"] == "trace"
    assert findings["capped"] == dict.fromkeys(
        ("standing", "claimed_files", "claimed_paths"), LIST_CUT_NO_RECORD
    )


def test_a_record_without_one_list_completes_the_others(tmp_path: Path) -> None:
    run_dir, x_dir = _run(tmp_path)
    (x_dir / "ledger.json").write_text(
        json.dumps({"developer_fan_out": {"findings": TEXTS, "claimed_paths": PATHS}}),
        encoding="utf-8",
    )
    findings = _x(run_dir, x_dir)["findings"]
    assert findings["claimed_paths"] == PATHS and findings["standing_source"] == "ledger.json"
    assert findings["claimed_files"] == FILES[:CAP] and findings["claimed_files_source"] == "trace"
    assert findings["capped"] == {"claimed_files": LIST_CUT_NO_RECORD}


def test_lists_that_were_not_cut_are_the_trace_lines_own() -> None:
    event = _fanout(findings=TEXTS[:3], claimed_files=FILES[:3], claimed_paths=PATHS[:3])
    findings = _standing_findings([event], RECORD, "ledger.json")
    assert findings["claimed_files"] == FILES[:3] and findings["claimed_files_source"] == "trace"
    assert findings["claimed_paths"] == PATHS[:3] and findings["claimed_paths_source"] == "trace"
    assert len(findings["standing"]) == 3 and findings["standing_source"] == "trace"
    assert findings["capped"] == {}
    # A fan-out event without the lists, and a trace without one: no list, no source.
    old = _standing_findings([_fanout(findings=TEXTS[:3])])
    assert old["claimed_files_source"] is None and old["claimed_paths_source"] is None
    none = _standing_findings([])
    assert none["standing_source"] == "trace" and none["capped"] == {}
    assert none["claimed_files_source"] is None


# --- 3. a run whose arm row was never journalled ------------------------------------------------


def test_the_reason_names_the_run_whose_arm_row_was_never_journalled() -> None:
    for reason in (TEXTS_CUT_NO_RECORD, LIST_CUT_NO_RECORD):
        assert "never journalled" in reason
        assert "ledger.json" in reason and "trials.jsonl" in reason
