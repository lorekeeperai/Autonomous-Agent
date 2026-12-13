"""End-to-end checks, one test, one block per criterion.

The first test drives *the dump carries the re-ask outcome fields* end to end: one synthetic run
directory through `flow_facts.collect`, every field read from the document it returns; then the
harness-only log through its own check. The second test holds the other
criteria (a gate row read from another source than its baseline, an untouched module that does not
compile at baseline, a new failure citing a baseline id, a child's log read in the turn after the
command that writes it) and runs where the tests it calls exist. Synthetic names only.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import flow_facts
from tests.unit import test_aa700_harness_only_log as harness_log
from tests.unit.dump_keys import named

TASK = "task-a"
HEADING = "Validation failed for StoryDetails. Please fix the following errors:"
REFUSED_FIELD = "- Field 'stories -> 0 -> emits': Value error, 1 entry is not an identifier"


def _dir(tmp_path: Path, name: str) -> Path:
    made = tmp_path / name
    made.mkdir()
    return made


def _events() -> list[dict[str, Any]]:
    researcher = "architect_design[research-1.1]"
    return [
        {
            "node": "run_spaces",
            "phase": "resolved",
            "corpus": 9,
            "space_ids": 8,
            "spaces_unmatched": 1,
        },
        {
            "node": "tool",
            "phase": "attempt",
            "role": researcher,
            "tool": "search_code",
            "args": {"query": "a"},
        },
        {"node": "search_scope", "phase": "defaulted", "role": researcher, "tool": "search_code"},
        {"node": "design_gate", "phase": "scope", "surfaces": [], "in_scope": []},
        {
            "node": "architect_design",
            "phase": "scope_reask",
            "round": 1,
            "issues": [{"kind": "unwritten_undecided", "surface": "svc-a", "term": "a term"}],
            "taken": True,
            "left": [],
            "retried": True,
            "reasoning_dropped": 2,
        },
        {
            "node": "blast_radius",
            "phase": "late_fetch",
            "role": "architect_design",
            "late_fetched": ["svc-b@main"],
            "pages": 2,
            "affected": ["svc-c@main"],
            "errors": 0,
        },
        {
            "node": "blast_radius",
            "phase": "reach",
            "role": "architect_design",
            "affected": 1,
            "covered": [],
            "dismissed": [],
            "unaddressed": [],
            "late_fetched": ["svc-b@main"],
        },
        {
            "node": "tool",
            "phase": "result",
            "role": "architect_design[segment-1]",
            "seq": 3,
            "tool": "StoryDetails",
            "ok": False,
            "error": f"{HEADING}\n{REFUSED_FIELD}",
        },
        {
            "node": "segment",
            "phase": "emits_not_identifiers",
            "role": "architect_design",
            "segment": 1,
            "stories": [{"story": "S-1", "entries": 2}],
        },
        {
            "node": "context",
            "phase": "cleared",
            "role": "developer[S-1]",
            "context_tokens": 100_100,
            "results": 3,
            "chars_before": 900,
            "chars_after": 300,
            "kept_latest_views": 1,
            "reasoning_dropped": 1,
        },
    ]


def _synthetic_run(root: Path) -> Path:
    run = root / "benchmark-synthetic"
    x_dir = run / "aa-runs" / f"{TASK}-x-1"
    x_dir.mkdir(parents=True)
    (x_dir / "trace.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in _events()), encoding="utf-8"
    )
    (run / "run-meta.json").write_text(
        json.dumps(
            {
                "task": TASK,
                "gate_width": 2,
                "gate_early_baselines": True,
                "deviations": ["a sentence no constant spells"],
            }
        ),
        encoding="utf-8",
    )
    row = {"arm": "a", "trial": 1, "task_id": TASK, "status": "ok", "baseline_repairs": {}}
    (run / "trials.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    (run / "harness.log").write_text(
        "WARNING pool: Connection pool is full, discarding connection: host-a\n"
        f"[{TASK}] arm x trial 1: > note: usage - the harvest accounts for 10 billed tokens\n",
        encoding="utf-8",
    )
    return run


def test_exit_criteria_open_issues_after_aa_657_681(tmp_path: Path) -> None:
    # Items 10 and 18: the dump carries the re-ask outcome fields ...
    facts = flow_facts.collect(_synthetic_run(_dir(tmp_path, "dump")))
    x, meta = facts["x"], facts["meta"]
    reask = x["scope"]["design_reask"]
    assert (reask["round"], reask["retried"], reask["reasoning_dropped"]) == (1, True, 2)
    assert (reask["issues"], reask["taken"], reask["left"]) == (1, True, 0)

    # ... and the other fields a FLOW document reads from the record.
    researchers = x["search_code_scope"]["architect_design"]["researchers"]
    assert researchers["defaulted"] == 1 and researchers["scope"] == "scoped 0 of 1, defaulted 1"
    assert x["run_spaces"] == {"corpus": 9, "space_ids": 8, "spaces_unmatched": 1}
    late = x["blast_radius"]["late_fetched"]
    assert late == {"seeds": ["svc-b@main"], "pages": 2, "affected": ["svc-c@main"], "errors": 0}
    assert x["blast_radius"]["reach"]["architect_design"]["late_fetched"] == ["svc-b@main"]
    assert x["context_cleared"][0]["reasoning_dropped"] == 1
    trace = x["trace"]
    (rejection,) = trace["tool_errors"]["events"]
    assert rejection["first_line"] == HEADING and rejection["first_error"] == REFUSED_FIELD
    assert trace["output_tools"]["StoryDetails"]["rejected_fields"] == {"emits": 1}
    want = {
        "description_truncated": {"events": 0, "stories": 0},
        # This event carries no once-per-entry totals.
        "emits_not_identifiers": {
            "events": 1,
            "stories": 1,
            "entries": 2,
            "entries_distinct": {"not_applicable": flow_facts.NO_ONCE_PER_ENTRY_TOTALS},
            "stories_reasked": {"not_applicable": flow_facts.NO_ONCE_PER_ENTRY_TOTALS},
            # The same total read across events, and the segments answered again.
            "entries_distinct_across_events": {
                "not_applicable": flow_facts.NO_ONCE_PER_ENTRY_TOTALS
            },
            "segments_repeated": 0,
        },
    }
    assert named(trace["segment_findings"], want) == want
    assert facts["arms"]["a"]["baseline_repairs"]["declared_in_module"] == []
    assert meta["gate_width"] == 2 and meta["gate_early_baselines"] is True
    assert set(meta["deviation_names"][0]) == {"not_applicable"}
    want = {
        "sources": ["harness.log"],
        "connection_pool_full": 1,
        "usage_notes": 1,
    }
    assert named(facts["run"]["harness_log"], want) == want

    # A run recorded without the fields says so, field by field, never with a bare null.
    older = _dir(tmp_path, "older") / "benchmark-older"
    older_x = older / "aa-runs" / f"{TASK}-x-1"
    older_x.mkdir(parents=True)
    reask_before = {key: value for key, value in _events()[4].items() if key in {"node", "phase"}}
    (older_x / "trace.jsonl").write_text(
        json.dumps(_events()[3]) + "\n" + json.dumps({**reask_before, "taken": True}) + "\n",
        encoding="utf-8",
    )
    before = flow_facts.collect(older)
    for value in (
        before["x"]["scope"]["design_reask"]["round"],
        before["x"]["scope"]["design_reask"]["retried"],
        before["x"]["scope"]["design_reask"]["reasoning_dropped"],
        before["x"]["run_spaces"],
        before["x"]["blast_radius"]["late_fetched"],
        before["run"]["harness_log"],
    ):
        assert set(value) == {"not_applicable"} and value["not_applicable"], value

    # The harness's own lines are also written to their own file.
    harness_log.test_the_harness_lines_are_also_written_to_their_own_file(_dir(tmp_path, "logs"))


SIBLING_CRITERIA = (
    # a gate row whose source differs from its baseline's is not reported comparable
    (
        "tests.harness.test_aa686_gate_row_source_mismatch",
        "test_the_dump_names_incomparable_rows_and_lists_them_as_failed_rows",
        False,
    ),
    # an untouched module that does not compile at baseline is not blamed on the run
    (
        "tests.unit.test_aa689_baseline_modules_not_compiling",
        "test_an_untouched_module_on_the_baseline_list_is_not_blamed_on_the_run",
        True,
    ),
    # a new failure citing a baseline id stays new
    (
        "tests.unit.test_aa690_failing_new_leading_id",
        "test_a_new_failure_citing_a_baseline_id_stays_new",
        True,
    ),
    # a child's brief says to read a log in the turn after the command that writes it
    (
        "tests.unit.test_aa697_log_read_next_turn",
        "test_every_shell_brief_says_to_read_the_log_in_the_next_turn",
        False,
    ),
)


def test_exit_criteria_of_the_sibling_units(tmp_path: Path) -> None:
    missing = [m for m, _, _ in SIBLING_CRITERIA if importlib.util.find_spec(m) is None]
    if missing:
        pytest.skip(f"sibling units not merged here: {len(missing)} of {len(SIBLING_CRITERIA)}")
    for number, (module, name, wants_dir) in enumerate(SIBLING_CRITERIA):
        check = getattr(importlib.import_module(module), name)
        if wants_dir:
            check(_dir(tmp_path, f"criterion-{number}"))
        else:
            check()
