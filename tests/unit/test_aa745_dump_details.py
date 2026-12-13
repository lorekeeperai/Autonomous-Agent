"""Details of the facts dump.

* The capped lists of `x.findings` share one shape when no record completes them: none keeps the
  trace line's cut mark, `x.findings.cut` says how many entries the line dropped.
* With several cut fan-out events the record - the last fan-out's - completes the last event only.
* The once-per-entry totals are read across events: a role's segment answered again is one segment.
* A record without a `findings` list still completes the claim lists.
* The claims matched to a landing path are counted by the match used (`x.findings.path_match`).
* The reach counts carry `dismissed_by_design`.
* The dump's docstring and the runbook state this reading.

Synthetic run directories under `tmp_path`; synthetic names only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autonomous_agent.harness import flow_facts
from autonomous_agent.harness.flow_facts import (
    EARLIER_FAN_OUT_CUT,
    LIST_CUT_NO_RECORD,
    NO_DISMISSED_BY_DESIGN,
    _reach,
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
    {"path": f"svc/File{n}.java", "stories": [f"S-{n}", f"S-{n + 1}"], "ordered": False, "by": None}
    for n in range(1, 26)
]
PATHS = [f"svc/File{n}.java: S-{n} -> S-{n + 1}" for n in range(1, 26)]


def _cut(values: list[Any]) -> list[Any]:
    return [*values[:CAP], f"«{len(values) - CAP} more»"]


def _fanout(**fields: Any) -> dict[str, Any]:
    return {"node": "developer", "phase": "fanout", "role": "developer", **fields}


def _run(tmp_path: Path, *events: dict[str, Any]) -> tuple[Path, Path]:
    run_dir = tmp_path / "run"
    x_dir = run_dir / "aa-runs" / "task-x-1"
    x_dir.mkdir(parents=True)
    (x_dir / "trace.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
    )
    return run_dir, x_dir


# --- 1. one shape for the capped lists ----------------------------------------------------------


def test_capped_lists_share_one_shape_and_say_what_was_dropped() -> None:
    event = _fanout(findings=_cut(TEXTS), claimed_files=_cut(FILES), claimed_paths=_cut(PATHS))
    findings = _standing_findings([event])
    assert findings["claimed_files"] == FILES[:CAP]
    assert findings["claimed_paths"] == PATHS[:CAP]  # no cut mark as its last element
    assert len(findings["standing"]) == CAP
    assert set(findings["capped"]) == {"standing", "claimed_files", "claimed_paths"}
    assert findings["cut"] == {"standing": 5, "claimed_files": 5, "claimed_paths": 5}
    whole = _standing_findings(
        [event], {"findings": TEXTS, "claimed_files": FILES, "claimed_paths": PATHS}, "ledger.json"
    )
    assert whole["cut"] == {} and whole["claimed_paths"] == PATHS


# --- 2. several cut fan-out events --------------------------------------------------------------


def test_the_record_completes_the_last_fan_out_event_only() -> None:
    first = _fanout(findings=_cut(TEXTS), claimed_files=_cut(FILES), claimed_paths=_cut(PATHS))
    later = [text.replace("svc/", "lib/") for text in TEXTS]
    last = _fanout(findings=_cut(later), claimed_files=_cut(FILES), claimed_paths=_cut(PATHS))
    record = {"findings": later, "claimed_files": FILES, "claimed_paths": PATHS}
    findings = _standing_findings([first, last], record, "ledger.json")
    texts = [entry["text"] for entry in findings["standing"]]
    # The first event keeps what its line kept; the record's entries are listed once.
    assert len(texts) == CAP + 25 and len(set(texts)) == len(texts)
    assert sum(1 for text in texts if text.startswith("'svc/")) == CAP
    assert findings["standing_source"] == "ledger.json"
    assert findings["capped"] == {"standing": EARLIER_FAN_OUT_CUT}
    assert findings["cut"] == {"standing": 5}
    assert findings["claimed_files"] == FILES and findings["texts"] == later


# --- 3. the once-per-entry totals across events -------------------------------------------------


def _kept(segment: int, entries: Any, **fields: Any) -> dict[str, Any]:
    return {
        "node": "segment",
        "phase": "emits_not_identifiers",
        "role": "architect",
        "segment": segment,
        "stories": [{"story": f"S-{segment}", "entries": entries}],
        "entries": entries,
        "reasked": 1,
        **fields,
    }


def _reask(segment: int, not_identifiers: int) -> dict[str, Any]:
    return {
        "node": "segment",
        "phase": "story_reask",
        "role": "architect",
        "segment": segment,
        "stories": [{"story": f"S-{segment}", "field": "emits", "taken": False}],
        "taken": 0,
        "held": [],
        "emits_not_identifiers": not_identifiers,
        "api_not_identifiers": 0,
        "description_truncated": 0,
        "not_identifiers": not_identifiers,
        "reasked": 1,
    }


def test_a_segment_answered_again_is_one_segment_across_events() -> None:
    # Segment 1 was answered twice: its second event counts the same story's entries again.
    emits = _segment_findings([_kept(1, 2), _kept(1, 3), _kept(2, 1)])["emits_not_identifiers"]
    assert emits["entries_distinct"] == 6  # the sum of the events
    assert emits["entries_distinct_across_events"] == 4  # the last event of each segment
    assert emits["segments_repeated"] == 1
    once = _segment_findings([_kept(1, 2), _kept(2, 1)])["emits_not_identifiers"]
    assert once["entries_distinct_across_events"] == 3 and once["segments_repeated"] == 0
    old = dict(_kept(1, 2))
    del old["entries"]
    older = _segment_findings([_kept(1, 2), old])["emits_not_identifiers"]
    assert "not_applicable" in older["entries_distinct_across_events"]
    none = _segment_findings([])["emits_not_identifiers"]
    assert none["entries_distinct_across_events"] == 0 and none["segments_repeated"] == 0


def test_the_reask_totals_read_the_last_event_of_a_segment() -> None:
    totals = _story_reask([_reask(1, 2), _reask(1, 3), _reask(2, 1)])["totals"]
    assert totals["not_identifiers"] == 6
    assert totals["not_identifiers_across_events"] == 4
    assert totals["segments_repeated"] == 1


# --- 4. a record without a findings list --------------------------------------------------------


def test_a_record_without_findings_still_completes_the_claim_lists(tmp_path: Path) -> None:
    event = _fanout(findings=_cut(TEXTS), claimed_files=_cut(FILES), claimed_paths=_cut(PATHS))
    run_dir, x_dir = _run(tmp_path, event)
    (x_dir / "ledger.json").write_text(
        json.dumps({"developer_fan_out": {"claimed_files": FILES, "claimed_paths": PATHS}}),
        encoding="utf-8",
    )
    findings = _x(run_dir, x_dir)["findings"]
    assert findings["claimed_files"] == FILES and findings["claimed_files_source"] == "ledger.json"
    assert findings["claimed_paths"] == PATHS and findings["claimed_paths_source"] == "ledger.json"
    assert findings["texts"] is None and findings["standing_source"] == "trace"
    assert findings["capped"] == {"standing": LIST_CUT_NO_RECORD}


def test_the_first_record_holding_a_list_is_read_per_list(tmp_path: Path) -> None:
    event = _fanout(findings=_cut(TEXTS), claimed_files=_cut(FILES), claimed_paths=_cut(PATHS))
    run_dir, x_dir = _run(tmp_path, event)
    (x_dir / "ledger.json").write_text(
        json.dumps({"developer_fan_out": {"claimed_files": FILES}}), encoding="utf-8"
    )
    (run_dir / "trials.jsonl").write_text(
        json.dumps({"arm": "x", "developer_fan_out": {"findings": TEXTS}}) + "\n", encoding="utf-8"
    )
    findings = _x(run_dir, x_dir)["findings"]
    # The run directory's own record wins; a record of no list at all is none.
    assert findings["claimed_files_source"] == "ledger.json" and findings["texts"] is None
    (x_dir / "ledger.json").write_text(json.dumps({"developer_fan_out": {}}), encoding="utf-8")
    assert _x(run_dir, x_dir)["findings"]["texts_source"] == "trials.jsonl"


# --- 5. how the claims were matched to a landing path -------------------------------------------


def test_the_matches_of_claims_to_landing_paths_are_counted() -> None:
    files = [
        {**FILES[0], "path_match": "exact"},
        {**FILES[1], "path_match": "trailing"},
        {**FILES[2], "path_match": "trailing"},
        FILES[3],
    ]
    findings = _standing_findings([_fanout(findings=[], claimed_files=files)])
    assert findings["path_match"] == {"exact": 1, "repository": 0, "trailing": 2}
    # The record's own counts win over a recount.
    counted = _standing_findings(
        [
            _fanout(
                findings=[],
                claimed_files=files[:1],
                finding_counts={"findings": 0, "path_match": {"exact": 4, "trailing": 7}},
            )
        ]
    )
    assert counted["path_match"] == {"exact": 4, "trailing": 7}
    # A cut list no record completes is not recounted; a trace without the list has none.
    cut = _standing_findings([_fanout(findings=[], claimed_files=_cut(FILES))])
    assert cut["path_match"] is None and "path_match" in cut["not_applicable"]
    none = _standing_findings([])
    assert none["path_match"] is None and "path_match" in none["not_applicable"]


# --- E6. the reach counts ----------------------------------------------------------------------


def _reach_event(role: str, **fields: Any) -> dict[str, Any]:
    return {
        "node": "blast_radius",
        "phase": "reach",
        "role": role,
        "affected": 3,
        "covered": [{"service": "svc-a"}],
        "dismissed": [{"service": "svc-b"}, {"service": "svc-c"}],
        "unaddressed": [],
        "findings": [],
        **fields,
    }


def test_the_reach_counts_carry_dismissed_by_design() -> None:
    reach = _reach(
        [
            _reach_event("architect_design", dismissed_by_design=[]),
            _reach_event("developer", dismissed_by_design=["svc-b", "svc-c"]),
        ]
    )
    assert reach is not None
    assert reach["developer"]["counts"]["dismissed_by_design"] == 2
    assert reach["developer"]["dismissed_by_design"] == ["svc-b", "svc-c"]
    assert reach["architect_design"]["counts"]["dismissed_by_design"] == 0
    assert reach["developer"]["counts"]["dismissed"] == 2  # unchanged
    old = _reach([_reach_event("developer")])
    assert old is not None
    assert old["developer"]["counts"]["dismissed_by_design"] is None
    assert old["developer"]["dismissed_by_design"] == {"not_applicable": NO_DISMISSED_BY_DESIGN}


# --- the documents state the current reading ----------------------------------------------------


DOCUMENTED_KEYS = (
    "findings.cut",
    "findings.path_match",
    "entries_distinct_across_events",
    "not_identifiers_across_events",
    "segments_repeated",
    "dismissed_by_design",
)


def test_the_docstring_states_the_current_reading() -> None:
    doc = " ".join((flow_facts.__doc__ or "").split())
    for key in DOCUMENTED_KEYS:
        assert key in doc, key
    # The pre-completion reading is not stated as what the dump lists.
    assert "while `standing` lists what the capped trace line kept" not in doc
    assert "with its cut mark" not in " ".join((_standing_findings.__doc__ or "").split())
