"""Three readings the facts dump takes from the record.

* The fan-out trace line caps its lists; the finding texts beyond the cap are only in the ledger's
  fan-out record. `x.findings.texts` is every text: the trace line's when it was not cut, else the
  record's when the run directory holds it (`ledger.json`, or the arm-X row of `trials.jsonl`), else
  `not_applicable` with the reason. `x.findings.texts_source` says which.
* A validator that speaks for a field nested in the value it refuses opens its message through
  `authoring.nested_field_opening`, and the dump reads the field with `authoring.nested_field_named`
  - one wording, one place - instead of a regular expression of its own.
* `trace.story_reask` counts the held stories that are also among the re-asked ones
  (`held_overlap`, 0 when the two are disjoint).

Synthetic run directories under `tmp_path`; synthetic names only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from autonomous_agent import authoring
from autonomous_agent.authoring import (
    DESCRIPTION_CAP_STATE,
    AuthoredStory,
    DescriptionCapState,
    nested_field_named,
    nested_field_opening,
)
from autonomous_agent.harness import flow_facts
from autonomous_agent.harness.flow_facts import (
    NO_FAN_OUT_EVENT,
    TEXTS_CUT_NO_RECORD,
    _ledger_fan_out,
    _rejected_fields,
    _standing_findings,
    _story_reask,
    _x,
)
from tests.unit.test_segments import story

CAP = 20
TEXTS = [
    f"'svc/File{n}.java' is claimed by 2 stories (S-{n}, S-{n + 1}); the merged implementation …"
    for n in range(1, 26)
]


def _fanout(findings: list[Any], **fields: Any) -> dict[str, Any]:
    return {
        "node": "developer",
        "phase": "fanout",
        "role": "developer",
        "findings": findings,
        **fields,
    }


def _cut(findings: list[str]) -> list[str]:
    """The list as the trace line holds it: the first `CAP`, then how many were dropped."""
    return [*findings[:CAP], f"«{len(findings) - CAP} more»"]


def _write_lines(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _run(tmp_path: Path, findings: list[Any]) -> tuple[Path, Path]:
    run_dir = tmp_path / "run"
    x_dir = run_dir / "aa-runs" / "task-x-1"
    _write_lines(x_dir / "trace.jsonl", [_fanout(findings)])
    return run_dir, x_dir


# --- 1. the finding texts ---------------------------------------------------------------------


def test_a_fan_out_with_more_findings_than_the_cap_yields_every_text(tmp_path: Path) -> None:
    run_dir, x_dir = _run(tmp_path, _cut(TEXTS))
    (x_dir / "ledger.json").write_text(
        json.dumps({"developer_fan_out": {"findings": TEXTS, "complete": True}}), encoding="utf-8"
    )
    findings = _x(run_dir, x_dir)["findings"]
    assert findings["texts"] == TEXTS and len(findings["texts"]) == 25
    assert findings["texts_source"] == "ledger.json"
    assert "texts" not in findings["not_applicable"]
    # `standing` is completed from the same record, and says so.
    assert len(findings["standing"]) == 25 and findings["standing_source"] == "ledger.json"


def test_the_arm_row_of_the_journal_holds_the_record_too(tmp_path: Path) -> None:
    run_dir, x_dir = _run(tmp_path, _cut(TEXTS))
    _write_lines(
        run_dir / "trials.jsonl",
        [
            {"arm": "a", "developer_fan_out": {}},
            {"arm": "x", "developer_fan_out": {"findings": TEXTS}},
        ],
    )
    assert _ledger_fan_out(run_dir, x_dir) == ({"findings": TEXTS}, "trials.jsonl")
    findings = _x(run_dir, x_dir)["findings"]
    assert findings["texts"] == TEXTS and findings["texts_source"] == "trials.jsonl"
    # The ledger's own file wins over the copy in the journal.
    (x_dir / "ledger.json").write_text(
        json.dumps({"developer_fan_out": {"findings": TEXTS[:22]}}), encoding="utf-8"
    )
    assert _ledger_fan_out(run_dir, x_dir)[1] == "ledger.json"


def test_a_run_without_the_ledger_reads_not_applicable_with_its_reason(tmp_path: Path) -> None:
    run_dir, x_dir = _run(tmp_path, _cut(TEXTS))
    assert _ledger_fan_out(run_dir, x_dir) == (None, None)
    findings = _x(run_dir, x_dir)["findings"]
    assert findings["texts"] is None and findings["texts_source"] is None
    assert findings["not_applicable"]["texts"] == TEXTS_CUT_NO_RECORD
    assert "ledger" in TEXTS_CUT_NO_RECORD
    # A record that is unreadable, or holds no list, is no record.
    (x_dir / "ledger.json").write_text("{not json", encoding="utf-8")
    _write_lines(run_dir / "trials.jsonl", [{"arm": "x", "developer_fan_out": {"captured": False}}])
    assert _ledger_fan_out(run_dir, x_dir) == (None, None)
    assert _x(run_dir, x_dir)["findings"]["not_applicable"]["texts"] == TEXTS_CUT_NO_RECORD


def test_a_trace_line_that_was_not_cut_is_its_own_source() -> None:
    findings = _standing_findings([_fanout(TEXTS[:3])])
    assert findings["texts"] == TEXTS[:3] and findings["texts_source"] == "trace"
    assert "texts" not in findings["not_applicable"]
    # The record is not consulted then, whatever it holds.
    same = _standing_findings([_fanout(TEXTS[:3])], {"findings": TEXTS}, "ledger.json")
    assert same["texts"] == TEXTS[:3] and same["texts_source"] == "trace"
    none = _standing_findings([])
    assert none["texts"] is None and none["texts_source"] is None
    assert none["not_applicable"]["texts"] == NO_FAN_OUT_EVENT


# --- 2. one way to name a refused nested field -------------------------------------------------


def test_a_validator_names_its_field_through_the_shared_helper_and_the_dump_reads_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert nested_field_opening("api") == "the `api` of "
    point = {
        "service": "orders",
        "api": "calls the other side, then reads it back",
        "direction": "push",
        "evidence": "orders@main::Orders.settle",
    }
    token = DESCRIPTION_CAP_STATE.set(DescriptionCapState())
    try:
        with pytest.raises(ValidationError) as refused:
            AuthoredStory.model_validate(
                {**story("S-1").model_dump(), "integration_points": [point]}
            )
    finally:
        DESCRIPTION_CAP_STATE.reset(token)
    [error] = refused.value.errors()
    message = str(error["msg"])
    assert message.removeprefix("Value error, ").startswith(nested_field_opening("api"))
    assert nested_field_named(message) == "api"
    # The dump reads the line a rejection carries with the same helper, for any field so named.
    line = f"- Field 'stories -> 0 -> integration_points': {message}"
    assert _rejected_fields(line) == ["api"]
    other = f"- Field 'stories -> 3 -> boxes': Value error, {nested_field_opening('lid')}2 boxes"
    assert _rejected_fields(other) == ["lid"]
    assert nested_field_named(f": Value error, {nested_field_opening('lid')}2 boxes") == "lid"
    # Prose that quotes a word later, and a message that names nothing, name no field.
    assert nested_field_named("write it as `METHOD /path` of the route") is None
    assert nested_field_named("Input should be a valid list") is None
    assert nested_field_named(None) is None  # type: ignore[arg-type]
    # One wording: the dump keeps no pattern of its own, the validator no literal opening.
    assert not hasattr(flow_facts, "_NESTED_FIELD")
    assert authoring.NESTED_FIELD_OPENING.format(field="api") == nested_field_opening("api")
    monkeypatch.setattr(authoring, "nested_field_named", lambda message: "from_the_helper")
    assert _rejected_fields(line) == ["from_the_helper"], "the dump parses with the helper"


# --- 3. held stories and re-asked stories -------------------------------------------------------


def _reask(role: str, segment: int, asked: list[str], held: list[str]) -> dict[str, Any]:
    return {
        "node": "segment",
        "phase": "story_reask",
        "role": role,
        "segment": segment,
        "stories": [{"story": s, "field": "emits", "taken": True} for s in asked],
        "taken": len(asked),
        "held": held,
    }


def test_a_re_ask_block_with_an_overlap_says_so() -> None:
    block = _story_reask(
        [
            _reask("architect_design[segment-1]", 1, ["S-1", "S-2"], ["S-3", "S-4"]),
            _reask("architect_design[segment-2]", 2, ["S-5", "S-6"], ["S-6", "S-7", "S-5"]),
            # One story asked for two fields and held: one story of overlap, not two.
            {
                **_reask("developer[S-1]", 1, ["S-8"], ["S-8"]),
                "stories": [
                    {"story": "S-8", "field": "emits", "taken": True},
                    {"story": "S-8", "field": "api", "taken": False},
                ],
            },
        ]
    )
    assert [row["held_overlap"] for row in block["segments"]] == [0, 2, 1]
    assert [row["held"] for row in block["segments"]] == [2, 3, 1]
    assert block["by_role"]["architect_design[segment-1]"]["held_overlap"] == 0
    assert block["by_role"]["architect_design[segment-2]"]["held_overlap"] == 2
    assert block["totals"]["held_overlap"] == 3
    # Disjoint everywhere: 0, and an event without `held` reads 0 too.
    disjoint = _story_reask([{**_reask("r", 1, ["S-1"], []), "held": None}])
    assert disjoint["segments"][0]["held_overlap"] == 0 and disjoint["totals"]["held_overlap"] == 0


def test_the_new_keys_are_documented() -> None:
    for key in ("texts_source", "held_overlap"):
        assert key in (flow_facts.__doc__ or ""), key
    assert "findings.texts" in (flow_facts.__doc__ or "")
