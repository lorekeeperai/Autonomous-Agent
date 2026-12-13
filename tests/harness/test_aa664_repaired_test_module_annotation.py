"""A ``REPAIRED_TEST`` short id followed by its module is resolved in it.

An arm may declare ``Class#method (module-a)`` and ``Class#method (module-b)`` - the same test
class name in two modules, under two packages. When a bracketed annotation names a row of the
gate's ``by_service`` - a module of the tree, a repository of the layout - the short id is resolved
to the one qualified id that module reports as newly passing; every other annotation is skipped.

No model, no docker.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autonomous_agent.harness.abx_harness import Trial
from autonomous_agent.harness.test_repairs import (
    DECLARED_IN_MODULE_KEY,
    RECONCILIATION_KEY,
    annotated_repairs_of_stream,
    record_test_repairs,
    repaired_tests_of_stream,
)
from autonomous_agent.nodes.test_preflight import TEST_REPAIRS_KEY

A_FILE = "module-a/src/main/java/a/Ledger.java"
B_FILE = "module-b/src/main/java/b/Ledger.java"
A_ID = "a.LedgerTest#closes"
B_ID = "b.LedgerTest#closes"


def _assistant(text: str) -> str:
    return json.dumps(
        {
            "type": "assistant",
            "message": {"role": "assistant", "content": [{"type": "text", "text": text}]},
        }
    )


def _gate() -> dict[str, Any]:
    return {
        "newly_passing": [A_ID, B_ID, "c.OtherTest#z"],
        "current_failures": 0,
        "by_service": {
            "module-a": {"newly_passing": [A_ID], "regressions": []},
            "module-b": {"newly_passing": [B_ID], "regressions": []},
            "module-c": {"newly_passing": ["c.OtherTest#z"], "regressions": []},
        },
    }


def _trial(tmp_path: Path, text: str, gate: dict[str, Any] | None = None) -> Trial:
    stream = tmp_path / "stream-a-1.jsonl"
    stream.write_text(_assistant(text) + "\n", encoding="utf-8")
    trial = Trial(task_id="t", arm="a", trial=1, status="ok")
    trial.score.gate_ran = True
    trial.score.detail["gate"] = _gate() if gate is None else gate
    patch = "".join(f"diff --git a/{f} b/{f}\n" for f in (A_FILE, B_FILE))
    record_test_repairs(trial, stream=stream, ledger=None, diff=patch)
    return trial


TWO_LINES = (
    f"REPAIRED_TEST: LedgerTest#closes (module-a) — related to {A_FILE}: covers it\n"
    f"REPAIRED_TEST: LedgerTest#closes (module-b) — related to {B_FILE}: same"
)
ONE_LINE = (
    "REPAIRED_TEST: LedgerTest#closes (module-a), LedgerTest#closes (module-b) "
    f"— related to {A_FILE}: covers both"
)


def test_the_reader_keeps_each_ids_annotations() -> None:
    declared = annotated_repairs_of_stream([_assistant(TWO_LINES)])
    assert [(d["test"], d["annotations"]) for d in declared] == [
        ("LedgerTest#closes", ["module-a"]),
        ("LedgerTest#closes", ["module-b"]),
    ]
    assert [d["related_file"] for d in declared] == [A_FILE, B_FILE]
    one = annotated_repairs_of_stream([_assistant(ONE_LINE)])
    assert [(d["test"], d["annotations"]) for d in one] == [
        ("LedgerTest#closes", ["module-a"]),
        ("LedgerTest#closes", ["module-b"]),
    ]


def test_a_groups_closing_annotation_belongs_to_every_id_of_the_line() -> None:
    line = f"REPAIRED_TEST: LedgerTest#closes, #opens [module-a] (2 tests) — related to {A_FILE}"
    declared = annotated_repairs_of_stream([_assistant(line)])
    assert [(d["test"], d["annotations"]) for d in declared] == [
        ("LedgerTest#closes", ["module-a", "2 tests"]),
        ("LedgerTest#opens", ["module-a", "2 tests"]),
    ]


def test_the_plain_reader_is_unchanged() -> None:
    assert repaired_tests_of_stream([_assistant(TWO_LINES)]) == [
        {"test": "LedgerTest#closes", "related_file": A_FILE, "reason": "covers it"}
    ]
    assert [d["test"] for d in repaired_tests_of_stream([_assistant(ONE_LINE)])] == [
        "LedgerTest#closes"
    ]


def test_two_declarations_are_each_matched_in_their_module(tmp_path: Path) -> None:
    for text in (TWO_LINES, ONE_LINE):
        repairs = _trial(tmp_path, text).baseline_repairs
        assert [d["test"] for d in repairs["declared"]] == [A_ID, B_ID]
        rec = repairs[RECONCILIATION_KEY]
        assert rec["matched"] == [A_ID, B_ID]
        assert rec["ambiguous"] == [] and rec["undeclared"] == ["c.OtherTest#z"]
        assert repairs[DECLARED_IN_MODULE_KEY] == [
            {"declared": "LedgerTest#closes", "module": "module-a", "test": A_ID},
            {"declared": "LedgerTest#closes", "module": "module-b", "test": B_ID},
        ]


def test_a_parenthesis_that_names_no_module_is_still_skipped(tmp_path: Path) -> None:
    text = f"REPAIRED_TEST: LedgerTest#closes (2 tests) — related to {A_FILE}: covers it"
    repairs = _trial(tmp_path, text).baseline_repairs
    assert [d["test"] for d in repairs["declared"]] == ["LedgerTest#closes"]
    assert DECLARED_IN_MODULE_KEY not in repairs
    rec = repairs[RECONCILIATION_KEY]
    assert rec["ambiguous"] == ["LedgerTest#closes"] and rec["matched"] == []


def test_an_id_the_module_does_not_report_stays_as_written(tmp_path: Path) -> None:
    text = f"REPAIRED_TEST: LedgerTest#opens (module-a) — related to {A_FILE}: covers it"
    repairs = _trial(tmp_path, text).baseline_repairs
    assert [d["test"] for d in repairs["declared"]] == ["LedgerTest#opens"]
    assert DECLARED_IN_MODULE_KEY not in repairs
    assert repairs[RECONCILIATION_KEY]["declared_not_newly_passing"] == ["LedgerTest#opens"]


def test_a_gate_without_rows_resolves_nothing(tmp_path: Path) -> None:
    gate = {"newly_passing": [A_ID, B_ID], "current_failures": 0}
    repairs = _trial(tmp_path, TWO_LINES, gate).baseline_repairs
    assert [d["test"] for d in repairs["declared"]] == ["LedgerTest#closes"]
    assert repairs[RECONCILIATION_KEY]["ambiguous"] == ["LedgerTest#closes"]


def test_the_pipelines_record_is_resolved_the_same_way() -> None:
    record = {
        "related": [A_ID, B_ID],
        "unrelated": [],
        "incidental": [],
        "declared": [
            {"test": "LedgerTest#closes (module-a)", "related_file": A_FILE, "reason": "r"},
            {"test": "LedgerTest#closes (module-b)", "related_file": B_FILE, "reason": "r"},
            {"test": "c.OtherTest#z (later)", "related_file": "x", "reason": "r"},
        ],
        "build_files": [],
        "baseline_failing_now": [],
        "source": "surefire",
    }
    x = Trial(task_id="t", arm="x", trial=1, status="ok")
    x.score.gate_ran = True
    x.score.detail["gate"] = _gate()
    record_test_repairs(x, stream=None, ledger={TEST_REPAIRS_KEY: record}, diff="")
    repairs = x.baseline_repairs
    assert [d["test"] for d in repairs["declared"]] == [A_ID, B_ID, "c.OtherTest#z"]
    assert [d["related_file"] for d in repairs["declared"]] == [A_FILE, B_FILE, "x"]
    rec = repairs[RECONCILIATION_KEY]
    assert rec["matched"] == [A_ID, B_ID, "c.OtherTest#z"] and rec["ambiguous"] == []
    assert len(repairs[DECLARED_IN_MODULE_KEY]) == 2
