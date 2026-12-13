"""Every ``REPAIRED_TEST`` line an agent arm wrote is read.

A line whose reason reads ``related to the same file`` takes the previous line's path; a short id
declared against files of two modules - the same class name in two modules - is resolved in the
module of each related file (a row of the gate's ``by_service``, as a bracketed module is); and the
record carries ``lines_written`` beside ``declared``.

No model, no docker.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autonomous_agent.harness.abx_harness import Trial
from autonomous_agent.harness.test_repairs import (
    DECLARED_IN_MODULE_KEY,
    LINES_WRITTEN_KEY,
    RECONCILIATION_KEY,
    annotated_repairs_of_stream,
    record_test_repairs,
    repaired_lines_of_stream,
)

A_FILE = "module-a/src/main/java/a/Ledger.java"
B_FILE = "module-b/src/main/java/b/Ledger.java"
A_ID = "a.LedgerTest#closes"
A_OPENS = "a.LedgerTest#opens"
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
        "newly_passing": [A_ID, A_OPENS, B_ID],
        "current_failures": 0,
        "by_service": {
            "module-a": {"newly_passing": [A_ID, A_OPENS], "regressions": []},
            "module-b": {"newly_passing": [B_ID], "regressions": []},
        },
    }


def _trial(tmp_path: Path, text: str) -> Trial:
    stream = tmp_path / "stream-a-1.jsonl"
    stream.write_text(_assistant(text) + "\n", encoding="utf-8")
    trial = Trial(task_id="t", arm="a", trial=1, status="ok")
    trial.score.gate_ran = True
    trial.score.detail["gate"] = _gate()
    patch = "".join(f"diff --git a/{f} b/{f}\n" for f in (A_FILE, B_FILE))
    record_test_repairs(trial, stream=stream, ledger=None, diff=patch)
    return trial


SAME_FILE = (
    f"- REPAIRED_TEST: LedgerTest#closes — related to {A_FILE}: covers `close`\n"
    "- REPAIRED_TEST: LedgerTest#opens — related to the same file: same method, other branch\n"
    f"- REPAIRED_TEST: LedgerTest#closes — related to {B_FILE}: the same test in the second module"
)


def test_the_same_file_is_the_previous_lines_path() -> None:
    declared = annotated_repairs_of_stream([_assistant(SAME_FILE)])
    assert [(d["test"], d["related_file"]) for d in declared] == [
        ("LedgerTest#closes", A_FILE),
        ("LedgerTest#opens", A_FILE),
        ("LedgerTest#closes", B_FILE),
    ]
    assert declared[1]["reason"] == "same method, other branch"


def test_same_file_without_a_previous_path_is_not_a_declaration() -> None:
    text = "REPAIRED_TEST: LedgerTest#opens — related to the same file: nothing came before"
    assert annotated_repairs_of_stream([_assistant(text)]) == []
    assert repaired_lines_of_stream([_assistant(text)]) == 1


def test_one_short_id_against_two_modules_files_is_two_declarations(tmp_path: Path) -> None:
    record = _trial(tmp_path, SAME_FILE).baseline_repairs
    assert [d["test"] for d in record["declared"]] == [A_ID, "LedgerTest#opens", B_ID]
    assert record[DECLARED_IN_MODULE_KEY] == [
        {"declared": "LedgerTest#closes", "module": "module-a", "test": A_ID},
        {"declared": "LedgerTest#closes", "module": "module-b", "test": B_ID},
    ]
    reconciliation = record[RECONCILIATION_KEY]
    assert reconciliation["matched"] == [A_ID, A_OPENS, B_ID]
    assert reconciliation["undeclared"] == [] and reconciliation["ambiguous"] == []
    assert record["related"] == [A_ID, A_OPENS, B_ID]


def test_the_record_holds_how_many_lines_the_arm_wrote(tmp_path: Path) -> None:
    text = (
        SAME_FILE
        + "\nREPAIRED_TEST: LedgerTest#audits, because it was red"  # no `related to`: unread
        + "\nI wrote one `REPAIRED_TEST:` line per repair."  # prose about the mark, not a line
        + "\n"
        + SAME_FILE.splitlines()[0].lstrip("- ")  # the same declaration again, in a summary
    )
    record = _trial(tmp_path, text).baseline_repairs
    assert record[LINES_WRITTEN_KEY] == 4
    assert len(record["declared"]) == 3


def test_a_short_id_with_one_related_file_is_left_as_written(tmp_path: Path) -> None:
    text = f"REPAIRED_TEST: LedgerTest#opens — related to {A_FILE}: covers it"
    record = _trial(tmp_path, text).baseline_repairs
    assert [d["test"] for d in record["declared"]] == ["LedgerTest#opens"]
    assert DECLARED_IN_MODULE_KEY not in record
    assert record[LINES_WRITTEN_KEY] == 1
