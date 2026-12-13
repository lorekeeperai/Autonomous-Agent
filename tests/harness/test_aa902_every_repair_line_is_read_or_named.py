"""Every `REPAIRED_TEST:` line an agent arm wrote is read as a declaration or named as unread.

A line of the shape `related to <part> <File>: <reason>` - the part's name before the file's - is
read as the annotation `(part)` is, and a line the reader cannot take is listed, cut, under
`lines_unread`: `lines_written` = `lines_read` + the unread lines.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autonomous_agent.harness.abx_harness import Trial
from autonomous_agent.harness.test_repairs import (
    DECLARED_IN_MODULE_KEY,
    LINES_READ_KEY,
    LINES_UNREAD_CHARS,
    LINES_UNREAD_KEY,
    LINES_WRITTEN_KEY,
    annotated_repairs_of_stream,
    record_test_repairs,
    repaired_lines_of_stream,
    repaired_lines_unread_of_stream,
    repaired_tests_of_stream,
)

A_ID = "a.LedgerTest#closes"
B_ID = "b.LedgerTest#closes"


def _assistant(text: str) -> str:
    return json.dumps(
        {
            "type": "assistant",
            "message": {"role": "assistant", "content": [{"type": "text", "text": text}]},
        }
    )


PART_BEFORE_FILE = (
    "- REPAIRED_TEST: LedgerTest#closes — related to module-a Ledger.java: stale stubs\n"
    "- REPAIRED_TEST: LedgerTest#closes — related to module-b Ledger.java: same cause and fix.\n"
    "- REPAIRED_TEST: b.LedgerTest#opens — related to `module-b` `Ledger.java`\n"
)


def test_a_part_named_before_the_file_is_read_as_its_annotation() -> None:
    found = annotated_repairs_of_stream([_assistant(PART_BEFORE_FILE)])
    assert [(d["test"], d["related_file"], d["annotations"], d["reason"]) for d in found] == [
        ("LedgerTest#closes", "Ledger.java", ["module-a"], "stale stubs"),
        ("LedgerTest#closes", "Ledger.java", ["module-b"], "same cause and fix."),
        ("b.LedgerTest#opens", "Ledger.java", ["module-b"], ""),
    ]
    assert repaired_lines_unread_of_stream([_assistant(PART_BEFORE_FILE)]) == []


def test_every_line_read_before_is_read_as_it_was() -> None:
    text = (
        "- REPAIRED_TEST: a.T#m1, #m2 — related to module-a/src/main/java/a/T.java: one\n"
        "REPAIRED_TEST: T#m (module-a), T#m (module-b) - related to src/main/java/T.java\n"
        "REPAIRED_TEST: part-one::suite one::does a thing — related to src/x.js: two words here\n"
        "- REPAIRED_TEST: a.U#m — related to the same file: three\n"
    )
    found = annotated_repairs_of_stream([_assistant(text)])
    assert [(d["test"], d["related_file"], d["annotations"]) for d in found] == [
        ("a.T#m1", "module-a/src/main/java/a/T.java", []),
        ("a.T#m2", "module-a/src/main/java/a/T.java", []),
        ("T#m", "src/main/java/T.java", ["module-a"]),
        ("T#m", "src/main/java/T.java", ["module-b"]),
        ("part-one::suite one::does a thing", "src/x.js", []),
        ("a.U#m", "src/x.js", []),
    ]
    # A reason of several words after a one-token file is a reason, never a part and a file.
    plain = "REPAIRED_TEST: a.T#m — related to T.java: the fix in U.java: more\n"
    assert repaired_tests_of_stream([_assistant(plain)]) == [
        {"test": "a.T#m", "related_file": "T.java", "reason": "the fix in U.java: more"}
    ]


def test_a_line_the_reader_cannot_take_is_named_and_cut() -> None:
    long_tail = "x" * 400
    text = (
        "- REPAIRED_TEST: a.T#m — related to module-a T.java: read\n"
        "- REPAIRED_TEST: a.T#n because the stub was stale\n"
        f"- REPAIRED_TEST: a.T#o — fixed with care {long_tail}\n"
        "- REPAIRED_TEST: a.T#n because the stub was stale\n"  # repeated: once
        "The REPAIRED_TEST: lines above are the declarations.\n"  # prose: not a written line
    )
    lines = [_assistant(text)]
    unread = repaired_lines_unread_of_stream(lines)
    assert unread[0] == "a.T#n because the stub was stale"
    assert unread[1].startswith("a.T#o — fixed with care xxx") and unread[1].endswith("…")
    assert len(unread) == 2 and len(unread[1]) == LINES_UNREAD_CHARS + 1
    assert repaired_lines_of_stream(lines) == 3


def _gate() -> dict[str, Any]:
    return {
        "newly_passing": [A_ID, B_ID],
        "current_failures": 0,
        "by_service": {
            "module-a": {"newly_passing": [A_ID], "regressions": []},
            "module-b": {"newly_passing": [B_ID], "regressions": []},
        },
    }


def _trial(tmp_path: Path, text: str) -> Trial:
    stream = tmp_path / "stream-a-1.jsonl"
    stream.write_text(_assistant(text) + "\n", encoding="utf-8")
    trial = Trial(task_id="t", arm="a", trial=1, status="ok")
    trial.score.gate_ran = True
    trial.score.detail["gate"] = _gate()
    patch = "".join(
        f"diff --git a/{f} b/{f}\n"
        for f in ("module-a/src/main/java/a/Ledger.java", "module-b/src/main/java/b/Ledger.java")
    )
    record_test_repairs(trial, stream=stream, ledger=None, diff=patch)
    return trial


def test_the_row_counts_what_it_read_and_lists_what_it_did_not(tmp_path: Path) -> None:
    trial = _trial(
        tmp_path,
        "- REPAIRED_TEST: LedgerTest#closes — related to module-a Ledger.java: stale stubs\n"
        "- REPAIRED_TEST: LedgerTest#closes — related to module-b Ledger.java: same\n"
        "- REPAIRED_TEST: LedgerTest#opens, fixed too\n",
    )
    record = trial.baseline_repairs
    assert record[LINES_WRITTEN_KEY] == 3 and record[LINES_READ_KEY] == 2
    assert record[LINES_UNREAD_KEY] == ["LedgerTest#opens, fixed too"]
    assert record[LINES_WRITTEN_KEY] == record[LINES_READ_KEY] + len(record[LINES_UNREAD_KEY])
    # The part resolves each short id to the id its row of the gate reports.
    assert sorted(d["test"] for d in record[DECLARED_IN_MODULE_KEY]) == [A_ID, B_ID]
    assert len(record["declared"]) == 2 and record["related"] == [A_ID, B_ID]


def test_a_row_with_every_line_read_lists_none(tmp_path: Path) -> None:
    trial = _trial(
        tmp_path,
        "- REPAIRED_TEST: a.LedgerTest#closes — related to module-a/src/main/java/a/Ledger.java\n",
    )
    record = trial.baseline_repairs
    assert record[LINES_WRITTEN_KEY] == 1 == record[LINES_READ_KEY]
    assert record[LINES_UNREAD_KEY] == []
