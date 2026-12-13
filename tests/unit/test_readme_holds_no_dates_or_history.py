"""The README says how the project works today: no date, no task id, no note that tracks a change;
the setup and the hosted deployment are described; a variable is explained in two sentences at most.

A date that is part of a file name or a path is not counted.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from tests.unit.test_docs_hold_no_dates_or_task_ids import offending_lines

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
README = ROOT / "README.md"
#: How a note that tracks a change opens.
HISTORY_NOTE = re.compile(r"\*\[")
#: The header of the table that explains the variables, and the most sentences one cell may hold.
VARIABLES_HEADER = "| Variable | Default | What it does |"
SENTENCES_MAX = 2
CODE_SPAN = re.compile(r"`[^`]*`")
SENTENCE_END = re.compile(r"[.!?](?=\s+\S)")
#: What the two sections a reader follows must still hold.
KEPT = (
    "## Setup",
    "### Step 1",
    "### Step 2",
    "### Step 3",
    "### Step 4",
    "### Step 5",
    "### Deploy to AgentCore",
    "extensions.agentcore.deploy apply",
    "extensions.agentcore.deploy update",
    "extensions.agentcore.deploy status",
)


def text() -> str:
    return README.read_text(encoding="utf-8")


def cells(line: str) -> list[str]:
    """The cells of one table row; a `|` inside a code span does not split."""
    masked = CODE_SPAN.sub(lambda span: span.group(0).replace("|", "\0"), line.strip())
    return [cell.strip().replace("\0", "|") for cell in masked.strip("|").split("|")]


def variable_rows(document: str) -> list[list[str]]:
    """The rows of every table that opens with the variables header."""
    rows: list[list[str]] = []
    inside = False
    for line in document.split("\n"):
        if line.strip() == VARIABLES_HEADER:
            inside = True
            continue
        if inside and not line.startswith("|"):
            inside = False
        if inside and not set(line) <= set("|-: "):
            rows.append(cells(line))
    return rows


def sentences(cell: str) -> int:
    """How many sentences a cell holds; what a code span holds is not read."""
    prose = CODE_SPAN.sub("code", cell).strip().rstrip(".!?")
    return len(SENTENCE_END.findall(prose)) + 1 if prose else 0


def test_the_readers_see_what_they_are_for() -> None:
    assert sentences("Where run directories are written") == 1
    assert sentences("One thing. Another thing.") == 2
    assert sentences("One. Two. Three.") == 3
    assert sentences("Reads `a.b. c` once. Then stops.") == 2
    assert cells("| `A` | `x|y` | does it |") == ["`A`", "`x|y`", "does it"]
    table = (
        VARIABLES_HEADER
        + "\n|---|---|---|\n| `A` | 1 | one. two. three. |\n\nafter | not | a row\n"
    )
    assert variable_rows(table) == [["`A`", "1", "one. two. three."]]


def test_no_date_or_task_id_in_the_readme() -> None:
    found = offending_lines(text())
    assert not found, f"a date or a task id on README.md lines {found[:20]}"


def test_no_note_tracks_a_change() -> None:
    found = [n for n, line in enumerate(text().split("\n"), 1) if HISTORY_NOTE.search(line)]
    assert not found, f"a bracketed history note on README.md lines {found[:20]}"


def test_setup_and_deploy_sections_are_kept() -> None:
    document = text()
    missing = [mark for mark in KEPT if mark not in document]
    assert not missing, f"README.md no longer holds: {missing}"


def test_the_variable_table_cells_are_two_sentences_at_most() -> None:
    rows = variable_rows(text())
    assert len(rows) >= 30, "the variables table is gone or cut"
    assert not [
        row for row in rows if len(row) != 3
    ], "a row of the variables table has not three cells"
    long = [row[0] for row in rows if sentences(row[2]) > SENTENCES_MAX]
    assert not long, f"more than {SENTENCES_MAX} sentences explain: {long}"


def test_exit_criteria_readme_without_dates_and_change_history() -> None:
    test_no_date_or_task_id_in_the_readme()
    test_no_note_tracks_a_change()
    test_setup_and_deploy_sections_are_kept()
    test_the_variable_table_cells_are_two_sentences_at_most()
