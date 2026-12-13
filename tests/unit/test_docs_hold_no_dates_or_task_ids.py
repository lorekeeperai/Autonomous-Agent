"""The documents under the documentation directory hold no date and no task id.

A date or an id that is part of a file name or a path is not counted. The record of a run - the
report and the documents it links to - is kept as it was written and is not read by the rule.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOCUMENTS = "docs"
#: The record of a run: the report, and the directory of the run's documents it links to.
RUN_REPORT = "docs/abx-benchmark-report.md"
RUN_DOCUMENTS = "docs/arm-x-deliverables/"
#: What the rule does not read: a file by its path, a directory by its prefix.
EXEMPT: tuple[str, ...] = (RUN_REPORT, RUN_DOCUMENTS)
LINK = re.compile(r"\]\(([^)#\s]+)\)")

MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
DATED = re.compile(
    r"\b\d{1,2}/\d{1,2}/20\d{2}\b"
    r"|\b20\d{2}-\d{2}-\d{2}\b"
    rf"|\b\d{{1,2}} (?:{MONTHS}) 20\d{{2}}\b"
    r"|\b" + "AA" + r"-\d{2,}\b"
)
IN_A_PATH = re.compile(
    r"[\w./-]*20\d{2}-\d{2}-\d{2}[\w.-]*\.(?:md|json|txt|log)"
    r"|[\w./-]+/[\w.-]*20\d{2}-\d{2}-\d{2}[\w./-]*"
)


def exempt(name: str) -> bool:
    return any(name == path or (path.endswith("/") and name.startswith(path)) for path in EXEMPT)


def tracked() -> list[str]:
    if shutil.which("git") is None:
        pytest.skip("git is not available")
    listed = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", DOCUMENTS],
        capture_output=True,
        text=True,
        check=False,
    )
    if listed.returncode != 0:
        pytest.skip("not a git checkout")
    return [name for name in listed.stdout.split("\n") if name]


def tracked_documents() -> list[str]:
    """The documents the rule reads: every tracked one that is not part of the run record."""
    return [name for name in tracked() if not exempt(name)]


def relative_links(name: str) -> list[str]:
    """The link targets of a document that name a file beside it."""
    text = (ROOT / name).read_text(encoding="utf-8")
    return [target for target in LINK.findall(text) if "://" not in target]


def offending_lines(text: str) -> list[int]:
    return [
        number
        for number, line in enumerate(text.split("\n"), 1)
        if DATED.search(IN_A_PATH.sub("", line))
    ]


def test_the_check_sees_a_date_and_an_id_and_ignores_a_path() -> None:
    assert offending_lines("released on 03/02/2031") == [1]
    assert offending_lines("see " + "AA" + "-123 for the reason") == [1]
    assert offending_lines("read docs/notes-2031-02-03.md first") == []
    assert offending_lines("the gate builds each changed repository") == []


def test_no_date_or_task_id_in_a_docs_file() -> None:
    found = [
        f"{name}:{number}"
        for name in tracked_documents()
        for number in offending_lines((ROOT / name).read_text(encoding="utf-8"))
    ]
    assert not found, "a date or a task id in: " + ", ".join(found[:20])


def test_the_run_record_is_exempt_and_exists() -> None:
    names = tracked()
    assert RUN_REPORT in names
    assert [
        name for name in names if name.startswith(RUN_DOCUMENTS)
    ], "the run's documents are gone"
    assert exempt(RUN_REPORT) and exempt(RUN_DOCUMENTS + "trace.jsonl")
    assert not exempt("docs/operator-guide.md")
    assert not exempt("docs/abx-benchmark-report.md.bak")
    assert not [name for name in tracked_documents() if exempt(name)]
    assert "docs/operator-guide.md" in tracked_documents()


def test_the_report_links_resolve() -> None:
    links = relative_links(RUN_REPORT)
    into_the_record = [
        link for link in links if link.startswith(RUN_DOCUMENTS.removeprefix("docs/"))
    ]
    assert len(into_the_record) >= 8
    missing = [link for link in links if not (ROOT / DOCUMENTS / link).is_file()]
    assert not missing, f"links of {RUN_REPORT} that name no file: {missing}"


def test_exit_criteria_run_record_under_the_documents() -> None:
    names = tracked()
    assert not [
        name for name in names if name.startswith("benchmark/")
    ], "benchmark/ still holds files"
    assert RUN_REPORT in names
    assert sum(name.startswith(RUN_DOCUMENTS) for name in names) == 8
    assert not [
        link for link in relative_links(RUN_REPORT) if not (ROOT / DOCUMENTS / link).is_file()
    ]
    record = (ROOT / RUN_REPORT).read_text(encoding="utf-8")
    assert offending_lines(record), "the record is exempt because it holds dated lines"
    test_no_date_or_task_id_in_a_docs_file()
