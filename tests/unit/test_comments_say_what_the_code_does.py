"""Comments and docstrings of the tracked code and configuration files describe what the code does.

The scan lists the tracked `.py`, `.sh`, `.toml`, `.ini`, `.cfg`, `.template` and Dockerfile files,
reads every `#` comment (the tokenizer's comments for Python, whole-line comments elsewhere) and
every module, class and function docstring, and names `path:line` for each one that holds a
calendar date or a task id. Markdown documents are outside the scan.
"""

from __future__ import annotations

import ast
import io
import re
import subprocess
import tokenize
from collections.abc import Iterator
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

SUFFIXES = (".py", ".sh", ".toml", ".ini", ".cfg", ".template")
EXCLUDED_PREFIX = ".sdd/backup/"

_MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
_YEAR = r"20\d{2}"
#: The three date spellings and the task id, each built from pieces so this file passes its own scan.
OFFENDER = re.compile(
    "|".join(
        (
            r"\b\d{1,2}/\d{1,2}/" + _YEAR + r"\b",
            r"\b" + _YEAR + r"-\d{2}-\d{2}\b",
            r"\b\d{1,2} (?:" + _MONTHS + ") " + _YEAR + r"\b",
            r"\b" + "AA" + r"-\d{2,}\b",
        )
    )
)

Docstringed = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


def tracked_files() -> list[str]:
    try:
        done = subprocess.run(
            ["git", "-C", str(ROOT), "ls-files"], capture_output=True, text=True, check=False
        )
    except OSError:
        pytest.skip("git is unavailable")
    if done.returncode != 0:
        pytest.skip("not a git checkout")
    kept = []
    for name in done.stdout.splitlines():
        if not name or name.startswith(EXCLUDED_PREFIX):
            continue
        if name.endswith(SUFFIXES) or "Dockerfile" in name.rsplit("/", 1)[-1]:
            kept.append(name)
    return kept


def python_texts(source: str) -> Iterator[tuple[int, str]]:
    """`(line, text)` for every comment and every docstring line of Python source."""
    try:
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.type == tokenize.COMMENT:
                yield token.start[0], token.string
    except tokenize.TokenError, IndentationError, SyntaxError:
        pass
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return
    for node in ast.walk(tree):
        if not isinstance(node, Docstringed) or not node.body:
            continue
        first = node.body[0]
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            for offset, line in enumerate(first.value.value.split("\n")):
                yield first.lineno + offset, line


def other_texts(source: str) -> Iterator[tuple[int, str]]:
    """`(line, text)` for every whole-line `#` comment; the interpreter line is not one."""
    for number, line in enumerate(source.split("\n"), 1):
        stripped = line.strip()
        if stripped.startswith("#") and not stripped.startswith("#!"):
            yield number, stripped


def texts(name: str, source: str) -> Iterator[tuple[int, str]]:
    return python_texts(source) if name.endswith(".py") else other_texts(source)


def offending(name: str, source: str) -> list[str]:
    return [
        f"{name}:{line}: {text.strip()[:120]}"
        for line, text in texts(name, source)
        if OFFENDER.search(text)
    ]


def test_the_scan_reads_comments_and_docstrings_and_nothing_else() -> None:
    year = "2027"
    day = "03/04/" + year
    iso = year + "-04-03"
    task = "AA" + "-123"
    source = (
        f'"""Module, {day}."""\n'
        f"VALUE = '{day} {task}'  # set by {task}\n"
        "class Thing:\n"
        f'    """Class of {iso}."""\n'
        "    def method(self):\n"
        f'        """Since 3 {"April"} 2027."""\n'
        f"        return '{task}'\n"
    )
    found = offending("sample.py", source)
    assert [entry.split(": ")[0] for entry in sorted(found)] == [
        "sample.py:1",
        "sample.py:2",
        "sample.py:4",
        "sample.py:6",
    ]
    assert offending("sample.py", f"VALUE = '{day} {task}'\n") == []
    shell = f"#!/bin/sh {task}\n# built {day}\necho '{task}'  # {task}\n"
    assert [entry.split(": ")[0] for entry in offending("build.sh", shell)] == ["build.sh:2"]
    assert offending("a.toml", "# one digit is no task id: " + "AA" + "-1\nkey = 1\n") == []


def test_no_tracked_comment_or_docstring_holds_a_date_or_a_task_id() -> None:
    files = tracked_files()
    assert files, "the scan found no tracked file"
    found: list[str] = []
    for name in files:
        path = ROOT / name
        if path.is_file():
            found.extend(offending(name, path.read_text(encoding="utf-8", errors="replace")))
    found.extend(
        offending(
            Path(__file__).relative_to(ROOT).as_posix(), Path(__file__).read_text(encoding="utf-8")
        )
    )
    assert not found, f"{len(found)} comment or docstring lines:\n" + "\n".join(sorted(set(found)))
