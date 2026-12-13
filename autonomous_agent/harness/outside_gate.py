"""The tests an arm added that no gate ran.

A gate runs the tests of the parts it was given: the modules a single-tree task names (and the
ones the arm touched or added to the build), the repositories of a many-part estate the arm
touched. A test file the arm writes anywhere else - a directory that is no module of the build,
a part whose row was not built - is run by nobody and is in no total.

`tests_outside_gate` reads them off the arm's patch and the gate's own rows; `record` puts them
on the row (`score.detail.gate.tests_outside_gate`), `report_lines` under the report's per-arm
gate table. **Recorded only**: no test is run for it, and no total, verdict, status or exit
code reads it. Pure over a patch and a gate dictionary, so a recorded row can be re-read.

A file no framework pattern reads is tried by the styles found
where no runner exists (`_FALLBACKS`: a home-made runner called with a title and a function, a
table of named functions), a page with its tests inline, an infrastructure test file and a
shell suite have their own patterns, and a file that still declares nothing a pattern reads -
bare assertions, a helper, data - is counted in `files_uncounted`. A file a framework pattern
reads is counted by it alone.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

from autonomous_agent.harness.test_repairs import _TEST_FILE, added_lines_of_patch

#: The key on a gate dictionary; absent when the gate did not run or the arm added no such test.
TESTS_OUTSIDE_GATE_KEY = "tests_outside_gate"
#: How many directories `by_directory` names (most tests first); `count` and `files` are whole.
DIRECTORIES_CAP = 20
#: A row's `built` values that say its tests were run (or started: a timeout is the gate's).
_RAN = frozenset({"success", "failure", "timeout"})
#: The file suffixes read as script source (a page carries its tests inline).
_SCRIPT = (".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".html", ".htm")
#: One added line that declares a test, by the file's language.
_DECLARATIONS: tuple[tuple[tuple[str, ...], re.Pattern[str]], ...] = (
    (_SCRIPT, re.compile(r"^\s*(?:it|test)(?:\.[A-Za-z]+)*\s*\(")),
    (
        (".java", ".kt", ".groovy", ".scala"),
        re.compile(r"^\s*@(?:Test|ParameterizedTest|RepeatedTest|TestFactory)\b"),
    ),
    ((".py",), re.compile(r"^\s*(?:async\s+)?def\s+test\w*\s*\(")),
    ((".go",), re.compile(r"^func\s+Test\w*\s*\(")),
    ((".hcl",), re.compile(r'^run\s+"[^"]+"\s*\{')),
    (
        (".sh", ".bash", ".bats"),
        re.compile(
            r'^\s*(?:(?:function\s+)?test\w*\s*\(\s*\)|function\s+test\w*\s*\{|@test\s+["\'])'
        ),
    ),
)
#: What follows a title where it declares a test: a function, written either way.
_FUNCTION = r"(?:async\s+)?(?:function\b|\([^()]*\)\s*=>|[A-Za-z_$][\w$]*\s*=>)"
_TITLE = r"""(?:'[^']*'|"[^"]*"|`[^`]*`)"""
#: Calls with a title and a function that declare no test: a group, a hook.
_NO_TEST = (
    "describe|suite|context|before|after|beforeEach|afterEach|beforeAll|afterAll|setup|teardown"
)
#: The styles of a file no `_DECLARATIONS` pattern reads, tried in order, the first that
#: reads any line counts the file: a home-made runner called at a line's start with a title and
#: a function (`check('adds', function () {`), then a table of named functions
#: (`'adds': function () {`).
_FALLBACKS: tuple[tuple[tuple[str, ...], re.Pattern[str]], ...] = (
    (
        _SCRIPT,
        re.compile(rf"^\s*(?!(?:{_NO_TEST})\b)[A-Za-z_$][\w$]*\s*\(\s*{_TITLE}\s*,\s*{_FUNCTION}"),
    ),
    (_SCRIPT, re.compile(rf"^\s*{_TITLE}\s*:\s*{_FUNCTION}")),
)
#: The key beside `files` when some of them declare nothing a pattern reads.
FILES_UNCOUNTED_KEY = "files_uncounted"


def rows_run(gate: Mapping[str, Any]) -> list[str]:
    """The rows of a gate whose tests it ran: a module or repository that was built (`success`,
    `failure`, `timeout`) or reports a test. A row the build skipped, one without a test script
    and one the gate could not judge ran nothing."""
    rows = gate.get("by_service")
    return sorted(
        str(name)
        for name, row in (rows.items() if isinstance(rows, Mapping) else ())
        if isinstance(row, Mapping) and (row.get("built") in _RAN or int(row.get("tests") or 0) > 0)
    )


def _declared_tests(path: str, added: Iterable[str]) -> int:
    """The test declarations among the added lines: by the language's pattern, else by
    the first fallback style that reads any; 0 when no pattern reads the file."""
    lines = list(added)
    for patterns in (_DECLARATIONS, _FALLBACKS):
        for suffixes, pattern in patterns:
            if path.endswith(suffixes):
                count = sum(1 for line in lines if pattern.match(line))
                if count:
                    return count
    return 0


def tests_outside_gate(diff: str, gate: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """`{"count", "files", "by_directory"}` for the test files of the patch `diff` that lie under
    no row the gate ran (`rows_run`), or `None` when the gate did not run or there is none.

    A test file is a path that reads as one (a test directory on its way or a test marker in its
    name) to which the patch adds a line - a deleted file adds none. `count` is the test
    declarations among the added lines (`test(` / `it(`, `@Test`, `def test_`, `func Test`), so a
    changed file counts the tests it gained; `files` the files; `by_directory` the count per
    first directory of the path (`.` for a file at the root), most first, at most
    `DIRECTORIES_CAP` of them with `directories_omitted` beside it when more exist. A file in
    which no pattern reads a declaration is in `files` and in `files_uncounted`, a
    key written only when there is one: its tests, if it holds any, are in no figure."""
    if not isinstance(gate, Mapping) or not gate.get("ran") or not diff:
        return None
    ran = rows_run(gate)
    by_directory: dict[str, int] = {}
    files = uncounted = 0
    for path, added in added_lines_of_patch(diff).items():
        if not added or not _TEST_FILE.search(path):
            continue
        if any(f"/{row.strip('/')}/" in f"/{path}" for row in ran):
            continue
        files += 1
        directory = path.split("/", 1)[0] if "/" in path else "."
        declared = _declared_tests(path, added)
        uncounted += not declared
        by_directory[directory] = by_directory.get(directory, 0) + declared
    if not files:
        return None
    ordered = sorted(by_directory.items(), key=lambda item: (-item[1], item[0]))
    out: dict[str, Any] = {
        "count": sum(by_directory.values()),
        "files": files,
        **({FILES_UNCOUNTED_KEY: uncounted} if uncounted else {}),
        "by_directory": dict(ordered[:DIRECTORIES_CAP]),
    }
    if len(ordered) > DIRECTORIES_CAP:
        out["directories_omitted"] = len(ordered) - DIRECTORIES_CAP
    return out


def record(trial: Any, diff: str) -> None:
    """Put `tests_outside_gate` on the trial's gate dictionary when there is one. Never raises:
    it runs after a gate over a trial that is paid for."""
    try:
        gate = trial.score.detail.get("gate")
        found = tests_outside_gate(diff, gate)
        if found is not None:
            gate[TESTS_OUTSIDE_GATE_KEY] = found
    except Exception:  # noqa: BLE001 - a reading aid never costs the row
        return


def report_lines(rows: Iterable[tuple[str, Mapping[str, Any] | None]]) -> list[str]:
    """One line under the report's per-arm gate table from `(arm label, gate dictionary)` of
    each rendered row; `[]` when no row holds the key."""
    parts: list[str] = []
    for label, gate in rows:
        held = gate.get(TESTS_OUTSIDE_GATE_KEY) if isinstance(gate, Mapping) else None
        if not isinstance(held, Mapping) or not held.get("files"):
            continue
        count, files = int(held.get("count") or 0), int(held.get("files") or 0)
        named = ", ".join(f"`{name}`" for name in held.get("by_directory") or {})
        more = int(held.get("directories_omitted") or 0)
        unread = int(held.get(FILES_UNCOUNTED_KEY) or 0)
        parts.append(
            f"{label}: {count} test{'' if count == 1 else 's'} in {files} "
            f"file{'' if files == 1 else 's'}"
            + (f" ({unread} with no test declaration read)" if unread else "")
            + f" under {named}"
            + (f" and {more} more" if more else "")
        )
    if not parts:
        return []
    said = (
        f"> **Tests outside the gate.** {'; '.join(parts)} - added or changed by the arm in a "
        "directory the gate did not run, so they are in no total and no verdict."
    )
    return [said, ""]
