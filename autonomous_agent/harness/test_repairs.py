"""The test-repair policy as the harness measures it.

Every arm is told the same rule (`abx_harness.TEST_REPAIR_RULE` for the agent arms; the product's
preflight baseline for arm X): run the tests before changing anything and log
`PREFLIGHT_FAILED_TESTS: <n> — <ids>`, repair a pre-existing failing test only when it directly covers a
changed file and log `REPAIRED_TEST: <id> — related to <file>: <reason>`. This module reads what each arm
did with it into two journal fields, `Trial.preflight_failed_tests` and `Trial.baseline_repairs`:

* **agent arms** - the count from the first marker line in the transcript's assistant text (a line
  inside a tool call is a command, not a claim), the declarations from every `REPAIRED_TEST:` line, and
  the classification of the gate's `newly_passing` - the baseline-failing tests that pass now - over the
  changed paths of the trial's patch, by the product's own `classify_repairs`, so a row for arm B and a
  row for arm X mean the same thing;
* **arm X** - `ledger["baseline_tests"]` and the Executer node's `ledger["test_repairs"]` when the run
  wrote them, else the same method over the gate.

`None` and `{}` are *not recorded*, never a claimed zero: a row without the fields, an arm that
wrote no marker line, a trial whose gate did not run.

The agent arms' rule is rendered per toolchain (`abx_harness.test_repair_rule`) and a Node id -
`<repository>::<suite>::<test name>`, the shape `node_gate.test_id` writes - is reconciled on
equality alone: it is never shortened to a `Class#method`, never read as a package-qualified class,
never listed as ambiguous (`::` cannot appear in a Maven id, so the two shapes never meet). The two
line readers keep the internal spaces of such an id - a Node test title is a sentence - and split a
list on commas only; a Maven line goes through the Maven tokeniser.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from autonomous_agent.contracts import split_test_ids
from autonomous_agent.harness.tool_usage import _assistant_text, _events
from autonomous_agent.nodes.test_preflight import (
    BASELINE_KEY,
    JEST_SUITE_FAILED,
    NON_COMPILING_KEY,
    PREFLIGHT_MARK,
    REPAIRED_MARK,
    TEST_REPAIRS_KEY,
    Baseline,
    _declared_pairs,
    classify_repairs,
    preflight_outcome,
    preflight_outcome_of_events,
)

#: `PREFLIGHT_FAILED_TESTS: 17 — a.T#m, b.T#n` (any dash, or none, between the count and the ids): the
#: count, and the rest of the line as `ids`, read by `_ids_of_segment`.
_PREFLIGHT_LINE = re.compile(
    rf"{re.escape(PREFLIGHT_MARK)}\s*(?P<count>\d+)\b\s*(?:(?:—|–|-)+\s*)?(?P<ids>.*?)\s*$"
)
#: `REPAIRED_TEST: <id>[, <id>…] — related to <file>[: <reason>]`, tolerant of the dash's spelling. The
#: id may be a comma-separated list, also in the `A#m1, #m2` shorthand. Bracketed groups between the
#: ids and the dash - `(ts-user-service)`, `[module]`, `(2 tests)` - are skipped.
_REPAIRED_LINE = re.compile(
    rf"{re.escape(REPAIRED_MARK)}\s*(?P<tests>[^\s,]+(?:\s*,\s*[^\s,]+)*)\s*"
    r"(?:[\(\[][^\)\]]*[\)\]]\s*)*(?:—|–|-)+\s*related to\s*"
    r"(?P<file>[^\s:]+)\s*(?::\s*(?P<reason>.*?))?\s*$"
)
#: A line `_REPAIRED_LINE` does not read because a bracketed group follows an
#: id that is not the last - `T#m (module-a), T#m (module-b) — related to …`. The groups stay in
#: `tests`, where `_annotated_ids` reads them; `_ANNOTATED_ID` is one id and its groups. Tried only
#: after `_REPAIRED_LINE`, so every line that pattern reads is read by it.
_ANNOTATION = r"[\(\[][^\)\]]*[\)\]]"
_ANNOTATED = rf"[^\s,]+(?:\s*{_ANNOTATION})*"
_REPAIRED_ANNOTATED_LINE = re.compile(
    rf"{re.escape(REPAIRED_MARK)}\s*(?P<tests>{_ANNOTATED}(?:\s*,\s*{_ANNOTATED})*)\s*"
    r"(?:—|–|-)+\s*related to\s*"
    r"(?P<file>[^\s:]+)\s*(?::\s*(?P<reason>.*?))?\s*$"
)
_ANNOTATED_ID = re.compile(rf"(?P<id>[^\s,]+)(?P<groups>(?:\s*{_ANNOTATION})*)")
_ANNOTATION_TEXT = re.compile(r"[\(\[]([^\)\]]*)[\)\]]")
#: The bracketed groups closing an id list, at the start of what follows it.
_CLOSING_GROUPS = re.compile(rf"\s*((?:{_ANNOTATION}\s*)*)")
#: The same line for Node ids: `<repository>::<suite>::<test name>` titles are
#: sentences, so the id list is whatever stands between the mark and the bracketed annotations and the
#: dash before `related to` - the shortest such text - and is split on commas only. `_REPAIRED_LINE`'s
#: `[^\s,]+` would end such an id at its first space and match nothing after it.
_REPAIRED_NODE_LINE = re.compile(
    rf"{re.escape(REPAIRED_MARK)}\s*(?P<tests>\S.*?)\s*"
    r"(?:[\(\[][^\)\]]*[\)\]]\s*)*(?:—|–|-)+\s*related to\s*"
    r"(?P<file>[^\s:]+)\s*(?::\s*(?P<reason>.*?))?\s*$"
)
#: A Maven id list on the preflight line, tokenised as `_REPAIRED_LINE` tokenises its ids: `[^\s,]+`
#: pieces joined by commas, ending at the first space not followed by one (a trailing remark is no id).
_MAVEN_IDS = re.compile(r"[^\s,]+(?:\s*,\s*[^\s,]+)*")
#: What ends a Node id list on the preflight line, which has no `related to` trailer to anchor on: a
#: dash run between spaces (a Node id never contains ` — `), then the bracketed annotations closing it.
_SPACED_DASH = re.compile(r"\s(?:—|–|-)+\s")
_TRAILING_ANNOTATIONS = re.compile(r"(?:\s*[\(\[][^\)\]]*[\)\]])+\s*$")
#: `related to the same file` - the path is the previous declaration's (`the` is no path, `same`
#: no colon).
_SAME_FILE = re.compile(r"(related to\s+)`?(?:the\s+)?same\s+file`?", re.IGNORECASE)
#: A line the arm wrote as a declaration - the mark at its start, bullets and quotes apart,
#: with something after it. Prose that merely mentions the mark is not one.
_WRITTEN_LINE = re.compile(rf"^[\s>*•`-]*{re.escape(REPAIRED_MARK)}\s*(?P<body>\S.*?)[\s`]*$")
#: `baseline_repairs[LINES_WRITTEN_KEY]`: how many distinct `REPAIRED_TEST:` lines an agent
#: arm wrote, beside `declared` - the ones that were read.
LINES_WRITTEN_KEY = "lines_written"
#: `related to <part> <file>` - the part's name written before the file's, each
#: optionally in backticks, the file a name with an extension, then the colon or the line's end
#: (`[^\s:]+` would take the part as the file and find a space where the colon belongs). The part
#: is read as the annotation `(part)` is. Tried only for a line no earlier pattern reads.
_PART_FILE = re.compile(
    r"(?P<lead>related to\s+)`?(?P<part>[^\s:`]+)`?\s+`?(?P<file>[^\s:`]+\.[A-Za-z0-9]+)`?"
    r"(?=\s*(?::|$))",
    re.IGNORECASE,
)
#: Four more shapes, each tried only for a line no earlier
#: pattern reads (`_other_shapes`) and only where one reading exists. `_SHAPE_LINE` cuts such a
#: line into the mark, the id list, the dash with `related to` and what follows it; `_SHAPE_ID`
#: is one id of the list (`Class#method`, or the `#method` shorthand); `_ID_JOIN` the words
#: that join two ids beside the comma; `_PART_ID` one id with the part's name written before
#: it; `_FILE_REMARK` a file followed by a remark in brackets; `_FILE_JOIN` what joins files.
_SHAPE_LINE = re.compile(
    rf"^(?P<head>.*?{re.escape(REPAIRED_MARK)}\s*)(?P<ids>\S.*?)"
    r"(?P<dash>\s+(?:—|–|-)+\s*related to\s+)(?P<rest>\S.*)$"
)
_SHAPE_ID = re.compile(r"^[^\s,#]*#[^\s,#]+$")
_ID_JOIN = re.compile(r"\s+(?:/|and|&)\s+|\s*,\s*")
_PART_ID = re.compile(r"^`?(?P<part>[A-Za-z][\w.-]*)`?\s+(?P<id>[^\s,#]*#[^\s,#]+)$")
_FILE_REMARK = re.compile(r"^(?P<file>[^\s:(]+)\s*\([^)]*\)(?=\s*(?::|$))")
_FILE_JOIN = re.compile(r"\s+/\s+")
#: One word before one id that is no part's name - a verb or a filler
#: (`fixed A#m`, `also A#m`). A closed list; the word is dropped and the id carries no annotation.
_NOT_A_PART = frozenset(
    {
        "fix",
        "fixed",
        "fixes",
        "repair",
        "repaired",
        "repairs",
        "update",
        "updated",
        "updates",
        "correct",
        "corrected",
        "adjust",
        "adjusted",
        "change",
        "changed",
        "rewrite",
        "rewrote",
        "restore",
        "restored",
        "also",
        "and",
        "plus",
        "the",
    }
)
#: Prose between the file and the colon - `related to <file>, which … : <reason>`. The
#: file is the one word before the comma; the prose joins the reason. Not for a second file
#: after the comma (a word with an extension or a path), which has no single reading.
_FILE_PROSE = re.compile(r"^(?P<file>[^\s:,(]+),\s+(?P<prose>(?![^\s:,]*[./][^\s:,]*[\s:,])\S.*)$")
#: `baseline_repairs[LINES_UNREAD_SHAPES_KEY]`: the unread lines counted by what kept
#: them unread (`unread_shape`); written only when a line is unread.
LINES_UNREAD_SHAPES_KEY = "lines_unread_shapes"
SHAPE_NO_RELATED_TO = "no_related_to"
SHAPE_FILES_AND_IDS = "files_and_ids_differ"
SHAPE_OTHER = "other"
#: `baseline_repairs[LINES_READ_KEY]` / `[LINES_UNREAD_KEY]`: of the written lines, how
#: many were read as a declaration, and the text of each that was not, cut to `LINES_UNREAD_CHARS`
#: - so `lines_written` = `lines_read` + the unread lines, and no written line is on no record.
LINES_READ_KEY = "lines_read"
LINES_UNREAD_KEY = "lines_unread"
LINES_UNREAD_CHARS = 200
#: The paths a unified diff names: `diff --git a/<old> b/<new>` carries every kind of change.
_DIFF_HEADER = re.compile(r"^diff --git a/(?P<old>\S+) b/(?P<new>\S+)$", re.MULTILINE)
#: What `baseline_repairs["source"]` reads when the classification ran over the gate's `newly_passing`.
SOURCE_GATE = "gate"


def _assistant_lines(lines: Iterable[str]) -> Iterable[str]:
    for ev in _events(lines):
        if ev.get("type") != "assistant":
            continue
        text = _assistant_text(ev.get("message") or {})
        yield from text.splitlines()


def _first_preflight_line(lines: Iterable[str]) -> re.Match[str] | None:
    """The first `PREFLIGHT_FAILED_TESTS:` line the model wrote in its own text (a line quoted inside a
    tool call is a command, not the claim); `None` when it wrote none."""
    for line in _assistant_lines(lines):
        match = _PREFLIGHT_LINE.search(line)
        if match:
            return match
    return None


def preflight_failed_tests_of_stream(lines: Iterable[str]) -> int | None:
    """The count of the first `PREFLIGHT_FAILED_TESTS:` line the model wrote in its own text; `None`
    when it wrote none (a line quoted inside a tool call is a command, not the claim)."""
    match = _first_preflight_line(lines)
    return int(match.group("count")) if match else None


def _is_node_id(test: str) -> bool:
    """A Node id (`<repository>::<suite>::<test name>`, `node_gate.test_id`): compared on equality
    alone, on either side. `::` never appears in a Maven id."""
    return "::" in test


def _ids_of_segment(segment: str) -> list[str]:
    """The ids of a marker line's id segment, by its shape. A Node segment - `::` in it - runs
    to the first spaced dash, loses the bracketed annotations closing it and is split on commas only,
    each piece stripped (`split_test_ids`, which keeps inner spaces); any other segment is tokenised
    as a Maven list: `[^\\s,]+` pieces joined by commas, ending at the first space not followed by one.
    """
    text = segment.strip()
    if _is_node_id(text):
        cut = _SPACED_DASH.search(text)
        if cut:
            text = text[: cut.start()]
        return split_test_ids(_TRAILING_ANNOTATIONS.sub("", text))
    match = _MAVEN_IDS.match(text)
    return split_test_ids(match.group(0)) if match else []


def preflight_failed_ids_of_stream(lines: Iterable[str]) -> list[str] | None:
    """The ids the first `PREFLIGHT_FAILED_TESTS:` line in the model's own text lists after its count:
    `[]` for `none` or a bare count, `None` when it wrote no line - the same line
    `preflight_failed_tests_of_stream` reads the count from. A Node list keeps each id's spaces and is
    split on commas only; a Maven list is tokenised as the `REPAIRED_TEST` ids are (`_ids_of_segment`).
    """
    match = _first_preflight_line(lines)
    if match is None:
        return None
    ids = _ids_of_segment(match.group("ids"))
    return [] if ids == ["none"] else ids


def _repaired_match(line: str) -> re.Match[str] | None:
    """A `REPAIRED_TEST:` line by the shape of what follows the mark: the Node pattern when it
    carries `::`, else the Maven pattern. Both end the id list at the
    bracketed annotations and the dash before `related to`, so a Maven line whose reason mentions a
    method reference (`Foo::bar`) yields the same declarations under either."""
    _, found, rest = line.partition(REPAIRED_MARK)
    if not found:
        return None
    if _is_node_id(rest):
        return _REPAIRED_NODE_LINE.search(line)
    # The annotated shape only for a line the plain pattern does not read.
    return _REPAIRED_LINE.search(line) or _REPAIRED_ANNOTATED_LINE.search(line)


def _annotated_ids(tests: str) -> list[tuple[str, list[str]]]:
    """The ids of a `REPAIRED_TEST` id list with the bracketed annotations written after each:
    `(id, [annotation text, ...])` in order, the ids completed by `split_test_ids`'s
    shorthand rule (`A#m1, #m2`). When only the last id carries annotations they close the whole
    list - `A#m1, #m2 (module)` - and belong to every id of it. A Node list (`::`) carries none:
    its trailing groups were left outside `tests` by `_REPAIRED_NODE_LINE`."""
    if _is_node_id(tests):
        return [(test, []) for test in split_test_ids(tests)]
    out: list[tuple[str, list[str]]] = []
    carrier = ""
    for found in _ANNOTATED_ID.finditer(tests):
        ids = split_test_ids(f"{carrier}, {found.group('id')}" if carrier else found.group("id"))
        if not ids:
            continue
        carrier = ids[-1]
        notes = [n.strip() for n in _ANNOTATION_TEXT.findall(found.group("groups")) if n.strip()]
        out.append((carrier, notes))
    if out and out[-1][1] and not any(notes for _, notes in out[:-1]):
        out = [(test, list(out[-1][1])) for test, _ in out]
    return out


def _other_shapes(line: str) -> list[str]:
    """`line` rewritten into the lines an earlier pattern reads, for the shapes with one
    reading; `[]` when none applies - the line then stays unread. Never for a Node id.

    * ids joined by ` / `, ` and ` or ` & ` - `A#m1 / #m2`, `A#m and B#m` - are the comma list,
      when every piece is an id;
    * one id with one word before it - `part-a A#m` - is `A#m (part-a)`, the part read as the
      annotation after an id is;
    * a remark in brackets between the file and the colon or the line's end is dropped;
    * one id with a verb or a filler before it - `fixed A#m` - is `A#m`, no part; prose
      after the file and a comma - `One.java, which x delegates to: reason` - joins the reason;
    * files joined by ` / `: as many as ids are read in order, one line per pair; any other
      number has no single reading and nothing is rewritten.
    """
    cut = _SHAPE_LINE.match(line)
    if cut is None or _is_node_id(cut.group("ids")):
        return []
    ids, rest = cut.group("ids").strip(), cut.group("rest")
    changed = False
    pieces = [piece for piece in _ID_JOIN.split(ids) if piece]
    if len(pieces) > 1 and all(_SHAPE_ID.match(piece) for piece in pieces):
        changed = changed or ", ".join(pieces) != ids
        ids = ", ".join(pieces)
    else:
        pieces = [ids]
        named = _PART_ID.match(ids)
        if named and named.group("part").lower() in _NOT_A_PART:
            ids, changed = named.group("id"), True
            pieces = [ids]
        elif named:
            ids, changed = f"{named.group('id')} ({named.group('part')})", True
            pieces = [ids]
    remark = _FILE_REMARK.match(rest)
    if remark:
        rest, changed = f"{remark.group('file')}{rest[remark.end() :]}", True
    prose = _FILE_PROSE.match(rest)
    if prose:
        rest, changed = f"{prose.group('file')}: {prose.group('prose')}", True
    files, colon, reason = rest.partition(":")
    names = [name for name in _FILE_JOIN.split(files.strip()) if name]
    head, dash = cut.group("head"), cut.group("dash")
    if len(names) > 1:
        if len(names) != len(pieces) or any(" " in name for name in names):
            return []
        carrier = ""
        out: list[str] = []
        for piece, name in zip(pieces, names, strict=True):
            # The `#method` shorthand is completed here: each line stands alone.
            full = f"{carrier}{piece}" if piece.startswith("#") else piece
            carrier = full.split("#", 1)[0]
            out.append(f"{head}{full}{dash}{name}{colon}{reason}")
        return out
    return [f"{head}{ids}{dash}{rest}"] if changed else []


def _read_line(line: str) -> tuple[str, re.Match[str] | None, str]:
    """`(the line as read, its match or None, the part named before its file)` by the patterns
    in order: the line as written, then `<part> <file>` read as `<file>`."""
    match = _repaired_match(line)
    if match is not None:
        return line, match, ""
    named = _PART_FILE.search(line)
    if named:
        rewritten = f"{line[: named.end('lead')]}{named.group('file')}{line[named.end() :]}"
        match = _repaired_match(rewritten)
        if match is not None:
            return rewritten, match, named.group("part")
    return line, None, ""


def _declaration_lines(
    lines: Iterable[str],
) -> Iterable[tuple[str, str, re.Match[str] | None, str]]:
    """Every line of the model's own text that carries the mark, as the reader takes it:
    `(the line as written, the line as read, its match or None, the part named before its file)`.
    The one walk behind the declarations and the unread lines, so both say the same of a
    line. `the same file` is the previous declaration's path (with none before it the line
    stays unread); a line no pattern reads is tried once more with `<part> <file>` read as
    `<file>` and the part handed back."""
    previous = ""
    for raw in _assistant_lines(lines):
        if REPAIRED_MARK not in raw:
            continue
        line = raw
        same = _SAME_FILE.search(line)
        if same:
            if not previous:
                yield raw, line, None, ""
                continue
            line = f"{line[: same.end(1)]}{previous}{line[same.end() :]}"
        line, match, part = _read_line(line)
        if match is None:
            # The shapes with one reading, each rewritten line read as any other; a
            # line of which one part still reads as nothing stays unread as a whole.
            read = [_read_line(shaped) for shaped in _other_shapes(line)]
            if read and all(found is not None for _, found, _ in read):
                for shaped, found, named_part in read:
                    if found is not None:
                        previous = found.group("file").strip().strip("`")
                    yield raw, shaped, found, named_part
                continue
        if match is not None:
            previous = match.group("file").strip().strip("`")
        yield raw, line, match, part


def annotated_repairs_of_stream(lines: Iterable[str]) -> list[dict[str, Any]]:
    """Every `REPAIRED_TEST:` declaration in the model's own text with the annotations written
    after its id: `{"test", "related_file", "reason", "annotations"}`, once per
    (test, annotations) in order of first appearance - so `T#m (module-a)` and `T#m (module-b)`
    stay two declarations, which `_resolve_in_modules` then tells apart."""
    out: dict[tuple[str, tuple[str, ...], str], dict[str, Any]] = {}
    for _raw, line, match, part in _declaration_lines(lines):
        if match is None:
            continue
        related_file = match.group("file").strip().strip("`")
        reason = (match.group("reason") or "").strip()
        pairs = _annotated_ids(match.group("tests"))
        closing = _CLOSING_GROUPS.match(line, match.end("tests"))
        notes_after = [
            n.strip() for n in _ANNOTATION_TEXT.findall(closing.group(1) if closing else "")
        ]
        if part:  # the part named before the file, as a group closing the id list
            notes_after.append(part)
        if any(notes_after):  # groups after the whole list belong to every id of it
            pairs = [(test, [*notes, *(n for n in notes_after if n)]) for test, notes in pairs]
        for test, notes in pairs:
            # The related file is part of the key - one short id declared against files
            # of two modules is two declarations (`_resolve_in_modules` tells them apart).
            out.setdefault(
                (test, tuple(notes), related_file),
                {
                    "test": test,
                    "related_file": related_file,
                    "reason": reason,
                    "annotations": notes,
                },
            )
    return list(out.values())


def repaired_lines_of_stream(lines: Iterable[str]) -> int:
    """How many distinct `REPAIRED_TEST:` lines the model wrote in its own text: lines
    that start with the mark and carry something after it, read or not; a line repeated in a later
    message counts once."""
    written = set()
    for line in _assistant_lines(lines):
        found = _WRITTEN_LINE.match(line)
        if found:
            written.add(" ".join(found.group("body").split()))
    return len(written)


def _written_lines(lines: Iterable[str]) -> dict[str, bool]:
    """The distinct written lines (`_WRITTEN_LINE`, by their body with whitespace folded) in order
    of first appearance, each with whether any occurrence of it was read as a declaration."""
    written: dict[str, bool] = {}
    for raw, _line, match, _part in _declaration_lines(lines):
        found = _WRITTEN_LINE.match(raw)
        if found:
            body = " ".join(found.group("body").split())
            written[body] = written.get(body, False) or match is not None
    return written


def repaired_lines_unread_of_stream(lines: Iterable[str]) -> list[str]:
    """The written `REPAIRED_TEST:` lines no pattern reads, in order of first appearance:
    the text after the mark, cut to `LINES_UNREAD_CHARS` with `…` where it was longer."""
    return [
        body if len(body) <= LINES_UNREAD_CHARS else f"{body[:LINES_UNREAD_CHARS]}…"
        for body, read in _written_lines(lines).items()
        if not read
    ]


def unread_shape(body: str) -> str:
    """What kept a written line unread, from its text after the mark: no `related to`
    at all (`no_related_to` - the line names no file), several files against another number of
    ids (`files_and_ids_differ`), else `other`."""
    if not re.search(r"\brelated to\b", body, re.IGNORECASE):
        return SHAPE_NO_RELATED_TO
    cut = _SHAPE_LINE.match(f"{REPAIRED_MARK} {body}")
    if cut is not None:
        files = _FILE_JOIN.split(cut.group("rest").partition(":")[0].strip())
        if len(files) > 1 and len(files) != len(_ID_JOIN.split(cut.group("ids").strip())):
            return SHAPE_FILES_AND_IDS
    return SHAPE_OTHER


def unread_shapes(unread: Iterable[str]) -> dict[str, int]:
    """`{shape: how many unread lines}` over `unread_shape`, by name."""
    out: dict[str, int] = {}
    for body in unread:
        shape = unread_shape(body)
        out[shape] = out.get(shape, 0) + 1
    return dict(sorted(out.items()))


def repaired_tests_of_stream(lines: Iterable[str]) -> list[dict[str, str]]:
    """Every `REPAIRED_TEST:` declaration in the model's own text, once per test in order of first
    appearance: `{"test", "related_file", "reason"}` - the shape `Implementation.repaired_tests` has.
    A line naming several ids (`A#m1, #m2, m3`) is one declaration per id through `split_test_ids`,
    each carrying the line's file and reason; a Node id keeps its spaces (`_repaired_match`).
    Bracketed annotations are skipped here (`annotated_repairs_of_stream` keeps them).
    """
    out: dict[str, dict[str, str]] = {}
    for found in annotated_repairs_of_stream(lines):
        out.setdefault(
            found["test"],
            {k: str(found[k]) for k in ("test", "related_file", "reason")},
        )
    return list(out.values())


#: `baseline_repairs[DECLARED_IN_MODULE_KEY]`: the declarations whose short id was resolved
#: through the module named after it - `{"declared", "module", "test"}`; absent when none was.
DECLARED_IN_MODULE_KEY = "declared_in_module"


def _resolve_in_modules(
    declared: Sequence[Mapping[str, Any]], by_service: Any
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """The declarations with each annotated short id resolved inside the module it names, and the
    resolutions made.

    `declared` entries are `{"test", "related_file", "reason"}` with the annotations either beside
    the id (`"annotations"`, the stream reader) or still in it (`T#m (module-a)`, a record the
    pipeline wrote). An annotation that is a key of `by_service` - a module of the tree, a
    repository of the layout - resolves a `Class#method` without a package to the **one** qualified
    id of that row's `newly_passing` with the same `Class#method`. Anything else - an annotation
    naming no row, a qualified or `::` id, no such id or several in the row - leaves the id as
    written, the annotation skipped. Entries are kept once per resulting id, in order.
    """
    rows: Mapping[str, Any] = by_service if isinstance(by_service, Mapping) else {}
    out: dict[str, dict[str, str]] = {}
    resolved: list[dict[str, str]] = []
    # The files each id is declared against. An id with two or more is told apart by the
    # row each related file lies in; an id with one file is left as written.
    files: dict[str, set[str]] = {}
    for entry in declared:
        related = _plain_declaration(entry, "")["related_file"]
        for test, _ in _annotated_ids(str(entry.get("test") or "")):
            files.setdefault(test, set()).add(related)
    for entry in declared:
        text = str(entry.get("test") or "")
        notes = [str(n) for n in entry.get("annotations") or []]
        if not _is_node_id(text):
            for test, found in _annotated_ids(text) or [(text, [])]:
                ident = test
                modules = [n for n in (*notes, *found) if isinstance(rows.get(n), Mapping)]
                if not modules and len(files.get(test, ())) > 1:
                    modules = _rows_of_file(_plain_declaration(entry, "")["related_file"], rows)
                if modules and not _qualified(test):
                    reported = rows[modules[0]].get("newly_passing") or []
                    hits = sorted(
                        {str(q) for q in reported if _qualified(str(q)) and _short(str(q)) == test}
                    )
                    if len(hits) == 1:
                        ident = hits[0]
                        resolved.append({"declared": test, "module": modules[0], "test": ident})
                out.setdefault(ident, _plain_declaration(entry, ident))
        elif text:
            out.setdefault(text, _plain_declaration(entry, text))
    return list(out.values()), resolved


def _rows_of_file(related_file: str, rows: Mapping[str, Any]) -> list[str]:
    """The row of `by_service` a related file lies in: the one key that is a directory of
    its path - `module-a/src/…`, `scratch/module-a/src/…` - longest first; `[]` when none is."""
    path = f"/{related_file.replace(chr(92), '/').lstrip('./')}"
    hits = [
        str(key)
        for key, row in rows.items()
        if isinstance(row, Mapping) and f"/{str(key).strip('/')}/" in path
    ]
    return sorted(hits, key=len, reverse=True)[:1]


def _plain_declaration(entry: Mapping[str, Any], test: str) -> dict[str, str]:
    related = str(entry.get("related_file") or entry.get("file") or "").strip()
    return {"test": test, "related_file": related, "reason": str(entry.get("reason") or "").strip()}


def changed_paths_of_patch(text: str) -> list[str]:
    """Every path a unified diff touches - modified, added, deleted or renamed (the new name) - sorted,
    from its `diff --git` headers; `/dev/null` never appears there."""
    paths = {m.group("new") for m in _DIFF_HEADER.finditer(text or "")}
    return sorted(p for p in paths if p and p != "/dev/null")


def _record(verdict: Any, *, source: str, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    record = {**verdict.as_dict(), "source": source}
    if extra:
        record.update(extra)
    return record


def agent_arm_repairs(
    *,
    newly_passing: Sequence[str],
    changed_paths: Sequence[str],
    declared: Sequence[Mapping[str, str]] = (),
) -> dict[str, Any]:
    """An agent arm's `baseline_repairs`: the gate's `newly_passing` classified over the patch's paths
    and the arm's declarations, by the product's rule."""
    return _record(
        classify_repairs(newly_passing, changed_paths, declared=declared), source=SOURCE_GATE
    )


def arm_x_repairs(
    ledger: Mapping[str, Any], *, newly_passing: Sequence[str], changed_paths: Sequence[str]
) -> dict[str, Any]:
    """Arm X's `baseline_repairs`: the Executer node's classification (`ledger["test_repairs"]`) when
    the run wrote one, else the agent arms' method over the gate."""
    recorded = ledger.get(TEST_REPAIRS_KEY)
    if isinstance(recorded, Mapping) and "related" in recorded:
        record = {str(k): v for k, v in recorded.items()}
        # The record's declarations are read one id per entry, so the journal's `declared` list
        # never carries a comma-joined id whatever the run wrote.
        if isinstance(record.get("declared"), list):
            record["declared"] = _declared_pairs(record["declared"])
        return record
    fallback = agent_arm_repairs(newly_passing=newly_passing, changed_paths=changed_paths)
    # A stage that raised before classifying still says it produced no report.
    # The ledger key is `integration_report`; older runs wrote `executer_report`.
    for key in ("integration_report", "executer_report"):
        if isinstance(ledger.get(key), str):
            fallback["integration_report"] = ledger[key]
            break
    return fallback


def preflight_failed_tests_of_ledger(ledger: Mapping[str, Any]) -> int | None:
    """Arm X's count, from the preflight's `baseline_tests`; `None` when the run measured none."""
    raw = ledger.get(BASELINE_KEY)
    if not isinstance(raw, Mapping):
        return None
    return len(Baseline.from_dict(raw).failed)


def preflight_record_of_ledger(ledger: Mapping[str, Any]) -> dict[str, Any]:
    """Arm X's `preflight`: how its test preflight ended - `{status, at}`
    and on a failure `class` and `error_name` - from the ledger's own record, else from the
    run's trace (a ledger without the key; `run_dir`/`trace.jsonl`). `{}` when neither says:
    a run without a preflight. Never raises."""
    try:
        found = preflight_outcome(ledger)
        if found:
            return found
        run_dir = ledger.get("run_dir")
        if not isinstance(run_dir, str) or not run_dir:
            return {}
        events = []
        for line in _read_lines(Path(run_dir) / "trace.jsonl"):
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict):
                events.append(event)
        return preflight_outcome_of_events(events)
    except Exception:  # noqa: BLE001 - a row without the record, never a lost row
        return {}


def _read_lines(stream: Path | None) -> list[str]:
    if stream is None or not stream.exists():
        return []
    try:
        return stream.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []


#: `baseline_repairs[RECONCILIATION_KEY]`: the gate's
#: `newly_passing` against what was declared (and, for arm X, what the product saw), written on every
#: row whose gate ran. Absent on a row from a journal without the key - *not recorded*, never a
#: claimed zero.
RECONCILIATION_KEY = "reconciliation"
#: How `reconcile` compares two ids - stated on the record so a reader knows what "matched" meant. A
#: journal written without the `::` clause keeps the key it was written with.
RECONCILIATION_KEY_RULE = (
    "full id when both sides carry a package, else Class#method; a short id matching two or more "
    'qualified ids is listed under ambiguous, never merged; an id carrying "::" '
    "(<repository>::<suite>::<test name>) matches on equality alone"
)


def _qualified(test: str) -> bool:
    return "." in test.partition("#")[0]


def _short(test: str) -> str:
    cls, sep, method = test.partition("#")
    return cls.rsplit(".", 1)[-1] + sep + method


def _dedupe(items: Iterable[Any]) -> list[str]:
    out: list[str] = []
    for item in items:
        text = str(item).strip()
        if text and text not in out:
            out.append(text)
    return out


def _by_short(tests: Sequence[str]) -> dict[str, set[str]]:
    """Maven ids by their `Class#method`; a `::` id has no short form and is never indexed."""
    index: dict[str, set[str]] = {}
    for test in tests:
        if not _is_node_id(test):
            index.setdefault(_short(test), set()).add(test)
    return index


def _pair(left: Sequence[str], right: Sequence[str]) -> tuple[set[str], set[str], set[str]]:
    """Which `left` ids have a counterpart in `right` and which `right` ids were used: equal full ids,
    or `Class#method` where one side carries no package. A short id that two or more qualified ids share
    is ambiguous - returned as the short key, matched to nothing. An id carrying `::` (either side)
    matches an equal full id only: never shortened, never qualified, never ambiguous."""
    right_full = set(right)
    right_short = _by_short(right)
    left_short = _by_short(left)
    matched_left: set[str] = set()
    matched_right: set[str] = set()
    ambiguous: set[str] = set()
    for test in left:
        if test in right_full:
            matched_left.add(test)
            matched_right.add(test)
            continue
        if _is_node_id(test):
            continue
        short = _short(test)
        if _qualified(test):
            counterparts = {r for r in right_short.get(short, ()) if not _qualified(r)}
            if not counterparts:
                continue
            if len({t for t in left_short.get(short, ()) if _qualified(t)}) > 1:
                ambiguous.add(short)
                continue
        else:
            counterparts = {r for r in right_short.get(short, ()) if _qualified(r)}
            if len(counterparts) > 1:
                ambiguous.add(short)
                continue
            if not counterparts:
                continue
        matched_left.add(test)
        matched_right |= counterparts
    return matched_left, matched_right, ambiguous


def _declared_ids(record: Mapping[str, Any]) -> list[str]:
    """The declared test ids of a `baseline_repairs` record, one per id (dicts or strings)."""
    out: list[str] = []
    for item in record.get("declared") or []:
        text = item.get("test") if isinstance(item, Mapping) else item
        for test in split_test_ids(str(text or "")):
            if test not in out:
                out.append(test)
    return out


def reconcile(
    newly_passing: Iterable[Any],
    *,
    declared: Iterable[Any],
    still_failing: Iterable[Any] | None = None,
    observed: Iterable[Any] | None = None,
    extra_passing: Iterable[Any] | None = None,
    extra_failing: Iterable[Any] | None = None,
) -> dict[str, Any]:
    """The gate's `newly_passing` against the declared repairs. Always: `matched` (newly passing and
    declared), `undeclared` (newly passing, not declared), `declared_not_newly_passing`, `ambiguous`.
    With `still_failing` (arm X's `baseline_failing_now`): `declared_still_failing` and
    `declared_outside_baseline` - declared, but neither newly passing, still failing nor observed: a test
    whose module the baseline never ran. With `observed` (the product's surefire-observed
    repairs): `observed_not_newly_passing` and `newly_passing_not_observed`. With `extra_passing` /
    `extra_failing` (the ids of the gate's `extra: true` rows - touched modules
    outside its test command, run without a baseline): `declared_passing_extra` and
    `declared_failing_extra`, the declared repairs that are not newly passing and that pass or fail
    there - observed, though without a baseline nobody can say the test failed before; neither is in
    `declared_outside_baseline`. Every list sorted, `counts` beside them, `key` stating the comparison
    rule."""
    passing = _dedupe(newly_passing)
    declared_ids = _dedupe(declared)
    matched, used, ambiguous = _pair(passing, declared_ids)
    out: dict[str, Any] = {
        "key": RECONCILIATION_KEY_RULE,
        "matched": sorted(matched),
        "undeclared": sorted(set(passing) - matched),
        "declared_not_newly_passing": sorted(set(declared_ids) - used),
    }
    rest = set(out["declared_not_newly_passing"])
    if extra_passing is not None or extra_failing is not None:
        for key, ids in (
            ("declared_passing_extra", extra_passing),
            ("declared_failing_extra", extra_failing),
        ):
            found, _, amb = _pair(sorted(rest), _dedupe(ids or ()))
            ambiguous |= amb
            out[key] = sorted(found)
            rest -= found
    if still_failing is not None:
        failing_now = _dedupe(still_failing)
        declared_failing, _, amb = _pair(sorted(rest), failing_now)
        ambiguous |= amb
        out["declared_still_failing"] = sorted(declared_failing)
        rest -= declared_failing
        if observed is not None:
            declared_observed, _, amb = _pair(sorted(rest), _dedupe(observed))
            ambiguous |= amb
            rest -= declared_observed
        out["declared_outside_baseline"] = sorted(rest)
    if observed is not None:
        seen = _dedupe(observed)
        passing_seen, observed_used, amb = _pair(passing, seen)
        ambiguous |= amb
        out["observed_not_newly_passing"] = sorted(set(seen) - observed_used)
        out["newly_passing_not_observed"] = sorted(set(passing) - passing_seen)
    out["ambiguous"] = sorted(ambiguous)
    out["counts"] = {k: len(v) for k, v in out.items() if isinstance(v, list)}
    return out


def _extra_ids(gate: Mapping[str, Any] | None, key: str) -> list[str] | None:
    """The `key` (`passing` / `failing`) ids of the gate's `extra: true` rows, or `None`
    when the gate has no such row."""
    by_service = (gate or {}).get("by_service")
    rows = [
        row
        for row in (by_service.values() if isinstance(by_service, Mapping) else ())
        if isinstance(row, Mapping) and row.get("extra")
    ]
    if not rows:
        return None
    return [str(test) for row in rows for test in (row.get(key) or [])]


def _reconcile_record(
    record: dict[str, Any], newly_passing: Sequence[str], gate: Mapping[str, Any] | None = None
) -> None:
    """Write `RECONCILIATION_KEY` on a `baseline_repairs` record: arm X's product record (source
    `surefire`) brings `baseline_failing_now` and its observed repairs; an agent arm's (or the gate
    fallback's) brings the declarations only - the gate records `current_failures` as a count.
    `gate` brings the ids of its `extra: true` rows, when it has any."""
    failing_now = record.get("baseline_failing_now")
    observed: list[str] | None = None
    if record.get("source") != SOURCE_GATE:
        observed = [
            str(t)
            for key in ("related", "unrelated", "incidental")
            for t in (record.get(key) or [])
        ]
    record[RECONCILIATION_KEY] = reconcile(
        newly_passing,
        declared=_declared_ids(record),
        still_failing=failing_now if isinstance(failing_now, list) else None,
        observed=observed,
        extra_passing=_extra_ids(gate, "passing"),
        extra_failing=_extra_ids(gate, "failing"),
    )


#: The key of `baseline_repairs` listing the integration pass's new failures the gate cannot see.
INTEGRATION_ONLY_KEY = "integration_only_failures"
#: Directories a class-file search never enters.
_SEARCH_PRUNED = frozenset({".git", "node_modules", "target", "build", "dist", ".m2"})
#: The directory an estate keeps its other clones under (`<tree>/scratch/<repository>/`).
_SCRATCH = "scratch"


def _failure_id(entry: str) -> str:
    """The id an integration report's `failures` entry starts with: the text before its first spaced
    dash or `: ` (`pkg.T#m — why`, `pkg.T#m: boom`, `module — did not compile`); a
    `<repository>::<suite>::<test name>` id whole."""
    text = str(entry).strip()
    if _is_node_id(text):
        return text
    head = _SPACED_DASH.split(text, maxsplit=1)[0]
    return head.split(": ", 1)[0].strip()


def _module_of_path(tree: Path, path: Path) -> str | None:
    parts = path.relative_to(tree).parts
    if parts and parts[0] == _SCRATCH:
        parts = parts[1:]
    return parts[0] if len(parts) > 1 else None


def _modules_by_class(tree: Path) -> dict[str, set[str]]:
    """`{file stem: {module}}` over `tree`, a module being a path's first directory (the second
    under `scratch/`). One walk; build output and dependency directories are not entered."""
    found: dict[str, set[str]] = {}
    for root, dirs, files in os.walk(tree):
        dirs[:] = [d for d in dirs if d not in _SEARCH_PRUNED]
        for name in files:
            module = _module_of_path(tree, Path(root) / name)
            if module is not None:
                found.setdefault(name.split(".", 1)[0], set()).add(module)
    return found


def integration_only_failures(
    failing_new: Sequence[str],
    *,
    gated: Iterable[str],
    regressions: Iterable[str],
    tree: Path | None,
) -> list[dict[str, Any]]:
    """The integration pass's new failures that sit outside the modules the gate ran:
    one `{"id", "module"}` per entry of `failing_new` whose id the gate did not report
    as a regression and whose module is not a gated one, in the list's order.

    The module is the repository of a `<repository>::…` id, the entry itself when it names a
    directory of `tree` (a module that did not compile), else the one module of `tree` holding a
    file named like the id's class; `None` when no tree is readable or the class is in no module or
    in several - such an entry is listed, never dropped. A record, not a verdict: nothing reads it
    to score.
    """
    gated_set = {str(g) for g in gated}
    seen = {str(r) for r in regressions}
    has_tree = tree is not None and tree.is_dir()
    by_class: dict[str, set[str]] | None = None
    out: list[dict[str, Any]] = []
    for entry in failing_new:
        test = _failure_id(entry)
        if not test or test in seen:
            continue
        module: str | None = None
        if _is_node_id(test):
            module = test.split("::", 1)[0]
        elif test in gated_set or (
            has_tree
            and tree is not None
            and "/" not in test
            and ((tree / test).is_dir() or (tree / _SCRATCH / test).is_dir())
        ):
            module = test
        elif has_tree and tree is not None:
            if by_class is None:
                by_class = _modules_by_class(tree)
            modules = by_class.get(test.split("#", 1)[0].rsplit(".", 1)[-1], set())
            module = next(iter(modules)) if len(modules) == 1 else None
        if module in gated_set:
            continue
        out.append({"id": test, "module": module})
    return out


def _record_integration_only(
    record: dict[str, Any], gate: Mapping[str, Any], ledger: Mapping[str, Any]
) -> None:
    """Write `INTEGRATION_ONLY_KEY` into arm X's record when it carries `failing_new` and the gate
    reports its modules; otherwise nothing (a record without the list, a gate that did not run).
    """
    failing_new = record.get("failing_new")
    by_service = gate.get("by_service")
    if not isinstance(failing_new, list) or not isinstance(by_service, Mapping):
        return
    workspace = ledger.get("workspace")
    record[INTEGRATION_ONLY_KEY] = integration_only_failures(
        [str(f) for f in failing_new],
        gated=by_service,
        regressions=[str(r) for r in (gate.get("regressions") or [])],
        tree=Path(workspace) if isinstance(workspace, str) and workspace else None,
    )


#: `baseline_repairs[FLAKY_BASELINE_KEY]`: the test ids whose outcome changed
#: in a module the run did not touch - `{"id", "module", "was"}`, `was` naming the list the id left.
FLAKY_BASELINE_KEY = "flaky_baseline"
_FAILING_NEW_KEY = "failing_new"
_WAS_INCIDENTAL = "incidental"


def _is_test_id(test: str) -> bool:
    return _is_node_id(test) or "#" in test


def _class_files(tree: Path) -> dict[str, list[tuple[str, str]]]:
    """`{file stem: [(module, the file's path in the tree without its extension)]}` - what places a
    qualified id by its package. One walk, pruned as `_modules_by_class`."""
    found: dict[str, list[tuple[str, str]]] = {}
    for root, dirs, files in os.walk(tree):
        dirs[:] = [d for d in dirs if d not in _SEARCH_PRUNED]
        for name in files:
            path = Path(root) / name
            module = _module_of_path(tree, path)
            if module is not None:
                stem = name.split(".", 1)[0]
                where = path.relative_to(tree).parent.as_posix() + "/" + stem
                found.setdefault(stem, []).append((module, where))
    return found


class _ModuleFinder:
    """The module of a test id: its repository for a `<repository>::…` id; else the gate row
    listing it (`newly_passing`, `regressions`); else the one module of the tree holding the id's
    class file - under its package's directories when the id carries a package. `None` when
    nothing places it, or several modules do."""

    def __init__(self, by_service: Any, tree: Path | None) -> None:
        self._by_id: dict[str, str] = {}
        for module, row in (by_service.items() if isinstance(by_service, Mapping) else ()):
            if not isinstance(row, Mapping):
                continue
            for key in ("newly_passing", "regressions"):
                for test in row.get(key) or []:
                    self._by_id.setdefault(str(test), str(module))
        self._tree = tree if tree is not None and tree.is_dir() else None
        self._files: dict[str, list[tuple[str, str]]] | None = None

    def module_of(self, test: str) -> str | None:
        if _is_node_id(test):
            return test.split("::", 1)[0]
        if test in self._by_id:
            return self._by_id[test]
        if self._tree is None:
            return None
        if self._files is None:
            self._files = _class_files(self._tree)
        qualified = test.split("#", 1)[0]
        package, _, cls = qualified.rpartition(".")
        wanted = "/" + package.replace(".", "/") + "/" + cls if package else ""
        modules = {
            module for module, where in self._files.get(cls, []) if ("/" + where).endswith(wanted)
        }
        return next(iter(modules)) if len(modules) == 1 else None


def _record_flaky_baseline(
    record: dict[str, Any], gate: Mapping[str, Any], changed: Sequence[str], tree: Path | None
) -> None:
    """Move the test ids of `incidental` and `failing_new` whose module the run did not touch into
    `FLAKY_BASELINE_KEY`, and out of `INTEGRATION_ONLY_KEY`.

    A test that fails at the baseline and passes at the end - or the reverse - in a module holding
    none of the patch's paths changed without the run editing anything near it: an order-dependent
    test reads `incidental` on one run and new failure on the next. Such an id is neither a repair
    nor a failure of the run. Judged only on a row whose patch names a path (`changed`); a module
    entry (one that did not compile), an id `_ModuleFinder` cannot place and every id of a touched
    module stay where they are. A changed dependency can have the same effect on an untouched
    module - the mark says the run did not touch it, not why it flipped. A record, not a verdict.
    """
    paths = [c.replace("\\", "/").lstrip("./") for c in changed if c]
    if not paths:
        return
    finder = _ModuleFinder(gate.get("by_service"), tree)
    flaky: list[dict[str, Any]] = []

    def untouched_module(test: str) -> str | None:
        if not _is_test_id(test):
            return None
        module = finder.module_of(test)
        if module is None or any(p.startswith(module + "/") for p in paths):
            return None
        return module

    kept: list[Any] = []
    for test in record.get(_WAS_INCIDENTAL) or []:
        module = untouched_module(str(test))
        if module is None:
            kept.append(test)
        else:
            flaky.append({"id": str(test), "module": module, "was": _WAS_INCIDENTAL})
    if isinstance(record.get(_WAS_INCIDENTAL), list):
        record[_WAS_INCIDENTAL] = kept
    failing_new = record.get(_FAILING_NEW_KEY)
    if isinstance(failing_new, list):
        kept = []
        for entry in failing_new:
            test = _failure_id(str(entry))
            module = untouched_module(test)
            if module is None:
                kept.append(entry)
            else:
                flaky.append({"id": test, "module": module, "was": _FAILING_NEW_KEY})
        record[_FAILING_NEW_KEY] = kept
    only = record.get(INTEGRATION_ONLY_KEY)
    if isinstance(only, list):
        marked = {item["id"] for item in flaky}
        record[INTEGRATION_ONLY_KEY] = [
            item for item in only if not (isinstance(item, Mapping) and item.get("id") in marked)
        ]
    record[FLAKY_BASELINE_KEY] = flaky


#: `baseline_repairs[VERIFIED_GREEN_KEY]`, arm X only: one `{"row", "kind",
#: "failing_added", "failing_added_count", "ids_from", "by"}` per gate row and kind that fails on
#: what the patch wrote while the arm's own reports said green - `by` names them (`child <story>`,
#: `integration pass`). `[]` when the two agree. The gate row carries `by` under the same key.
#: `kind` is `KIND_TESTS_FAILED` (ids = tests the patch adds) or
#: `KIND_FAILED_TO_RUN` (ids = files the patch adds or changes that the gate could not load or
#: compile; no test of theirs has an outcome) or `KIND_EXISTING_SUITE` (below). An entry
#: without `kind` is `KIND_TESTS_FAILED`.
VERIFIED_GREEN_KEY = "verified_green_by"
KIND_TESTS_FAILED = "tests_failed"
KIND_FAILED_TO_RUN = "failed_to_run"
#: Ids = suite files the patch did NOT write that the gate could not run in
#: a row whose tree the patch changed, and that did not fail to run at the baseline - a source
#: change broke an existing suite while the arm's reports said green. Such an entry also carries
#: `ran_at_baseline_by` (which key of the gate row says the suite ran at the baseline),
#: `patch_files` (the first `PATCH_FILES_CAP` files of the patch under the row) and
#: `patch_files_count`. A disagreement record: it adds to no regression count.
KIND_EXISTING_SUITE = "existing_suite_failed_to_run"
#: The gate row's list of the suites that failed to run at the baseline too (the many-part gate
#: writes it): with the key on the row, a suite outside it ran at the baseline.
SUITES_AT_BASELINE_KEY = "suites_failed_to_run_baseline"
#: How many of the patch's files under a row an `KIND_EXISTING_SUITE` entry names.
PATCH_FILES_CAP = 5
#: A path that reads as a test file: a test directory on its way, or a test marker in its name.
_TEST_FILE = re.compile(
    r"(?:^|/)(?:tests?|__tests__|specs?)/|\.(?:test|spec)\.[A-Za-z0-9]+$|Tests?\.[A-Za-z0-9]+$"
)
_PATH_TOKEN = re.compile(r"[\w./@+-]+")
#: The title a runner gives a file it could not run: the last part of a suite-level failing id
#: (`<row>::<file>::<title>`), which names a file and no test.
SUITE_FAILED_TITLES: tuple[str, ...] = (JEST_SUITE_FAILED,)
#: A row's `failure_class` that says its code did not compile (read with `compiled: false`).
_COMPILE_CLASS = "compile"
#: How many of a row's added failing ids the entry names; `failing_added_count` is whole.
FAILING_ADDED_CAP = 20
BY_INTEGRATION = "integration pass"
_TAIL_HEADING = re.compile(r"^\s*●\s+(?P<name>\S.*?)\s*$", re.MULTILINE)
_HEADING_SEPARATOR = " › "


def added_lines_of_patch(text: str) -> dict[str, list[str]]:
    """`{path: the lines the patch adds to it}` for every file of a unified diff."""
    out: dict[str, list[str]] = {}
    current: list[str] | None = None
    for line in text.splitlines():
        header = _DIFF_HEADER.match(line)
        if header is not None:
            current = out.setdefault(header.group("new"), [])
        elif current is not None and line.startswith("+") and not line.startswith("+++"):
            current.append(line[1:])
    return out


def _under(path: str, row: str) -> bool:
    """Whether `path` lies in the tree a gate row names (the row's name is one of its directories)."""
    return bool(row) and f"/{row}/" in f"/{path}"


def _test_name(test: str) -> tuple[str, str | None]:
    """`(name, class)` of a failing id: the last `::` part, the method of `Class#method` with the
    class's short name, or the last part of a `suite › name` heading."""
    if "::" in test:
        return test.rsplit("::", 1)[-1].strip(), None
    if "#" in test:
        cls, method = test.split("#", 1)
        return method.strip(), cls.rsplit(".", 1)[-1]
    return test.rsplit(_HEADING_SEPARATOR, 1)[-1].strip(), None


def _added_by_patch(test: str, row: str, added: Mapping[str, Sequence[str]]) -> bool:
    """Whether a failing id is a test the patch adds: its name stands on a line the patch adds to a
    file of the row's tree - for `Class#method`, a file named after the class, the method called."""
    name, cls = _test_name(test)
    if not name:
        return False
    needle = f"{name}(" if cls is not None else name
    for path, lines in added.items():
        if not _under(path, row):
            continue
        if cls is not None and Path(path).stem != cls:
            continue
        if any(needle in line for line in lines):
            return True
    return False


def _row_failing_ids(row: Mapping[str, Any]) -> tuple[list[str], str]:
    """A failing gate row's ids and where they were read: `failing_ids`, else `regressions`, else
    the test headings of its `failure_tail` (a row that keeps a count and a tail only)."""
    for key in ("failing_ids", "regressions"):
        ids = row.get(key)
        if isinstance(ids, list) and ids:
            return _dedupe(str(i) for i in ids), key
    tail = row.get("failure_tail")
    if isinstance(tail, str):
        return _dedupe(m.group("name") for m in _TAIL_HEADING.finditer(tail)), "failure_tail"
    return [], ""


def _names_one(entries: Any, tests: Sequence[str]) -> bool:
    """Whether a list of reported failures holds one of `tests` (the id, or its name in the text)."""
    names = [_test_name(test)[0] for test in tests]
    for entry in entries if isinstance(entries, list) else []:
        text = str(entry)
        if any(test in text for test in tests) or any(name and name in text for name in names):
            return True
    return False


def _children_green(verification: Any, row: str, tests: Sequence[str]) -> list[str]:
    """The stories whose `verification` said the row's tree was green: built, no failed test, a
    `module_scope` path through the row's directory, and none of `tests` on its `failing` list."""
    out: list[str] = []
    for story, block in verification.items() if isinstance(verification, Mapping) else []:
        if not isinstance(block, Mapping) or block.get("built") is not True:
            continue
        scope = block.get("module_scope")
        if not any(_under(f"{s}/", row) for s in (scope if isinstance(scope, list) else [])):
            continue
        if block.get("tests_failed") not in (0, None) or _names_one(block.get("failing"), tests):
            continue
        out.append(f"child {story}")
    return out


def _suite_file(test: str) -> str | None:
    """The file of a suite-level failing id (`<row>::<file>::<SUITE_FAILED_TITLES>`), else `None`:
    the runner could not run that file, so the id names no test."""
    parts = [part.strip() for part in test.split("::")]
    if len(parts) < 2 or parts[-1] not in SUITE_FAILED_TITLES:
        return None
    return parts[-2] or None


def _written_in_row(row: str, added: Mapping[str, Sequence[str]]) -> dict[str, str]:
    """`{path relative to the row's tree: patch path}` for every file the patch adds or changes
    there - a file it gives at least one line (a file it only removes is not one it wrote)."""
    out: dict[str, str] = {}
    marker = f"/{row}/"
    for path, lines in added.items():
        if lines and _under(path, row):
            out[f"/{path}".split(marker, 1)[1]] = path
    return out


def _failed_to_run(
    row: Mapping[str, Any], name: str, ids: Sequence[str], added: Mapping[str, Sequence[str]]
) -> tuple[list[str], str]:
    """The files the patch wrote in a row's tree that the gate could not run, and where they were
    read: the file of each suite-level failing id (`""`: where the ids were read); else,
    on a row that did not compile and keeps no failing id, the written files its `failure_tail`
    names (`failure_tail`)."""
    written = _written_in_row(name, added)
    files = _dedupe(
        file for file in (_suite_file(test) for test in ids) if file is not None and file in written
    )
    if files:
        return files, ""
    tail = row.get("failure_tail")
    if (
        not ids
        and (row.get("compiled") is False or row.get("failure_class") == _COMPILE_CLASS)
        and isinstance(tail, str)
    ):
        return [file for file in sorted(written) if file in tail], "failure_tail"
    return [], ""


def _tail_test_files(tail: str, row: str) -> list[str]:
    """The test files of a row's tree its `failure_tail` names, relative to the row: each
    path through the row's directory that reads as a test file (`_TEST_FILE`)."""
    marker = f"/{row}/"
    found: list[str] = []
    for token in _PATH_TOKEN.findall(tail):
        if marker not in f"/{token}":
            continue
        rel = f"/{token}".split(marker, 1)[1].rstrip(".")
        if "." in rel.rsplit("/", 1)[-1] and _TEST_FILE.search(rel):
            found.append(rel)
    return _dedupe(found)


def _ran_at_baseline(row: Mapping[str, Any], name: str, file: str) -> str:
    """Which key of a gate row says the suite `file` ran at the baseline, `""` when none does.
    The row's own list of the suites that failed to run at the baseline too
    (`SUITES_AT_BASELINE_KEY`) decides when the row carries it: the gate compared the two runs,
    and a suite whose tests were all skipped at the baseline is still one that loaded there. A
    row without the list (an older record, or a gate that does not write it) needs the
    suite's tests among the baseline-passing ids the row keeps: an id of that file under
    `vanished_ids`, or under `regressions` (a run the gate could not read per test). Without
    either nothing says the suite ever ran, and no entry is written."""
    at_baseline = row.get(SUITES_AT_BASELINE_KEY)
    if isinstance(at_baseline, list):
        return "" if file in at_baseline else SUITES_AT_BASELINE_KEY
    prefix = f"{name}::{file}::"
    for key in ("vanished_ids", "regressions"):
        ids = row.get(key)
        if isinstance(ids, list) and any(str(i).startswith(prefix) for i in ids):
            return key
    return ""


def _existing_suites(
    row: Mapping[str, Any], name: str, ids: Sequence[str], added: Mapping[str, Sequence[str]]
) -> tuple[list[str], str, str]:
    """`(files, where they were read, which key says they ran at the baseline)` for the suites
    the patch did not write that the gate could not run in a row whose tree the patch changed:
    the file of each suite-level failing id that ran at the baseline
    (`_ran_at_baseline`); else, on a row that did not compile and keeps no failing id, the test
    files its `failure_tail` names - when the row held tests at the baseline (`baseline_tests`,
    `vanished_not_compiled`, `vanished` or `unreadable`). Nothing in a row the patch left alone.
    """
    if not any(_under(path, name) for path in added):
        return [], "", ""
    written = _written_in_row(name, added)
    files: list[str] = []
    how = ""
    for file in _dedupe(f for f in (_suite_file(test) for test in ids) if f is not None):
        ran = "" if file in written else _ran_at_baseline(row, name, file)
        if ran:
            files.append(file)
            how = how or ran
    if files:
        return files, "", how
    tail = row.get("failure_tail")
    if (
        not ids
        and (row.get("compiled") is False or row.get("failure_class") == _COMPILE_CLASS)
        and isinstance(tail, str)
    ):
        ran = next(
            (
                key
                for key in ("baseline_tests", "vanished_not_compiled", "vanished", "unreadable")
                if row.get(key)
            ),
            "",
        )
        named = [file for file in _tail_test_files(tail, name) if file not in written]
        if ran and named:
            return named, "failure_tail", ran
    return [], "", ""


def _said_not_compiling(record: Mapping[str, Any], row: str) -> bool:
    """Whether the integration pass's classification lists the row among the modules that do not
    compile (any list of the `NON_COMPILING_KEY` split): it did not report that row green."""
    split = record.get(NON_COMPILING_KEY)
    lists = split.values() if isinstance(split, Mapping) else []
    return any(
        str(module) == row or _under(f"{module}/", row)
        for names in lists
        if isinstance(names, list)
        for module in names
    )


def _record_verified_green(
    record: dict[str, Any], gate: Mapping[str, Any], diff: str, ledger: Mapping[str, Any]
) -> None:
    """Write `VERIFIED_GREEN_KEY` into arm X's record: for each failing gate row, the
    failing ids that are tests the patch adds and which of the arm's own reports said green - the
    children's `verification` (the fan-out record) and the integration pass (a report was present
    and the classification's failure lists hold none of them). A row nobody reported green, or one
    failing on tests the patch did not add, leaves no entry; the gate row is given the names too.
    Nothing without the gate's rows. A record, not a verdict.

    A file the gate could not run has no test id, so a second entry per row,
    `kind: KIND_FAILED_TO_RUN`, names the files the patch adds or changes
    that the gate could not load or compile (`_failed_to_run`); the integration pass said green
    when, besides the above, its classification does not list the row as not compiling.

    A third entry per row, `kind: KIND_EXISTING_SUITE`, names the suites the
    patch did not write that the gate could not run in a row whose tree the patch changed and
    that ran at the baseline (`_existing_suites`) - a source change that broke an existing suite.
    The same reports decide `by`. It is a disagreement record and counts no regression: the
    suite's baseline-passing tests are the row's `vanished` (or its `regressions` when the row
    is `unreadable`) by the gate's own rules, which this leaves as they are."""
    by_service = gate.get("by_service")
    if not isinstance(by_service, Mapping):
        return
    added = added_lines_of_patch(diff)
    fan_out = ledger.get("developer_fan_out")
    verification = fan_out.get("verification") if isinstance(fan_out, Mapping) else None
    reported = record.get("integration_report", record.get("executer_report")) == "present"
    entries: list[dict[str, Any]] = []
    for name, row in by_service.items():
        if not isinstance(row, Mapping):
            continue
        ids, source = _row_failing_ids(row) if row.get("failures") else ([], "")
        own = [
            test
            for test in ids
            if _suite_file(test) is None and _added_by_patch(test, str(name), added)
        ]
        files, files_source = _failed_to_run(row, str(name), ids, added)
        existing, existing_source, ran = _existing_suites(row, str(name), ids, added)
        names: list[str] = []
        for kind, found, where in (
            (KIND_TESTS_FAILED, own, source),
            (KIND_FAILED_TO_RUN, files, files_source or source),
            (KIND_EXISTING_SUITE, existing, existing_source or source),
        ):
            if not found:
                continue
            by = _children_green(verification, str(name), found)
            if (
                reported
                and not any(
                    _names_one(record.get(key), found)
                    for key in (_FAILING_NEW_KEY, "baseline_failing_now")
                )
                and not (kind != KIND_TESTS_FAILED and _said_not_compiling(record, str(name)))
            ):
                by.append(BY_INTEGRATION)
            if not by:
                continue
            entry: dict[str, Any] = {
                "row": str(name),
                "kind": kind,
                "failing_added": found[:FAILING_ADDED_CAP],
                "failing_added_count": len(found),
                "ids_from": where,
                "by": by,
            }
            if kind == KIND_EXISTING_SUITE:
                changed = sorted(path for path in added if _under(path, str(name)))
                entry.update(
                    ran_at_baseline_by=ran,
                    patch_files=changed[:PATCH_FILES_CAP],
                    patch_files_count=len(changed),
                )
            entries.append(entry)
            names.extend(who for who in by if who not in names)
        if names and isinstance(row, dict):
            row[VERIFIED_GREEN_KEY] = names
    record[VERIFIED_GREEN_KEY] = entries


def _resolve_recorded_declarations(record: dict[str, Any], gate: Mapping[str, Any]) -> None:
    """Arm X's record: a declaration the pipeline recorded with its module after the id
    (`T#m (module-a)`) is resolved as an agent arm's is; a record without such an id is untouched.
    """
    declared = record.get("declared")
    if not isinstance(declared, list) or not any(
        isinstance(d, Mapping) and _ANNOTATION_TEXT.search(str(d.get("test") or ""))
        for d in declared
    ):
        return
    entries = [d for d in declared if isinstance(d, Mapping)]
    record["declared"], resolved = _resolve_in_modules(entries, gate.get("by_service"))
    if resolved:
        record[DECLARED_IN_MODULE_KEY] = resolved


def record_test_repairs(
    trial: Any,
    *,
    stream: Path | None,
    ledger: Mapping[str, Any] | None,
    diff: str,
    tree: Path | None = None,
) -> None:
    """Fill `trial.preflight_failed_tests` and `trial.baseline_repairs` after the gate. Never raises.

    `tree` is the arm's tree as the harness holds it: what places a test id in
    a module for `FLAKY_BASELINE_KEY` when no gate row lists it (arm X's ledger `workspace` is
    preferred when it is a directory here).

    `ledger` set is arm X (the ledger's keys win, the gate is the fallback); `stream` set is an agent arm
    (the transcript's marker lines, the gate's `newly_passing`). A gate that did not run leaves an agent
    arm's `baseline_repairs` `{}`: without `newly_passing` there is nothing to classify.
    """
    try:
        gate = (getattr(trial.score, "detail", None) or {}).get("gate") or {}
        newly_passing = [str(t) for t in (gate.get("newly_passing") or [])]
        changed = changed_paths_of_patch(diff)
        if ledger is not None:
            trial.preflight_failed_tests = preflight_failed_tests_of_ledger(ledger)
            trial.preflight = preflight_record_of_ledger(ledger)
            has_record = isinstance(ledger.get(TEST_REPAIRS_KEY), Mapping)
            if has_record or newly_passing:
                trial.baseline_repairs = arm_x_repairs(
                    ledger, newly_passing=newly_passing, changed_paths=changed
                )
                if gate:
                    _resolve_recorded_declarations(trial.baseline_repairs, gate)
                    _reconcile_record(trial.baseline_repairs, newly_passing, gate)
                    # The new failures only the integration pass saw.
                    _record_integration_only(trial.baseline_repairs, gate, ledger)
                    # What flipped in a module the run did not touch.
                    workspace = ledger.get("workspace")
                    own = Path(workspace) if isinstance(workspace, str) and workspace else None
                    _record_flaky_baseline(
                        trial.baseline_repairs,
                        gate,
                        changed,
                        own if own is not None and own.is_dir() else tree,
                    )
                    # Who reported green the added tests the gate reads failing.
                    _record_verified_green(trial.baseline_repairs, gate, diff, ledger)
            return
        lines = _read_lines(stream)
        trial.preflight_failed_tests = preflight_failed_tests_of_stream(lines)
        if gate:
            # `T#m (module-a)` is the qualified id module-a reports.
            declared, resolved = _resolve_in_modules(
                annotated_repairs_of_stream(lines), gate.get("by_service")
            )
            trial.baseline_repairs = agent_arm_repairs(
                newly_passing=newly_passing, changed_paths=changed, declared=declared
            )
            if resolved:
                trial.baseline_repairs[DECLARED_IN_MODULE_KEY] = resolved
            # What the arm wrote beside what was read (`declared`).
            trial.baseline_repairs[LINES_WRITTEN_KEY] = repaired_lines_of_stream(lines)
            # Of those, the lines read and the text of each line that was not.
            unread = repaired_lines_unread_of_stream(lines)
            trial.baseline_repairs[LINES_READ_KEY] = trial.baseline_repairs[
                LINES_WRITTEN_KEY
            ] - len(unread)
            trial.baseline_repairs[LINES_UNREAD_KEY] = unread
            if unread:  # each unread line named by what kept it unread
                trial.baseline_repairs[LINES_UNREAD_SHAPES_KEY] = unread_shapes(unread)
            _reconcile_record(trial.baseline_repairs, newly_passing, gate)
            _record_flaky_baseline(trial.baseline_repairs, gate, changed, tree)
    except Exception:  # noqa: BLE001 - a reading that failed is not recorded, never a lost trial
        return
