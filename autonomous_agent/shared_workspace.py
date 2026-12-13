"""The shared agents workspace: three self-jailed Strands tools over one run's `shared/` directory.

The authoring roles - the Business Agent, the
Solutions-Architect, the Developer and every fan-out child - store files here and reference them to
one another instead of pasting them into a hand-off. `ledger.new_run` creates the directory beside
`workspace/` and `build_shared_tools(ledger.shared_dir(ledger))` builds the tools once per run; the
roles' guardrail exempts them from the workspace path check because **the tools enforce their own
jail**: every path is run-relative, resolved with symlinks followed, and required to stay inside the
root (`resolve_inside`). An escape, a missing file or an unknown mode comes back as `error:` text -
**nothing here raises to the agent** - so a misaimed call costs the model one turn and nothing else.

Two concurrency properties, both load-bearing for agents running at once over the same directory:

- `overwrite` writes a temporary file in the target's directory and `os.replace`s it, which is atomic
  on one filesystem: a concurrent reader sees the old file or the new one, never a torn one, and the
  last writer wins.
- `append` opens with `O_APPEND` (Python's append mode) and hands the kernel the whole payload in one
  write, so concurrent appends interleave whole rather than character by character.

There is no file locking beyond that, and no shared directory across runs.

The tool functions are closures built by `build_shared_tools`, the shape
`grounding/research_dispatch.build_dispatch_research` uses: the inner functions' docstrings are the
descriptions Strands advertises to the model, so they say what a model needs - run-relative paths
(`stories/S-7.md`), the `<dir>/` convention (one file per item), and the two write modes.
"""

from __future__ import annotations

import contextlib
import os
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from strands import tool

from autonomous_agent import project_config

#: The three tool names, in the order `build_shared_tools` returns them. `build_roles` puts them in
#: the authoring roles' tool lists and allowlists and names them in the guardrail's `read_only_tools`;
#: the guardrail keys its admission on these strings, so they live here once.
SHARED_TOOLS = ("shared_read", "shared_write", "shared_list")

#: The two ways `shared_write` writes. Anything else is refused as text.
WRITE_MODES = ("overwrite", "append")

#: How `shared_list` renders one file: the run-relative path and its size.
_LIST_LINE = "{path} ({size} bytes)"

#: What `shared_list` returns when nothing matches, so an empty result is a sentence and not a blank.
EMPTY_LISTING = "(empty)"

#: The suffix of the temporary file `overwrite` replaces into place. `shared_list` hides files carrying
#: it, so a listing taken while another agent's write is in flight does not show that agent's scratch.
_TEMP_SUFFIX = ".tmp"

#: **The head bound of a shared page handed to a story child**, in characters. A
#: Developer child's `shared_read` returns a page longer than this as its first part - cut at a heading
#: or a paragraph end, `page_parts` - plus a closing note naming the page and the `part` to ask for
#: next; the child's own story page and every other role's reads are whole.
#: `0` hands every page whole. Each part handed is one `shared_read`/`head` (or `part`) trace event.
SHARED_PAGE_HEAD_CHARS: int = project_config.default("context.shared_page_head_chars")

#: How many of the following parts the closing note of a part describes (their opening heading).
_NOTE_PARTS = 12


class SharedPathError(ValueError):
    """A path that does not resolve to a file inside the shared workspace; the message says why."""


def resolve_inside(root: Path, relative: str) -> Path:
    """`relative`, resolved under `root`, or `SharedPathError`.

    Refused: an empty path, an absolute path, any `..` component, and a path that resolves - symlinks
    followed - outside `root`. `..` is refused outright rather than merely checked for escape, the rule
    `ledger.write_execution_artifact` states: a path assembled from model output must mean what it
    says, and `a/../b` inside the root does not. A nested relative path whose parents do not exist yet
    is fine - `shared_write` creates them - which is what lets `stories/S-7.md` be the convention.
    """
    if not relative or not relative.strip():
        raise SharedPathError("the path is empty; give a run-relative path such as stories/S-7.md")
    given = Path(relative.strip())
    if given.is_absolute():
        raise SharedPathError(
            f"{relative!r} is absolute; paths are relative to the shared workspace (stories/S-7.md)"
        )
    if ".." in given.parts:
        raise SharedPathError(
            f"{relative!r} contains '..'; paths stay inside the shared workspace (stories/S-7.md)"
        )
    base = root.resolve()
    target = (base / given).resolve()
    if target == base or not target.is_relative_to(base):
        raise SharedPathError(
            f"{relative!r} resolves outside the shared workspace or to the workspace itself; "
            f"paths name a file inside it (stories/S-7.md)"
        )
    return target


def _error(exc: BaseException) -> str:
    return f"error: {exc}"


def _cut(text: str, bound: int) -> int:
    """Where to end a part of at most `bound` characters: before the last heading in its second half,
    else after the last paragraph end there, else after the last line end, else at the bound."""
    window = text[:bound]
    floor = bound // 2
    heading = window.rfind("\n#") + 1
    if heading > floor:
        return heading
    paragraph = window.rfind("\n\n") + 2
    if paragraph > floor:
        return paragraph
    line = window.rfind("\n") + 1
    return line if line > 0 else bound


def page_parts(text: str, bound: int) -> list[str]:
    """`text` as consecutive parts of at most `bound` characters whose concatenation is `text`.

    A text within the bound - or a bound of 0 or less - is one part. A cut falls before a
    heading, else at a paragraph end, else at a line end, else at the bound (`_cut`), so nothing is
    dropped and no part is empty.
    """
    if bound <= 0 or len(text) <= bound:
        return [text]
    parts: list[str] = []
    rest = text
    while len(rest) > bound:
        cut = _cut(rest, bound)
        parts.append(rest[:cut])
        rest = rest[cut:]
    if rest:
        parts.append(rest)
    return parts


def _opening(part: str) -> str:
    """The first heading line of a part, else its first non-blank line, shortened."""
    lines = [line.strip() for line in part.splitlines() if line.strip()]
    heading = next((line for line in lines if line.startswith("#")), lines[0] if lines else "")
    return heading[:80]


def _part_note(path: str, number: int, parts: Sequence[str], chars: int) -> str:
    """The closing note of one part: which part of which page, and how to read the next one."""
    count = len(parts)
    if number >= count:
        return f"\n\n[shared_read: part {number} of {count} of `{path}` - the end of the page.]"
    following = "; ".join(
        f"{index + 1}: {_opening(part)}"
        for index, part in enumerate(parts[number : number + _NOTE_PARTS], start=number)
    )
    return (
        f"\n\n[shared_read: part {number} of {count} of `{path}` ({chars} characters). A long page "
        "is handed in parts so that it is not re-read on every turn. Read on only when your work "
        f'needs it: shared_read(path="{path}", part={number + 1}). The following parts open with - '
        f"{following}.]"
    )


def build_shared_tools(
    root: Path,
    *,
    head_chars: int = 0,
    whole: Sequence[str] = (),
    on_head: Callable[[dict[str, Any]], None] | None = None,
) -> list[Any]:
    """The three shared-workspace tools for one run, closing over `root` (`ledger.shared_dir(ledger)`).

    Returned in `SHARED_TOOLS` order. Each inner function is a Strands `@tool`; called directly it runs
    as a plain function. None of them raises: every failure is a
    string starting with `error:`.

    `head_chars` above 0 builds `shared_read` with a `part` argument - a page
    longer than the bound comes back as one part of `page_parts` plus `_part_note`, a page named in
    `whole` (run-relative) and every page within the bound come back as they are, and `on_head` is
    called with `{path, part, parts, chars, handed_chars}` for each part handed. With the default, 0,
    every page comes back whole; the file on disk is never changed either way.
    """
    root = Path(root)
    whole_pages = {str(page).strip("/") for page in whole}

    def read_page(path: str, part: int = 1) -> str:
        try:
            target = resolve_inside(root, path)
            if target.is_dir():
                return f"error: {path!r} is a directory; use shared_list to see the files in it"
            if not target.exists():
                return f"error: {path!r} does not exist in the shared workspace; use shared_list"
            text = target.read_text(encoding="utf-8", errors="replace")
        except (SharedPathError, OSError) as exc:
            return _error(exc)
        relative = target.relative_to(root.resolve()).as_posix()
        parts = [text] if relative in whole_pages else page_parts(text, head_chars)
        if not 1 <= part <= len(parts):
            return f"error: {path!r} has {len(parts)} part(s); part {part} does not exist"
        if len(parts) == 1:
            return text
        if on_head is not None:
            with contextlib.suppress(Exception):  # a record that fails never costs the read
                on_head(
                    {
                        "path": relative,
                        "part": part,
                        "parts": len(parts),
                        "chars": len(text),
                        "handed_chars": len(parts[part - 1]),
                    }
                )
        return parts[part - 1] + _part_note(relative, part, parts, len(text))

    @tool(name="shared_read")
    def shared_read(path: str) -> str:
        """Read one file from the shared agents workspace and return its text.

        The shared workspace is a directory every agent of this run can read and write; hand-off notes
        name the files in it instead of pasting them. `path` is run-relative, for example
        `stories/S-7.md` or `requirements.md`; a directory named `<dir>/` holds one file per item, so a
        story S-7 is `stories/S-7.md`. Use `shared_list` to see what exists. A missing file, a
        directory, or a path outside the workspace returns text starting with `error:`.

        Args:
            path: The run-relative path of the file to read (e.g. `stories/S-7.md`).
        """
        return read_page(path)

    @tool(name="shared_read")
    def shared_read_in_parts(path: str, part: int = 1) -> str:
        """Read one file from the shared agents workspace and return its text.

        The shared workspace is a directory every agent of this run can read and write; hand-off notes
        name the files in it instead of pasting them. `path` is run-relative, for example
        `stories/S-7.md` or `requirements.md`; a directory named `<dir>/` holds one file per item, so a
        story S-7 is `stories/S-7.md`. Use `shared_list` to see what exists. A missing file, a
        directory, or a path outside the workspace returns text starting with `error:`.

        A long page comes back in parts: the first part, then a closing note that says how many parts
        the page has and what the following ones open with. Ask for a further part only when your work
        needs it.

        Args:
            path: The run-relative path of the file to read (e.g. `stories/S-7.md`).
            part: Which part of a long page to return, counted from 1 (default: the first).
        """
        return read_page(path, part)

    @tool(name="shared_write")
    def shared_write(path: str, content: str, mode: str = "overwrite") -> str:
        """Write one file in the shared agents workspace, for other agents of this run to read.

        `path` is run-relative, for example `stories/S-7.md`; missing parent directories are created.
        The convention is a directory named `<dir>/` holding one file per item - `stories/S-7.md` for
        story S-7, `requirements/R3.md` for requirement R3 - and an index file beside it (`stories.md`)
        listing them. Two modes: `overwrite` (the default) replaces the whole file atomically - a
        concurrent reader sees the old file or the new one, never a mix, and the last writer wins;
        `append` adds `content` to the end of the file, creating it if needed, and concurrent appends
        from several agents land whole, so use it for a shared log or a list other agents also extend.
        Returns `wrote N bytes to <path>`, or text starting with `error:` for a path outside the
        workspace or an unknown mode.

        Args:
            path: The run-relative path of the file to write (e.g. `stories/S-7.md`).
            content: The full text to write (overwrite) or to add at the end (append).
            mode: `overwrite` (default) or `append`.
        """
        if mode not in WRITE_MODES:
            return f"error: unknown mode {mode!r}; use one of {', '.join(WRITE_MODES)}"
        try:
            target = resolve_inside(root, path)
            if target.is_dir():
                return f"error: {path!r} is a directory; name a file inside it (stories/S-7.md)"
            target.parent.mkdir(parents=True, exist_ok=True)
            payload = content.encode("utf-8")
            if mode == "append":
                _append(target, payload)
            else:
                _replace(target, payload)
            return f"wrote {len(payload)} bytes to {path.strip()}"
        except (SharedPathError, OSError) as exc:
            return _error(exc)

    @tool(name="shared_list")
    def shared_list(prefix: str = "") -> str:
        """List the files in the shared agents workspace, one per line with its size in bytes.

        Paths are run-relative (`stories/S-7.md`), sorted; `prefix` narrows the listing to paths
        starting with it - `stories/` lists every story file, `requirements/` every requirement page.
        Returns `(empty)` when nothing matches. Read a file with `shared_read`.

        Args:
            prefix: Optional run-relative prefix to filter by (e.g. `stories/`); empty lists everything.
        """
        try:
            lines = [
                _LIST_LINE.format(path=relative, size=size)
                for relative, size in _files_under(root)
                if relative.startswith(prefix.strip())
            ]
        except OSError as exc:
            return _error(exc)
        return "\n".join(lines) if lines else EMPTY_LISTING

    return [shared_read_in_parts if head_chars > 0 else shared_read, shared_write, shared_list]


def write_text_atomic(target: Path, text: str) -> None:
    """Write `text` to `target` through the workspace's atomic replace, creating the parents.

    Public: the `blast_radius_of` tool stores each raw
    Lorekeeper report as a page under `shared/blast_radius/` with the same guarantee `shared_write`'s
    `overwrite` gives - a concurrent reader sees the old page or the new one, never a torn one.
    """
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    _replace(target, text.encode("utf-8"))


def _replace(target: Path, payload: bytes) -> None:
    """Write `payload` to a temporary file beside `target` and `os.replace` it into place (atomic)."""
    fd, temp = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=_TEMP_SUFFIX)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
        os.replace(temp, target)
    except BaseException:
        Path(temp).unlink(missing_ok=True)
        raise


def _append(target: Path, payload: bytes) -> None:
    """Append `payload` to `target` under `O_APPEND`, handing the kernel the whole payload at once.

    Binary append rather than text: a text-mode handle re-encodes and may split a long write into
    several chunks, and it is one `write(2)` per call that makes concurrent appends interleave whole.
    The bytes are already UTF-8 (`shared_write` encodes them), so no encoding is in play here.
    """
    with target.open("ab") as handle:
        handle.write(payload)


def _files_under(root: Path) -> list[tuple[str, int]]:
    """Every regular file under `root` as `(run-relative posix path, size)`, sorted.

    Symlinks are skipped - the tools refuse to follow one out of the root, so a listing does not
    advertise what they would then refuse - and so is an in-flight `overwrite`'s temporary file.
    """
    if not root.is_dir():
        return []
    found: list[tuple[str, int]] = []
    for path in root.rglob("*"):
        if path.is_symlink() or not path.is_file():
            continue
        if path.name.startswith(".") and path.name.endswith(_TEMP_SUFFIX):
            continue
        found.append((path.relative_to(root).as_posix(), path.stat().st_size))
    return sorted(found)
