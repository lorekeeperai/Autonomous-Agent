"""The `source_read` tool: one file of the run's working copy, line-numbered and bounded.

A design role has no workspace: its Guardrail refuses every path it is shown, and what it knows of
the code is what the knowledge store returns. `build_source_read_tool` gives such a role one
read-only view of the run's working copy - the start repository and the clones under `scratch/` -
so an identifier a story names can be one the role read rather than one it assumed.

**The tool is its own jail**, the shape of `shared_workspace.build_shared_tools`: the role's
Guardrail exempts it from the path check, and every path is resolved - symbolic links followed -
and required to stay inside the working copy. Refused, as text starting with `error:`: a path
outside the working copy, a directory, a missing file, a binary file, and the run's furniture (the
run's own directories, version-control data, the build output of the run's toolchain, and any
directory the builder names as `excluded` - the shared workspace). **Nothing here raises to the
agent**, and nothing here writes.

**Bounds.** A call returns at most `MAX_LINES` lines and `MAX_CHARS` characters, a line longer than
`MAX_LINE_CHARS` is cut, and a closing note names the `start_line` the rest begins at.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from strands import tool

#: The tool's name as the role sees it; the Guardrail keys its admission on this string.
SOURCE_READ_TOOL = "source_read"

#: The most lines one call returns, and the default of `max_lines`.
MAX_LINES = 400
#: The most characters one call returns, line numbers included (the closing note excluded).
MAX_CHARS = 40_000
#: The most characters of one line; the rest of a longer line is replaced by a count.
MAX_LINE_CHARS = 2_000

#: Path segments that are the run's furniture in any working copy, whatever its toolchain.
FURNITURE_SEGMENTS: tuple[str, ...] = (".aa", ".parity-scratch", ".git")

#: The directory whose children are the working copy's peer clones (`scratch/<repo>/`).
_SCRATCH = "scratch"
#: How many leading bytes decide whether a file is binary (one NUL byte among them).
_SNIFF_BYTES = 8192

#: The prompt section of a role that holds the tool: one sentence, placed beside the role file.
SOURCE_READ_SECTION = (
    "When `source_read` is among your tools, read the files a story will edit with it before you "
    'write that story\'s details - `source_read(path="<repository>/<file>")` returns one file of '
    "the run's working copy, line-numbered - so that what the story names in those files is what "
    "you read there."
)


class SourcePathError(ValueError):
    """A path that does not name a readable source file of the working copy; the message says why."""


def _inside(target: Path, base: Path) -> bool:
    return target == base or target.is_relative_to(base)


def resolve_source(
    root: Path,
    path: str,
    *,
    build_output_dirs: Iterable[str] = (),
    excluded: Iterable[Path] = (),
) -> Path:
    """The file `path` names inside `root`, resolved, or `SourcePathError`.

    `path` is relative to the working copy (`billing-service/src/A.java`, `scratch/orders/src/B.java`)
    or absolute inside it; a relative path that names nothing is tried under `scratch/`, so a clone is
    reached by its repository-first path. Refused: an empty path, a `..` component, a path that
    resolves outside `root`, a path with a furniture or build-output segment, a path inside an
    `excluded` directory, a missing file and a directory.
    """
    if not isinstance(path, str) or not path.strip():
        raise SourcePathError(
            "the path is empty; give a path inside the working copy such as "
            "billing-service/src/Invoice.java"
        )
    base = Path(root).resolve()
    given = Path(path.strip())
    if given.is_absolute():
        candidates = [given]
    else:
        if ".." in given.parts:
            raise SourcePathError(f"{path!r} contains '..'; paths stay inside the working copy")
        candidates = [base / given, base / _SCRATCH / given]
    target = next((c for c in candidates if c.exists()), candidates[0]).resolve()
    if not _inside(target, base):
        raise SourcePathError(
            f"{path!r} resolves outside the working copy; paths name a file inside it"
        )
    segments = set(target.relative_to(base).parts)
    furniture = segments & (set(FURNITURE_SEGMENTS) | set(build_output_dirs))
    if furniture or any(_inside(target, Path(directory).resolve()) for directory in excluded):
        raise SourcePathError(
            f"{path!r} is not source: it is build output or one of the run's own files"
        )
    if target.is_dir():
        raise SourcePathError(f"{path!r} is a directory; give the path of one file in it")
    if not target.is_file():
        raise SourcePathError(f"{path!r} does not exist in the working copy")
    return target


def _is_binary(target: Path) -> bool:
    with target.open("rb") as handle:
        return b"\x00" in handle.read(_SNIFF_BYTES)


def _cut_line(line: str) -> str:
    if len(line) <= MAX_LINE_CHARS:
        return line
    return f"{line[:MAX_LINE_CHARS]} [+{len(line) - MAX_LINE_CHARS} characters]"


def read_lines(target: Path, shown: str, start_line: int, max_lines: int) -> str:
    """Lines `start_line`.. of `target`, numbered, within the bounds, plus the closing note when
    lines remain. `shown` is the path the note names. A start outside the file is `error:` text."""
    if start_line < 1:
        return f"error: start_line is {start_line}; lines are counted from 1"
    wanted = max(1, min(int(max_lines), MAX_LINES))
    handed: list[str] = []
    chars = 0
    total = 0
    full = False
    with target.open(encoding="utf-8", errors="replace") as handle:
        for total, raw in enumerate(handle, start=1):
            if total < start_line or full:
                continue
            line = _cut_line(raw.rstrip("\r\n"))
            entry = f"{total:>6}\t{line}"
            if len(handed) >= wanted or (handed and chars + len(entry) + 1 > MAX_CHARS):
                full = True
                continue
            handed.append(entry)
            chars += len(entry) + 1
    if total == 0:
        return f"({shown} is empty)"
    if not handed:
        return f"error: {shown} has {total} line(s); start_line {start_line} is past its end"
    last = start_line + len(handed) - 1
    if last < total:
        handed.append(
            f"[{SOURCE_READ_TOOL}: lines {start_line}-{last} of {total} of `{shown}`; read on with "
            f"start_line={last + 1}]"
        )
    return "\n".join(handed)


def build_source_read_tool(
    root: Path,
    *,
    build_output_dirs: Sequence[str] = (),
    excluded: Sequence[Path] = (),
) -> Any:
    """The `source_read` tool over the working copy at `root`.

    `build_output_dirs` are the directory names of the run's toolchain that hold build output and
    `excluded` the directories that are the run's and not source (the shared workspace); a path
    through either is refused. The inner function is a Strands `@tool`; called directly it runs as a
    plain function. It never raises: every failure is a string starting with `error:`.
    """
    root = Path(root)
    output_dirs = tuple(build_output_dirs)
    excluded_dirs = tuple(Path(directory) for directory in excluded)

    @tool(name=SOURCE_READ_TOOL)
    def source_read(path: str, start_line: int = 1, max_lines: int = MAX_LINES) -> str:
        """Read one source file of the run's working copy and return its text, line-numbered.

        The working copy is the code this run changes: the start repository and the clones of the
        other repositories. `path` is relative to it - `<repository>/<path in the repository>`, for
        example `billing-service/src/main/java/Invoice.java` - and is the path the knowledge store
        reports for a file. Each line comes back as `<line number><tab><text>`. A call returns at most
        400 lines; when lines remain, a closing note names the `start_line` to read on from. Read-only:
        nothing is written. A path outside the working copy, a directory, a binary file, build output
        and the run's own files return text starting with `error:`.

        Args:
            path: The file to read, relative to the working copy.
            start_line: The first line to return, counted from 1 (default: 1).
            max_lines: How many lines to return, at most 400 (default: 400).
        """
        try:
            target = resolve_source(
                root, path, build_output_dirs=output_dirs, excluded=excluded_dirs
            )
            if _is_binary(target):
                return f"error: {path!r} is a binary file; source_read returns text files"
            shown = target.relative_to(root.resolve()).as_posix()
            return read_lines(target, shown, int(start_line), int(max_lines))
        except (SourcePathError, OSError, ValueError, TypeError) as exc:
            return f"error: {exc}"

    return source_read
