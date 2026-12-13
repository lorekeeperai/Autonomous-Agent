"""The product's file editor: the SDK's `file_editor`, with four answers that cost a turn made useful.

`strands.vended_tools.file_editor` is the editor every role holds - `file_editor` on the Developer's
agent, `sandbox_file_editor` vended by the product's sandboxes. Its name, schema, description and every
answer but four are kept: `make_editor` builds the SDK's tool and a second one with the same signature
and docstring (so the same tool spec) that calls it, and looks again only when a call fails - a call
that succeeds costs nothing extra.

- **C1** `view` with a `view_range` whose end is past the last line, which the SDK refuses whole. The end is
  clamped to the file's length and the answer says so; a start past the end keeps the SDK's error.
- **C2** `create` on an existing file: the refusal names the commands that work, `str_replace` and
  `view`.
- **C3** `view` on a directory the SDK's probe takes for a file - a link to a directory, which
  `ls -p` does not mark - where the SDK goes on to read it (`base64: read error: Is a directory`). The answer is the
  directory's entries.
- **C4** `str_replace` with several matches, where the SDK lists the lines *containing* `old_str`, so a
  multi-line `old_str` lists `[]`. Each match's starting line is listed.

- **C5** `view` on a path that is not there: the refusal names the common case - the `view` is
  issued in the same turn as the shell command that writes the file, one turn's tool calls run at
  the same time, and the read finishes first. The editor and the shell are one sandbox's: the same
  path opens one turn later.

**Countable.** Each rewritten answer names its kind under
`activity.EDITOR_NOTE_KEY` - `clamp`, `create_hint`, `linked_directory`, `duplicate_lines`,
`missing_hint` - on the tool result for C1 and C3 (a result dictionary whose text is the answer) and
on the raised error for C2, C4 and C5; the recorder copies it onto the `tool`/`result` trace event.
Every other answer is the SDK's own string.

**Coupling.** The cases are recognised by what the call was and what the sandbox then says about
the path, not by the SDK's wording, except C2, C4 and C5, which are told from the SDK's other
`ValueError`s by the words `EXISTS_MARK`, `MULTIPLE_MARK` and `MISSING_MARK`: an SDK that rewords
them leaves its own answers standing.
"""

from __future__ import annotations

import shlex
from typing import Any, Literal

from strands.sandbox.base import Sandbox
from strands.tools.decorator import DecoratedFunctionTool, tool
from strands.types.tools import ToolContext
from strands.vended_tools.file_editor import make_file_editor
from strands.vended_tools.file_editor.file_editor import DEFAULT_FILE_EDITOR_DESCRIPTION

from autonomous_agent.activity import EDITOR_NOTE_KEY

#: The SDK's words for a `create` on an existing path and for a `str_replace` with several matches.
EXISTS_MARK = "already exists"
MULTIPLE_MARK = "Multiple occurrences"
#: The SDK's words for a path that is not there (C5).
MISSING_MARK = "does not exist"
#: C5: what follows the SDK's refusal of a `view`.
MISSING_HINT = (
    "If a command of this same turn writes it, view it in your next turn: the tool calls of one "
    "turn run at the same time."
)
#: C2: what follows the SDK's refusal.
EXISTS_HINT = "Use `str_replace` to change it, or `view` to read it."
#: The kinds of a rewritten answer, as the trace counts them.
NOTE_CLAMP = "clamp"
NOTE_CREATE_HINT = "create_hint"
NOTE_LINKED_DIRECTORY = "linked_directory"
NOTE_DUPLICATE_LINES = "duplicate_lines"
NOTE_MISSING = "missing_hint"
#: The SDK expands a tab to this before it counts and replaces; C4 counts the same text.
_TAB = " " * 8


def line_count(content: str) -> int:
    """The number of lines the SDK's `view_range` check counts in `content` (a final newline adds one)."""
    return len(content.split("\n"))


def clamp_note(start: int, end: int, content: str) -> str:
    """C1's note: the asked end, the file's length as a reader counts it, and the lines shown."""
    last = line_count(content)
    lines = last - 1 if content.endswith("\n") and last > 1 else last
    return (
        f"Note: `view_range` end {end} is past the end of the file (its last line is {lines}); "
        f"shown: lines {start}-{max(start, lines)}.\n"
    )


def match_lines(content: str, old_str: str) -> list[int]:
    """The 1-indexed starting line of every non-overlapping match of `old_str` in `content` (C4),
    counted as the SDK counts them (tabs expanded)."""
    text, needle = content.replace("\t", _TAB), old_str.replace("\t", _TAB)
    lines: list[int] = []
    at = text.find(needle) if needle else -1
    while at != -1:
        lines.append(text.count("\n", 0, at) + 1)
        at = text.find(needle, at + len(needle))
    return lines


def _noted(text: str, note: str) -> dict[str, Any]:
    """A successful tool result whose text is `text`, carrying `note` beside its content."""
    return {"status": "success", "content": [{"text": text}], EDITOR_NOTE_KEY: note}


def _noted_error(message: str, note: str) -> ValueError:
    """The `ValueError` the SDK's decorator answers with, carrying `note` for the recorder."""
    error = ValueError(message)
    setattr(error, EDITOR_NOTE_KEY, note)
    return error


def _directory_test(path: str) -> str:
    """The shell test that succeeds when `path` is a directory; the path is quoted."""
    return f"[ -d {shlex.quote(path)} ]"


async def _is_directory(sandbox: Sandbox, path: str) -> bool:
    """Whether `path` is a directory where the sandbox runs (links followed); False when it cannot say."""
    try:
        return (await sandbox.execute(_directory_test(path))).exit_code == 0
    except Exception:  # noqa: BLE001 - a sandbox without a shell keeps the SDK's answer
        return False


async def _directory_answer(sandbox: Sandbox, path: str) -> str:
    """C3's answer: the directory's own entries, directories marked, and where to look further."""
    entries = sorted(
        f"{entry.name}/" if entry.is_dir else entry.name for entry in await sandbox.list_files(path)
    )
    return (
        f"{path} is a directory; its entries:\n"
        + "\n".join(entries)
        + "\nUse the shell for a deeper listing; `view` reads a file.\n"
    )


def make_editor(
    *,
    sandbox: Sandbox | None = None,
    name: str = "file_editor",
    description: str = DEFAULT_FILE_EDITOR_DESCRIPTION,
) -> DecoratedFunctionTool[..., Any]:
    """The SDK's file editor under `name`, with the answers of C1-C5 (module docstring).

    `sandbox` is bound as the SDK binds it; `None` reads the calling agent's sandbox at call time.
    """
    inner = make_file_editor(sandbox=sandbox, name=name, description=description)

    async def file_editor_tool(
        command: Literal["view", "create", "str_replace", "insert"],
        path: str,
        tool_context: ToolContext,
        file_text: str | None = None,
        view_range: list[int] | None = None,
        old_str: str | None = None,
        new_str: str | None = None,
        insert_line: int | None = None,
    ) -> str | dict[str, Any]:
        async def run(view: list[int] | None) -> str:
            return str(
                await inner(
                    command=command,
                    path=path,
                    tool_context=tool_context,
                    file_text=file_text,
                    view_range=view,
                    old_str=old_str,
                    new_str=new_str,
                    insert_line=insert_line,
                )
            )

        try:
            return await run(view_range)
        except ValueError as error:
            active = sandbox if sandbox is not None else tool_context.agent.sandbox
            if command == "create" and EXISTS_MARK in str(error):
                raise _noted_error(f"{error} {EXISTS_HINT}", NOTE_CREATE_HINT) from error
            if command == "view" and MISSING_MARK in str(error):
                raise _noted_error(f"{error} {MISSING_HINT}", NOTE_MISSING) from error
            if command == "view" and view_range and len(view_range) == 2:
                start, end = view_range
                content = await _read(active, path)
                if content is not None and 1 <= start <= line_count(content) < end:
                    shown = await run([start, -1]) + clamp_note(start, end, content)
                    return _noted(shown, NOTE_CLAMP)
            if command == "str_replace" and old_str and MULTIPLE_MARK in str(error):
                content = await _read(active, path)
                if content is not None and len(lines := match_lines(content, old_str)) > 1:
                    raise _noted_error(
                        f"No replacement was performed. {MULTIPLE_MARK} of old_str `{old_str}`, "
                        f"starting at lines {lines}. Please ensure it is unique",
                        NOTE_DUPLICATE_LINES,
                    ) from error
            raise
        except OSError:
            active = sandbox if sandbox is not None else tool_context.agent.sandbox
            if command == "view" and await _is_directory(active, path):
                return _noted(await _directory_answer(active, path), NOTE_LINKED_DIRECTORY)
            raise

    # The SDK's own docstring, so the tool spec (the parameter descriptions) is the SDK's to the letter.
    file_editor_tool.__doc__ = inner.__doc__
    made: DecoratedFunctionTool[..., Any] = tool(
        name=name, description=description, context="tool_context"
    )(file_editor_tool)
    made.aa_editor = True  # type: ignore[attr-defined]
    return made


async def _read(sandbox: Sandbox, path: str) -> str | None:
    """The file's text through the sandbox, or `None` when it cannot be read (the SDK's error stands)."""
    try:
        return await sandbox.read_text(path, encoding="utf-8")
    except Exception:  # noqa: BLE001 - only ever used to improve an error that is raised anyway
        return None
