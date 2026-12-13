"""Four editor answers that would each cost a turn.

The editor is the SDK's (`strands.vended_tools.file_editor`), so the product wraps it
(`autonomous_agent.roles.editor.make_editor`) and every case is driven through the real tool over a
real shell sandbox in a temporary directory:

- view range: a `view_range` whose end is past the end of the file is clamped, with a note; a start
  past the end keeps the SDK's error.
- create: `create` on an existing file names the two commands that do work.
- directory view: `view` on a directory the SDK's probe takes for a file (a link to a directory:
  `ls -p` marks none) answers with the directory's entries.
- several matches: `str_replace` with several matches of a multi-line `old_str` lists each match's
  starting line.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from strands.vended_tools.file_editor import make_file_editor

from autonomous_agent.roles import factory
from autonomous_agent.roles.editor import make_editor
from autonomous_agent.roles.sandbox import BuildLockedSandbox, LocalSandbox


def _call(tool: Any, **arguments: Any) -> str:
    """One call of the editor's function, as the SDK's decorator makes it (no agent: the sandbox is bound)."""
    answer = asyncio.run(tool(tool_context=None, **arguments))
    if isinstance(answer, dict):  # a rewritten answer is a result dictionary; its text
        return "".join(block["text"] for block in answer["content"])
    return str(answer)


@pytest.fixture
def editor(tmp_path: Path) -> Any:
    return make_editor(sandbox=LocalSandbox(str(tmp_path)), name="sandbox_file_editor")


def _numbered(tmp_path: Path, count: int) -> Path:
    target = tmp_path / "notes.txt"
    target.write_text("\n".join(f"line {n}" for n in range(1, count + 1)))
    return target


# --- view range ----------------------------------------------------------------------------------


def test_a_view_range_ending_past_the_file_is_clamped_with_a_note(
    editor: Any, tmp_path: Path
) -> None:
    target = _numbered(tmp_path, 83)

    answer = _call(editor, command="view", path=str(target), view_range=[40, 90])

    assert "    40  line 40\n" in answer and "    83  line 83\n" in answer
    assert "line 39" not in answer
    assert "`view_range` end 90 is past the end of the file (its last line is 83)" in answer
    assert "lines 40-83" in answer


def test_a_view_range_inside_the_file_carries_no_note(editor: Any, tmp_path: Path) -> None:
    target = _numbered(tmp_path, 83)

    answer = _call(editor, command="view", path=str(target), view_range=[40, 42])

    assert answer.rstrip().endswith("42  line 42") and "past the end" not in answer


def test_a_view_range_starting_past_the_file_keeps_the_error(editor: Any, tmp_path: Path) -> None:
    target = _numbered(tmp_path, 83)

    with pytest.raises(ValueError, match=r"Its first element `90` should be within"):
        _call(editor, command="view", path=str(target), view_range=[90, 120])


def test_a_reversed_view_range_keeps_the_error(editor: Any, tmp_path: Path) -> None:
    target = _numbered(tmp_path, 83)

    with pytest.raises(ValueError, match="should be larger or equal than its first"):
        _call(editor, command="view", path=str(target), view_range=[40, 20])


# --- create --------------------------------------------------------------------------------------


def test_create_on_an_existing_file_names_str_replace_and_view(editor: Any, tmp_path: Path) -> None:
    target = _numbered(tmp_path, 3)

    with pytest.raises(ValueError) as refused:
        _call(editor, command="create", path=str(target), file_text="other")

    message = str(refused.value)
    assert "File already exists" in message
    assert "`str_replace`" in message and "`view`" in message
    assert target.read_text() == "line 1\nline 2\nline 3", "the file is untouched"


def test_create_of_a_new_file_is_unchanged(editor: Any, tmp_path: Path) -> None:
    target = tmp_path / "new" / "a.txt"

    assert _call(editor, command="create", path=str(target), file_text="x\n") == (
        f"File created successfully at: {target}"
    )
    assert target.read_text() == "x\n"


# --- directory view ------------------------------------------------------------------------------


def test_the_sdk_reads_a_linked_directory_as_a_file(tmp_path: Path) -> None:
    """The cause, pinned against the SDK: its probe lists the parent with `ls -p`, which marks a
    directory and not a link to one, so the view goes on to read the directory as a file."""
    (tmp_path / "real").mkdir()
    (tmp_path / "linked").symlink_to(tmp_path / "real")
    plain = make_file_editor(sandbox=LocalSandbox(str(tmp_path)), name="sandbox_file_editor")

    with pytest.raises(OSError, match="Is a directory"):
        _call(plain, command="view", path=str(tmp_path / "linked"))


def test_view_on_a_linked_directory_answers_with_its_entries(editor: Any, tmp_path: Path) -> None:
    real = tmp_path / "real"
    (real / "sub").mkdir(parents=True)
    (real / "a.txt").write_text("a")
    (tmp_path / "linked").symlink_to(real)

    answer = _call(editor, command="view", path=str(tmp_path / "linked"))

    assert "is a directory" in answer and "base64" not in answer
    assert "a.txt" in answer.splitlines() and "sub/" in answer.splitlines()
    assert "sandbox_shell" not in answer and "shell" in answer, "the tool is named generically"


def test_view_on_a_plain_directory_is_the_sdks_listing(editor: Any, tmp_path: Path) -> None:
    (tmp_path / "real").mkdir()
    (tmp_path / "real" / "a.txt").write_text("a")

    answer = _call(editor, command="view", path=str(tmp_path / "real"))

    assert answer.startswith("Here's the files and directories up to 2 levels deep in")
    assert "a.txt" in answer


def test_view_on_a_missing_path_keeps_the_error(editor: Any, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="does not exist"):
        _call(editor, command="view", path=str(tmp_path / "absent.txt"))


# --- several matches -----------------------------------------------------------------------------

_BLOCK = "    if ready:\n        go()\n"


def test_the_sdk_lists_no_lines_for_a_multi_line_duplicate(tmp_path: Path) -> None:
    """The SDK's own behaviour: it looks for `old_str` inside single lines."""
    target = tmp_path / "flow.py"
    target.write_text(f"def a():\n{_BLOCK}\ndef b():\n{_BLOCK}")
    plain = make_file_editor(sandbox=LocalSandbox(str(tmp_path)), name="sandbox_file_editor")

    with pytest.raises(ValueError, match=r"in lines \[\]"):
        _call(plain, command="str_replace", path=str(target), old_str=_BLOCK, new_str="")


def test_a_multi_line_duplicate_lists_each_starting_line(editor: Any, tmp_path: Path) -> None:
    target = tmp_path / "flow.py"
    before = f"def a():\n{_BLOCK}\ndef b():\n{_BLOCK}"
    target.write_text(before)

    with pytest.raises(ValueError) as refused:
        _call(editor, command="str_replace", path=str(target), old_str=_BLOCK, new_str="")

    message = str(refused.value)
    assert "No replacement was performed" in message and "Multiple occurrences" in message
    assert "starting at lines [2, 6]" in message and "in lines []" not in message
    assert target.read_text() == before


def test_a_single_line_duplicate_lists_its_lines_too(editor: Any, tmp_path: Path) -> None:
    target = tmp_path / "flow.py"
    target.write_text("x = 1\ny = 2\nx = 1\n")

    with pytest.raises(ValueError, match=r"starting at lines \[1, 3\]"):
        _call(editor, command="str_replace", path=str(target), old_str="x = 1", new_str="x = 3")


def test_a_unique_str_replace_is_unchanged(editor: Any, tmp_path: Path) -> None:
    target = tmp_path / "flow.py"
    target.write_text("x = 1\ny = 2\n")

    answer = _call(
        editor, command="str_replace", path=str(target), old_str="y = 2", new_str="y = 3"
    )

    assert answer.startswith(f"The file {target} has been edited.")
    assert target.read_text() == "x = 1\ny = 3\n"


# --- the wrapper is the tool every role holds, with the SDK's own schema ---------------------------


def test_the_wrapper_keeps_the_sdks_name_and_schema() -> None:
    ours = make_editor(name="sandbox_file_editor", description="d")
    theirs = make_file_editor(name="sandbox_file_editor", description="d")

    assert ours.tool_name == theirs.tool_name == "sandbox_file_editor"
    assert ours.tool_spec == theirs.tool_spec


def test_every_product_editor_is_the_wrapper(tmp_path: Path) -> None:
    local = LocalSandbox(str(tmp_path))
    locked = BuildLockedSandbox(local, lock_path=tmp_path / ".lock", ledger=None, role="d")
    tools = [
        factory.WRITE_TOOL,
        *(t for t in local.get_tools() if t.tool_name == "sandbox_file_editor"),
        *(t for t in locked.get_tools() if t.tool_name == "sandbox_file_editor"),
    ]

    assert [t.tool_name for t in tools] == [
        "file_editor",
        "sandbox_file_editor",
        "sandbox_file_editor",
    ]
    assert all(getattr(t, "aa_editor", False) for t in tools)
