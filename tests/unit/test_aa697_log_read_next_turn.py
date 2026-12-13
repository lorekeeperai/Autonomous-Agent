"""A log is read in the turn after the command that writes it, and the integration pass has a notes
directory on every layout.

One turn's tool calls run at the same time, so a `view` issued in the same turn as the
`sandbox_shell` call that writes the file can answer before the file exists. The shell and the
editor are one sandbox's and both see the scratch directory where it is: the brief says to read the
log in the next turn, and the editor's answer for a `view` of a path that is not there names that
case.

The integration brief names `.aa/` or `/tmp` for the pass's own notes and logs, on a workspace
that is one repository as on one of several. `.aa/` is on the one diff exclusion list, in each of
its spellings.
"""

from __future__ import annotations

import asyncio
import shlex
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.activity import EDITOR_NOTE_KEY
from autonomous_agent.nodes import diff as product_diff
from autonomous_agent.roles.editor import MISSING_HINT, NOTE_MISSING, make_editor
from autonomous_agent.roles.factory import (
    READ_LOG_NEXT_TURN,
    _developer_build_steps,
    integration_brief,
)
from autonomous_agent.roles.sandbox import LocalSandbox
from autonomous_agent.toolchain import MAVEN, NODE

# --- the cause: a read issued beside the command that writes the file -----------------------------


def test_every_shell_brief_says_to_read_the_log_in_the_next_turn() -> None:
    for toolchain, multirepo in ((MAVEN, False), (MAVEN, True), (NODE, False)):
        steps = _developer_build_steps("S-7", True, toolchain, multirepo=multirepo)
        assert READ_LOG_NEXT_TURN in steps, (toolchain.name, multirepo)
        # The scratch directory is outside the workspace: the sandbox's shell and editor both see it.
        assert "`/tmp/S-7/`" in steps
    assert "next turn" in READ_LOG_NEXT_TURN and "at the same time" in READ_LOG_NEXT_TURN
    # No shell, no log to read.
    assert READ_LOG_NEXT_TURN not in _developer_build_steps("S-7", False, MAVEN)


def _log_written_under(scratch: Path) -> str:
    quoted = shlex.quote(str(scratch))
    return f"mkdir -p {quoted} && echo built > {quoted}/test.log"


def test_the_sandbox_editor_opens_a_scratch_file_the_shell_wrote(tmp_path: Path) -> None:
    """Both tools are one sandbox's: a file the shell wrote outside the working directory is there
    for the editor once the shell call has ended."""
    sandbox = LocalSandbox(str(tmp_path / "workspace"))
    (tmp_path / "workspace").mkdir()
    scratch = tmp_path / "scratch" / "S-7"
    editor = make_editor(sandbox=sandbox, name="sandbox_file_editor")

    async def run() -> str:
        result = await sandbox.execute(_log_written_under(scratch))
        assert result.exit_code == 0
        return str(await editor(tool_context=None, command="view", path=f"{scratch}/test.log"))

    assert "built" in asyncio.run(run())


def test_a_view_of_a_missing_path_names_the_same_turn_case(tmp_path: Path) -> None:
    editor = make_editor(sandbox=LocalSandbox(str(tmp_path)), name="sandbox_file_editor")
    missing = tmp_path / "S-7" / "test.log"

    with pytest.raises(ValueError, match="does not exist") as caught:
        asyncio.run(editor(tool_context=None, command="view", path=str(missing)))

    message = str(caught.value)
    assert "does not exist" in message  # the SDK's sentence stays
    assert message.endswith(MISSING_HINT)
    assert "next turn" in MISSING_HINT and "same turn" in MISSING_HINT
    assert getattr(caught.value, EDITOR_NOTE_KEY, None) == NOTE_MISSING


def test_other_commands_on_a_missing_path_keep_the_sdk_answer(tmp_path: Path) -> None:
    editor = make_editor(sandbox=LocalSandbox(str(tmp_path)), name="sandbox_file_editor")
    with pytest.raises(ValueError, match="does not exist") as caught:
        asyncio.run(
            editor(
                tool_context=None,
                command="str_replace",
                path=str(tmp_path / "absent.txt"),
                old_str="a",
                new_str="b",
            )
        )
    assert MISSING_HINT not in str(caught.value)


# --- the integration pass's notes directory --------------------------------------------------------


def test_the_integration_brief_names_a_notes_directory_on_every_layout() -> None:
    for toolchain in (MAVEN, NODE):
        mono = integration_brief(toolchain=toolchain)
        assert "Your own notes and logs go under `.aa/` or `/tmp`" in mono
        assert "never elsewhere in the workspace" in mono
        several: Any = integration_brief(toolchain=toolchain, multirepo=True)
        assert "Your own notes go under `.aa/` or `/tmp`" in several
        assert "notes and logs" not in several


def test_the_notes_directory_is_on_the_diff_exclusion_list() -> None:
    assert ".aa" in product_diff.DIFF_EXCLUSIONS["directories"]
    assert product_diff.is_run_furniture(".aa/build.log")
    assert product_diff.is_run_furniture("svc-alpha/.aa/notes.md")
    assert not product_diff.is_run_furniture("svc-alpha/src/main/java/com/x/Alpha.java")
