"""End-to-end checks, one test, one block per criterion: the default model and its price card, jest
Console blocks, a run collapsed into the exit pseudo-test, a zero-exit shell result with stderr, the
shell time of a tailed copy under a session-id container, a consumer hit outside the corpus, the `find`
and `threads` rules, an unknown tool name, a `view_range` past the end of the file. Synthetic names
only.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.guardrails.hooks import find_violation, threads_violation
from autonomous_agent.roles.editor import make_editor
from autonomous_agent.roles.sandbox import LocalSandbox
from tests.harness import test_aa600_jest_console_blocks as jest_console
from tests.harness import test_aa601_vanished_baseline_tests as vanished
from tests.unit import test_aa599_fable_5_2_default as fable
from tests.unit import test_aa605_shell_exit_code as shell_exit
from tests.unit import test_aa606_shell_time_session_ids as shell_time
from tests.unit import test_aa613_consumers_corpus as corpus
from tests.unit import test_aa623_unknown_tool_name as unknown_tool
from tests.unit import test_aa626_editor_messages as editor_messages


def _dir(tmp_path: Path, name: str) -> Path:
    made = tmp_path / name
    made.mkdir()
    return made


def test_exit_criteria_open_general_issues(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Item 0: every role and the arms default to Fable 5.2, priced by its own card.
    fable.test_every_role_resolves_to_fable_5_2_with_nothing_configured()
    fable.test_the_agent_arms_default_is_fable_5_2()
    fable.test_the_defaults_find_the_5_2_card_and_a_recorded_5_1_usage_keeps_its_own()

    # A1: a jest output with Console blocks reads 0 failures.
    jest_console.test_console_blocks_of_a_green_default_run_are_not_failures()

    # A2: a run collapsed into the exit pseudo-test over a passing baseline regresses.
    vanished.test_a_run_that_is_only_the_failing_pseudo_test_loses_every_passing_baseline_id(
        _dir(tmp_path, "gate"), monkeypatch
    )

    # A6: exit 0 with stderr is ok; a non-zero exit is not.
    shell_exit.test_exit_zero_with_stderr_is_ok()
    shell_exit.test_a_non_zero_exit_is_not_ok_even_without_stderr()

    # A7: a tailed copy under a session-id container is counted once.
    shell_time.test_a_tailed_copy_under_a_session_id_container_is_counted_once(
        _dir(tmp_path, "shell")
    )

    # A10: a consumer hit outside the corpus is dropped and counted.
    corpus.test_a_foreign_space_is_dropped_and_counted()

    # B7/B8: a whole-tree parallel build and a filesystem-wide find are refused.
    assert threads_violation("cd /workspace && mvn -o -fae test -T 2") is not None
    assert find_violation("find / -name x", storage_root="/mnt/store", workspace="/workspace")
    assert (
        find_violation("find . -name x", storage_root="/mnt/store", workspace="/workspace") is None
    )

    # B10: an unknown tool is answered with the tool list and spends no refusal.
    unknown_tool.test_an_unknown_tool_is_answered_with_the_tool_list_and_not_counted(
        _dir(tmp_path, "tool")
    )

    # C1: a `view_range` ending past the file is clamped with a note.
    editor_dir = _dir(tmp_path, "editor")
    editor_messages.test_a_view_range_ending_past_the_file_is_clamped_with_a_note(
        make_editor(sandbox=LocalSandbox(str(editor_dir)), name="sandbox_file_editor"), editor_dir
    )
