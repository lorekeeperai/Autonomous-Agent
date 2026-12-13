"""End-to-end checks, one test, one block per criterion: a re-ask refused over a `thinking` block is
repeated once and the event says so; every role's input carries the run's space ids; a touched module
outside the gate's test command is named `not_run`; `run-meta.json` carries the arm CLI verdict.
Synthetic names only.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.harness import test_aa665_touched_modules_not_run as not_run
from tests.harness import test_aa669_arm_cli_record_and_logs as arm_cli
from tests.unit import test_aa657_reask_at_the_provider as reask
from tests.unit import test_aa658_run_space_ids as run_spaces


def _dir(tmp_path: Path, name: str) -> Path:
    made = tmp_path / name
    made.mkdir()
    return made


async def test_exit_criteria_open_issues_after_aa_647_656(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # D1: a refused re-ask is repeated once, and the event records it.
    await reask.test_the_event_says_the_reask_was_repeated_and_what_was_dropped(
        _dir(tmp_path, "reask")
    )

    # Item 3 / D10: every role's input carries the same list of space ids.
    run_spaces.test_every_role_input_carries_the_same_list(_dir(tmp_path, "spaces"))

    # D5: a touched module the test command does not run is named, not run.
    not_run.test_a_touched_module_outside_the_test_command_is_named_not_run(
        _dir(tmp_path, "not-run"), monkeypatch
    )

    # Item 6 / D6: the arm CLI verdict is in the run's record.
    arm_cli.test_run_meta_carries_the_arm_cli(_dir(tmp_path, "arm-cli"))
