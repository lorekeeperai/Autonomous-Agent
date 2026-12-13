"""End-to-end checks, one test, one block per criterion: a design-gate lookup on a store of two corpora
carries only the run's space ids; a baseline's counts are on its gate activity event; an arm that ended
with an API error before its first turn is not gated. Synthetic names only.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.harness.run_stop import RUN_STOP
from tests.harness import test_aa647_baseline_record as baseline_record
from tests.harness import test_aa654_api_error_arm_skips_its_gate as api_error_arm
from tests.unit import test_aa651_lookup_space_ids as lookup_space_ids


def _dir(tmp_path: Path, name: str) -> Path:
    made = tmp_path / name
    made.mkdir()
    return made


def test_exit_criteria_open_issues_after_follow_ups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Item 4: the gate names only the run's spaces on every lookup.
    lookup_space_ids.test_the_gate_names_only_the_runs_spaces_on_every_lookup(
        _dir(tmp_path, "lookups")
    )

    # Item 5: a baseline's counts are on the gate's activity event.
    baseline_record.test_the_gate_activity_event_carries_the_baselines(_dir(tmp_path, "baselines"))

    # Item 11: an arm that ended with an API error before its first turn is not gated.
    # That check's module clears the run stop around each of its tests; here it is done by hand.
    RUN_STOP.clear()
    RUN_STOP.stop_on_arm_api_error = True
    try:
        api_error_arm.test_an_arm_that_ended_with_an_api_error_is_not_gated_and_stops_the_run_first(
            _dir(tmp_path, "api-error"), monkeypatch, capsys
        )
    finally:
        RUN_STOP.clear()
        RUN_STOP.stop_on_arm_api_error = True
