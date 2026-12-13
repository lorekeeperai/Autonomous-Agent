"""End-to-end checks of test gating, test ids, name search, shell exit codes and the arm CLI minimum.
One test, one block per criterion: a passing stdout summary with exit 1 is gated on its count; an
inserted test changes no id on ordinal ids; `kind:name (gloss)` is searched as `name`; a shell result's
exit code is on the trace event; an arm CLI below the minimum is refused. Synthetic names only.
"""

from __future__ import annotations

from pathlib import Path

from autonomous_agent.grounding.consumers import search_term
from tests.harness import test_aa632_summary_source as summary_source
from tests.harness import test_aa633_ordinal_free_ids as ordinal_ids
from tests.harness import test_aa646_arm_cli_preflight_and_api_error_stop as arm_cli
from tests.unit import test_aa642_exit_code_on_trace_event as exit_code


def _dir(tmp_path: Path, name: str) -> Path:
    made = tmp_path / name
    made.mkdir()
    return made


def test_exit_criteria_fable_5_2_pair_follow_ups(tmp_path: Path) -> None:
    # Item 1: a passing stdout summary with a non-zero exit is gated on its count.
    summary_source.test_a_passing_summary_with_exit_1_is_n_tests_from_the_summary(
        _dir(tmp_path, "summary")
    )

    # Item 4: one test inserted before 100 others changes no id.
    ordinal_ids.test_one_test_inserted_before_100_others_changes_no_id(_dir(tmp_path, "ordinal"))

    # Item 2: the kind and the gloss are not part of what is searched.
    assert search_term("event:payment.returned (emitted on completion)") == "payment.returned"
    assert search_term("POST /returns/{id}") == "POST /returns/{id}"

    # Item 3: the shell's exit code is on the trace event.
    exit_code.test_exit_zero_with_stderr_is_ok_and_carries_the_code(_dir(tmp_path, "exit"))

    # Item 16: an arm CLI below the minimum is refused.
    arm_cli.test_a_cli_below_the_minimum_is_refused_in_three_lines()
