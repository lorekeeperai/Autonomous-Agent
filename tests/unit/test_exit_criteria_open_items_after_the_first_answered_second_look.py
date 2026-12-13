"""End-to-end checks, one test, one block per criterion, each block a check of another test module.

A row whose module or check does not resolve fails. Synthetic names only.
"""

from __future__ import annotations

import importlib
import inspect
from pathlib import Path

CRITERIA = (
    # the index answers the rule as the workspace does
    (
        "tests.unit.test_aa909_a_contained_role_sets_aside_introduced_names",
        "test_the_index_answers_the_rule_as_the_workspace_does",
    ),
    # a component that names nothing the part consumes leaves it open
    (
        "tests.unit.test_aa910_a_component_answer_is_read_against_what_the_part_consumes",
        "test_a_component_that_names_nothing_the_part_consumes_leaves_the_part_open",
    ),
    # a full look is cut to the budget, reasons first
    (
        "tests.unit.test_aa911_the_second_looks_event_fits_its_budget",
        "test_a_full_look_is_cut_to_the_budget_reasons_first",
    ),
    # the follow-up's ask holds its maximum
    (
        "tests.unit.test_aa912_a_story_keeps_its_skeletons_surface_and_the_follow_up_is_ordered",
        "test_the_ask_holds_its_maximum_and_keeps_a_line_per_story",
    ),
    # the follow-up's calls are a phase of their own
    (
        "tests.harness.test_aa913_the_follow_up_is_on_the_records",
        "test_the_follow_ups_calls_are_a_phase_of_their_own",
    ),
    # the kept sketches are small, whole and relative
    (
        "tests.unit.test_aa914_the_sketches_of_a_scope_round_are_kept",
        "test_the_files_are_small_whole_and_relative_to_the_run_directory",
    ),
    # the second attempt authors only the missing batches
    (
        "tests.unit.test_aa915_a_retried_stage_starts_from_what_it_finished",
        "test_the_second_attempt_authors_only_the_missing_batches",
    ),
    # the host reads the class and not the words
    (
        "tests.unit.test_aa916_a_failure_reaches_the_host_with_its_class",
        "test_the_host_reads_the_class_and_not_the_words",
    ),
    # each role has its cold calls
    (
        "tests.harness.test_aa917_cold_calls",
        "test_each_role_has_its_calls_tokens_dollars_and_the_tool_waited_on",
    ),
    # tests under no row of the gate are counted
    (
        "tests.harness.test_aa919_tests_outside_the_gate_and_repair_line_shapes",
        "test_tests_added_under_no_row_of_the_gate_are_counted_by_directory",
    ),
    # the in-process gate records that no limit applies
    (
        "tests.harness.test_aa920_baseline_outcomes_single_trial_reading_and_in_process_limits",
        "test_the_in_process_gate_records_that_no_limit_applies",
    ),
    # a SIGTERM to the real harness loop closes the run out
    (
        "tests.harness.test_aa921_stop_against_the_real_loop_trace_harvest_and_module_list",
        "test_a_sigterm_to_the_real_harness_loop_closes_the_run_out",
    ),
    # the ledger value is read in both shapes
    (
        "tests.unit.test_aa922_a_completed_run_with_failures_is_a_measured_duration",
        "test_the_ledger_value_is_read_in_both_shapes",
    ),
    # two workspaces' scripts are two selections
    (
        "tests.unit.test_aa923_a_workspace_option_stays_in_the_selection",
        "test_two_workspaces_scripts_are_two_selections_and_no_workspace_reads_as_before",
    ),
)


def _cases(check: object) -> list[dict[str, object]]:
    """The argument sets of a parametrised check; one empty set for a plain one."""
    cases: list[dict[str, object]] = [{}]
    for mark in getattr(check, "pytestmark", []):
        if mark.name != "parametrize":
            continue
        names = mark.args[0]
        names = [n.strip() for n in names.split(",")] if isinstance(names, str) else list(names)
        grown = []
        for case in cases:
            for value in mark.args[1]:
                values = getattr(value, "values", value)
                values = (
                    values
                    if len(names) > 1
                    else (values[0] if hasattr(value, "values") else values,)
                )
                grown.append({**case, **dict(zip(names, values))})
        cases = grown
    return cases


def test_exit_criteria_open_items_after_the_first_answered_second_look(tmp_path: Path) -> None:
    for number, (module, name) in enumerate(CRITERIA):
        check = getattr(importlib.import_module(module), name)
        wants_dir = "tmp_path" in inspect.signature(check).parameters
        for turn, case in enumerate(_cases(check)):
            if wants_dir:
                made = tmp_path / f"criterion-{number}-{turn}"
                made.mkdir()
                case = {**case, "tmp_path": made}
            check(**case)
