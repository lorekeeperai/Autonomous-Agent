"""End-to-end checks, one test, one block per criterion, each block a check of another test module.

A block whose module is absent from the tree is skipped. Synthetic names only.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
from pathlib import Path

import pytest

CRITERIA = (
    # a not-needed reason names the ask's outcome and its carrier
    (
        "tests.unit.test_aa883_a_not_needed_reason_names_the_outcome_and_its_carrier",
        "test_a_reason_that_names_nothing_of_the_asks_outcome_leaves_the_surface_open",
    ),
    # a shared stem does not serve the outcome
    (
        "tests.unit.test_aa884_the_outcome_test_reads_one_word_and_an_unchecked_citation_is_reported",
        "test_a_name_that_only_shares_a_stem_does_not_serve_the_outcome",
    ),
    # a merge that drops a requirement stays dropped
    (
        "tests.unit.test_aa885_a_merge_that_drops_behaviour_stays_dropped",
        "test_a_merge_that_keeps_the_surface_and_drops_a_requirement_stays_dropped",
    ),
    # an open surface is asked once more and gets a story
    (
        "tests.unit.test_aa886_a_surface_left_without_a_story_is_asked_once_more",
        "test_an_open_surface_is_asked_once_more_and_gets_a_story",
    ),
    # the ask holds its bound itself
    (
        "tests.unit.test_aa887_scope_records_fit_and_carry_their_terms",
        "test_the_ask_holds_its_bound_itself",
    ),
    # the gate reads the role's lookup
    (
        "tests.unit.test_aa888_one_consumers_lookup_per_design",
        "test_the_gate_reads_the_roles_lookup_and_searches_nothing_again",
    ),
    # a contained role orders by the handed names
    (
        "tests.unit.test_aa889_the_second_look_orders_by_the_pages_in_a_container_too",
        "test_a_contained_role_orders_by_the_handed_names",
    ),
    # the second look's bound is the measured one
    (
        "tests.unit.test_aa890_the_second_looks_bound_and_order_are_measured",
        "test_the_bound_is_the_measured_one",
    ),
    # the second look's calls are a phase of their own
    (
        "tests.harness.test_aa891_the_second_look_is_on_the_records",
        "test_the_second_looks_calls_are_a_phase_of_their_own",
    ),
    # every answered scope round carries what it changed
    (
        "tests.unit.test_aa894_a_scope_round_records_what_its_answer_changed",
        "test_every_answered_scope_round_carries_what_it_changed",
    ),
    # the design profile carries the reads
    (
        "tests.harness.test_aa895_design_reads",
        "test_the_design_profile_carries_the_reads",
    ),
    # a service error is retried on the service budget
    (
        "tests.unit.test_aa897_a_model_service_error_is_retried_patiently",
        "test_a_service_error_is_retried_on_the_service_budget",
    ),
    # the stage is tried once more with its digests
    (
        "tests.unit.test_aa898_a_design_stage_is_tried_once_more",
        "test_the_stage_is_tried_once_more_with_the_digests_it_already_paid_for",
    ),
    # a hard-refused output tool leaves a refusal event
    (
        "tests.unit.test_aa899_refusal_events_answers_and_pool_warnings",
        "test_a_hard_refused_output_tool_leaves_a_refusal_event",
    ),
    # a service error after work is read from the stream
    (
        "tests.harness.test_aa900_no_change_is_not_gated",
        "test_a_service_error_after_work_is_read_from_the_stream",
    ),
    # a part named before the file is read
    (
        "tests.harness.test_aa902_every_repair_line_is_read_or_named",
        "test_a_part_named_before_the_file_is_read_as_its_annotation",
    ),
    # a suite that failed to load is named beside verbose lines
    (
        "tests.harness.test_aa903_gate_rows_say_what_they_read",
        "test_a_suite_that_failed_to_load_is_named_beside_verbose_lines",
    ),
    # the gate wait of a run
    (
        "tests.harness.test_aa904_gate_limits_ungated_parts_and_gate_wait",
        "test_the_gate_wait_of_a_run",
    ),
    # the preflight's duration bounds another session
    (
        "tests.unit.test_aa905_a_measured_duration_bounds_another_session",
        "test_a_first_run_in_another_session_is_bounded_by_the_preflights",
    ),
    # a script named like a test is no suite run
    (
        "tests.unit.test_aa906_a_script_is_read_from_its_package_file",
        "test_a_script_named_like_a_test_is_no_suite_run",
    ),
    # every story the cap held carries the reason
    (
        "tests.unit.test_aa907_a_story_the_cap_held_says_so",
        "test_every_story_the_cap_held_carries_the_reason",
    ),
)


def _present(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:
        return False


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


def test_exit_criteria_open_items_after_the_stopped_pair(tmp_path: Path) -> None:
    present = [c for c in CRITERIA if _present(c[0])]
    assert present, "no row of the feature is in this tree"
    for number, (module, name) in enumerate(present):
        check = getattr(importlib.import_module(module), name)
        wants_dir = "tmp_path" in inspect.signature(check).parameters
        for turn, case in enumerate(_cases(check)):
            if wants_dir:
                made = tmp_path / f"criterion-{number}-{turn}"
                made.mkdir()
                case = {**case, "tmp_path": made}
            check(**case)
    if len(present) < len(CRITERIA):
        pytest.skip(
            f"{len(present)} of {len(CRITERIA)} rows merged here; the rest run after integration"
        )
