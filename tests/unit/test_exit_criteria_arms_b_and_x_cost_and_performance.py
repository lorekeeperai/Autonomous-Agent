"""End-to-end checks of the cost and performance measures of arms B and X. One test, one block per
criterion, each block a check of another test module.

A row whose module or check does not resolve fails. Synthetic names only.
"""

from __future__ import annotations

import importlib
import inspect
from pathlib import Path

CRITERIA = (
    # an agent stream yields a profile
    (
        "tests.unit.test_aa794_agent_arm_profile",
        "test_a_recorded_agent_stream_gives_the_profile",
    ),
    # a context bound reaches the launch
    (
        "tests.unit.test_aa795_agent_arm_context_bound",
        "test_the_contained_launch_carries_the_default_bound",
    ),
    # the arm text carries the cost sentences
    (
        "tests.harness.test_aa797_arm_brief_issues_together",
        "test_the_brief_opens_with_the_two_sentences_in_row_order_and_stays_short",
    ),
    # a child holds the tools children call
    (
        "tests.unit.test_aa800_child_first_request",
        "test_child_tools_keeps_what_it_is_not_told_to_withhold",
    ),
    # a child's first message holds its own failing tests
    (
        "tests.unit.test_aa801_child_baseline_scope",
        "test_a_child_with_entries_gets_them_and_the_path",
    ),
    # and one repository list
    (
        "tests.unit.test_aa802_repository_list_once",
        "test_a_line_carried_earlier_is_not_repeated",
    ),
    # the note names the story's own blast-radius rows
    (
        "tests.unit.test_aa803_note_names_own_blast_rows",
        "test_the_note_names_the_rows_the_story_repairs_and_the_path_for_the_rest",
    ),
    # a shell result shows its status
    (
        "tests.unit.test_aa804_shell_result_states_exit_status",
        "test_the_form_is_one_short_line_and_nothing_for_zero",
    ),
    # a finite loop over a process listing passes the wait rule
    (
        "tests.unit.test_aa809_finite_loop_over_a_process_listing",
        "test_a_finite_loop_over_a_process_listing_passes",
    ),
    # a literal loop is judged per iteration
    (
        "tests.unit.test_aa807_literal_loops_are_judged_per_iteration",
        "test_each_iteration_in_scope_passes",
    ),
    # a research digest's schema asks for every id and states no bound
    (
        "tests.unit.test_aa848_researchers_list_every_id",
        "test_the_schema_asks_for_every_id_the_trace_returned_and_states_no_bound",
    ),
    # a length refusal states the length
    (
        "tests.unit.test_aa812_length_refusal_carries_figures",
        "test_the_refusal_text_carries_the_length_the_cap_and_the_overage",
    ),
    # a length re-ask holds the story alone
    (
        "tests.unit.test_aa813_length_reask_alone",
        "test_the_lone_prompt_holds_the_story_its_cap_and_what_to_keep",
    ),
    # a launch under the free-space margin is refused
    (
        "tests.harness.test_aa816_launch_checks_its_disk",
        "test_free_space_under_the_margin_refuses_with_the_figures",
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


def run_criteria(criteria: tuple[tuple[str, str], ...], tmp_path: Path) -> None:
    """Every check of `criteria`, each parametrised one once per argument set."""
    for number, (module, name) in enumerate(criteria):
        check = getattr(importlib.import_module(module), name)
        wants_dir = "tmp_path" in inspect.signature(check).parameters
        for turn, case in enumerate(_cases(check)):
            if wants_dir:
                made = tmp_path / f"criterion-{number}-{turn}"
                made.mkdir()
                case = {**case, "tmp_path": made}
            check(**case)


def test_exit_criteria_arms_b_and_x_cost_and_performance(tmp_path: Path) -> None:
    run_criteria(CRITERIA, tmp_path)
