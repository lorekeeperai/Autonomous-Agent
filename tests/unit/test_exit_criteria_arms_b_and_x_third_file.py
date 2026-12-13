"""End-to-end checks of the cost and performance measures of arms B and X, third set. One test, one
block per criterion, each block a check of another test module.

A row whose module or check does not resolve fails. Synthetic names only.
"""

from __future__ import annotations

import importlib
import inspect
from pathlib import Path

CRITERIA = (
    # a role's output tool carries no shared docstring and writes no private store
    (
        "tests.unit.test_aa834_output_tools",
        "test_no_output_tool_carries_a_shared_docstring_or_writes_a_private_store",
    ),
    # a child handed the guidance answer is told to make no lookup
    (
        "tests.unit.test_aa835_guidance_answer_handed_once",
        "test_the_designs_guidance_page_carries_the_answer_once",
    ),
    # a child's note orders no read of the delivery page
    (
        "tests.unit.test_aa836_child_note_and_fallbacks_name_the_run",
        "test_a_childs_note_orders_no_read_of_the_delivery_page",
    ),
    # a lone rewrite is checked for the first text's identifiers
    (
        "tests.unit.test_aa837_lone_rewrite_checked_for_identifiers",
        "test_an_identifier_is_lost_when_the_rewrite_no_longer_spells_it",
    ),
    # a module-like failure entry is a module
    (
        "tests.unit.test_aa838_preflight_baseline_holds_what_ran",
        "test_exit_criteria_a_module_like_entry_moves_to_the_modules_list",
    ),
    # more build forms take the lock and the briefs carry the status sentence
    (
        "tests.unit.test_aa839_more_build_forms_are_read",
        "test_every_integration_brief_carries_the_status_sentence_once_under_its_cap",
    ),
    # a deploy record with the CLI's flags needs no session
    (
        "tests.harness.test_aa840_arm_cli_flags_in_the_deploy_record",
        "test_a_deploy_record_with_the_flags_answers_the_check_with_no_session",
    ),
    # the cost brief asks a whole-tree build to continue
    (
        "tests.harness.test_aa841_arm_brief_whole_tree_build_continues",
        "test_the_brief_is_the_four_sentences_in_row_order_and_stays_short",
    ),
    # an in-process trace has a stamp per event and usage per call
    (
        "tests.unit.test_aa842_dump_reads_stamps_and_call_usage",
        "test_stamped_events_give_the_exact_critical_path_of_an_in_process_run",
    ),
    # the insights check survives a shifted citation
    (
        "tests.harness.test_aa843_insights_citations",
        "test_a_citation_shifted_by_an_inserted_paragraph_warns_and_passes",
    ),
    # the hook lists are parsed and the environment is put back
    (
        "tests.unit.test_aa844_test_isolation",
        "test_a_list_literal_inside_a_hook_constructor_does_not_end_the_hook_list",
    ),
    # a run has one record holding both path sets
    (
        "tests.unit.test_aa845_run_records_agree",
        "test_one_record_holds_both_path_sets",
    ),
    # the margin counts one arm copy per gate slot
    (
        "tests.harness.test_aa846_margin_per_gate_slot_and_forbidden_downloads",
        "test_a_gate_width_of_two_adds_one_more_arm_copy",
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


def test_exit_criteria_arms_b_and_x_third_file(tmp_path: Path) -> None:
    for number, (module, name) in enumerate(CRITERIA):
        check = getattr(importlib.import_module(module), name)
        wants_dir = "tmp_path" in inspect.signature(check).parameters
        for turn, case in enumerate(_cases(check)):
            if wants_dir:
                made = tmp_path / f"criterion-{number}-{turn}"
                made.mkdir()
                case = {**case, "tmp_path": made}
            check(**case)
