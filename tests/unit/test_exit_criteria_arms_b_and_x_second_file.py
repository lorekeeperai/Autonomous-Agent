"""End-to-end checks of the cost and performance measures of arms B and X, second set. One test, one
block per criterion, each block a check of another test module.

A row whose module or check does not resolve fails. Synthetic names only.
"""

from __future__ import annotations

import importlib
import inspect
from pathlib import Path

CRITERIA = (
    # the schema a child is handed is a child's
    (
        "tests.unit.test_aa820_sketch_schema_bounded",
        "test_the_schema_a_child_is_handed_is_smaller_by_the_measured_parts",
    ),
    # a child's note names its own pre-fetched pages
    (
        "tests.unit.test_aa821_child_named_own_pages",
        "test_a_story_with_surfaces_gets_the_lines_of_its_own_pages",
    ),
    # a role holds no tool it never called and its settings event sizes its tools
    (
        "tests.unit.test_aa823_roles_hold_the_tools_they_use",
        "test_role_tools_withholds_by_name_and_prefix_and_keeps_the_rest",
    ),
    # a preflight with report files returns parsed cases
    (
        "tests.unit.test_aa824_preflight_baseline_parsed",
        "test_exit_criteria_a_preflight_with_report_files_returns_parsed_cases",
    ),
    # an identifier refusal is asked alone
    (
        "tests.unit.test_aa825_identifier_refusal_asked_alone",
        "test_the_lone_prompt_holds_the_refused_field_the_refusal_and_the_rule",
    ),
    # a loop over written values is keyed per iteration
    (
        "tests.unit.test_aa826_the_lock_reads_what_the_rules_read",
        "test_a_node_loop_over_written_directories_holds_one_key_per_iteration",
    ),
    # the single-tree brief names the loop that is read
    (
        "tests.unit.test_aa827_single_tree_brief_loop_and_status",
        "test_the_sentence_names_the_loop_that_is_read_and_the_variable_that_is_not",
    ),
    # a launch flag the CLI lacks is refused
    (
        "tests.harness.test_aa828_arm_cli_flags_preflight",
        "test_a_missing_flag_is_refused_by_name_with_both_remedies",
    ),
    # a hosted environment override reaches the harness
    (
        "tests.unit.test_aa829_invocation_env_overrides_reach_the_harness",
        "test_the_context_manager_sets_and_puts_back",
    ),
    # the cost brief asks for compiles of what changed
    (
        "tests.harness.test_aa831_arm_brief_compiles_what_it_touched",
        "test_the_brief_opens_with_the_three_sentences_in_row_order_and_stays_short",
    ),
    # the run records its sizes
    (
        "tests.harness.test_aa832_run_records_its_sizes",
        "test_a_tree_that_is_not_there_reads_zero_with_a_reason",
    ),
    # the dump gives the critical path
    (
        "tests.unit.test_aa833_dump_critical_path",
        "test_sessions_give_the_slack_and_the_preflight_is_marked_overlapped",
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


def test_exit_criteria_arms_b_and_x_second_file(tmp_path: Path) -> None:
    for number, (module, name) in enumerate(CRITERIA):
        check = getattr(importlib.import_module(module), name)
        wants_dir = "tmp_path" in inspect.signature(check).parameters
        for turn, case in enumerate(_cases(check)):
            if wants_dir:
                made = tmp_path / f"criterion-{number}-{turn}"
                made.mkdir()
                case = {**case, "tmp_path": made}
            check(**case)
