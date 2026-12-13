"""End-to-end checks, one test, one block per criterion, each block a check of another test module.

A row whose module or check does not resolve fails. Synthetic names only.
"""

from __future__ import annotations

import importlib
import inspect
from pathlib import Path

CRITERIA = (
    # the design stage's calls are attributed to phases
    (
        "tests.harness.test_aa856_design_profile",
        "test_the_design_calls_are_attributed_to_phases",
    ),
    # a term with no phrased outcome is not supported
    (
        "tests.unit.test_aa857_reused_without_a_phrased_outcome_is_asked",
        "test_a_term_with_no_phrased_outcome_is_not_supported",
    ),
    # a first-sketch decision no round named is asked
    (
        "tests.unit.test_aa858_a_decision_without_a_story_is_asked_whatever_it_cites",
        "test_a_first_sketch_decision_no_round_named_is_asked",
    ),
    # the ask says what answers a surface
    (
        "tests.unit.test_aa859_a_component_answers_only_its_own_surface",
        "test_the_asks_fixed_text_says_what_answers_a_surface",
    ),
    # a scope answer that drops a story is a finding
    (
        "tests.unit.test_aa860_a_scope_answer_that_drops_a_story_is_recorded",
        "test_the_finding_reads_every_shape_and_says_when_the_shape_was_asked_too",
    ),
    # a suite the gate could not run, reported green, is named
    (
        "tests.harness.test_aa861_suite_failed_to_run_is_named",
        "test_a_suite_that_failed_to_run_with_a_green_integration_report_yields_one_entry",
    ),
    # gate rows say which modules did not compile
    (
        "tests.harness.test_aa862_gate_says_modules_did_not_compile",
        "test_rows_alone_say_which_modules_did_not_compile",
    ),
    # a two-trial run dumps one block per arm and trial
    (
        "tests.harness.test_aa863_facts_dump_per_trial",
        "test_a_two_trial_run_yields_one_block_per_arm_and_trial",
    ),
    # a two-trial run renders one chart per arm and trial
    (
        "tests.harness.test_aa864_charts_and_skeleton_per_trial",
        "test_a_two_trial_run_renders_one_chart_per_arm_and_trial",
    ),
    # a compacted stream yields model and tool seconds
    (
        "tests.harness.test_aa865_size_walk_shares_and_compacted_profile",
        "test_a_compacted_stream_still_yields_model_and_tool_seconds",
    ),
    # the gate worker finishes in order
    (
        "tests.harness.test_aa866_deferred_gates",
        "test_the_gate_worker_finishes_in_order_and_names_what_is_pending",
    ),
    # a lone re-ask names a target under the cap and the names to keep
    (
        "tests.unit.test_aa867_a_lone_reask_is_small",
        "test_the_lone_prompt_states_the_cap_the_length_a_target_under_it_and_the_names",
    ),
    # a bare-nested model's rules reach the tool
    (
        "tests.unit.test_aa868_nested_model_rules_reach_the_tool",
        "test_every_bare_nested_models_rules_reach_the_tool_that_nests_it",
    ),
    # the whole-run Developer's fallback holds its three sections
    (
        "tests.unit.test_aa869_fallback_headings_and_whole_run_developer",
        "test_the_whole_run_developers_fallback_holds_its_files_three_sections",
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


def test_exit_criteria_open_items_after_recall_first(tmp_path: Path) -> None:
    for number, (module, name) in enumerate(CRITERIA):
        check = getattr(importlib.import_module(module), name)
        wants_dir = "tmp_path" in inspect.signature(check).parameters
        for turn, case in enumerate(_cases(check)):
            if wants_dir:
                made = tmp_path / f"criterion-{number}-{turn}"
                made.mkdir()
                case = {**case, "tmp_path": made}
            check(**case)
