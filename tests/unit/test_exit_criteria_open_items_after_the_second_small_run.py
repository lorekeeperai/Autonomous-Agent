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
    # the check records what the store says, no verdict moves
    (
        "tests.unit.test_aa924_a_reused_check_records_what_the_store_says_of_the_component",
        "test_a_check_records_what_the_store_says_of_the_component_and_no_verdict_moves",
    ),
    # a dismissed part is asked first within its group
    (
        "tests.unit.test_aa925_the_second_look_asks_dismissed_parts_first_and_matches_whole_names",
        "test_a_dismissed_part_is_asked_before_the_others_of_its_group",
    ),
    # on a members root the lookups agree with the host's layout
    (
        "tests.unit.test_aa926_a_contained_role_is_handed_the_hosts_surfaces_and_start_repository",
        "test_on_a_members_root_the_two_lookups_agree_only_with_the_hosts_layout",
    ),
    # the placement sentence comes before the repair rule
    (
        "tests.unit.test_aa927_tests_placed_beside_existing",
        "test_a_child_with_failing_classes_in_scope_reads_it_before_the_repair_rule",
    ),
    # a story's root build change still lists the root
    (
        "tests.unit.test_aa928_overlay_is_not_a_story_change",
        "test_a_story_that_changes_the_root_build_file_still_lists_the_root",
    ),
    # a module that does not compile is not counted among the tests
    (
        "tests.unit.test_aa929_status_counts_like_with_like",
        "test_a_module_that_does_not_compile_is_not_counted_among_the_tests",
    ),
    # the host records the index it wrote
    (
        "tests.unit.test_aa930_the_names_index_is_recorded_and_reused",
        "test_the_host_records_the_index_it_wrote",
    ),
    # each story carries its cost and they add up
    (
        "tests.harness.test_aa931_the_dump_carries_the_run_files",
        "test_each_story_carries_its_cost_and_tokens_and_they_add_up",
    ),
    # a file no pattern reads is said
    (
        "tests.harness.test_aa932_uncounted_test_files_verbs_and_unread_shapes",
        "test_a_file_no_pattern_reads_is_said_and_not_a_silent_zero",
    ),
    # a call in flight is counted
    (
        "tests.harness.test_aa933_harvest_per_role_model_in_flight_and_arm_container_label",
        "test_a_call_that_had_started_and_not_returned_is_counted_in_flight",
    ),
    # a failed suite run counts where its results were read
    (
        "tests.unit.test_aa934_selections_root_flag_workspace_suite_keys_and_results_per_directory",
        "test_a_failed_suite_run_counts_where_its_own_results_were_read",
    ),
    # the guard refuses another checkout's package
    (
        "tests.unit.test_aa935_checkout_guard_unit_helper_imports_and_container_test_image",
        "test_the_guard_refuses_a_package_of_another_checkout",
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


def test_exit_criteria_open_items_after_the_second_small_run(tmp_path: Path) -> None:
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
