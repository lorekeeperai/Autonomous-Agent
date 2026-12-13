"""Scope second look and records: one test, one block per criterion, each block running that
criterion's own check.

A row whose module or check does not resolve fails. Synthetic names only.
"""

from __future__ import annotations

import importlib
import inspect
from pathlib import Path

CRITERIA = (
    # what stays open and each not-needed answer of the second look is a finding
    (
        "tests.unit.test_aa871_a_finished_design_is_looked_at_once_more",
        "test_what_stays_open_and_each_not_needed_answer_is_a_finding",
    ),
    # a stated not-needed reason, only for a citation outside its surface
    (
        "tests.unit.test_aa872_a_stated_reason_answers_any_asked_surface",
        "test_what_counts_as_a_reason",
    ),
    # a surface past the ask's bound reads not asked
    (
        "tests.unit.test_aa873_a_surface_past_the_bound_is_not_asked",
        "test_a_surface_past_the_bound_reads_not_asked_in_the_findings",
    ),
    # merged and dropped stories are told apart
    (
        "tests.unit.test_aa874_the_sketch_before_each_scope_ask_is_recorded",
        "test_merged_and_dropped_are_told_apart_in_one_answer",
    ),
    # an existing suite a source change broke is named
    (
        "tests.harness.test_aa875_existing_suite_broken_by_a_source_change",
        "test_an_unpatched_suite_that_failed_to_run_over_a_patched_source_file_yields_one_entry",
    ),
    # the dump carries the suites that failed to run
    (
        "tests.harness.test_aa876_gate_says_suites_failed_to_run",
        "test_the_dump_carries_the_keys_or_says_why_not",
    ),
    # the baseline's module record changes no status
    (
        "tests.harness.test_aa877_baseline_keeps_modules",
        "test_the_record_changes_no_status_and_no_exit_code_and_the_dump_says_it",
    ),
    # a trial-two row is counted against its own patch
    (
        "tests.harness.test_aa878_records_name_their_trial",
        "test_a_trial_two_row_is_counted_against_its_own_patch",
    ),
    # every field of the guidance record is described
    (
        "tests.unit.test_aa879_a_record_a_role_fills_is_described",
        "test_every_field_of_the_guidance_record_is_described_in_every_tool_that_asks_for_it",
    ),
    # a package script is one selection whichever manager runs it
    (
        "tests.unit.test_aa880_a_selection_is_one_whatever_runs_it",
        "test_a_package_script_is_one_selection_whichever_manager_runs_it",
    ),
    # the second look's answer is one of the design role's output tools
    (
        "tests.unit.test_aa881_the_second_looks_answer_is_permitted",
        "test_the_answer_is_registered_among_the_design_roles_output_models",
    ),
    # not needed is offered only for a citation outside its surface
    (
        "tests.unit.test_aa882_not_needed_answers_only_a_citation_outside_its_surface",
        "test_the_ask_offers_not_needed_only_for_a_citation_outside_its_surface",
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


def test_exit_criteria_scope_second_look_and_records(tmp_path: Path) -> None:
    for number, (module, name) in enumerate(CRITERIA):
        check = getattr(importlib.import_module(module), name)
        wants_dir = "tmp_path" in inspect.signature(check).parameters
        for turn, case in enumerate(_cases(check)):
            if wants_dir:
                made = tmp_path / f"criterion-{number}-{turn}"
                made.mkdir()
                case = {**case, "tmp_path": made}
            check(**case)
