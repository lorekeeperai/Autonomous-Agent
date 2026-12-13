"""End-to-end checks, one test, one block per criterion, each block a check of another test module.

A row whose module or check does not resolve fails. Synthetic names only.
"""

from __future__ import annotations

import importlib
import inspect
from pathlib import Path

CRITERIA = (
    # a network-failed baseline is recomputed
    (
        "tests.harness.test_aa750_network_failed_baseline_recomputed",
        "test_network_failed_baseline_is_recomputed_once_and_read",
    ),
    # a dispatch recorded only in the trace is in the Research section
    (
        "tests.unit.test_aa753_dispatch_read_from_the_trace",
        "test_the_research_section_lists_a_dispatch_recorded_only_in_the_trace",
    ),
    # a build inside a here-document piped into a shell is judged
    (
        "tests.unit.test_aa756_heredoc_piped_into_a_shell",
        "test_a_build_in_a_here_document_piped_into_a_shell_is_judged_and_locked",
    ),
    # two builds in subdirectories of one repository share a key
    (
        "tests.unit.test_aa761_repository_keyed_by_its_root",
        "test_two_builds_in_subdirectories_of_one_repository_share_a_key",
    ),
    # a pre-built refusal is read by the sweep
    (
        "tests.unit.test_aa762_nested_field_sweep_reads_built_messages",
        "test_a_pre_built_exception_is_read",
    ),
    # a wide fan-out record stays under the byte budget
    (
        "tests.unit.test_aa764_fan_out_line_capped_as_a_whole",
        "test_a_wide_fan_out_line_stays_under_the_budget_and_says_what_it_cut",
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


def test_exit_criteria_open_issues_after_aa_728_747(tmp_path: Path) -> None:
    for number, (module, name) in enumerate(CRITERIA):
        check = getattr(importlib.import_module(module), name)
        wants_dir = "tmp_path" in inspect.signature(check).parameters
        for turn, case in enumerate(_cases(check)):
            if wants_dir:
                made = tmp_path / f"criterion-{number}-{turn}"
                made.mkdir()
                case = {**case, "tmp_path": made}
            check(**case)
