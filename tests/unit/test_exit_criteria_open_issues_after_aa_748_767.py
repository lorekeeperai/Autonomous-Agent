"""End-to-end checks, one test, one block per criterion, each block a check of another test module.

A row whose module or check does not resolve fails. Synthetic names only.
"""

from __future__ import annotations

import importlib
import inspect
from pathlib import Path

CRITERIA = (
    # a self-matching wait loop is refused softly
    (
        "tests.unit.test_aa769_self_matching_wait_loop",
        "test_the_refusal_is_soft_counted_and_recorded",
    ),
    # a story that only mentions the job is not the one flagged
    (
        "tests.unit.test_aa770_identity_check_reads_the_story_that_acts",
        "test_a_story_that_only_mentions_the_job_is_not_flagged",
    ),
    # an unexplained count gap is called unexplained
    (
        "tests.unit.test_aa773_unexplained_failed_count_gap",
        "test_an_unexplained_gap_gives_both_figures_and_says_it_is_unexplained",
    ),
    # an interpreter here-document alone takes no build lock
    (
        "tests.unit.test_aa777_heredoc_only_command_takes_no_lock",
        "test_an_interpreter_heredoc_alone_takes_no_key_on_either_toolchain",
    ),
    # a question dropped by the cap is unanswered
    (
        "tests.unit.test_aa779_cap_dropped_questions_are_unanswered",
        "test_the_questions_past_the_cap_are_unanswered_entries_saying_the_cap",
    ),
    # a failed network recomputation is asked again
    (
        "tests.harness.test_aa782_network_recompute_not_remembered",
        "test_a_recomputation_that_fails_on_the_network_is_asked_again_by_the_next_gate",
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


def test_exit_criteria_open_issues_after_aa_748_767(tmp_path: Path) -> None:
    for number, (module, name) in enumerate(CRITERIA):
        check = getattr(importlib.import_module(module), name)
        wants_dir = "tmp_path" in inspect.signature(check).parameters
        for turn, case in enumerate(_cases(check)):
            if wants_dir:
                made = tmp_path / f"criterion-{number}-{turn}"
                made.mkdir()
                case = {**case, "tmp_path": made}
            check(**case)
