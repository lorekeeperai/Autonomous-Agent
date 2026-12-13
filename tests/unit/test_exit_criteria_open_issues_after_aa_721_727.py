"""End-to-end checks, one test, one block per criterion, each block a check of another test module.

A row whose module or check does not resolve fails. Synthetic names only.
"""

from __future__ import annotations

import asyncio
import importlib
import inspect
from pathlib import Path

CRITERIA = (
    # an exit-only cached baseline is recomputed for a row read from a report
    (
        "tests.harness.test_aa728_exit_only_baseline_recomputed",
        "test_exit_only_cached_baseline_is_recomputed_for_a_row_read_from_a_report",
    ),
    # an untouched baseline module is not blamed when the report names no module
    (
        "tests.unit.test_aa733_compiled_false_names_no_module",
        "test_an_untouched_baseline_module_is_not_blamed_when_the_report_names_no_module",
    ),
    # an unanswered research question is on the design
    (
        "tests.unit.test_aa736_unanswered_research_on_the_design",
        "test_an_unanswered_research_question_is_on_the_design",
    ),
    # two repositories do not share a build lock
    (
        "tests.unit.test_aa742_lock_keyed_per_repository",
        "test_two_repositories_do_not_share_a_build_lock",
    ),
    # a claim spelled from inside its repository matches that repository
    (
        "tests.unit.test_aa747_claim_placed_through_story_repository",
        "test_a_claim_spelled_from_inside_its_repository_matches_that_repository",
    ),
)


def test_exit_criteria_open_issues_after_aa_721_727(tmp_path: Path) -> None:
    for number, (module, name) in enumerate(CRITERIA):
        check = getattr(importlib.import_module(module), name)
        made = tmp_path / f"criterion-{number}"
        made.mkdir()
        result = check(made)
        if inspect.iscoroutine(result):
            asyncio.run(result)
