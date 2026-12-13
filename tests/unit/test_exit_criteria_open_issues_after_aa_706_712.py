"""End-to-end checks, one test, one block per criterion, each block a check of another test module.

A block whose module is absent from the tree is skipped. Synthetic names only.
"""

from __future__ import annotations

import importlib
import importlib.util

import pytest

CRITERIA = (
    # a quoted argument naming a build tool is not a build
    (
        "tests.unit.test_aa713_command_reader_honours_quotes",
        "test_a_quoted_argument_naming_a_build_tool_is_not_a_build",
    ),
    # a name with a bracketed sentence is not an identifier
    (
        "tests.unit.test_aa717_identifier_rule_closes_its_gaps",
        "test_a_name_with_a_bracketed_sentence_is_not_an_identifier",
    ),
    # a claim on a landed path stays ordered when another path of the story failed
    (
        "tests.unit.test_aa719_landing_fact_per_path",
        "test_a_claim_on_a_landed_path_stays_ordered_when_another_path_of_the_story_failed",
    ),
)


def test_exit_criteria_open_issues_after_aa_706_712() -> None:
    present = [(m, n) for m, n in CRITERIA if importlib.util.find_spec(m) is not None]
    assert present, "no row of the feature is in this tree"
    for module, name in present:
        getattr(importlib.import_module(module), name)()
    if len(present) < len(CRITERIA):
        pytest.skip(
            f"{len(present)} of {len(CRITERIA)} rows merged here; the rest run after integration"
        )
