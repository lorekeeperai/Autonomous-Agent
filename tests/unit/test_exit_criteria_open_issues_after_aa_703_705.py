"""End-to-end checks, one test, one block per criterion, each block a check of another test module.

A block whose module is absent from the tree is skipped. Synthetic names only.
"""

from __future__ import annotations

import importlib
import importlib.util

import pytest

CRITERIA = (
    # a second build of a compound command is judged on its own
    (
        "tests.unit.test_aa706_build_rules_judge_each_build",
        "test_a_second_build_of_a_compound_command_is_judged_on_its_own",
    ),
    # a nested-shell build is scoped
    (
        "tests.unit.test_aa707_nested_shell_builds_are_scoped",
        "test_a_nested_shell_build_is_scoped",
    ),
    # an entry accepted at the detail call is not set aside at the gate
    (
        "tests.unit.test_aa709_one_identifier_rule",
        "test_an_entry_accepted_at_the_detail_call_is_not_set_aside_at_the_gate",
    ),
    # an earlier patch that did not land leaves the claim unordered
    (
        "tests.unit.test_aa710_claim_order_reads_landing",
        "test_an_earlier_patch_that_did_not_land_leaves_the_claim_unordered",
    ),
)


def test_exit_criteria_open_issues_after_aa_703_705() -> None:
    present = [(m, n) for m, n in CRITERIA if importlib.util.find_spec(m) is not None]
    assert present, "no row of the feature is in this tree"
    for module, name in present:
        getattr(importlib.import_module(module), name)()
    if len(present) < len(CRITERIA):
        pytest.skip(
            f"{len(present)} of {len(CRITERIA)} rows merged here; the rest run after integration"
        )
