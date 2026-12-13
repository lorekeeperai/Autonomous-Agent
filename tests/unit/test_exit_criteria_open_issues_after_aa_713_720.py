"""End-to-end checks, one test, one block per criterion, each block a check of another test module.

A block whose module is absent from the tree is skipped. Synthetic names only.
"""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path

import pytest

CRITERIA = (
    # a nested script that backgrounds its build is refused
    (
        "tests.unit.test_aa721_builds_the_rules_still_do_not_see",
        "test_a_nested_script_that_backgrounds_its_build_is_refused",
        False,
    ),
    # a validator message naming a nested field another way fails the sweep
    (
        "tests.unit.test_aa725_nested_field_refusals_open_through_the_helper",
        "test_a_validator_message_naming_a_nested_field_another_way_fails_the_sweep",
        False,
    ),
    # a partial story is recovered when its missing path arrives
    (
        "tests.unit.test_aa727_recovery_checks_recorded_paths",
        "test_a_partial_story_is_recovered_when_its_missing_path_arrives",
        True,
    ),
)


def test_exit_criteria_open_issues_after_aa_713_720(tmp_path: Path) -> None:
    present = [c for c in CRITERIA if importlib.util.find_spec(c[0]) is not None]
    assert present, "no row of the feature is in this tree"
    for number, (module, name, wants_dir) in enumerate(present):
        check = getattr(importlib.import_module(module), name)
        if wants_dir:
            made = tmp_path / f"criterion-{number}"
            made.mkdir()
            check(made)
        else:
            check()
    if len(present) < len(CRITERIA):
        pytest.skip(
            f"{len(present)} of {len(CRITERIA)} rows merged here; the rest run after integration"
        )
