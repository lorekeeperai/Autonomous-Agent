"""End-to-end checks, one test, one block per criterion, each block a check of another test module.

A block whose module is absent from the tree is skipped. Synthetic names only.
"""

from __future__ import annotations

import importlib
import importlib.util

import pytest

CRITERIA = (
    # a build command inside a shell loop is scoped
    (
        "tests.unit.test_aa703_scope_reads_every_build_command",
        "test_a_build_command_inside_a_shell_loop_is_scoped",
    ),
    # a prose `api` on a `push` integration point is refused once
    (
        "tests.unit.test_aa704_push_api_identifiers",
        "test_a_prose_api_on_a_push_point_is_refused_once",
    ),
    # an ordered pair editing one file is not a finding
    (
        "tests.unit.test_aa705_claimed_paths_ordered",
        "test_an_ordered_pair_editing_one_file_is_not_a_finding",
    ),
)


def test_exit_criteria_open_issues_after_aa_686_702() -> None:
    present = [(m, n) for m, n in CRITERIA if importlib.util.find_spec(m) is not None]
    assert present, "no row of the feature is in this tree"
    for module, name in present:
        getattr(importlib.import_module(module), name)()
    if len(present) < len(CRITERIA):
        pytest.skip(
            f"{len(present)} of {len(CRITERIA)} rows merged here; the rest run after integration"
        )
