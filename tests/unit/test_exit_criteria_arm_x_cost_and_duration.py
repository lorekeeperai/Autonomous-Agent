"""End-to-end checks of arm X's cost and duration measures. One test, one block per criterion, each
block a check of another test module.

A block whose module is absent from the tree is skipped. Synthetic names only.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
from pathlib import Path

import pytest

CRITERIA = (
    # a build behind a time limit with a signal option is a build to the lock
    (
        "tests.unit.test_aa784_wrapped_builds_are_read",
        "test_a_build_behind_a_wrapping_word_with_an_option_value_is_a_build",
    ),
    # a build call of the integration pass over the limit is clamped
    (
        "tests.unit.test_aa788_integration_build_call_is_limited",
        "test_a_larger_request_is_clamped_and_the_result_says_so",
    ),
    # a small overage of a description is accepted without a re-ask
    (
        "tests.unit.test_aa790_detail_calls_fit_first_time",
        "test_an_overage_within_the_threshold_is_cut_and_recorded_without_a_refusal",
    ),
    # an oversize shared page is handed as its head
    (
        "tests.unit.test_aa791_shared_page_head",
        "test_oversize_page_is_handed_as_head_and_recorded",
    ),
    # the dump gives a profile per role and per stage
    (
        "tests.unit.test_aa793_dump_cost_profile",
        "test_a_recorded_trace_gives_the_profile_per_role_and_per_stage",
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


def test_exit_criteria_arm_x_cost_and_duration(tmp_path: Path) -> None:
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
