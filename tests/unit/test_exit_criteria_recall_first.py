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
    # the design roles' output tools state the rules they stated
    (
        "tests.unit.test_aa847_design_roles_read_the_full_rules",
        "test_every_design_role_tool_states_the_rules_it_stated",
    ),
    # a research digest asks for every id
    (
        "tests.unit.test_aa848_researchers_list_every_id",
        "test_the_schema_asks_for_every_id_the_trace_returned_and_states_no_bound",
    ),
    # the Architect's fallback holds its three sections
    (
        "tests.unit.test_aa849_design_fallback_holds_three_sections",
        "test_the_architects_fallback_holds_the_three_sections_for_the_runs_toolchain",
    ),
    # no store tool is withheld from a design role
    (
        "tests.unit.test_aa850_design_roles_hold_every_store_tool",
        "test_no_store_tool_is_withheld_from_a_design_role",
    ),
    # a cut description carries the names it lost
    (
        "tests.unit.test_aa851_a_rewrite_keeps_its_identifiers",
        "test_the_lost_names_are_appended_as_one_line",
    ),
    # an open in-scope surface opens the status page
    (
        "tests.unit.test_aa852_decision_only_round_is_asked_once_more",
        "test_the_status_page_names_each_open_surface_in_its_first_lines",
    ),
    # a reused decision whose component says nothing of the outcome fails
    (
        "tests.unit.test_aa853_reused_decision_is_looked_up",
        "test_a_component_that_does_not_name_the_outcome_fails",
    ),
    # a contained Architect is handed the scope record
    (
        "tests.unit.test_aa854_unasked_open_surface_is_asked_once",
        "test_the_scope_record_travels_to_a_contained_role",
    ),
    # a repeated build or test run is ended well before its limit
    (
        "tests.unit.test_aa855_a_hung_call_ends_early",
        "test_a_repeat_is_ended_well_before_the_limit_asked_for",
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


def test_exit_criteria_recall_first(tmp_path: Path) -> None:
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
