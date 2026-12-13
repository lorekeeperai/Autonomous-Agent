"""Exit criteria of the feature "Sessions build against the estate".

One observable fact per requirement, on in-memory objects and files under `tmp_path`: no network,
no model call, no container, no build. Each block is labelled with the requirement it checks, and
its assertion messages name it.
"""

from __future__ import annotations

from pathlib import Path

from autonomous_agent.contracts import UserStory
from autonomous_agent.grounding.guidance import steering_text
from autonomous_agent.roles.factory import load_prompt


def _flat(text: str) -> str:
    return " ".join(text.split())


def test_exit_criteria_sessions_build_against_the_estate(tmp_path: Path) -> None:
    # --- R-1: a session builds against the estate's own libraries --------------------------------
    from autonomous_agent import estate_libraries
    from tests.unit import test_aa1044_session_builds_against_the_estate as estate_fixtures

    estate = estate_fixtures._estate(tmp_path / "r1")
    installs, skipped = estate_libraries.plan(
        "billing-service", estate["billing-service"], estate, {"style.skip": "true"}
    )
    planned = [install.library for install in installs]
    assert "shared-lib" in planned, "R-1: a library that is a repository of the estate is installed"
    assert planned.index("base-lib") < planned.index(
        "shared-lib"
    ), "R-1: what a library needs is installed before it"
    assert "billing-service" not in planned and "orders" not in planned, "R-1: only what it needs"
    assert all(
        install.argv[0] == "mvn" and install.argv[-1] == "install" for install in installs
    ), "R-1: from source, by an install"
    assert skipped == [], "R-1: every library with readable source is planned"
    unread = {name: pom for name, pom in estate.items() if name != "shared-lib"}
    _, missing = estate_libraries.plan(
        "billing-service", estate["billing-service"], unread, names=list(estate)
    )
    assert [entry["library"] for entry in missing] == [
        "shared-lib"
    ], "R-1: a library whose source cannot be read is recorded"
    assert missing[0]["why"], "R-1: with the reason"
    record = {"repository": "billing-service", "installed": planned, "skipped": missing}
    (event,) = estate_libraries.events([record])
    assert (event["node"], event["phase"]) == ("build", "estate_libraries"), "R-1: the trace event"
    assert (event["repository"], event["installed"], event["skipped"]) == (
        "billing-service",
        planned,
        missing,
    ), "R-1: the event names the repository, what was installed and what was not"

    # --- R-2: an answered finding reads as answered ----------------------------------------------
    from autonomous_agent.nodes.design_checks import (
        ENTRY_POINT_GUARD_STATED,
        ENTRY_POINT_OPEN_TO_END_USER,
        GUARDS_LINE,
        design_check_findings,
        entry_point_findings,
        guarded_entry_points,
    )
    from tests.unit import test_aa1040_entry_point_asked_once as entry_point
    from tests.unit import test_design_gate as design_gate_fixtures

    fields = {"emits": [], "integration_points": [entry_point._point(caller="end user")]}
    open_story = entry_point._as_story(
        entry_point._open("S-1", description=entry_point.FIRST, **fields)
    )
    assert [finding.kind for finding in entry_point_findings(open_story)] == [
        ENTRY_POINT_OPEN_TO_END_USER
    ], "R-2: without a stated guard the entry point is open"
    guard = f"{GUARDS_LINE} `{entry_point.API}` - the caller must own the order, else `E_FORBIDDEN`"
    guarded = entry_point._as_story(
        entry_point._open("S-1", description=f"{entry_point.FIRST}\n{guard}", **fields)
    )
    assert isinstance(guarded, UserStory)
    assert entry_point_findings(guarded) == [], "R-2: a stated guard leaves the open list"
    assert guarded_entry_points(guarded) == [entry_point.API], "R-2: guarded (stated)"
    kinds = [f.kind for f in design_check_findings(design_gate_fixtures.design(guarded))]
    assert ENTRY_POINT_GUARD_STATED in kinds, "R-2: the guarded points are listed in one finding"
    assert ENTRY_POINT_OPEN_TO_END_USER not in kinds, "R-2: and not as open"

    # --- R-3: the prompts ------------------------------------------------------------------------
    business = _flat(load_prompt("business"))
    assert (
        "fill `producers` only when it is `not today`" in business
        and "Never restate a criterion as a producer." in business
    ), "R-3: producers only where they say something"
    design = _flat(load_prompt("architect_design"))
    assert (
        "the question states the fallback the design accepts if it does not exist" in design
    ), "R-3: an assumed identifier a contract depends on carries a fallback"
    assert f"starting `{GUARDS_LINE}`" in design, "R-3: a stated guard is written on its line"
    developer = _flat(load_prompt("developer"))
    assert (
        "first confirm each one you will call in the estate's source" in developer
    ), "R-3: the Developer confirms assumed identifiers in the estate's source"
    assert (
        "(`scratch/<repo>`), never from a compiled artifact" in developer
    ), "R-3: another repository is read from its source"
    assert "confirmed in the estate's source" in _flat(steering_text("developer")), "R-3: fallback"
