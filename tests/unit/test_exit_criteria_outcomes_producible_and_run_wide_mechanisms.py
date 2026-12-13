"""Exit criteria of the feature "Outcomes producible and run-wide mechanisms".

One observable fact per requirement, on in-memory objects and files under `tmp_path`: no network,
no model call, no container. Each block is labelled with the requirement it checks, and its
assertion messages name it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import ask_clauses, project_config
from autonomous_agent.config import CRITERIA_PER_CLAUSE_MAX_ENV
from autonomous_agent.contracts import Requirement
from autonomous_agent.guardrails.tool_breaker import PHASE_UNSHARED, RECORD_FILE
from autonomous_agent.harness import build_recipe, flow_facts, maven_repo_gate
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes import test_preflight
from autonomous_agent.nodes.design_checks import (
    ENTRY_POINT_WITHOUT_CALLER,
    OUTCOME_WITHOUT_PRODUCER,
    assumed_deviations,
    design_checks_event,
    entry_point_findings,
    outcome_without_producer,
)
from autonomous_agent.nodes.render import producers_line
from autonomous_agent.nodes.segments import (
    DESCRIPTION_BUDGET_CHARS,
    DESIGN_SEGMENT_RULE,
    DESIGN_SEGMENTS,
    ENTRY_POINT_REASK_PHASE,
    PRODUCER_REASK_PHASE,
    DesignSketch,
    author_in_segments,
)
from autonomous_agent.nodes.shared_pages import requirement_page
from autonomous_agent.nodes.terminal import (
    EVERY_OTHER_DONE,
    FULFILMENT_BY_CRITERION_HEADING,
    annotate_requirements_document,
    build_run_report,
    failed_tests_cell,
)
from autonomous_agent.nodes.test_preflight import (
    BASELINE_KEY,
    RESERVED_PROPERTIES,
    TEST_REPAIRS_KEY,
    BuildRecipe,
    PreflightReport,
    recipe_document,
    recipe_page,
    without_baseline,
)
from autonomous_agent.roles import factory
from autonomous_agent.roles.factory import load_prompt
from tests.unit import test_aa1035_the_ask_is_the_ask as the_ask
from tests.unit import test_aa1037_preflight_says_what_it_measured as preflight
from tests.unit import test_aa1038_one_withdrawn_tool_record_per_run as breaker
from tests.unit import test_aa1039_every_outcome_has_a_producer as producer
from tests.unit import test_aa1040_entry_point_asked_once as entry_point
from tests.unit import test_aa1041_run_end_records_read_plainly as run_end
from tests.unit import test_design_gate as design_gate_fixtures
from tests.unit.test_segments import StubAgent, _story_details
from tests.unit.test_task_gate import _ledger

PROPERTIES = {"checkstyle.skip": "true"}


def _flat(text: str) -> str:
    return " ".join(text.split())


def _phase(led: Any, phase: str) -> list[dict[str, Any]]:
    return [event for event in read_trace(led) if event.get("phase") == phase]


async def test_exit_criteria_outcomes_producible_and_run_wide_mechanisms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    default = project_config.default("criteria_per_clause_max")
    monkeypatch.setenv(CRITERIA_PER_CLAUSE_MAX_ENV, str(default))

    # --- R-1: the ask is the ask ------------------------------------------------------------------
    led = the_ask._run(tmp_path / "r1")
    counted = ask_clauses.clauses(ask_clauses.run_ask(led["run_dir"]))
    assert counted == ask_clauses.clauses(the_ask.ASK), "R-1: an appended setup is not the ask"
    assert len(counted) == 12, "R-1: the clauses of the operator's text"
    assert not ask_clauses.above(30 / len(counted), default), "R-1: a sound set is not re-asked"
    assert ask_clauses.above(48 / len(counted), default), "R-1: four per clause still is"

    # --- R-2: a recipe for one repository is the estate's default --------------------------------
    recipe_dir = tmp_path / "r2"
    recipe_dir.mkdir()
    (recipe_dir / build_recipe.RECIPE_FILE).write_text(
        json.dumps({"repositories": {".": {"command": "mvn -B test", "properties": PROPERTIES}}}),
        encoding="utf-8",
    )
    recipe = build_recipe.read(recipe_dir)
    assert (
        build_recipe.properties_of(recipe, "orders", "billing-service") == PROPERTIES
    ), "R-2: an unnamed repository builds with the start repository's properties"
    source = build_recipe.source_of(recipe, "orders", "billing-service")
    base, changed = tmp_path / "r2" / "orders-baseline", tmp_path / "r2" / "orders"
    base.mkdir()
    changed.mkdir()
    row = maven_repo_gate.gate_repository(
        "orders",
        base,
        changed,
        runtime="local",
        cache=tmp_path / "r2" / "m2",
        timeout_s=60,
        run=lambda *a: (1, "BUILD FAILURE"),
        properties=build_recipe.properties_of(recipe, "orders", "billing-service"),
        recipe_source=source,
    )
    assert row["recipe_source"] == "start repository", "R-2: the row says where they came from"

    # --- R-3: the preflight says what it measured ------------------------------------------------
    ledger = preflight._members_root(tmp_path / "r3")
    runner = test_preflight.TestPreflight(
        preflight._agent(PreflightReport(command="build test", tests_passed=4)),
        ledger,
        workspace=Path(ledger["workspace"]),
    )
    baseline = await runner._measure()
    assert baseline is not None and baseline.repositories == [preflight.START], "R-3: repositories"
    assert ledger[BASELINE_KEY]["repositories"] == [preflight.START], "R-3: recorded on the run"
    document, dropped = recipe_document(
        [
            BuildRecipe(
                repository=".",
                command="mvn -B -Dmaven.repo.local=/tmp/m2 -Dstyle.skip=true test",
                properties={"maven.repo.local": "/tmp/m2", "style.skip": "true"},
            )
        ]
    )
    published = document["repositories"]["."]
    assert published["properties"] == {"style.skip": "true"}, "R-3: reserved properties dropped"
    assert RESERVED_PROPERTIES == build_recipe.RESERVED, "R-3: the gate's own names"
    assert "the gate sets" in recipe_page(document, dropped), "R-3: the page names what was dropped"
    workspace = Path(ledger["workspace"])
    (workspace / "scratch" / preflight.LATER).mkdir(parents=True)
    entries, repositories = without_baseline([preflight.LATER_ONE], [preflight.START], workspace)
    assert entries == [preflight.LATER_ONE] and repositories == [
        preflight.LATER
    ], "R-3: a failure line led by a repository the baseline does not hold has no baseline"

    # --- R-4: one withdrawn-tool record per run ---------------------------------------------------
    root = tmp_path / "r4" / "shared"
    root.mkdir(parents=True)
    one = breaker._session(tmp_path / "r4", "role-architect-1", root)
    two = breaker._session(tmp_path / "r4", "child-S-1-1", root)
    first = breaker._breaker(one, "architect_design")
    second = breaker._breaker(two, "developer[S-1]")
    first._after_tool_call(breaker._after())
    second._after_tool_call(breaker._after())
    assert isinstance(breaker._refused(first), str), "R-4: a failure elsewhere withdraws the tool"
    page = json.loads((root / RECORD_FILE).read_text(encoding="utf-8"))
    assert page["withdrawn"][breaker.TOOL]["failures"] == 2, "R-4: one record in the shared root"
    alone = breaker._session(tmp_path / "r4", "child-S-2-1", tmp_path / "r4" / "absent")
    lonely = breaker._breaker(alone, "developer[S-2]")
    lonely._after_tool_call(breaker._after())
    assert len(_phase(alone, PHASE_UNSHARED)) == 1, "R-4: an unshared record says so once"

    # --- R-5: every outcome of the ask has a producer --------------------------------------------
    requirement = Requirement.model_validate(producer._requirement(producer.DECLINES))
    assert requirement.producers[0].system == "billing-stub", "R-5: recorded per requirement"
    assert f"## Producers\n\n- {producers_line(requirement.producers)}\n" in requirement_page(
        requirement
    ), "R-5: the requirement page lists its producers"
    briefs = producer._briefs(producer.DECLINES)
    sketch = producer._sketch(producer.sk("S-1", producer.ORDERS))
    agent = StubAgent([sketch, sketch, _story_details("S-1")])
    led, _ = _ledger(tmp_path / "r5")
    await author_in_segments(agent, DESIGN_SEGMENTS, "the brief", size=4, ledger=led, briefs=briefs)
    sketches = [call for call in agent.calls if call.output_model is DesignSketch]
    assert len(sketches) == 2, "R-5: an unwritten producer is asked about once"
    assert [(e["asked"], e["still_open"]) for e in _phase(led, PRODUCER_REASK_PHASE)] == [
        (1, 1)
    ], "R-5: one event with what was asked and what stays open"
    open_ones = outcome_without_producer([producer._story(writes_under=[producer.ORDERS])], briefs)
    assert [f.kind for f in open_ones] == [OUTCOME_WITHOUT_PRODUCER], "R-5: what stays open"
    facts = flow_facts._standing_findings([design_checks_event(open_ones)])
    assert facts["kinds"] == {OUTCOME_WITHOUT_PRODUCER: 1}, "R-5: the finding reaches the facts"

    # --- R-6: an entry point open to the end user is asked about once ----------------------------
    led, settings = _ledger(tmp_path / "r6")
    asked = entry_point._open(
        "S1", emits=[], integration_points=[entry_point._point(caller="end user")]
    )
    model = entry_point._script(
        ("DescriptionRewrite", {"description": entry_point.FIRST}), stories=[asked]
    )
    design = await author_in_segments(
        entry_point._agent(model, led),
        DESIGN_SEGMENTS,
        "brief",
        size=1,
        ledger=led,
        settings=settings,
    )
    assert not model.script and len(model.calls) == 3, "R-6: sketch, details, one lone question"
    (event,) = _phase(led, ENTRY_POINT_REASK_PHASE)
    assert (event["before"], event["after"]) == (1, 1), "R-6: the second answer is accepted"
    answered = design.stories[0].model_copy(update={"description": entry_point.ANSWERED})
    named = entry_point._as_story(entry_point._open(description=entry_point.ANSWERED))
    assert ENTRY_POINT_WITHOUT_CALLER not in [
        f.kind for f in entry_point_findings(named)
    ], "R-6: a `Callers:` line names the caller"
    assert answered.description.splitlines()[-1].startswith("Callers:"), "R-6: the line"

    # --- R-7: assumed identifiers match a deviation by leaf name ---------------------------------
    assuming = design_gate_fixtures.design(entry_point._assuming("OrderRepository.findOpen"))
    by_leaf = assumed_deviations(assuming, [entry_point._deviation("`findOpen` returns a page")])
    assert by_leaf == {"assumed": 1, "corrected": 1}, "R-7: the leaf name corrects it"
    inside = assumed_deviations(assuming, [entry_point._deviation("`findOpenOrders` exists")])
    assert inside["corrected"] == 0, "R-7: a leaf inside another word corrects nothing"

    # --- R-8: run-end records read plainly -------------------------------------------------------
    led = run_end._mixed(tmp_path / "r8")
    annotate_requirements_document(led)
    section = run_end._fulfilment(led)
    assert "| R1.1 — " not in section and "| R1.5 — " in section, "R-8: only what is not done"
    assert section.rstrip("\n").endswith(EVERY_OTHER_DONE), "R-8: the closing sentence"
    await build_run_report(led).invoke_async("{}", led)
    status = (Path(led["run_dir"]) / "status.md").read_text(encoding="utf-8")
    table = status.split(FULFILMENT_BY_CRITERION_HEADING, 1)[1]
    assert table.count("| R1.1 — ") == 1, "R-8: the status page keeps every criterion"
    predating = [run_end.SAME_A, run_end.SAME_B]
    cell = failed_tests_cell(
        run_end._data(predating),
        {TEST_REPAIRS_KEY: run_end._record(predating, no_baseline=predating)},
    )
    assert cell.startswith("5 (all predate this run:"), "R-8: failures that predate the run"
    assert "new" not in cell, "R-8: never called new"

    # --- R-9: the prompts ------------------------------------------------------------------------
    business = _flat(load_prompt("business"))
    assert "For each outcome the ask states, fill `producers`" in business, "R-9: producers"
    assert (
        f"the budget is {DESCRIPTION_BUDGET_CHARS:,} characters" in DESIGN_SEGMENT_RULE
    ), "R-9: the description budget is stated up front"
    research = _flat(factory._architect_research_section())
    assert (
        "a file the page already names is not researched again" in research
    ), "R-9: research does not repeat the Business page"
    developer = _flat(load_prompt("developer"))
    assert "Cite the criterion a task's test proves" in developer, "R-9: criterion citations"
