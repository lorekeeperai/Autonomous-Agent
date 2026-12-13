"""Exit criteria of the feature "Leaner verified pipeline documents".

One observable fact per requirement, each on the real code over in-memory objects under
`tmp_path`: the composed documents (story page, merged plan, run-end requirements and plan, the
design's findings), the research admission, the build recipe and the gate's reader, the tool
breaker's record, the settings and one phrase of each rewritten prompt. No network, no model call,
no container.

The tests after the exit criteria cover what the status page, the child's run section, the flow
facts and the shipped plan example say about the same behaviour.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from autonomous_agent import ask_clauses, project_config
from autonomous_agent.config import CRITERIA_PER_CLAUSE_MAX_ENV, Settings
from autonomous_agent.contracts import (
    Deviation,
    IntegrationPoint,
    RequirementSet,
    UserStory,
    Verification,
)
from autonomous_agent.grounding import research_dispatch
from autonomous_agent.grounding.blast_radius import blast_radius_counts
from autonomous_agent.grounding.guidance import example_text
from autonomous_agent.grounding.research import RESEARCH_KEY
from autonomous_agent.grounding.source_read import build_source_read_tool
from autonomous_agent.guardrails.tool_breaker import ToolBreaker, ToolBreakerRecord
from autonomous_agent.harness import build_recipe as gate_recipe
from autonomous_agent.harness.flow_facts import _standing_findings
from autonomous_agent.ledger import (
    RunLedger,
    append_trace,
    new_run,
    read_trace,
    shared_dir,
    write_artifact,
)
from autonomous_agent.nodes import design_checks
from autonomous_agent.nodes.design_backlog import BacklogRow, DesignBacklog, render_design_task
from autonomous_agent.nodes.design_checks import (
    ASSUMED_DEVIATIONS_KEY,
    ENTRY_POINT_OPEN_TO_END_USER,
    ENTRY_POINT_WITHOUT_CALLER,
    MULTI_WRITE_WITHOUT_FAILURE_CASE,
    assumed_deviations,
    assumed_identifiers_line,
    design_check_findings,
    design_checks_event,
)
from autonomous_agent.nodes.dev_pool import BUILT_NOTE, RETURNED_NOTE, DevPool, merge_task_plans
from autonomous_agent.nodes.reach_reask import ARCHITECT_NODE, REACH_NOT_NEEDED, REACH_REASK_PHASE
from autonomous_agent.nodes.reach_reask import findings as reach_findings
from autonomous_agent.nodes.render import TEST_MARK, render_tasks
from autonomous_agent.nodes.req_gate import architect_payload
from autonomous_agent.nodes.segments import (
    BUDGET_REASK_NODE,
    BUDGET_REASK_PHASE,
    DESCRIPTION_BUDGET_CHARS,
    DESIGN_SEGMENTS,
    StorySkeleton,
    author_in_segments,
    budget_reask_prompt,
)
from autonomous_agent.nodes.shared_pages import SHARED_PATHS
from autonomous_agent.nodes.story_merge import merge_module_chains
from autonomous_agent.nodes.terminal import (
    BUILD_FAILED_COMPILED,
    CITED_AS_A_WHOLE,
    NOT_DEMONSTRATED,
    STORIES_OWN_RUNS,
    annotate_requirements_document,
    build_headline,
    build_run_report,
    fulfilment_by_criterion,
    reissue_tasks,
)
from autonomous_agent.nodes.test_preflight import (
    BUILD_RECIPE_FILE,
    NO_BASELINE_KEY,
    Baseline,
    BuildRecipe,
    recipe_block,
    recipe_document,
    recipe_page,
)
from autonomous_agent.roles import factory
from autonomous_agent.roles.factory import load_prompt
from autonomous_agent.scope_basis import SCOPE_BASIS_STATE, ScopeBasisState
from autonomous_agent.toolchain import MAVEN, NODE
from tests.unit import test_aa1020_no_baseline_is_not_new as no_baseline
from tests.unit import test_aa1024_plan_verification_follows_the_pass as plan_pass
from tests.unit import test_design_gate as design_gate_fixtures
from tests.unit.test_aa867_a_lone_reask_is_small import MeasuringModel, _agent, _described, _one
from tests.unit.test_aa1014_business_digests_reach_the_architect import (
    _digest,
    _job,
    _record,
    _set,
)
from tests.unit.test_consumers import _story as plain_story
from tests.unit.test_dev_pool import slice_of
from tests.unit.test_dev_pool_node import Pool, _settings_retrying, design_of, node_input, story_of
from tests.unit.test_dev_pool_node import _ledger as pool_ledger
from tests.unit.test_segments import design_sketch
from tests.unit.test_task_gate import _ledger as gate_ledger
from tests.unit.test_task_gate import implementation, task

pytestmark = pytest.mark.unit

#: Two sentences and a done-when sentence of two parts: four clauses.
ASK = (
    "Let a customer move an order to another delivery day. The price difference is charged to the "
    "account. Done when: the order moves or nothing changes; one message states the new day."
)
#: The settings of the feature and their defaults.
SETTINGS = {
    "research_business_digests": True,
    "research_jobs_per_repository": 2,
    "design_source_read": False,
    "merge_module_chain_max": 3,
    "criteria_per_clause_max": 3.0,
    "description_budget_reask": True,
    "tool_failure_limit": 2,
    "build_recipe": True,
}


def _flat(text: str) -> str:
    return " ".join(text.split())


def _run(tmp_path: Path, name: str, **env: str) -> RunLedger:
    return new_run(
        Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path / name), **env}),
        "r1",
    )


def _section(text: str, heading: str) -> str:
    return text.split(heading, 1)[1].split("\n## ", 1)[0]


def _requirement_set(criteria: int) -> dict[str, Any]:
    return {
        "status": "validated",
        "requirements": [
            {
                "id": "R1",
                "statement": "A customer moves an order to another delivery day.",
                "input": "the order and the day",
                "logic": "move, then charge",
                "measurable_output": "one message",
                "acceptance_criteria": [f"the order moves, case {n}" for n in range(criteria)],
                "existing_surfaces": ["orders@main::route:POST:/api/v1/orders/move"],
            }
        ],
        "markdown": "# Requirements",
        "guidance": {
            "sources": ["wiki@main::Product Standards"],
            "fallback_used": False,
            "queries": ["requirement template"],
            "summary": "input / logic / measurable output",
        },
    }


def _built(story: str, tests_run: int, module: str) -> Any:
    plan = slice_of(
        story,
        task("1", stories=[story], reqs=["R-1"], done=True),
        impl=implementation(
            files_added=[f"{module}/src/{story}.py", f"{module}/tests/test_{story}.py"],
            tests_added=[f"{module}/tests/test_{story}.py"],
        ),
    )
    record = Verification(built=True, tests_run=tests_run, module_scope=[module])
    return plan.model_copy(update={"verification": record})


def _point(service: str, api: str, **fields: Any) -> IntegrationPoint:
    return IntegrationPoint(
        service=service, api=api, direction="push", evidence=f"{service}@main::svc.f", **fields
    )


def _checked_story(**fields: Any) -> UserStory:
    base: dict[str, Any] = {
        "id": "S-1",
        "requirement_ids": ["R-1"],
        "title": "S-1",
        "description": "Adds a read of the order list.",
        "integration_points": [],
        "test_plan": ["the list is returned"],
        "measurable_done": "the test passes",
    }
    return UserStory(**(base | fields))


def _kinds(story: UserStory) -> list[str]:
    return [f.kind for f in design_check_findings(design_gate_fixtures.design(story))]


async def test_exit_criteria_leaner_verified_pipeline_documents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(CRITERIA_PER_CLAUSE_MAX_ENV, "3.0")

    # --- R-CFG: every new behaviour has a setting, read through `Settings` -----------------------
    settings = Settings(lorekeeper_python=Path("/x"))
    for key, default in SETTINGS.items():
        assert getattr(settings, key) == default, f"R-CFG: Settings.{key}"
        assert project_config.default(key) == default, f"R-CFG: the project file's {key}"

    # --- R-A1: the Business prompt ties a criterion to a clause of the ask -----------------------
    business = _flat(load_prompt("business"))
    assert "A criterion restates one clause of the ask." in business, "R-A1"
    assert "never states a number the ask does not state" in business, "R-A1: no invented number"

    # --- R-A2: the Architect prompt is a boundary contract with read-or-assumed identifiers ------
    architect = _flat(load_prompt("architect_design"))
    assert "boundary contract" in architect, "R-A2"
    assert "An existing identifier is read or assumed." in architect, "R-A2"

    # --- R-A3: the Developer prompt reports by exception -----------------------------------------
    developer = _flat(load_prompt("developer"))
    assert (
        "A failing test your change did not cause is listed and left alone, unless your story's "
        "done condition runs its class" in developer
    ), "R-A3"

    # --- R-B1: the story page says each thing once -----------------------------------------------
    page_story = plain_story("S-1").model_copy(
        update={
            "measurable_done": "the limit test passes",
            "test_plan": ["unit: the list is capped", "contract: the cap is in the reply"],
        }
    )
    backlog = DesignBacklog(rows=[BacklogRow(id="S-1", title=page_story.title, depends_on=[])])
    page = render_design_task(backlog, page_story, [])
    assert "## Tests" not in page and "## Acceptance" not in page, "R-B1: no repeating section"
    assert page.count("the limit test passes") == 1, "R-B1: the done condition once"
    assert page.count("unit: the list is capped") == 1, "R-B1: the test plan once"

    # --- R-B2: the plan says each thing once and follows the integration pass --------------------
    merged = merge_task_plans(
        {
            "S1": _built("S1", 25, "billing-service"),
            "S2": _built("S2", 98, "billing-service"),
            "S3": _built("S3", 12, "orders"),
        },
        ["S1", "S2", "S3"],
    )
    assert merged.plan.verification.tests_run == 110, "R-B2a: never a sum of overlapping runs"
    plan_text = render_tasks(merged.plan, story_verification=merged.verification)
    assert "**Tests run:** 110 across 2 repositories" in plan_text, "R-B2a: a header per repository"
    files = _section(plan_text, "## Implementation")
    assert "Tests added" not in files, "R-B2a: no second list of the test files"
    listed = [line for line in files.splitlines() if "tests/test_S1.py" in line]
    assert listed == [f"- billing-service/tests/test_S1.py {TEST_MARK}"], "R-B2a: files once"
    red = {
        "build_ok": False,
        "compiled": True,
        "tests_passed": 108,
        "tests_failed": 0,
        "failures": [],
        "by_repository": {"orders": {"build_ok": False, "tests_passed": 0, "tests_failed": 0}},
    }
    reissued = reissue_tasks(plan_text, red, BUILD_FAILED_COMPILED) or ""
    header = _section(reissued, "## Verification\n").split(STORIES_OWN_RUNS, 1)[0]
    assert BUILD_FAILED_COMPILED in header, "R-B2b: the header is the integration pass"
    assert (
        "**Failed:** 0" not in header and "**Still failing:** none" not in header
    ), "R-B2b: a non-zero build never reads failed 0"
    assert "| S2 | ✓ | 98 |" in reissued.split(STORIES_OWN_RUNS, 1)[1], "R-B2b: stories' own runs"

    # --- R-B3: a story description over its budget is asked for once -----------------------------
    wordy = _described(DESCRIPTION_BUDGET_CHARS + 600)
    contract = "`settle(order)` settles an order once; a repeat raises `E_DUPLICATE`."
    led, gate_settings = gate_ledger(tmp_path / "budget")
    model = MeasuringModel(
        [
            ("DesignSketch", design_sketch("S1").model_dump()),
            ("StoryDetails", {"stories": [_one("S1", description=wordy)]}),
            ("DescriptionRewrite", {"description": contract}),
        ]
    )
    authored = await author_in_segments(
        _agent(model, led), DESIGN_SEGMENTS, "brief", size=2, ledger=led, settings=gate_settings
    )
    asks = [
        e
        for e in read_trace(led)
        if (e.get("node"), e.get("phase")) == (BUDGET_REASK_NODE, BUDGET_REASK_PHASE)
    ]
    assert len(asks) == 1 and len(model.calls) == 3, "R-B3: one lone ask"
    assert authored.stories[0].description == contract, "R-B3: the second answer is the story's"
    assert f"the budget is {DESCRIPTION_BUDGET_CHARS:,} characters" in budget_reask_prompt(
        "S1", "Settle an order", wordy
    ), "R-B3: the ask states the budget"

    # --- R-B4: a dependency chain inside one module is one story ---------------------------------
    def skeleton(ident: str, *after: str, tree: str = "billing-service/src/") -> StorySkeleton:
        return StorySkeleton(
            id=ident,
            title=f"story {ident}",
            requirement_ids=["R1"],
            depends_on=list(after),
            writes_under=[tree],
            intent=f"build {ident}",
            priority="P1",
        )

    chain = merge_module_chains(
        [skeleton("S-1"), skeleton("S-2", "S-1"), skeleton("S-3", "S-2")],
        settings.merge_module_chain_max,
    )
    assert [s.id for s in chain.skeletons] == ["S-1"], "R-B4: the chain is one story"
    apart = merge_module_chains(
        [skeleton("S-1"), skeleton("S-2", "S-1", tree="orders/src/")],
        settings.merge_module_chain_max,
    )
    assert len(apart.skeletons) == 2, "R-B4: two trees are never merged"

    # --- R-B5: criteria per clause of the ask, and one ask above the threshold -------------------
    over = _requirement_set(16)
    assert ask_clauses.ratio(RequirementSet.model_validate(over), ASK) == 16 / 4, "R-B5: the ratio"
    state = ScopeBasisState(ask=ASK)
    token = SCOPE_BASIS_STATE.set(state)
    try:
        with pytest.raises(ValidationError):
            RequirementSet.model_validate(over)
        second = RequirementSet.model_validate(over)
    finally:
        SCOPE_BASIS_STATE.reset(token)
    assert second.ask_ratio_reasked is True, "R-B5: the second answer is accepted"
    assert ask_clauses.state_of(state).rejections == 1, "R-B5: asked once"

    # --- R-B6: fulfilment by criterion ------------------------------------------------------------
    led = _run(tmp_path, "fulfilment", AA_IMPLEMENT_CODE="1")
    led["requirements"] = [
        {
            "id": "R1",
            "statement": "Requirement R1",
            "acceptance_criteria": [
                "WHEN an order is submitted, THE Service SHALL store it.",
                "WHEN an order is submitted, THE Service SHALL answer within 200 ms.",
            ],
        }
    ]
    append_trace(
        led,
        {"node": "req_gate", "phase": "exit", "status": "validated", "requirement_ids": ["R1"]},
    )
    append_trace(led, {"node": "design_gate", "phase": "exit", "stories": {}})
    append_trace(
        led,
        {
            "node": "task_gate",
            "phase": "exit",
            "tasks": [
                {
                    "id": "T1",
                    "title": "Build the order flow",
                    "requirement_ids": ["R1.1", "R1.2"],
                    "story_ids": [],
                    "done": True,
                    "optional": False,
                }
            ],
            "implemented": True,
            "implementation": None,
            "unverified": {},
            "deviations": [],
        },
    )
    write_artifact(
        led,
        "requirements.md",
        "# Requirements Document\n\n### Requirement R1: Orders\n\n"
        "#### Acceptance Criteria\n\n1. x\n",
    )
    assert annotate_requirements_document(led) == ["R1"], "R-B6"
    document = (Path(led["run_dir"]) / "requirements.md").read_text(encoding="utf-8")
    table = fulfilment_by_criterion(led)
    assert "| R1.1 — " in table and "| R1.2 — " in table, "R-B6: one row per criterion"
    assert "| R1.1 — " not in document and "| R1.2 — " in document, "R-B6: the open ones"
    assert (
        f"| T1 (done) | {NOT_DEMONSTRATED} |" in document
    ), "R-B6: a numeric criterion with no measuring test"
    assert (NOT_DEMONSTRATED, CITED_AS_A_WHOLE) == ("not demonstrated", "cited as a whole")

    # --- R-B7: records say what happened ----------------------------------------------------------
    led = pool_ledger(tmp_path / "pool")
    pool = DevPool(
        Pool(plans={"S1": _built("S1", 5, "billing-service")}),
        led,
        settings=_settings_retrying(0, implement_code=True),
    )
    await pool.invoke_async(node_input(design_of(story_of("S1"))))
    log = (Path(led["run_dir"]) / "design_tasks" / "S1.md").read_text(encoding="utf-8")
    assert (
        f"— done — {BUILT_NOTE}" in log and RETURNED_NOTE not in log
    ), "R-B7a: a child that built is not logged as having returned a plan"
    blast = {"changed": ["a", "b"], "traced": ["a", "b", "c"], "impacts": [{"component": "d"}]}
    assert blast_radius_counts(blast) == {
        "changed": 2,
        "traced": 3,
        "impacts": 1,
    }, "R-B7b: the flow document counts what the design lists"

    # --- R-C1: research is done once ---------------------------------------------------------------
    led = _run(tmp_path, "research")
    led[RESEARCH_KEY] = [_record("business", [_job(1, _digest())])]
    architect_payload(_set(), led, business_digests=True)
    digests = (shared_dir(led) / SHARED_PATHS.business_research).read_text(encoding="utf-8")
    assert SHARED_PATHS.business_research == "research/business.md", "R-C1a: the page"
    assert "Where is the invoice address set?" in digests, "R-C1a: the digests reach the Architect"
    source = "billing-service/src/main/java/billing/InvoiceService.java"
    same_file = research_dispatch.ResearchBudget(8, 1, lambda: None).admit(
        [f"What does {source} define?", f"Who calls the methods of `{source}:42`?"]
    )
    assert same_file.kept == (0,) and same_file.dropped == 1, "R-C1b: one researcher per file"
    capped = research_dispatch.ResearchBudget(
        8, 1, lambda: None, jobs_per_repository=settings.research_jobs_per_repository
    ).admit([f"What reaches component {n} in orders@main?" for n in range(6)])
    assert capped.admitted == 4, "R-C1b: the cap follows the repositories the questions name"

    # --- R-C2: the design role can read the working copy, off by default -------------------------
    working_copy = tmp_path / "workspace"
    (working_copy / "billing-service").mkdir(parents=True)
    (working_copy / "billing-service" / "Invoice.java").write_text(
        "class Invoice {}\n", encoding="utf-8"
    )
    read = build_source_read_tool(working_copy)
    assert (
        read(path="billing-service/Invoice.java").split("\t")[1].strip() == "class Invoice {}"
    ), "R-C2: one file, line-numbered"
    assert settings.design_source_read is False, "R-C2: off by default"

    # --- R-D1: one build recipe ---------------------------------------------------------------------
    recipes = [
        BuildRecipe(
            repository=".",
            command="mvn -B -fae test -Dlicense.skip=true",
            properties={"license.skip": "true", "bad name": "x", "shell": "$(id)"},
            observed="The license check stopped the build before any test ran.",
        )
    ]
    recipe, dropped = recipe_document(recipes)
    assert sorted(d["name"] for d in dropped) == ["bad name", "shell"], "R-D1a: malformed dropped"
    assert "`-Dlicense.skip=true`" in recipe_page(recipe, dropped), "R-D1a: the shared page"
    run_dir = tmp_path / "recipe"
    run_dir.mkdir()
    (run_dir / BUILD_RECIPE_FILE).write_text(json.dumps(recipe), encoding="utf-8")
    properties = gate_recipe.properties_of(gate_recipe.read(run_dir), "orders", "orders")
    assert gate_recipe.arguments(properties) == [
        "-Dlicense.skip=true"
    ], "R-D1b: the gate takes the recorded properties"
    block = recipe_block(recipe)
    assert block is not None and block["text"].startswith("## Build recipe"), "R-D1c: the block"
    assert "The `## Build recipe` block in your input, when present, is the command to use." in (
        developer
    ), "R-D1c: the prompt"

    # --- R-D2: a failure without a baseline is not called new ------------------------------------
    led_plain = no_baseline._ledger(tmp_path / "baseline")
    measured = Baseline(failed=[no_baseline.OLD], source="junit", repositories=["billing-service"])
    record = no_baseline._classify(
        led_plain,
        measured,
        no_baseline._cases(no_baseline.OLD, no_baseline.FRESH, no_baseline.UNMEASURED),
    )
    assert record[NO_BASELINE_KEY] == [no_baseline.UNMEASURED], "R-D2: the third class"
    report = {"build_ok": False, "compiled": True, "tests_passed": 10, "tests_failed": 3}
    assert "**Tests failed:** 3 (1 at baseline, 1 new, 1 no baseline)" in (
        build_headline(report, led_plain)[1]
    ), "R-D2: the headline"

    # --- R-E1: a new entry point names who may call it -------------------------------------------
    assert _kinds(_checked_story(emits=["POST /orders/{id}/settle"])) == [
        ENTRY_POINT_WITHOUT_CALLER
    ], "R-E1: no caller named"
    open_to_all = _checked_story(
        integration_points=[_point("orders", "POST /orders/{id}/payment", caller="end user")]
    )
    assert _kinds(open_to_all) == [ENTRY_POINT_OPEN_TO_END_USER], "R-E1: open and changes state"

    # --- R-E2: a multi-write story carries a failure between the writes --------------------------
    two_writes = _checked_story(
        integration_points=[
            _point("orders", "POST /orders", caller="billing-service"),
            _point("ledger", "POST /entries", caller="billing-service"),
        ]
    )
    assert _kinds(two_writes) == [MULTI_WRITE_WITHOUT_FAILURE_CASE], "R-E2: the finding"
    guarded = two_writes.model_copy(update={"test_plan": ["the second write fails: undone"]})
    assert _kinds(guarded) == [], "R-E2: a failure case satisfies it"

    # --- R-E3: the integration pass runs one cross-boundary test ---------------------------------
    for toolchain in (MAVEN, NODE):
        brief = factory.integration_brief(toolchain=toolchain, multirepo=True)
        assert "one test driving the real producer against the real consumer" in brief, "R-E3"
        assert "Do not re-run a whole suite a story last ran on this commit" in brief, "R-E3"

    # --- R-E4: a tool that keeps failing the same way is withdrawn -------------------------------
    led = _run(tmp_path, "breaker", AA_IMPLEMENT_CODE="1")
    breaker = ToolBreaker("architect_design", led, limit=settings.tool_failure_limit)

    def call(name: str) -> Any:
        return SimpleNamespace(
            tool_use={"name": name, "toolUseId": "t1", "input": {}}, cancel_tool=None
        )

    def fail(name: str, request: int) -> None:
        result = {
            "toolUseId": "t1",
            "status": "error",
            "content": [{"text": f"AccessDenied: request {request} was refused"}],
        }
        breaker._after_tool_call(
            SimpleNamespace(tool_use=call(name).tool_use, result=result, cancel_message=None)
        )

    for name in ("blast_radius_of", "trace_dependencies"):
        fail(name, 4821)
        fail(name, 5000)
    refused, store_read = call("blast_radius_of"), call("trace_dependencies")
    breaker._before_tool_call(refused)
    breaker._before_tool_call(store_read)
    assert "`blast_radius_of` is withdrawn for this run" in str(refused.cancel_tool), "R-E4"
    assert store_read.cancel_tool is None, "R-E4: a store read tool is never withdrawn"
    assert list(ToolBreakerRecord(led).withdrawn()) == ["blast_radius_of"], "R-E4: the record"
    assert [e["tool"] for e in read_trace(led) if e.get("phase") == "withdrawn"] == [
        "blast_radius_of"
    ], "R-E4: one event"

    # --- R-E5: a reach finding names a real link --------------------------------------------------
    consumes = ["event:ledger.settled"]
    issues = [
        {
            "part": "mail-service",
            "consumes": consumes,
            "components": ["mail-service@main::mail.SettledListener.on#1"],
        },
        {
            "part": "audit-service",
            "consumes": consumes,
            "components": ["audit-service@main::audit.Reader.read#1"],
        },
    ]
    looked = {
        "node": ARCHITECT_NODE,
        "phase": REACH_REASK_PHASE,
        "asked": True,
        "taken": True,
        "issues": issues,
        "answers": [
            {"part": i["part"], "answered": "not_needed", "reason": f"{i['part']} only reads"}
            for i in issues
        ],
        "open": [],
    }
    found = reach_findings([looked])
    named = [f.text.split(" ", 1)[0] for f in found if f.kind == REACH_NOT_NEEDED]
    assert named == ["mail-service"], "R-E5: a name-only match is no finding of its own"
    assert not any("recall loss" in f.text for f in found), "R-E5: not labelled a recall loss"

    # --- R-E6: assumed identifiers are counted against the deviations ----------------------------
    assuming = design_gate_fixtures.design(
        _checked_story(assumed=["OrderRepository.findOpen", "orders.settled"])
    )
    counted = assumed_deviations(
        assuming,
        [
            Deviation(
                design_said="S-1 description: `OrderRepository.findOpen` returns a page",
                built="a list",
                why="the body differs",
            )
        ],
    )
    assert counted == {"assumed": 2, "corrected": 1}, "R-E6: the count"
    assert assumed_identifiers_line(counted) == (
        "**Assumed identifiers:** 2 named, 1 corrected by a deviation"
    ), "R-E6: the status page's line"


# --- the status page -------------------------------------------------------------------------------


async def _status(tmp_path: Path, record: Any) -> str:
    led = plan_pass._ledger(tmp_path)
    if record is not None:
        led[ASSUMED_DEVIATIONS_KEY] = record
    await build_run_report(led).invoke_async(json.dumps(plan_pass._report()), led)
    return (Path(led["run_dir"]) / "status.md").read_text(encoding="utf-8")


async def test_the_status_page_prints_the_assumed_identifiers_under_the_deviations(
    tmp_path: Path,
) -> None:
    status = await _status(tmp_path, {"assumed": 3, "corrected": 1})
    line = "**Assumed identifiers:** 3 named, 1 corrected by a deviation"
    assert status.count(line) == 1
    delivery = status.split("## Delivery", 1)[1].split("\n## ", 1)[0]
    assert delivery.index("### Deviations") < delivery.index(line)


@pytest.mark.parametrize("record", [None, {"assumed": 0, "corrected": 0}, "x", {"assumed": "x"}])
async def test_the_status_page_prints_nothing_when_no_identifier_was_assumed(
    tmp_path: Path, record: Any
) -> None:
    assert "Assumed identifiers" not in await _status(tmp_path, record)


# --- the child's run section -----------------------------------------------------------------------


@pytest.mark.parametrize(("toolchain", "multirepo"), [(MAVEN, False), (MAVEN, True), (NODE, False)])
def test_the_run_section_states_the_role_files_rule_for_a_failing_test(
    toolchain: Any, multirepo: bool
) -> None:
    steps = _flat(factory._developer_build_steps("S-7", True, toolchain, multirepo=multirepo))
    assert (
        "A test on the preflight's failing list is pre-existing: list it and leave it alone; "
        "repair it only when it is related to your change - your story's done condition runs its "
        "class - and say so (`implementation.repaired_tests`, with the reason)." in steps
    )
    assert "class under test is in your change" not in steps
    assert "the code it tests is in your change" not in steps
    assert "exercises the behaviour this job asks for" not in steps


# --- the flow facts --------------------------------------------------------------------------------


def test_the_flow_facts_list_the_design_checks_findings() -> None:
    story = _checked_story(
        emits=["POST /orders/{id}/settle"],
        integration_points=[
            _point("orders", "POST /orders/{id}/payment", caller="end user"),
            _point("ledger", "POST /entries"),
        ],
    )
    checks = design_check_findings(design_gate_fixtures.design(story))
    event = design_checks_event(checks)
    assert event["phase"] == design_checks.PHASE

    facts = _standing_findings([event])

    assert facts["kinds"] == dict.fromkeys(design_checks.KINDS, 1)
    assert [(f["node"], f["kind"], f["text"]) for f in facts["standing"]] == [
        ("design_gate", f.kind, f.text) for f in checks
    ]
    nothing = _standing_findings([design_checks_event([])])
    assert nothing["standing"] == [] and nothing["kinds"] == {}
    odd = {"node": "design_gate", "phase": design_checks.PHASE, "findings": ["cut", 3, {}]}
    assert _standing_findings([odd])["standing"] == []


# --- the shipped plan example ----------------------------------------------------------------------


def test_the_plan_example_lists_each_file_once_with_the_test_marker() -> None:
    example = example_text("developer")
    files = _section(example, "## Implementation")
    assert "Tests added" not in files
    assert files.count("tests/test_store.py") == 1
    assert f"- tests/test_store.py {TEST_MARK}" in files.splitlines()
