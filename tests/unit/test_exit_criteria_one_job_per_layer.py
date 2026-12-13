"""End-to-end test of one job per layer.

One test, five numbered assertion groups:

1. both prompts carry the layer contract — `architect_design.md` the `description` row ("the contract:
   files, exported signatures, error codes, behaviour; no code bodies"), the note rules and no sentence
   allowing a diagram in a `description`; `developer.md` "A task is its title and its ids: write no
   steps.";
2. `StoryDetails` refuses a 2,401-char description and `TaskDetails` a task that carries a step, each
   with an error naming the field, while every recorded `design.json`/`tasks.json` under the runs root
   parses (the artifact models are uncapped) and a title-only `Task` loads;
3. the stubbed pipeline — req_gate → design_gate → task_gate (plan-only) → run_report over one ledger,
   two notes written under `shared/design/notes/` before the design gate — writes `status.md` with both
   overlap lines under `## Verbosity` and the two `overlap` events in the trace, with no halt;
4. `Deviation.design_said`'s schema description names a story and a note section and a 3,000-char value
   parses;
5. `.sdd/DESIGN.md` holds the Decision naming R2 of *Agent-optimised artifacts and segmented authoring*.

Group 3 drives the **real** gates and the report node, the way
`test_exit_criteria_agent_optimised_artifacts.py::_run_gates` does; the fixtures are copied from there so
this file reads on its own. Group 2's corpus read goes through `tests/harness/recorded_runs.py`
(`sweep_designs` / `sweep_plans`, which skip only when the root holds no run directory at all) and the
two validation patches `tests/unit/test_dev_pool.py` established for artifacts recorded before a contract
field existed. **Nothing here adds a halt**: the two caps refuse a detail call's output and
the model retries in the same conversation; the overlap figures are measured and reported.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from autonomous_agent.authoring import (
    DESCRIPTION_MAX_CHARS,
    STEPS_MAX_ITEMS,
    AuthoredStory,
    AuthoredTask,
)
from autonomous_agent.config import Settings
from autonomous_agent.contracts import (
    Design,
    Deviation,
    Requirement,
    RequirementSet,
    Task,
    TaskPlan,
    UserStory,
)
from autonomous_agent.ledger import new_run, read_trace, shared_dir
from autonomous_agent.nodes.base import payload_of
from autonomous_agent.nodes.design_gate import NOTES_DIR, build_design_gate
from autonomous_agent.nodes.req_gate import build_req_gate
from autonomous_agent.nodes.segments import StoryDetails, TaskDetails
from autonomous_agent.nodes.task_gate import build_task_gate
from autonomous_agent.nodes.terminal import (
    HALT_REASON_KEY,
    OVERLAP_KEY,
    VERBOSITY_HEADING,
    build_run_report,
)
from autonomous_agent.overlap import OVERLAP
from autonomous_agent.roles.factory import load_prompt
from tests.harness.recorded_runs import sweep, sweep_designs, sweep_plans
from tests.unit.test_dev_pool import _recorded_before_blast_radius, _recorded_before_unfinished
from tests.unit.test_task_gate import BLAST_RADIUS, GUIDANCE

ROOT = Path(__file__).resolve().parents[2]

#: The phrases of the two prompts, by role. Collapsed-whitespace matches, as `test_roles.py` does.
PROMPT_PHRASES: dict[str, tuple[str, ...]] = {
    "architect_design": (
        "the contract: files, exported signatures, error codes, behaviour; no code bodies",
        "no code bodies, no pseudo-code, no flowcharts",
        "A story that cites a note does not repeat it.",
        "never one story's implementation",
    ),
    "developer": (
        "A task is its title and its ids: write no steps.",
        "name the story and the test-plan item or note section",
    ),
}
#: Two sentences that would allow a Mermaid diagram inside a story `description`; the prompts carry neither.
DIAGRAM_ALLOWANCES = ("may have one", "in a story's `description` for that story's sequence")

#: Two notes, as the Architect writes them under `shared/design/notes/<subject>.md`: the first carries
#: the fragments story S-1 cites, the second none of them, so the figure is a non-zero share.
NOTES: dict[str, str] = {
    "quote-price-schema.md": (
        "# Quote price schema\n\n`quotePrice` table: `quoteId`, `transferAmount`, `createdDate`; "
        "`QuotePriceModel.insert(quote)` and `QuotePriceModel.getByQuoteId(id)`.\n"
    ),
    "conventions-and-tests.md": "# Conventions\n\nTape tests under `test/unit`, `npm run test:unit`.\n",
}
#: S-1 cites five fragments of the first note and one of its own; S-2 cites none of either note.
STORY_1_DESCRIPTION = (
    "Add `QuotePriceModel.insert(quote)` and `QuotePriceModel.getByQuoteId(id)` over the `quotePrice` "
    "table (`quoteId`, `transferAmount`); errors raise `FSPIOPError`."
)
STORY_2_DESCRIPTION = "Expose `GET /quotes/{id}/price` reading the model; 404 on an unknown id."


def _settings(tmp_path: Path, **env: str) -> Settings:
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_AUTHORITY_MODEL": "a",
            "AA_IMPLEMENTER_MODEL": "i",
            "AA_IMPLEMENT_CODE": "0",
            **env,
        }
    )


def _requirement(rid: str) -> Requirement:
    return Requirement(
        id=rid,
        statement=f"WHEN a quote is priced THE system SHALL satisfy {rid}.",
        input="a quote",
        logic="the rule",
        measurable_output="a response",
        acceptance_criteria=[f"{rid}.1 the response carries the price"],
        existing_surfaces=[],
        assumption=None,
    )


def _requirement_set(*rids: str) -> RequirementSet:
    return RequirementSet(
        status="validated",
        blocked_reason=None,
        requirements=[_requirement(r) for r in rids],
        markdown="Planners need one price.",
        guidance=GUIDANCE,
    )


def _story(sid: str, reqs: list[str], *, description: str) -> UserStory:
    return UserStory(
        id=sid,
        requirement_ids=reqs,
        title=f"Story {sid}",
        description=description,
        integration_points=[],
        test_plan=[f"Unit: {sid} behaves."],
        measurable_done=f"{sid} is done when its test passes.",
    )


def _design(*stories: UserStory) -> Design:
    return Design(
        markdown="One model and one endpoint gain a price.",
        stories=list(stories),
        guidance=GUIDANCE,
        blast_radius=BLAST_RADIUS,
    )


def _task(tid: str, reqs: list[str], stories: list[str], steps: list[str]) -> Task:
    return Task(id=tid, title=f"do {tid}", requirement_ids=reqs, story_ids=stories, steps=steps)


def _plan(*tasks: Task) -> TaskPlan:
    return TaskPlan(
        markdown="Three tasks, in order.",
        tasks=list(tasks),
        guidance=GUIDANCE,
        blast_radius=BLAST_RADIUS,
    )


async def _run_gates(
    tmp_path: Path,
    *,
    run_id: str,
    requirements: RequirementSet,
    design: Design,
    plan: TaskPlan,
    notes: dict[str, str],
) -> tuple[dict[str, Any], str]:
    """req_gate -> design_gate -> task_gate (plan-only) -> run_report over one ledger, the notes
    written under `shared/design/notes/` between the first two gates (the Architect's turn).

    Returns the ledger and `status.md`, one instrument for "the pipeline did this".
    """
    settings = _settings(tmp_path)
    led = new_run(settings, run_id)
    await build_req_gate(led).invoke_async(requirements.model_dump_json(), led)
    notes_dir = shared_dir(led) / NOTES_DIR
    notes_dir.mkdir(parents=True, exist_ok=True)
    for name, text in notes.items():
        (notes_dir / name).write_text(text, encoding="utf-8")
    designed = await build_design_gate(led).invoke_async(design.model_dump_json(), led)
    assert HALT_REASON_KEY not in payload_of(designed.results["design_gate"])
    planned = await build_task_gate(led, settings).invoke_async(plan.model_dump_json(), led)
    assert HALT_REASON_KEY not in json.loads(payload_of(planned.results["task_gate"]))
    await build_run_report(led).invoke_async("{}", led)
    status = (Path(led["run_dir"]) / "status.md").read_text(encoding="utf-8")
    return led, status


def _one_error(exc: ValidationError) -> dict[str, Any]:
    errors = exc.errors()
    assert len(errors) == 1, errors
    return errors[0]


@sweep("designs", "plans")
def test_recorded_artifacts_still_parse_uncapped() -> None:
    """Every recorded `design.json`/`tasks.json` parses: the caps
    sit on the authored output models, never on the artifact models the corpus loads through.

    A corpus read, so it is a sweep test of its own (collected by pytest, which is what the one-run corpus
    check needs) that group 2 of the exit test calls as well; it asserts no figure and skips only when the
    runs root holds no run directory at all (`recorded_runs._require_corpus`), and a record that does
    not parse is a finding. The two validation patches are `tests/unit/test_dev_pool.py`'s.
    """
    for design_record in sweep_designs():
        if design_record.error or design_record.payload is None:
            continue
        try:
            Design.model_validate(_recorded_before_blast_radius(dict(design_record.payload)))
        except ValidationError as exc:
            pytest.fail(f"{design_record.path} no longer parses as a Design: {exc}")
    for plan_record in sweep_plans():
        if plan_record.errors or plan_record.payload is None:
            continue
        try:
            TaskPlan.model_validate(
                _recorded_before_unfinished(
                    _recorded_before_blast_radius(dict(plan_record.payload))
                )
            )
        except ValidationError as exc:
            pytest.fail(f"{plan_record.path} no longer parses as a TaskPlan: {exc}")


async def test_exit_criteria_one_job_per_layer(tmp_path: Path) -> None:
    # --- 1. The two prompts carry the layer contract; no diagram in a description -------------------
    for role, phrases in PROMPT_PHRASES.items():
        collapsed = " ".join(load_prompt(role).split())
        for phrase in phrases:
            assert phrase in collapsed, f"{role}: {phrase!r}"
    architect = " ".join(load_prompt("architect_design").split())
    for allowance in DIAGRAM_ALLOWANCES:
        assert allowance not in architect, f"architect_design still allows a diagram: {allowance!r}"
    assert "a Mermaid diagram belongs here" in architect, "the Overview keeps its diagram"
    diagram_section = architect.split("## Include a diagram", 1)[1].split(" ## ", 1)[0]
    assert "`description`" in diagram_section, "the section says a description carries none"
    developer = " ".join(load_prompt("developer").split())
    assert "a task that carries steps is refused by the output validator" in developer
    assert "at most three" not in developer, "one rule for `steps`"
    assert "2,400 characters" in architect and "output validator" in architect
    assert (
        "a task that carries steps" in architect
    ), "the Architect's cap sentence names the same rule"

    # --- 2. The caps sit on the authored output models; the artifact models stay uncapped ------------
    assert (DESCRIPTION_MAX_CHARS, STEPS_MAX_ITEMS) == (2_400, 0)
    assert issubclass(AuthoredStory, UserStory) and issubclass(AuthoredTask, Task)
    long_story = _story("S-1", ["R-1"], description="x" * (DESCRIPTION_MAX_CHARS + 1))
    StoryDetails(stories=[_story("S-1", ["R-1"], description="x" * DESCRIPTION_MAX_CHARS)])
    with pytest.raises(ValidationError) as story_refusal:
        StoryDetails(stories=[long_story.model_dump()])
    story_error = _one_error(story_refusal.value)
    assert story_error["loc"] == ("stories", 0, "description"), "the error names the field"
    # The refusal states the cap beside the length sent and the overage.
    assert f"the cap is {DESCRIPTION_MAX_CHARS:,} characters" in story_error["msg"]
    four_steps = _task("T-1", ["R-1"], ["S-1"], ["a", "b", "c", "d"])
    TaskDetails(tasks=[_task("T-1", ["R-1"], ["S-1"], []).model_dump()])
    assert "steps" not in TaskDetails.model_json_schema()["$defs"]["AuthoredTask"]["properties"]
    with pytest.raises(ValidationError) as task_refusal:
        TaskDetails(tasks=[_task("T-1", ["R-1"], ["S-1"], ["a"]).model_dump()])
    task_error = _one_error(task_refusal.value)
    assert task_error["loc"] == ("tasks", 0, "steps"), "the error names the field"
    assert str(STEPS_MAX_ITEMS) in task_error["msg"]
    # The artifact models load both — they are what every recorded artifact loads through.
    assert len(_design(long_story).stories[0].description) == DESCRIPTION_MAX_CHARS + 1
    assert len(_plan(four_steps).tasks[0].steps) == 4
    title_only = Task.model_validate(
        {"id": "T-2", "title": "add the route", "requirement_ids": ["R-1"], "story_ids": ["S-1"]}
    )
    assert title_only.steps == [], "a title-only task loads"
    # Every recorded artifact parses.
    test_recorded_artifacts_still_parse_uncapped()

    # --- 3. The stubbed pipeline records both overlap figures, renders both lines, halts nothing ------
    led, status = await _run_gates(
        tmp_path / "overlap",
        run_id="exit-criteria-one-job-per-layer",
        requirements=_requirement_set("R-1", "R-2"),
        design=_design(
            _story("S-1", ["R-1"], description=STORY_1_DESCRIPTION),
            _story("S-2", ["R-2"], description=STORY_2_DESCRIPTION),
        ),
        plan=_plan(
            _task("T-1", ["R-1"], ["S-1"], ["add QuotePriceModel.insert over quotePrice"]),
            _task("T-1b", ["R-1"], ["S-1"], ["add QuotePriceModel.getByQuoteId", "tape test"]),
            _task("T-2", ["R-2"], ["S-2"], ["route GET /quotes/{id}/price"]),
        ),
        notes=NOTES,
    )
    overlap_events = [e for e in read_trace(led) if e.get("phase") == OVERLAP]
    assert [(e["node"], e["kind"]) for e in overlap_events] == [
        ("design_gate", "story_notes"),
        ("task_gate", "task_story"),
    ], "one event per gate, in gate order"
    story_notes, task_story = overlap_events
    assert set(story_notes) >= {"matched", "total", "share", "ratio"}
    assert set(task_story) >= {"matched", "total", "share", "ratio"}
    # S-1 cites six fragments, five of them in the first note; S-2 cites one, in neither.
    assert (story_notes["matched"], story_notes["total"]) == (5, 7)
    assert story_notes["share"] == pytest.approx(5 / 7) and story_notes["ratio"] is None
    assert task_story["total"] > 0 and task_story["share"] is not None
    assert task_story["ratio"] is not None and task_story["ratio"] > 0
    assert (
        "skipped" not in task_story
    ), "the design was stashed, so the plan was measured against it"
    assert [report["kind"] for report in led[OVERLAP_KEY]] == ["story_notes", "task_story"]
    assert VERBOSITY_HEADING in status, "the section renders for the overlap lines alone"
    assert (
        "**Story vs notes:** 71% (5 of 7 fragments) — S-1 83% (5 of 6), S-2 0% (0 of 1)" in status
    )
    assert "**Task vs story:** " in status and " of identifiers, tasks/story length " in status
    assert " — S-1 " in status.split("**Task vs story:**", 1)[1].split("\n", 1)[0]
    assert "chars (budget" not in status, "nothing over budget: no findings, only the two lines"
    assert HALT_REASON_KEY not in led, "no halt"

    # --- 4. A deviation points at the design, it does not quote it ----------------------------------
    design_said = Deviation.model_fields["design_said"].description or ""
    # The wording is the bounded one: a story, its test-plan item or note section, a pointer and not a
    # quotation - and the pointer's shape is in the description, once.
    assert "the story and its test-plan item or note section" in design_said
    assert "`S-5 test_plan[3]`" in design_said
    assert "not a quotation" in design_said.lower()
    assert not Deviation.model_fields["design_said"].examples
    quoted = Deviation(design_said="q" * 3_000, built="a route", why="the schema differs")
    assert len(quoted.design_said) == 3_000, "a recorded quotation still parses: no max_length"

    # --- 5. The Decision naming R2 -----------------------------------------------------------------
    design_doc = (ROOT / ".sdd" / "DESIGN.md").read_text(encoding="utf-8")
    decision_rows = [
        line
        for line in design_doc.splitlines()
        if line.startswith("| 04/11/2026 17:13 |") and "supersede R2" in line
    ]
    assert len(decision_rows) == 1, "the Decision of 04/11/2026 17:13 supersedes R2 for two fields"
    row = decision_rows[0]
    assert "*Agent-optimised artifacts and segmented authoring*" in row
    assert "`UserStory.description` is refused past 2,400 chars" in row
    assert "`Task.steps` past three items" in row
    assert "`StoryDetails`/`TaskDetails`" in row
    assert "Every other budget stays a measured finding" in row
