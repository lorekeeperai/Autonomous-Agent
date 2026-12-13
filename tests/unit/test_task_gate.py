"""`nodes/task_gate.py`: the last thing that checks anything before the run ends.

What is checked: every task traced to a requirement that exists, every requirement cited by
some task, an order a human could work through, and an implementation whose reported paths are files
this run really produced.

The gate's two possible endings for a failure are the interesting part. A *partial* path finding is
recorded and the run continues, because the code on disk may be right where only the report is wrong
and there is nobody left to hand a correction to. An implementation where *nothing* verifies halts,
because a `status.md` with ticked checkboxes describing files that do not exist is the one outcome
this pipeline treats as worse than stopping.
"""

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from strands.multiagent.base import NodeResult, Status

from autonomous_agent.config import Settings
from autonomous_agent.contracts import (
    BlastRadius,
    Deviation,
    GuidanceRecord,
    Impact,
    Implementation,
    Task,
    TaskPlan,
    Unfinished,
)
from autonomous_agent.grounding.blast_radius import (
    BLAST_RADIUS_NODE,
    DESIGN_IMPACTS_KEY,
    UNRECORDED,
    record_blast_radius,
    stashed_design_impacts,
    unrepaired_design_impacts,
)
from autonomous_agent.ledger import RunLedger, new_run, read_trace
from autonomous_agent.nodes import task_gate as task_gate_module
from autonomous_agent.nodes.base import node_result, payload_of
from autonomous_agent.nodes.delivery import (
    BUILT,
    DELIVERY_ACCOUNT_KEY,
    DELIVERY_KEY,
    NOT_BUILT,
    SCOPE_EVERY_STORY,
    DeliverySchedule,
)
from autonomous_agent.nodes.design_gate import DESIGN_KEY
from autonomous_agent.nodes.dev_pool import FAN_OUT_KEY, PLAN_KEY
from autonomous_agent.nodes.render import OVERVIEW_SOFT_LIMIT_CHARS, render_tasks
from autonomous_agent.nodes.segments import PLAN_SEGMENTS, PlanSketch, TaskSkeleton, assemble_plan
from autonomous_agent.nodes.task_gate import (
    REJECTED_PLAN_ARTIFACT,
    TaskTraceError,
    _degraded_schedule,
    _partial_fan_out_detail,
    build_task_gate,
    fan_out_record,
    parse_task_plan,
    tasks_ready,
    tasks_rejected,
    validate_task_traceability,
    validate_unfinished_stories,
)
from autonomous_agent.nodes.terminal import (
    HALT_REASON_KEY,
    NOTHING_IMPLEMENTED,
    OVERLAP_KEY,
    PARTIAL_FAN_OUT,
    TASKS_REJECTED,
    VERBOSITY_KEY,
)
from autonomous_agent.overlap import OVERLAP
from autonomous_agent.verbosity import FIELD_BUDGETS, VERBOSITY
from tests.unit.test_design_gate import design, story

GUIDANCE = GuidanceRecord(
    queries=["task list conventions", "coding standards"],
    sources=["wiki@main::Engineering Handbook"],
    fallback_used=False,
    summary="tasks are checkboxes with a _Requirements:_ line each",
)

#: The purely additive record: valid beside any set of tasks, because it names none. Imported by
#: `test_dev_pool.py` for the same reason `GUIDANCE` is - a merged plan has to be a plan the gate could
#: really receive, so the two suites must not drift on what one looks like.
BLAST_RADIUS = BlastRadius(summary="purely additive: no existing component is changed")


def task(
    tid: str,
    *,
    reqs: list[str] | None = None,
    stories: list[str] | None = None,
    depends_on: list[str] | None = None,
    done: bool = False,
    optional: bool = False,
    steps: list[str] | None = None,
) -> Task:
    # `steps=[]` is the authored shape (`TaskDetails` refuses a step); the
    # default keeps one step for the loader-side tests that measure or render it.
    return Task(
        id=tid,
        title=f"do {tid}",
        requirement_ids=reqs or ["R-1"],
        story_ids=stories or [],
        steps=["s"] if steps is None else steps,
        depends_on=depends_on or [],
        optional=optional,
        done=done,
    )


def plan(
    *tasks: Task,
    markdown: str = "# Tasks\n\n- [ ] T-1\n",
    implementation: Implementation | None = None,
    unfinished: list[Unfinished] | None = None,
    deviations: list[Deviation] | None = None,
) -> TaskPlan:
    """A valid `TaskPlan`.

    `TaskPlan._coherent` recomputes `implemented` from `implementation` and refuses a plan whose
    checkboxes disagree with it, so every fixture here either attaches an implementation *and* ticks a
    task or does neither. `TaskPlan._unfinished_matches_done` also requires an
    implementing plan to carry exactly one `unfinished` entry per story with an undone task, so a
    fixture that ticks some but not all tasks of a story passes the matching entries through
    `unfinished=`; `deviations` never refuses and is passed through as given. Those validators are
    `contracts.py`'s to test; these fixtures just have to be plans the gate could really receive.
    """
    return TaskPlan(
        markdown=markdown,
        tasks=list(tasks),
        guidance=GUIDANCE,
        blast_radius=BLAST_RADIUS,
        implementation=implementation,
        unfinished=unfinished or [],
        deviations=deviations or [],
    )


def implementation(**overrides: object) -> Implementation:
    fields: dict[str, Any] = {
        "requirement_ids": ["R-1"],
        "tests_added": ["tests/test_a.py"],
        "test_command": "pytest -q",
    }
    fields.update(overrides)
    return Implementation.model_validate(fields)


def _ledger(
    tmp_path: Path,
    *,
    implement_code: bool = False,
    requirement_ids: list[str] | None = None,
    story_ids: list[str] | None = None,
) -> tuple[RunLedger, Settings]:
    settings = Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_RUNS_DIR": str(tmp_path),
            "AA_IMPLEMENT_CODE": "1" if implement_code else "0",
        }
    )
    led = new_run(settings, "r1")
    led["requirement_ids"] = requirement_ids or ["R-1"]
    led["story_ids"] = story_ids or ["S-1"]
    return led, settings


def _write(workspace: Path, *relatives: str) -> None:
    for relative in relatives:
        target = workspace / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("# real file\n")


def _state(payload: object) -> SimpleNamespace:
    inner = node_result("task_gate", payload)
    return SimpleNamespace(results={"task_gate": NodeResult(result=inner, status=Status.COMPLETED)})


#
# Parsing.
#


def test_parse_tolerates_prose_and_an_upstream_design_in_the_payload() -> None:
    """The payload also carries the design and, upstream of that, prose — so the first object
    *shaped like* a TaskPlan wins rather than the first one that decodes."""
    text = (
        'Original Task: emit {"reach": 123} from the new service\n'
        "\nInputs from previous nodes:\n\nFrom design_gate:\n  - "
        '{"markdown": "# d", "stories": [{"id": "S-1"}]}\n'
        "From developer:\n  - Agent: " + plan(task("T-1")).model_dump_json()
    )
    assert [t.id for t in parse_task_plan(text).tasks] == ["T-1"]


def test_parse_rejects_text_with_no_plan() -> None:
    with pytest.raises(ValueError, match="no TaskPlan"):
        parse_task_plan("I will get to it tomorrow.")


#
# `validate_task_traceability`: the plan's three join claims plus its one structural claim.
#


def test_a_task_citing_an_unknown_requirement_is_an_error() -> None:
    with pytest.raises(TaskTraceError, match="T-1 cites unknown requirement R-9"):
        validate_task_traceability(plan(task("T-1", reqs=["R-9"])), ["R-1"], ["S-1"])


def test_every_requirement_must_be_covered_by_some_task() -> None:
    """The rule "each task should reference the specific requirement it refers to", turned into
    an assertion rather than a hope — and checked in both directions, because an uncited requirement
    is a requirement no task discharges."""
    with pytest.raises(TaskTraceError, match="no task covers requirement\\(s\\): R-2"):
        validate_task_traceability(plan(task("T-1", reqs=["R-1"])), ["R-1", "R-2"], ["S-1"])


def test_a_task_citing_an_unknown_story_is_an_error() -> None:
    with pytest.raises(TaskTraceError, match="T-1 cites unknown story S-9"):
        validate_task_traceability(plan(task("T-1", stories=["S-9"])), ["R-1"], ["S-1"])


def test_a_task_with_no_stories_is_allowed() -> None:
    """`Task.story_ids` is optional on purpose: a task may be plumbing that serves several stories,
    or none in particular. Story ids are therefore checked in one direction only."""
    validate_task_traceability(plan(task("T-1")), ["R-1"], ["S-1"])


def test_a_plan_validates_when_there_are_no_stories_at_all() -> None:
    """The passing case with an empty `story_ids` list from the ledger: a design whose story ids never
    reached the ledger must not make every task look like it cites an unknown story."""
    validate_task_traceability(plan(task("T-1"), task("T-2")), ["R-1"], [])


def test_a_dependency_on_an_unknown_task_is_an_error() -> None:
    with pytest.raises(TaskTraceError, match="T-1 depends on unknown task T-9"):
        validate_task_traceability(plan(task("T-1", depends_on=["T-9"])), ["R-1"], ["S-1"])


def test_a_dependency_cycle_is_an_error_and_names_the_tasks() -> None:
    """Nothing schedules waves from `depends_on`, so its whole content is the order a human
    would work the tasks in — which makes a cycle a plan that cannot be worked through at all.

    Peeling is kept in preference to a cheaper cycle test because the set that will not peel *is* the
    cycle, so the error can name the tasks a human has to look at.
    """
    subject = plan(
        task("T-1", depends_on=["T-2"]),
        task("T-2", depends_on=["T-1"]),
        task("T-3"),
    )
    with pytest.raises(TaskTraceError, match="dependency cycle among tasks") as caught:
        validate_task_traceability(subject, ["R-1"], ["S-1"])
    assert "T-1" in str(caught.value) and "T-2" in str(caught.value)
    assert "T-3" not in str(caught.value), "only the tasks that would not peel"


def test_a_diamond_of_dependencies_validates() -> None:
    validate_task_traceability(
        plan(
            task("T-1"),
            task("T-2", depends_on=["T-1"]),
            task("T-3", depends_on=["T-1"]),
            task("T-4", depends_on=["T-2", "T-3"]),
        ),
        ["R-1"],
        ["S-1"],
    )


#
# The plan-only accept path, which is the default and the shape most runs take.
#


async def test_a_plan_only_accept_writes_both_documents_into_both_roots(tmp_path: Path) -> None:
    led, settings = _ledger(tmp_path)
    subject = plan(task("T-1"), task("T-2"), markdown="# Tasks\n\n- [ ] T-1\n- [ ] T-2\n")

    result = await build_task_gate(led, settings).invoke_async(subject.model_dump_json(), led)

    run_dir, artifacts = Path(led["run_dir"]), Path(led["artifacts_dir"])
    # Rendered by the gate from the fields, not the Developer's bytes: the file
    # starts with the rendered title and carries the role's `markdown` as its Overview.
    document = (run_dir / "tasks.md").read_text(encoding="utf-8")
    assert document.startswith("# Implementation Plan\n")
    assert subject.markdown.strip() in document
    assert (artifacts / "tasks.md").read_text(encoding="utf-8") == document
    assert [t["id"] for t in json.loads((run_dir / "tasks.json").read_text())["tasks"]] == [
        "T-1",
        "T-2",
    ]
    assert led["task_ids"] == ["T-1", "T-2"]
    # Written even when empty: `run_report` and `escalate` both read this key, and a key that is
    # absent on the happy path makes both of them guess.
    assert led["unverified"] == {}
    assert not (run_dir / "implementation.json").exists()

    payload = json.loads(payload_of(result.results["task_gate"]))
    assert payload == {
        "tasks": ["T-1", "T-2"],
        "implemented": False,
        "test_command": None,
        "unverified": {},
    }


def _checklist(document: str) -> dict[str, bool]:
    """`{task id: ticked}` read back from the rendered `## Tasks` checklist."""
    return {
        match["id"]: match["box"] == "x"
        for match in re.finditer(r"^- \[(?P<box>[ x])\] (?P<id>\S+)\. ", document, re.MULTILINE)
    }


async def test_tasks_md_is_rendered_from_done_flags(tmp_path: Path) -> None:
    """`tasks.md` is `render_tasks(...)` in both
    roots, so the checklist's boxes are read off `Task.done` — the same ticks this gate accounts and
    `status.md` reports — and cannot disagree with them; the Developer's `markdown` is the Overview
    only. An implementing plan with one task done and one left, so both box states are rendered."""
    led, settings = _ledger(tmp_path, implement_code=True, story_ids=["S-1", "S-2"])
    _write(Path(led["workspace"]), "src/a.py", "tests/test_a.py")
    impl = implementation(files_added=["src/a.py"], tests_added=["tests/test_a.py"])
    overview = "Two tasks: the first landed, the second waits on a schema the design left open."
    subject = plan(
        task("T-1", stories=["S-1"], done=True),
        task("T-2", stories=["S-2"]),
        implementation=impl,
        unfinished=[Unfinished(story_id="S-2", reason="waits on the schema")],
        markdown=overview,
    )
    result = await build_task_gate(led, settings).invoke_async(subject.model_dump_json(), led)

    rendered = render_tasks(subject)
    run_dir, artifacts = Path(led["run_dir"]), Path(led["artifacts_dir"])
    assert (run_dir / "tasks.md").read_text(encoding="utf-8") == rendered
    assert (artifacts / "tasks.md").read_text(encoding="utf-8") == rendered
    assert rendered.startswith("# Implementation Plan\n")
    assert "## Overview\n\n" + overview in rendered
    assert _checklist(rendered) == {"T-1": True, "T-2": False}
    assert "| S-2 | waits on the schema |" in rendered
    payload = json.loads(payload_of(result.results["task_gate"]))
    assert HALT_REASON_KEY not in payload
    assert payload["implemented"] is True
    # A short Overview is not a finding.
    assert not [e for e in read_trace(led) if e["phase"] == "overview_oversize"]


async def test_an_oversize_overview_is_a_trace_event_not_a_refusal(tmp_path: Path) -> None:
    """An Overview over `OVERVIEW_SOFT_LIMIT_CHARS` is reported — one `task_gate`/`overview_oversize`
    event with the size — and never refused: the plan is accepted and `tasks.md` is written. Like the
    `delivery` event, it precedes the exit event, which stays the last thing this gate records."""
    led, settings = _ledger(tmp_path)
    long = ("One task adds the endpoint; nothing else moves. " * 200)[:8_000]
    assert len(long) == 8_000 > OVERVIEW_SOFT_LIMIT_CHARS
    subject = plan(task("T-1"), markdown=long)
    result = await build_task_gate(led, settings).invoke_async(subject.model_dump_json(), led)

    payload = json.loads(payload_of(result.results["task_gate"]))
    assert HALT_REASON_KEY not in payload, "a finding is not a refusal"
    assert (Path(led["run_dir"]) / "tasks.md").is_file()
    events = [e for e in read_trace(led) if e["node"] == "task_gate"]
    (oversize,) = [e for e in events if e["phase"] == "overview_oversize"]
    assert oversize == {"node": "task_gate", "phase": "overview_oversize", "chars": 8_000}
    assert events[-1]["phase"] == "exit"


async def test_task_gate_records_task_story_overlap(tmp_path: Path) -> None:
    """On every accept the gate measures how many of
    the tasks' step identifiers their story already names and how long the tasks are against it — one
    `task_gate`/`overlap` event right after the `verbosity` event, `kind: task_story`, from the design
    `design_gate` stashed under `ledger["design"]`, and the report appended to `ledger["overlap"]`. A
    ledger without a stashed design records the event with `skipped` and stashes nothing. Never a
    refusal; the exit event stays last."""
    led, settings = _ledger(tmp_path / "with_design")
    told = story("S-1").model_copy(
        update={
            "description": "Add booking_home_company to the bookings table.",
            "test_plan": ["Unit: bookings_table has the column."],
        }
    )
    led[DESIGN_KEY] = design(told).model_dump(mode="json")
    led[OVERLAP_KEY] = [{"kind": "story_notes", "per_story": []}]
    subject = Task(
        id="T-1",
        title="do T-1",
        requirement_ids=["R-1"],
        story_ids=["S-1"],
        steps=["Add booking_home_company to bookings_table via migration_007"],
        depends_on=[],
    )
    await build_task_gate(led, settings).invoke_async(plan(subject).model_dump_json(), led)

    events = [e for e in read_trace(led) if e["node"] == "task_gate"]
    phases = [e["phase"] for e in events]
    assert phases.index(OVERLAP) == phases.index(VERBOSITY) + 1, "right after the verbosity event"
    assert events[-1]["phase"] == "exit"
    (recorded,) = [e for e in events if e["phase"] == OVERLAP]
    task_chars = len("do T-1") + len(subject.steps[0])
    story_chars = len(told.description) + len(told.test_plan[0])
    assert recorded == {
        "node": "task_gate",
        "phase": OVERLAP,
        "kind": "task_story",
        # The step's identifiers (≥ 4 chars): `booking_home_company`, `bookings_table`, `migration_007`;
        # the story names the first two.
        "matched": 2,
        "total": 3,
        "share": 2 / 3,
        "ratio": task_chars / story_chars,
    }
    assert [r["kind"] for r in led[OVERLAP_KEY]] == ["story_notes", "task_story"], "appended"
    assert led[OVERLAP_KEY][1]["per_story"] == [
        {
            "story_id": "S-1",
            "matched": 2,
            "total": 3,
            "share": 2 / 3,
            "ratio": task_chars / story_chars,
        }
    ]

    bare, settings = _ledger(tmp_path / "bare")
    await build_task_gate(bare, settings).invoke_async(plan(subject).model_dump_json(), bare)
    (recorded,) = [e for e in read_trace(bare) if e["phase"] == OVERLAP]
    assert recorded["kind"] == "task_story" and recorded["node"] == "task_gate"
    assert (recorded["matched"], recorded["total"], recorded["share"], recorded["ratio"]) == (
        0,
        0,
        None,
        None,
    )
    assert "design" in recorded["skipped"]
    assert OVERLAP_KEY not in bare, "nothing measured, nothing stashed"


async def test_verbosity_findings_are_recorded_and_never_refuse(tmp_path: Path) -> None:
    """A task step over its budget is
    *measured* — one `task_gate`/`verbosity` event and the findings on the ledger for `status.md` —
    and is never a refusal. One event either way, so `0` says "measured, none over"; the accept
    payload and this gate's exit are the same with findings and without, and the exit event stays the
    last thing the gate records."""
    terse, settings = _ledger(tmp_path / "terse")
    clean = await build_task_gate(terse, settings).invoke_async(
        plan(task("T-1")).model_dump_json(), terse
    )

    events = [e for e in read_trace(terse) if e["node"] == "task_gate"]
    (measured,) = [e for e in events if e["phase"] == VERBOSITY]
    assert measured == {"node": "task_gate", "phase": VERBOSITY, "findings": 0}
    assert terse[VERBOSITY_KEY] == []
    assert events[-1]["phase"] == "exit"

    padded, settings = _ledger(tmp_path / "padded")
    budget = FIELD_BUDGETS[TaskPlan.__name__]["steps"]
    step = (
        "Add the home company column to the booking table and backfill it from the traveller. " * 2
    )
    assert len(step) > budget
    verbose = Task(
        id="T-1",
        title="do T-1",
        requirement_ids=["R-1"],
        story_ids=[],
        steps=[step],
        depends_on=[],
    )
    flagged = await build_task_gate(padded, settings).invoke_async(
        plan(verbose).model_dump_json(), padded
    )

    clean_payload = json.loads(payload_of(clean.results["task_gate"]))
    flagged_payload = json.loads(payload_of(flagged.results["task_gate"]))
    assert HALT_REASON_KEY not in flagged_payload, "a finding is not a refusal"
    assert flagged_payload == clean_payload, "the same exit as the terse plan"
    assert tasks_ready(_state(json.dumps(flagged_payload)), invocation_state={})
    events = [e for e in read_trace(padded) if e["node"] == "task_gate"]
    (measured,) = [e for e in events if e["phase"] == VERBOSITY]
    assert measured == {"node": "task_gate", "phase": VERBOSITY, "findings": 1}
    assert padded[VERBOSITY_KEY] == [
        {"path": "tasks[T-1].steps[0]", "chars": len(step), "budget": budget}
    ]
    assert events[-1]["phase"] == "exit"


async def test_the_exit_event_carries_every_field_the_matrix_renders(tmp_path: Path) -> None:
    """The traceability matrix is computed from this event and nothing else, so no consumer has to
    re-read `tasks.json` — or narrate a matrix from a model's prose."""
    led, settings = _ledger(tmp_path)
    subject = plan(task("T-1", stories=["S-1"]), task("T-2", optional=True))

    await build_task_gate(led, settings).invoke_async(subject.model_dump_json(), led)

    event = next(e for e in read_trace(led) if e["node"] == "task_gate" and e["phase"] == "exit")
    assert event["tasks"] == [
        {
            "id": "T-1",
            "title": "do T-1",
            "requirement_ids": ["R-1"],
            "story_ids": ["S-1"],
            "done": False,
            "optional": False,
        },
        {
            "id": "T-2",
            "title": "do T-2",
            "requirement_ids": ["R-1"],
            "story_ids": [],
            "done": False,
            "optional": True,
        },
    ]
    assert event["implemented"] is False
    assert event["implementation"] is None
    assert event["unverified"] == {}


async def test_the_accept_path_records_the_developers_guidance(tmp_path: Path) -> None:
    led, settings = _ledger(tmp_path)
    await build_task_gate(led, settings).invoke_async(plan(task("T-1")).model_dump_json(), led)
    guidance = next(e for e in read_trace(led) if e["node"] == "guidance")
    assert guidance["role"] == "developer"
    assert guidance["artifact"] == "tasks.md"
    assert guidance["findings"] == []


#
# The blast-radius record: recorded on the accept path beside the guidance record, and
# one cross-artifact gap - a design impact the plan does not carry - reported, never a halt.
#


def _design_impact(component: str = "x::A.b", repaired_by: str = "S1") -> dict[str, Any]:
    """One architect's impact as `design_gate` stashes it under `ledger["design_impacts"]`."""
    return Impact(
        component=component,
        service="x",
        files=["x/a.py"],
        effect="drops a field this caller reads",
        repaired_by=repaired_by,
    ).model_dump()


async def test_the_task_gate_records_the_developers_blast_radius(tmp_path: Path) -> None:
    led, settings = _ledger(tmp_path)

    result = await build_task_gate(led, settings).invoke_async(
        plan(task("T-1")).model_dump_json(), led
    )

    payload = json.loads(payload_of(result.results["task_gate"]))
    assert payload["tasks"] == ["T-1"], "accepted"
    events = [e for e in read_trace(led) if e["node"] == BLAST_RADIUS_NODE]
    assert len(events) == 1, events
    event = events[0]
    assert event["phase"] == "exit"
    assert event["role"] == "developer"
    assert event["artifact"] == "tasks.md"
    assert event["changed"] == []
    assert event["traced"] == []
    assert event["impacts"] == []
    assert event["summary"] == BLAST_RADIUS.summary
    assert event["findings"] == []


async def test_a_design_impact_no_task_carries_is_a_finding_not_a_halt(tmp_path: Path) -> None:
    """Traceability halts; this reports. A gap *between* artifacts is provenance, and refusing it would
    spend a paid Developer run over a citation style - the failure mode `resolve_requirement_id` exists
    to avoid."""
    led, settings = _ledger(tmp_path, story_ids=["S1"])
    led[DESIGN_IMPACTS_KEY] = [_design_impact("x::A.b", "S1")]

    result = await build_task_gate(led, settings).invoke_async(
        plan(task("T-1")).model_dump_json(), led
    )

    payload = json.loads(payload_of(result.results["task_gate"]))
    assert HALT_REASON_KEY not in payload
    assert payload["tasks"] == ["T-1"], "the gate still accepts"
    event = next(e for e in read_trace(led) if e["node"] == BLAST_RADIUS_NODE)
    assert len(event["findings"]) == 1, event["findings"]
    assert "x::A.b" in event["findings"][0]
    assert "S1" in event["findings"][0]
    exit_event = next(
        e for e in read_trace(led) if e["node"] == "task_gate" and e["phase"] == "exit"
    )
    assert exit_event["blast_radius_findings"] == event["findings"]


async def test_a_design_impact_is_carried_by_a_plan_impact_or_by_a_task_citing_the_story(
    tmp_path: Path,
) -> None:
    """Either carries it: a plan impact on the same component (lenient about the `#arity` suffix, as
    `id_covered` is), or a task citing the repairing story in `story_ids`."""
    design_impacts = [_design_impact("x::A.b", "S1")]
    carried_by_a_plan_impact = TaskPlan(
        markdown="# Tasks",
        tasks=[task("T-1")],
        guidance=GUIDANCE,
        blast_radius=BlastRadius(
            changed=["x::A.b"],
            traced=["x::A.b"],
            impacts=[Impact(component="x::A.b#2:ab", service="x", effect="e", repaired_by="T-1")],
            summary="A.b changes; the repair is T-1",
        ),
    )
    carried_by_a_task_citing_the_story = plan(task("T-1", stories=["S1"]))

    for label, subject in (
        ("impact", carried_by_a_plan_impact),
        ("story", carried_by_a_task_citing_the_story),
    ):
        assert unrepaired_design_impacts(design_impacts, subject) == [], label
        led, settings = _ledger(tmp_path / label, story_ids=["S1"])
        led[DESIGN_IMPACTS_KEY] = list(design_impacts)
        await build_task_gate(led, settings).invoke_async(subject.model_dump_json(), led)
        event = next(e for e in read_trace(led) if e["node"] == BLAST_RADIUS_NODE)
        assert event["findings"] == [], label
        exit_event = next(
            e for e in read_trace(led) if e["node"] == "task_gate" and e["phase"] == "exit"
        )
        assert exit_event["blast_radius_findings"] == [], label


def test_a_missing_record_and_a_malformed_stash_are_findings_not_raises(tmp_path: Path) -> None:
    """The gates never raise, so neither may the new lines: a `None` record is written as empty lists
    plus the `UNRECORDED` finding (`guidance_findings`' precedent for a `None` record), and a stash of
    any shape a resumed `ledger.json` might hold reads as nothing to compare against."""
    led, _settings = _ledger(tmp_path)

    assert record_blast_radius(led, "developer", None) == [UNRECORDED]
    event = next(e for e in read_trace(led) if e["node"] == BLAST_RADIUS_NODE)
    assert event["changed"] == [] and event["traced"] == [] and event["impacts"] == []
    assert event["summary"] == ""
    assert event["findings"] == [UNRECORDED]

    assert stashed_design_impacts(led) == []
    for stash in (None, "x::A.b", 7, {"component": "x::A.b"}, ["x::A.b", {"repaired_by": "S1"}]):
        led[DESIGN_IMPACTS_KEY] = stash
        impacts = stashed_design_impacts(led)
        assert all(isinstance(item, dict) for item in impacts), stash
        assert unrepaired_design_impacts(impacts, plan(task("T-1"))) == [], stash


async def test_unrepaired_design_impacts_with_no_design_record_is_empty(tmp_path: Path) -> None:
    """A ledger without the key - a resumed run, or one whose design gate predates the field - has no
    design impacts to compare against: `[]`, never a crash on the accept path."""
    assert unrepaired_design_impacts([], plan(task("T-1"))) == []
    led, settings = _ledger(tmp_path)
    assert DESIGN_IMPACTS_KEY not in led

    await build_task_gate(led, settings).invoke_async(plan(task("T-1")).model_dump_json(), led)

    event = next(e for e in read_trace(led) if e["node"] == BLAST_RADIUS_NODE)
    assert event["findings"] == []
    exit_event = next(
        e for e in read_trace(led) if e["node"] == "task_gate" and e["phase"] == "exit"
    )
    assert exit_event["blast_radius_findings"] == []


#
# Refusals from the traceability rules.
#


async def test_an_untraceable_plan_refuses_and_quotes_the_failure(tmp_path: Path) -> None:
    led, settings = _ledger(tmp_path, requirement_ids=["R-1", "R-2"])
    subject = plan(task("T-1", reqs=["R-1"]))

    result = await build_task_gate(led, settings).invoke_async(subject.model_dump_json(), led)

    payload = json.loads(payload_of(result.results["task_gate"]))
    assert payload[HALT_REASON_KEY] == TASKS_REJECTED
    assert "TaskTraceError" in payload["detail"]
    assert "R-2" in payload["detail"]
    assert not (Path(led["run_dir"]) / "tasks.md").exists()
    assert led["task_ids"] == []
    # `phase` is "refused", not "exit": the exit event is the matrix's row source and has a fixed
    # shape, and a second event under the same node id carrying none of those keys would leave every
    # consumer testing which kind of `task_gate` event it was holding.
    refused = next(e for e in read_trace(led) if e["node"] == "task_gate")
    assert refused["phase"] == "refused"
    assert refused["reason"] == TASKS_REJECTED


async def test_an_unreadable_plan_refuses_instead_of_raising(tmp_path: Path) -> None:
    led, settings = _ledger(tmp_path)
    for text in ("I will write the tasks tomorrow.", "{}", '{"tasks": []}'):
        result = await build_task_gate(led, settings).invoke_async(text, led)
        payload = json.loads(payload_of(result.results["task_gate"]))
        assert payload[HALT_REASON_KEY] == TASKS_REJECTED, text
        assert "task_gate` could not accept" in payload["detail"], text


#
# The implement/plan-only split, which is arithmetic rather than judgement: with `implement_code`
# false the Developer was built with no write tool at all.
#


async def test_an_implementation_in_a_plan_only_run_is_refused(tmp_path: Path) -> None:
    """The Developer had no write tool, so nothing it reports here could have reached the filesystem.
    That makes the implementation a claim rather than an artifact, and accepting it would put files in
    `status.md` that no tool in the run could have created."""
    led, settings = _ledger(tmp_path)
    workspace = Path(led["workspace"])
    _write(workspace, "src/a.py", "tests/test_a.py")
    subject = plan(
        task("T-1", done=True),
        implementation=implementation(files_added=["src/a.py"], tests_added=["tests/test_a.py"]),
    )

    result = await build_task_gate(led, settings).invoke_async(subject.model_dump_json(), led)

    payload = json.loads(payload_of(result.results["task_gate"]))
    assert payload[HALT_REASON_KEY] == TASKS_REJECTED
    assert "implement_code" in payload["detail"]
    assert "AA_IMPLEMENT_CODE=1" in payload["detail"]
    # The claim is quoted back, so a human can see what the Developer thought it had written even
    # though the paths happen to exist here.
    assert "`src/a.py`" in payload["detail"]
    assert not (Path(led["run_dir"]) / "implementation.json").exists()


async def test_an_implemented_plan_whose_paths_verify_is_accepted(tmp_path: Path) -> None:
    led, settings = _ledger(tmp_path, implement_code=True)
    assert settings.implement_code is True
    workspace = Path(led["workspace"])
    _write(workspace, "src/a.py", "tests/test_a.py")
    impl = implementation(files_added=["src/a.py"], tests_added=["tests/test_a.py"])
    subject = plan(task("T-1", done=True), implementation=impl)

    result = await build_task_gate(led, settings).invoke_async(subject.model_dump_json(), led)

    run_dir = Path(led["run_dir"])
    assert json.loads((run_dir / "implementation.json").read_text())["files_added"] == ["src/a.py"]
    assert (run_dir / "tasks.md").is_file()
    assert led["unverified"] == {}
    payload = json.loads(payload_of(result.results["task_gate"]))
    assert payload["implemented"] is True
    assert payload["test_command"] == "pytest -q"
    event = next(e for e in read_trace(led) if e["node"] == "task_gate" and e["phase"] == "exit")
    assert event["implemented"] is True
    assert event["implementation"]["files_added"] == ["src/a.py"]
    assert event["tasks"][0]["done"] is True


async def test_partial_findings_are_accepted_and_reported(tmp_path: Path) -> None:
    """A report that is wrong about code that is right — a
    pytest node id where a file path belongs — is recorded and travels: into `ledger["unverified"]`,
    into this gate's trace event, and into the run's report. Refusing would discard work that exists
    in order to punish a mislabelled field, and there is no re-asking.
    """
    led, settings = _ledger(tmp_path, implement_code=True)
    workspace = Path(led["workspace"])
    _write(workspace, "src/a.py", "tests/test_a.py")
    impl = implementation(
        files_added=["src/a.py"],
        tests_added=["tests/test_a.py", "tests/test_a.py::test_case"],
    )
    subject = plan(task("T-1", done=True), implementation=impl)

    result = await build_task_gate(led, settings).invoke_async(subject.model_dump_json(), led)

    payload = json.loads(payload_of(result.results["task_gate"]))
    assert payload["implemented"] is True
    assert list(payload["unverified"]) == ["tests/test_a.py::test_case"]
    assert list(led["unverified"]) == ["tests/test_a.py::test_case"]
    event = next(e for e in read_trace(led) if e["node"] == "task_gate" and e["phase"] == "exit")
    assert list(event["unverified"]) == ["tests/test_a.py::test_case"]
    assert (Path(led["run_dir"]) / "tasks.md").is_file(), "the deliverable still lands"
    # A finding is not a halt: nothing named a halt reason, so `tasks_ready` is what fires.
    assert tasks_ready(_state(json.dumps(payload)), invocation_state={}) is True


async def test_the_ledger_stays_json_serializable_after_a_finding(tmp_path: Path) -> None:
    """Strands persists the ledger in the graph checkpoint across interrupt/resume."""
    led, settings = _ledger(tmp_path, implement_code=True)
    _write(Path(led["workspace"]), "src/a.py", "tests/test_a.py")
    subject = plan(
        task("T-1", done=True),
        implementation=implementation(
            files_added=["src/a.py"], tests_added=["tests/test_a.py", "gone.py"]
        ),
    )
    await build_task_gate(led, settings).invoke_async(subject.model_dump_json(), led)
    assert json.loads(json.dumps(led))["unverified"] == led["unverified"]


async def test_an_implementation_where_nothing_verifies_halts_the_run(tmp_path: Path) -> None:
    """The reading changes when *every* path is a finding: there is then no verified file anywhere
    under the workspace, so there is no evidence the run produced any code — and a `status.md` with
    ticked checkboxes would be describing work that does not exist."""
    led, settings = _ledger(tmp_path, implement_code=True)
    impl = implementation(
        files_added=["src/imagined.py"],
        files_modified=["src/also_imagined.py"],
        tests_added=["tests/test_imagined.py"],
    )
    subject = plan(task("T-1", done=True), implementation=impl)

    result = await build_task_gate(led, settings).invoke_async(subject.model_dump_json(), led)

    payload = json.loads(payload_of(result.results["task_gate"]))
    assert payload[HALT_REASON_KEY] == NOTHING_IMPLEMENTED
    for claimed in ("src/imagined.py", "src/also_imagined.py", "tests/test_imagined.py"):
        assert f"`{claimed}`" in payload["detail"], claimed
        assert "not a file inside the run workspace" in payload["detail"]
    assert "No `status.md` was written" in payload["detail"]
    # Recorded before refusing, so the halt's own account of the run agrees with the trace rather
    # than being rebuilt from the detail text.
    assert set(led["unverified"]) == {
        "src/imagined.py",
        "src/also_imagined.py",
        "tests/test_imagined.py",
    }
    # Written before the refusal check too: a human opening the halt needs to read what was claimed.
    assert (Path(led["run_dir"]) / "implementation.json").is_file()
    assert not (Path(led["run_dir"]) / "tasks.md").exists()
    assert led["task_ids"] == []


async def test_nothing_implemented_and_tasks_rejected_leave_by_the_same_edge(
    tmp_path: Path,
) -> None:
    """Both halts are the same edge; `escalate` tells them apart by the key the payload carries, so
    the routing needs one bit and the human still gets the specific reason."""
    led, settings = _ledger(tmp_path, implement_code=True)
    impl = implementation(files_added=["src/imagined.py"], tests_added=["tests/test_imagined.py"])
    result = await build_task_gate(led, settings).invoke_async(
        plan(task("T-1", done=True), implementation=impl).model_dump_json(), led
    )
    nothing = payload_of(result.results["task_gate"])

    led2, settings2 = _ledger(tmp_path / "second", requirement_ids=["R-1", "R-2"])
    result2 = await build_task_gate(led2, settings2).invoke_async(
        plan(task("T-1", reqs=["R-1"])).model_dump_json(), led2
    )
    rejected = payload_of(result2.results["task_gate"])

    for payload in (nothing, rejected):
        assert tasks_rejected(_state(payload), invocation_state={}) is True
        assert tasks_ready(_state(payload), invocation_state={}) is False
    assert json.loads(nothing)[HALT_REASON_KEY] != json.loads(rejected)[HALT_REASON_KEY]


async def test_the_gate_never_raises_for_any_input(tmp_path: Path) -> None:
    led, settings = _ledger(tmp_path, implement_code=True)
    _write(Path(led["workspace"]), "src/a.py", "tests/test_a.py")
    inputs = [
        plan(task("T-1")).model_dump_json(),
        plan(task("T-1", reqs=["R-9"])).model_dump_json(),
        plan(task("T-1", depends_on=["T-1"])).model_dump_json(),
        plan(
            task("T-1", done=True),
            implementation=implementation(
                files_added=["src/a.py"], tests_added=["tests/test_a.py"]
            ),
        ).model_dump_json(),
        plan(
            task("T-1", done=True),
            implementation=implementation(files_added=["nope.py"], tests_added=["also_nope.py"]),
        ).model_dump_json(),
        "",
        "{}",
        "prose and nothing else",
        '{"tasks": [{"id": "T-1"}]}',
        json.dumps({"markdown": "", "tasks": [], "guidance": None}),
        # A partial delivery: accepted and accounted, on a ledger with no recorded schedule.
        _one_of_three_built().model_dump_json(),
    ]
    for text in inputs:
        result = await build_task_gate(led, settings).invoke_async(text, led)
        assert result.status == Status.COMPLETED, text
    # And with a recorded schedule of every shape a resumed `ledger.json` might hold under the key:
    # `DeliverySchedule.from_dict` reads each as an empty schedule and `delivery_account` never raises.
    recorded: Any  # every JSON shape; mypy cannot infer one type for the tuple below
    for recorded in (None, "not a schedule", 7, [], {"order": [1, None], "waves": "x"}):
        led[DELIVERY_KEY] = recorded
        result = await build_task_gate(led, settings).invoke_async(
            _one_of_three_built().model_dump_json(), led
        )
        assert result.status == Status.COMPLETED, recorded
        assert DELIVERY_ACCOUNT_KEY in led, recorded


#
# The delivery account: the unknown-story refusal, the account against the recorded
# schedule, the one trace event, and the two keys on the exit event. **Never a halt for
# partiality**.
#

#: The reasons the partial fixture's Developer gives, keyed by story, so the tests can assert the account
#: carries the Developer's own words rather than a paraphrase.
_REASONS = {
    "S-2": "Not started: the budget ran out after S-1; S-2 was next in order.",
    "S-3": "Not started: depends on the shared entity S-2 introduces.",
}

_DEVIATION = Deviation(
    design_said="`GET /reach` returns `{reach: int}`",
    built="`GET /reach` returns `{reach: int, companies: int}`",
    why="the one existing consumer reads `companies` off the same response",
)

_THREE_STORIES = ["S-1", "S-2", "S-3"]


def _one_of_three_built(*, deviations: list[Deviation] | None = None) -> TaskPlan:
    """An implementing plan over three stories that built the first only: T-1 (S-1) ticked, T-2 (S-2)
    and T-3 (S-3) not, with the two `unfinished` entries the validator requires of exactly that shape.
    """
    return plan(
        task("T-1", stories=["S-1"], done=True),
        task("T-2", stories=["S-2"]),
        task("T-3", stories=["S-3"]),
        implementation=implementation(files_added=["src/a.py"], tests_added=["tests/test_a.py"]),
        unfinished=[Unfinished(story_id=sid, reason=reason) for sid, reason in _REASONS.items()],
        deviations=deviations,
    )


def _implementing_ledger(
    tmp_path: Path, *, story_ids: list[str] | None = None
) -> tuple[RunLedger, Settings]:
    """An implementing run whose workspace holds the two files `_one_of_three_built` claims."""
    led, settings = _ledger(tmp_path, implement_code=True, story_ids=story_ids or _THREE_STORIES)
    _write(Path(led["workspace"]), "src/a.py", "tests/test_a.py")
    return led, settings


def _delivery_events(led: RunLedger) -> list[dict[str, Any]]:
    return [e for e in read_trace(led) if e["node"] == "task_gate" and e["phase"] == "delivery"]


def test_an_unfinished_entry_naming_an_undeclared_story_is_refused_and_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The one check the contract cannot make, because only the gate holds `story_ids`: an `unfinished`
    entry naming a story the architect never wrote. It is a `TaskTraceError`, so it leaves by the door
    every other untraceable claim leaves by - `TASKS_REJECTED`, the exception quoted, the plan kept.

    On a plan that validated, `validate_task_traceability` reaches the same id first (the validator
    makes `unfinished` a subset of the tasks' own story ids, and traceability refuses a task citing an
    unknown story), so the traceability check is stood down for the drive through the gate to show that
    the gate states this rule itself, names **every** undeclared id at once, and refuses by that door.
    """
    led, settings = _implementing_ledger(tmp_path, story_ids=["S-1"])
    subject = plan(
        task("T-1", stories=["S-1"], done=True),
        task("T-2", stories=["S-9"]),
        task("T-3", stories=["S-8"]),
        implementation=implementation(files_added=["src/a.py"], tests_added=["tests/test_a.py"]),
        unfinished=[
            Unfinished(story_id="S-9", reason="not started"),
            Unfinished(story_id="S-8", reason="not started"),
        ],
    )

    # The rule on its own: every undeclared id in one message, and nothing raised once they are declared.
    with pytest.raises(TaskTraceError) as caught:
        validate_unfinished_stories(subject, ["S-1"])
    assert "S-9" in str(caught.value) and "S-8" in str(caught.value), caught.value
    validate_unfinished_stories(subject, ["S-1", "S-8", "S-9"])
    validate_unfinished_stories(plan(task("T-1")), [])

    monkeypatch.setattr(task_gate_module, "validate_task_traceability", lambda *args: None)
    result = build_task_gate(led, settings).func(subject.model_dump_json(), led)

    assert result[HALT_REASON_KEY] == TASKS_REJECTED
    assert "TaskTraceError" in result["detail"]
    assert "S-9" in result["detail"] and "S-8" in result["detail"]
    run_dir = Path(led["run_dir"])
    kept = json.loads((run_dir / REJECTED_PLAN_ARTIFACT).read_text())
    assert [t["id"] for t in kept["tasks"]] == ["T-1", "T-2", "T-3"]
    assert not (run_dir / "tasks.md").exists(), "a refused plan is not the deliverable"
    assert DELIVERY_ACCOUNT_KEY not in led, "refused before anything was accounted"
    assert _delivery_events(led) == []
    refused = next(e for e in read_trace(led) if e["node"] == "task_gate")
    assert refused["phase"] == "refused" and refused["reason"] == TASKS_REJECTED


def _assembled(subject: TaskPlan, size: int = 3) -> TaskPlan:
    """`subject` taken apart into the sketch plus the per-story task batches a segmented Developer
    would emit, and put back together by `assemble_plan`.

    The split is the engine's own — `PLAN_SEGMENTS.group`, at the real batch size — so what the gate
    receives below is what a segmented run really hands it, not a hand-written equivalent. The
    plan-level records ride on the sketch: `implementation`, `unfinished` and `deviations` are the
    Developer's account of the whole delivery, so they are stated once, in the sketch call, before any
    batch ticks a task.
    """
    sketch = PlanSketch(
        markdown=subject.markdown,
        guidance=subject.guidance,
        blast_radius=subject.blast_radius,
        implementation=subject.implementation,
        unfinished=list(subject.unfinished),
        deviations=list(subject.deviations),
        tasks=[
            TaskSkeleton(
                id=t.id,
                title=t.title,
                requirement_ids=list(t.requirement_ids),
                story_ids=list(t.story_ids),
                depends_on=list(t.depends_on),
                intent=f"do {t.id}",
            )
            for t in subject.tasks
        ],
    )
    by_id = {t.id: t for t in subject.tasks}
    return assemble_plan(
        sketch,
        [[by_id[s.id] for s in group] for group in PLAN_SEGMENTS.group(sketch.tasks, size)],
    )


def test_an_assembled_plan_is_accounted_exactly_as_a_one_response_plan(tmp_path: Path) -> None:
    """The delivery account does not know how the plan was authored, and this is what says so.

    Segmentation splits the *authoring*, never the artifact: the same partial delivery, taken apart into
    a sketch plus one batch per story and reassembled, is byte-equal to the one-response plan, so the
    account, its ten-key trace event and the phases around it are the same values `test_a_partial_
    delivery_is_accepted_and_accounted` pins. Asserted against the gate rather than against the
    contract because the gate is the only thing that reads `story_ids` out of the ledger, and a batch
    that lost a task's `story_ids` would show up here as a story silently NOT_BUILT.
    """
    subject = _one_of_three_built(deviations=[_DEVIATION])
    assembled = _assembled(subject)
    assert assembled.model_dump_json() == subject.model_dump_json()
    assert [group for group in PLAN_SEGMENTS.group(assembled.tasks, 3)] != [
        list(assembled.tasks)
    ], "three stories, three batches: this plan really was authored in parts"

    one_led, one_settings = _implementing_ledger(tmp_path / "one-response")
    many_led, many_settings = _implementing_ledger(tmp_path / "segmented")

    one = build_task_gate(one_led, one_settings).func(subject.model_dump_json(), one_led)
    many = build_task_gate(many_led, many_settings).func(assembled.model_dump_json(), many_led)

    assert many == one
    assert HALT_REASON_KEY not in many
    assert many_led[DELIVERY_ACCOUNT_KEY] == one_led[DELIVERY_ACCOUNT_KEY]
    assert _delivery_events(many_led) == _delivery_events(one_led)
    assert many_led[DELIVERY_ACCOUNT_KEY]["built"] == 1
    assert many_led[DELIVERY_ACCOUNT_KEY]["not_built"] == 2
    assert many_led[DELIVERY_ACCOUNT_KEY]["deviations"] == 1
    assert [e["phase"] for e in read_trace(many_led) if e["node"] == "task_gate"] == [
        VERBOSITY,
        OVERLAP,
        "conventions",
        "shape",
        "delivery",
        "assumed_deviations",
        "exit",
    ]
    assert (Path(many_led["run_dir"]) / "tasks.md").is_file()


def test_an_assembled_plan_naming_an_undeclared_story_is_refused_the_same_way(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The undeclared-story refusal is the gate's, wherever the plan came from: the assembled plan
    carries the same `unfinished` entries — they are the sketch's, not a batch's — so `TASKS_REJECTED`
    fires with every undeclared id named, and nothing was accounted before it.
    """
    led, settings = _implementing_ledger(tmp_path, story_ids=["S-1"])
    subject = _assembled(
        plan(
            task("T-1", stories=["S-1"], done=True),
            task("T-2", stories=["S-9"]),
            task("T-3", stories=["S-8"]),
            implementation=implementation(
                files_added=["src/a.py"], tests_added=["tests/test_a.py"]
            ),
            unfinished=[
                Unfinished(story_id="S-9", reason="not started"),
                Unfinished(story_id="S-8", reason="not started"),
            ],
        )
    )
    monkeypatch.setattr(task_gate_module, "validate_task_traceability", lambda *args: None)

    result = build_task_gate(led, settings).func(subject.model_dump_json(), led)

    assert result[HALT_REASON_KEY] == TASKS_REJECTED
    assert "S-9" in result["detail"] and "S-8" in result["detail"]
    assert DELIVERY_ACCOUNT_KEY not in led
    assert _delivery_events(led) == []


def test_a_deviation_never_refuses(tmp_path: Path) -> None:
    """Report-only: nothing in this pipeline verifies the work, so interface drift is
    disclosed, not adjudicated. Any text, naming anything - a story nobody declared, an endpoint the
    design never had - and the plan is accepted, on a plan-only run and an implementing one alike.
    """
    wild = Deviation(
        design_said="story S-99 said `POST /nowhere`",
        built="nothing of the kind; S-99 is not in the design",
        why="found while planning",
    )
    plan_only_led, plan_only_settings = _ledger(tmp_path / "plan-only", story_ids=["S-1"])
    plan_only = plan(task("T-1", stories=["S-1"]), deviations=[wild, _DEVIATION])

    accepted = build_task_gate(plan_only_led, plan_only_settings).func(
        plan_only.model_dump_json(), plan_only_led
    )

    assert HALT_REASON_KEY not in accepted
    assert accepted["tasks"] == ["T-1"]
    assert plan_only_led[DELIVERY_ACCOUNT_KEY]["deviations"] == 2

    led, settings = _implementing_ledger(tmp_path / "implementing")
    result = build_task_gate(led, settings).func(
        _one_of_three_built(deviations=[wild]).model_dump_json(), led
    )

    assert HALT_REASON_KEY not in result
    assert led[DELIVERY_ACCOUNT_KEY]["deviations"] == 1
    assert (Path(led["run_dir"]) / "tasks.md").is_file()


def test_a_partial_delivery_is_accepted_and_accounted(tmp_path: Path) -> None:
    """**Never a halt for partiality.** One of three stories built is accepted exactly as three of three
    would be - the same four-key payload, `tasks.md` written - and the account says what was delivered:
    in the ledger for `run_report` and the harness, and as one trace event with the ten keys."""
    led, settings = _implementing_ledger(tmp_path)
    led[DELIVERY_KEY] = DeliverySchedule(
        order=_THREE_STORIES, waves=[["S-1"], ["S-2", "S-3"]]
    ).as_dict()

    result = build_task_gate(led, settings).func(_one_of_three_built().model_dump_json(), led)

    assert result == {
        "tasks": ["T-1", "T-2", "T-3"],
        "implemented": True,
        "test_command": "pytest -q",
        "unverified": {},
    }, "the usual accept shape: a partial delivery is not a refusal and not a fifth key"
    assert (Path(led["run_dir"]) / "tasks.md").is_file()
    assert tasks_ready(_state(result), invocation_state={}) is True

    account = led[DELIVERY_ACCOUNT_KEY]
    assert account["built"] == 1
    assert account["partial"] == 0
    assert account["not_built"] == 2
    assert account["tasks_done"] == 1 and account["tasks_total"] == 3
    assert account["prefix"] is True
    assert account["stopped_at"] == "S-2"
    assert account["unattributed_tasks"] == []
    assert account["deviations"] == 0
    assert [(s["story_id"], s["verdict"]) for s in account["stories"]] == [
        ("S-1", BUILT),
        ("S-2", NOT_BUILT),
        ("S-3", NOT_BUILT),
    ]
    assert account["stories"][0]["reason"] == ""
    assert account["stories"][1]["reason"] == _REASONS["S-2"], "the Developer's own words"
    assert account["stories"][2]["reason"] == _REASONS["S-3"]
    # Strands persists the ledger in the graph checkpoint across interrupt/resume.
    assert json.loads(json.dumps(led))[DELIVERY_ACCOUNT_KEY] == account

    events = _delivery_events(led)
    assert len(events) == 1, events
    assert events[0] == {
        "node": "task_gate",
        "phase": "delivery",
        "built": 1,
        "partial": 0,
        "not_built": 2,
        "tasks_done": 1,
        "tasks_total": 3,
        "prefix": True,
        "stopped_at": "S-2",
        "deviations": 0,
        "unattributed_tasks": 0,
    }
    # The delivery event precedes the exit event, which stays the last thing this gate records. The
    # `verbosity` measurement sits beside the Overview finding, before both, and the
    # `overlap` measurement right after it.
    task_gate_phases = [e["phase"] for e in read_trace(led) if e["node"] == "task_gate"]
    assert task_gate_phases == [
        VERBOSITY,
        OVERLAP,
        "conventions",
        "shape",
        "delivery",
        "assumed_deviations",
        "exit",
    ]  # conventions


def test_the_account_follows_the_recorded_schedule_order(tmp_path: Path) -> None:
    """One computation, one record: the order is `design_gate`'s, read from `ledger["delivery"]`, never
    recomputed here and never the design's story list. So a schedule that puts S-3 first makes S-1's
    build an out-of-order one, and the account says so - `stopped_at` and `prefix` are read off the
    recorded order."""
    led, settings = _implementing_ledger(tmp_path)
    led[DELIVERY_KEY] = DeliverySchedule(
        order=["S-3", "S-1", "S-2"], waves=[["S-3"], ["S-1", "S-2"]]
    ).as_dict()

    build_task_gate(led, settings).func(_one_of_three_built().model_dump_json(), led)

    account = led[DELIVERY_ACCOUNT_KEY]
    assert [s["story_id"] for s in account["stories"]] == ["S-3", "S-1", "S-2"]
    assert [s["verdict"] for s in account["stories"]] == [NOT_BUILT, BUILT, NOT_BUILT]
    assert account["stopped_at"] == "S-3"
    assert account["prefix"] is False, "S-1 was built after S-3 was not"
    event = _delivery_events(led)[0]
    assert event["stopped_at"] == "S-3" and event["prefix"] is False
    # The schedule itself is untouched: the gate reads it and writes only the account.
    assert led[DELIVERY_KEY]["order"] == ["S-3", "S-1", "S-2"]


def test_a_ledger_without_a_schedule_gets_a_one_level_order_and_a_finding(tmp_path: Path) -> None:
    """A ledger predating the key - one `resume` restored - is accounted, not skipped: a one-level
    schedule over `story_ids`, honest about itself in its one finding, and **never a recomputation
    from the design** (one computation, one record). The degraded schedule is not written
    back under the key, so it is asserted through the helper and through the account's order."""
    degraded = _degraded_schedule(_THREE_STORIES)
    assert degraded.scope == SCOPE_EVERY_STORY
    assert degraded.order == _THREE_STORIES
    assert degraded.waves == [_THREE_STORIES], "one level"
    assert degraded.findings == [
        "no delivery schedule was recorded for this run; the order is the design's story order"
    ]
    assert _degraded_schedule([]).order == [] and _degraded_schedule([]).waves == []
    assert _degraded_schedule([]).findings == degraded.findings

    led, settings = _implementing_ledger(tmp_path)
    assert DELIVERY_KEY not in led

    build_task_gate(led, settings).func(_one_of_three_built().model_dump_json(), led)

    assert (
        DELIVERY_KEY not in led
    ), "the degraded schedule is computed, not recorded as the schedule"
    account = led[DELIVERY_ACCOUNT_KEY]
    assert [s["story_id"] for s in account["stories"]] == _THREE_STORIES
    assert account["built"] == 1 and account["not_built"] == 2
    assert account["stopped_at"] == "S-2"
    assert len(_delivery_events(led)) == 1


def test_the_exit_event_carries_the_unfinished_entries_and_the_deviations(tmp_path: Path) -> None:
    """The per-story verdicts travel in the ledger; the Developer's two lists travel on the exit event,
    as dumped, for `run_report` to render - a key on an existing event is checked against no consumer.
    Both lists, on both shapes: filled on a partial delivery, `[]` on a plan-only plan."""
    led, settings = _implementing_ledger(tmp_path)
    subject = _one_of_three_built(deviations=[_DEVIATION])

    build_task_gate(led, settings).func(subject.model_dump_json(), led)

    event = next(e for e in read_trace(led) if e["node"] == "task_gate" and e["phase"] == "exit")
    assert event["unfinished"] == [entry.model_dump() for entry in subject.unfinished]
    assert event["unfinished"] == [
        {"story_id": "S-2", "reason": _REASONS["S-2"]},
        {"story_id": "S-3", "reason": _REASONS["S-3"]},
    ]
    assert event["deviations"] == [_DEVIATION.model_dump()]
    assert event["deviations"][0]["design_said"] == _DEVIATION.design_said
    # The matrix's row source is untouched by the two keys.
    assert [t["id"] for t in event["tasks"]] == ["T-1", "T-2", "T-3"]

    plan_only_led, plan_only_settings = _ledger(tmp_path / "plan-only")
    build_task_gate(plan_only_led, plan_only_settings).func(
        plan(task("T-1")).model_dump_json(), plan_only_led
    )
    plain = next(
        e for e in read_trace(plan_only_led) if e["node"] == "task_gate" and e["phase"] == "exit"
    )
    assert plain["unfinished"] == [] and plain["deviations"] == []


def test_a_plan_only_plan_is_accounted_as_nothing_built(tmp_path: Path) -> None:
    """The default run. Nothing is built by configuration, so every story is `not_built`, the pass
    stopped at the first story, and the account is still written: `run_report` renders the plan-only
    sentence from it and the harness reads the same key on every arm-X run."""
    led, settings = _ledger(tmp_path, story_ids=_THREE_STORIES)
    subject = plan(
        task("T-1", stories=["S-1"]),
        task("T-2", stories=["S-2"]),
        task("T-3", stories=["S-3"]),
        task("T-4"),
    )

    result = build_task_gate(led, settings).func(subject.model_dump_json(), led)

    assert HALT_REASON_KEY not in result
    assert result["implemented"] is False
    account = led[DELIVERY_ACCOUNT_KEY]
    assert account["built"] == 0
    assert account["partial"] == 0
    assert account["not_built"] == 3
    assert account["tasks_done"] == 0 and account["tasks_total"] == 4
    assert account["prefix"] is True
    assert account["stopped_at"] == "S-1"
    assert account["unattributed_tasks"] == ["T-4"], "a task naming no story is counted, not placed"
    assert all(s["reason"] == "" for s in account["stories"]), "a plan-only plan owes no entry"
    event = _delivery_events(led)[0]
    assert event["built"] == 0 and event["not_built"] == 3
    assert event["unattributed_tasks"] == 1, "a count on the event; the ids are in the account"


#
# Edge predicates: one function and its negation.
#


def test_tasks_ready_and_tasks_rejected_are_exact_negations() -> None:
    payloads: list[object] = [
        {"tasks": ["T-1"], "implemented": False, "test_command": None, "unverified": {}},
        {HALT_REASON_KEY: TASKS_REJECTED, "detail": "no task covers R-2"},
        {HALT_REASON_KEY: NOTHING_IMPLEMENTED, "detail": "nothing verified"},
        "the developer wrote prose instead of an artifact",
        "",
    ]
    for payload in payloads:
        state = _state(payload)
        kwargs: dict[str, dict[str, object]] = {"invocation_state": {}}
        traversable = [tasks_ready(state, **kwargs), tasks_rejected(state, **kwargs)]
        assert sum(traversable) == 1, (payload, traversable)


def test_an_unreadable_payload_counts_as_rejected() -> None:
    """A run whose last gate cannot be read must reach a human, not the Executer."""
    for payload in ("prose", "", "a {broken: payload", "{}"):
        assert tasks_rejected(_state(payload), invocation_state={}) is True


def test_a_missing_node_result_counts_as_rejected() -> None:
    """`latest_payload` raises `KeyError`, which an edge predicate must never let escape."""
    assert tasks_rejected(SimpleNamespace(results={}), invocation_state={}) is True
    assert tasks_ready(SimpleNamespace(results={}), invocation_state={}) is False


# --- EARS sub-clause citations ------------------------------------------------


def test_a_task_citing_an_ears_sub_clause_traces_to_its_requirement() -> None:
    """A plan citing an EARS sub-clause is accepted.

    `requirements.md` numbers its requirements `1`..`7`; the Developer cites `1.4`, which is what
    `engineering-implementation-guidelines.md` instructs (`_Requirements: 1.2, 3.1_`) and what
    `guidance/specs/tasks.md` shows (`_Requirements: 1.1, 1.4, 5.2, 5.5_`). Equality would refuse it with
    `task 1 cites unknown requirement 1.4` — over the citation format the product itself asks for.
    """
    validate_task_traceability(plan(task("1", reqs=["1.4"])), ["1"], [])


def test_sub_clause_citations_cover_their_parent_requirement() -> None:
    """Coverage is computed on the resolved requirement, so a plan citing only criteria still covers
    every requirement. Otherwise the second half of the check - every requirement cited by some task -
    would refuse every plan that followed the guidance, one direction after the other."""
    validate_task_traceability(
        plan(task("1", reqs=["1.4", "2.1"]), task("2", reqs=["3.7"])), ["1", "2", "3"], []
    )


def test_a_sub_clause_of_a_requirement_that_does_not_exist_is_still_refused() -> None:
    """The half that must not be loosened, and the message says which requirement is missing.

    Accepting any dotted string would make the traceability check a formality. `9.1` against seven
    requirements is a task tracing to nothing, which is what this gate exists to catch.
    """
    with pytest.raises(
        TaskTraceError, match=r"cites unknown requirement 9\.1 \(no requirement 9\)"
    ):
        validate_task_traceability(plan(task("1", reqs=["9.1"])), ["1", "2"], [])


def test_a_bare_unknown_citation_keeps_its_original_message() -> None:
    """No parenthetical for a citation that is not a sub-clause: there is no bare id to name, and the
    added clause would repeat the citation back at the reader."""
    with pytest.raises(TaskTraceError, match=r"cites unknown requirement R-9$"):
        validate_task_traceability(plan(task("1", reqs=["R-9"])), ["R-1"], [])


def test_a_plan_that_cites_only_some_criteria_of_a_requirement_still_covers_it() -> None:
    """Deliberate, and worth stating: this gate checks that every *requirement* is discharged, not
    that every acceptance criterion has its own task. Criterion-level coverage is what the tests the
    tasks describe are for, and demanding it here would refuse most real plans."""
    validate_task_traceability(plan(task("1", reqs=["1.1"])), ["1"], [])


def test_a_refused_plan_is_kept_so_a_human_can_see_what_was_refused(tmp_path: Path) -> None:
    """A refused plan is kept, not only the refusal.

    `tasks.json` is written on the accept path only, so without this a refused plan would exist only
    inside the exception message quoted in `HALT.md`: a human could read *that* the plan was rejected
    and never *what* was. It is kept under a distinct name, because a rejected plan written as
    `tasks.json` would read as the deliverable.
    """
    led, settings = _ledger(tmp_path, requirement_ids=["1"], story_ids=[])
    gate = build_task_gate(led, settings)

    result = gate.func(plan(task("T1", reqs=["9.9"])).model_dump_json(), led)

    assert result[HALT_REASON_KEY] == TASKS_REJECTED
    kept = json.loads((Path(led["run_dir"]) / REJECTED_PLAN_ARTIFACT).read_text())
    assert [t["id"] for t in kept["tasks"]] == ["T1"]
    # The Developer's Lorekeeper search happened whatever became of its plan, and it is the only
    # record of whether the run was grounded in the organisation's conventions. Losing it with the
    # plan would make `status.md` show the developer row as "not recorded", i.e. never searched.
    trace = [
        json.loads(line) for line in (Path(led["run_dir"]) / "trace.jsonl").read_text().splitlines()
    ]
    assert any(e.get("node") == "guidance" and e.get("role") == "developer" for e in trace)
    assert not (
        Path(led["run_dir"]) / "tasks.json"
    ).exists(), "a refused plan is not the deliverable"
    assert not (Path(led["run_dir"]) / "tasks.md").exists()


def test_a_refused_plan_still_records_its_blast_radius(tmp_path: Path) -> None:
    """The refusal path that keeps the guidance record keeps this one too, and for the same reason:
    the Developer's trace of the change happened whatever became of its plan, and losing it with the
    plan would make `status.md`'s Blast radius row read `**not recorded**` - never traced."""
    led, settings = _ledger(tmp_path, requirement_ids=["1"], story_ids=[])
    gate = build_task_gate(led, settings)

    result = gate.func(plan(task("T1", reqs=["9.9"])).model_dump_json(), led)

    assert result[HALT_REASON_KEY] == TASKS_REJECTED
    events = [e for e in read_trace(led) if e["node"] == BLAST_RADIUS_NODE]
    assert len(events) == 1, events
    assert events[0]["role"] == "developer"
    assert events[0]["artifact"] == "tasks.md"
    assert events[0]["summary"] == BLAST_RADIUS.summary


def test_an_unparseable_payload_leaves_no_rejected_plan_artifact(tmp_path: Path) -> None:
    """There is no artifact to keep when nothing parsed into one, and an empty file would suggest the
    Developer emitted an empty plan. The refusal detail already quotes the payload's head."""
    led, settings = _ledger(tmp_path, requirement_ids=["1"], story_ids=[])
    gate = build_task_gate(led, settings)

    result = gate.func("no artifact here at all", led)

    assert result[HALT_REASON_KEY] == TASKS_REJECTED
    assert not (Path(led["run_dir"]) / REJECTED_PLAN_ARTIFACT).exists()


# --- the tenth halt reason: a fan-out that did not deliver every story it was assigned ------------
#
# The payloads here are
# spelled rather than driven through `DevPool`, because what this file tests is *the gate's reading* of
# that wrapper; `test_dev_pool_node.py` holds the pass that drives the real dispatcher into the real
# gate, which is what shows the two agree about the shape.


def _wrapper(subject: TaskPlan | None, record: dict[str, Any]) -> str:
    """The payload `nodes/dev_pool.DevPool` returns: the merged plan, and the fan-out record beside it.

    `PLAN_KEY` first, exactly as the dispatcher writes it, so a test can never pass on a key order the
    product does not produce.
    """
    wrapper: dict[str, Any] = {}
    if subject is not None:
        wrapper[PLAN_KEY] = json.loads(subject.model_dump_json())
    wrapper[FAN_OUT_KEY] = record
    return json.dumps(wrapper, indent=2)


def _partial(**overrides: Any) -> dict[str, Any]:
    """A fan-out record for a run where one of two children produced nothing."""
    record: dict[str, Any] = {
        "assigned": ["S1", "S2"],
        "wave": ["S1", "S2"],
        "tail": [],
        "produced": ["S1"],
        "missing": ["S2"],
        "complete": False,
        "findings": ["S2: RuntimeError: the provider hung up"],
    }
    record.update(overrides)
    return record


async def test_a_fan_out_that_lost_a_story_is_refused_though_the_surviving_plan_traces(
    tmp_path: Path,
) -> None:
    """**A fan-out that lost a story is refused.**

    One child failed; the merge produced a valid plan for the rest; the surviving stories happen to
    cover every requirement — so every other check of this gate passes, and without this refusal the run
    would **exit 0 with a story silently absent from the plan**.
    """
    led, settings = _ledger(tmp_path, requirement_ids=["R-1"], story_ids=["S1", "S2"])
    surviving = plan(task("S1/1", reqs=["R-1"], stories=["S1"]))

    result = build_task_gate(led, settings).func(_wrapper(surviving, _partial()), led)

    assert HALT_REASON_KEY in result, (
        "a fan-out that lost a story must not be accepted: this plan traces perfectly and describes "
        "one of the two stories the run was paid for"
    )
    assert result[HALT_REASON_KEY] == PARTIAL_FAN_OUT
    assert not (Path(led["run_dir"]) / "tasks.md").exists(), "a refused plan is not the deliverable"
    assert led["task_ids"] == []
    refused = next(e for e in read_trace(led) if e["node"] == "task_gate")
    assert refused["phase"] == "refused" and refused["reason"] == PARTIAL_FAN_OUT


async def test_the_refusal_names_the_missing_story_the_survivors_and_the_childs_failure(
    tmp_path: Path,
) -> None:
    """A reason a human can grep is half of it; the other half is the "Why" they read.

    The three lists are what makes the halt actionable — a run is re-run per story, not per plan — and the
    dispatcher's findings are the only place a child's own failure is written in prose.
    """
    led, settings = _ledger(tmp_path, requirement_ids=["R-1"], story_ids=["S1", "S2"])
    surviving = plan(task("S1/1", reqs=["R-1"], stories=["S1"]))

    result = build_task_gate(led, settings).func(_wrapper(surviving, _partial()), led)

    detail = result["detail"]
    assert "1 of 2 stories came back with a plan" in detail
    assert "- assigned: `S1`, `S2`" in detail
    assert "- produced a plan: `S1`" in detail
    assert "- produced nothing: `S2`" in detail
    assert "RuntimeError: the provider hung up" in detail
    assert "tasks.rejected.json" in detail, "and where the work that did land is"
    assert "trace.jsonl" in detail and "ledger.json" in detail
    # Not a claim that the surviving plans are wrong, because they are not: that distinction is the
    # difference between this reason and `tasks_rejected`, and the detail has to carry it.
    assert "Nothing here says the surviving plans are wrong" in detail


async def test_the_surviving_childrens_plan_is_kept_rather_than_discarded(tmp_path: Path) -> None:
    """**The plan is kept on the one refusal where a valid plan exists.**

    Every other refusal on this path is about a plan the gate would not accept. This one is about a
    correct plan for fewer stories than the run bought — so throwing it away because a peer's child failed
    would discard work already paid for, which is what `_keep_the_rejected_plan` prevents.
    Kept under the rejected name, never as `tasks.json`: a plan for half the stories written under the
    deliverable's name would read as the deliverable.
    """
    led, settings = _ledger(tmp_path, requirement_ids=["R-1"], story_ids=["S1", "S2"])
    surviving = plan(task("S1/1", reqs=["R-1"], stories=["S1"]), task("S1/2", reqs=["R-1"]))

    build_task_gate(led, settings).func(_wrapper(surviving, _partial()), led)

    run_dir = Path(led["run_dir"])
    kept = json.loads((run_dir / REJECTED_PLAN_ARTIFACT).read_text())
    assert [t["id"] for t in kept["tasks"]] == ["S1/1", "S1/2"]
    assert not (run_dir / "tasks.json").exists()
    # And the merged guidance with it, which on a fan-out is N children's Lorekeeper searches folded into
    # one record — the only evidence the run was grounded in the organisation's conventions at all.
    assert any(
        e.get("node") == "guidance" and e.get("role") == "developer" for e in read_trace(led)
    )


async def test_a_fan_out_where_nothing_came_back_is_this_reason_and_not_a_parse_failure(
    tmp_path: Path,
) -> None:
    """The all-children-failed shape.

    `merge_task_plans` refuses an assignment from which no plan came back — `TaskPlan.tasks` is
    `min_length=1`, so there is no honest empty plan — and the dispatcher's payload then carries no
    `tasks` key at any depth. There is no plan to keep on this path, so nothing is kept.
    """
    led, settings = _ledger(tmp_path, requirement_ids=["R-1"], story_ids=["S1", "S2"])
    record = _partial(
        produced=[],
        missing=["S1", "S2"],
        merge_failed=True,
        detail="ValueError: merging needs at least one plan",
        findings=["S1: RuntimeError: hung up", "S2: RuntimeError: hung up"],
    )

    result = build_task_gate(led, settings).func(_wrapper(None, record), led)

    assert result[HALT_REASON_KEY] == PARTIAL_FAN_OUT
    detail = result["detail"]
    assert "no story came back with a usable plan" in detail
    assert "the merge itself could not produce a plan" in detail
    assert "ValueError: merging needs at least one plan" in detail
    assert not (Path(led["run_dir"]) / REJECTED_PLAN_ARTIFACT).exists(), "there was no plan to keep"
    # **The document must not assert a file that is not there.** There is no plan on this shape, so
    # nothing may say one was kept, and nothing may call the surviving plans correct when there are none.
    assert REJECTED_PLAN_ARTIFACT not in detail
    assert "no plan was kept" in detail
    assert "surviving plans are wrong" not in detail


async def test_a_complete_fan_out_is_accepted_exactly_as_a_single_developers_plan_is(
    tmp_path: Path,
) -> None:
    """The other half of the condition, and the one that must not regress.

    A fan-out that delivered every story it assigned is a plan like any other, so the accept payload is
    the same four keys and carries **no** trace of the wrapper. Pinned with `==` for the reason the
    plan-only accept test is: a new top-level key here is a change to what the Executer and the run report
    read.
    """
    led, settings = _ledger(tmp_path, requirement_ids=["R-1"], story_ids=["S1", "S2"])
    merged = plan(task("S1/1", reqs=["R-1"], stories=["S1"]), task("S2/1", reqs=["R-1"]))
    record = _partial(produced=["S1", "S2"], missing=[], complete=True, findings=[])

    result = build_task_gate(led, settings).func(_wrapper(merged, record), led)

    assert result == {
        "tasks": ["S1/1", "S2/1"],
        "implemented": False,
        "test_command": None,
        "unverified": {},
    }
    assert (Path(led["run_dir"]) / "tasks.md").exists()


async def test_a_payload_with_no_fan_out_record_takes_the_path_it_always_took(
    tmp_path: Path,
) -> None:
    """The default run, which is every run with `fan_out_developers` off.

    With the setting off no dispatcher is constructed, so there is no wrapper to find and the sibling
    parse answers `None`. Driven through the same payload the single Developer produces rather than
    through a flag.
    """
    led, settings = _ledger(tmp_path, requirement_ids=["R-1"], story_ids=["S-1"])
    subject = plan(task("T-1", reqs=["R-1"]))

    assert fan_out_record(subject.model_dump_json()) is None
    result = build_task_gate(led, settings).func(subject.model_dump_json(), led)

    assert HALT_REASON_KEY not in result
    assert led["task_ids"] == ["T-1"]


@pytest.mark.parametrize(
    "complete",
    [None, False, "false", "true", 0, 1, [], {}],
    ids=["absent", "false", "str-false", "str-true", "zero", "one", "empty-list", "empty-dict"],
)
async def test_only_a_literal_true_is_read_as_a_complete_fan_out(
    tmp_path: Path, complete: Any
) -> None:
    """`is not True`, and the eight readings that make it the right test rather than a fussy one.

    A record that cannot *say* it completed must not be read as one that did. **Measured against the
    obvious alternative**: with `not fan_out.get(...)` in place of `is not True`, three of these are read as
    a completed fan-out — `1`, `"true"`, and the one worth naming, the **string `"false"`**, which is
    truthy. Each is a dispatcher whose answer this gate could not establish, and on a run that has already
    been paid for that goes to a human. `True` itself is covered by the accept test above; every shape here
    is a refusal.
    """
    led, settings = _ledger(tmp_path, requirement_ids=["R-1"], story_ids=["S1", "S2"])
    merged = plan(task("S1/1", reqs=["R-1"], stories=["S1"]))
    record = _partial()
    if complete is None:
        # Absent rather than null: `FAN_OUT_COMPLETE in record` is what the predicate requires, so an
        # absent key means the wrapper is not recognised at all and the plan is accepted — the one
        # reading that is *not* a refusal, and it is why every `DevPool` path writes the key.
        del record["complete"]
        result = build_task_gate(led, settings).func(_wrapper(merged, record), led)
        assert HALT_REASON_KEY not in result, "no record at all is not a record saying `false`"
        return
    record["complete"] = complete

    result = build_task_gate(led, settings).func(_wrapper(merged, record), led)

    assert result[HALT_REASON_KEY] == PARTIAL_FAN_OUT, complete


def test_the_sibling_parse_ignores_an_object_that_merely_uses_the_name(tmp_path: Path) -> None:
    """`fan_out` alone is not the discriminator; `fan_out` holding an object with `complete` in it is.

    The same reasoning `_is_task_plan` gives about `tasks`, and the same reasoning `extract_json_object`
    exists for: document order must not decide which object is the artifact.
    """
    assert fan_out_record('{"fan_out": true, "tasks": []}') is None
    assert fan_out_record('{"fan_out": "S1, S2 in parallel"}') is None
    assert fan_out_record('{"fan_out": {"width": 2}}') is None, "an object, but not this record"
    assert fan_out_record("the developer fanned out over two stories") is None
    assert fan_out_record('{"fan_out": {"complete": false, "missing": ["S2"]}}') == {
        "complete": False,
        "missing": ["S2"],
    }


def test_the_first_recognised_wrapper_wins_over_a_later_one() -> None:
    """One payload, one dispatcher: the scan takes the first recognised object, as every other parse here
    does. Asserted because the *plan* is `PLAN_KEY`-first inside the wrapper, so a reader could reasonably
    wonder whether the wrapper or its sibling is found first — the wrapper is, because it opens first.
    """
    text = json.dumps({"fan_out": {"complete": False, "missing": ["S2"]}}) + json.dumps(
        {"fan_out": {"complete": True}}
    )
    record = fan_out_record(text)
    assert record is not None and record["complete"] is False


async def test_the_fan_out_refusal_is_reached_before_the_traceability_refusal(
    tmp_path: Path,
) -> None:
    """**Cause before symptom.**

    A lost story usually *also* leaves its requirements uncovered, so the same run would be refused by
    `validate_task_traceability` with `tasks_rejected` and the message `no task covers requirement(s):
    R-2` — true, and an account of the symptom. The fan-out record is the account of the cause, and it is
    the one that tells a human what to re-run. So the sibling parse is read first.

    What that costs, and it is stated rather than hidden: a human refused for this reason is not told that
    the surviving plan would have failed traceability too. `tasks.rejected.json` holds the plan and
    `trace.jsonl` holds the record, so nothing is unavailable — but nothing computes it either.
    """
    led, settings = _ledger(tmp_path, requirement_ids=["R-1", "R-2"], story_ids=["S1", "S2"])
    surviving = plan(task("S1/1", reqs=["R-1"], stories=["S1"]))

    result = build_task_gate(led, settings).func(_wrapper(surviving, _partial()), led)

    assert result[HALT_REASON_KEY] == PARTIAL_FAN_OUT
    assert (
        "R-2" not in result["detail"]
    ), "the coverage gap is the symptom; it is not what is reported"


async def test_an_implementing_run_says_the_workspace_is_a_partial_tree(tmp_path: Path) -> None:
    """The clause that only an implementing run earns, because a plan-only Developer has no write tool.

    It is the grounds for making this a halt at all — "a partly-written workspace is not a
    deliverable" — so the document has to say that is what is on disk. On a plan-only run the same
    sentence would be false.
    """
    led, settings = _ledger(tmp_path, implement_code=True, story_ids=["S1", "S2"])
    surviving = plan(task("S1/1", reqs=["R-1"], stories=["S1"]))

    implementing = build_task_gate(led, settings).func(_wrapper(surviving, _partial()), led)

    plain_led, plain_settings = _ledger(tmp_path / "plain", story_ids=["S1", "S2"])
    plain = build_task_gate(plain_led, plain_settings).func(
        _wrapper(surviving, _partial()), plain_led
    )

    assert "partial** tree" in implementing["detail"]
    assert "no build ran" in implementing["detail"]
    assert "workspace" not in plain["detail"], "nothing was written, so nothing is claimed about it"


async def test_the_new_reason_routes_to_escalate_like_every_other_gate_refusal(
    tmp_path: Path,
) -> None:
    """No new edge, and the pair still exhaustive and mutually exclusive.

    `tasks_rejected` is the one edge out of this gate for all three of its reasons — `escalate` tells them
    apart by the `halt_reason` key, so routing needs one bit and the human still gets the specific reason.
    Asked the way `Graph.should_traverse` asks, off a state rather than a string.
    """
    led, settings = _ledger(tmp_path, requirement_ids=["R-1"], story_ids=["S1", "S2"])
    surviving = plan(task("S1/1", reqs=["R-1"], stories=["S1"]))

    result = build_task_gate(led, settings).func(_wrapper(surviving, _partial()), led)
    state = _state(result)

    assert tasks_rejected(state, invocation_state={}) is True
    assert tasks_ready(state, invocation_state={}) is False


async def test_a_story_that_was_never_assigned_is_reported_as_that_and_not_as_a_failure(
    tmp_path: Path,
) -> None:
    """The shape where every assigned story succeeded and the design still is not delivered.

    A duplicate `UserStory.id` leaves one story in no slice, so `produced` and `assigned` agree, `missing`
    is empty, and `declared` is the only field that says anything is wrong. Without its own branch the
    detail would open "2 of 2 stories came back with a plan" and list "produced nothing: —" under a halt,
    which reads as a bug in the halt rather than as what happened.
    """
    led, settings = _ledger(tmp_path, requirement_ids=["R-1"], story_ids=["S1", "S2"])
    merged = plan(task("S1/1", reqs=["R-1"], stories=["S1"]))
    record = _partial(
        produced=["S1", "S2"],
        missing=[],
        declared=3,
        findings=["story id 'S1' is declared more than once"],
    )

    result = build_task_gate(led, settings).func(_wrapper(merged, record), led)

    assert result[HALT_REASON_KEY] == PARTIAL_FAN_OUT
    detail = result["detail"]
    assert "every story it could assign came back with a plan" in detail
    assert "the design declares 3" in detail
    assert "2 could be assigned" in detail
    assert "produced nothing" not in detail, "nothing failed, so nothing is listed as having failed"


def test_a_record_whose_numbers_do_not_say_why_declines_to_invent_a_reason() -> None:
    """A record with nothing missing and no usable `declared` count names no unassigned story.

    The branch that states a story could not be assigned reads `declared` for the count. With `declared`
    absent that would render "the design declares **None** stories ... so the stories nobody was given are
    in no slice" - a claim about a story that does not exist.

    Unreachable from `DevPool`, because a record with nothing missing and nothing unassigned reports
    `complete: True` and is never refused. Reachable from a foreign, older or hand-made payload, so a
    fourth branch declines instead. `status.md`'s build line is the precedent: five of its
    eight states exist so the report can decline to claim.
    """
    detail = _partial_fan_out_detail(
        {"assigned": ["S1"], "produced": ["S1"], "missing": [], "findings": ["something odd"]},
        implementing=False,
    )

    assert "None" not in detail
    assert (
        "nobody was given" not in detail
    ), "no story was un-assigned, so none may be described as one"
    assert "could not be assigned" not in detail
    # **The paragraph below the lists must not reinstate the claim**: "a correct plan for fewer stories
    # than the design has … as though the missing stories had never been planned" names a set this branch
    # has just said it cannot identify.
    assert "fewer stories than the design has" not in detail
    assert "had never been planned" not in detail
    assert "which of them is absent" in detail, "and it still declines to blame the survivors"
    # What it says instead: that the record does not account for itself, and where to look.
    assert "does not say which" in detail
    assert (
        "something odd" in detail
    ), "the dispatcher's findings are still the best account there is"


def test_a_boolean_is_not_read_as_a_story_count() -> None:
    """`isinstance(True, int)` is `True`, which is why `activity.usage_counts` excludes `bool` explicitly.

    Without that exclusion `declared: true` renders "the design declares **True** story" and computes an
    un-assigned count from `True - len(assigned)`.

    **`assigned` is empty on purpose.** With one
    assigned story `True - 1` is `0`, so the branch would decline for arithmetic reasons and the test
    would pass whether or not `bool` is excluded.
    An empty assignment is the only shape in which a boolean count yields a non-zero
    difference, so it is the only shape that tests the exclusion at all. That makes the record internally
    inconsistent, which is exactly what this function is built to survive.
    """
    detail = _partial_fan_out_detail(
        {"assigned": [], "produced": ["S1"], "missing": [], "declared": True},
        implementing=False,
    )

    assert "True" not in detail
    assert "does not say which" in detail, "a boolean count is no count, so this declines too"


def test_the_detail_survives_a_record_whose_types_came_from_anywhere() -> None:
    """This runs while a halt is being composed, so a `TypeError` here would replace the reason the run
    stopped. The record arrives through JSON and nothing guarantees its shapes."""
    for record in (
        {},
        {"assigned": "S1", "produced": None, "missing": 7, "findings": {"a": 1}},
        {"assigned": [None, 1, {"a": 2}], "missing": [["S2"]], "findings": [None]},
        {"detail": 12, "merge_failed": "yes"},
        # `declared` in every shape a JSON document can carry it, because it is the one field this
        # function does arithmetic on.
        {"produced": ["S1"], "declared": None},
        {"produced": ["S1"], "declared": "3"},
        {"produced": ["S1"], "declared": -1},
        {"produced": ["S1"], "declared": 3.5},
        {"produced": ["S1"], "assigned": ["S1", "S2"], "declared": 1},
    ):
        for implementing in (True, False):
            detail = _partial_fan_out_detail(record, implementing=implementing)
            assert detail.strip(), record
