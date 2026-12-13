"""`nodes/terminal.py`: the two ways a run ends, and the matrix neither of them narrates.

Each role runs exactly once, so there is no review loop for either artifact to report on. What a reader
of a single-pass halt needs is whether the run was even configured to write code, because a plan-only
run halting with no workspace diff is expected rather than a second failure to investigate.

Every matrix assertion below is built from a hand-written `trace.jsonl`, which is the point: the
traceability chain is computed from the trace log and nothing else, so a matrix an agent narrated
could not pass these tests even if it agreed with them.
"""

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from strands.multiagent.base import Status

from autonomous_agent.activity import USAGE_KEY
from autonomous_agent.config import Settings
from autonomous_agent.grounding.blast_radius import BLAST_RADIUS_NODE
from autonomous_agent.grounding.guidance import ROLE_GUIDANCE
from autonomous_agent.ledger import RunLedger, append_trace, new_run, read_trace, write_artifact
from autonomous_agent.nodes.base import payload_of
from autonomous_agent.nodes.delivery import (
    BUILT,
    DELIVERY_ACCOUNT_KEY,
    NOT_BUILT,
    PARTIAL,
    DeliveryAccount,
    StoryVerdict,
)
from autonomous_agent.nodes.terminal import (
    _GREEN_IS_NOT_ACCEPTANCE_NOTE,
    _HALT_CLOSING_CLAIM,
    _HALT_RUN_LINE,
    BLAST_RADIUS_HEADING,
    BLOCKED_REQUIREMENTS,
    COMPLETENESS_CHECK_FAILED,
    COMPLETENESS_CHECKED,
    COMPLETENESS_EXECUTED_TRUNCATED,
    COMPLETENESS_SHAPE_UNREADABLE,
    COMPLETENESS_UNCHECKED_PHASE,
    COMPLETENESS_UNKNOWN_NODE,
    DELIVERY_HEADING,
    DESIGN_REJECTED,
    EARLIER_HALT_HEADING,
    EARLIER_HALT_PHASE,
    GAP_MISSING_PREDECESSOR,
    GAP_MISSING_SUCCESSOR,
    GAP_NOTHING_RAN,
    GRAPH_NOT_COMPLETED,
    HALT_DOCUMENT,
    KEPT_THROUGH_COMPLETION,
    LEDGER_ATTEMPT_KEYS,
    LEDGER_BUILD_STATE,
    LEDGER_REPORT_EARLIER_HALT,
    LEDGER_REPORT_WRITTEN,
    MALFORMED_PAYLOAD,
    NEVER_RAN_PHASE,
    NODE_NEVER_RAN,
    NOTHING_IMPLEMENTED,
    OVERLAP_KEY,
    PARTIAL_FAN_OUT,
    PIPELINE_ERROR,
    RESEARCH_HEADING,
    RUN_CANCELLED,
    STATUS_DOCUMENT,
    STOP_LIMIT,
    STOP_NODE_FAILURE,
    STOP_UNCLASSIFIED,
    STOP_UNEXPECTED_STATUS,
    SUCCESS_TEST_NOT_STATED,
    SUCCESS_TESTS_HEADING,
    SUPERSEDE_ABSENT,
    SUPERSEDE_FAILED,
    SUPERSEDE_KEPT,
    SUPERSEDE_MOVED,
    SUPERSEDE_NOT_A_FILE,
    SUPERSEDE_OUTCOMES,
    SUPERSEDE_UNKNOWN,
    SUPERSEDE_UNRECOGNISED,
    SUPERSEDED_BY_COMPLETION,
    SUPERSEDED_HALT,
    TASKS_REJECTED,
    TERMINAL_ARTIFACT_UNKNOWN,
    TERMINAL_ARTIFACTS,
    TOKENS_HEADING,
    UNREADABLE_STATUS,
    VERBOSITY_HEADING,
    VERBOSITY_KEY,
    NodeGap,
    _delivery_headline,
    _earlier_halt_reason,
    _matrix_table,
    build_escalate,
    build_run_report,
    graph_completeness,
    graph_outcome,
    graph_shape,
    halt_body,
    halt_reason_written,
    record_unchecked_completeness,
    supersede_earlier_halt,
    terminal_artifact_written,
    traceability_matrix,
    uncovered_requirements,
    write_cancellation_halt,
    write_incomplete_halt,
    write_never_ran_halt,
    write_pipeline_halt,
)

# The recorded corpus, read through the one module allowed to touch it: the last test in this file
# sweeps every real `trace.jsonl`, and the sweep skips by itself only when the checkout holds no run
# directory at all, so the test carries no runs path and no `pytest.skip` of its own.
from tests.harness.recorded_runs import measure, sweep, sweep_traces


def _ledger(tmp_path: Path, *, implement_code: bool = False) -> RunLedger:
    return new_run(
        Settings.from_env(
            {
                "LOREKEEPER_PYTHON": "/x",
                "AA_RUNS_DIR": str(tmp_path),
                "AA_IMPLEMENT_CODE": "1" if implement_code else "0",
            }
        ),
        "r1",
    )


def _req_gate(led: RunLedger, *requirement_ids: str) -> None:
    append_trace(
        led,
        {
            "node": "req_gate",
            "phase": "exit",
            "status": "validated",
            "requirement_ids": list(requirement_ids),
        },
    )


def _design_gate(
    led: RunLedger, stories: dict[str, list[str]], *, evidence_findings: list[str] | None = None
) -> None:
    event: dict[str, object] = {
        "node": "design_gate",
        "phase": "exit",
        "stories": stories,
        "review_time_verifications": {},
    }
    # The gate's evidence findings, as it dumps them onto its exit event. `None` leaves
    # the key absent, the shape of a trace that carries no such key.
    if evidence_findings is not None:
        event["evidence_findings"] = evidence_findings
    append_trace(led, event)


def _task_gate(
    led: RunLedger,
    tasks: list[dict[str, object]],
    *,
    implemented: bool = False,
    implementation: dict[str, object] | None = None,
    unverified: dict[str, str] | None = None,
    deviations: list[dict[str, object]] | None = None,
) -> None:
    append_trace(
        led,
        {
            "node": "task_gate",
            "phase": "exit",
            "tasks": tasks,
            "implemented": implemented,
            "implementation": implementation,
            "unverified": unverified or {},
            # The Developer's `deviations`, as `task_gate` dumps them onto its exit event;
            # the report reads them from here and from nowhere else.
            "deviations": deviations or [],
        },
    )


def _guidance(led: RunLedger, role: str, **overrides: object) -> None:
    event: dict[str, object] = {
        "node": "guidance",
        "phase": "exit",
        "role": role,
        "artifact": ROLE_GUIDANCE[role].artifact,
        "queries": ["q"],
        "sources": ["wiki@main::Standards"],
        "fallback_used": False,
        "fallback_file": None,
        "summary": "s",
        "findings": [],
    }
    event.update(overrides)
    append_trace(led, event)


def _impact(
    component: str,
    *,
    service: str = "catalog",
    effect: str = "the response shape changes",
    repaired_by: str = "S2",
) -> dict[str, object]:
    """One `Impact.model_dump()` as `record_blast_radius` writes it into the event."""
    return {
        "component": component,
        "service": service,
        "files": ["api/reviews.py"],
        "effect": effect,
        "repaired_by": repaired_by,
    }


def _blast_radius(led: RunLedger, role: str, **overrides: object) -> None:
    """One `blast_radius` exit event, in the shape `grounding.blast_radius.record_blast_radius` writes
    — including the empty artifact name it records for a labelled role, which the report must not
    depend on."""
    guidance = ROLE_GUIDANCE.get(role)
    event: dict[str, object] = {
        "node": BLAST_RADIUS_NODE,
        "phase": "exit",
        "role": role,
        "artifact": guidance.artifact if guidance is not None else "",
        "changed": ["reviews::app.store.create"],
        "traced": ["reviews::app.store.create"],
        "impacts": [_impact("catalog::api.reviews.list_reviews")],
        "summary": "s",
        "findings": [],
    }
    event.update(overrides)
    append_trace(led, event)


def _blast_radius_section_of(status: str) -> str:
    """The text between the section's heading and the next one, so an assertion about "no bullets"
    is about this section and not about the whole report. The next one is `## Research`."""
    start = status.index(BLAST_RADIUS_HEADING)
    end = status.index(RESEARCH_HEADING, start)
    return status[start:end]


def _task(
    tid: str,
    title: str,
    *,
    reqs: list[str] | None = None,
    stories: list[str] | None = None,
    done: bool = False,
    optional: bool = False,
) -> dict[str, object]:
    return {
        "id": tid,
        "title": title,
        "requirement_ids": reqs or ["R1"],
        "story_ids": stories or [],
        "done": done,
        "optional": optional,
    }


#
# The traceability matrix. One row per task, because the task is the unit a reader checks.
#


def test_a_plan_only_run_reads_planned_on_every_row(tmp_path: Path) -> None:
    """The expected output of the default configuration rather than a failure: implementing code is
    off by default, and such a run's deliverable is the three documents."""
    led = _ledger(tmp_path)
    _req_gate(led, "R1", "R2")
    _design_gate(led, {"S1": ["R1"], "S2": ["R2"]})
    _task_gate(
        led,
        [
            _task("T1", "Add endpoint", reqs=["R1"], stories=["S1"]),
            _task("T2", "Add the tests", reqs=["R2"], stories=["S2"], optional=True),
        ],
    )

    assert traceability_matrix(led) == [
        {
            "requirement_ids": ["R1"],
            "task_id": "T1",
            "title": "Add endpoint",
            "story_ids": ["S1"],
            "status": "planned",
        },
        {
            "requirement_ids": ["R2"],
            "task_id": "T2",
            "title": "Add the tests",
            "story_ids": ["S2"],
            "status": "planned (optional)",
        },
    ]


def test_an_implemented_run_reads_done_and_keeps_the_optional_marker(tmp_path: Path) -> None:
    """`done` comes from the checkbox `task_gate` recorded, which `TaskPlan` only permits when an
    `Implementation` was attached — so it cannot be ticked by a plan that implemented nothing. The
    optional marker is carried through because a task flagged optional is one a human may drop."""
    led = _ledger(tmp_path, implement_code=True)
    _req_gate(led, "R1")
    _design_gate(led, {"S1": ["R1"]})
    _task_gate(
        led,
        [
            _task("T1", "Add endpoint", stories=["S1"], done=True),
            _task("T2", "Add a benchmark", optional=True),
        ],
        implemented=True,
        implementation={
            "requirement_ids": ["R1"],
            "files_added": ["src/a.py"],
            "files_modified": [],
            "tests_added": ["tests/test_a.py"],
            "test_command": "pytest -q",
        },
    )

    assert [row["status"] for row in traceability_matrix(led)] == ["done", "planned (optional)"]


def test_the_matrix_is_empty_when_no_gate_recorded_anything(tmp_path: Path) -> None:
    """A run that never reached `task_gate` has no rows, and that must not be an exception: `escalate`
    is on the path every failure takes."""
    assert traceability_matrix(_ledger(tmp_path)) == []


def test_a_rows_requirement_ids_are_the_tasks_own_citation_and_nothing_more(tmp_path: Path) -> None:
    """A task's stories are deliberately *not* folded into its row: the row records what the task
    claimed to serve, and quietly widening that claim would make the table agree with itself by
    construction."""
    led = _ledger(tmp_path)
    _req_gate(led, "R1", "R2")
    _design_gate(led, {"S1": ["R1", "R2"]})
    _task_gate(led, [_task("T1", "Add endpoint", reqs=["R1"], stories=["S1"])])

    assert traceability_matrix(led)[0]["requirement_ids"] == ["R1"]


def test_the_matrix_table_header_and_the_task_cell(tmp_path: Path) -> None:
    """Id and title in one cell: the id is what `tasks.md` traces on, and the title is the only thing
    that makes a row readable without opening `tasks.md`. Two columns would push Story and Status off
    the width a terminal renders."""
    led = _ledger(tmp_path)
    _req_gate(led, "R1")
    _design_gate(led, {"S1": ["R1"]})
    _task_gate(led, [_task("T1", "Add endpoint", stories=["S1"])])

    table = _matrix_table(traceability_matrix(led))

    assert "| Requirement | Task | Story | Status |" in table
    assert "| R1 | T1 — Add endpoint | S1 | planned |" in table


def test_a_task_with_no_story_renders_an_em_dash_rather_than_an_empty_cell(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    _req_gate(led, "R1")
    _task_gate(led, [_task("T1", "Wire the config")])
    assert "| R1 | T1 — Wire the config | — | planned |" in _matrix_table(traceability_matrix(led))


#
# Coverage in the other direction, which the matrix alone cannot show.
#


def test_a_requirement_no_task_reached_is_reported(tmp_path: Path) -> None:
    """The matrix has one row per task, so a requirement nothing was planned for produces no row and
    the table looks complete. That is the failure this pipeline is scored on, so it is stated."""
    led = _ledger(tmp_path)
    _req_gate(led, "R1", "R2", "R3")
    _design_gate(led, {"S1": ["R1"]})
    _task_gate(led, [_task("T1", "Add endpoint", reqs=["R1"])])

    assert uncovered_requirements(led) == ["R2", "R3"]


def test_coverage_is_widened_through_the_story_a_task_cites(tmp_path: Path) -> None:
    """A task that says it builds `S1` has discharged the requirements `S1` exists for, and demanding
    that it also restate them would report a bookkeeping gap as a coverage gap. Widening is safe here
    in a way it is not in the rows, because it only ever *removes* names from a list of worries."""
    led = _ledger(tmp_path)
    _req_gate(led, "R1", "R2")
    _design_gate(led, {"S1": ["R1", "R2"]})
    _task_gate(led, [_task("T1", "Build S1", reqs=["R1"], stories=["S1"])])

    assert uncovered_requirements(led) == []
    assert traceability_matrix(led)[0]["requirement_ids"] == ["R1"], "the row is not widened"


def test_uncovered_requirements_keeps_the_order_the_requirements_were_made_in(
    tmp_path: Path,
) -> None:
    led = _ledger(tmp_path)
    _req_gate(led, "R3", "R1", "R2")
    _task_gate(led, [_task("T1", "Add endpoint", reqs=["R1"])])
    assert uncovered_requirements(led) == ["R3", "R2"]


#
# `escalate`. The gate that made the decision is the thing that names it.
#


async def test_an_explicit_halt_reason_wins_over_everything_else(tmp_path: Path) -> None:
    """`escalate` does not re-derive the reason by sniffing the payload's shape: that would be a second
    implementation of every gate's decision — one that could disagree with the gate, so that a
    payload could route to `escalate` on one gate's condition and be described under another's."""
    led = _ledger(tmp_path)
    payload = json.dumps(
        {
            "halt_reason": DESIGN_REJECTED,
            "detail": "no story covers requirement(s): R-2",
            # A `status` that the blocked-RequirementSet branch would otherwise claim.
            "status": "blocked",
            "blocked_reason": "this must not be the reason reported",
        }
    )
    result = await build_escalate(led).invoke_async(payload, led)

    halt = (Path(led["run_dir"]) / "HALT.md").read_text()
    assert f"# Run halted — {DESIGN_REJECTED}" in halt
    assert "no story covers requirement(s): R-2" in halt
    assert "this must not be the reason reported" not in halt
    assert json.loads(payload_of(result.results["escalate"])) == {
        "halted": True,
        "reason": DESIGN_REJECTED,
    }
    assert next(e for e in read_trace(led) if e["node"] == "escalate")["reason"] == DESIGN_REJECTED


async def test_a_blocked_requirement_set_is_named_without_carrying_a_halt_reason(
    tmp_path: Path,
) -> None:
    """The Business Agent's own artifact reaches this node directly — `req_gate` passes the validated
    artifact through — so a blocked set has no `halt_reason` to carry and nothing else can name it.
    """
    led = _ledger(tmp_path)
    payload = json.dumps(
        {
            "status": "blocked",
            "blocked_reason": "the prompt asks for two incompatible behaviours",
            "requirements": [],
        }
    )
    await build_escalate(led).invoke_async(payload, led)

    halt = (Path(led["run_dir"]) / "HALT.md").read_text()
    assert BLOCKED_REQUIREMENTS in halt
    assert "two incompatible behaviours" in halt


async def test_garbage_falls_through_to_malformed_payload_with_the_raw_text(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    await build_escalate(led).invoke_async("result: {not valid json}", led)
    halt = (Path(led["run_dir"]) / "HALT.md").read_text()
    assert MALFORMED_PAYLOAD in halt
    assert "not valid json" in halt


async def test_an_empty_object_is_malformed_rather_than_silently_reasonless(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    await build_escalate(led).invoke_async("{}", led)
    assert MALFORMED_PAYLOAD in (Path(led["run_dir"]) / "HALT.md").read_text()


async def test_a_long_payload_is_truncated_so_the_halt_stays_readable(tmp_path: Path) -> None:
    """It may be a whole model turn, and a `HALT.md` a human will not read is as good as none."""
    led = _ledger(tmp_path)
    await build_escalate(led).invoke_async("x" * 900, led)
    halt = (Path(led["run_dir"]) / "HALT.md").read_text()
    assert "..." in halt
    assert "x" * 600 not in halt


async def test_nothing_implemented_appends_the_path_findings(tmp_path: Path) -> None:
    """The one piece of context the gate's own `detail` may not repeat, and the one a human needs when
    the halt is about work that was supposed to land: which reported paths were not there."""
    led = _ledger(tmp_path, implement_code=True)
    led["unverified"] = {
        "src/imagined.py": "not a file inside the run workspace",
        "t/Old.java": "reported in tests_added but this run did not change it",
    }
    payload = json.dumps(
        {"halt_reason": NOTHING_IMPLEMENTED, "detail": "not one of the paths it reports checks out"}
    )
    await build_escalate(led).invoke_async(payload, led)

    halt = (Path(led["run_dir"]) / "HALT.md").read_text()
    assert "not one of the paths it reports checks out" in halt
    assert "`src/imagined.py` — not a file inside the run workspace" in halt
    assert "`t/Old.java` — reported in tests_added" in halt
    assert "findings about the report, not errors found in the code" in halt


async def test_tasks_rejected_also_gets_the_path_findings(tmp_path: Path) -> None:
    """Both of `task_gate`'s reasons leave by the same edge, so both need the findings: a plan refused
    for its traceability may still have reported paths a human should know did not check out."""
    led = _ledger(tmp_path)
    led["unverified"] = {"src/imagined.py": "not a file inside the run workspace"}
    await build_escalate(led).invoke_async(json.dumps({"halt_reason": TASKS_REJECTED}), led)

    halt = (Path(led["run_dir"]) / "HALT.md").read_text()
    assert TASKS_REJECTED in halt
    assert "`src/imagined.py` — not a file inside the run workspace" in halt


async def test_a_refusal_with_no_explanation_at_all_still_says_something(tmp_path: Path) -> None:
    """A `HALT.md` whose "Why" section is empty tells a human nothing, which is the one thing
    escalation cannot afford. The findings, when there are any, are the explanation; when there are
    none this sentence is."""
    led = _ledger(tmp_path)
    led["unverified"] = {}
    await build_escalate(led).invoke_async(json.dumps({"halt_reason": NOTHING_IMPLEMENTED}), led)

    halt = (Path(led["run_dir"]) / "HALT.md").read_text()
    assert "The gate refused without an explanation" in halt
    assert "`trace.jsonl` has its exit event" in halt


async def test_findings_are_read_from_the_invocation_state_when_it_has_them(tmp_path: Path) -> None:
    """`cli` hands the ledger to Strands as `invocation_state`, so the two are usually the same
    object — but a resumed run is driven from a rehydrated checkpoint."""
    led = _ledger(tmp_path)
    state = dict(led)
    state["unverified"] = {"from/state.py": "not a file inside the run workspace"}
    await build_escalate(led).invoke_async(json.dumps({"halt_reason": NOTHING_IMPLEMENTED}), state)
    assert "from/state.py" in (Path(led["run_dir"]) / "HALT.md").read_text()


#
# `halt_body`. The header line, and an artifact trail that never points at a file nobody wrote.
#


def test_the_halt_header_reports_the_run_and_whether_it_was_implementing_code(
    tmp_path: Path,
) -> None:
    """The header says whether the run writes code: a plan-only run halting
    with no workspace diff is expected rather than a second failure to investigate."""
    planning = _ledger(tmp_path / "plan")
    implementing = _ledger(tmp_path / "impl", implement_code=True)

    plan_body = halt_body(planning, DESIGN_REJECTED, "because")
    impl_body = halt_body(implementing, NOTHING_IMPLEMENTED, "because")

    assert "**Implementing code:** no (plan only)" in plan_body
    assert "**Implementing code:** yes" in impl_body
    assert "**Run:** `r1`" in plan_body
    assert f"**Execution artifacts:** `{planning['artifacts_dir']}`" in plan_body
    assert "iteration" not in plan_body.lower()
    assert plan_body.startswith(f"# Run halted — {DESIGN_REJECTED}")
    assert "## Why\n\nbecause" in plan_body
    assert "## Artifact trail" in plan_body
    assert "Nothing proceeded on a guess." in plan_body


def test_a_ledger_with_no_artifacts_dir_can_still_halt(tmp_path: Path) -> None:
    """A ledger rehydrated from before that field existed must still be able to halt, and this
    function is on the path every failure takes."""
    led = _ledger(tmp_path)
    del led["artifacts_dir"]
    assert "**Execution artifacts:** `(not recorded)`" in halt_body(led, DESIGN_REJECTED, "because")


def test_the_artifact_trail_names_only_what_was_written(tmp_path: Path) -> None:
    """A blocked-requirements halt happens before there is a design, and telling a human to look at a
    `design.md` that was never written wastes the one thing escalation is for."""
    led = _ledger(tmp_path)
    write_artifact(led, "requirements.md", "# Requirements\n")
    write_artifact(led, "requirements.json", "{}")
    append_trace(led, {"node": "req_gate", "phase": "exit"})

    body = halt_body(led, BLOCKED_REQUIREMENTS, "because")

    assert "- requirements: `requirements.md`" in body
    assert "- requirements (structured): `requirements.json`" in body
    assert "- trace: `trace.jsonl`" in body
    assert "design.md" not in body
    assert "tasks.md" not in body
    assert "implementation.json" not in body
    assert "diff.patch" not in body


def test_an_empty_artifact_trail_says_so_rather_than_leaving_a_gap(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    assert "(nothing was written before the run stopped)" in halt_body(led, MALFORMED_PAYLOAD, "x")


#
# The run-level backstop.
#


def test_write_pipeline_halt_turns_an_unrouted_exception_into_a_halt(tmp_path: Path) -> None:
    """The spec's hard floor is that a run either completes or halts with a human-readable
    explanation. Every *known* failure has a routed exit; an unhandled exception must not surface as a
    bare traceback with no `HALT.md` at all."""
    led = _ledger(tmp_path)

    reason = write_pipeline_halt(led, RuntimeError("bedrock threw a 500"))

    assert reason == PIPELINE_ERROR
    halt = (Path(led["run_dir"]) / "HALT.md").read_text()
    assert f"# Run halted — {PIPELINE_ERROR}" in halt
    assert "unhandled `RuntimeError`" in halt
    assert "bedrock threw a 500" in halt
    assert "not a decision the pipeline could make" in halt
    event = next(e for e in read_trace(led) if e["node"] == "pipeline")
    assert event["phase"] == "error"
    assert event["reason"] == PIPELINE_ERROR
    assert event["error"] == "RuntimeError: bedrock threw a 500"


#
# The cancellation halt, and the exactly-one check.
#
# The entry-point behaviour — catching the cancellation, re-raising it bare, and the two orders the
# exactly-one check has to survive — is driven end to end in `tests/integration/test_cli.py`. What is
# asserted here is the writer's own contract: the reason it names, the two things it refuses to
# overwrite, and its inability to raise. That last one is the reason this half is unit-tested at all:
# the function is called from inside an `except asyncio.CancelledError:` handler that is unwinding, and
# an exception escaping it would replace the cancellation with a second failure.
#


def test_a_cancelled_run_halts_with_its_own_reason_and_keeps_the_work_findable(
    tmp_path: Path,
) -> None:
    """The halt a cancelled run gets, and the two things it must say about work already on disk."""
    led = _ledger(tmp_path)
    write_artifact(led, "requirements.md", "# Requirements\n")

    reason = write_cancellation_halt(led, asyncio.CancelledError())

    assert reason == RUN_CANCELLED
    halt = (Path(led["run_dir"]) / "HALT.md").read_text()
    assert halt.startswith(f"# Run halted — {RUN_CANCELLED}")
    assert "cancelled from outside" in halt
    assert "`CancelledError` was raised into the awaiting frame" in halt
    assert "Nothing in the pipeline decided this" in halt, (
        "the reason exists because `pipeline_error`'s prose calls what it reports a defect in the "
        "pipeline or an infrastructure failure, and a cancelled run is neither"
    )
    assert "- requirements: `requirements.md`" in halt, "the deliverable it did produce is findable"
    assert "statement that any requirement was met" in halt, (
        "a document produced is not a document accepted, and nothing in this pipeline checks that a "
        "requirement was met — cancelled or not"
    )
    event = next(e for e in read_trace(led) if e["phase"] == "cancelled")
    assert (event["node"], event["reason"]) == ("pipeline", RUN_CANCELLED)
    assert event["error"] == "CancelledError"
    assert event["absorbed"] is False
    assert event["halt"] == "written"
    assert event["existing"] is None


def test_an_empty_message_is_not_quoted_as_a_lost_one(tmp_path: Path) -> None:
    """`str(CancelledError())` is the empty string on the common path.

    A fenced empty block reads as a message that went missing, which is worse than saying nothing: the
    quote is included only when there is something to quote. Both branches are asserted here because the
    formatting is the only part of this document a reader cannot check against anything else.
    """
    led = _ledger(tmp_path)
    write_cancellation_halt(led, asyncio.CancelledError())
    assert "```" not in (Path(led["run_dir"]) / "HALT.md").read_text()

    (Path(led["run_dir"]) / "HALT.md").unlink()
    write_cancellation_halt(led, asyncio.CancelledError("the trial cap fired at 3900s"))
    assert (
        "```\nthe trial cap fired at 3900s\n```" in (Path(led["run_dir"]) / "HALT.md").read_text()
    )


def test_an_absorbed_cancellation_says_the_graph_reported_a_run_that_had_not_finished(
    tmp_path: Path,
) -> None:
    """The second shape, and the one whose prose has to carry the whole finding.

    There is no exception to name here: the SDK swallowed it and handed back a result. What the reader
    needs is that the graph *said* it had finished and the run had not — otherwise the natural reading of
    a `run_cancelled` halt in a directory the graph called COMPLETED is that the halt is the mistake.

    The document is written only about what is known here (the graph said it finished; the run did
    not): it does not claim that a `status.md` would otherwise report a completed run, because a terminal
    node usually ran and this write *declines*. The absent claim is asserted below.
    """
    led = _ledger(tmp_path)

    reason = write_cancellation_halt(led, None, absorbed=True)

    assert reason == RUN_CANCELLED
    halt = (Path(led["run_dir"]) / "HALT.md").read_text()
    assert "absorbed somewhere below the entry point" in halt
    assert "claiming a completed run for a cancelled one" not in halt, (
        "the halt may not claim it prevented a `status.md` it usually declines in favour of; "
        "`tests/integration/test_cli.py` drives the declining route"
    )
    assert "(nothing was written before the run stopped)" in halt, (
        "the artifact trail still renders when the run produced nothing, which is the shape a "
        "cancellation early in a run leaves behind"
    )
    event = next(e for e in read_trace(led) if e["phase"] == "cancelled")
    assert event["absorbed"] is True
    assert event["error"] is None, "there was no exception object to name, and null says so"


@pytest.mark.parametrize("existing", TERMINAL_ARTIFACTS)
def test_a_cancellation_never_overwrites_a_terminal_artifact(tmp_path: Path, existing: str) -> None:
    """Exactly one terminal artifact, and the one that is there is the one that is true.

    Parametrised over both names because the two cases are wrong in different ways. Replacing
    `status.md` would lose a *finished* run's whole report; replacing `escalate`'s `HALT.md` would lose a
    precise routed reason — the gate's own explanation, which nothing can reconstruct — and swap it for
    the vaguest of the seven. Both are worse than a missing document.
    """
    led = _ledger(tmp_path)
    write_artifact(led, existing, "the original")

    assert write_cancellation_halt(led, asyncio.CancelledError()) is None
    assert (Path(led["run_dir"]) / existing).read_text() == "the original"
    event = next(e for e in read_trace(led) if e["phase"] == "cancelled")
    assert event["halt"] == "declined"
    assert event["existing"] == existing, (
        "`declined` and `failed` are indistinguishable on disk and mean opposite things, so the trace "
        "names which artifact stopped the write"
    )


def test_terminal_artifact_written_prefers_a_cautious_answer_to_a_raise(tmp_path: Path) -> None:
    """It runs while a run is being cancelled, so it may not raise — and `None` is not the safe default.

    `None` means "nothing is there", which licenses a write that could clobber `escalate`'s routed
    reason. A run directory that cannot be read at all is therefore reported as the sentinel, the caller
    declines, and the trace records which of the two it was.
    """
    led = _ledger(tmp_path)
    assert terminal_artifact_written(led) is None
    write_artifact(led, "status.md", "# Run status\n")
    assert terminal_artifact_written(led) == "status.md"

    broken: RunLedger = {**led, "run_dir": None}  # type: ignore[typeddict-item]
    assert terminal_artifact_written(broken) == TERMINAL_ARTIFACT_UNKNOWN


def test_a_directory_holding_both_terminal_artifacts_is_reported_as_both(tmp_path: Path) -> None:
    """Both documents present, a state a real run reaches.

    A resumed run replays into the same run directory, so cancel-then-resume ends with `HALT.md` from the
    cancellation *and* `status.md` from the replay. Returning the first name found would report that
    directory as if it held one document, in the trace field whose whole job is to say what stopped the
    write. Every caller treats any non-`None` answer as "leave it alone", so naming both changes no
    behaviour and stops the record understating the directory.
    """
    led = _ledger(tmp_path)
    write_artifact(led, "HALT.md", "# Run halted — run_cancelled\n")
    assert terminal_artifact_written(led) == "HALT.md"
    write_artifact(led, "status.md", "# Run status\n")
    assert terminal_artifact_written(led) == "status.md and HALT.md"

    assert write_cancellation_halt(led, asyncio.CancelledError()) is None
    event = next(e for e in read_trace(led) if e["phase"] == "cancelled")
    assert event["halt"] == "declined"
    assert event["existing"] == "status.md and HALT.md"


def test_a_run_directory_that_could_not_be_read_is_not_recorded_as_a_decline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`declined` and `unknown` are different findings.

    `declined` is defined as "a terminal artifact was already there, and `existing` names it" — the
    exactly-one property holding, with the evidence attached. The sentinel means the run directory could
    not be read at all, so *nothing was observed*: recording it as `declined` would let a consumer counting
    declines as passes count a could-not-tell as a pass, with `existing` reading
    `(unknown: the run directory could not be read)` where an artifact name belongs.

    The write is skipped either way — that is what the sentinel is for — so the sentinel changes the label
    and not the behaviour, which is the point: the cautious action with an honest name on it.
    """
    led = _ledger(tmp_path)
    monkeypatch.setattr(
        "autonomous_agent.nodes.terminal.terminal_artifact_written",
        lambda _ledger: TERMINAL_ARTIFACT_UNKNOWN,
    )

    assert write_cancellation_halt(led, asyncio.CancelledError()) is None
    assert not (Path(led["run_dir"]) / "HALT.md").exists(), "still cautious"
    event = next(e for e in read_trace(led) if e["phase"] == "cancelled")
    assert event["halt"] == "unknown"
    assert event["halt"] != "declined", "nothing was observed to decline in favour of"
    assert event["existing"] == TERMINAL_ARTIFACT_UNKNOWN


def test_a_halt_that_cannot_be_written_is_recorded_rather_than_raised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The write fails, the function returns, and the trace still says the run was cancelled.

    `write_artifact` is monkeypatched rather than the filesystem being sabotaged, because the property
    is about the guard and not about any particular way a disk says no — and a run directory broken badly
    enough to fail the write usually fails the trace append too, which is the *other* test below.

    `halt: "failed"` earns its place here: on disk it is indistinguishable from `declined`, and the two
    mean opposite things — "this document could not be written" against "this document was deliberately
    not written because a true one was already there".
    """
    led = _ledger(tmp_path)

    def refuse(*args: object, **kwargs: object) -> Path:
        raise OSError("no space left on device")

    monkeypatch.setattr("autonomous_agent.nodes.terminal.write_artifact", refuse)

    assert write_cancellation_halt(led, asyncio.CancelledError()) is None
    assert not (Path(led["run_dir"]) / "HALT.md").exists()
    event = next(e for e in read_trace(led) if e["phase"] == "cancelled")
    assert event["halt"] == "failed"
    assert (
        event["reason"] == RUN_CANCELLED
    ), "the run is still recorded as cancelled: losing the document must not also lose the reason"


def test_a_run_directory_that_is_a_file_costs_the_halt_and_not_the_cancellation(
    tmp_path: Path,
) -> None:
    """The worst case, where even the trace cannot be appended to: nothing propagates.

    This is the shape the guard exists for. `write_cancellation_halt` is called from inside an
    `except asyncio.CancelledError:` handler that is already unwinding, so an exception escaping it would
    replace the caller's cancellation with a second, unrelated failure — and `asyncio.wait_for` would
    hand its caller that instead of the `TimeoutError` a harness journals as a timeout.

    Nothing is recorded anywhere in this case, and that is a bound rather than a bug: `append_trace`
    writes into the same unwritable run directory. The second call is the one that matters — the guard
    must not be a blanket that also swallows a working run's halt.
    """
    led = _ledger(tmp_path)
    blocked: RunLedger = {**led, "run_dir": str(tmp_path / "not-a-directory")}
    (tmp_path / "not-a-directory").write_text("a file, so nothing can be written underneath it")

    assert write_cancellation_halt(blocked, asyncio.CancelledError()) is None
    assert (tmp_path / "not-a-directory").is_file(), "and it did not clobber what was there"

    assert (
        write_cancellation_halt(led, asyncio.CancelledError("the trial cap fired")) == RUN_CANCELLED
    )
    assert [e["halt"] for e in read_trace(led) if e["phase"] == "cancelled"] == ["written"]


#
# The graph-did-not-complete halt: the third route to the silent third outcome, and the only one that
# reported **success**. `graph_outcome` reads the result object; `write_incomplete_halt` is the fourth
# `HALT.md` writer and the second to consult the exactly-one check. The end-to-end half — the real graph,
# the real `AA_EXECUTION_TIMEOUT`, `main`'s exit code — is in `tests/integration/test_cli.py`; what is
# asserted here is the reading and the document, in isolation, including the shapes a real run cannot
# easily be made to produce.
#


def _result(**fields: object) -> object:
    """A stand-in `GraphResult`. Only the fields `graph_outcome` reads, so a missing one is a real case."""
    return SimpleNamespace(**fields)


def _failed(**overrides: object) -> object:
    """The measured timeout shape: FAILED, nothing failed, one node ran. `_result` with that filled in."""
    return _result(
        **{
            "status": Status.FAILED,
            "failed_nodes": 0,
            "results": {},
            "execution_order": [SimpleNamespace(node_id="business")],
            "execution_time": 1602,
            **overrides,
        }
    )


def test_graph_outcome_reads_the_completed_case_as_completed_and_nothing_else() -> None:
    """The gate everything else hangs off: `.completed` is true only for a status naming a completed graph.

    Asserted from `Status.COMPLETED` itself rather than from the string `"completed"`, because that is how
    `graph_outcome` reads it — nothing in the product spells the SDK's enum values as literals, so an SDK
    rename fails loudly here instead of quietly halting every completed run.
    """
    outcome = graph_outcome(_result(status=Status.COMPLETED, failed_nodes=0))
    assert outcome.completed
    assert outcome.status == Status.COMPLETED.value
    assert outcome.stop == "", "the success case has no stop shape; it is not `unexpected_status`"


@pytest.mark.parametrize(
    ("result", "stop", "status"),
    [
        (_failed(), STOP_LIMIT, Status.FAILED.value),
        (
            _failed(
                failed_nodes=1,
                results={"integration": SimpleNamespace(status=Status.FAILED)},
            ),
            STOP_NODE_FAILURE,
            Status.FAILED.value,
        ),
        (_failed(failed_nodes=None), STOP_UNCLASSIFIED, Status.FAILED.value),
        (_failed(status=Status.PENDING), STOP_UNEXPECTED_STATUS, Status.PENDING.value),
        (_result(), STOP_UNEXPECTED_STATUS, UNREADABLE_STATUS),
    ],
    ids=["limit", "node-failure", "unreadable-count", "unexpected-status", "no-status-at-all"],
)
def test_graph_outcome_classifies_only_what_the_result_establishes(
    result: object, stop: str, status: str
) -> None:
    """Four shapes, and the boundary between them is a fact the object carries in every case.

    `limit` versus `node_failure` turns entirely on the failed-node **count**, which is why an
    unreadable count is its own answer rather than being defaulted to either: a `0` that meant "could not
    read it" would report "nothing in the pipeline went wrong" about a run where something might have.
    That is the `None`-means-not-said rule this repo applies to `workspace_present`, `compiled` and
    `build_ok`, applied to a count.

    A result carrying no status at all halts too (`no-status-at-all`), which is the deliberate direction:
    "not COMPLETED" includes "could not tell", because the alternative is waving a run through on a
    reading that failed.
    """
    outcome = graph_outcome(result)
    assert (outcome.status, outcome.stop) == (status, stop)
    assert not outcome.completed


def test_graph_outcome_recovers_the_facts_a_human_reading_the_halt_needs() -> None:
    """The executed order, the failed ids and the two clocks — read off the object, bounded, no verdict."""
    outcome = graph_outcome(
        _failed(
            failed_nodes=1,
            results={
                "developer": SimpleNamespace(status=Status.COMPLETED),
                "integration": SimpleNamespace(status=Status.FAILED),
            },
            execution_order=[
                SimpleNamespace(node_id="business"),
                SimpleNamespace(node_id="req_gate"),
            ],
        ),
        budget_s=3600,
    )
    assert outcome.executed == ("business", "req_gate")
    assert outcome.failed == (
        "integration",
    ), "which node, not just how many — the first thing a reader wants"
    assert (outcome.failed_count, outcome.execution_time_ms, outcome.budget_s) == (1, 1602, 3600)


def test_graph_outcome_cannot_raise_on_a_result_it_did_not_build() -> None:
    """It reads an SDK object on a failure path, so a hostile attribute must cost a field and not the run.

    Truth-testing an arbitrary provider object can raise out of the very handler that exists to protect
    the run. The objects here come from outside this repo — and this function runs *after*
    `drive()` has returned, so anything raised here is a brand-new exception on the one path that exists to
    stop a run ending without an explanation.
    """

    class Hostile:
        def __getattr__(self, name: str) -> object:
            raise RuntimeError(f"I refuse to be asked about {name}")

    outcome = graph_outcome(Hostile(), budget_s=3600)
    assert outcome.status == UNREADABLE_STATUS
    assert (outcome.stop, outcome.executed, outcome.failed) == (STOP_UNEXPECTED_STATUS, (), ())
    assert (outcome.failed_count, outcome.execution_time_ms) == (None, None)
    assert not outcome.completed, "an unreadable result is not a completed run"


def test_the_incomplete_halt_names_the_limit_it_reached_without_naming_a_cause(
    tmp_path: Path,
) -> None:
    """The measured shape, rendered — and the sentence that keeps it honest.

    `GraphState.should_continue` returns its reason as a string (`"Execution timed out: 3600s"`) and
    `_execute_graph` hands it to `logger.debug` and drops it: it is on no attribute of the state and no
    field of the result. So a timed-out graph and a node-execution cap are **indistinguishable on the
    object**, and the halt says so rather than asserting the timeout. What it does assert is the pair of
    figures an operator would act on, and the configuration fact that makes the timeout the only limit
    this build can reach.
    """
    led = _ledger(tmp_path)

    assert (
        write_incomplete_halt(led, graph_outcome(_failed(), budget_s=3600)) == GRAPH_NOT_COMPLETED
    )

    halt = (Path(led["run_dir"]) / "HALT.md").read_text()
    assert f"# Run halted — {GRAPH_NOT_COMPLETED}" in halt
    assert "execution limits" in halt
    assert "1.6 s" in halt and "3600 s" in halt, "the elapsed time and the budget, side by side"
    assert "an inference from the configuration, not something the result says" in halt
    assert "Nodes that ran, in order: `business`" in halt
    assert "None of it is a statement that any requirement was met" in halt
    assert "timed out" not in halt, (
        "the result does not carry `should_continue`'s reason, so no wording here may assert it — this "
        "is the same discipline that removed `failed (compiled; tests failed)` from the build line"
    )
    assert "nothing in the pipeline went wrong" not in halt, (
        "a zero failed-node count stopped establishing that when `nodes/integration.py` began substituting "
        "a COMPLETED result for a caught Executer failure — see the next test"
    )


def test_the_limit_shape_never_exonerates_the_run_from_a_zero_failed_count(tmp_path: Path) -> None:
    """`failed_nodes == 0` means "no node *reported* a failure", and that is
    strictly weaker than "nothing went wrong".

    The Executer frame catches `Exception`, traces `executer`/`unfinished` and returns
    `Status.COMPLETED`, so a run whose Executer raised arrives here with a failed-node count of **0** —
    and "so nothing in the pipeline went wrong" would assert that about a run where a role raised and
    `trace.jsonl` says so two lines earlier. This asserts the qualifier is present, and the assertion
    above asserts the false clause is absent.
    """
    led = _ledger(tmp_path)

    write_incomplete_halt(led, graph_outcome(_failed(), budget_s=3600))

    halt = (Path(led["run_dir"]) / "HALT.md").read_text()
    assert "No node failed" in halt, "the fact the object does carry, still stated"
    assert "no node *reported* a failure" in halt
    assert "That is not the same as nothing having gone wrong" in halt
    assert (
        "`nodes/integration.py`" in halt and "unfinished" in halt
    ), "and it names where the caught failure is recorded, because that log is the only place it is"


@pytest.mark.parametrize(
    ("ran", "says_no_build"),
    [(("business", "req_gate"), True), (("developer", "task_gate", "integration"), False)],
    ids=["stopped-before-the-build-stage", "the-build-stage-ran"],
)
def test_the_incomplete_halt_only_claims_no_build_when_the_build_stage_did_not_run(
    tmp_path: Path, ran: tuple[str, ...], says_no_build: bool
) -> None:
    """The halt reads `execution_order` rather than assuming what ran.

    A stage that returns after the budget is listed among "Nodes that ran"; asserting "Nothing after the
    last of them ran at all — no later role, **no build**" would then be false. With a real container that
    node *is* the build, and nothing else on disk records it: the Executer writes no exit event on success
    and its `IntegrationReport` dies with the discarded `GraphResult`, so the halt is the only account of
    the build.

    Both directions are asserted: a run that stopped before the build stage still says "no build", which
    is the case a reader most often has.

    When the build stage ran, the halt does not say a build was attempted either: `nodes/integration.py`
    catches an exception out of the stage and returns `_unfinished_report` (`build_ok=False`,
    `compiled=None`, `workspace_present=None`, `did_not_finish` set) with `Status.COMPLETED`, so the node
    is in `execution_order` having attempted nothing, and a stage that *did* finish can report
    `workspace_present: false` — nothing to build. So the executed list establishes that the build
    **stage** ran and nothing about a build: the halt claims neither direction and points at the log that
    holds the answer.
    """
    led = _ledger(tmp_path)
    order = [SimpleNamespace(node_id=name) for name in ran]

    write_incomplete_halt(led, graph_outcome(_failed(execution_order=order), budget_s=1))

    halt = (Path(led["run_dir"]) / "HALT.md").read_text()
    # The exact clause, not the substring `no build`: the build-stage-ran branch legitimately says "no
    # build **line**", which is a statement about the report and not about the build.
    assert ("no later role, no build" in halt) is says_no_build
    if not says_no_build:
        assert "claims neither that there was a build nor that there was none" in halt
        assert "that node running is the build *stage*, which is not the same fact" in halt
        # And it names both ways the stage can appear here having built nothing, because a reader who
        # believes either direction of the inference is the person this prose exists for.
        assert "`build_ok: false`, `did_not_finish` set" in halt
        assert "no workspace to build" in halt
        assert "only account of which of the three happened" in halt
        assert (
            "its own tool calls, and an `unfinished` event if the stage caught a failure" in halt
        ), (
            "and it says *what* those entries are: the Executer writes no exit event of its own on "
            "success, so 'read the trace' has to name what would be in it"
        )
        assert "no build line" in halt, "what is missing is the reporting, and it says which parts"
        assert "was attempted" not in halt, (
            "the repair of the 'no build' defect asserted the opposite inference for half a day; this is "
            "what would notice it coming back"
        )
    # Unchanged either way: what does not exist is the reporting. `write_incomplete_halt` renders this
    # prose only when no terminal document is on disk, so `run_report` provably did not write one.
    assert "no `status.md`" in halt or "no `status.md`," in halt
    assert "no traceability matrix and no fulfilment annotation" in halt


@pytest.mark.parametrize(
    ("stop_shape", "expected"),
    [
        (
            _failed(failed_nodes=2, results={"integration": SimpleNamespace(status=Status.FAILED)}),
            "at least one node reported a failed result",
        ),
        (_failed(failed_nodes=None), "could not be read"),
        (_failed(status=Status.EXECUTING), "neither completed nor failed"),
    ],
    ids=["node-failure", "unreadable-count", "unexpected-status"],
)
def test_each_other_shape_of_not_completing_gets_its_own_prose(
    tmp_path: Path, stop_shape: object, expected: str
) -> None:
    """Three shapes, three explanations, and none of them borrows the timeout's.

    The one that matters most is `unreadable-count`: it must not be rendered as the limit case, because
    the limit case's prose says "No node failed — the result's failed-node count is 0 — so nothing in the
    pipeline went wrong", and saying that from a count nobody could read would be an exoneration drawn
    from a failed reading.
    """
    led = _ledger(tmp_path)
    assert (
        write_incomplete_halt(led, graph_outcome(stop_shape, budget_s=3600)) == GRAPH_NOT_COMPLETED
    )
    halt = (Path(led["run_dir"]) / "HALT.md").read_text()
    assert expected in halt
    assert "No node failed" not in halt


@pytest.mark.parametrize("existing", TERMINAL_ARTIFACTS)
def test_the_incomplete_halt_never_overwrites_a_terminal_artifact(
    tmp_path: Path, existing: str
) -> None:
    """The fourth `HALT.md` writer, held to the same exactly-one check as the third.

    Both names, because they are wrong in different ways and only one of them is a *contradiction*.
    Replacing `escalate`'s routed `HALT.md` would swap a gate's precise reason for this vaguer one, but the
    two documents **agree** that the run did not complete, so `contradiction` stays false. Replacing a
    `status.md` would lose a finished run's whole report, and there the two records disagree — which is
    the one thing this writer flags and deliberately does not resolve.
    """
    led = _ledger(tmp_path)
    write_artifact(led, existing, "the original")

    assert write_incomplete_halt(led, graph_outcome(_failed(), budget_s=3600)) is None
    assert (Path(led["run_dir"]) / existing).read_text() == "the original"
    event = next(e for e in read_trace(led) if e["phase"] == "not_completed")
    assert (event["halt"], event["existing"]) == ("declined", existing)
    assert event["contradiction"] is (existing == "status.md")


def test_a_run_directory_that_could_not_be_read_is_not_recorded_as_an_incomplete_decline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`unknown` and `declined` stay apart on this writer too, for the reason they are apart on the other.

    A consumer counting `declined` as "the exactly-one property held, and here is the document that held
    it" would otherwise count a could-not-tell as a pass, with `existing` reading the sentinel where an
    artifact name belongs. `contradiction` is false rather than unknown here, and that is a real bound: a
    directory that could not be read might well hold a `status.md`.
    """
    led = _ledger(tmp_path)
    monkeypatch.setattr(
        "autonomous_agent.nodes.terminal.terminal_artifact_written",
        lambda _ledger: TERMINAL_ARTIFACT_UNKNOWN,
    )

    assert write_incomplete_halt(led, graph_outcome(_failed())) is None
    assert not (Path(led["run_dir"]) / "HALT.md").exists(), "still cautious"
    event = next(e for e in read_trace(led) if e["phase"] == "not_completed")
    assert (event["halt"], event["existing"]) == ("unknown", TERMINAL_ARTIFACT_UNKNOWN)
    assert event["contradiction"] is False


def test_an_incomplete_halt_that_cannot_be_written_is_recorded_rather_than_raised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The write fails, the function returns `None`, and the trace still says the graph did not complete.

    `halt: "failed"` earns its place for the reason it does on the cancellation event: on disk it is
    indistinguishable from `declined` and the two mean opposite things. And the return value is what
    `cli._halt_on_incomplete_graph` words its one caller-facing sentence from, so a failed write has to be
    reported as a failed write rather than as a decline.
    """
    led = _ledger(tmp_path)

    def refuse(*args: object, **kwargs: object) -> Path:
        raise OSError("no space left on device")

    monkeypatch.setattr("autonomous_agent.nodes.terminal.write_artifact", refuse)

    assert write_incomplete_halt(led, graph_outcome(_failed())) is None
    assert not (Path(led["run_dir"]) / "HALT.md").exists()
    event = next(e for e in read_trace(led) if e["phase"] == "not_completed")
    assert event["halt"] == "failed"
    assert (
        event["reason"] == GRAPH_NOT_COMPLETED
    ), "losing the document must not also lose the reason"


def test_an_incomplete_halt_into_an_unwritable_directory_propagates_nothing(tmp_path: Path) -> None:
    """The worst case, where even the trace cannot be appended: nothing escapes, and the guard is not a blanket.

    Nothing is recorded anywhere here, and that is a bound rather than a bug — `append_trace` writes into
    the same unwritable directory. The second call is the one that matters: a guard that also swallowed a
    working run's halt would be worse than the hole it closes.
    """
    led = _ledger(tmp_path)
    blocked: RunLedger = {**led, "run_dir": str(tmp_path / "not-a-directory")}
    (tmp_path / "not-a-directory").write_text("a file, so nothing can be written underneath it")

    assert write_incomplete_halt(blocked, graph_outcome(_failed())) is None
    assert (tmp_path / "not-a-directory").is_file(), "and it did not clobber what was there"

    assert write_incomplete_halt(led, graph_outcome(_failed())) == GRAPH_NOT_COMPLETED
    assert [e["halt"] for e in read_trace(led) if e["phase"] == "not_completed"] == ["written"]
    assert "**not recorded**" in (Path(led["run_dir"]) / "HALT.md").read_text(), (
        "no `budget_s` was passed — a direct `_drive_or_halt` call does that — and the document says so "
        "rather than printing a number nobody supplied"
    )


def test_the_incomplete_trace_event_is_invisible_to_every_consumer_of_the_shared_log(
    tmp_path: Path,
) -> None:
    """`trace.jsonl` is shared, and this event kind must not disturb the three consumers that read it.

    Checked rather than argued, for each consumer and by its own filter: `nodes/terminal.py` selects
    `phase == "exit"` for the traceability matrix and `node == "guidance"` for the provenance table, and
    `activity.recount_events` counts `node in ("tool", "model")`. This event is none of those, so the
    matrix, the guidance table and every activity counter are unaffected — a graph that gave up is not a
    tool call and must move no counter.
    """
    from autonomous_agent.activity import recount_events

    led = _ledger(tmp_path)
    _req_gate(led, "R1")
    write_incomplete_halt(led, graph_outcome(_failed(), budget_s=3600))

    events = read_trace(led)
    event = next(e for e in events if e["phase"] == "not_completed")
    assert (event["node"], event["phase"]) == ("pipeline", "not_completed")
    assert event["node"] != "guidance", "invisible to the provenance table"
    assert event["phase"] != "exit", "invisible to the traceability matrix"
    assert [e["node"] for e in events if e["phase"] == "exit"] == [
        "req_gate"
    ], "the matrix's own filter still sees exactly what it saw before"
    assert recount_events(events) == recount_events(
        [e for e in events if e is not event]
    ), "no activity counter moves: a synthesised halt is not a tool call and not a model turn"
    # Every figure the document quotes is here as data too, so a consumer never has to parse prose.
    assert event["stop"] == STOP_LIMIT
    assert (event["executed"], event["failed"]) == (["business"], [])
    assert (event["execution_time_ms"], event["budget_s"]) == (1602, 3600)


#
# The graph-completed-having-skipped-a-node halt: the **fourth** route to the silent third outcome and the
# second that reports success. `graph_shape` reads the built graph's topology,
# `graph_completeness` compares the executed list against it, and `write_never_ran_halt` is the fifth
# `HALT.md` writer and the third to consult the exactly-one check.
#
# **What is asserted here is the reading, the two rules and the document, in isolation.** The end-to-end
# half — the real graph, a real absorbed `CancelledError`, the ordering against the cancellation and status
# checks, `main`'s exit code, and every legitimate route proved not to trip it — is in
# `tests/integration/test_cli.py`. The two halves are needed for opposite reasons: only a fake graph can
# present a topology the real one cannot (no edges, an unreadable endpoint, more nodes than
# `_MAX_NODE_IDS`), and only the real graph can prove the rules do not fire on a healthy run.
#


def _completed(*executed: str) -> object:
    """A `GraphResult` stand-in reporting COMPLETED, having run exactly these nodes in this order."""
    return _result(
        status=Status.COMPLETED,
        failed_nodes=0,
        results={},
        execution_order=[SimpleNamespace(node_id=name) for name in executed],
        execution_time=1602,
    )


def _fake_graph(
    pairs: list[tuple[str, str]], *, entry: str = "business", **overrides: object
) -> object:
    """A `Graph` stand-in carrying only the three attributes `graph_shape` reads.

    Deliberately not the real graph: every rejection `graph_shape` makes is about a topology
    `autonomous_agent.graph.build_graph` cannot produce, so the real object cannot exercise them. The real
    one is read in `tests/unit/test_graph_shape.py`, where its derived shape is checked against its own
    edge list.
    """
    # `pairs` and not `edges`, because `**overrides` is how a test replaces the `edges` attribute wholesale.
    ids = sorted({name for pair in pairs for name in pair} | {entry})
    nodes = {name: SimpleNamespace(node_id=name) for name in ids}
    # Lists where the real `Graph` holds sets: `graph_shape` only ever *iterates* both, and
    # `SimpleNamespace` is unhashable on 3.14 (it defines `__eq__`, so `__hash__` is None), which is
    # itself a small reminder that the reader must not assume anything about the container it is handed.
    fields: dict[str, object] = {
        "nodes": nodes,
        "edges": [SimpleNamespace(from_node=nodes[s], to_node=nodes[t]) for s, t in pairs],
        "entry_points": [nodes[entry]],
    }
    return _result(**{**fields, **overrides})


#: This pipeline's topology as an edge list, for the unit tests only. Written out rather than derived so a
#: test can *depart* from it (a node with two predecessors that both ran, a graph with three sinks); the
#: real graph is what `tests/unit/test_graph_shape.py::test_the_derived_shape_is_the_built_graphs_own_edges`
#: compares against, so a drift between this list and `build_graph` fails there rather than passing here.
_PIPELINE_EDGES = [
    ("business", "req_gate"),
    ("req_gate", "architect_design"),
    ("req_gate", "escalate"),
    ("architect_design", "design_gate"),
    ("design_gate", "developer"),
    ("design_gate", "escalate"),
    ("developer", "task_gate"),
    ("task_gate", "escalate"),
    ("task_gate", "integration"),
    ("integration", "run_report"),
]
#: The two routes a healthy implementing run can take, and the three refusals. Used as the "must not fire"
#: half at unit level; the integration suite drives all of them through the real graph as well.
_HEALTHY_ROUTES = [
    (
        "business",
        "req_gate",
        "architect_design",
        "design_gate",
        "developer",
        "task_gate",
        "integration",
        "run_report",
    ),
    ("business", "req_gate", "escalate"),
    ("business", "req_gate", "architect_design", "design_gate", "escalate"),
    (
        "business",
        "req_gate",
        "architect_design",
        "design_gate",
        "developer",
        "task_gate",
        "escalate",
    ),
]


def test_the_derived_shape_carries_both_edge_directions_and_computes_the_sinks() -> None:
    """`graph_shape` is the expectation, so what it reads is asserted before anything is concluded from it.

    `sinks` is **computed** rather than named, which is why `run_report` and `escalate` are spelled nowhere
    in the checking code: a future third terminal node is covered without an edit, and a node that stopped
    being terminal stops being exempt from the successor rule automatically.
    """
    shape = graph_shape(_fake_graph(_PIPELINE_EDGES))

    assert shape.readable
    assert shape.entry == frozenset({"business"})
    assert shape.predecessors["run_report"] == frozenset({"integration"})
    assert shape.predecessors["escalate"] == frozenset({"req_gate", "design_gate", "task_gate"})
    assert shape.successors["task_gate"] == frozenset({"escalate", "integration"})
    assert shape.sinks == frozenset(
        {"run_report", "escalate"}
    ), "no outgoing edge, so reaching one ends the run"
    assert (
        shape.predecessors["business"] == frozenset()
    ), "the entry point is entered by a stakeholder"


@pytest.mark.parametrize(
    ("label", "graph"),
    [
        ("no node dict", _fake_graph(_PIPELINE_EDGES, nodes=None)),
        ("empty node dict", _fake_graph(_PIPELINE_EDGES, nodes={})),
        ("no edges attribute", _fake_graph(_PIPELINE_EDGES, edges=None)),
        ("empty edge set", _fake_graph(_PIPELINE_EDGES, edges=[])),
        ("no entry points", _fake_graph(_PIPELINE_EDGES, entry_points=[])),
        (
            "entry point absent from the node dict",
            _fake_graph(_PIPELINE_EDGES, entry_points=[SimpleNamespace(node_id="ghost")]),
        ),
        (
            "an edge endpoint that is not a node id",
            _fake_graph(
                _PIPELINE_EDGES,
                edges=[
                    SimpleNamespace(
                        from_node=SimpleNamespace(node_id=7),
                        to_node=SimpleNamespace(node_id="business"),
                    )
                ],
            ),
        ),
        (
            "an edge naming a node the graph does not have",
            _fake_graph(
                _PIPELINE_EDGES,
                edges=[
                    SimpleNamespace(
                        from_node=SimpleNamespace(node_id="ghost"),
                        to_node=SimpleNamespace(node_id="business"),
                    )
                ],
            ),
        ),
    ],
)
def test_a_topology_that_cannot_be_trusted_declines_to_be_checked(
    label: str, graph: object
) -> None:
    """Every one of these would produce **false positives on healthy runs**, which is the one outcome worse than the defect.

    The empty edge set is the case worth naming: with no edges every node has no predecessor and no
    successor, so a check run against it would flag the first node and every non-terminal node of every
    healthy run — a product that halts on success. `graph_shape` therefore refuses rather than reading what
    it can, and `cli._drive_or_halt` records the refusal instead of halting.

    The partial reads are refused for the same reason from the other direction: a topology read half-way is
    a *wrong* topology, and one bad edge discards the lot rather than leaving a node looking orphaned.
    """
    assert graph_shape(graph) == graph_shape(_fake_graph([], entry_points=[])), label
    assert not graph_shape(graph).readable, label


def test_the_shape_reader_cannot_raise_on_an_object_it_did_not_build() -> None:
    """It reads SDK attributes on a failure path, so a hostile object must cost the check and not the run.

    The same guarantee `graph_outcome` carries and for the same reason: truth-testing an arbitrary object
    can raise out of the handler that exists to protect the run. `graph.edges` is a set of SDK
    dataclasses, so iterating it runs code this repo does not own.
    """

    class Hostile:
        def __getattr__(self, name: str) -> object:
            raise RuntimeError(f"I refuse to be asked about {name}")

    class HostileEdges:
        """Readable nodes and entry points, and an `edges` property that raises when touched."""

        def __init__(self) -> None:
            self.nodes = {"business": SimpleNamespace(node_id="business")}
            self.entry_points = [SimpleNamespace(node_id="business")]

        @property
        def edges(self) -> object:
            raise RuntimeError("iterating me is a bad idea")

    for graph in (Hostile(), HostileEdges()):
        assert not graph_shape(graph).readable, type(graph).__name__


@pytest.mark.parametrize("route", _HEALTHY_ROUTES, ids=["implement", "blocked", "design", "tasks"])
def test_every_route_this_graph_permits_checks_out(route: tuple[str, ...]) -> None:
    """Healthy routes must not fire the check, asserted first.

    Each of these is a proper subset of the node set — `escalate` is missing from the first and everything
    downstream of the refusing gate is missing from the other three — so a check that compared **node
    sets** would halt on all four. What is compared instead is the route: every executed node has an
    executed predecessor unless it is the entry point, and an executed successor unless it is a sink.
    """
    completeness = graph_completeness(
        _fake_graph(_PIPELINE_EDGES), graph_outcome(_completed(*route))
    )

    assert completeness.checked == COMPLETENESS_CHECKED, "it really looked"
    assert not completeness.broken
    assert completeness.gaps == ()
    assert (
        completeness.absent
    ), "and it is a proper subset of the node set even so — that is the point"


def test_a_node_whose_only_predecessor_never_ran_is_the_headline_shape() -> None:
    """The `executer` case: `run_report` ran, and the only node with an edge into it did not.

    This shape writes `status.md` for an implementing run with no build line in it and exits 0.
    Two gaps fall out of it and both are real: `run_report` has no executed predecessor, and `task_gate`
    has no executed successor. The headline names the first precisely rather than listing the union.
    """
    route = (
        "business",
        "req_gate",
        "architect_design",
        "design_gate",
        "developer",
        "task_gate",
        "run_report",
    )
    completeness = graph_completeness(
        _fake_graph(_PIPELINE_EDGES), graph_outcome(_completed(*route))
    )

    assert completeness.broken
    assert (
        completeness.status == Status.COMPLETED.value
    ), "the graph said it finished; this says otherwise"
    assert (GAP_MISSING_PREDECESSOR, "run_report", ("integration",)) in completeness.gaps
    assert (GAP_MISSING_SUCCESSOR, "task_gate", ("escalate", "integration")) in completeness.gaps
    assert completeness.never_ran == ("escalate", "integration")
    assert (
        completeness.headline
        == "`run_report` ran and none of the nodes with an edge into it did (`integration`)"
    )
    assert completeness.reached == (
        "run_report",
    ), "so a report is on disk and the halt will decline"


def test_a_skipped_gate_is_caught_by_the_successor_rule_and_not_by_the_predecessor_one() -> None:
    """Why there are two rules and not one, on a shape that proves rule 1 alone is insufficient.

    `design_gate` absorbed leaves `business, req_gate, architect_design, escalate` — and `escalate` has
    three possible predecessors, one of which (`req_gate`) *did* run, so rule 1 is satisfied. What is wrong
    is that `architect_design` ran and the only node it leads to did not. Rule 2 is licensed by the
    product's own invariant that every gate's exits are exhaustive: a gate that routed nowhere is itself
    the defect, which `tests/unit/test_graph_shape.py` is what holds up.
    """
    route = ("business", "req_gate", "architect_design", "escalate")
    completeness = graph_completeness(
        _fake_graph(_PIPELINE_EDGES), graph_outcome(_completed(*route))
    )

    assert completeness.broken
    assert [gap.kind for gap in completeness.gaps] == [
        GAP_MISSING_SUCCESSOR
    ], "rule 1 is satisfied — `escalate` has an executed predecessor — so only rule 2 sees this"
    assert completeness.gaps[0].ran == "architect_design"
    assert completeness.never_ran == ("design_gate",)


def test_a_fan_in_needs_one_executed_predecessor_and_a_fan_out_bounds_what_this_can_see() -> None:
    """Rule 1 is written as **any**, not all — and the same choice is this check's one stated blind spot.

    Both halves are about a graph this pipeline does not have, which is why they are asserted here rather
    than through the real one. A rule written as "all" would halt every run of a fan-in graph, so the first
    half pins "any".

    The second half is the **bound**, and it is stated rather than discovered later: a skipped node whose
    absence leaves no executed node dangling is invisible to both rules. `right` never ran, and nothing
    flags it — `business` reached `left`, and `join` has an executed predecessor in `left`. **That bound
    does not bite on this pipeline's graph**, because every node other than the two sinks has at least one
    successor and every node other than `business` has exactly one predecessor, so skipping any of them
    orphans its successor or leaves its predecessor dangling. It would
    bite on a graph with a parallel branch, and a reader adding one should know that before relying on this.
    """
    edges = [("business", "left"), ("business", "right"), ("left", "join"), ("right", "join")]
    both = graph_completeness(
        _fake_graph(edges), graph_outcome(_completed("business", "left", "right", "join"))
    )
    assert not both.broken, "the healthy fan-in: two predecessors, both ran"

    one_branch = graph_completeness(
        _fake_graph(edges), graph_outcome(_completed("business", "left", "join"))
    )
    assert not one_branch.broken, (
        "`right` never ran and this cannot see it: `join` has an executed predecessor and `business` has "
        "an executed successor, so no rule is violated. The stated bound of both rules."
    )
    assert (
        "right" in one_branch.absent
    ), "it is in the absent list, which is context and not a verdict"


def test_a_graph_that_completed_having_run_nothing_is_its_own_shape() -> None:
    """A defence with no observed trigger, named rather than folded into the other two.

    Reachable in principle only: a budget too small to run a node reports `FAILED`, which
    `cli._drive_or_halt` catches one check earlier, and no absorbed-node shape produces an empty list. It
    is its own gap kind because the other two are statements about a node that *ran*, and there is none.
    """
    completeness = graph_completeness(_fake_graph(_PIPELINE_EDGES), graph_outcome(_completed()))

    assert completeness.gaps == (NodeGap(GAP_NOTHING_RAN, "", ("business",)),)
    assert completeness.headline == "no node ran at all, so its entry point(s) `business` never ran"
    assert completeness.reached == (), "it reached no terminal node, so nothing wrote a document"


@pytest.mark.parametrize(
    ("graph", "route", "expected"),
    [
        (_fake_graph(_PIPELINE_EDGES, edges=[]), ("business",), COMPLETENESS_SHAPE_UNREADABLE),
        (
            _fake_graph([(f"n{i}", f"n{i + 1}") for i in range(30)], entry="n0"),
            tuple(f"n{i}" for i in range(30)),
            COMPLETENESS_EXECUTED_TRUNCATED,
        ),
        (
            _fake_graph(_PIPELINE_EDGES),
            ("business", "req_gate", "a_node_from_another_graph"),
            COMPLETENESS_UNKNOWN_NODE,
        ),
    ],
    ids=["shape unreadable", "executed list truncated", "a node the graph does not have"],
)
def test_the_check_that_could_not_look_says_so_instead_of_saying_nothing_is_wrong(
    graph: object, route: tuple[str, ...], expected: str
) -> None:
    """Three ways of not being able to check, each named, none of them reported as "complete".

    A value that cannot be told apart from a real observation is an instrument defect, as with
    `_record_cancellation`'s `unknown` and `_earlier_halt_reason`'s `None`. `broken` is false in all three,
    so nothing halts; `checked` is what says why, and `cli._drive_or_halt` writes it to `trace.jsonl`.

    The truncation case is unreachable on this build (nine nodes against `_MAX_NODE_IDS = 24`) and is
    asserted anyway, because the truncation belongs to `graph_outcome` and is not this check's to remove.
    """
    completeness = graph_completeness(graph, graph_outcome(_completed(*route)))

    assert completeness.checked == expected
    assert not completeness.broken, "an unchecked run is unchecked, never a positive finding"
    assert completeness.gaps == ()


def test_the_completeness_check_cannot_raise_and_says_which_of_the_two_failures_it_was() -> None:
    """`check_failed` is distinct from `shape_unreadable`, and the distinction is worth a constant.

    One is a fact about the object read; the other says the reading raised, which is a defect in this
    module. Collapsing them would hide the second behind the first forever.
    """

    # A graph object with none of the three attributes: a *fact about the object*, so `shape_unreadable`.
    assert (
        graph_completeness(object(), graph_outcome(_completed("business"))).checked
        == COMPLETENESS_SHAPE_UNREADABLE
    )

    # An outcome whose `executed` is not iterable: the reading itself raises, so `check_failed`. This is
    # unreachable through `graph_outcome`, which always builds a tuple — and the guard is inside the
    # `try` for exactly that reason, because "every builder I can see gets it right" is not "cannot raise".
    hostile = graph_outcome(_completed("business"))._replace(executed=None)  # type: ignore[arg-type]
    assert graph_completeness(_fake_graph(_PIPELINE_EDGES), hostile).checked == (
        COMPLETENESS_CHECK_FAILED
    ), "the reading raised, and that is a defect here rather than a fact about the graph"
    assert not graph_completeness(_fake_graph(_PIPELINE_EDGES), hostile).broken


def test_the_never_ran_halt_states_the_observation_and_marks_the_inference(tmp_path: Path) -> None:
    """The document, and the three claims it is allowed to make.

    The rule: **do not assert a cause the evidence does not
    carry.** The result object says a node is absent from `execution_order` and the graph says which edges
    join it — neither says *why*. So the halt names the observation, marks the step to "this run did not
    complete" as an inference, and states in as many words that the reason a node did not run is not
    established. The one mechanism that was measured is quoted as the only one known, beside three others
    that would read identically.
    """
    led = _ledger(tmp_path)
    route = ("business", "req_gate", "architect_design", "escalate")
    completeness = graph_completeness(
        _fake_graph(_PIPELINE_EDGES), graph_outcome(_completed(*route))
    )

    assert write_never_ran_halt(led, completeness) == NODE_NEVER_RAN

    halt = (Path(led["run_dir"]) / "HALT.md").read_text()
    assert f"# Run halted — {NODE_NEVER_RAN}" in halt
    assert "never run a node it was built with" in halt
    assert "Two facts, one inference, and one thing not established" in halt
    assert "Not established at all: why the node did not run" in halt
    assert "offered as the only one known rather than as the diagnosis" in halt
    assert "Other causes would read identically here" in halt
    assert (
        "Nodes that ran, in order: `business`, `req_gate`, `architect_design`, `escalate`" in halt
    )
    assert "that list is context and not a verdict" in halt, (
        "the absent list is non-empty on every healthy run, so the document must not present it as the "
        "finding — the finding is the gap"
    )
    assert "None of it is a statement that any requirement was met" in halt
    assert "absorbed" in halt, "the measured mechanism is named, as the only one known"
    assert "was cancelled" not in halt, (
        "and it is not asserted as the cause: this run was not cancelled, nothing in the result says a "
        "cancellation happened, and `cancelling()` reads 0 on every measured shape of this defect"
    )


@pytest.mark.parametrize(
    ("planted", "expected_halt", "expected_existing", "contradiction"),
    [
        (None, "written", None, False),
        (STATUS_DOCUMENT, "declined", STATUS_DOCUMENT, True),
        (HALT_DOCUMENT, "declined", HALT_DOCUMENT, False),
    ],
    ids=["nothing there", "a completed run's report", "a gate's routed halt"],
)
def test_the_never_ran_halt_declines_rather_than_overwrite_and_records_which(
    tmp_path: Path,
    planted: str | None,
    expected_halt: str,
    expected_existing: str | None,
    contradiction: bool,
) -> None:
    """The exactly-one check, on the writer where declining is the **common** case rather than the rare one.

    Of the 16 shapes of a skipped node, 12 already hold a routed `escalate` halt — a skipped node's
    successor gate saw no payload and refused, so the directory names `malformed_payload` (8 of them),
    `design_rejected` (2) or `tasks_rejected` (2) — and one holds a `status.md`. Only 3 hold nothing.
    Declining is right in all 13 for the reasons the other two writers decline (a routed verdict is the only copy of a
    gate's reasoning; a report is a whole document), and the cost is paid in the trace event, which names
    the node that never ran whatever the document says.

    `contradiction` is true only for the `status.md` case, because a routed halt beside this one does not
    disagree with it — both say the run needs a human, even though the routed one names the wrong reason.
    """
    led = _ledger(tmp_path)
    if planted is not None:
        write_artifact(led, planted, f"# planted {planted}\n")
    completeness = graph_completeness(
        _fake_graph(_PIPELINE_EDGES), graph_outcome(_completed("business", "escalate"))
    )

    written = write_never_ran_halt(led, completeness)

    assert written == (
        NODE_NEVER_RAN if expected_halt == "written" else None
    ), "the return value is what the caller words its one sentence from, so it says what landed"
    if planted is not None:
        assert (Path(led["run_dir"]) / planted).read_text() == f"# planted {planted}\n", "untouched"
    event = next(e for e in read_trace(led) if e["phase"] == NEVER_RAN_PHASE)
    assert (event["halt"], event["existing"]) == (expected_halt, expected_existing)
    assert event["contradiction"] is contradiction
    assert event["reason"] == NODE_NEVER_RAN
    assert event["never_ran"] == ["design_gate", "req_gate", "task_gate"], (
        "and the truth is in the event even when the document is somebody else's: this is the only "
        "record on 13 of the 16 measured shapes. All three really did not run; the union is not a claim "
        "that all three were required — `escalate` has three predecessors and needed one of them"
    )
    assert [(g["kind"], g["ran"]) for g in event["gaps"]] == [
        (GAP_MISSING_SUCCESSOR, "business"),
        (GAP_MISSING_PREDECESSOR, "escalate"),
    ], (
        "which is why the per-gap detail is in the event too, and why the message quotes one gap. Ordered "
        "by node id rather than by set iteration order, so `PYTHONHASHSEED` does not decide what a reader "
        "sees first — the same reason `_free_superseded_path` iterates a range"
    )


def test_the_never_ran_halt_raises_nothing_when_it_cannot_write_at_all(tmp_path: Path) -> None:
    """A run directory that is a file, on the path whose whole job is to produce a document.

    An exception here would be the failure `PipelineHalted` exists to avoid, arriving through its own
    repair. Every failure degrades to `halt: "failed"`, and `failed` is kept distinct from `declined`
    because they look identical on disk and mean opposite things.
    """
    led = _ledger(tmp_path)
    blocked: RunLedger = {**led, "run_dir": str(tmp_path / "a-file")}
    (tmp_path / "a-file").write_text("so nothing can be written underneath it")
    completeness = graph_completeness(
        _fake_graph(_PIPELINE_EDGES), graph_outcome(_completed("business", "escalate"))
    )

    assert write_never_ran_halt(blocked, completeness) is None
    assert (tmp_path / "a-file").is_file(), "and it clobbered nothing on its way past"


def test_the_never_ran_trace_events_are_invisible_to_every_consumer_of_the_shared_log(
    tmp_path: Path,
) -> None:
    """Two more event kinds on a log with three consumers, and neither may disturb any of them.

    Checked by each consumer's own filter rather than argued: `nodes/terminal.py` selects `phase == "exit"`
    for the traceability matrix and `node == "guidance"` for the provenance table, and
    `activity.recount_events` counts `node in ("tool", "model")`. A node that never ran made no tool call,
    so no activity counter may move.
    """
    from autonomous_agent.activity import recount_events

    led = _ledger(tmp_path)
    _req_gate(led, "R1")
    write_never_ran_halt(
        led,
        graph_completeness(
            _fake_graph(_PIPELINE_EDGES), graph_outcome(_completed("business", "escalate"))
        ),
    )
    record_unchecked_completeness(
        led,
        graph_completeness(
            _fake_graph(_PIPELINE_EDGES, edges=[]), graph_outcome(_completed("business"))
        ),
    )

    events = read_trace(led)
    ours = [e for e in events if e["phase"] in (NEVER_RAN_PHASE, COMPLETENESS_UNCHECKED_PHASE)]
    assert [e["phase"] for e in ours] == [NEVER_RAN_PHASE, COMPLETENESS_UNCHECKED_PHASE]
    assert {e["node"] for e in ours} == {"pipeline"}
    assert all(e["phase"] != "exit" for e in ours), "invisible to the traceability matrix"
    assert all(e["node"] != "guidance" for e in ours), "invisible to the provenance table"
    assert [e["node"] for e in events if e["phase"] == "exit"] == ["req_gate"]
    assert recount_events(events) == recount_events(
        [e for e in events if e not in ours]
    ), "no activity counter moves: a node that never ran made no tool call and no model turn"
    # And the unchecked record says which blind spot it was, with the same fields as the halt's event.
    unchecked = ours[1]
    assert unchecked["checked"] == COMPLETENESS_SHAPE_UNREADABLE
    assert (unchecked["executed"], unchecked["gaps"]) == (["business"], [])
    assert "halt" not in unchecked, "nothing was written, and nothing pretends otherwise"
    assert "reason" not in unchecked and unchecked["check"] == NODE_NEVER_RAN, (
        "and no halt *reason* either, on an event that halted nothing — `check` names which check could "
        "not run, which is all this record establishes"
    )
    assert ours[0]["reason"] == NODE_NEVER_RAN, "where the halt's own event does carry one"


def test_recording_an_unchecked_run_cannot_raise(tmp_path: Path) -> None:
    """The audit's own failure must not become the run's. Same trade `_record_cancellation` makes."""
    led = _ledger(tmp_path)
    blocked: RunLedger = {**led, "run_dir": str(tmp_path / "not-a-directory")}
    (tmp_path / "not-a-directory").write_text("x")
    record_unchecked_completeness(
        blocked,
        graph_completeness(_fake_graph(_PIPELINE_EDGES, edges=[]), graph_outcome(_completed())),
    )


#
# `run_report`, and the `status.md` skeleton every consumer reads.
#


def _full_plan_only_run(led: RunLedger) -> None:
    _req_gate(led, "R1", "R2")
    _design_gate(led, {"S1": ["R1"], "S2": ["R2"]})
    _task_gate(
        led,
        [
            _task("T1", "Add endpoint", reqs=["R1"], stories=["S1"]),
            _task("T2", "Add the tests", reqs=["R2"], stories=["S2"]),
        ],
    )
    for role in ROLE_GUIDANCE:
        _guidance(led, role)
    for name in ("requirements.md", "design.md", "tasks.md"):
        write_artifact(led, name, f"# {name}\n")


async def test_a_plan_only_status_md_has_every_section_in_order(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    _full_plan_only_run(led)

    await build_run_report(led).invoke_async("{}", led)

    status = (Path(led["run_dir"]) / "status.md").read_text()
    headings = [line for line in status.splitlines() if line.startswith("#")]
    # `## Delivery` sits between `## Traceability` and `## Design backlog` on every run,
    # and its `### Deviations` subsection is a heading line too.
    assert headings == [
        "# Run status — `r1`",
        "## Documents",
        "## Guidance",
        "## Scope",  # the Business layer's scope record
        "## Blast radius",
        "## Research",
        "## Traceability",
        "## Delivery",
        "### Deviations",
        "## Design backlog",
        "## Implementation",
    ]
    assert "**Mode:** plan only" in status
    assert "**Build:**" not in status, "no Executer ran, so there is nothing to report about one"
    assert "| Requirement | Task | Story | Status |" in status
    assert "| R1 | T1 — Add endpoint | S1 | planned |" in status
    assert "Every requirement is cited by at least one task." in status


async def test_a_plan_only_run_says_no_code_was_written_rather_than_rendering_an_empty_diff(
    tmp_path: Path,
) -> None:
    """An empty diff and "this run does not write code" are different facts, and the second is the one
    that is true here. Rendering the first would invite a reader to conclude the developer failed.
    """
    led = _ledger(tmp_path)
    _full_plan_only_run(led)

    await build_run_report(led).invoke_async("{}", led)

    status = (Path(led["run_dir"]) / "status.md").read_text()
    assert "No code was written. This run was configured to plan only" in status
    assert "every task is `planned`" in status
    assert "Workspace diff" not in status
    assert not (Path(led["run_dir"]) / "diff.patch").exists()


async def test_the_documents_section_names_both_roots_and_marks_a_missing_document(
    tmp_path: Path,
) -> None:
    """`run_report` is only reachable through all three gates, so an absent document means a write
    failed — worth a line rather than a gap a reader has to notice."""
    led = _ledger(tmp_path)
    _full_plan_only_run(led)
    (Path(led["run_dir"]) / "design.md").unlink()

    await build_run_report(led).invoke_async("{}", led)

    status = (Path(led["run_dir"]) / "status.md").read_text()
    assert "- `requirements.md` — the validated business requirements" in status
    assert "- `design.md` — **missing**" in status
    assert f"Also saved, as the deliverable copy, to `{led['artifacts_dir']}`." in status


async def test_the_guidance_table_has_one_row_per_authoring_role(tmp_path: Path) -> None:
    """The record of whether the run was grounded in the organisation's own conventions or fell back
    to the checked-in steering files — which is the entire purpose of the guidance step, so it gets
    its own section rather than a mention inside a document nobody re-reads."""
    led = _ledger(tmp_path)
    _req_gate(led, "R1")
    _task_gate(led, [_task("T1", "Add endpoint")])
    _guidance(led, "business", sources=["wiki@main::Product Standards"], findings=[])
    _guidance(
        led,
        "architect_design",
        fallback_used=True,
        fallback_file=ROLE_GUIDANCE["architect_design"].steering_file,
        sources=[],
    )
    # `developer` deliberately records nothing: the absence of a guidance record is itself a finding.

    await build_run_report(led).invoke_async("{}", led)

    status = (Path(led["run_dir"]) / "status.md").read_text()
    assert "| Role | Artifact | Guidance | Sources | Findings |" in status
    assert "| business | `requirements.md` | Lorekeeper | wiki@main::Product Standards | — |" in (
        status
    )
    assert "| architect_design | `design.md` | steering file `" in status
    assert "| developer | `tasks.md` | **not recorded** | — | — |" in status


# --- the blast-radius section ----------------------------------------------------------------------
#
# The Solutions-Architect and the Developer each owe an impact analysis of every change they make to
# existing code, and the gates record it as `blast_radius` trace events. The section renders those
# events and nothing else — like the guidance table, it reports what the gate recorded rather than
# what the role said about itself — and it says, every time, that a repair listed there is recorded
# and never verified, because nothing in this pipeline checks that it works.


async def test_status_md_carries_a_blast_radius_section_after_guidance(tmp_path: Path) -> None:
    """Between the provenance table and the traceability matrix: one row per authoring role with the
    counts, then the impacts each recorded with where the repair lives, then the standing limitation.
    """
    led = _ledger(tmp_path)
    _full_plan_only_run(led)
    _blast_radius(led, "architect_design")
    _blast_radius(
        led,
        "developer",
        impacts=[_impact("catalog::api.reviews.list_reviews", repaired_by="T2")],
    )

    await build_run_report(led).invoke_async("{}", led)

    status = (Path(led["run_dir"]) / "status.md").read_text()
    headings = [line for line in status.splitlines() if line.startswith("#")]
    assert headings == [
        "# Run status — `r1`",
        "## Documents",
        "## Guidance",
        "## Scope",  # the Business layer's scope record
        BLAST_RADIUS_HEADING,
        RESEARCH_HEADING,
        "## Traceability",
        DELIVERY_HEADING,
        "### Deviations",
        "## Design backlog",
        "## Implementation",
    ]
    section = _blast_radius_section_of(status)
    assert "| Role | Artifact | Changed | Traced | Impacts | Findings |" in section
    assert "| architect_design | `design.md` | 1 | 1 | 1 | — |" in section
    assert "| developer | `tasks.md` | 1 | 1 | 1 | — |" in section
    assert (
        "- catalog::api.reviews.list_reviews in catalog: the response shape changes — repaired by S2"
        in section
    )
    assert (
        "- catalog::api.reviews.list_reviews in catalog: the response shape changes — repaired by T2"
        in section
    )
    assert section.rstrip().endswith(
        "A repair listed here is recorded, never verified: nothing in this pipeline checks that it "
        "works."
    )


async def test_a_role_without_a_blast_radius_event_is_shown_as_not_recorded(
    tmp_path: Path,
) -> None:
    """The absence of a record is itself the finding — the same rule as the guidance table — so the
    row says so in the Changed column and no impact line is invented for the role."""
    led = _ledger(tmp_path)
    _full_plan_only_run(led)
    _blast_radius(led, "architect_design")

    await build_run_report(led).invoke_async("{}", led)

    section = _blast_radius_section_of((Path(led["run_dir"]) / "status.md").read_text())
    assert "| architect_design | `design.md` | 1 | 1 | 1 | — |" in section
    assert "| developer | `tasks.md` | **not recorded** | — | — | — |" in section
    bullets = [line for line in section.splitlines() if line.startswith("- ")]
    assert len(bullets) == 1 and "repaired by S2" in bullets[0], bullets
    assert "**developer**" not in section, "no impact block for a role that recorded nothing"


async def test_a_purely_additive_record_says_so(tmp_path: Path) -> None:
    """An empty `changed` is the schema's way of saying the design touches no existing component, and
    the report says that in words rather than leaving an empty list a reader might take for an
    omission."""
    led = _ledger(tmp_path)
    _full_plan_only_run(led)
    _blast_radius(led, "architect_design", changed=[], traced=["reviews::app.main"], impacts=[])

    await build_run_report(led).invoke_async("{}", led)

    section = _blast_radius_section_of((Path(led["run_dir"]) / "status.md").read_text())
    assert "| architect_design | `design.md` | 0 | 1 | 0 | — |" in section
    assert "purely additive: no existing component changed" in section
    assert not [line for line in section.splitlines() if line.startswith("- ")], section


async def test_fan_out_children_blast_radius_records_fold_into_the_developer_row(
    tmp_path: Path,
) -> None:
    """Grouped by `role_family`, like the guidance table and for the same reason: a record written
    under `developer[S1]` must reach the developer's row rather than render it `**not recorded**`.
    Counts are over distinct ids, and an impact two children both recorded is one line."""
    led = _ledger(tmp_path)
    _full_plan_only_run(led)
    _blast_radius(led, "architect_design")
    _blast_radius(
        led,
        "developer[S1]",
        changed=["reviews::app.store.create"],
        traced=["reviews::app.store.create", "reviews::app.main.create_review"],
        impacts=[_impact("catalog::api.reviews.list_reviews", repaired_by="T2")],
    )
    _blast_radius(
        led,
        "developer[S2]",
        changed=["reviews::app.store.create", "reviews::app.main.create_review"],
        traced=["reviews::app.main.create_review"],
        impacts=[
            _impact("catalog::api.reviews.list_reviews", repaired_by="T2"),
            _impact(
                "billing::invoices.on_review",
                service="billing",
                effect="the hook signature changes",
                repaired_by="T4",
            ),
        ],
    )

    await build_run_report(led).invoke_async("{}", led)

    section = _blast_radius_section_of((Path(led["run_dir"]) / "status.md").read_text())
    rows = [line for line in section.splitlines() if line.startswith("| developer")]
    assert rows == ["| developer | `tasks.md` | 2 | 2 | 2 | — |"]
    assert (
        "- catalog::api.reviews.list_reviews in catalog: the response shape changes — repaired by T2"
        in section
    )
    assert (
        "- billing::invoices.on_review in billing: the hook signature changes — repaired by T4"
        in section
    )
    assert section.count("repaired by T2") == 1, "the impact both children recorded is one line"


async def test_the_task_gates_blast_radius_findings_reach_the_report(tmp_path: Path) -> None:
    """`task_gate` reports — never halts on — a design impact the plan carries neither way, and the
    finding it wrote into the event is what a human reads here."""
    finding = (
        "the design's impact on 'catalog::api.reviews.list_reviews' in catalog is repaired by story "
        "'S2', but the plan records no impact on that component and no task cites 'S2' in story_ids"
    )
    led = _ledger(tmp_path)
    _full_plan_only_run(led)
    _blast_radius(led, "architect_design")
    _blast_radius(led, "developer", impacts=[], findings=[finding])

    await build_run_report(led).invoke_async("{}", led)

    section = _blast_radius_section_of((Path(led["run_dir"]) / "status.md").read_text())
    rows = [line for line in section.splitlines() if line.startswith("| developer")]
    assert rows == [f"| developer | `tasks.md` | 1 | 1 | 0 | {finding} |"]


async def test_status_renders_the_evidence_line_only_when_there_are_findings(
    tmp_path: Path,
) -> None:
    """`design_gate` does not refuse an
    integration point whose `evidence` is not a Lorekeeper component id; it records the offending
    points on its exit event, and this section is where a reader learns of them — one headline with
    the count, one bullet per point, after the roles' blocks and before the standing limitation. No
    findings, or a trace written before the key existed, renders no line at all: an absent finding is
    not a sentence, on the `_malformed_tasks_note` precedent."""
    findings = [
        "S1 / ts-seat-service GET /seats: 'SeatServiceImpl.getLeftTicketOfInterval in ts-seat-service'",
        "S2 / reporting GET /v1/reach: 'app.routes.reach'",
    ]
    led = _ledger(tmp_path / "flagged")
    _req_gate(led, "R1", "R2")
    _design_gate(led, {"S1": ["R1"], "S2": ["R2"]}, evidence_findings=findings)
    _task_gate(led, [_task("T1", "Add endpoint", reqs=["R1"], stories=["S1"])])
    _blast_radius(led, "architect_design")

    await build_run_report(led).invoke_async("{}", led)

    section = _blast_radius_section_of((Path(led["run_dir"]) / "status.md").read_text())
    line = (
        "**Evidence:** 2 integration point(s) cite evidence that is not a Lorekeeper component id:"
    )
    assert f"{line}\n- {findings[0]}\n- {findings[1]}" in section
    assert section.index("repaired by S2") < section.index(line), "after the roles' blocks"
    assert section.index(line) < section.index("A repair listed here is recorded, never verified")

    for name, recorded in (("clean", []), ("older", None)):
        led = _ledger(tmp_path / name)
        _req_gate(led, "R1")
        _design_gate(led, {"S1": ["R1"]}, evidence_findings=recorded)
        _task_gate(led, [_task("T1", "Add endpoint", reqs=["R1"], stories=["S1"])])
        await build_run_report(led).invoke_async("{}", led)
        status = (Path(led["run_dir"]) / "status.md").read_text()
        assert "**Evidence:**" not in status, name
        assert BLAST_RADIUS_HEADING in status, name


async def test_status_renders_the_verbosity_section(tmp_path: Path) -> None:
    """The three gates stash every field over
    its budget in `ledger[VERBOSITY_KEY]`, and this is where a reader learns of them — one line per
    finding, `<path> — <chars> chars (budget <budget>)`, after the impact analysis and before the
    matrix. A run with nothing over budget renders no section at all, and neither does a ledger written
    before the key existed: an absent finding is not a sentence. Reported, never refused — a run whose
    every field is over budget still completes."""
    findings = [
        {"path": "requirements[R1].acceptance_criteria[0]", "chars": 412, "budget": 200},
        {"path": "stories[S1].description", "chars": 2_100, "budget": 1_200},
    ]
    led = _ledger(tmp_path / "padded")
    _req_gate(led, "R1")
    _design_gate(led, {"S1": ["R1"]})
    _task_gate(led, [_task("T1", "Add endpoint", reqs=["R1"], stories=["S1"])])
    led[VERBOSITY_KEY] = findings

    await build_run_report(led).invoke_async("{}", led)

    status = (Path(led["run_dir"]) / "status.md").read_text()
    assert VERBOSITY_HEADING in status
    assert "requirements[R1].acceptance_criteria[0] — 412 chars (budget 200)" in status
    assert "stories[S1].description — 2100 chars (budget 1200)" in status
    assert status.index(BLAST_RADIUS_HEADING) < status.index(VERBOSITY_HEADING)
    assert status.index(VERBOSITY_HEADING) < status.index("## Traceability")

    for name, stashed in (("clean", []), ("older", None)):
        led = _ledger(tmp_path / name)
        _req_gate(led, "R1")
        _design_gate(led, {"S1": ["R1"]})
        _task_gate(led, [_task("T1", "Add endpoint", reqs=["R1"], stories=["S1"])])
        if stashed is not None:
            led[VERBOSITY_KEY] = stashed
        await build_run_report(led).invoke_async("{}", led)
        status = (Path(led["run_dir"]) / "status.md").read_text()
        assert VERBOSITY_HEADING not in status, name
        assert BLAST_RADIUS_HEADING in status, name


async def test_status_carries_the_tokens_per_role_table(tmp_path: Path) -> None:
    """`## Tokens per role` renders
    one row per recorder from `activity.usage_by_role(ledger)` in the ledger's order - input, output,
    cache read, cache write, grouped with thousands separators - and a `$` priced at the product card
    for the role's model id, read from the `role`/`settings` trace event written per built agent;
    `n/a` when no card matches (or no event names the role). A total row closes the table. Before
    `## Verbosity`; `""` - no section at all - when nothing was harvested."""
    led = _ledger(tmp_path / "priced")
    _req_gate(led, "R1")
    _design_gate(led, {"S1": ["R1"]})
    _task_gate(led, [_task("T1", "Add endpoint", reqs=["R1"], stories=["S1"])])
    led[VERBOSITY_KEY] = [{"path": "stories[S1].description", "chars": 2_100, "budget": 1_200}]
    for role, model_id in (
        ("business", "us.anthropic.claude-fable-5-1"),
        ("developer[S1]", "us.anthropic.claude-fable-5-1"),
        ("architect_design", "us.anthropic.claude-opus-5-20260301-v1:0"),
    ):
        append_trace(
            led,
            {
                "node": "role",
                "phase": "settings",
                "role": role,
                "model_id": model_id,
                "effort": "",
                "max_tokens": 32_000,
                "read_timeout": 600,
                "thinking_display": "off",
            },
        )
    led[USAGE_KEY] = {
        "business": {
            "inputTokens": 1_000_000,
            "outputTokens": 1_000_000,
            "cacheReadInputTokens": 1_000_000,
            "cacheWriteInputTokens": 1_000_000,
            "totalTokens": 4_000_000,
        },
        "architect_design": {
            "inputTokens": 12_345,
            "outputTokens": 678,
            "cacheReadInputTokens": 0,
            "cacheWriteInputTokens": 9,
        },
        "developer[S1]": {"inputTokens": 500_000, "outputTokens": 0},
    }

    await build_run_report(led).invoke_async("{}", led)

    status = (Path(led["run_dir"]) / "status.md").read_text()
    assert TOKENS_HEADING in status
    section = status[status.index(TOKENS_HEADING) : status.index(VERBOSITY_HEADING)]
    assert "| role | input | output | cache read | cache write | $ |" in section
    rows = [line for line in section.splitlines() if line.startswith("|")]
    assert rows[1] == "|---|---|---|---|---|---|"
    assert rows[2:] == [
        "| business | 1,000,000 | 1,000,000 | 1,000,000 | 1,000,000 | $80.03 |",
        "| architect_design | 12,345 | 678 | 0 | 9 | n/a |",
        "| developer[S1] | 500,000 | 0 | 0 | 0 | $5.50 |",
        "| **total** | 1,512,345 | 1,000,678 | 1,000,000 | 1,000,009 | $85.53 |",
    ], rows
    assert status.index(BLAST_RADIUS_HEADING) < status.index(TOKENS_HEADING)
    assert status.index(TOKENS_HEADING) < status.index(VERBOSITY_HEADING)
    assert status.index(VERBOSITY_HEADING) < status.index("## Traceability")

    for name, harvested in (("unmeasured", None), ("empty", {})):
        led = _ledger(tmp_path / name)
        _req_gate(led, "R1")
        _design_gate(led, {"S1": ["R1"]})
        _task_gate(led, [_task("T1", "Add endpoint", reqs=["R1"], stories=["S1"])])
        if harvested is not None:
            led[USAGE_KEY] = harvested
        await build_run_report(led).invoke_async("{}", led)
        status = (Path(led["run_dir"]) / "status.md").read_text()
        assert TOKENS_HEADING not in status, name
        assert BLAST_RADIUS_HEADING in status, name


async def test_verbosity_section_carries_the_overlap_lines(tmp_path: Path) -> None:
    """The two gates stash their duplication figures
    under `ledger[OVERLAP_KEY]`, and `## Verbosity` renders them as two lines after the findings and
    before the standing note — whole-number percentages, two-decimal ratios, `n/a` for a figure with
    nothing to measure. The section renders when findings **or** overlap exist, and stays absent
    when neither does."""
    story_notes = {
        "kind": "story_notes",
        "matched": 166,
        "total": 378,
        "share": 166 / 378,
        "ratio": None,
        "per_story": [
            {"story_id": "S-1", "matched": 10, "total": 20, "share": 0.5, "ratio": None},
            {"story_id": "S-2", "matched": 0, "total": 0, "share": None, "ratio": None},
        ],
    }
    task_story = {
        "kind": "task_story",
        "matched": 55,
        "total": 100,
        "share": 0.55,
        "ratio": 1.41,
        "per_story": [
            {"story_id": "S-1", "matched": 6, "total": 10, "share": 0.6, "ratio": 1.2},
            {"story_id": "S-2", "matched": 0, "total": 0, "share": None, "ratio": None},
        ],
    }
    story_line = (
        "**Story vs notes:** 44% (166 of 378 fragments) — S-1 50% (10 of 20), S-2 n/a (0 of 0)"
    )
    task_line = "**Task vs story:** 55% of identifiers, tasks/story length 1.41 — S-1 60% / 1.20, S-2 n/a / n/a"

    led = _ledger(tmp_path / "both")
    _req_gate(led, "R1")
    _design_gate(led, {"S1": ["R1"]})
    _task_gate(led, [_task("T1", "Add endpoint", reqs=["R1"], stories=["S1"])])
    led[VERBOSITY_KEY] = [{"path": "stories[S1].description", "chars": 2_100, "budget": 1_200}]
    led[OVERLAP_KEY] = [story_notes, task_story]
    await build_run_report(led).invoke_async("{}", led)
    status = (Path(led["run_dir"]) / "status.md").read_text()
    finding = "stories[S1].description — 2100 chars (budget 1200)"
    standing = "Measured, never refused"
    assert story_line in status and task_line in status
    assert status.index(VERBOSITY_HEADING) < status.index(finding) < status.index(story_line)
    assert status.index(story_line) < status.index(task_line) < status.index(standing)
    assert status.index(standing) < status.index("## Traceability")

    overlap_only = _ledger(tmp_path / "overlap-only")
    _req_gate(overlap_only, "R1")
    _design_gate(overlap_only, {"S1": ["R1"]})
    _task_gate(overlap_only, [_task("T1", "Add endpoint", reqs=["R1"], stories=["S1"])])
    overlap_only[VERBOSITY_KEY] = []
    overlap_only[OVERLAP_KEY] = [story_notes, {"kind": "bogus"}, "not a report"]
    await build_run_report(overlap_only).invoke_async("{}", overlap_only)
    status = (Path(overlap_only["run_dir"]) / "status.md").read_text()
    assert VERBOSITY_HEADING in status and story_line in status
    assert "**Task vs story:**" not in status, "an unreadable entry is skipped, never rendered"
    assert "field(s) of this run's artifacts" not in status, "no findings, no findings headline"
    assert status.index(BLAST_RADIUS_HEADING) < status.index(VERBOSITY_HEADING)
    assert status.index(VERBOSITY_HEADING) < status.index("## Traceability")

    for name, stashed in (("empty", []), ("older", None)):
        led = _ledger(tmp_path / name)
        _req_gate(led, "R1")
        _design_gate(led, {"S1": ["R1"]})
        _task_gate(led, [_task("T1", "Add endpoint", reqs=["R1"], stories=["S1"])])
        led[VERBOSITY_KEY] = []
        if stashed is not None:
            led[OVERLAP_KEY] = stashed
        await build_run_report(led).invoke_async("{}", led)
        status = (Path(led["run_dir"]) / "status.md").read_text()
        assert VERBOSITY_HEADING not in status, name


async def test_an_uncovered_requirement_is_stated_under_the_table(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    _req_gate(led, "R1", "R3")
    _task_gate(led, [_task("T1", "Add endpoint", reqs=["R1"])])

    await build_run_report(led).invoke_async("{}", led)

    status = (Path(led["run_dir"]) / "status.md").read_text()
    assert "**Uncovered requirements:** R3 — no task cites them." in status
    assert "Every requirement is cited by at least one task." not in status


async def test_an_implemented_run_reports_the_implementation_and_the_authoritative_diff(
    tmp_path: Path,
) -> None:
    led = _ledger(tmp_path, implement_code=True)
    _req_gate(led, "R1")
    _design_gate(led, {"S1": ["R1"]})
    _task_gate(
        led,
        [_task("T1", "Add endpoint", stories=["S1"], done=True)],
        implemented=True,
        implementation={
            "requirement_ids": ["R1"],
            "files_added": ["src/a.py"],
            "files_modified": [],
            "tests_added": ["tests/test_a.py"],
            "test_command": "pytest -q",
        },
        unverified={"tests/test_a.py::test_case": "not a file inside the run workspace"},
    )
    workspace = Path(led["workspace"])
    (workspace / "src").mkdir(parents=True)
    (workspace / "src" / "a.py").write_text("x = 1\n")

    payload = json.dumps(
        {
            "build_ok": True,
            "tests_passed": 3,
            "tests_failed": 0,
            "failures": ["a flaky one"],
            "status_markdown": "## Executer\nall green",
        }
    )
    await build_run_report(led).invoke_async(payload, led)

    status = (Path(led["run_dir"]) / "status.md").read_text()
    assert "**Mode:** implemented" in status
    assert "**Build:** ok · **Tests passed:** 3 · **Tests failed:** 0" in status
    assert "- **Files added:** `src/a.py`" in status
    assert "- **Files modified:** —" in status
    assert "- **Test command:** `pytest -q`" in status
    assert "`tests/test_a.py::test_case` — not a file inside the run workspace" in status
    assert "## Workspace diff — authoritative" in status
    assert "### Files changed (1, complete)" in status
    assert "### Hunks" not in status
    assert "The hunks are in `diff.patch` beside this page (" in status
    assert "is `diff.patch` in the run directory" in status
    assert (Path(led["run_dir"]) / "diff.patch").is_file()
    assert "## Integration report\n\n## Executer\nall green" in status
    assert "## Failures\n\n- a flaky one" in status


async def test_an_implementing_run_that_recorded_no_implementation_says_so(tmp_path: Path) -> None:
    led = _ledger(tmp_path, implement_code=True)
    _req_gate(led, "R1")
    _task_gate(led, [_task("T1", "Add endpoint")])

    await build_run_report(led).invoke_async("{}", led)

    status = (Path(led["run_dir"]) / "status.md").read_text()
    assert "recorded no `Implementation`. Nothing landed" in status
    assert "the plan above is the whole output" in status


#
# The build line, and the *two* conflations one boolean must not carry.
#
# First: `failed` and `there was nothing to build` are different facts. `Build: failed · Tests passed: 0
# · Tests failed: 0` from a run whose workspace was not mounted into the Executer's container is a
# sentence a reader takes as "the generated code is broken" when what it records is "the Executer
# never saw the generated code". `workspace_present` separates those, and its four states are asserted
# below.
#
# Second: *inside* `failed`, "the code did not compile" and "`mvn` exited non-zero because tests
# failed" are different facts too, and `build_ok` alone would carry both: a baseline that ships
# already-failing tests renders `failed` for a tree that compiles. `compiled` separates those, and every
# render below carries a note.
#


async def _status_for(tmp_path: Path, payload: dict[str, object]) -> str:
    """`status.md` for an implementing run whose Executer returned `payload`."""
    led = _ledger(tmp_path, implement_code=True)
    _req_gate(led, "R1")
    _task_gate(led, [_task("T1", "Add endpoint", done=True)])
    await build_run_report(led).invoke_async(json.dumps(payload), led)
    return (Path(led["run_dir"]) / "status.md").read_text()


async def test_a_workspace_that_was_not_there_to_build_is_not_reported_as_a_failure(
    tmp_path: Path,
) -> None:
    """The report of a run whose Executer never saw the workspace."""
    status = await _status_for(
        tmp_path,
        {
            "build_ok": False,
            "workspace_present": False,
            "tests_passed": 0,
            "tests_failed": 0,
            "status_markdown": "no project in the working directory",
        },
    )
    assert "**Build:** not attempted (no workspace to build)" in status
    assert "**Build:** failed" not in status
    assert "**Nothing from this run was built.**" in status
    assert "This is not a build failure of the generated code" in status


async def test_a_real_build_failure_is_still_reported_as_failed(tmp_path: Path) -> None:
    """The other half. Softening a genuine failure would trade one misreading for its mirror.

    This payload says `build_ok=False` with the workspace there and never mentions compilation, so a bare
    `**Build:** failed` would claim a fact the report does not contain: the same shape is true of a tree
    that compiles, and `failed` is documented as *the only state that says the generated code is broken*.
    The header says which of the two it cannot tell apart, so `failed` is still reported — nothing is
    softened — while the accusation is withheld until a field carries it.
    """
    status = await _status_for(
        tmp_path,
        {
            "build_ok": False,
            "workspace_present": True,
            "tests_passed": 1,
            "tests_failed": 4,
            "status_markdown": "compilation failed in two modules",
        },
    )
    assert (
        "**Build:** failed (compilation unstated) · **Tests passed:** 1 · **Tests failed:** 4"
        in status
    )
    # Still a failure, and still not one of the other three presence states.
    assert "not attempted" not in status
    assert "**Build:** unknown" not in status


async def test_a_failure_the_executer_says_compiled_is_not_reported_as_broken_code(
    tmp_path: Path,
) -> None:
    """A tree that compiles and whose tests fail, rendered honestly.

    `mvn` reports BUILD FAILURE for a service *only because surefire found test failures* while the tree
    compiles. With `compiled` stated, the header carries the distinction rather than leaving a
    reader to find it eight sections down in the Executer's own prose.

    The header is not `failed (compiled; tests failed)` — that names a cause no field in the report
    establishes — and the note does not open `**This is not evidence the generated code is broken.**` — an
    exoneration on a wider axis than `compiled` supports, since failing tests of the generated code *are*
    evidence it is broken. Both are asserted absent below.
    """
    status = await _status_for(
        tmp_path,
        {
            "build_ok": False,
            "compiled": True,
            "workspace_present": True,
            "tests_passed": 42,
            "tests_failed": 8,
            "status_markdown": "BUILD FAILURE from surefire only; both modules compiled",
        },
    )
    assert "**Build:** failed (compiled) · **Tests passed:** 42 · **Tests failed:** 8" in status
    assert "**The failure here is not a compilation failure.**" in status
    assert "exited non-zero" in status
    # The header states the field's content and never a cause it has no field for.
    assert "**Build:** failed (compiled; tests failed)" not in status
    # And the note exonerates on the axis `compiled` covers, not on "broken".
    assert "**This is not evidence the generated code is broken.**" not in status
    # The accusation belongs to one state only, and this is not it.
    assert "**Build:** failed (did not compile)" not in status
    assert "**Build:** failed (compilation unstated)" not in status


async def test_a_compiled_failure_does_not_name_tests_the_report_says_did_not_fail(
    tmp_path: Path,
) -> None:
    """The payload that falsifies `failed (compiled; tests failed)`.

    A build that compiles and still exits non-zero with **zero** failing tests is the ordinary shape of
    a checkstyle, enforcer, shade or coverage-threshold failure. A header of
    `failed (compiled; tests failed)` on the same line as `**Tests failed:** 0` would name a cause that
    its own next field denies — from two facts (`build_ok: false`, `compiled: true`) that
    establish only that the failure came after the compilation.

    Both halves are asserted: the header says what the fields say, and the note is careful enough to
    name the alternatives rather than picking one.
    """
    status = await _status_for(
        tmp_path,
        {
            "build_ok": False,
            "compiled": True,
            "workspace_present": True,
            "tests_passed": 42,
            "tests_failed": 0,
            "status_markdown": "checkstyle violation in 2 files; all modules compiled",
        },
    )
    assert "**Build:** failed (compiled) · **Tests passed:** 42 · **Tests failed:** 0" in status
    assert "**Build:** failed (compiled; tests failed)" not in status, (
        "the header may not name tests as the cause: the count on the same line says none failed, and "
        "no field in the report says what did"
    )
    assert "so what failed is tests it ran" not in status, "and neither may the note"
    assert "**This report does not say which:**" in status
    assert "style or packaging step" in status


async def test_a_failure_that_did_not_compile_is_the_one_state_that_says_the_code_is_broken(
    tmp_path: Path,
) -> None:
    """The other half of the split, and the reason the split is not a softening.

    Splitting `failed` would be worthless if it left no state able to say the tree is broken. This is
    that state, it is reached only when the Executer says so, and its note says so in as many words.
    """
    status = await _status_for(
        tmp_path,
        {
            "build_ok": False,
            "compiled": False,
            "workspace_present": True,
            "tests_passed": 0,
            "tests_failed": 0,
            "status_markdown": "javac: cannot find symbol",
        },
    )
    assert (
        "**Build:** failed (did not compile) · **Tests passed:** 0 · **Tests failed:** 0" in status
    )
    assert "**The generated code did not compile.**" in status
    assert "**Build:** failed (compiled; tests failed)" not in status
    assert "**Build:** failed (compilation unstated)" not in status


async def test_a_report_recorded_before_the_compiled_field_existed_asserts_neither_fact(
    tmp_path: Path,
) -> None:
    """The path of a report without a compilation value.

    An older report has no compilation value to offer, and neither does a live
    report whose model declined to say — the live path serialises every field, so `"compiled": null`
    arrives where a hand-written payload simply omits the key. Both must render the form that claims
    neither fact, because both said neither.
    """
    payloads: tuple[tuple[str, dict[str, object]], ...] = (
        (
            "key-absent",
            {
                "build_ok": False,
                "workspace_present": True,
                "tests_passed": 0,
                "tests_failed": 3,
                "status_markdown": "Build: failed",
            },
        ),
        (
            "explicit-null",
            {
                "build_ok": False,
                "compiled": None,
                "workspace_present": True,
                "tests_passed": 0,
                "tests_failed": 3,
                "status_markdown": "Build: failed",
            },
        ),
    )
    for label, payload in payloads:
        status = await _status_for(tmp_path / label, payload)
        assert "**Build:** failed (compilation unstated)" in status, label
        assert "did not report whether the code compiled" in status, label
        assert "cannot be told apart from here" in status, label
        # Neither fact asserted: not the accusation, not the exoneration.
        assert "**The generated code did not compile.**" not in status, label
        assert "**Build:** failed (compiled; tests failed)" not in status, label


async def test_an_unreadable_compiled_flag_degrades_rather_than_raising(tmp_path: Path) -> None:
    """`compiled` is matched against `True`/`False` by identity, exactly as `workspace_present` is.

    The payload reaching `run_report` is raw parsed JSON, not a validated `IntegrationReport`, so the
    value can be any JSON type. A truthiness test would read `0` as *it did not compile* — an
    accusation — and `"false"` as its opposite, which is worse than reading nothing. And nothing here
    may raise: `run_report` runs after every gate has passed, so a bad field costs a sentence and
    never the document.
    """
    for index, bad in enumerate(("yes", "true", 1, 0, [], {"compiled": True})):
        status = await _status_for(
            tmp_path / f"bad-compiled-{index}",
            {
                "build_ok": False,
                "compiled": bad,
                "workspace_present": True,
                "tests_passed": 0,
                "tests_failed": 1,
                "status_markdown": "unclear",
            },
        )
        assert "**Build:** failed (compilation unstated)" in status, bad
        assert "reported an unreadable value for whether the code compiled" in status, bad
        assert "**The generated code did not compile.**" not in status, bad


async def test_every_failed_build_render_now_carries_a_note(tmp_path: Path) -> None:
    """`failed` carries a note, like every other state.

    Every passing render carries "a green build is not acceptance"; `not attempted` carries its own;
    `unknown` carries its own. `failed` — the one state documented as saying the generated code is
    broken — carries one too. Asserted over every value `compiled` can take, so a branch that returns
    `[]` fails here rather than shipping.
    """
    for index, compiled in enumerate((True, False, None, "yes")):
        status = await _status_for(
            tmp_path / f"noted-{index}",
            {
                "build_ok": False,
                "compiled": compiled,
                "workspace_present": True,
                "tests_passed": 0,
                "tests_failed": 1,
                "status_markdown": "see above",
            },
        )
        rest = status.partition("**Build:** failed")[2]
        assert rest, compiled
        # The note is its own paragraph directly under the header line, which is where a skim lands.
        note = rest.split("\n\n")[1]
        assert note.startswith("**"), (compiled, note)
        assert "## Documents" not in note, compiled


async def test_an_unreadable_build_ok_is_neither_a_pass_nor_a_failure(tmp_path: Path) -> None:
    """`build_ok` is matched by identity too — and this is what truthiness would cost.

    An *unreadable value* resolves under truthiness in the **favourable** direction:
    `{"build_ok": "false"}` would render `**Build:** ok` under a note asserting
    that the Executer reported the build command exited 0 — the strongest positive claim this document
    makes, produced by the one value in the payload that said the opposite.

    The shape is reachable because the payload is raw parsed JSON: `payload_of` returns a validated model
    dump only when the role emitted structured output.

    Both directions are asserted, because the mirror fix is just as wrong: reading anything that is not
    `True` as a failure would assert the `failed` family — the one documented as saying the generated
    code is broken — from a value that said nothing readable.
    """
    for index, bad in enumerate(("false", "true", 1, 0, [], {"build_ok": True}, None)):
        status = await _status_for(
            tmp_path / f"bad-build-ok-{index}",
            {
                "build_ok": bad,
                "compiled": False,
                "workspace_present": True,
                "tests_passed": 0,
                "tests_failed": 0,
                "status_markdown": "unclear",
            },
        )
        assert "**Build:** unknown (no readable exit status)" in status, bad
        assert "**Whether the build passed is unknown.**" in status, bad
        assert "**Build:** ok" not in status, bad
        assert "**Build:** failed" not in status, bad
        assert "**A green build is not acceptance.**" not in status, bad


async def test_a_claimed_pass_beside_a_failed_compilation_says_so(tmp_path: Path) -> None:
    """The `ok` arm reads `compiled` too — for the contradiction, not for the header.

    `{"build_ok": true, "compiled": false}` must not render an unqualified `**Build:** ok`, discarding
    the one field in the whole report that says the generated code is broken. It is the same shape as a
    claimed pass beside an absent workspace, which gets a self-contradiction note.

    The header stays `ok`, deliberately: the exit status is all `ok` names and the report does claim it.
    What must not happen is the `compiled: false` never appearing in the build line at all.
    """
    status = await _status_for(
        tmp_path,
        {
            "build_ok": True,
            "compiled": False,
            "workspace_present": True,
            "tests_passed": 3,
            "tests_failed": 0,
            "status_markdown": "BUILD SUCCESS, but javac reported errors",
        },
    )
    assert "**Build:** ok · **Tests passed:** 3 · **Tests failed:** 0" in status
    assert "**A green build is not acceptance.**" in status
    assert "that the code did not compile" in status
    assert "only one of the two can be true" in status


async def test_the_pre_2026_08_19_sentence_is_only_written_where_it_is_true(tmp_path: Path) -> None:
    """The two `compilation unstated` clauses share a header and must not share their history sentence.

    The sentence saying that every report recorded before the field existed is in this state is false
    in the `unreadable` half — the field was there and held something unusable, which is what the clause
    in front of it says — and not unconditional in the `unstated` half, where the same older report
    renders `unknown` or `not attempted` on any other combination of the two fields it *did* have.
    """
    unstated = await _status_for(
        tmp_path / "unstated",
        {
            "build_ok": False,
            "workspace_present": True,
            "tests_passed": 0,
            "tests_failed": 3,
            "status_markdown": "Build: failed",
        },
    )
    assert "**Build:** failed (compilation unstated)" in unstated
    assert "the field did not exist for it to set" in unstated
    assert "said the workspace was there and the build did not exit 0" in unstated, (
        "the historical claim is conditional on the two facts that reach this state, because the same "
        "report renders `unknown` or `not attempted` without them"
    )

    unreadable = await _status_for(
        tmp_path / "unreadable",
        {
            "build_ok": False,
            "compiled": "yes",
            "workspace_present": True,
            "tests_passed": 0,
            "tests_failed": 3,
            "status_markdown": "Build: failed",
        },
    )
    assert "**Build:** failed (compilation unstated)" in unreadable
    assert "reported an unreadable value for whether the code compiled" in unreadable
    assert "the field did not exist for it to set" not in unreadable, (
        "the field existed and was set to something unusable: a report from before it existed cannot be "
        "in this half of the state"
    )


async def test_compilation_does_not_disturb_the_workspace_presence_states(tmp_path: Path) -> None:
    """The scope, pinned: only the `workspace present, build failed` arm reads
    `compiled`.

    The other three arms are not statements about a compilation the Executer attempted — with no
    workspace there was nothing of this run to compile, and with presence unstated the report cannot
    say whether there was. So `compiled` is deliberately not read there, and a later edit that
    "harmonises" the four arms by folding it in has to break this test to do it.
    """
    absent = await _status_for(
        tmp_path / "absent",
        {
            "build_ok": False,
            "compiled": False,
            "workspace_present": False,
            "tests_passed": 0,
            "tests_failed": 0,
            "status_markdown": "nothing here",
        },
    )
    assert "**Build:** not attempted (no workspace to build)" in absent
    assert "**Build:** failed" not in absent

    unstated = await _status_for(
        tmp_path / "unstated",
        {
            "build_ok": False,
            "compiled": True,
            "tests_passed": 0,
            "tests_failed": 0,
            "status_markdown": "unclear",
        },
    )
    assert "**Build:** unknown (nothing to build, or a failed build)" in unstated
    assert "**Build:** failed" not in unstated


async def test_compilation_alone_is_not_what_says_an_executer_ran(tmp_path: Path) -> None:
    """`build_ok`'s presence is the sole signal, and `compiled` must not become a second one.

    Same argument `workspace_present` already carries: a fact *about* a build that was reported is not
    a report that one happened. A payload carrying only `compiled` gets no build line at all.
    """
    status = await _status_for(tmp_path, {"compiled": True, "tasks": []})
    assert "**Build:**" not in status
    assert "**Tests passed:**" not in status


async def test_a_successful_build_is_still_reported_as_ok_and_not_as_acceptance(
    tmp_path: Path,
) -> None:
    """`ok` keeps its exact wording — and says what it is not. Nothing in this pipeline checks that a
    requirement was met, so a green build must not read as the requirements being satisfied."""
    status = await _status_for(
        tmp_path,
        {
            "build_ok": True,
            "workspace_present": True,
            "tests_passed": 2,
            "tests_failed": 0,
            "status_markdown": "all green",
        },
    )
    assert "**Build:** ok · **Tests passed:** 2 · **Tests failed:** 0" in status
    assert "**Build:** failed" not in status
    assert "**A green build is not acceptance.**" in status
    assert "not evidence the requirements above are satisfied" in status


async def test_a_report_from_before_the_workspace_field_existed_renders_as_unknown(
    tmp_path: Path,
) -> None:
    """An older payload must still render, and must not be dressed up as either fact.

    A payload without the field is an ordinary case, so `unknown` is not a corner case.
    """
    status = await _status_for(
        tmp_path,
        {
            "build_ok": False,
            "tests_passed": 0,
            "tests_failed": 0,
            "status_markdown": "Build: failed",
        },
    )
    assert "**Build:** unknown (nothing to build, or a failed build)" in status
    assert "**Build:** failed" not in status
    assert "**The build state is unknown, not failed.**" in status
    assert "did not report whether the run workspace was present" in status
    assert "Do not read this as the generated code being broken" in status


async def test_an_older_passing_report_keeps_its_ok_but_says_it_is_unattributed(
    tmp_path: Path,
) -> None:
    """The header string is unchanged for a pass — `tests/integration/test_graph_routing.py` pins it
    and an Executer that says it built is still saying so. What the silence costs is said below it.
    """
    status = await _status_for(
        tmp_path,
        {
            "build_ok": True,
            "tests_passed": 3,
            "tests_failed": 0,
            "status_markdown": "built and tested in the sandbox",
        },
    )
    assert "**Build:** ok · **Tests passed:** 3 · **Tests failed:** 0" in status
    assert "**What was built is unattributed.**" in status
    assert "not necessarily a build of this run's code" in status


async def test_a_malformed_workspace_flag_degrades_rather_than_raising(tmp_path: Path) -> None:
    """`run_report` runs after every gate has passed, so a bad field must cost a sentence, never the
    `status.md` itself. A value that is not a boolean is not guessed at either — `"yes"`, `1` and `0`
    are all unread, and the report says the value was unreadable rather than pretending to silence.
    """
    for index, bad in enumerate(("yes", 1, 0, [], {"present": True})):
        status = await _status_for(
            tmp_path / f"bad-{index}",
            {
                "build_ok": False,
                "workspace_present": bad,
                "tests_passed": 0,
                "tests_failed": 0,
                "status_markdown": "unclear",
            },
        )
        assert "**Build:** unknown (nothing to build, or a failed build)" in status, bad
        assert "reported an unreadable value for whether the run workspace was present" in status
        assert "**Build:** failed" not in status


async def test_an_executer_reporting_a_build_without_a_workspace_is_shown_as_contradictory(
    tmp_path: Path,
) -> None:
    """A pass with no workspace to have passed on is a self-contradiction, and it is reported as
    `not attempted`: whatever succeeded, it cannot have been a build of this run's code."""
    status = await _status_for(
        tmp_path,
        {
            "build_ok": True,
            "workspace_present": False,
            "tests_passed": 9,
            "tests_failed": 0,
            "status_markdown": "green",
        },
    )
    assert "**Build:** not attempted (no workspace to build)" in status
    assert "**The integration pass's report contradicts itself:**" in status
    assert "**Build:** ok" not in status


async def test_a_run_with_no_executer_says_nothing_about_a_build_at_all(tmp_path: Path) -> None:
    """`build_ok`'s presence is what says an Executer ran, so a
    payload without it gets no build line — not a fourth state, and not `unknown`."""
    status = await _status_for(tmp_path, {"tasks": []})
    assert "**Build:**" not in status
    assert "**Tests passed:**" not in status
    assert "**Mode:** implemented" in status


#
# The seventh state: **the integration pass did not finish.**
#
# The six above are all readings of a report an Executer wrote about a build it ran. This one is the
# case where there is no such report, because `nodes/integration.py` caught an exception out of the role
# and wrote the report itself. It has to come first and win over every other branch: when the stage
# did not finish, `build_ok: false` is a value the pipeline recorded on the role's behalf and
# `compiled`/`workspace_present` are unstated because nothing was observed — so reading any of them as
# a build verdict would be the same category error the six states exist to prevent, arrived at from a
# new direction.
#


async def test_a_stage_that_did_not_finish_is_not_reported_as_a_build_at_all(
    tmp_path: Path,
) -> None:
    """The payload `nodes/integration.py` substitutes, rendered.

    Every assertion is one of the misreadings this state exists to prevent: it must not say `failed`
    (there was no build to fail), it must not say the workspace was missing (nothing checked), and it
    must carry the reason where a reader of the header will see it.
    """
    status = await _status_for(
        tmp_path,
        {
            "build_ok": False,
            "compiled": None,
            "workspace_present": None,
            "did_not_finish": "EventLoopException: tool 'sandbox_file_editor' is not permitted",
            "tests_passed": 0,
            "tests_failed": 0,
            "failures": ["EventLoopException: tool 'sandbox_file_editor' is not permitted"],
            "status_markdown": "written by the pipeline",
        },
    )
    assert "**Build:** not attempted (the integration pass did not finish)" in status
    assert "**Build:** failed" not in status
    assert "**Build:** unknown" not in status
    assert "no workspace to build" not in status
    assert "**The integration pass did not finish, so nothing here is a build verdict.**" in status
    assert "**Reason the stage did not finish:** EventLoopException: tool " in status


async def test_the_stage_failure_wins_over_a_workspace_the_report_says_was_present(
    tmp_path: Path,
) -> None:
    """Branch order, asserted rather than left to reading order.

    A report can carry both — the Executer's own structured output allows it, and a future substituted
    report might record what it knew before it stopped. `did_not_finish` still wins, because a stage
    that did not finish cannot have a build verdict whatever else it managed to observe: without this
    branch **this** payload renders `failed (compilation unstated)` and reads as a broken tree.

    That last clause is stated of this payload and not of the frame's own:
    `nodes/integration.py` leaves `workspace_present` unstated, and
    the `failed` family is only reachable with it `True`, so the frame's report would render
    `unknown (nothing to build, or a failed build)` without the branch — a vaguer misreading than a
    broken tree, and still worth removing. `workspace_present: true` below is what makes this the
    payload the strong claim is true of.
    """
    status = await _status_for(
        tmp_path,
        {
            "build_ok": False,
            "workspace_present": True,
            "did_not_finish": "RuntimeError: the container went away",
            "tests_passed": 0,
            "tests_failed": 0,
            "status_markdown": "written by the pipeline",
        },
    )
    assert "**Build:** not attempted (the integration pass did not finish)" in status
    assert "**Build:** failed" not in status
    assert "compilation unstated" not in status


async def test_a_stage_failure_beside_a_claimed_pass_is_shown_as_contradictory(
    tmp_path: Path,
) -> None:
    """The same discipline `not attempted` already applies to a pass with no workspace.

    Only a model can produce this shape — the substituted report always says `build_ok: false` — and
    the honest render is to take the qualifier, keep the state, and say in as many words that the
    report disagrees with itself rather than picking the cheerier half.
    """
    status = await _status_for(
        tmp_path,
        {
            "build_ok": True,
            "compiled": True,
            "workspace_present": True,
            "did_not_finish": "I ran out of time",
            "tests_passed": 9,
            "tests_failed": 0,
            "status_markdown": "green",
        },
    )
    assert "**Build:** not attempted (the integration pass did not finish)" in status
    assert "**Build:** ok" not in status
    assert "**The report contradicts itself:**" in status


@pytest.mark.parametrize("value", [None, "", "   "], ids=["null", "empty", "whitespace"])
async def test_a_report_that_says_nothing_about_finishing_renders_exactly_as_before(
    tmp_path: Path, value: object
) -> None:
    """The scope guard, and the reason the field defaults to `None` rather than to `""`.

    Every report without this field, and every report from a stage that *did* finish,
    is in one of these three shapes, and the field must not change those renders.
    """
    payload: dict[str, object] = {
        "build_ok": True,
        "compiled": True,
        "workspace_present": True,
        "tests_passed": 2,
        "tests_failed": 0,
        "status_markdown": "green",
    }
    if value is not None:
        payload["did_not_finish"] = value
    status = await _status_for(tmp_path, payload)
    assert "**Build:** ok · **Tests passed:** 2 · **Tests failed:** 0" in status
    assert "did not finish" not in status
    assert "**A green build is not acceptance.**" in status


async def test_an_unreadable_stage_reason_is_still_reported_as_a_stage_failure(
    tmp_path: Path,
) -> None:
    """`did_not_finish: true` is a claim, badly expressed — and discarding it would be worse.

    The payload reaching `run_report` is raw parsed JSON, so anything can arrive in a `str | None`
    field. This is the one place in the build line where a non-`None` unreadable value is *not*
    downgraded to silence: the other two fields are facts about a build, so an unusable value leaves
    the report unable to say anything, whereas an unusable value here still says a stage did not
    finish and only the reason is lost. Saying so with the reason marked unreadable is more honest
    than rendering a build verdict for a stage that reported it did not run.
    """
    status = await _status_for(
        tmp_path,
        {
            "build_ok": False,
            "workspace_present": True,
            "did_not_finish": True,
            "tests_passed": 0,
            "tests_failed": 0,
            "status_markdown": "?",
        },
    )
    assert "**Build:** not attempted (the integration pass did not finish)" in status
    assert "the reason it recorded is not readable text" in status
    assert "**Build:** failed" not in status


@pytest.mark.parametrize(
    "value",
    [False, 0, 0.0, [], {}],
    ids=["false", "zero", "zero-float", "empty-list", "empty-dict"],
)
async def test_the_fields_own_negation_does_not_erase_the_build_verdict(
    tmp_path: Path, value: object
) -> None:
    """`did_not_finish: false` is a model saying *no, it did finish* — not an unreadable reason.

    The field's **name** reads like a boolean and its type is `str | None`, so this is the answer a
    model will write when it answers the name rather than the schema. Treating every non-string as "the
    stage did not finish, reason unreadable" would discard a whole green build verdict: a report with
    50 tests passed and a successful build would render
    `**Build:** not attempted (the integration pass did not finish)` with the reason
    `(recorded, but the reason it recorded is not readable text)`.

    Grouped with `None` rather than with the unreadable claim, because a falsy value is the field's own
    negation. Every other non-string keeps the unreadable-reason claim — asserted one test up, so the
    two halves cannot be collapsed into each other in either direction.
    """
    status = await _status_for(
        tmp_path,
        {
            "build_ok": True,
            "compiled": True,
            "workspace_present": True,
            "did_not_finish": value,
            "tests_passed": 50,
            "tests_failed": 0,
            "status_markdown": "green",
        },
    )
    assert "**Build:** ok · **Tests passed:** 50 · **Tests failed:** 0" in status
    assert "did not finish" not in status
    assert "the reason it recorded is not readable text" not in status


async def test_the_stage_failure_note_does_not_put_words_in_the_reports_mouth(
    tmp_path: Path,
) -> None:
    """The seventh state has two producers, and the note describes both.

    `contracts.IntegrationReport.did_not_finish` is part of the forced-output schema the Executer fills, so
    a model can set it beside its own compilation flag, workspace flag and test counts. A note asserting
    that the pipeline caught the failure, that both flags are unstated, and that "the test counts above
    are zeros this pipeline wrote" would contradict `· **Tests passed:** 50 ·
    **Tests failed:** 8` on the adjacent line.

    Both producers are driven here. The claims are chosen from the fields, and the one thing that
    *does* distinguish the producers — the `executer`/`unfinished` trace event, which only the in-code
    catch writes — is what the note points a reader at.
    """
    model_written = await _status_for(
        tmp_path / "model",
        {
            "build_ok": False,
            "compiled": True,
            "workspace_present": True,
            "tests_passed": 50,
            "tests_failed": 8,
            "did_not_finish": "I ran out of context before I could finish the build",
            "status_markdown": "partial",
        },
    )
    assert "**Build:** not attempted (the integration pass did not finish)" in model_written
    assert "zeros this pipeline wrote" not in model_written, (
        "the counts on the line above are 50 and 8: a note calling them zeros the pipeline wrote is "
        "contradicted by the header it sits under"
    )
    assert "both unstated" not in model_written, "this report states both of them"
    assert "are not counts from a build this pipeline observed" in model_written
    assert "also carries build facts" in model_written
    assert (
        "`integration`/`unfinished` event" in model_written
    ), "the note may not name an author it cannot know; it names the one record that distinguishes them"

    substituted = await _status_for(
        tmp_path / "frame",
        {
            "build_ok": False,
            "compiled": None,
            "workspace_present": None,
            "tests_passed": 0,
            "tests_failed": 0,
            "did_not_finish": "EventLoopException: tool 'sandbox_file_editor' is not permitted",
            "status_markdown": "written by the pipeline",
        },
    )
    # The frame's own payload keeps the stronger wording, because for it the wording is true.
    assert "are zeros, not counts of tests" in substituted
    assert "both unstated" in substituted
    assert "also carries build facts" not in substituted


async def test_a_stage_failure_alone_is_not_what_says_an_executer_ran(tmp_path: Path) -> None:
    """`build_ok`'s presence is still the only signal, now for a third field.

    `workspace_present` and `compiled` are both deliberately excluded from that role, and this field
    joins them for a stronger reason than either: it is written by the *pipeline*, so letting it
    conjure a build line would let a node that never ran be reported on."""
    status = await _status_for(tmp_path, {"did_not_finish": "RuntimeError: boom", "tasks": []})
    assert "**Build:**" not in status
    assert "**Tests passed:**" not in status
    assert "**Mode:** implemented" in status


async def test_a_failed_diff_render_uses_the_plain_heading_so_it_cannot_claim_authority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rendering that failed is the one thing in this report that must not claim authority, and
    `DIFF UNAVAILABLE` is said verbatim so it cannot be read as an empty diff."""
    from autonomous_agent.nodes import diff as diff_module

    def explode(_workspace: Path) -> object:
        raise OSError("git is not installed")

    monkeypatch.setattr(diff_module, "render_workspace_diff", explode)
    led = _ledger(tmp_path, implement_code=True)
    _req_gate(led, "R1")
    _task_gate(led, [_task("T1", "Add endpoint")])

    await build_run_report(led).invoke_async("{}", led)

    status = (Path(led["run_dir"]) / "status.md").read_text()
    assert "## Workspace diff\n" in status
    assert "## Workspace diff — authoritative" not in status
    assert "DIFF UNAVAILABLE" in status
    assert "not the same as an empty diff" in status
    assert "do not read it as nothing having been written" in status


async def test_run_report_records_its_own_exit_with_the_row_count(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    _req_gate(led, "R1")
    _task_gate(led, [_task("T1", "Add endpoint"), _task("T2", "Add tests")])

    await build_run_report(led).invoke_async("{}", led)

    event = next(e for e in read_trace(led) if e["node"] == "run_report")
    assert event == {"node": "run_report", "phase": "exit", "rows": 2}


async def test_run_report_survives_a_payload_it_cannot_read(tmp_path: Path) -> None:
    """The incoming payload is used for exactly one thing — the Executer's build and test counts —
    so an unreadable one costs those and nothing else."""
    led = _ledger(tmp_path)
    _req_gate(led, "R1")
    _task_gate(led, [_task("T1", "Add endpoint")])

    await build_run_report(led).invoke_async("the build went fine, I think", led)

    status = (Path(led["run_dir"]) / "status.md").read_text()
    assert "**Mode:** plan only" in status
    assert "**Build:**" not in status


def test_coverage_resolves_an_ears_sub_clause_citation(tmp_path: Path) -> None:
    """`status.md` must not claim a total traceability failure over a numbering convention.

    Requirements are numbered `1`..`3`; a task citing criterion `1.4` discharges requirement `1`.
    Comparing the two by equality instead of through `contracts.resolve_requirement_id` would report
    **every** requirement of a run whose Developer followed the shipped guidance - `_Requirements: 1.2,
    3.1_`, per `engineering-implementation-guidelines.md` - as uncovered in its own status report. The
    gates resolve citations the same way: the two must agree about what a citation means.
    """
    led = _ledger(tmp_path)
    _req_gate(led, "1", "2", "3")
    _design_gate(led, {"S1": ["1"]})
    _task_gate(
        led,
        [
            _task("T1", "Seed the keys", reqs=["1.4", "2.1"]),
            _task("T2", "Read them", reqs=["3.7"]),
        ],
    )

    assert uncovered_requirements(led) == []
    # The row keeps the citation verbatim: it is the more precise statement of the same fact, and a
    # reader tracing `tasks.md` back to `requirements.md` needs the criterion, not the parent.
    assert traceability_matrix(led)[0]["requirement_ids"] == ["1.4", "2.1"]


def test_coverage_still_reports_a_requirement_no_citation_resolves_to(tmp_path: Path) -> None:
    """Resolution must not become a way for a coverage gap to disappear: `2.1` covers requirement 2,
    and nothing here covers requirement 3."""
    led = _ledger(tmp_path)
    _req_gate(led, "1", "2", "3")
    _design_gate(led, {"S1": ["1"]})
    _task_gate(led, [_task("T1", "Partial", reqs=["1.4", "2.1"])])

    assert uncovered_requirements(led) == ["3"]


#
# Fulfilment annotated back into `requirements.md`, so the deliverable itself says what was filled.
#
# Every assertion below is driven from a hand-written `trace.jsonl` for the same reason the matrix
# ones are: fulfilment is *computed* from the recorded task -> requirement citations, and a marker an
# agent narrated could not pass these tests even if it happened to agree with them.
#

#: A distinctive sentence that must survive annotation byte-for-byte. The authored document is the
#: deliverable; annotating it must not become a licence to paraphrase it.
PROSE = (
    "The feature builds on the existing product catalog: reviews are always associated with a "
    "specific, existing product."
)


def _requirements_doc(*titles: str) -> str:
    """A `requirements.md` in the shape the shipped example has: `### Requirement N: <title>` then
    `#### Acceptance Criteria` and a numbered list, so criterion `N.M` is requirement N's Mth item.
    """
    body = [
        "# Requirements Document",
        "",
        "## Introduction",
        "",
        PROSE,
        "",
        "## Requirements",
        "",
    ]
    for index, title in enumerate(titles, start=1):
        body += [
            f"### Requirement {index}: {title}",
            "",
            f"**User Story:** As a customer, I want {title.lower()}, so that I benefit.",
            "",
            "#### Acceptance Criteria",
            "",
            f"1. WHEN a customer acts, THE Service SHALL do {title.lower()}.",
            f"2. THE Service SHALL reject anything else about {title.lower()}.",
            "",
        ]
    body += ["## Out of Scope", "", "- Everything else.", ""]
    return "\n".join(body)


def _annotated(led: RunLedger) -> str:
    return (Path(led["run_dir"]) / "requirements.md").read_text()


async def test_a_requirement_whose_citing_tasks_are_all_done_is_marked_filled(
    tmp_path: Path,
) -> None:
    """The heading itself carries the verdict, so a reader of the deliverable sees fulfilment against
    each requirement without cross-referencing the matrix in `status.md`.

    The wording is `reported done` rather than `verified`: the checkbox is the Developer's own report
    that it wrote the code, and nothing in this pipeline checks the code satisfies the requirement.
    """
    led = _ledger(tmp_path, implement_code=True)
    _req_gate(led, "1", "2")
    _design_gate(led, {"S1": ["1"], "S2": ["2"]})
    _task_gate(
        led,
        [
            _task("T1", "Add the endpoint", reqs=["1"], stories=["S1"], done=True),
            _task("T2", "Add its tests", reqs=["1"], stories=["S1"], done=True),
            _task("T3", "Add the reader", reqs=["2"], stories=["S2"], done=True),
        ],
        implemented=True,
        implementation={
            "requirement_ids": ["1", "2"],
            "files_added": ["src/a.py"],
            "files_modified": [],
            "tests_added": ["tests/test_a.py"],
            "test_command": "pytest -q",
        },
    )
    write_artifact(led, "requirements.md", _requirements_doc("Submit a review", "Read the reviews"))

    await build_run_report(led).invoke_async("{}", led)

    doc = _annotated(led)
    assert (
        "### Requirement 1: Submit a review — **Fulfilment:** reported done (2 of 2 tasks)" in doc
    )
    assert (
        "### Requirement 2: Read the reviews — **Fulfilment:** reported done (1 of 1 task)" in doc
    )
    assert "not independently verified" in doc, "the marker must not imply the work was checked"


async def test_a_requirement_no_task_cites_is_marked_not_covered(tmp_path: Path) -> None:
    """The gap the matrix cannot show — a requirement nothing was planned for produces no row — said
    on the requirement itself, which is where a reader of the deliverable is looking."""
    led = _ledger(tmp_path, implement_code=True)
    _req_gate(led, "1", "2")
    _design_gate(led, {"S1": ["1"]})
    _task_gate(
        led,
        [_task("T1", "Add the endpoint", reqs=["1"], stories=["S1"], done=True)],
        implemented=True,
    )
    write_artifact(led, "requirements.md", _requirements_doc("Submit a review", "Read the reviews"))

    await build_run_report(led).invoke_async("{}", led)

    doc = _annotated(led)
    assert "### Requirement 2: Read the reviews — **Fulfilment:** not covered" in doc
    assert "| 2 — Read the reviews | — | not covered |" in doc


async def test_a_split_requirement_reads_partly_implemented_and_an_untouched_one_reads_planned(
    tmp_path: Path,
) -> None:
    """The implementing run's marker has three states: every citing task
    ticked reads `reported done`, a split reads **`partly implemented`**, and none ticked reads
    `planned, not implemented` — the plan-only wording, because a requirement with no ticked task is
    exactly what that wording says, and one string should carry one meaning. Collapsing any pair would
    report an unfinished requirement as finished or a half-built one as untouched."""
    led = _ledger(tmp_path, implement_code=True)
    _req_gate(led, "1", "2", "3")
    _design_gate(led, {"S1": ["1"], "S2": ["2"], "S3": ["3"]})
    _task_gate(
        led,
        [
            _task("T1", "Add the endpoint", reqs=["1"], stories=["S1"], done=True),
            _task("T2", "Add its tests", reqs=["1"], stories=["S1"]),
            _task("T3", "Add the listing", reqs=["2"], stories=["S2"]),
            _task("T4", "Add the deletion", reqs=["3"], stories=["S3"], done=True),
        ],
        implemented=True,
    )
    write_artifact(
        led,
        "requirements.md",
        _requirements_doc("Submit a review", "Read the reviews", "Delete a review"),
    )

    await build_run_report(led).invoke_async("{}", led)

    doc = _annotated(led)
    assert (
        "### Requirement 1: Submit a review — **Fulfilment:** partly implemented "
        "(1 of 2 tasks reported done)" in doc
    )
    assert (
        "| 1 — Submit a review | T1 (done), T2 (planned) | partly implemented "
        "(1 of 2 tasks reported done) |" in doc
    )
    assert (
        "### Requirement 2: Read the reviews — **Fulfilment:** planned, not implemented (1 task)"
        in doc
    )
    assert "| 2 — Read the reviews | T3 (planned) | planned, not implemented (1 task) |" in doc
    assert "### Requirement 3: Delete a review — **Fulfilment:** reported done (1 of 1 task)" in doc
    # The split marker is the only `partly …` wording.
    assert "partly" not in doc.replace("partly implemented", "")


async def test_a_criterion_granularity_citation_marks_the_parent_requirement(
    tmp_path: Path,
) -> None:
    """The regression that matters most. A task legitimately cites criterion `1.4` while the
    `RequirementSet` numbers requirements `1`..`5`, because both the steering file and the shipped
    example `tasks.md` instruct exactly that. String-matching the two would annotate every
    requirement of a run that followed the shipped guidance as `not covered`.
    """
    led = _ledger(tmp_path, implement_code=True)
    _req_gate(led, "1", "2")
    _design_gate(led, {"S1": ["1"]})
    _task_gate(
        led,
        [
            _task("T1", "Guard the name", reqs=["1.4", "1.6"], stories=["S1"], done=True),
            _task("T2", "Report the reason", reqs=["2.1"], done=True),
        ],
        implemented=True,
    )
    write_artifact(led, "requirements.md", _requirements_doc("Submit a review", "Read the reviews"))

    await build_run_report(led).invoke_async("{}", led)

    doc = _annotated(led)
    assert "### Requirement 1: Submit a review — **Fulfilment:** reported done (1 of 1 task)" in doc
    assert (
        "### Requirement 2: Read the reviews — **Fulfilment:** reported done (1 of 1 task)" in doc
    )
    assert "**Fulfilment:** not covered" not in doc, "a resolved citation is not a coverage gap"
    assert "| not covered |" not in doc


async def test_a_plan_only_run_is_annotated_without_claiming_implementation(tmp_path: Path) -> None:
    """A document claiming requirements were filled by a run that wrote no code would be the exact
    false claim `TaskPlan` already refuses when it forbids a plan-only run from ticking its boxes.
    """
    led = _ledger(tmp_path)
    _req_gate(led, "1")
    _design_gate(led, {"S1": ["1"]})
    _task_gate(led, [_task("T1", "Add the endpoint", reqs=["1.1"], stories=["S1"])])
    write_artifact(led, "requirements.md", _requirements_doc("Submit a review"))

    await build_run_report(led).invoke_async("{}", led)

    doc = _annotated(led)
    assert (
        "### Requirement 1: Submit a review — **Fulfilment:** planned, not implemented (1 task)"
        in doc
    )
    assert "wrote no code" in doc
    assert "reported done" not in doc, "nothing was implemented, so nothing may read as done"


async def test_headings_that_do_not_match_leave_the_document_untouched(tmp_path: Path) -> None:
    """The document is model-authored, so its shape is likely but not guaranteed. A shape this
    annotator cannot anchor on costs the annotation, never the deliverable."""
    led = _ledger(tmp_path)
    _req_gate(led, "1", "2")
    _task_gate(led, [_task("T1", "Add the endpoint", reqs=["1"])])
    original = "# Requirements\n\n## R1 — Submit a review\n\nThe service accepts a review.\n"
    write_artifact(led, "requirements.md", original)

    await build_run_report(led).invoke_async("{}", led)

    assert _annotated(led) == original
    skipped = next(e for e in read_trace(led) if e["node"] == "requirements_fulfilment")
    assert skipped["phase"] == "skipped"
    assert "heading" in skipped["why"]


async def test_the_annotated_document_keeps_the_original_prose_verbatim(tmp_path: Path) -> None:
    """Annotate, never regenerate: every heading, criterion and sentence survives byte-for-byte
    apart from the markers, and the annotated copy lands in *both* roots via `write_spec_artifact`.
    """
    led = _ledger(tmp_path)
    _req_gate(led, "1")
    _design_gate(led, {"S1": ["1"]})
    _task_gate(led, [_task("T1", "Add the endpoint", reqs=["1"], stories=["S1"])])
    original = _requirements_doc("Submit a review")
    write_artifact(led, "requirements.md", original)

    await build_run_report(led).invoke_async("{}", led)

    doc = _annotated(led)
    assert PROSE in doc
    assert "#### Acceptance Criteria" in doc
    assert "1. WHEN a customer acts, THE Service SHALL do submit a review." in doc
    assert "2. THE Service SHALL reject anything else about submit a review." in doc
    assert "## Out of Scope\n\n- Everything else." in doc
    # Nothing removed: the annotated document is the original plus the markers and one section.
    for line in original.splitlines():
        assert line in doc or line.startswith("### Requirement ")
    deliverable = Path(led["artifacts_dir"]) / "requirements.md"
    assert deliverable.is_file(), "write_spec_artifact writes both roots; do not hand-roll one"
    assert deliverable.read_text() == doc


async def test_the_summary_section_lists_every_requirement_with_its_tasks(tmp_path: Path) -> None:
    """One place a reader can scan the whole picture, including a requirement whose heading the
    document never carried — which the per-heading markers cannot report."""
    led = _ledger(tmp_path, implement_code=True)
    _req_gate(led, "1", "2", "3")
    _design_gate(led, {"S1": ["2"]})
    _task_gate(
        led,
        [
            _task("T1", "Add the endpoint", reqs=["1.1"], done=True),
            _task("T2", "Build S1", reqs=["3"], stories=["S1"], done=True),
        ],
        implemented=True,
    )
    write_artifact(led, "requirements.md", _requirements_doc("Submit a review", "Read the reviews"))

    await build_run_report(led).invoke_async("{}", led)

    doc = _annotated(led)
    assert "## Fulfilment" in doc
    assert "| Requirement | Tasks | Fulfilment |" in doc
    assert "| 1 — Submit a review | T1 (done) | reported done (1 of 1 task) |" in doc
    # Requirement 2 is reached only through the story T2 cites, exactly as coverage in `status.md`
    # widens it: a task that says it builds `S1` has discharged what `S1` exists for.
    assert "| 2 — Read the reviews | T2 (done) | reported done (1 of 1 task) |" in doc
    # Requirement 3 has no heading in this document, and the summary is the only place that can say
    # so rather than silently dropping it.
    assert "| 3 | T2 (done) | reported done (1 of 1 task) |" in doc
    event = next(e for e in read_trace(led) if e["node"] == "requirements_fulfilment")
    assert event["phase"] == "exit"
    assert event["annotated"] == ["1", "2"]
    assert event["fulfilment"] == {
        "1": "reported done (1 of 1 task)",
        "2": "reported done (1 of 1 task)",
        "3": "reported done (1 of 1 task)",
    }


async def test_re_annotating_a_resumed_run_does_not_stack_markers(tmp_path: Path) -> None:
    """`run_report` can run twice over the same run directory — a resumed run replays the phase —
    and the second pass must replace the first pass's markers rather than append to them."""
    led = _ledger(tmp_path)
    _req_gate(led, "1")
    _design_gate(led, {"S1": ["1"]})
    _task_gate(led, [_task("T1", "Add the endpoint", reqs=["1"], stories=["S1"])])
    write_artifact(led, "requirements.md", _requirements_doc("Submit a review"))

    await build_run_report(led).invoke_async("{}", led)
    first = _annotated(led)
    await build_run_report(led).invoke_async("{}", led)

    assert _annotated(led) == first
    assert first.count("**Fulfilment:**") == 1, "exactly one marker per requirement heading"
    assert first.count("## Fulfilment") == 1, "exactly one summary section"


async def test_a_missing_requirements_md_costs_the_annotation_and_nothing_else(
    tmp_path: Path,
) -> None:
    """`run_report` is the end of every completed run, so it must survive a document that is not
    there — and say so, because an absent deliverable is itself a finding."""
    led = _ledger(tmp_path)
    _req_gate(led, "1")
    _task_gate(led, [_task("T1", "Add the endpoint", reqs=["1"])])

    await build_run_report(led).invoke_async("{}", led)

    assert (Path(led["run_dir"]) / "status.md").is_file()
    skipped = next(e for e in read_trace(led) if e["node"] == "requirements_fulfilment")
    assert skipped["phase"] == "skipped"
    assert "requirements.md" in skipped["why"]


#
# The stated success tests: `UserStory.measurable_done`, surfaced and never evaluated.
#
# The field is required of every story the Solutions-Architect writes — its own statement of how you
# would know that story succeeded — and it is the closest thing this pipeline has to an acceptance
# criterion. It is *recorded* here and nothing more: no gate, no test and no agent in this pipeline can
# check whether one holds, and the section must not imply otherwise.
#


def _design_json(led: RunLedger, stories: list[dict[str, object]]) -> None:
    """The `design.json` `design_gate` writes, reduced to the keys this section reads."""
    write_artifact(
        led,
        "design.json",
        json.dumps({"markdown": "# Design\n", "stories": stories, "guidance": {}}, indent=2),
    )


def _story(sid: str, title: str, done: object = "It works.") -> dict[str, object]:
    return {
        "id": sid,
        "requirement_ids": ["R1"],
        "title": title,
        "description": "d",
        "test_plan": ["t"],
        "measurable_done": done,
    }


async def test_every_storys_stated_success_test_is_rendered(tmp_path: Path) -> None:
    """The gap this closes: without it, reading what "done" meant per story means opening
    `design.json`, which nothing in the deliverable points at."""
    led = _ledger(tmp_path)
    _full_plan_only_run(led)
    _design_json(
        led,
        [
            _story("S1", "Guard the name", "create returns status 0 for all eleven blank inputs"),
            _story("S2", "Lock today's behaviour", "the regression tests pass unchanged"),
            _story("S3", "Prove the transport shape", "a controller test asserts the envelope"),
        ],
    )

    await build_run_report(led).invoke_async("{}", led)

    status = (Path(led["run_dir"]) / "status.md").read_text()
    assert SUCCESS_TESTS_HEADING in status
    assert "| Story | Stated success test (recorded, not evaluated) |" in status
    assert "| S1 — Guard the name | create returns status 0 for all eleven blank inputs |" in status
    assert "| S2 — Lock today's behaviour | the regression tests pass unchanged |" in status
    assert "| S3 — Prove the transport shape | a controller test asserts the envelope |" in status


async def test_the_section_says_plainly_that_nothing_checked_any_of_it(tmp_path: Path) -> None:
    """Wording is the whole risk here. `measurable_done` is the architect's own criterion; the only
    empirical signal this pipeline has is the Executer's build, which reports build and test totals
    and knows nothing about a story. So the section must not be readable as verification, as
    acceptance, or as something the build backs up."""
    led = _ledger(tmp_path)
    _full_plan_only_run(led)
    _design_json(led, [_story("S1", "Guard the name")])

    await build_run_report(led).invoke_async("{}", led)

    status = (Path(led["run_dir"]) / "status.md").read_text()
    section = status.split(SUCCESS_TESTS_HEADING)[1].split("## Implementation")[0]
    assert "the Solutions-Architect's own statement" in section
    assert "**Recorded, not evaluated.**" in section
    assert "Nothing in this pipeline checked whether any of these hold" in section
    assert "not that a story's stated success test was met" in section
    # The pipeline's own prose only — the rows are the architect's words, and a criterion that says
    # "verified by" is the architect's claim to quote, not this section's claim to make.
    prose = section.split("| Story |")[0]
    for claim in ("verified", "confirmed", "satisfied", "accepted", "we checked"):
        assert claim not in prose.lower(), f"{claim!r} would read as an outcome, not a record"


async def test_a_missing_design_json_omits_the_section_and_costs_nothing_else(
    tmp_path: Path,
) -> None:
    """`run_report` ends a run that already passed every gate. A design that is not there costs the
    section, never the `status.md`."""
    led = _ledger(tmp_path)
    _full_plan_only_run(led)

    await build_run_report(led).invoke_async("{}", led)

    status = (Path(led["run_dir"]) / "status.md").read_text()
    assert SUCCESS_TESTS_HEADING not in status
    assert "## Traceability" in status and "## Implementation" in status


async def test_an_unreadable_design_json_omits_the_section_rather_than_raising(
    tmp_path: Path,
) -> None:
    """Every shape a hand-edited, truncated or half-written `design.json` can take, and none of them
    may reach `cli._drive_or_halt`: a run that produced three documents and passed three gates must
    not end in `HALT.md` over a section that is a convenience."""
    malformed = (
        "{not json at all",
        "",
        "[]",
        '{"stories": "S1"}',
        '{"stories": ["S1", 3, null]}',
        '{"markdown": "# Design"}',
        '{"stories": []}',
    )
    for index, text in enumerate(malformed):
        led = _ledger(tmp_path / f"bad-{index}")
        _full_plan_only_run(led)
        write_artifact(led, "design.json", text)

        await build_run_report(led).invoke_async("{}", led)

        status = (Path(led["run_dir"]) / "status.md").read_text()
        assert SUCCESS_TESTS_HEADING not in status, text
        assert "## Implementation" in status, text


async def test_a_story_with_no_stated_success_test_is_marked_rather_than_left_blank(
    tmp_path: Path,
) -> None:
    """An empty cell in a table of success tests skims as a story with nothing to worry about. The
    gap is stated instead — and a value that is not text is treated as no statement rather than
    rendered, because `str()` of a list is not an architect's criterion."""
    led = _ledger(tmp_path)
    _full_plan_only_run(led)
    _design_json(
        led,
        [
            _story("S1", "Guard the name", "create refuses every blank name"),
            _story("S2", "Lock today's behaviour", "   "),
            _story("S3", "Prove the transport shape", None),
            _story("S4", "Seed at startup", ["a", "b"]),
            {"id": "S5", "title": "No field at all"},
        ],
    )

    await build_run_report(led).invoke_async("{}", led)

    status = (Path(led["run_dir"]) / "status.md").read_text()
    assert "| S1 — Guard the name | create refuses every blank name |" in status
    for sid, title in (
        ("S2", "Lock today's behaviour"),
        ("S3", "Prove the transport shape"),
        ("S4", "Seed at startup"),
        ("S5", "No field at all"),
    ):
        assert f"| {sid} — {title} | {SUCCESS_TEST_NOT_STATED} |" in status
        assert f"| {sid} — {title} |  |" not in status
    assert "reads **not stated** when the recorded design carried no success test" in status


async def test_a_success_test_with_a_pipe_or_a_newline_stays_inside_its_own_row(
    tmp_path: Path,
) -> None:
    """The text is model-authored, so it can carry anything markdown reads as structure. A cell that
    breaks its table would take the traceability matrix's neighbour section with it."""
    led = _ledger(tmp_path)
    _full_plan_only_run(led)
    _design_json(
        led,
        [
            _story("S1", "Guard the name", "status | message | data are all asserted"),
            _story("S2", "Lock today's behaviour", "the suite passes\nand nothing else changes"),
        ],
    )

    await build_run_report(led).invoke_async("{}", led)

    status = (Path(led["run_dir"]) / "status.md").read_text()
    section = status.split(SUCCESS_TESTS_HEADING)[1].split("## Implementation")[0]
    rows = [line for line in section.splitlines() if line.startswith(("| S1", "| S2"))]
    assert rows == [
        r"| S1 — Guard the name | status \| message \| data are all asserted |",
        "| S2 — Lock today's behaviour | the suite passes and nothing else changes |",
    ]


async def test_the_section_sits_after_traceability_and_disturbs_no_other_section(
    tmp_path: Path,
) -> None:
    """Beside the traceability information, as one section, and changing nothing that was already
    there: the matrix, the guidance table, the build line and the fulfilment annotation are all
    other people's tests to keep passing."""
    led = _ledger(tmp_path, implement_code=True)
    _req_gate(led, "1")
    _design_gate(led, {"S1": ["1"]})
    _task_gate(
        led,
        [_task("T1", "Add endpoint", reqs=["1"], stories=["S1"], done=True)],
        implemented=True,
        implementation={
            "requirement_ids": ["1"],
            "files_added": ["src/a.py"],
            "files_modified": [],
            "tests_added": ["tests/test_a.py"],
            "test_command": "pytest -q",
        },
    )
    for role in ROLE_GUIDANCE:
        _guidance(led, role)
    write_artifact(led, "requirements.md", _requirements_doc("Submit a review"))
    write_artifact(led, "design.md", "# Design\n")
    write_artifact(led, "tasks.md", "# Tasks\n")
    _design_json(led, [_story("S1", "Guard the name", "create refuses every blank name")])
    payload = json.dumps(
        {"build_ok": True, "workspace_present": True, "tests_passed": 2, "tests_failed": 0}
    )

    await build_run_report(led).invoke_async(payload, led)

    status = (Path(led["run_dir"]) / "status.md").read_text()
    headings = [line for line in status.splitlines() if line.startswith("#")]
    assert headings[:8] == [
        "# Run status — `r1`",
        "## Documents",
        "## Guidance",
        "## Scope",  # the Business layer's scope record
        "## Blast radius",
        "## Research",
        "## Traceability",
        SUCCESS_TESTS_HEADING,
    ]
    assert headings[8:12] == [
        DELIVERY_HEADING,
        "### Deviations",
        "## Design backlog",
        "## Implementation",
    ]
    # The neighbouring sections, each by a string only that section produces.
    assert "| 1 | T1 — Add endpoint | S1 | done |" in status
    assert "| business | `requirements.md` | Lorekeeper | wiki@main::Product Standards |" not in (
        status
    ), "guard against copying the guidance test's row; this run records the default source"
    assert "| business | `requirements.md` | Lorekeeper | wiki@main::Standards | — |" in status
    assert "**Build:** ok · **Tests passed:** 2 · **Tests failed:** 0" in status
    assert "- **Files added:** `src/a.py`" in status
    assert "## Workspace diff" in status
    assert (
        "### Requirement 1: Submit a review — **Fulfilment:** reported done (1 of 1 task)"
        in _annotated(led)
    )


#
# --- the delivery headline and section ------------------------------------------------------------
#
# The Architect-to-Developer handover carries a delivery contract: `task_gate` accounts the accepted
# plan against the recorded schedule and writes `ledger["delivery_account"]`, and `run_report` renders
# that dict — never recomputing it. The `**Delivery:**` headline renders on implementing runs only,
# beside the build line it qualifies, in exactly one of three fixed forms; the `## Delivery` section
# renders on every run, after `## Traceability` and before `## Implementation`, with `### Deviations`
# read from `task_gate`'s exit event through `_joins`. Everything here is the Developer's self-report
# of *scope*, computed from its ticks, and nothing verifies it: the fulfilment invariant, restated.
#

_OK_BUILD = json.dumps(
    {"build_ok": True, "workspace_present": True, "tests_passed": 2, "tests_failed": 0}
)
_EIGHTEEN = [f"S-{n}" for n in range(1, 19)]
#: "No account on the ledger at all", as distinct from `None` *as* the account — the malformed-shape
#: test needs both.
_ABSENT = object()


def _verdict(sid: str, verdict: str, done: int, total: int, reason: str = "") -> StoryVerdict:
    return StoryVerdict(
        story_id=sid, verdict=verdict, tasks_done=done, tasks_total=total, reason=reason
    )


def _account(
    *stories: StoryVerdict,
    tasks_done: int | None = None,
    tasks_total: int | None = None,
    deviations: int = 0,
    unattributed: list[str] | None = None,
) -> dict[str, Any]:
    """`DeliveryAccount.as_dict()` over the verdicts given, the counts and the two order facts derived
    as `delivery_account` derives them — the dict a `resume` restores, not the dataclass. The task
    totals may be stated, because the account's totals run over every task (multi-story and
    unattributed ones included) and need not equal the per-story sums."""
    first_unbuilt = next((i for i, s in enumerate(stories) if s.verdict != BUILT), None)
    return DeliveryAccount(
        stories=list(stories),
        built=sum(1 for s in stories if s.verdict == BUILT),
        partial=sum(1 for s in stories if s.verdict == PARTIAL),
        not_built=sum(1 for s in stories if s.verdict == NOT_BUILT),
        tasks_done=sum(s.tasks_done for s in stories) if tasks_done is None else tasks_done,
        tasks_total=(
            sum(s.tasks_total for s in stories) + len(unattributed or [])
            if tasks_total is None
            else tasks_total
        ),
        prefix=first_unbuilt is None or all(s.verdict != BUILT for s in stories[first_unbuilt:]),
        stopped_at="" if first_unbuilt is None else stories[first_unbuilt].story_id,
        unattributed_tasks=list(unattributed or []),
        deviations=deviations,
    ).as_dict()


def _eighteen_stories(built: set[str], partial: frozenset[str] = frozenset()) -> list[StoryVerdict]:
    """Eighteen stories in schedule order, the named ones built or partial."""
    out = []
    for sid in _EIGHTEEN:
        if sid in built:
            out.append(_verdict(sid, BUILT, 6, 6))
        elif sid in partial:
            out.append(_verdict(sid, PARTIAL, 3, 6, f"{sid} ran out of budget"))
        else:
            out.append(_verdict(sid, NOT_BUILT, 0, 6, f"{sid} waits on an earlier story"))
    return out


def _implementing_run(
    led: RunLedger,
    account: Any = _ABSENT,
    *,
    tasks: list[dict[str, object]] | None = None,
    deviations: list[dict[str, object]] | None = None,
) -> None:
    """Three gates, guidance, the three documents, and the account on the ledger as `task_gate` leaves
    it — or nothing under the key when `account` is `_ABSENT`."""
    _req_gate(led, "R1", "R2")
    _design_gate(led, {"S-1": ["R1"], "S-2": ["R2"]})
    _task_gate(
        led,
        tasks
        or [
            _task("T1", "Add endpoint", reqs=["R1"], stories=["S-1"], done=True),
            _task("T2", "Add the tests", reqs=["R2"], stories=["S-2"], done=True),
        ],
        implemented=True,
        deviations=deviations,
    )
    for role in ROLE_GUIDANCE:
        _guidance(led, role)
    for name in ("requirements.md", "design.md", "tasks.md"):
        write_artifact(led, name, f"# {name}\n")
    if account is not _ABSENT:
        led[DELIVERY_ACCOUNT_KEY] = account


def _delivery_section_of(status: str) -> str:
    """The text between `## Delivery` and the next `##` section, so an assertion about a table or a
    sentence is about this section and not about the whole report."""
    start = status.index(DELIVERY_HEADING)
    # The next `## ` heading — `## Design backlog` — and not a named one, so
    # the slice stays this section whatever follows it; `### Deviations` is inside it and does not match.
    end = status.index("\n## ", start + 1)
    return status[start:end]


async def test_the_delivery_headline_reads_complete_when_every_story_is_built(
    tmp_path: Path,
) -> None:
    """The first of the three fixed forms; then rendered, where it
    is its own paragraph after the build line and before the note that qualifies both — not a field
    of the build line, which the harness quotes as *the build, as the Executer reported it*, and the
    delivery is the Developer's."""
    complete = _account(*_eighteen_stories(built=set(_EIGHTEEN)), tasks_done=117, tasks_total=117)
    assert (
        _delivery_headline(complete)
        == "**Delivery:** complete — 18 of 18 stories, 117 of 117 tasks · 0 deviations"
    )

    led = _ledger(tmp_path, implement_code=True)
    _implementing_run(led, _account(_verdict("S-1", BUILT, 1, 1), _verdict("S-2", BUILT, 1, 1)))

    await build_run_report(led).invoke_async(_OK_BUILD, led)

    status = (Path(led["run_dir"]) / "status.md").read_text()
    headline = "**Delivery:** complete — 2 of 2 stories, 2 of 2 tasks · 0 deviations"
    build_line = "**Mode:** implemented · **Build:** ok · **Tests passed:** 2 · **Tests failed:** 0"
    assert f"{build_line}\n\n{headline}\n\n**A green build is not acceptance.**" in status
    assert status.count("**Delivery:**") == 1
    section = _delivery_section_of(status)
    assert "| S-1 | built | 1 / 1 | — |" in section and "| S-2 | built | 1 / 1 | — |" in section
    assert "Every story in the recorded order is built." in section


async def test_the_delivery_headline_reads_stopped_in_order_at_the_first_unbuilt_story(
    tmp_path: Path,
) -> None:
    """The second form. *Unfinished with reasons* counts every story
    whose verdict is not `built` — a partial story among them, because `built` counts only `built` —
    and every one carries the Developer's reason by the validator. With no Executer payload the
    headline follows `**Mode:** implemented`, which is then the whole header line."""
    stopped = _account(
        *_eighteen_stories(built={"S-1", "S-2"}), tasks_done=24, tasks_total=117, deviations=2
    )
    assert _delivery_headline(stopped) == (
        "**Delivery:** 2 of 18 stories built · 24 of 117 tasks done · stopped in order at S-3 · "
        "16 unfinished with reasons · 2 deviations"
    )
    with_partial = _account(
        *_eighteen_stories(built={"S-1", "S-2"}, partial=frozenset({"S-3"})),
        tasks_done=27,
        tasks_total=117,
        deviations=1,
    )
    assert _delivery_headline(with_partial) == (
        "**Delivery:** 2 of 18 stories built · 27 of 117 tasks done · stopped in order at S-3 · "
        "16 unfinished with reasons · 1 deviation"
    )

    led = _ledger(tmp_path, implement_code=True)
    _implementing_run(
        led,
        _account(
            _verdict("S-1", BUILT, 1, 1),
            _verdict("S-2", NOT_BUILT, 0, 1, "budget exhausted after S-1"),
        ),
        tasks=[
            _task("T1", "Add endpoint", reqs=["R1"], stories=["S-1"], done=True),
            _task("T2", "Add the tests", reqs=["R2"], stories=["S-2"]),
        ],
    )

    await build_run_report(led).invoke_async("{}", led)

    status = (Path(led["run_dir"]) / "status.md").read_text()
    assert (
        "**Mode:** implemented\n\n**Delivery:** 1 of 2 stories built · 1 of 2 tasks done · "
        "stopped in order at S-2 · 1 unfinished with reasons · 0 deviations\n\n" in status
    )
    assert "**Build:**" not in status, "no Executer ran, so there is still no build line"


async def test_the_delivery_headline_reads_stopped_out_of_order_and_names_the_pair(
    tmp_path: Path,
) -> None:
    """The third form. The pair is the story the Developer built *after* the first one it left
    unfinished — the first built story past `stopped_at` in the recorded order, not the last built
    story overall — so a reader sees the order the contract asked for and the order the pass took.
    """
    out_of_order = _account(
        *_eighteen_stories(built={"S-1", "S-2", "S-4"}), tasks_done=30, tasks_total=117
    )
    assert out_of_order["prefix"] is False and out_of_order["stopped_at"] == "S-3"
    assert _delivery_headline(out_of_order) == (
        "**Delivery:** 3 of 18 stories built · 30 of 117 tasks done · stopped out of order "
        "(built S-4 after S-3 unfinished) · 15 unfinished with reasons · 0 deviations"
    )
    scattered = _account(*_eighteen_stories(built={"S-1", "S-5", "S-9"}))
    assert "stopped out of order (built S-5 after S-2 unfinished)" in _delivery_headline(scattered)

    led = _ledger(tmp_path, implement_code=True)
    _implementing_run(
        led,
        _account(
            _verdict("S-1", BUILT, 1, 1),
            _verdict("S-2", NOT_BUILT, 0, 1, "blocked on a schema decision"),
            _verdict("S-3", BUILT, 1, 1),
        ),
    )

    await build_run_report(led).invoke_async(_OK_BUILD, led)

    status = (Path(led["run_dir"]) / "status.md").read_text()
    assert (
        "**Delivery:** 2 of 3 stories built · 2 of 3 tasks done · stopped out of order "
        "(built S-3 after S-2 unfinished) · 1 unfinished with reasons · 0 deviations" in status
    )
    assert (
        "The built stories are not a prefix of the recorded order: S-3 was built after S-2 was "
        "left unfinished." in _delivery_section_of(status)
    )


async def test_a_plan_only_run_has_no_delivery_headline_and_a_delivery_section_saying_nothing_was_built(
    tmp_path: Path,
) -> None:
    """The headline qualifies the build line, which a plan-only run does not have; the section is
    where the plan-only Developer's contradictions become visible, so it renders — with the one
    sentence in place of the table, and the deviations it recorded while planning — even though
    `task_gate` wrote an account (every story `not_built`) for this run too."""
    led = _ledger(tmp_path)
    _req_gate(led, "R1", "R2")
    _design_gate(led, {"S1": ["R1"], "S2": ["R2"]})
    _task_gate(
        led,
        [
            _task("T1", "Add endpoint", reqs=["R1"], stories=["S1"]),
            _task("T2", "Add the tests", reqs=["R2"], stories=["S2"]),
        ],
        deviations=[
            {
                "design_said": "reviews live in the catalog service",
                "built": "planned in the reviews service instead",
                "why": "the catalog service has no write path",
            }
        ],
    )
    for role in ROLE_GUIDANCE:
        _guidance(led, role)
    for name in ("requirements.md", "design.md", "tasks.md"):
        write_artifact(led, name, f"# {name}\n")
    led[DELIVERY_ACCOUNT_KEY] = _account(
        _verdict("S1", NOT_BUILT, 0, 1), _verdict("S2", NOT_BUILT, 0, 1)
    )

    await build_run_report(led).invoke_async("{}", led)

    status = (Path(led["run_dir"]) / "status.md").read_text()
    assert "**Delivery:**" not in status
    section = _delivery_section_of(status)
    assert (
        "Nothing was built by configuration (plan only): every story is planned, not built."
        in section
    )
    assert "| Story | Verdict |" not in section, "no per-story table on a plan-only run"
    assert "### Deviations" in section
    assert (
        "| reviews live in the catalog service | planned in the reviews service instead | "
        "the catalog service has no write path |" in section
    )
    headings = [line for line in status.splitlines() if line.startswith("#")]
    assert headings.index("## Traceability") < headings.index(DELIVERY_HEADING)
    assert headings.index(DELIVERY_HEADING) + 1 == headings.index("### Deviations")
    # `## Design backlog` sits between the deviations and the implementation.
    assert headings.index("### Deviations") + 1 == headings.index("## Design backlog")
    assert headings.index("## Design backlog") + 1 == headings.index("## Implementation")


async def test_the_delivery_section_lists_every_story_in_order_with_verdict_tasks_and_reason(
    tmp_path: Path,
) -> None:
    """One row per story in the *account's* order — the schedule `design_gate` recorded, not a sort —
    with the verdict in words, `M / N`, and the Developer's reason or `—`; then the sentence that says
    whether the built stories form a prefix and where the pass stopped. The reason is model-authored,
    so a `|` in it is escaped rather than allowed to shift the columns; a task naming no story is
    named under the table, because the totals count it and no row can."""
    led = _ledger(tmp_path, implement_code=True)
    _implementing_run(
        led,
        _account(
            _verdict("S-2", BUILT, 2, 2),
            _verdict("S-1", PARTIAL, 1, 3, "ran out of budget after the endpoint | see tasks.md"),
            _verdict("S-3", NOT_BUILT, 0, 2, "depends on S-1"),
            unattributed=["T-9"],
        ),
    )

    await build_run_report(led).invoke_async(_OK_BUILD, led)

    status = (Path(led["run_dir"]) / "status.md").read_text()
    section = _delivery_section_of(status)
    assert "| Story | Verdict | Tasks done | Reason |" in section
    rows = [
        "| S-2 | built | 2 / 2 | — |",
        r"| S-1 | partial | 1 / 3 | ran out of budget after the endpoint \| see tasks.md |",
        "| S-3 | not built | 0 / 2 | depends on S-1 |",
    ]
    for row in rows:
        assert row in section, row
    assert section.index(rows[0]) < section.index(rows[1]) < section.index(rows[2])
    assert (
        "The built stories are a prefix of the recorded order; the pass stopped at S-1." in section
    )
    assert "T-9" in section, "counted in the totals, attributable to no row: said, not hidden"
    assert status.index("## Traceability") < status.index(DELIVERY_HEADING)
    assert status.index(DELIVERY_HEADING) < status.index("## Implementation")


async def test_the_deviations_table_renders_the_three_columns_or_says_none_were_recorded(
    tmp_path: Path,
) -> None:
    """From `task_gate`'s exit event through `_joins`, never from the account (which carries only the
    count) and never from a second read of `tasks.json`. An entry that is not a mapping is skipped;
    a missing field renders as a marker; a `|` is escaped. Both renderings sit under `### Deviations`.
    """
    with_rows = _ledger(tmp_path / "with", implement_code=True)
    _implementing_run(
        with_rows,
        _account(_verdict("S-1", BUILT, 1, 1), _verdict("S-2", BUILT, 1, 1), deviations=2),
        deviations=[
            {
                "design_said": "POST /reviews returns 201",
                "built": "returns 200 | body unchanged",
                "why": "the gateway rewrites 201",
            },
            "not a mapping",
            {"design_said": "a table per tenant", "why": "one table, tenant column"},
        ],
    )
    without = _ledger(tmp_path / "without", implement_code=True)
    _implementing_run(without, _account(_verdict("S-1", BUILT, 1, 1)))

    await build_run_report(with_rows).invoke_async(_OK_BUILD, with_rows)
    await build_run_report(without).invoke_async(_OK_BUILD, without)

    rows = _delivery_section_of((Path(with_rows["run_dir"]) / "status.md").read_text())
    assert rows.count("### Deviations") == 1
    assert "| Design said | Built | Why |\n| --- | --- | --- |\n" in rows
    assert (
        r"| POST /reviews returns 201 | returns 200 \| body unchanged | the gateway rewrites 201 |"
        in rows
    )
    assert "| a table per tenant | — | one table, tenant column |" in rows
    assert "not a mapping" not in rows
    assert "No deviations recorded." not in rows

    none = _delivery_section_of((Path(without["run_dir"]) / "status.md").read_text())
    assert none.count("### Deviations") == 1
    assert "No deviations recorded." in none
    assert "| Design said |" not in none


async def test_a_ledger_without_an_account_reads_not_recorded_and_the_report_still_lands(
    tmp_path: Path,
) -> None:
    """A run resumed from before the key existed has no account. The section says so in the words
    the guidance and blast-radius tables use for the same fact; the headline — a fixed-form claim
    about figures — is not rendered from nothing; and `status.md` lands, because `run_report` ends a
    run that already passed every gate."""
    led = _ledger(tmp_path, implement_code=True)
    _implementing_run(led)
    assert DELIVERY_ACCOUNT_KEY not in led

    await build_run_report(led).invoke_async(_OK_BUILD, led)

    status = (Path(led["run_dir"]) / "status.md").read_text()
    assert "**Delivery:**" not in status
    section = _delivery_section_of(status)
    assert "**not recorded**" in section
    assert "| Story | Verdict |" not in section
    assert "### Deviations" in section and "No deviations recorded." in section
    assert led[LEDGER_REPORT_WRITTEN] is True
    assert [e for e in read_trace(led) if e["node"] == "run_report" and e["phase"] == "exit"]


async def test_the_green_build_note_says_the_delivery_line_is_a_self_report_too(
    tmp_path: Path,
) -> None:
    """The note is asserted verbatim, both ends and the delivery sentence: the delivery
    line is the Developer's self-report of *scope*, as the ticks are of *fulfilment*, and nothing
    verified either. Rendered, the note follows the delivery line it calls *beside it*."""
    assert _GREEN_IS_NOT_ACCEPTANCE_NOTE == (
        "**A green build is not acceptance.** `ok` means the integration pass reported that the build command "
        "exited 0 — not that every test it found passed, and not that the tests it ran cover anything "
        "in particular; nothing in this pipeline checks that a requirement was met, so it is not "
        "evidence the requirements above are satisfied. The delivery line beside it is the "
        "Developer's self-report of scope, as the ticks are of fulfilment; nothing verified either."
    )

    led = _ledger(tmp_path, implement_code=True)
    _implementing_run(led, _account(_verdict("S-1", BUILT, 1, 1), _verdict("S-2", BUILT, 1, 1)))

    await build_run_report(led).invoke_async(_OK_BUILD, led)

    status = (Path(led["run_dir"]) / "status.md").read_text()
    assert _GREEN_IS_NOT_ACCEPTANCE_NOTE in status
    assert status.index("**Delivery:**") < status.index(_GREEN_IS_NOT_ACCEPTANCE_NOTE)
    closing = _delivery_section_of(status).rstrip()
    assert closing.endswith(
        "nothing in this pipeline verifies that a ticked task does what it says."
    ), "the section ends with the standing sentence, on every run"


async def test_the_delivery_section_never_raises_on_a_malformed_account(tmp_path: Path) -> None:
    """The account arrives as a dict (`ledger[...]` is JSON after `resume`), so a hand-edited or
    truncated ledger can hold anything under the key. Every shape here must cost at most the
    section's content — never `status.md`, which would turn a completed run into a `HALT.md` over a
    convenience. The headline is held to the same bar."""
    shapes: list[Any] = [
        5,
        "x",
        [],
        {},
        None,
        {"stories": "nope", "built": "3", "prefix": "yes"},
        {
            "stories": [1, "s", {"story_id": 3, "verdict": None}, {"verdict": BUILT}, ["S-1"]],
            "built": 1,
            "partial": 0,
            "not_built": 0,
            "tasks_done": True,
            "tasks_total": None,
            "prefix": 1,
            "stopped_at": 7,
            "deviations": None,
            "unattributed_tasks": "T-1",
        },
        {
            "stories": [{"story_id": "S-1", "verdict": BUILT, "tasks_done": 1, "tasks_total": 1}],
            "built": 1,
            "partial": 0,
            "not_built": 1,
            "tasks_done": 1,
            "tasks_total": 2,
            "prefix": False,
            "stopped_at": "S-2",
            "deviations": -1,
            "unattributed_tasks": [None, 3],
        },
    ]
    for index, bad in enumerate(shapes):
        _delivery_headline(bad)  # never raises, whatever it renders
        led = _ledger(tmp_path / f"bad-{index}", implement_code=True)
        _implementing_run(led, bad, deviations=[{"design_said": "x", "built": "y", "why": "z"}])

        await build_run_report(led).invoke_async(_OK_BUILD, led)

        status = (Path(led["run_dir"]) / "status.md").read_text()
        assert DELIVERY_HEADING in status and "## Implementation" in status, bad
        assert "| x | y | z |" in status, bad
        assert led[LEDGER_REPORT_WRITTEN] is True, bad


#
# --- superseding an earlier attempt's halt -------------------------------------------------------
#
# `terminal_artifact_written` is consulted by `HALT.md` writers and by no `status.md` writer, so the
# exactly-one property needs the other direction too: run -> cancel -> resume-to-completion would
# leave both documents, the halt still asserting that no `status.md` followed it.
# `supersede_earlier_halt` is that direction, and the tests below are about the two halves of its
# contract that could each destroy something. It must move a halt a completion genuinely superseded,
# and it must move **nothing** else — not a gate's routed verdict, not a file this product did not
# write, not a symlink, and not the record of an earlier supersession.
# `tests/integration/test_cli.py` drives the two orders end to end through `resume_pipeline`; these
# drive the node and the function.
#


def _plant_halt(led: RunLedger, reason: str, *, run_id: str | None = None) -> str:
    """A `HALT.md` written by the product's own writer, and the return value is what landed.

    `halt_body` rather than a hand-forged header on purpose: the provenance check reads the first line
    and the `**Run:**` line that writer produces, so a test that mimicked the format could keep passing
    after `halt_body` changed and the check stopped recognising real halts. This way the parametrised
    tests below would fail instead.
    """
    body = halt_body({**led, "run_id": run_id or led["run_id"]}, reason, "because a test said so")
    write_artifact(led, "HALT.md", body)
    return body


def _earlier_halt_events(led: RunLedger) -> list[dict[str, object]]:
    return [e for e in read_trace(led) if e.get("phase") == EARLIER_HALT_PHASE]


def _halt_reasons_in_the_source() -> dict[str, set[str]]:
    """Every reason that can reach a `HALT.md` header, derived from the package's AST. Three routes.

    **Why this is derived rather than listed.** A reason can only reach a header through `halt_body`'s
    `reason` parameter, and there are exactly three ways to be that argument in this package:

    * **A** a module-level constant of `nodes/terminal.py` passed positionally to `halt_body(...)` — the
      four run-level writers;
    * **B** a constant assigned to a local named `reason` inside `nodes/terminal.py` — the two
      `_escalate_reason` invents for a payload no gate claimed;
    * **C** a constant a `*_gate.py` module **imports from** `nodes.terminal` — a gate can only name a
      reason it imported, and `escalate` passes whatever a gate put under `halt_reason` straight through.
      Names used as a **dict key** or as a `.get()` argument in that module are excluded, which is what
      separates `HALT_REASON_KEY` (the key) from the reasons that sit under it.

    Deriving it from `SUPERSEDED_BY_COMPLETION | KEPT_THROUGH_COMPLETION` instead would make the test that
    uses this pass by construction. Hence three independent readings of the source, none of which touches
    either dict.

    The bound, because it is real: a reason that reaches `halt_body` by a **fourth** route would be
    invisible here and the caller's equality would fail rather than silently passing. That is the intended
    direction — a failure saying "your new reason is not reachable by any route this derivation knows" is a
    prompt to add a rule, and the alternative (a list nobody re-derives) drifts.
    """
    import ast

    root = Path(__file__).resolve().parents[2] / "autonomous_agent" / "nodes"
    tree = ast.parse((root / "terminal.py").read_text())
    constants = {
        target.id: node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
        for target in node.targets
        if isinstance(target, ast.Name)
    }

    found: dict[str, set[str]] = {"halt_body": set(), "escalate_invents": set(), "gates": set()}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "halt_body"
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Name)
            and node.args[1].id in constants
        ):
            found["halt_body"].add(constants[node.args[1].id])
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Name)
            and node.value.id in constants
            and any(isinstance(t, ast.Name) and t.id == "reason" for t in node.targets)
        ):
            found["escalate_invents"].add(constants[node.value.id])

    for gate in sorted(root.glob("*_gate.py")):
        gate_tree = ast.parse(gate.read_text())
        imported: set[str] = set()
        keys: set[str] = set()
        for node in ast.walk(gate_tree):
            if (
                isinstance(node, ast.ImportFrom)
                and node.module == "autonomous_agent.nodes.terminal"
            ):
                imported |= {alias.name for alias in node.names}
            if isinstance(node, ast.Dict):
                keys |= {k.id for k in node.keys if isinstance(k, ast.Name)}
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "get"
            ):
                keys |= {a.id for a in node.args if isinstance(a, ast.Name)}
        found["gates"] |= {constants[n] for n in imported - keys if n in constants}
    return found


def test_the_two_reason_sets_cover_every_halt_reason_exactly_once() -> None:
    """The enumeration is the decision, so it is asserted rather than trusted.

    A new halt reason added without landing in one of the two dicts would fall through
    `_earlier_halt_reason`'s membership test and be reported as `unrecognised` — a safe default, and a
    silent one: the new reason's halt would sit beside a completed run's report forever with nothing
    saying why. This test is what makes that a build failure instead.

    The reasons are derived, not spelled as literals: the derivation reads the **source** by three
    independent routes and never reads either dict, so it can disagree with them. See
    `_halt_reasons_in_the_source`.
    """
    routes = _halt_reasons_in_the_source()
    every_reason = set().union(*routes.values())

    assert all(routes.values()), (
        f"all three derivation routes must find something, or the union below is weaker than it looks: "
        f"{ {k: sorted(v) for k, v in routes.items()} }"
    )
    assert set(SUPERSEDED_BY_COMPLETION) | set(KEPT_THROUGH_COMPLETION) == every_reason
    assert not set(SUPERSEDED_BY_COMPLETION) & set(KEPT_THROUGH_COMPLETION)
    # The constants are still asserted to *be* those reasons, because the derivation reads values and the
    # rest of this file reads names: a constant renamed under a writer would otherwise pass both.
    assert {
        BLOCKED_REQUIREMENTS,
        MALFORMED_PAYLOAD,
        DESIGN_REJECTED,
        TASKS_REJECTED,
        NOTHING_IMPLEMENTED,
        PIPELINE_ERROR,
        RUN_CANCELLED,
        GRAPH_NOT_COMPLETED,
        NODE_NEVER_RAN,
        PARTIAL_FAN_OUT,
    } == every_reason, (
        "the names this module exports and the values the source reaches are the same ten"
    )
    # And the four the run-level writers name are the four a completion supersedes — derived from the
    # `halt_body` call sites rather than restated, which is the claim `SUPERSEDED_BY_COMPLETION`'s own
    # comment makes ("they are written by `cli._drive_or_halt`'s run-level writers, not by a gate").
    assert routes["halt_body"] == set(SUPERSEDED_BY_COMPLETION)
    # The same claim spelled out, because the derived form above would also be satisfied by both sides
    # changing together. Not structurally enforced: `_escalate_reason` reads `halt_reason`
    # off the payload, so a payload naming `run_cancelled` would have `escalate` write a superseded
    # reason. No shipped route produces one (every gate builds its own payload and the contracts default
    # to `extra="ignore"`), so this is a property of the routes rather than of the code.
    assert set(SUPERSEDED_BY_COMPLETION) == {
        PIPELINE_ERROR,
        RUN_CANCELLED,
        GRAPH_NOT_COMPLETED,
        NODE_NEVER_RAN,
    }
    # And every entry carries a reason for the decision, because the string is used: it travels into
    # `trace.jsonl` beside the outcome so the audit record explains itself.
    assert all(len(why) > 40 for why in SUPERSEDED_BY_COMPLETION.values())
    assert all(len(why) > 40 for why in KEPT_THROUGH_COMPLETION.values())


def test_the_tenth_reason_is_reachable_by_the_route_a_gate_routed_reason_uses() -> None:
    """The mechanical half of adding a reason, asserted mechanically.

    The test above compares the derivation's **union** against the two dicts, so a reason found by any
    route satisfies it — which means it would also pass if someone made a gate-routed reason visible by
    teaching the derivation a fourth route, or by naming it at a `halt_body` call site it does not belong
    at. This pins the route: `partial_fan_out` reaches `halt_body` because **`nodes/task_gate.py` imports
    it from `nodes.terminal`** and `escalate` passes whatever a gate put under `halt_reason` straight
    through, which is route C and is how `tasks_rejected` and `nothing_implemented` already work.

    The two negatives are the load-bearing half. It is **not** in `halt_body`, because no run-level writer
    names it — and route A is what `SUPERSEDED_BY_COMPLETION` is derived against, so a reason appearing
    there would have to be superseded by a completion. And it is not one `_escalate_reason` invents for a
    payload nobody claimed.
    """
    routes = _halt_reasons_in_the_source()

    assert PARTIAL_FAN_OUT in routes["gates"]
    assert PARTIAL_FAN_OUT not in routes["halt_body"]
    assert PARTIAL_FAN_OUT not in routes["escalate_invents"]
    # And it really is *this* gate's, not any gate's: the derivation globs `*_gate.py`, so naming the file
    # is what makes the claim checkable against `task_gate.py` rather than against the directory. Read as
    # an **import** rather than as a substring, which a comment mentioning the name would satisfy.
    import ast

    tree = ast.parse(
        (
            Path(__file__).resolve().parents[2] / "autonomous_agent" / "nodes" / "task_gate.py"
        ).read_text()
    )
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "autonomous_agent.nodes.terminal"
        for alias in node.names
    }
    assert "PARTIAL_FAN_OUT" in imported, sorted(imported)


@pytest.mark.parametrize("reason", sorted(SUPERSEDED_BY_COMPLETION))
async def test_a_completion_supersedes_each_run_level_halt(tmp_path: Path, reason: str) -> None:
    """Every reason a completion supersedes, moved rather than deleted, and stated in both records.

    Parametrised over the set rather than written once for `run_cancelled`, because the three reasons
    reach the run directory through three different writers and the only thing they share is this
    enumeration. What is asserted is the whole contract: `HALT.md` is gone (so
    `terminal_artifact_written` answers with one document), the bytes are not (so the earlier attempt's
    own explanation and artifact trail survive), and both `status.md` and `trace.jsonl` name the reason
    and the file.
    """
    led = _ledger(tmp_path)
    _full_plan_only_run(led)
    planted = _plant_halt(led, reason)
    run_dir = Path(led["run_dir"])

    await build_run_report(led).invoke_async("{}", led)

    assert not (run_dir / "HALT.md").exists(), "the stale halt is no longer a terminal document"
    assert (run_dir / SUPERSEDED_HALT).read_text() == planted, "and it was moved, not rewritten"
    assert terminal_artifact_written(led) == STATUS_DOCUMENT, "exactly one, in this direction too"

    status = (run_dir / "status.md").read_text()
    assert f"{EARLIER_HALT_HEADING} — superseded" in status
    assert f"reason `{reason}`" in status, "the reason comes from the halt, not from a guess"
    assert f"`{SUPERSEDED_HALT}`" in status, "and the reader is told where the document went"
    assert "rather than deleted" in status
    # The one claim the report attributes to the moved document has to be a claim that document really
    # makes, for **every** superseded reason. "Nothing after the halt ran" is true of the cancellation and
    # non-completion halts and false of `write_pipeline_halt`'s — so the sentence quotes `halt_body`'s own
    # closing line, and this is what would notice if that line were reworded out from under it.
    assert _HALT_CLOSING_CLAIM in planted, "the quoted claim is one this halt actually makes"
    assert _HALT_CLOSING_CLAIM in status, "and the report quotes it rather than paraphrasing it"
    assert "nothing in this pipeline verifies that any requirement was met" in status

    assert [(e["outcome"], e["reason"], e["moved_to"]) for e in _earlier_halt_events(led)] == [
        (SUPERSEDE_MOVED, reason, SUPERSEDED_HALT)
    ]
    assert (
        _earlier_halt_events(led)[0]["why"] == SUPERSEDED_BY_COMPLETION[reason]
    ), "the audit record carries the grounds for the decision, not just the decision"


@pytest.mark.parametrize("reason", sorted(KEPT_THROUGH_COMPLETION))
async def test_a_completion_keeps_each_routed_gate_halt(tmp_path: Path, reason: str) -> None:
    """The half that must never fire, and it is the half with something irreplaceable to lose.

    Each of these is a **deterministic refusal recorded nowhere else**, rendered by `escalate` — all but
    one from the `halt_reason`/`detail` a gate chose while it still had the failure in hand, and
    `malformed_payload` from `_escalate_reason`'s own `else` branch, which no gate decided at all. Either
    way the document is the only copy of that reasoning, and it is addressed to a human who is meant to
    act on it. A later attempt completing says nothing about whether they did. So the directory is left
    holding two documents **on purpose**, and `status.md` says which is which rather than leaving a reader
    to choose: that is the honest resolution of a case where erasing either record would be a lie.

    Parametrised over the dict rather than over a list, so a new kept reason brings its own case.
    """
    led = _ledger(tmp_path)
    _full_plan_only_run(led)
    planted = _plant_halt(led, reason)
    run_dir = Path(led["run_dir"])

    await build_run_report(led).invoke_async("{}", led)

    assert (run_dir / "HALT.md").read_text() == planted, "untouched, byte for byte"
    assert not (run_dir / SUPERSEDED_HALT).exists(), "and nothing was moved anywhere"
    assert terminal_artifact_written(led) == f"{STATUS_DOCUMENT} and HALT.md"

    status = (run_dir / "status.md").read_text()
    assert f"{EARLIER_HALT_HEADING} — kept, deliberately" in status
    assert f"names `{reason}`" in status
    assert KEPT_THROUGH_COMPLETION[reason] in status, "with the gate's own grounds for keeping it"
    assert "did not touch it" in status
    assert "two documents on purpose" in status

    assert [(e["outcome"], e["reason"], e["moved_to"]) for e in _earlier_halt_events(led)] == [
        (SUPERSEDE_KEPT, reason, None)
    ]


async def test_an_ordinary_completing_run_says_nothing_about_an_earlier_halt(
    tmp_path: Path,
) -> None:
    """`absent` is the common case and it must be silent in both records.

    A section reading "no earlier halt was found" on every run would train a reader to skip the one
    place this document explains why it may not be the only record in its own directory, and a trace
    line per completing run is noise a consumer has to filter. The headings list is asserted whole, so
    an accidental empty section fails here rather than in the section-order test above.
    """
    led = _ledger(tmp_path)
    _full_plan_only_run(led)

    await build_run_report(led).invoke_async("{}", led)

    status = (Path(led["run_dir"]) / "status.md").read_text()
    assert EARLIER_HALT_HEADING not in status
    assert [line for line in status.splitlines() if line.startswith("#")] == [
        "# Run status — `r1`",
        "## Documents",
        "## Guidance",
        "## Scope",  # the Business layer's scope record
        "## Blast radius",
        "## Research",
        "## Traceability",
        "## Delivery",
        "### Deviations",
        "## Design backlog",
        "## Implementation",
    ]
    assert _earlier_halt_events(led) == []
    assert supersede_earlier_halt(led).outcome == SUPERSEDE_ABSENT


# --- the two ledger facts `run_report` leaves behind ---------------------------------------------
#
# `cli._report_completion` has to tell "this attempt wrote the report" from "a report is in this
# directory", and the two differ on a route two plain `run --prompt X` commands reach, because the run
# id is `sha1(prompt)[:8]` and `new_run` mkdirs `exist_ok`. So `run_report` records both facts it alone
# holds — that its write returned, and the `SUPERSEDE_*` verdict the document was rendered from — and
# the console reads them instead of inferring them. The tests for what the console then prints are in
# `tests/integration/test_cli.py`; these are the facts themselves.


async def test_run_report_records_that_this_attempt_wrote_the_report(tmp_path: Path) -> None:
    """Absent before, `True` after, and the verdict beside it — on the ordinary run, which is `absent`.

    Both keys are asserted absent first, because their whole value is that a fresh ledger cannot have them:
    that is what makes their presence a statement about *this* attempt rather than about the directory.
    """
    led = _ledger(tmp_path)
    _full_plan_only_run(led)
    assert LEDGER_REPORT_WRITTEN not in led
    assert LEDGER_REPORT_EARLIER_HALT not in led

    await build_run_report(led).invoke_async("{}", led)

    assert (Path(led["run_dir"]) / "status.md").is_file()
    assert led[LEDGER_REPORT_WRITTEN] is True
    assert led[LEDGER_REPORT_EARLIER_HALT] == SUPERSEDE_ABSENT, (
        "the one verdict that renders no earlier-halt section, so it is the one the console must not "
        "claim a section for"
    )
    assert LEDGER_BUILD_STATE not in led, (
        "a plan-only run renders no build line, which is why that key could not be the fact exit 0 is "
        "gated on"
    )


@pytest.mark.parametrize(
    ("reason", "verdict"),
    [
        (DESIGN_REJECTED, SUPERSEDE_KEPT),
        (PIPELINE_ERROR, SUPERSEDE_MOVED),
    ],
)
async def test_the_recorded_verdict_is_the_one_the_document_was_rendered_from(
    tmp_path: Path, reason: str, verdict: str
) -> None:
    """One `Supersession`, three consumers, and they must not disagree: the document, the trace, the ledger.

    Two rows rather than one because the verdict is the point: a kept routed refusal and a superseded
    run-level halt are the two directions, and both are rendered from the same value the ledger carries.
    Asserted against the trace event rather than against the literal alone, so a future change that
    reclassifies a shape moves all three together or fails here.
    """
    led = _ledger(tmp_path)
    _full_plan_only_run(led)
    _plant_halt(led, reason)

    await build_run_report(led).invoke_async("{}", led)

    assert led[LEDGER_REPORT_WRITTEN] is True
    assert led[LEDGER_REPORT_EARLIER_HALT] == verdict
    assert [e["outcome"] for e in _earlier_halt_events(led)] == [
        verdict
    ], "the ledger and the audit record are the same reading of the same directory"
    assert EARLIER_HALT_HEADING in (Path(led["run_dir"]) / "status.md").read_text(), (
        "and a section really is rendered, which is what the console's clause says for every verdict "
        "but `absent`"
    )


async def test_a_status_md_write_that_fails_records_neither_ledger_fact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The keys go in **after** the write, so a write that raises must leave both absent.

    This is the difference between "the report landed" and "the report was attempted", and the console
    spends exit 0 on the first. `run_report` catches nothing here deliberately — the raise reaches
    `cli._drive_or_halt`, which halts the run — so the assertion is that the exception propagates *and*
    leaves no claim behind.
    """
    from autonomous_agent.nodes import terminal

    real = terminal.write_artifact

    def refuse(ledger: RunLedger, relative_path: str, content: str) -> Path:
        if relative_path == STATUS_DOCUMENT:
            raise OSError("no space left on device")
        return real(ledger, relative_path, content)

    monkeypatch.setattr(terminal, "write_artifact", refuse)
    led = _ledger(tmp_path)
    _full_plan_only_run(led)

    with pytest.raises(OSError, match="no space left"):
        await build_run_report(led).invoke_async("{}", led)

    assert not (Path(led["run_dir"]) / "status.md").exists()
    assert LEDGER_REPORT_WRITTEN not in led, "nothing may claim a document that is not there"
    assert LEDGER_REPORT_EARLIER_HALT not in led


def test_the_attempt_scoped_keys_are_named_in_one_place(tmp_path: Path) -> None:
    """`LEDGER_ATTEMPT_KEYS` is the list `cli.resume_pipeline` drops, and it is the whole per-attempt set.

    Pinned here rather than only at the call site so that a fourth per-attempt fact added to `run_report`
    fails beside the constant that explains why it must be dropped, instead of surviving a rehydrate into
    the next attempt.
    """
    assert set(LEDGER_ATTEMPT_KEYS) == {
        LEDGER_BUILD_STATE,
        LEDGER_REPORT_WRITTEN,
        LEDGER_REPORT_EARLIER_HALT,
    }
    assert len(LEDGER_ATTEMPT_KEYS) == 3, "a tuple, and no duplicates"
    # None of the three is a key `new_run` creates, which is what makes a plain `run` clean by
    # construction and the rehydrate the only door.
    assert not set(LEDGER_ATTEMPT_KEYS) & set(_ledger(tmp_path))


def test_the_seven_supersede_outcomes_are_enumerated_in_one_place() -> None:
    """`SUPERSEDE_OUTCOMES` is what `cli._earlier_halt_clause` tests membership against before naming a value.

    Two properties, and the second is the one that matters: the tuple is exactly the seven constants, and
    `SUPERSEDE_ABSENT` is in it — because the console's clause branches on `absent` *first* and then on
    membership, so an `absent` missing from here would still be handled while any other new outcome would
    fall through to the clause that claims nothing. That is the safe direction, and it is only safe if an
    eighth outcome added to this module fails this test rather than being printed as a verdict.
    """
    assert SUPERSEDE_OUTCOMES == (
        SUPERSEDE_ABSENT,
        SUPERSEDE_MOVED,
        SUPERSEDE_KEPT,
        SUPERSEDE_UNRECOGNISED,
        SUPERSEDE_NOT_A_FILE,
        SUPERSEDE_FAILED,
        SUPERSEDE_UNKNOWN,
    )
    assert len(set(SUPERSEDE_OUTCOMES)) == 7, "seven distinct strings, no alias"
    # Derived rather than restated: every `SUPERSEDE_*` constant this module exports is in the tuple.
    from autonomous_agent.nodes import terminal

    declared = {
        v
        for k, v in vars(terminal).items()
        if k.startswith("SUPERSEDE_") and k != "SUPERSEDE_OUTCOMES" and isinstance(v, str)
    }
    assert declared == set(SUPERSEDE_OUTCOMES)


@pytest.mark.parametrize(
    ("label", "text"),
    [
        ("not a halt at all", "# Some other document\n\nwritten by something else\n"),
        (
            "a reason this pipeline does not have",
            "# Run halted — review_cap_exceeded\n\n**Run:** `r1` · **Implementing code:** no\n",
        ),
        (
            "a halt belonging to another run",
            "# Run halted — run_cancelled\n\n**Run:** `r2` · **Implementing code:** no\n",
        ),
        # A file whose own `**Run:**` line names another run; the marker for *this* run is
        # quoted in the body, where a substring test over the whole head would find it. Everything about
        # it is a real halt's shape except the one line that says whose it is.
        (
            "a halt of another run that quotes this run's marker in its body",
            (
                "# Run halted — run_cancelled\n\n**Run:** `someone-else` · **Implementing code:** no\n\n"
                "## Why\n\nsomebody pasted this in, and it quotes **Run:** `r1` from another file\n"
            ),
        ),
        # The same forgery one line further down, because the check is positional: a marker on line 3 is not
        # on the line `halt_body` writes either, so the check must refuse it rather than scan nearby lines.
        (
            "this run's marker one line below where the writer puts it",
            "# Run halted — run_cancelled\n\n\n**Run:** `r1` · **Implementing code:** no\n",
        ),
        ("empty", ""),
    ],
)
async def test_a_halt_this_product_did_not_write_is_never_moved(
    tmp_path: Path, label: str, text: str
) -> None:
    """Provenance, and all three tests are required because each alone accepts something.

    The header alone would accept a `HALT.md` copied in from another run — plausible on a machine where
    someone is comparing two failures — and the run id alone would accept a `status.md` renamed by hand.
    A reason the pipeline does not enumerate fails too, deliberately: this answer decides whether a file
    is moved, and a reason nothing here can classify is not one it may act on. Every shape is left
    exactly where it is and reported, because a file nobody can account for is a thing a human should
    see rather than a thing to tidy away.

    **The run-id test is positional**, and the two forged cases here are why: a substring test over the
    head would pass a file that merely *quoted* ``**Run:** `r1` `` anywhere in its body. What the check
    asserts is that the marker is on the line `halt_body` puts it on, which
    `test_every_halt_writer_puts_the_run_marker_where_the_provenance_check_looks` pins from the writers'
    side — so this pair cannot be satisfied by tightening the check until real halts stop being
    recognised.
    """
    led = _ledger(tmp_path)
    _full_plan_only_run(led)
    write_artifact(led, "HALT.md", text)
    run_dir = Path(led["run_dir"])

    await build_run_report(led).invoke_async("{}", led)

    assert (run_dir / "HALT.md").read_text() == text, label
    assert not (run_dir / SUPERSEDED_HALT).exists()
    status = (run_dir / "status.md").read_text()
    assert f"{EARLIER_HALT_HEADING} — not this pipeline's" in status
    assert "left exactly as it is" in status
    assert [(e["outcome"], e["reason"]) for e in _earlier_halt_events(led)] == [
        (SUPERSEDE_UNRECOGNISED, None)
    ]


async def test_a_halt_of_this_run_that_cannot_be_read_is_reported_as_one_that_might_be(
    tmp_path: Path,
) -> None:
    """A genuine halt of this run that is **unreadable** lands as `unrecognised`, and the prose must not
    then assert three causes that are all false.

    `_earlier_halt_reason` answers `None` for a read failure exactly as it does for a foreign document, so
    both arrive at the same outcome — which is the right conservative behaviour, since a file that cannot
    be read cannot be shown to be this product's either. The sentence must not offer
    "either its first line is not ours, or the reason is not ours, or it does not name this run" about a
    file that satisfies all three. Reachable by a transient read error on a network filesystem and not
    only by `chmod`, which is why the wording matters rather than the permission bit.

    The mode is restored in `finally` because a `0o000` file inside `tmp_path` would otherwise defeat
    pytest's own cleanup.
    """
    led = _ledger(tmp_path)
    _full_plan_only_run(led)
    planted = _plant_halt(led, RUN_CANCELLED)
    run_dir = Path(led["run_dir"])
    halt = run_dir / "HALT.md"
    halt.chmod(0o000)
    try:
        await build_run_report(led).invoke_async("{}", led)
    finally:
        halt.chmod(0o600)

    assert halt.read_text() == planted, "untouched: unreadable is not a licence to move it"
    assert not (run_dir / SUPERSEDED_HALT).exists()
    status = (run_dir / "status.md").read_text()
    assert f"{EARLIER_HALT_HEADING} — not this pipeline's" in status
    assert (
        "or it could not be read at all" in status
    ), "the fourth possibility, named because on this checkout it is the likeliest one"
    assert [(e["outcome"], e["reason"]) for e in _earlier_halt_events(led)] == [
        (SUPERSEDE_UNRECOGNISED, None)
    ]


def test_every_halt_writer_puts_the_run_marker_where_the_provenance_check_looks(
    tmp_path: Path,
) -> None:
    """The positional provenance test, pinned from the **writers'** side. All five, driven.

    `_HALT_RUN_LINE` is a claim about `halt_body`'s output, and a claim about output is only worth what a
    test of the real writers is worth: if the header block ever grows a line, this check silently stops
    recognising real halts and supersession silently stops firing — the exact failure mode
    `test_the_name_the_exactly_one_check_watches_is_the_name_a_halt_writer_creates` exists for on the
    filename. So every one of the five writers is driven into a fresh run directory (fresh because three of
    them consult `terminal_artifact_written` and would decline beside an existing document), and each
    document is then read back **through the check that will have to recognise it**.

    The reason each writer's halt is also handed to `_earlier_halt_reason` rather than just string-searched
    is that string-searching would pass a marker anywhere in the file, which is what the positional check refuses.
    """
    writers: list[tuple[str, Any]] = [
        (PIPELINE_ERROR, lambda led: write_pipeline_halt(led, RuntimeError("boom"))),
        (RUN_CANCELLED, lambda led: write_cancellation_halt(led, None, absorbed=False)),
        (
            GRAPH_NOT_COMPLETED,
            lambda led: write_incomplete_halt(led, graph_outcome(_failed(), budget_s=3600)),
        ),
        (
            NODE_NEVER_RAN,
            lambda led: write_never_ran_halt(
                led,
                graph_completeness(
                    _fake_graph(_PIPELINE_EDGES),
                    graph_outcome(
                        _completed("business", "req_gate", "architect_design", "escalate")
                    ),
                ),
            ),
        ),
    ]
    for index, (reason, write) in enumerate(writers):
        led = _ledger(tmp_path / f"w{index}")
        assert write(led) == reason, "the writer wrote, so what follows is about a real halt"
        lines = (Path(led["run_dir"]) / "HALT.md").read_text().splitlines()
        assert f"**Run:** `{led['run_id']}`" in lines[_HALT_RUN_LINE], reason
        assert _earlier_halt_reason(led, Path(led["run_dir"]) / "HALT.md") == reason, (
            f"{reason} is recognised by the check that decides whether it may be superseded — a header "
            f"block that grew a line would fail here rather than disabling supersession in silence"
        )

    # The fifth writer is a node, so it is driven as one. Kept in the same test because the property is
    # `halt_body`'s and there is exactly one of it.
    led = _ledger(tmp_path / "escalated")
    asyncio.run(
        build_escalate(led).invoke_async(
            json.dumps({"halt_reason": DESIGN_REJECTED, "detail": "d"}), led
        )
    )
    lines = (Path(led["run_dir"]) / "HALT.md").read_text().splitlines()
    assert f"**Run:** `{led['run_id']}`" in lines[_HALT_RUN_LINE]
    assert _earlier_halt_reason(led, Path(led["run_dir"]) / "HALT.md") == DESIGN_REJECTED


def test_a_directory_named_halt_md_is_reported_rather_than_recorded_as_an_absence(
    tmp_path: Path,
) -> None:
    """The second `not_a_file` shape, and the one that cannot be explained away as a link.

    A directory called `HALT.md` is not something any run creates, and `absent` would be the wrong
    answer for it: whatever put it there, `terminal_artifact_written` counts the name, so the reader
    of a completed run would get a directory holding `status.md` **and** `HALT.md` with the report saying
    nothing about the second. Nothing is touched — the directory and its contents survive — and both
    records say so.
    """
    led = _ledger(tmp_path)
    _full_plan_only_run(led)
    run_dir = Path(led["run_dir"])
    (run_dir / "HALT.md").mkdir()
    (run_dir / "HALT.md" / "inside.txt").write_text("whatever was in here stays in here")

    asyncio.run(build_run_report(led).invoke_async("{}", led))

    assert (run_dir / "HALT.md").is_dir(), "untouched"
    assert (run_dir / "HALT.md" / "inside.txt").read_text().startswith("whatever")
    assert not (run_dir / SUPERSEDED_HALT).exists()
    status = (run_dir / "status.md").read_text()
    assert f"{EARLIER_HALT_HEADING} — not a regular file" in status
    assert "is not a regular file, and it was left exactly as it is" in status
    assert "nothing was read from it, nothing was moved and nothing was removed" in status
    assert "reason `" not in status.split("## Documents")[0], (
        "and it claims no reason: nothing was read, so `None` means not said here as everywhere else in "
        "this module"
    )
    assert "nothing in this pipeline verifies that any requirement was met" in status
    assert [(e["outcome"], e["reason"], e["moved_to"]) for e in _earlier_halt_events(led)] == [
        (SUPERSEDE_NOT_A_FILE, None, None)
    ]


def test_a_symlinked_halt_is_neither_followed_nor_moved(tmp_path: Path) -> None:
    """The one shape that could reach outside the run directory, refused before it is read.

    `Path.rename` moves a *link* rather than its target, so this is not a route to writing outside
    the run directory — but a link whose target happened to be a real halt of this run would be
    "superseded" by moving the link and leaving the halt, which reports something false in both
    records. Refusing every symlink outright is cheaper than reasoning about that, and it is what makes
    "the only paths this code builds are a resolved run_dir joined with a literal name" the whole story.

    The refusal is recorded as `not_a_file`, not `absent`: `absent` renders no `status.md` section and
    writes no trace event — while `terminal_artifact_written` counts the *name* and answers `HALT.md` for
    the same directory, so a reader would get two terminal names and no account of the second.
    `not_a_file` is reported in both records and still touches nothing.
    """
    led = _ledger(tmp_path)
    run_dir = Path(led["run_dir"])
    real = tmp_path / "outside.md"
    real.write_text(halt_body(led, RUN_CANCELLED, "a real halt, in the wrong place"))
    (run_dir / "HALT.md").symlink_to(real)

    found = supersede_earlier_halt(led)

    assert found.outcome == SUPERSEDE_NOT_A_FILE, (
        "no halt of this run's is here — a link is not a document — but the name is taken, and "
        "`absent` is what said nothing about it"
    )
    assert (found.reason, found.moved_to) == (None, None), "nothing was read and nothing moved"
    assert (run_dir / "HALT.md").is_symlink(), "the link is untouched"
    assert real.is_file() and real.read_text().startswith(f"# Run halted — {RUN_CANCELLED}")
    assert not (run_dir / SUPERSEDED_HALT).exists()
    assert [(e["outcome"], e["reason"]) for e in _earlier_halt_events(led)] == [
        (SUPERSEDE_NOT_A_FILE, None)
    ], "and the reader of the log is told, which `absent` did not do"


def test_a_second_supersession_never_overwrites_the_first(tmp_path: Path) -> None:
    """`os.rename` replaces its target silently, so the free-name search is the only thing preventing a loss.

    Nearly unreachable in the shipped product — once `status.md` exists every later cancellation and
    non-completion *declines* to write `HALT.md`, so there is normally no second halt to supersede — and
    reachable by an operator who removed `status.md` by hand between two attempts. The name pattern
    follows `ledger._make_execution_dir`'s: the first collision is `-2`, so the name reads as the second
    superseded halt rather than starting at a confusing `-1`.
    """
    led = _ledger(tmp_path)
    run_dir = Path(led["run_dir"])
    first = _plant_halt(led, RUN_CANCELLED)
    assert supersede_earlier_halt(led).moved_to == SUPERSEDED_HALT

    second = _plant_halt(led, PIPELINE_ERROR)
    found = supersede_earlier_halt(led)

    assert found.moved_to == "HALT.superseded-2.md"
    assert (run_dir / SUPERSEDED_HALT).read_text() == first, "the first record survived the second"
    assert (run_dir / "HALT.superseded-2.md").read_text() == second
    assert not (run_dir / "HALT.md").exists()


def test_a_halt_that_cannot_be_moved_is_reported_rather_than_raised(tmp_path: Path) -> None:
    """The filesystem refusing the operation, driven for real rather than mocked. Nothing escapes.

    This runs at the end of a **successful** run, so a raise here would turn a completed run into a
    failed one and lose the report it is annotating — the same trade `annotate_requirements_document`
    and `cli._close_sandbox` already make. A read-only run directory is the honest way to see it: the
    rename is refused by the kernel, and `failed` is reported rather than `unknown`, because an earlier
    halt of this run *was* found and is still sitting there.

    Nothing is recorded in the trace either, and that is a bound rather than a bug: `append_trace`
    writes into the same directory. The second call is the one that matters — a guard that also
    swallowed a working supersession would be worse than the hole it closes.
    """
    led = _ledger(tmp_path)
    run_dir = Path(led["run_dir"])
    planted = _plant_halt(led, RUN_CANCELLED)
    run_dir.chmod(0o500)
    try:
        found = supersede_earlier_halt(led)
    finally:
        run_dir.chmod(0o700)

    assert found == (SUPERSEDE_FAILED, RUN_CANCELLED, None)
    assert (run_dir / "HALT.md").read_text() == planted, "and it did not lose the halt"
    assert not (run_dir / SUPERSEDED_HALT).exists()
    assert _earlier_halt_events(led) == [], "the trace writes into the same unwritable directory"

    assert supersede_earlier_halt(led).outcome == SUPERSEDE_MOVED, "the guard is not a blanket"


def test_the_free_name_search_gives_up_rather_than_overwriting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every superseded name taken is a `failed`, not an overwrite of the last one.

    `_MAX_SUPERSEDED` is patched down rather than 100 files written, because the number is a bound and
    not the behaviour: what is asserted is that exhausting it declines.
    """
    from autonomous_agent.nodes import terminal

    monkeypatch.setattr(terminal, "_MAX_SUPERSEDED", 3)
    led = _ledger(tmp_path)
    run_dir = Path(led["run_dir"])
    for name in (SUPERSEDED_HALT, "HALT.superseded-2.md", "HALT.superseded-3.md"):
        write_artifact(led, name, f"taken: {name}")
    planted = _plant_halt(led, GRAPH_NOT_COMPLETED)

    found = supersede_earlier_halt(led)

    assert found == (SUPERSEDE_FAILED, GRAPH_NOT_COMPLETED, None)
    assert (run_dir / "HALT.md").read_text() == planted
    assert (run_dir / SUPERSEDED_HALT).read_text() == f"taken: {SUPERSEDED_HALT}"
    assert [e["outcome"] for e in _earlier_halt_events(led)] == [SUPERSEDE_FAILED]


async def test_a_completed_run_still_gets_its_report_when_the_move_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The property the whole guard exists for: a failed move costs a sentence, never the document.

    The rename is broken rather than the directory, because a read-only directory would take
    `status.md` with it and prove nothing about this. What the report then says is worded from what
    actually landed — the stale halt is still there and named as stale: a caller-facing sentence must
    not assert a file that is not there, and the same rule applies to a document asserting a file that
    did not move.
    """
    led = _ledger(tmp_path)
    _full_plan_only_run(led)
    planted = _plant_halt(led, RUN_CANCELLED)

    def refuse(self: Path, target: object) -> Path:
        raise OSError("the filesystem said no")

    monkeypatch.setattr(Path, "rename", refuse)

    await build_run_report(led).invoke_async("{}", led)

    run_dir = Path(led["run_dir"])
    status = (run_dir / "status.md").read_text()
    assert status.startswith("# Run status — `r1`"), "the run still has its report"
    assert f"{EARLIER_HALT_HEADING} — stale, and it could not be moved" in status
    assert "the move did not happen" in status
    assert "neither was overwritten" in status
    assert (run_dir / "HALT.md").read_text() == planted
    assert [e["outcome"] for e in _earlier_halt_events(led)] == [SUPERSEDE_FAILED]


def test_a_run_directory_that_cannot_be_read_is_unknown_and_not_absent(tmp_path: Path) -> None:
    """ "Nothing was there" and "we could not tell" look identical from outside, so they are two values.

    `absent` records nothing at all, so folding this into it would make a directory nobody could read
    indistinguishable from the ordinary completing run.
    """
    led = _ledger(tmp_path)
    broken: RunLedger = {**led, "run_dir": str(tmp_path / "gone" / "deeper")}

    found = supersede_earlier_halt({k: v for k, v in broken.items() if k != "run_dir"})
    assert found == (SUPERSEDE_UNKNOWN, None, None), "a ledger with no run_dir at all"

    (tmp_path / "not-a-directory").write_text("a file, so nothing resolves underneath it")
    as_file: RunLedger = {**led, "run_dir": str(tmp_path / "not-a-directory")}
    assert (
        supersede_earlier_halt(as_file).outcome == SUPERSEDE_ABSENT
    ), "a run directory that is a file holds no HALT.md, which is a readable answer and not a failure"


def test_the_earlier_halt_event_is_invisible_to_every_consumer_of_the_shared_log(
    tmp_path: Path,
) -> None:
    """`trace.jsonl` is shared, and its three readers must not notice this event kind.

    Checked by each consumer's own filter rather than argued: `nodes/terminal.py` selects
    `phase == "exit"` for the traceability matrix and `_joins`, and `node == "guidance"` for the
    provenance table; `activity.recount_events` counts `node in ("tool", "model")`. This event is filed
    under `node: "run_report"` — the node that writes it — with a phase that is **not** `exit`, so
    `run_report`'s own exit event stays the only one the matrix sees and no activity counter moves. A
    moved file is not a tool call.
    """
    from autonomous_agent.activity import recount_events

    led = _ledger(tmp_path)
    _req_gate(led, "R1")
    _plant_halt(led, RUN_CANCELLED)
    supersede_earlier_halt(led)

    events = read_trace(led)
    event = next(e for e in events if e["phase"] == EARLIER_HALT_PHASE)
    assert (event["node"], event["phase"]) == ("run_report", EARLIER_HALT_PHASE)
    assert event["node"] != "guidance", "invisible to the provenance table"
    assert event["phase"] != "exit", "invisible to the traceability matrix and to `_joins`"
    assert [e["node"] for e in events if e["phase"] == "exit"] == ["req_gate"]
    assert recount_events(events) == recount_events([e for e in events if e is not event])


def test_the_name_the_exactly_one_check_watches_is_the_name_a_halt_writer_creates(
    tmp_path: Path,
) -> None:
    """The one drift that would make supersession silently never fire, tested by driving a real writer.

    `TERMINAL_ARTIFACTS`, `HALT_DOCUMENT` and `supersede_earlier_halt` all name the halt document, and all
    five writers spell the literal — the same arrangement `build_run_report` already has with
    `STATUS_DOCUMENT`. A constant shared by two call sites would be weaker evidence than this: what has
    to hold is that the file a writer *creates* is the file the check watches and the file supersession
    moves, and only driving a writer and reading the directory can say so.
    """
    led = _ledger(tmp_path)
    assert write_cancellation_halt(led) == RUN_CANCELLED
    written = sorted(p.name for p in Path(led["run_dir"]).iterdir() if p.is_file())

    assert HALT_DOCUMENT in written
    assert TERMINAL_ARTIFACTS == (STATUS_DOCUMENT, HALT_DOCUMENT)
    assert terminal_artifact_written(led) == HALT_DOCUMENT
    assert supersede_earlier_halt(led) == (SUPERSEDE_MOVED, RUN_CANCELLED, SUPERSEDED_HALT)
    assert (
        SUPERSEDED_HALT not in TERMINAL_ARTIFACTS
    ), "the moved file must stop being a terminal document, or the move would achieve nothing"


def test_the_console_reads_a_halt_reason_off_the_document_that_names_it(tmp_path: Path) -> None:
    """`halt_reason_written` is what lets `cli._report_completion` name a reason it did not invent.

    Driven through a real writer per reason rather than a planted string, because the point of the function
    is to agree with what a writer produced: the reason printed on stderr and the reason in the header have
    to be the same string, and nothing else in the product carries a routed reason once the graph has
    returned (`escalate`'s payload is gone, and the ledger records only the build state).
    """
    for reason in (BLOCKED_REQUIREMENTS, DESIGN_REJECTED, TASKS_REJECTED):
        led = _ledger(tmp_path / reason)
        asyncio.run(
            build_escalate(led).invoke_async(
                json.dumps({"halt_reason": reason, "detail": "d"}), led
            )
        )
        assert halt_reason_written(led) == reason

    run_level = _ledger(tmp_path / "cancelled")
    assert write_cancellation_halt(run_level) == RUN_CANCELLED
    assert halt_reason_written(run_level) == RUN_CANCELLED


def test_the_console_names_no_reason_for_anything_it_cannot_account_for(tmp_path: Path) -> None:
    """Six shapes, one answer: `None` means "nothing here established a reason", never "there is none".

    The caller words its message without a reason rather than guessing, which is the same rule the rest of
    this module runs on. The unreadable case is worth driving: on a network filesystem a transient read
    failure has to produce a message about a halt without a reason rather
    than a traceback out of a console reporter.
    """
    absent = _ledger(tmp_path / "absent")
    assert halt_reason_written(absent) is None, "no HALT.md at all"

    foreign = _ledger(tmp_path / "foreign")
    write_artifact(
        foreign, "HALT.md", halt_body({**foreign, "run_id": "somebody-else"}, RUN_CANCELLED, "d")
    )
    assert halt_reason_written(foreign) is None, "a real halt, of another run"

    unknown = _ledger(tmp_path / "unknown")
    write_artifact(unknown, "HALT.md", "# Run halted — review_cap_exceeded\n\n**Run:** `r1`\n")
    assert halt_reason_written(unknown) is None, "a reason this module does not enumerate"

    not_a_file = _ledger(tmp_path / "dir")
    (Path(not_a_file["run_dir"]) / "HALT.md").mkdir()
    assert halt_reason_written(not_a_file) is None, "a directory is not a document"

    unreadable = _ledger(tmp_path / "unreadable")
    assert write_cancellation_halt(unreadable) == RUN_CANCELLED
    halt = Path(unreadable["run_dir"]) / "HALT.md"
    halt.chmod(0o000)
    try:
        assert halt_reason_written(unreadable) is None, "a genuine halt that cannot be read"
    finally:
        halt.chmod(0o600)

    no_dir = {k: v for k, v in absent.items() if k != "run_dir"}
    assert halt_reason_written(no_dir) is None, "and a ledger with no run_dir raises nothing"


def _halt_writers_in_the_source() -> dict[str, bool]:
    """Every function in `nodes/terminal.py` that writes `HALT.md`, and whether it consults the check.

    Derived from the module's AST rather than listed, because the thing being tested is a **count in a
    comment** and a count in a comment is exactly what nobody re-derives. Both halves of the docstring's
    claim ("three of the five") come from here: the enclosing function of every
    `write_artifact(..., "HALT.md", ...)` call, and whether that function's body mentions
    `terminal_artifact_written`. `escalate` is a closure inside `build_escalate`, so the nearest enclosing
    `FunctionDef` is the right unit and is what an `ast.walk` from each `FunctionDef` finds.
    """
    import ast

    # Located from this file rather than from the working directory, on `test_config.py`'s and
    # `test_history.py`'s precedent: a test that reads source must not depend on where pytest was invoked.
    source = (
        Path(__file__).resolve().parents[2] / "autonomous_agent" / "nodes" / "terminal.py"
    ).read_text()
    tree = ast.parse(source)
    writers: dict[str, bool] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        body = ast.dump(node)
        writes = any(
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id == "write_artifact"
            and any(
                isinstance(arg, ast.Constant) and arg.value == HALT_DOCUMENT for arg in call.args
            )
            for call in ast.walk(node)
        )
        # A nested writer is found twice — once for itself and once for the function it lives in — and
        # only the innermost one is the writer. `build_escalate` writes nothing itself, so it is excluded
        # by looking for the call in a function that has no nested function containing it.
        nested = any(
            isinstance(inner, ast.FunctionDef) and inner is not node for inner in ast.walk(node)
        )
        if writes and not nested:
            writers[node.name] = "terminal_artifact_written" in body
    return writers


def test_the_exactly_one_check_names_every_writer_that_consults_it() -> None:
    """The count in `terminal_artifact_written`'s own docstring, derived from the code instead of trusted.

    Prose that counts things drifts, and the only durable fix is to make the prose a test's subject: the
    writers are derived from the module's AST, the consulting subset is derived from their bodies, and the
    docstring has to name both.

    What it does **not** assert is that a particular writer should or should not consult the check — that is
    a decision, argued in the docstring and pinned by the behaviour tests above and below. This asserts only
    that the description matches the code.
    """
    writers = _halt_writers_in_the_source()
    consulting = {name for name, consults in writers.items() if consults}

    assert set(writers) == {
        "escalate",
        "write_pipeline_halt",
        "write_cancellation_halt",
        "write_incomplete_halt",
        "write_never_ran_halt",
    }, "five writers of one name, and the module header says exactly this list"
    assert consulting == {
        "write_cancellation_halt",
        "write_incomplete_halt",
        "write_never_ran_halt",
    }, "the three that decline rather than overwrite"

    documented = terminal_artifact_written.__doc__ or ""
    assert (
        f"**three of the five** `{HALT_DOCUMENT}` writers" in documented
    ), f"the docstring has to carry the counts the code produces: {len(consulting)} of {len(writers)}"
    for name in consulting:
        assert (
            f"`{name}`" in documented
        ), "and name them, so the next writer edits a list it is missing from"
    # The other half of the same claim, in the module header, where a reader arrives first.
    header = sys.modules["autonomous_agent.nodes.terminal"].__doc__ or ""
    assert f"`{HALT_DOCUMENT}` has five writers" in header
    assert "The last three consult the" in header


@pytest.mark.parametrize(
    ("later", "expected_header"),
    [("escalate", BLOCKED_REQUIREMENTS), ("pipeline", PIPELINE_ERROR)],
)
def test_a_later_unconditional_writer_replaces_an_earlier_halt_and_the_trace_keeps_both(
    tmp_path: Path, later: str, expected_header: str
) -> None:
    """The bound on the exactly-one check, pinned as behaviour so the docstring cannot drift from it.

    Two of the five writers do **not** consult the check. An exception arriving after a terminal artifact
    exists is "a loud contradiction a human can see in the same directory" only when the existing document
    is `status.md` — different name, both survive — and not when it is a `HALT.md`, because both writers
    write that same name and `write_artifact` replaces: a `graph_not_completed` halt
    followed by either writer leaves that writer's header and **no copy of the earlier prose anywhere**.

    It is left this way deliberately, and the reason is in the docstring: declining instead would leave the
    directory naming an *earlier* attempt's reason for a run whose current attempt refused for its own, and
    a gate's own account is the thing `KEPT_THROUGH_COMPLETION` exists to protect. What makes the trade
    tolerable is the last two assertions — `trace.jsonl` holds an event for **both**, so the earlier
    *reason* is recoverable even though the earlier *explanation* is not. If someone makes these writers
    consult the check, this test is the one to change, and the assertions say what has to be argued.
    """
    led = _ledger(tmp_path)
    assert (
        write_incomplete_halt(led, graph_outcome(_failed(), budget_s=3600)) == GRAPH_NOT_COMPLETED
    )
    halt = Path(led["run_dir"]) / "HALT.md"
    first = halt.read_text()
    assert GRAPH_NOT_COMPLETED in first

    if later == "escalate":
        asyncio.run(
            build_escalate(led).invoke_async(
                json.dumps({"halt_reason": BLOCKED_REQUIREMENTS, "detail": "d"}), led
            )
        )
    else:
        write_pipeline_halt(led, RuntimeError("boom"))

    assert halt.read_text().startswith(f"# Run halted — {expected_header}")
    assert GRAPH_NOT_COMPLETED not in halt.read_text(), "the earlier document is gone, not renamed"
    assert not (
        Path(led["run_dir"]) / SUPERSEDED_HALT
    ).exists(), (
        "neither writer moves what it replaces — that is the third option, and it is not taken"
    )
    assert terminal_artifact_written(led) == HALT_DOCUMENT, "still exactly one terminal document"
    reasons = [e.get("reason") for e in read_trace(led)]
    assert GRAPH_NOT_COMPLETED in reasons and expected_header in reasons, (
        "the recoverable half: both reasons are in the audit log, so what the replacement costs is the "
        "earlier document's prose and not the fact that it happened"
    )


#
# --- The report's joins accumulate rather than assign. ---
#
# Reducing the trace log to one exit event per node id, last writer winning, would lose every writer
# but the last under a fan-out: with five writers under `task_gate` the matrix would hold one row of
# five, four requirements would read `not covered`, and four of five implementation paths and guidance
# sources would vanish, at exit 0 with nothing on stderr.
#
# `task_gate` therefore accumulates by task id — which leaves the resume case a no-op — and the
# guidance table groups by `config.role_family` and merges. `req_gate` and `design_gate` still
# assign, deliberately.
#


def _five_stories() -> dict[str, list[str]]:
    return {f"S{n}": [str(n)] for n in range(1, 6)}


def _one_slice(led: RunLedger, n: int) -> None:
    """One writer's `task_gate` exit event: its own task, its own file, its own path finding."""
    _task_gate(
        led,
        [_task(f"T{n}", f"implement S{n}", reqs=[str(n)], stories=[f"S{n}"], done=True)],
        implemented=True,
        implementation={"files_added": [f"src/S{n}.java"], "test_command": f"mvn -pl s{n} test"},
        unverified={f"src/S{n}.java": "not found in the workspace"},
    )


def test_five_writers_under_one_node_id_all_reach_the_matrix(tmp_path: Path) -> None:
    """Five writers under `task_gate`: five rows, not one."""
    led = _ledger(tmp_path, implement_code=True)
    _req_gate(led, *(str(n) for n in range(1, 6)))
    _design_gate(led, _five_stories())
    for n in range(1, 6):
        _one_slice(led, n)

    rows = traceability_matrix(led)
    assert [row["task_id"] for row in rows] == ["T1", "T2", "T3", "T4", "T5"]
    assert uncovered_requirements(led) == [], "and no requirement reads as uncovered"


def test_five_writers_all_reach_the_fulfilment_annotation_too(tmp_path: Path) -> None:
    """The same join, written back into the deliverable. It must not render `not covered` four times over
    work that was done — the failure mode a reader of `requirements.md` would act on."""
    from autonomous_agent.nodes.terminal import requirement_fulfilment

    led = _ledger(tmp_path, implement_code=True)
    _req_gate(led, *(str(n) for n in range(1, 6)))
    _design_gate(led, _five_stories())
    for n in range(1, 6):
        _one_slice(led, n)

    verdicts = {f.requirement_id: f.status for f in requirement_fulfilment(led)}
    assert set(verdicts) == {"1", "2", "3", "4", "5"}
    assert all("reported done" in status for status in verdicts.values()), verdicts


def test_five_writers_implementation_claims_are_unioned(tmp_path: Path) -> None:
    """All five paths reach the Implementation section, and the path findings with them."""
    from autonomous_agent.nodes.terminal import _joins

    led = _ledger(tmp_path, implement_code=True)
    _req_gate(led, "1")
    _design_gate(led, _five_stories())
    for n in range(1, 6):
        _one_slice(led, n)

    joins = _joins(led)
    assert joins.implementation["files_added"] == [f"src/S{n}.java" for n in range(1, 6)]
    assert sorted(joins.unverified) == [f"src/S{n}.java" for n in range(1, 6)]
    assert joins.implementation["test_command"] == "mvn -pl s5 test", (
        "a scalar still takes the later value, and it still should: the merge rule for `test_command` "
        "was taken on 2026-08-22 and applies to merging *plans* "
        "(`nodes/dev_pool.py::merge_test_commands` composes a subshell-wrapped `&&` chain), where each "
        "command is a live claim. This is a reduction of a *log*, where two commands under one node id "
        "mean a resumed run replayed the phase — so the two rules differ on purpose"
    )


async def test_the_report_renders_all_five_writers(tmp_path: Path) -> None:
    """End to end through `build_run_report`, because the claim is about the document."""
    led = _ledger(tmp_path, implement_code=True)
    _req_gate(led, *(str(n) for n in range(1, 6)))
    _design_gate(led, _five_stories())
    for n in range(1, 6):
        _one_slice(led, n)

    await build_run_report(led).invoke_async(json.dumps({"build_ok": True}), led)

    status = (Path(led["run_dir"]) / "status.md").read_text()
    assert "Every requirement is cited by at least one task." in status
    for n in range(1, 6):
        assert (
            f"| {n} | T{n} — implement S{n} | S{n} | done |" in status
        ), f"T{n} is missing from the traceability matrix"
        assert (
            f"`src/S{n}.java`" in status
        ), f"S{n}'s file is missing from the Implementation section"
    assert "**Uncovered requirements:**" not in status


def test_a_resumed_run_replaying_the_gate_does_not_double_its_tasks(tmp_path: Path) -> None:
    """A resume replaying a phase doubles nothing.

    A resume replays a phase, so the same plan reaches the log twice. Accumulating **by task id** with
    the later event winning per id is what makes the fan-out case a union and the resume case a no-op:
    appending would double every row in the matrix on every resume.
    """
    led = _ledger(tmp_path, implement_code=True)
    _req_gate(led, "1")
    _design_gate(led, {"S1": ["1"]})
    for done in (False, True):
        _task_gate(
            led,
            [_task("T1", "implement S1", reqs=["1"], stories=["S1"], done=done)],
            implemented=True,
            implementation={"files_added": ["src/S1.java"]},
        )

    rows = traceability_matrix(led)
    assert [row["task_id"] for row in rows] == ["T1"], "one task, not two"
    assert rows[0]["status"] == "done", "and the later pass is the one that describes the run"


def test_a_replayed_implementation_claim_is_not_doubled_either(tmp_path: Path) -> None:
    """Union rather than concatenation, for the same reason: the same paths arrive again on a resume."""
    from autonomous_agent.nodes.terminal import _joins

    led = _ledger(tmp_path, implement_code=True)
    _req_gate(led, "1")
    for _ in range(3):
        _task_gate(
            led,
            [_task("T1", "t", reqs=["1"])],
            implementation={"files_added": ["a.java", "b.java"], "tests_added": ["T.java"]},
        )

    joins = _joins(led)
    assert joins.implementation["files_added"] == ["a.java", "b.java"]
    assert joins.implementation["tests_added"] == ["T.java"]


def test_the_two_gates_that_are_never_fanned_out_still_take_the_later_event(tmp_path: Path) -> None:
    """The asymmetry is deliberate. Neither `req_gate` nor `design_gate` is fanned out, so for them the
    last event wins — and accumulating there would union a resumed attempt's requirement set with an
    earlier one's."""
    from autonomous_agent.nodes.terminal import _joins

    led = _ledger(tmp_path)
    _req_gate(led, "1", "2", "3")
    _req_gate(led, "1", "2")
    _design_gate(led, {"S1": ["1"], "S2": ["2"], "S9": ["9"]})
    _design_gate(led, {"S1": ["1"], "S2": ["2"]})

    joins = _joins(led)
    assert joins.requirement_ids == ["1", "2"], "the later pass, not the union"
    assert sorted(joins.stories) == ["S1", "S2"]


def test_a_task_with_no_readable_id_is_kept_rather_than_deduplicated(tmp_path: Path) -> None:
    """It cannot be keyed, so it cannot be deduplicated — and dropping it would be the loss
    the accumulation exists to prevent. Inventing a key for it would merge two such tasks into one.
    """
    from autonomous_agent.nodes.terminal import _joins

    led = _ledger(tmp_path)
    _req_gate(led, "1")
    _task_gate(led, [{"title": "no id at all", "requirement_ids": ["1"]}, _task("T1", "keyed")])
    _task_gate(led, [{"id": "", "title": "empty id", "requirement_ids": ["1"]}])

    joins = _joins(led)
    assert [t.get("id") for t in joins.tasks] == [
        "T1",
        None,
        "",
    ], "the keyed one first, in first-seen order, then the two that could not be keyed"


def test_a_malformed_implementation_field_costs_a_sentence_and_not_the_document(
    tmp_path: Path,
) -> None:
    """`run_report` runs after all three gates have passed, so a malformed field must not lose the
    report: a list here does not raise."""
    from autonomous_agent.nodes.terminal import _joins

    led = _ledger(tmp_path, implement_code=True)
    _req_gate(led, "1")
    append_trace(
        led,
        {"node": "task_gate", "phase": "exit", "tasks": [_task("T1", "t")], "implementation": []},
    )
    append_trace(
        led,
        {
            "node": "task_gate",
            "phase": "exit",
            "tasks": [],
            "implementation": {"files_added": ["a.java"]},
            "unverified": "not a dict",
        },
    )

    joins = _joins(led)
    assert joins.implementation == {"files_added": ["a.java"]}
    assert joins.unverified == {}


#
# --- The guidance provenance table. ---
#


async def test_the_guidance_row_of_a_labelled_role_is_not_lost(tmp_path: Path) -> None:
    """`ROLE_GUIDANCE` is keyed on the bare role, so a record written under `developer[S1]` must still
    find its row: a table saying `**not recorded**` would be a run that searched Lorekeeper reporting
    that it had not."""
    led = _ledger(tmp_path)
    _req_gate(led, "R1")
    _task_gate(led, [_task("T1", "t")])
    _guidance(led, "business")
    _guidance(led, "architect_design")
    append_trace(
        led,
        {
            "node": "guidance",
            "phase": "exit",
            "role": "developer[S1]",
            "artifact": "tasks.md",
            "queries": ["q"],
            "sources": ["wiki@main::Task Conventions"],
            "fallback_used": False,
            "fallback_file": None,
            "summary": "s",
            "findings": [],
        },
    )

    await build_run_report(led).invoke_async("{}", led)

    status = (Path(led["run_dir"]) / "status.md").read_text()
    assert "| developer | `tasks.md` | Lorekeeper | wiki@main::Task Conventions | — |" in status
    # The negative is about the guidance *table*: the blast-radius section that follows it says
    # `**not recorded**` for the developer here, correctly, because this run wrote no such event.
    guidance = status[status.index("## Guidance") : status.index(BLAST_RADIUS_HEADING)]
    assert "| developer | `tasks.md` | **not recorded** |" not in guidance


def test_five_guidance_records_for_one_role_render_one_row_carrying_all_of_them(
    tmp_path: Path,
) -> None:
    """Five records must not render one row citing only `S5`'s source, leaving
    four writers' Lorekeeper searches unattributable. The table stays **one row per authoring
    role** — `ROLE_GUIDANCE` is joined positionally against `SPEC_ARTIFACTS`, so five rows would each
    claim to be `tasks.md` — and the sources are unioned instead."""
    from autonomous_agent.nodes.terminal import _guidance_section

    led = _ledger(tmp_path)
    for n in range(1, 6):
        append_trace(
            led,
            {
                "node": "guidance",
                "phase": "exit",
                "role": f"developer[S{n}]",
                "artifact": "tasks.md",
                "queries": [f"q{n}"],
                "sources": [f"lorekeeper::S{n}-guidelines"],
                "fallback_used": False,
                "fallback_file": None,
                "summary": "s",
                "findings": [],
            },
        )

    rows = [line for line in _guidance_section(led).splitlines() if line.startswith("| developer")]
    assert len(rows) == 1, rows
    for n in range(1, 6):
        assert f"lorekeeper::S{n}-guidelines" in rows[0]
    assert "(5 records)" in rows[0], "and a reader can tell one grounded record from five"


def test_one_record_renders_exactly_what_it_always_did(tmp_path: Path) -> None:
    """With one record per role the rendering is the plain single-record row."""
    from autonomous_agent.nodes.terminal import _guidance_section

    led = _ledger(tmp_path)
    _guidance(led, "business", sources=["wiki@main::Product Standards"])
    _guidance(
        led,
        "architect_design",
        fallback_used=True,
        fallback_file=ROLE_GUIDANCE["architect_design"].steering_file,
        sources=[],
        findings=["fallback_used is true but no file was named"],
    )

    section = _guidance_section(led)
    assert "| business | `requirements.md` | Lorekeeper | wiki@main::Product Standards | — |" in (
        section
    )
    assert (
        "| architect_design | `design.md` | steering file "
        f"`{ROLE_GUIDANCE['architect_design'].steering_file}` | — | "
        "fallback_used is true but no file was named |"
    ) in section
    assert "| developer | `tasks.md` | **not recorded** | — | — |" in section
    assert "records)" not in section, "the count appears only when there is more than one record"


def test_a_role_whose_instances_disagree_about_the_fallback_says_so(tmp_path: Path) -> None:
    """Neither half of a mixed answer may be presented as the whole of it: a role two of whose five
    instances fell back was **grounded** for three of them, and picking either verdict misattributes
    the work that lost. The counts are in the string so a reader can see how lopsided it was."""
    from autonomous_agent.nodes.terminal import _guidance_section

    led = _ledger(tmp_path)
    for n in range(1, 6):
        fell_back = n <= 2
        append_trace(
            led,
            {
                "node": "guidance",
                "phase": "exit",
                "role": f"developer[S{n}]",
                "artifact": "tasks.md",
                "queries": ["q"],
                "sources": [] if fell_back else [f"lorekeeper::S{n}"],
                "fallback_used": fell_back,
                "fallback_file": ROLE_GUIDANCE["developer"].steering_file if fell_back else None,
                "summary": "s",
                "findings": [],
            },
        )

    row = next(
        line for line in _guidance_section(led).splitlines() if line.startswith("| developer")
    )
    assert "mixed — 2 of 5 fell back to the steering file" in row
    assert "Lorekeeper" not in row, "and neither verdict is presented as the whole answer"


def test_duplicate_sources_across_instances_are_not_listed_five_times(tmp_path: Path) -> None:
    """N instances of one role search for the same conventions and cite the same page. A row listing
    one source five times reads as five findings."""
    from autonomous_agent.nodes.terminal import _guidance_section

    led = _ledger(tmp_path)
    for n in range(1, 6):
        _guidance(
            led,
            "developer",
            sources=["wiki@main::Standards", f"lorekeeper::S{n}"],
            findings=["no source was named for the guidance followed"],
        )

    row = next(
        line for line in _guidance_section(led).splitlines() if line.startswith("| developer")
    )
    assert row.count("wiki@main::Standards") == 1
    assert row.count("no source was named") == 1
    assert all(f"lorekeeper::S{n}" in row for n in range(1, 6))


def test_the_exit_phase_consumer_of_the_shared_log_never_reads_the_role(tmp_path: Path) -> None:
    """The first of `trace.jsonl`'s three consumers, asserted rather than assumed.

    The standing rule for a new event kind is stated in terms of `node` and `phase`; a *labelled role*
    is a new value of a field, and the property that makes it safe is that `_joins` and the matrix
    never look at `role` at all. Driven by rewriting every role in a whole run's log and requiring the
    matrix to be identical.
    """
    from autonomous_agent.nodes.terminal import _joins

    plain = _ledger(tmp_path / "plain", implement_code=True)
    labelled = _ledger(tmp_path / "labelled", implement_code=True)
    for led in (plain, labelled):
        _req_gate(led, "1")
        _design_gate(led, {"S1": ["1"]})
    _task_gate(plain, [_task("T1", "t", reqs=["1"], stories=["S1"], done=True)], implemented=True)
    _task_gate(
        labelled, [_task("T1", "t", reqs=["1"], stories=["S1"], done=True)], implemented=True
    )
    append_trace(labelled, {"node": "tool", "phase": "result", "role": "developer[S1]", "ok": True})
    append_trace(labelled, {"node": "model", "phase": "call", "role": "developer[S1]"})

    assert _joins(plain).tasks == _joins(labelled).tasks
    assert traceability_matrix(plain) == traceability_matrix(labelled)
    assert uncovered_requirements(plain) == uncovered_requirements(labelled)


def test_a_resumed_run_that_replayed_a_gate_shows_both_of_its_guidance_records(
    tmp_path: Path,
) -> None:
    """Two records for one role are both rendered, deliberately.

    A resume can replay a gate, so `record_guidance` can write a second record for the same role. Both
    searches happened, this section is the *provenance* record, and discarding the earlier one without
    saying so would be a silent loss. Unlike `_joins` there is no id to key on — the role **is** the key —
    so union is the only non-discarding option available.
    """
    from autonomous_agent.nodes.terminal import _guidance_section

    led = _ledger(tmp_path)
    _guidance(led, "business", sources=["wiki@main::First Pass"])
    _guidance(led, "business", sources=["wiki@main::Second Pass"])

    row = next(
        line for line in _guidance_section(led).splitlines() if line.startswith("| business")
    )
    assert "wiki@main::First Pass, wiki@main::Second Pass" in row
    assert "(2 records)" in row


def test_a_fallback_that_named_no_file_still_renders_unnamed(tmp_path: Path) -> None:
    """A fallback with no `fallback_file` is a provenance *finding*, and
    `guidance_findings` is what reports it as one — this column only has to say what it read."""
    from autonomous_agent.nodes.terminal import _guidance_section

    led = _ledger(tmp_path)
    _guidance(led, "developer", fallback_used=True, fallback_file=None, sources=[])

    row = next(
        line for line in _guidance_section(led).splitlines() if line.startswith("| developer")
    )
    assert row == "| developer | `tasks.md` | steering file `(unnamed)` | — | — |"


def test_two_instances_naming_different_steering_files_list_both(tmp_path: Path) -> None:
    """Folded into one string rather than resolved: it is a provenance finding either way, and picking
    one would hide that the two disagreed."""
    from autonomous_agent.nodes.terminal import _guidance_section

    led = _ledger(tmp_path)
    _guidance(led, "developer", fallback_used=True, fallback_file="a.md", sources=[])
    _guidance(led, "developer", fallback_used=True, fallback_file="b.md", sources=[])

    row = next(
        line for line in _guidance_section(led).splitlines() if line.startswith("| developer")
    )
    assert "steering file `a.md`, `b.md` (2 records)" in row


#
# --- A malformed `tasks` entry excludes itself and says so. ---
#
# A non-dict entry in a `task_gate` event's `tasks` (a hand-edited, truncated or corrupted log; the gate
# itself records a Pydantic-validated `TaskPlan`) must not reach `_Joins.tasks`: `_discharged` calls
# `.get` on every entry, so `traceability_matrix`, `uncovered_requirements` and
# `requirement_fulfilment` would raise, and `report()` calls the first two unguarded — a run that passed
# all three gates would end through `cli._drive_or_halt`'s `pipeline_error` path with a `HALT.md`
# instead of the report it had earned.
#
# The exclusion is at the **producer**: `read_trace` is where untrusted JSON crosses into the module and
# it crosses once, so excluding the value in `_joins` makes `_Joins.tasks`' declared type true and every
# consumer correct without knowing this happened.
#

#: A malformed `tasks` value, kept as a constant because four tests below drive it and a
#: fifth quotes its rendering. A bare string is the realistic corruption: a list of task **ids** where a
#: list of task **objects** belongs.
BARE_STRING_TASK = "oops-a-bare-string"


def test_a_non_dict_task_entry_costs_no_part_of_the_report(tmp_path: Path) -> None:
    """The four functions that read the joins all return on a malformed entry, and the node writes
    `status.md` rather than leaving the run to halt."""
    from autonomous_agent.nodes.terminal import (
        annotate_requirements_document,
        requirement_fulfilment,
    )

    led = _ledger(tmp_path)
    _req_gate(led, "R1")
    _task_gate(led, [BARE_STRING_TASK])  # type: ignore[list-item]
    write_artifact(led, "requirements.md", "### Requirement R1: Do the thing\n")

    assert traceability_matrix(led) == [], "no row, rather than a raise on a row"
    assert uncovered_requirements(led) == ["R1"]
    assert [f.status for f in requirement_fulfilment(led)] == ["not covered"]
    assert annotate_requirements_document(led) == ["R1"], (
        "and the annotation is not silently lost: this returned `[]` before, because the never-raise "
        "guarantee around it swallowed the AttributeError and cost the deliverable its markers"
    )


async def test_a_non_dict_task_entry_no_longer_turns_a_completed_run_into_a_halt(
    tmp_path: Path,
) -> None:
    """The outcome, asserted through the node rather than the joins.

    `report()` calls `traceability_matrix` and `uncovered_requirements` at its own top level with
    nothing around them, so a malformed entry reaching them would take out the terminal node — `status.md` never written,
    the run ending through `cli._drive_or_halt`'s `pipeline_error` path.
    """
    led = _ledger(tmp_path)
    _req_gate(led, "R1")
    _task_gate(led, [_task("T1", "the readable one", reqs=["R1"]), BARE_STRING_TASK])  # type: ignore[list-item]

    await build_run_report(led).invoke_async("{}", led)

    status = (Path(led["run_dir"]) / "status.md").read_text(encoding="utf-8")
    assert status.startswith("# Run status"), "the document landed"
    assert (
        "| R1 | T1 — the readable one | — | planned |" in status
    ), "and the well-formed task beside it still renders: the entry is excluded, not the event"
    assert halt_reason_written(led) is None, "no halt, which is the whole point"


async def test_the_excluded_value_is_named_in_the_report_and_counted_in_the_trace(
    tmp_path: Path,
) -> None:
    """Excluded is not dropped. Dropping it quietly would trade a crash for a task missing from the
    traceability matrix with nothing saying so, which is the silent loss `_joins`' accumulation exists
    to prevent — so the report names the value, and `run_report`'s exit event carries the count.

    A new **key** on an existing event rather than a new kind, per `trace.jsonl`'s standing rule, and
    omitted rather than sent as `0` so its presence alone means something was excluded.
    """
    led = _ledger(tmp_path)
    _req_gate(led, "R1")
    _task_gate(led, [BARE_STRING_TASK])  # type: ignore[list-item]

    await build_run_report(led).invoke_async("{}", led)

    status = (Path(led["run_dir"]) / "status.md").read_text(encoding="utf-8")
    assert "**Excluded from this join:**" in status
    assert f"`str: '{BARE_STRING_TASK}'`" in status, (
        "the type leads because it is the actionable half — `str` says a list of ids was written where "
        "a list of objects belongs — and a bare count could not have said it"
    )
    assert "hand-edited, truncated or corrupted" in status, "and what it means for the reader"
    exit_events = [e for e in read_trace(led) if e.get("node") == "run_report"]
    assert exit_events == [
        {"node": "run_report", "phase": "exit", "rows": 0, "malformed_tasks": 1}
    ], exit_events


def test_the_guard_is_at_the_producer_so_no_consumer_has_to_know_about_it(tmp_path: Path) -> None:
    """The reason the check is in `_joins` and not in `_discharged`.

    `read_trace` is where untrusted JSON crosses into the module and it crosses exactly once, so
    excluding the value there makes `_Joins.tasks`' declared type **true** — which is what makes
    every consumer correct without any of them checking. A check in `_discharged` would have to be
    repeated per call site, and an enforcement one obvious route bypasses is an instrument defect.
    """
    from autonomous_agent.nodes.terminal import _discharged, _joins

    led = _ledger(tmp_path)
    _req_gate(led, "R1", "R2")
    _design_gate(led, {"S1": ["R2"]})
    _task_gate(
        led,
        [BARE_STRING_TASK, _task("T1", "keyed", reqs=["R1"]), None, 7],  # type: ignore[list-item]
    )
    _task_gate(led, [{"title": "no id", "requirement_ids": ["R2"], "story_ids": ["S1"]}])

    joins = _joins(led)
    assert all(
        isinstance(task, dict) for task in joins.tasks
    ), "the field's declared type is now true of its contents, which is the enforcement"
    # The consumer, called directly on every surviving entry: it holds no check of its own, so
    # nothing about it can be bypassed.
    assert {rid for task in joins.tasks for rid in _discharged(task, joins)} == {"R1", "R2"}
    assert len(joins.malformed_tasks) == 3, joins.malformed_tasks


def test_a_dict_task_with_no_readable_id_is_not_malformed(tmp_path: Path) -> None:
    """The boundary of the change, and it is deliberately narrow: only a **non-dict** is excluded.

    A dict with no usable `id` is a task this report can render — it goes to `unkeyed` and keeps its
    row, exactly as `test_a_task_with_no_readable_id_is_kept_rather_than_deduplicated` requires.
    Excluding it would be a loss, not a fix.
    """
    from autonomous_agent.nodes.terminal import _joins

    led = _ledger(tmp_path)
    _req_gate(led, "1")
    _task_gate(led, [{"title": "no id at all", "requirement_ids": ["1"]}, _task("T1", "keyed")])
    _task_gate(led, [{"id": "", "title": "empty id", "requirement_ids": ["1"]}])

    joins = _joins(led)
    assert [t.get("id") for t in joins.tasks] == ["T1", None, ""]
    assert joins.malformed_tasks == [], "an unkeyable task is not a malformed one"


@pytest.mark.parametrize(
    ("tasks", "rendering"),
    [
        (5, "the whole tasks field, which was int: 5"),
        ("T1", "the whole tasks field, which was str: 'T1'"),
        ({"T1": {"id": "T1"}}, "the whole tasks field, which was dict: {'T1': {'id': 'T1'}}"),
    ],
)
def test_a_tasks_field_that_is_not_a_list_is_one_named_exclusion(
    tmp_path: Path, tasks: object, rendering: str
) -> None:
    """The whole field is checked as well as its entries, the same shape `implementation` and
    `unverified` are checked with two lines below — and for a sharper version of the same reason.

    Without the check `"tasks": 5` would make **`_joins` itself** raise
    `TypeError: 'int' object is not iterable`, so `report` would die at its first join with nothing
    downstream even reached; `"tasks": "T1"` would iterate the **characters** and reduce to `['T', '1']`,
    two fabricated tasks that no writer ever wrote; and a dict would reduce to its keys. One named exclusion
    is the honest reading of all three, and no rendering carries a backtick of its own because
    `_malformed_tasks_note` wraps each in a code span.
    """
    from autonomous_agent.nodes.terminal import _joins

    led = _ledger(tmp_path)
    _req_gate(led, "R1")
    append_trace(led, {"node": "task_gate", "phase": "exit", "tasks": tasks})

    joins = _joins(led)
    assert joins.tasks == [], "no fabricated task, and no raise"
    assert joins.malformed_tasks == [rendering]
    assert "`" not in rendering, "a nested backtick would close the code span early"


def test_the_renderings_are_sampled_and_bounded_with_the_shared_truncation_marker(
    tmp_path: Path,
) -> None:
    """The count is exact; the renderings are a sample and each is bounded.

    A corrupted log can hold arbitrarily many values and one of them can be a whole source file, and
    this lands in `status.md`, which is a deliverable a human reads — a page of junk would bury the
    table it is a footnote to. The marker comes from `activity.truncate` rather than a second slice
    here, for the reason that function is public: this log is read with `grep`, and two spellings of
    "truncated here" would be two things a reader has to know about.
    """
    from autonomous_agent.activity import truncate
    from autonomous_agent.nodes.terminal import (
        _MALFORMED_TASK_CHARS,
        _MALFORMED_TASKS_NAMED,
        _joins,
        _malformed_tasks_note,
    )

    led = _ledger(tmp_path)
    _req_gate(led, "R1")
    _task_gate(led, ["a", None, 7, [1], True, "f", "g"])  # type: ignore[list-item]
    _task_gate(led, ["x" * 400])  # type: ignore[list-item]

    joins = _joins(led)
    assert len(joins.malformed_tasks) == 8, "every one of them is counted"
    note = _malformed_tasks_note(joins.malformed_tasks)
    assert "carried 8 values this report could not read as a task" in note
    assert f"and {8 - _MALFORMED_TASKS_NAMED} more" in note, "the sample says what it left out"
    assert note.count("`str: 'a'`") == 1
    assert "`bool: True`" in note and "`NoneType: None`" in note
    assert joins.malformed_tasks[-1] == f"str: {truncate(repr('x' * 400), _MALFORMED_TASK_CHARS)}"
    assert "…(+242 more chars)" in joins.malformed_tasks[-1], "the shared marker, not a second one"


async def test_a_well_formed_trace_renders_byte_identically(tmp_path: Path) -> None:
    """A trace with nothing malformed in it renders exactly as without the check.

    The note is `""` (so the Traceability section carries not even a blank line more), the exit event
    carries no `malformed_tasks` key, and `_Joins.tasks` holds every task: the only
    behaviour that differs is gated on a non-empty `malformed_tasks`.
    """
    from autonomous_agent.nodes.terminal import _joins, _malformed_tasks_note

    led = _ledger(tmp_path)
    _req_gate(led, "R1")
    _design_gate(led, {"S1": ["R1"]})
    _task_gate(led, [_task("T1", "Add endpoint", reqs=["R1"], stories=["S1"])])

    await build_run_report(led).invoke_async("{}", led)

    assert _malformed_tasks_note([]) == "", "not even whitespace between the table and the coverage"
    assert _joins(led).malformed_tasks == []
    status = (Path(led["run_dir"]) / "status.md").read_text(encoding="utf-8")
    assert "Excluded from this join" not in status
    assert (
        "| R1 | T1 — Add endpoint | S1 | planned |\n\nEvery requirement is cited by at least one task."
    ) in status, "the table and the coverage line are still adjacent, byte for byte"
    assert [e for e in read_trace(led) if e.get("node") == "run_report"] == [
        {"node": "run_report", "phase": "exit", "rows": 1}
    ], "no key, rather than `malformed_tasks: 0`"


@sweep("traces")
def test_no_real_trace_on_disk_carries_a_malformed_task(tmp_path: Path) -> None:
    """Every real `trace.jsonl` in this checkout, joined three ways.

    Every one of them reduces to `malformed_tasks == []`, the condition under which the exclusion is a
    no-op (see the test above), so that is asserted rather than a snapshot of expected matrices.

    The read goes through `tests.harness.recorded_runs.sweep_traces()`, the only test
    code allowed to touch the corpus, so this test holds no runs path and no skip of its own — the sweep
    skips by itself, only for a checkout with no run directory at all. A `ledger.json` that fails to
    parse is a record with `error` set and is asserted absent rather than dropped.

    The corpus grows with every paid trial and shrinks when run directories are archived, so what is
    asserted about the count is non-vacuity, at least one trace to join. The count is a figure
    `measure("traces", …)` prints as a `note:` line and the terminal summary lists, re-derived
    from disk each run.
    """
    from autonomous_agent.nodes.terminal import _joins, requirement_fulfilment

    traces = sweep_traces()
    note = measure("traces", traces=len(traces))
    assert traces, note

    for record in traces:
        assert record.error == "", f"{record.path}: {record.error}"
        run_dir = record.path.parent
        # `implement_code` read from the run's own ledger where there is one, so the `done` tick and the
        # fulfilment verdicts exercised here are the ones that run really produced; `None` — no ledger —
        # is a plan-only join.
        led: RunLedger = {
            "run_dir": str(run_dir),
            "run_id": record.aa_run_id,
            "implement_code": bool(record.ledger_implement_code),
        }

        assert _joins(led).malformed_tasks == [], f"{run_dir} holds a malformed `tasks` value"
        # Called for their own sake as well: each of the three must return on every trace, so
        # a corpus that grew a malformed value would fail here even if the assertion above were removed.
        traceability_matrix(led)
        uncovered_requirements(led)
        requirement_fulfilment(led)
