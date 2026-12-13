"""End-to-end test of the handover delivery contract.

Two tests, seven numbered assertion groups (1-6 in the first, 7 in the second, which reads
documents only and needs no recorded run):

1. `delivery_schedule` layers a diamond into three waves with `order == flatten(waves)`, places an
   unknown-dependency story and a cycle's members in a last level with two findings, and never raises
   on a design-shaped object with garbage `depends_on`; `delivery_account` over a two-of-four plan reads
   the verdicts, `prefix` and `stopped_at` as constructed;
2. `TaskPlan` refuses an implementing plan whose `unfinished` disagrees with its ticks in both
   directions and names both differences, refuses a plan-only plan with an entry, accepts the complete
   recorded plan (pinned) with both lists empty and refuses the one recorded partial plan (pinned) with
   an empty `unfinished` — accepting it once the sweep helper's entries are supplied — and
   `merge_task_plans` carries the children's lists;
3. both Developer run sections carry the delivery text;
4. a driven `design_gate` then `task_gate` over one ledger with a partial plan writes `ledger["delivery"]`
   and `ledger["delivery_account"]`, emits the two `phase == "delivery"` events, and the accept payload
   names `delivery.md`; an `unfinished` entry naming an undeclared story is refused
   `TASKS_REJECTED` with the id in the detail while a deviation never refuses;
5. `status.md` rendered from that ledger carries the `**Delivery:**` headline in the *stopped in order*
   form, the `## Delivery` row for every story and the deviations table, and the green-build note's
   sentence; `requirements.md` carries `partly implemented`;
6. `Trial.complete` derived from the two pinned runs, `None` for an agent arm, the journal round-trip,
   and the report's `complete` cell and Conclusion clause in both wordings;
7. the documentation sites carry the delivery wording.

Groups 4 and 5 drive the real gates and the real report node over one ledger, in the order a run
would, so the criterion is met by the pipeline rather than by a hand-written trace. Recorded runs are
read only through `tests/harness/recorded_runs.pinned_run` (exact assertions are allowed on a pinned
run; a missing one skips).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from autonomous_agent.config import Settings
from autonomous_agent.contracts import Deviation, Implementation, Task, TaskPlan, Unfinished
from autonomous_agent.harness.abx_harness import Trial, delivery_completion
from autonomous_agent.harness.arm_run import complete_cell, completion_clause
from autonomous_agent.ledger import append_trace, new_run, read_trace, write_artifact
from autonomous_agent.nodes.base import payload_of
from autonomous_agent.nodes.delivery import (
    BUILT,
    DELIVERY_ACCOUNT_KEY,
    DELIVERY_KEY,
    NOT_BUILT,
    PARTIAL,
    SCOPE_EVERY_STORY,
    DeliverySchedule,
    delivery_account,
    delivery_schedule,
)
from autonomous_agent.nodes.design_gate import DESIGN_KEY, build_design_gate
from autonomous_agent.nodes.dev_pool import merge_task_plans
from autonomous_agent.nodes.req_gate import REQUIREMENTS_KEY
from autonomous_agent.nodes.task_gate import build_task_gate
from autonomous_agent.nodes.terminal import (
    DELIVERY_HEADING,
    HALT_REASON_KEY,
    TASKS_REJECTED,
    build_run_report,
)
from autonomous_agent.roles.factory import _developer_run_section
from tests.harness.recorded_runs import pinned_run
from tests.harness.report_support import _arm_x, _report, _usable
from tests.unit.test_design_gate import design, story
from tests.unit.test_dev_pool import _recorded_before_unfinished
from tests.unit.test_task_gate import BLAST_RADIUS, GUIDANCE

ROOT = Path(__file__).resolve().parents[2]

#: The two recorded runs the criterion names, frozen by id (a pinned read skips when absent).
PARTIAL_RUN = "smoketest-multi-company-v1-20092026T1303"
COMPLETE_RUN = "smoketest-rewards-programme-v2-19092026T1736"

#: The dated specification of the contract.
SPECIFICATION = (
    ROOT
    / ".sdd"
    / "archive"
    / "superpowers"
    / "specs"
    / "2026-09-20-architect-developer-handover-delivery-contract-design.md"
)


def _task(tid: str, stories: list[str], reqs: list[str], *, done: bool = False) -> Task:
    return Task(
        id=tid, title=f"do {tid}", requirement_ids=reqs, story_ids=stories, steps=["s"], done=done
    )


def _plan(
    *tasks: Task,
    unfinished: list[Unfinished] | None = None,
    deviations: list[Deviation] | None = None,
    implementation: Implementation | None = None,
    markdown: str = "# Tasks\n\n- [ ] 1\n",
) -> TaskPlan:
    return TaskPlan(
        markdown=markdown,
        tasks=list(tasks),
        guidance=GUIDANCE,
        blast_radius=BLAST_RADIUS,
        implementation=implementation,
        unfinished=unfinished or [],
        deviations=deviations or [],
    )


def _implementation(**overrides: Any) -> Implementation:
    fields: dict[str, Any] = {
        "requirement_ids": ["R-1"],
        "files_added": ["src/a.py"],
        "tests_added": ["tests/test_a.py"],
        "test_command": "pytest -q",
    }
    fields.update(overrides)
    return Implementation.model_validate(fields)


def _settings(tmp_path: Path) -> Settings:
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_AUTHORITY_MODEL": "a",
            "AA_IMPLEMENTER_MODEL": "i",
            "AA_IMPLEMENT_CODE": "1",
        }
    )


def _delivery_events(led: Any, node: str) -> list[dict[str, Any]]:
    return [e for e in read_trace(led) if e.get("node") == node and e.get("phase") == "delivery"]


def _recorded_plan(run_id: str) -> dict[str, Any]:
    run = pinned_run(run_id)
    aa_runs = run.aa_runs()
    assert len(aa_runs) == 1, f"{run_id}: expected one arm-X run under aa-runs/, found {aa_runs}"
    return dict(json.loads((aa_runs[0] / "tasks.json").read_text(encoding="utf-8")))


async def test_exit_criteria_delivery_contract(tmp_path: Path) -> None:
    # --- 1. The pure module: schedule and account --------------------------------------------------
    diamond = delivery_schedule(
        design(
            story("S-1"),
            story("S-2", ["S-1"]),
            story("S-3", ["S-1"]),
            story("S-4", ["S-2", "S-3"]),
        )
    )
    assert diamond.waves == [["S-1"], ["S-2", "S-3"], ["S-4"]], "criterion 1: three waves"
    assert diamond.order == [s for w in diamond.waves for s in w], "criterion 1: order is flat"
    assert diamond.scope == SCOPE_EVERY_STORY and diamond.findings == []
    pathological = delivery_schedule(
        design(
            story("S-1"),
            story("S-2", ["S-99"]),
            story("S-3", ["S-4"]),
            story("S-4", ["S-3"]),
            story("S-5", ["S-1"]),
        )
    )
    assert pathological.waves[-1] == [
        "S-2",
        "S-3",
        "S-4",
    ], "criterion 1: unplaceable last, in order"
    assert pathological.order == ["S-1", "S-5", "S-2", "S-3", "S-4"]
    assert pathological.findings == [
        "S-2 depends on S-99, which the design does not declare",
        "S-3, S-4 form a cycle",
    ], "criterion 1: one finding per pathology, never a raise"
    garbage = SimpleNamespace(stories=[SimpleNamespace(id="S-1", depends_on=[None, 7, "S-1"]), 3])
    assert delivery_schedule(garbage).order == [
        "S-1"
    ], "criterion 1: garbage is findings, not raises"

    two_of_four = _plan(
        _task("1", ["S-1"], ["R-1"], done=True),
        _task("2", ["S-1"], ["R-1"], done=True),
        _task("3", ["S-2"], ["R-2"], done=True),
        _task("4", ["S-2"], ["R-2"]),
        _task("5", ["S-3"], ["R-3"]),
        unfinished=[
            Unfinished(story_id="S-2", reason="budget"),
            Unfinished(story_id="S-3", reason="budget"),
        ],
        implementation=_implementation(),
    )
    account = delivery_account(two_of_four, DeliverySchedule(order=["S-1", "S-2", "S-3", "S-4"]))
    assert [v.verdict for v in account.stories] == [BUILT, PARTIAL, NOT_BUILT, NOT_BUILT]
    assert (account.built, account.partial, account.not_built) == (1, 1, 2), "criterion 1: counts"
    assert (account.tasks_done, account.tasks_total) == (3, 5)
    assert account.prefix is True and account.stopped_at == "S-2", "criterion 1: an in-order stop"
    assert account.stories[1].reason == "budget" and account.stories[0].reason == ""
    out_of_order = delivery_account(two_of_four, DeliverySchedule(order=["S-3", "S-1", "S-2"]))
    assert out_of_order.prefix is False and out_of_order.stopped_at == "S-3"
    assert account.complete is False

    # --- 2. The contract: the validator both ways, the recorded plans, the merge --------------------
    with pytest.raises(ValidationError) as both_ways:
        _plan(
            _task("1", ["S-1"], ["R-1"], done=True),
            _task("2", ["S-2"], ["R-2"]),
            unfinished=[Unfinished(story_id="S-1", reason="surplus: every task is done")],
            implementation=_implementation(),
        )
    message = str(both_ways.value)
    assert (
        "stories with an undone task and no entry: S-2" in message
        and "entries for stories with no undone task: S-1" in message
    ), "criterion 2: the error names both differences at once"
    with pytest.raises(ValidationError, match="plan-only run builds nothing"):
        _plan(
            _task("1", ["S-1"], ["R-1"]),
            unfinished=[Unfinished(story_id="S-1", reason="nothing was attempted")],
        )
    complete_recorded = TaskPlan.model_validate(_recorded_plan(COMPLETE_RUN))
    assert (
        complete_recorded.unfinished == [] and complete_recorded.deviations == []
    ), "criterion 2: the complete recorded plan validates on the defaults"
    partial_recorded = _recorded_plan(PARTIAL_RUN)
    with pytest.raises(ValidationError, match="stories with an undone task and no entry"):
        TaskPlan.model_validate(partial_recorded)
    supplied = TaskPlan.model_validate(_recorded_before_unfinished(partial_recorded))
    assert (
        len(supplied.unfinished) == 16 and sum(t.done for t in supplied.tasks) == 24
    ), "criterion 2: the sweep helper's entries make the 20/09 plan validate, 16 stories undone"
    left = _plan(
        _task("1", ["S-1"], ["R-1"], done=True),
        _task("2", ["S-1"], ["R-1"]),
        unfinished=[Unfinished(story_id="S-1", reason="left: budget")],
        deviations=[Deviation(design_said="int", built="long", why="overflow")],
        implementation=_implementation(),
    )
    right = _plan(
        _task("1", ["S-2"], ["R-2"], done=True),
        _task("2", ["S-2"], ["R-2"]),
        unfinished=[Unfinished(story_id="S-2", reason="right: blocked")],
        implementation=_implementation(tests_added=["tests/test_b.py"], files_added=["src/b.py"]),
    )
    merged = merge_task_plans({"S-1": left, "S-2": right}, ["S-1", "S-2"]).plan
    assert [u.story_id for u in merged.unfinished] == ["S-1", "S-2"], "criterion 2: concatenated"
    assert [u.reason for u in merged.unfinished] == ["left: budget", "right: blocked"]
    assert [d.built for d in merged.deviations] == ["long"]

    # --- 3. The Developer's contract ---------------------------------------------------------------
    implementing_prompt = _developer_run_section(tmp_path / "w", True)
    for needle in (
        "**Delivery.**",
        "`delivery.order`",
        "stop only at a story boundary",
        "`unfinished`",
        "`deviations`",
        "never judged",
    ):
        assert needle in implementing_prompt, f"criterion 3: the implementing section says {needle}"
    plan_only_prompt = _developer_run_section(None, False)
    assert "`unfinished` must be empty" in plan_only_prompt, "criterion 3: the plan-only sentence"
    assert "**Delivery.**" not in plan_only_prompt

    # --- 4. The gates: schedule recorded, account recorded, the one refusal --------------------------
    settings = _settings(tmp_path)
    led = new_run(settings, "exit-criteria-delivery")
    led["requirement_ids"] = ["R-1", "R-2", "R-3"]
    led[REQUIREMENTS_KEY] = [
        {"id": rid, "statement": f"the system shall {rid}", "acceptance_criteria": [f"{rid}.1 so"]}
        for rid in led["requirement_ids"]
    ]
    append_trace(
        led,
        {
            "node": "req_gate",
            "phase": "exit",
            "status": "validated",
            "requirement_ids": ["R-1", "R-2", "R-3"],
        },
    )
    write_artifact(
        led,
        "requirements.md",
        "# Requirements\n\n### Requirement R-1: One\n\n### Requirement R-2: Two\n\n"
        "### Requirement R-3: Three\n",
    )
    subject = design(
        story("S-1", reqs=["R-1"]),
        story("S-2", ["S-1"], reqs=["R-2"]),
        story("S-3", ["S-2"], reqs=["R-3"]),
    )
    accepted = await build_design_gate(led).invoke_async(subject.model_dump_json(), led)
    # The accept payload is a hand-off note that names `delivery.md`; the contract is
    # `ledger["delivery"]` and that page.
    design_payload = payload_of(accepted.results["design_gate"])
    assert (
        "# Hand-off from design_gate" in design_payload
    ), "criterion 4: the accept payload is the note"
    assert "- `delivery.md` — " in design_payload
    assert led[DELIVERY_KEY] == {
        "scope": SCOPE_EVERY_STORY,
        "order": ["S-1", "S-2", "S-3"],
        "waves": [["S-1"], ["S-2"], ["S-3"]],
        "findings": [],
    }, "criterion 4: written once, on the ledger"
    assert DESIGN_KEY in led
    (design_event,) = _delivery_events(led, "design_gate")
    assert design_event == {
        "node": "design_gate",
        "phase": "delivery",
        "stories": 3,
        "waves": 3,
        "width": 1,
        "findings": 0,
    }

    workspace = Path(led["workspace"])
    for relative in ("src/a.py", "tests/test_a.py"):
        (workspace / relative).parent.mkdir(parents=True, exist_ok=True)
        (workspace / relative).write_text("x = 1\n", encoding="utf-8")
    partial = _plan(
        _task("1", ["S-1"], ["R-1"], done=True),
        _task("2", ["S-2"], ["R-2"], done=True),
        _task("3", ["S-2"], ["R-2"]),
        _task("4", ["S-3"], ["R-3"]),
        unfinished=[
            Unfinished(story_id="S-2", reason="budget ran out after task 2"),
            Unfinished(story_id="S-3", reason="not started: waits on S-2"),
        ],
        deviations=[
            Deviation(
                design_said="GET /reach returns {reach: int}",
                built="GET /reach returns {reach: int, companies: int}",
                why="the one existing consumer reads companies off the same response",
            )
        ],
        implementation=_implementation(requirement_ids=["R-1", "R-2"]),
        markdown="# Tasks\n\n- [x] 1\n- [x] 2\n- [ ] 3\n- [ ] 4\n",
    )
    result = await build_task_gate(led, settings).invoke_async(partial.model_dump_json(), led)
    plan_payload = json.loads(payload_of(result.results["task_gate"]))
    assert HALT_REASON_KEY not in plan_payload, "criterion 4: partiality never halts"
    account_dict = led[DELIVERY_ACCOUNT_KEY]
    assert [v["verdict"] for v in account_dict["stories"]] == [BUILT, PARTIAL, NOT_BUILT]
    assert (account_dict["built"], account_dict["partial"], account_dict["not_built"]) == (1, 1, 1)
    assert (account_dict["tasks_done"], account_dict["tasks_total"]) == (2, 4)
    assert account_dict["prefix"] is True and account_dict["stopped_at"] == "S-2"
    assert account_dict["deviations"] == 1 and account_dict["unattributed_tasks"] == []
    (task_event,) = _delivery_events(led, "task_gate")
    assert task_event == {
        "node": "task_gate",
        "phase": "delivery",
        "built": 1,
        "partial": 1,
        "not_built": 1,
        "tasks_done": 2,
        "tasks_total": 4,
        "prefix": True,
        "stopped_at": "S-2",
        "deviations": 1,
        "unattributed_tasks": 0,
    }, "criterion 4: one task_gate/delivery event"

    undeclared = partial.model_copy(
        update={
            "tasks": [
                _task("1", ["S-1"], ["R-1"], done=True),
                _task("2", ["S-2"], ["R-2"]),
                _task("3", ["S-3"], ["R-3"]),
                _task("4", ["S-9"], ["R-3"]),
            ],
            "unfinished": [
                Unfinished(story_id="S-2", reason="r"),
                Unfinished(story_id="S-3", reason="r"),
                Unfinished(story_id="S-9", reason="a story the design never declared"),
            ],
        }
    )
    refusing_led = new_run(settings, "exit-criteria-delivery-refusal")
    refusing_led["requirement_ids"] = ["R-1", "R-2", "R-3"]
    refusing_led["story_ids"] = ["S-1", "S-2", "S-3"]
    refusing_led[DELIVERY_KEY] = led[DELIVERY_KEY]
    refused = await build_task_gate(refusing_led, settings).invoke_async(
        undeclared.model_dump_json(), refusing_led
    )
    refusal = json.loads(payload_of(refused.results["task_gate"]))
    assert refusal[HALT_REASON_KEY] == TASKS_REJECTED, "criterion 4: an undeclared story refuses"
    assert "S-9" in refusal["detail"], "criterion 4: the detail names the id"
    assert DELIVERY_ACCOUNT_KEY not in refusing_led, "criterion 4: a refused plan is not accounted"
    # The accepted plan above carried a deviation and was accepted: deviations never refuse.
    assert plan_payload["implemented"] is True

    # --- 5. status.md and requirements.md ------------------------------------------------------------
    await build_run_report(led).invoke_async(
        json.dumps(
            {
                "build_ok": True,
                "compiled": True,
                "workspace_present": True,
                "tests_passed": 3,
                "tests_failed": 0,
            }
        ),
        led,
    )
    status = (Path(led["run_dir"]) / "status.md").read_text(encoding="utf-8")
    assert (
        "**Delivery:** 1 of 3 stories built · 2 of 4 tasks done · stopped in order at S-2 · "
        "2 unfinished with reasons · 1 deviation" in status
    ), "criterion 5: the headline in the stopped-in-order form"
    assert (
        status.index("**Build:** ok") < status.index("**Delivery:**") < status.index("## Documents")
    )
    assert DELIVERY_HEADING in status
    assert (
        status.index("## Traceability")
        < status.index(DELIVERY_HEADING)
        < status.index("## Implementation")
    ), "criterion 5: the section follows Traceability and precedes Implementation"
    section = status[status.index(DELIVERY_HEADING) : status.index("## Implementation")]
    assert "| S-1 | built | 1 / 1 |" in section
    assert "| S-2 | partial | 1 / 2 | budget ran out after task 2 |" in section
    assert "| S-3 | not built | 0 / 1 | not started: waits on S-2 |" in section
    assert "### Deviations" in section and "| Design said | Built | Why |" in section
    assert "GET /reach returns {reach: int, companies: int}" in section
    assert "self-report of scope" in section, "criterion 5: the section states the limitation"
    assert (
        "The delivery line beside it is the Developer's self-report of scope, as the ticks are of "
        "fulfilment; nothing verified either." in status
    ), "criterion 5: the green-build note's new sentence"
    requirements = (Path(led["run_dir"]) / "requirements.md").read_text(encoding="utf-8")
    assert (
        "### Requirement R-2: Two — **Fulfilment:** partly implemented (1 of 2 tasks reported done)"
        in requirements
    ), "criterion 5: the split requirement reads partly implemented"
    assert "### Requirement R-1: One — **Fulfilment:** reported done (1 of 1 task)" in requirements
    assert (
        "### Requirement R-3: Three — **Fulfilment:** planned, not implemented (1 task)"
        in requirements
    )

    # --- 6. The harness: the flag from the pinned runs, the journal, the report ---------------------
    partial_completion = delivery_completion({}, pinned_run(PARTIAL_RUN).aa_runs()[0])
    assert partial_completion.complete is False, "criterion 6: the 20/09 run reads False"
    assert (
        partial_completion.stories_built,
        partial_completion.stories_partial,
        partial_completion.stories_not_built,
        partial_completion.tasks_done,
        partial_completion.tasks_total,
    ) == (2, 0, 16, 24, 117)
    assert delivery_completion({}, pinned_run(COMPLETE_RUN).aa_runs()[0]).complete is True
    from_account = delivery_completion({DELIVERY_ACCOUNT_KEY: account_dict}, None)
    assert from_account.complete is False and from_account.source == "ledger"
    agent_arm = Trial(task_id="t", arm="b", trial=1, status="ok")
    assert agent_arm.complete is None, "criterion 6: an agent arm has no completion flag"
    assert Trial.from_dict(agent_arm.as_dict()).complete is None
    x = Trial(task_id="t", arm="x", trial=1, status="ok", complete=False)
    x.metrics.stories_built, x.metrics.stories_not_built, x.metrics.tasks_done = 2, 16, 24
    reloaded = Trial.from_dict(json.loads(json.dumps(x.as_dict())))
    assert reloaded.complete is False and reloaded.metrics.stories_not_built == 16
    assert (
        Trial.from_dict({"task_id": "t", "arm": "x", "trial": 1, "status": "ok"}).complete is None
    )

    partial_x = _arm_x(False, tasks_planned=117, stories_planned=18, tasks_done=24, stories_built=2)
    assert complete_cell(partial_x) == "no (24/117 tasks, 2/18 stories)"
    complete_x = _arm_x(True, tasks_planned=57, stories_planned=11, tasks_done=57, stories_built=11)
    assert complete_cell(complete_x) == "yes"
    assert complete_cell(_usable("b", 1.0)) == "n/a (no plan)"
    assert complete_cell(_arm_x(None)) == "not recorded"
    body = _report(tmp_path / "report", a=_usable("a", 1.0), b=_usable("b", 1.0), x=partial_x)
    assert "| complete | n/a (no plan) | n/a (no plan) | no (24/117 tasks, 2/18 stories) |" in body
    assert (
        "arm X completed its run but built 2 of 18 stories (24 of 117 tasks): not complete" in body
    ), "criterion 6: the Conclusion names the partial delivery in words"
    assert completion_clause(complete_x) == (
        "; arm X completed its run and its plan: 11 of 11 stories"
    )
    assert completion_clause(_arm_x(None)) == "", "criterion 6: silent when nothing is known"


def test_the_documents_carry_the_delivery_wording() -> None:
    # --- 7. The documents -----------------------------------------------------------------------------
    design_doc = (ROOT / ".sdd" / "DESIGN.md").read_text(encoding="utf-8")
    appendix = design_doc[design_doc.index("## Appendix A") :]
    for site, needle in (
        ("§3", "**and the delivery contract**: every story of the design, in the build order"),
        ("§3.2", "**What the Developer is handed is not only guidance.**"),
        ("§4 flowchart", "+ the delivery contract: every story, in build order"),
        ("§4 steps", "Nothing halts for partiality."),
        ("§5 sequence", "+ the delivery contract (every story, in build order)"),
        ("§5 table", "**Then the delivery contract is computed**"),
        ("§5 table", "**And the delivery account**"),
        (
            "§6",
            "**The order the Developer builds in is the design's dependency order, computed in code**",
        ),
        ("§8", "a **delivery line**"),
    ):
        assert needle in appendix, f"criterion 7: Appendix A {site} does not state the delivery"
    architecture = (ROOT / "docs" / "architecture.md").read_text(encoding="utf-8")
    for needle in ("`design_gate`/`delivery`", "`task_gate`/`delivery`", "nodes/delivery.py"):
        assert needle in architecture, f"criterion 7: docs/architecture.md names {needle}"
    guide = " ".join((ROOT / "docs" / "operator-guide.md").read_text(encoding="utf-8").split())
    for needle in (
        "the delivery contract (every story, in dependency order; recorded once)",
        "the delivery account (built / partial / not built per story) recorded",
        "status.md (+ the Delivery line and section)",
    ):
        assert needle in guide, f"criterion 7: docs/operator-guide.md states {needle}"
    assert SPECIFICATION.is_file(), f"criterion 7: the specification is kept at {SPECIFICATION}"
