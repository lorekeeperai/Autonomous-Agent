"""Exit criteria of the feature "Open items after the arm X loop".

One observable fact per requirement, on in-memory objects and files under `tmp_path`: no network,
no model call, no container, no build. Each block is labelled with the requirement it checks, and
its assertion messages name it.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from autonomous_agent.grounding.guidance import steering_text
from autonomous_agent.roles.factory import load_prompt


def _flat(text: str) -> str:
    return " ".join(text.split())


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_exit_criteria_open_items_after_the_arm_x_loop(tmp_path: Path) -> None:
    # --- R-2: a re-issued plan names its failures -------------------------------------------------
    from autonomous_agent.ledger import write_spec_artifact
    from autonomous_agent.nodes import terminal
    from tests.unit import test_aa1047_run_end_records as run_end

    silent, record = run_end._silent(), run_end._record()
    plan = terminal.reissue_tasks(run_end.TASKS_MD, silent, terminal.BUILD_FAILED_COMPILED, record)
    assert plan is not None, "R-2: the plan is re-issued"
    assert (
        f"**Failed:** {terminal.ALL_PREDATING.format(count=len(run_end.OLD))}" in plan
    ), "R-2: failures that all predate the run are counted as predating it"
    assert all(
        f"`{name}`" in plan for name in run_end.OLD
    ), "R-2: the failing names come from the classification record"
    assert terminal.NOT_ITEMISED not in plan, "R-2: a named failure is never 'not itemised'"
    unnamed = terminal.reissue_tasks(run_end.TASKS_MD, silent, terminal.BUILD_FAILED_COMPILED)
    assert f"**Failed:** {terminal.NOT_ITEMISED}" in (
        unnamed or ""
    ), "R-2: 'not itemised' stays when neither the pass nor the record names a failure"

    # --- R-3: a run whose failures all predate it says so in its build state ----------------------
    from autonomous_agent.harness.abx_flow import _BUILD_LINE

    led = run_end._ledger(tmp_path / "r3", record)
    write_spec_artifact(led, "tasks.md", run_end.TASKS_MD)
    assert terminal.failures_predating_the_run(silent, record) == len(
        run_end.OLD
    ), "R-3: every failing test is at baseline"
    asyncio.run(terminal.build_run_report(led).invoke_async(json.dumps(silent), led))
    status = _read(Path(led["run_dir"]) / "status.md")
    clause = terminal.NO_FAILURE_FROM_CHANGE.format(count=len(run_end.OLD))
    assert (
        f"**Build:** {terminal.BUILD_FAILED_COMPILED} - {clause} ·" in status
    ), "R-3: the headline keeps the build tool's state and adds that the change added no failure"
    assert (
        led[terminal.LEDGER_BUILD_STATE] == terminal.BUILD_FAILED_COMPILED
    ), "R-3: the recorded state is the build tool's"
    build = _BUILD_LINE.search(status)
    assert build is not None and build["build"].strip().startswith(
        terminal.BUILD_FAILED_COMPILED
    ), "R-3: the harness's regex keeps matching the headline"
    fresh = run_end._ledger(tmp_path / "r3-new", run_end._record([run_end.FRESH]))
    _state, cells, _notes = terminal.build_headline(silent, fresh)
    assert "no failure from this change" not in cells, "R-3: a new failure keeps the bare state"

    # --- R-4: a timing outcome has a producer -----------------------------------------------------
    from autonomous_agent.nodes import design_checks
    from tests.unit import test_aa1039_every_outcome_has_a_producer as producers

    late = {"outcome": "the bank answers after the limit", "system": "bank-stub", "today": False}
    asked = design_checks.open_producers(
        [producers.sk("S-1", producers.ORDERS)], producers._briefs(late)
    )
    assert [(entry["outcome"], entry["system"]) for entry in asked] == [
        (late["outcome"], "bank-stub")
    ], "R-4: a timing outcome whose system no story writes is an open producer"
    assert (
        design_checks.open_producers(
            [producers.sk("S-1", producers.ORDERS, "bank-stub/src/")], producers._briefs(late)
        )
        == []
    ), "R-4: a story that writes under the system closes it, as for any producer"
    prompt = _flat(load_prompt("business"))
    assert (
        "An outcome that depends on time" in prompt and "has a producer like any other" in prompt
    ), "R-4: the Business prompt says a timing outcome has a producer"
    assert "producer like any other" in _flat(
        steering_text("business")
    ), "R-4: the steering file says it too"

    # --- R-5: parallel researchers know a withdrawn or failing tool -------------------------------
    from autonomous_agent.grounding import research_dispatch
    from autonomous_agent.guardrails import tool_breaker
    from tests.unit import test_aa1047_withdrawn_tool_and_researchers as researchers

    dispatching: Any = researchers._session(tmp_path / "r5", "architect")
    sibling: Any = researchers._session(tmp_path / "r5", "research-1")
    assert (
        research_dispatch.with_tool_state(researchers.PREAMBLE, dispatching) == researchers.PREAMBLE
    ), "R-5: a prompt is unchanged when nothing is recorded"
    researchers._fail(dispatching)
    state = tool_breaker.recorded(sibling, tools=[researchers.TOOL])[researchers.TOOL]
    assert (state["failures"], state["withdrawn"]) == (
        1,
        False,
    ), "R-5: the dispatching role's failure is readable by a researcher's session"
    assert tool_breaker.recorded_lines(sibling, tools=[researchers.TOOL]) == [
        researchers.FAILED_LINE
    ], "R-5: one recorded failure is one line"
    briefed = research_dispatch.with_tool_state(researchers.PREAMBLE, dispatching)
    assert briefed.startswith(researchers.PREAMBLE) and briefed.endswith(
        researchers.FAILED_LINE
    ), "R-5: a researcher's prompt names the recorded failure after the preamble"
    researchers._fail(sibling)
    assert research_dispatch.with_tool_state("", dispatching) == (
        researchers.WITHDRAWN_LINE
    ), "R-5: a researcher's prompt names a tool already withdrawn"

    # --- R-6: a repository cloned during a session gets the estate's libraries --------------------
    from autonomous_agent import estate_libraries
    from tests.unit import test_aa1047_estate_libraries_everywhere as everywhere
    from tests.unit.test_aa1044_session_builds_against_the_estate import _repository

    workspace = everywhere._workspace(tmp_path / "r6")
    prepared: list[str] = []
    watch = estate_libraries.CloneWatch(workspace, prepared.append)
    watch("ls scratch")
    watch("git clone -q /estate/orders scratch/orders")
    assert prepared == [], "R-6: the repositories of the session start are not prepared again"
    _repository(workspace / "scratch", "orders", dependencies=("shared-lib",))
    watch("mvn -o -q test")
    assert prepared == [], "R-6: only a command that names a clone looks at the workspace"
    watch("git clone -q /estate/orders scratch/orders")
    watch("git clone -q /estate/orders scratch/orders")
    assert prepared == ["orders"], "R-6: a clone that landed is prepared, once per repository"
    (cloned,) = estate_libraries.events(
        [{"repository": "orders", "installed": ["shared-lib"], "skipped": []}],
        at=estate_libraries.AT_CLONE,
    )
    assert (cloned["node"], cloned["phase"], cloned["at"]) == (
        "build",
        "estate_libraries",
        "clone",
    ), "R-6: the same record as at session start, saying it was made at the clone"
    assert (cloned["repository"], cloned["installed"]) == (
        "orders",
        ["shared-lib"],
    ), "R-6: the record names the repository and what was installed"

    # --- R-7: the in-process path records the estate's libraries ----------------------------------
    from autonomous_agent.roles import sandbox as sandbox_module

    in_process_workspace = everywhere._workspace(tmp_path / "r7")
    run_dir = tmp_path / "r7" / "run"
    locked = everywhere._in_process(in_process_workspace, run_dir)
    asyncio.run(sandbox_module.in_process_estate_libraries(locked, "mvn -o -q test"))
    asyncio.run(sandbox_module.in_process_estate_libraries(locked, "mvn -o -q test"))
    (recorded_event,) = everywhere._events(run_dir)
    assert (recorded_event["repository"], recorded_event["at"]) == (
        "billing-service",
        estate_libraries.AT_IN_PROCESS,
    ), "R-7: one event per repository, once per run, through the sandbox seam"
    assert recorded_event["installed"] == [] and recorded_event["skipped"] == [
        {"library": "shared-lib", "why": estate_libraries.WHY_IN_PROCESS}
    ], "R-7: the library is named with the reason nothing is installed"
    assert locked.inner.commands == [], "R-7: the record runs no command of its own"

    # --- R-8: a session start is tested by starting a session -------------------------------------
    from tests.unit.test_aa1044_session_builds_against_the_estate import Runner

    output, agent, agent_dir, _ = everywhere._start(
        tmp_path / "r8", Runner(failing=("shared-lib",))
    )
    assert output.ok, f"R-8: the session runs when the preparation fails ({output.failure})"
    assert len(agent.calls) == 1, "R-8: the session reaches its first model call"
    (message,) = agent.calls[0]
    assert [block["text"] for block in message["content"]] == [
        everywhere.TASK
    ], "R-8: the task the agent receives is the task given"
    (started,) = everywhere._events(agent_dir)
    assert started["at"] == estate_libraries.AT_START and started["skipped"][0]["why"].startswith(
        estate_libraries.WHY_FAILED
    ), "R-8: the failed preparation is recorded on the real start path"

    # --- R-9: a guard continued after a semicolon is read -----------------------------------------
    from tests.unit.test_aa1040_entry_point_asked_once import API, FIRST
    from tests.unit.test_aa1045_answered_finding_reads_as_answered import RULE, _two

    hedged = _two("S-2", f"{FIRST}\nGuards: `{API}` - {RULE}; ownership check undefined")
    assert design_checks.stated_guard(hedged, API) == "", "R-9: a hedged continuation is read"
    assert design_checks.guarded_entry_points(hedged) == [], "R-9: the point is not guarded"
    assert design_checks.ENTRY_POINT_OPEN_TO_END_USER in [
        finding.kind for finding in design_checks.entry_point_findings(hedged)
    ], "R-9: the point stays open"
    plain = _two("S-2", f"{FIRST}\nGuards: `{API}` - {RULE}; checked before the write")
    assert design_checks.guarded_entry_points(plain) == [
        API
    ], "R-9: a continuation that states a check changes nothing"

    # --- R-10: the ad hoc arm command repeats -----------------------------------------------------
    from autonomous_agent.harness import adhoc_arm, arm_repeat
    from extensions.agentcore import client

    assert arm_repeat.spread([3.0, 1.0, 2.0]) == (
        1.0,
        2.0,
        3.0,
    ), "R-10: the spread is minimum, median, maximum"
    order: list[int] = []

    def once(index: int) -> arm_repeat.RunRecord:
        order.append(index)
        figures = arm_repeat.ArmFigures(
            arm="B", status="ok", duration_s=60.0 * index, cost_usd=float(index), gate_passed=True
        )
        return arm_repeat.RunRecord(run_id=f"arm-B-{index}", exit_code=0, arms=(figures,))

    records, code = arm_repeat.run_repeated(3, once)
    assert (order, code) == ([1, 2, 3], 0), "R-10: N runs, one after another"
    lines = arm_repeat.summary_lines(records)
    assert lines[0] == "repeat: 3 runs, 3 with exit code 0", "R-10: the summary counts the runs"
    assert [line.split(":")[0] for line in lines[1:4]] == [
        "  run arm-B-1",
        "  run arm-B-2",
        "  run arm-B-3",
    ], "R-10: each run is printed"
    assert lines[4] == (
        "  arm B: completed 3 of 3 runs; duration min 01:00 / median 02:00 / max 03:00; "
        "list cost min $1.00 / median $2.00 / max $3.00; gate passed in 3 of 3 runs"
    ), "R-10: per arm, the spread of the duration and the list cost and the gate verdicts"
    launch = ["-B", "--corpus", "orders", "--prompt", "Add a health endpoint."]
    assert (
        adhoc_arm.build_parser().parse_args([*launch, "--repeat", "3"]).repeat == 3
    ), "R-10: the local command takes --repeat"
    assert adhoc_arm.build_parser().parse_args(launch).repeat == 1, "R-10: the default is one run"
    assert (
        client.build_parser().parse_args(["arm", *launch, "--repeat", "3"]).repeat == 3
    ), "R-10: the hosted command takes --repeat"

    # --- R-11: a wait held inside a request is a design finding -----------------------------------
    from autonomous_agent.config import Settings
    from autonomous_agent.nodes.design_gate import DESIGN_KEY, build_design_gate
    from autonomous_agent.nodes.terminal import HALT_REASON_KEY
    from autonomous_agent.standing import standing_findings
    from tests.unit import test_design_gate as design_gate_fixtures

    held = (
        "Adds a read of the order list. The handler waits up to 120 seconds for the bank's "
        "answer before the response is sent."
    )
    story = producers._story(description=held)
    settings = Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path / "r11")})
    assert settings.held_request_seconds == 30, "R-11: the limit defaults to 30 seconds"
    (finding,) = design_checks.held_request(story, settings.held_request_seconds)
    assert finding.kind == design_checks.HELD_REQUEST == "held_request", "R-11: the finding's kind"
    assert "held for up to 120 s" in finding.text, "R-11: the finding names the wait"
    assert design_checks.held_request(story, 0) == [], "R-11: 0 turns the check off"
    gate_ledger = design_gate_fixtures._ledger(tmp_path / "r11")
    gate = build_design_gate(gate_ledger, settings=settings)
    asyncio.run(
        gate.invoke_async(design_gate_fixtures.design(story).model_dump_json(), gate_ledger)
    )
    assert (
        HALT_REASON_KEY not in gate_ledger and DESIGN_KEY in gate_ledger
    ), "R-11: the gate never refuses a design for it"
    assert [
        entry["kind"]
        for entry in standing_findings(gate_ledger)
        if entry["kind"] == design_checks.HELD_REQUEST
    ] == [design_checks.HELD_REQUEST], "R-11: the finding is left standing"

    # --- status page: the changed files are listed and the hunks are in the patch file ------------
    from tests.unit import test_aa1047_status_page_points_to_the_patch as status_page

    page_ledger = status_page._ledger(tmp_path / "status-page")
    asyncio.run(
        terminal.build_run_report(page_ledger).invoke_async(
            json.dumps(status_page.REPORT), page_ledger
        )
    )
    page = _read(Path(page_ledger["run_dir"]) / "status.md")
    assert (Path(page_ledger["run_dir"]) / "diff.patch").is_file(), "status page: a patch file"
    assert (
        f"### Files changed ({len(status_page.FILES)}, complete)" in page
    ), "status page: the changed files are listed, complete"
    assert "`diff.patch` beside this page" in page, "status page: the page points to the patch"
    assert not [
        line for line in page.splitlines() if line.startswith("@@")
    ], "status page: the page holds no hunk line"
