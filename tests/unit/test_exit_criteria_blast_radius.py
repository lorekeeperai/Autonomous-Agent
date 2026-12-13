"""End-to-end test of the blast radius: mandatory impact analysis.

One test, six numbered assertion groups:

1. both role prompts carry the mandatory step, the Business Agent's does not, and the read-only rule is
   absent;
2. the Solutions-Architect, the Developer and the integration pass hold all eight Lorekeeper read tools,
   the Business Agent exactly the five discovery tools;
3. `Design` and `TaskPlan` refuse a missing record, an untraced `changed` id and a dangling
   `repaired_by`, and accept a purely additive record;
4. a driven `design_gate` then `task_gate` write one `blast_radius` exit event each, and a design impact
   the plan does not carry is a finding while the plan is accepted;
5. `status.md` rendered from those events carries the section, the impact line and the standing
   limitation;
6. both shipped example documents show a `## Blast radius` section.

Groups 4 and 5 drive the real gates and the real report node over one ledger, in the order a run
would, so the criterion is met by the pipeline rather than by a hand-written trace.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from autonomous_agent.config import Settings
from autonomous_agent.contracts import BlastRadius, Design, Impact, TaskPlan
from autonomous_agent.grounding.blast_radius import BLAST_RADIUS_NODE
from autonomous_agent.grounding.guidance import example_text
from autonomous_agent.grounding.lorekeeper import (
    AUTHORITY_TOOLS,
    DEVELOPER_TOOLS,
    IMPLEMENTER_TOOLS,
    LOREKEEPER_READ_TOOLS,
)
from autonomous_agent.ledger import append_trace, new_run, read_trace, write_artifact
from autonomous_agent.nodes.base import payload_of
from autonomous_agent.nodes.design_gate import build_design_gate
from autonomous_agent.nodes.req_gate import REQUIREMENTS_KEY
from autonomous_agent.nodes.task_gate import build_task_gate
from autonomous_agent.nodes.terminal import BLAST_RADIUS_HEADING, HALT_REASON_KEY, build_run_report
from autonomous_agent.roles.factory import build_roles, load_prompt
from tests.unit import test_roles
from tests.unit.test_design_gate import GUIDANCE as DESIGN_GUIDANCE
from tests.unit.test_design_gate import story
from tests.unit.test_task_gate import GUIDANCE as PLAN_GUIDANCE
from tests.unit.test_task_gate import task

HEADING = "## Blast radius — a mandatory step"


def _settings(tmp_path: Path, *, implement_code: bool) -> Settings:
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_AUTHORITY_MODEL": "a",
            "AA_IMPLEMENTER_MODEL": "i",
            "AA_IMPLEMENT_CODE": "1" if implement_code else "0",
        }
    )


def _lorekeeper_names(agent: Any) -> set[str]:
    return set(agent.tool_registry.registry) & set(LOREKEEPER_READ_TOOLS)


async def test_exit_criteria_blast_radius(tmp_path: Path) -> None:
    # --- 1. The prompts carry the mandatory step; the read-only rule is absent ----------------------
    for role in ("architect_design", "developer"):
        text = load_prompt(role)
        assert text.count(HEADING) == 1, f"criterion 1: {role} must carry the step exactly once"
        for needle in ("trace_dependencies", "blast_radius"):
            assert needle in text, f"criterion 1: {role}'s prompt must name {needle}"
    assert HEADING not in load_prompt("business"), "criterion 1: the Business Agent owes no step"
    test_roles.test_no_prompt_reimposes_the_read_only_rule()

    # --- 2. Scopes: architect and Developer hold the eight; Business the five ------------------------
    eight = [test_roles._lk_tool(name) for name in sorted(LOREKEEPER_READ_TOOLS)]
    plan_only = _settings(tmp_path / "plan", implement_code=False)
    roles = build_roles(
        plan_only,
        lorekeeper_tools=eight,
        ledger=new_run(plan_only, "exit-criteria-br-plan"),
        require_sandbox=False,
    )
    assert roles.integration is None, "criterion 2: a plan-only build has no Executer"
    assert (
        _lorekeeper_names(roles.architect_design)
        == set(AUTHORITY_TOOLS)
        == set(LOREKEEPER_READ_TOOLS)
    ), "criterion 2: the architect holds all eight read tools"
    assert (
        _lorekeeper_names(roles.developer) == set(DEVELOPER_TOOLS) == set(LOREKEEPER_READ_TOOLS)
    ), "criterion 2: the Developer holds all eight read tools (traversal included)"
    assert _lorekeeper_names(roles.business) == set(
        IMPLEMENTER_TOOLS
    ), "criterion 2: the Business Agent holds exactly the discovery tools (five + space_blast_radius)"
    assert (
        "trace_dependencies" not in IMPLEMENTER_TOOLS and len(IMPLEMENTER_TOOLS) == 6
    ), "criterion 2: IMPLEMENTER_TOOLS is the five plus space_blast_radius (28/09/2026), no traversal"
    implementing = _settings(tmp_path / "impl", implement_code=True)
    built = build_roles(
        implementing,
        lorekeeper_tools=eight,
        ledger=new_run(implementing, "exit-criteria-br-impl"),
        require_sandbox=False,
    )
    assert (
        built.integration is not None
    ), "criterion 2: an implementing build has an integration pass"
    # The integration pass is the Developer construction, so it holds the Developer's eight.
    assert _lorekeeper_names(built.integration) == set(
        DEVELOPER_TOOLS
    ), "criterion 2: the integration pass holds the Developer's eight read tools"

    # --- 3. The schema refuses a skipped step and accepts an additive record ------------------------
    additive = BlastRadius(summary="purely additive: no existing component is changed")
    stories = [story("S-1")]
    tasks = [task("T-1")]
    with pytest.raises(ValidationError, match="blast_radius"):
        Design.model_validate({"markdown": "# d", "stories": stories, "guidance": DESIGN_GUIDANCE})
    with pytest.raises(ValidationError, match="blast_radius"):
        TaskPlan.model_validate({"markdown": "# t", "tasks": tasks, "guidance": PLAN_GUIDANCE})
    with pytest.raises(ValidationError, match="not traced"):
        BlastRadius(changed=["x::A.b"], traced=[], summary="changed without a trace")
    dangling = BlastRadius(
        changed=["x::A.b"],
        traced=["x::A.b"],
        impacts=[Impact(component="y::C.d", service="y", effect="breaks", repaired_by="S-9")],
        summary="repaired by a story that does not exist",
    )
    with pytest.raises(ValidationError, match="S-9"):
        Design(markdown="# d", stories=stories, guidance=DESIGN_GUIDANCE, blast_radius=dangling)
    with pytest.raises(ValidationError, match="S-9"):
        TaskPlan(markdown="# t", tasks=tasks, guidance=PLAN_GUIDANCE, blast_radius=dangling)
    assert (
        Design(
            markdown="# d", stories=stories, guidance=DESIGN_GUIDANCE, blast_radius=additive
        ).blast_radius.changed
        == []
    ), "criterion 3: an additive design validates"
    assert (
        TaskPlan(
            markdown="# t", tasks=tasks, guidance=PLAN_GUIDANCE, blast_radius=additive
        ).blast_radius.impacts
        == []
    ), "criterion 3: an additive plan validates"

    # --- 4. The gates record the step; an uncarried design impact is a finding, not a halt ----------
    settings = _settings(tmp_path / "run", implement_code=False)
    led = new_run(settings, "exit-criteria-br-run")
    led["requirement_ids"] = ["R-1"]
    led[REQUIREMENTS_KEY] = [
        {"id": "R-1", "statement": "the system shall R-1", "acceptance_criteria": ["R-1.1 so"]}
    ]
    append_trace(
        led,
        {"node": "req_gate", "phase": "exit", "status": "validated", "requirement_ids": ["R-1"]},
    )
    write_artifact(led, "requirements.md", "# Requirements\n\n### Requirement 1: R-1\n")
    impact = Impact(
        component="y::C.d",
        service="y",
        files=["y/c.py"],
        effect="reads the field the change drops",
        repaired_by="S-1",
    )
    design = Design(
        markdown="# d\n\n## Blast radius\n\nA.b changes; C.d in y breaks; S-1 repairs it.\n",
        stories=stories,
        guidance=DESIGN_GUIDANCE,
        blast_radius=BlastRadius(
            changed=["x::A.b"],
            traced=["x::A.b#2:ab"],
            impacts=[impact],
            summary="A.b changes; C.d in y breaks and S-1 repairs it",
        ),
    )
    accepted = await build_design_gate(led).invoke_async(design.model_dump_json(), led)
    # The accept payload is the hand-off note (text), so the refusal key is looked for in the text.
    design_payload = payload_of(accepted.results["design_gate"])
    assert design_payload.startswith("# Hand-off from design_gate\n")
    assert HALT_REASON_KEY not in design_payload, "criterion 4: the design is accepted"

    # The plan neither records an impact on `y::C.d` nor cites `S-1` on any task: the architect's
    # repair is not carried, which is the one cross-artifact gap the gate reports.
    plan = TaskPlan(
        markdown="# Tasks\n\n- [ ] 1. do T-1\n  - _Requirements: R-1_\n",
        tasks=tasks,
        guidance=PLAN_GUIDANCE,
        blast_radius=additive,
    )
    result = await build_task_gate(led, settings).invoke_async(plan.model_dump_json(), led)
    plan_payload = json.loads(payload_of(result.results["task_gate"]))
    assert HALT_REASON_KEY not in plan_payload, "criterion 4: the plan is still accepted"
    assert plan_payload["tasks"] == ["T-1"]
    events = [e for e in read_trace(led) if e["node"] == BLAST_RADIUS_NODE and e["phase"] == "exit"]
    assert [e["role"] for e in events] == [
        "architect_design",
        "developer",
    ], "criterion 4: one blast_radius exit event per authoring role, in run order"
    architect_event, developer_event = events
    assert architect_event["impacts"] == [impact.model_dump()]
    assert architect_event["findings"] == []
    assert len(developer_event["findings"]) == 1, developer_event["findings"]
    finding = developer_event["findings"][0]
    assert (
        "y::C.d" in finding and "S-1" in finding
    ), "criterion 4: the finding names the uncarried component and its repairing story"
    task_gate_exit = next(
        e for e in read_trace(led) if e["node"] == "task_gate" and e["phase"] == "exit"
    )
    assert task_gate_exit["blast_radius_findings"] == [finding]

    # --- 5. status.md shows it ---------------------------------------------------------------------
    await build_run_report(led).invoke_async("{}", led)
    status = (Path(led["run_dir"]) / "status.md").read_text(encoding="utf-8")
    assert BLAST_RADIUS_HEADING in status, "criterion 5: the section is rendered"
    assert (
        status.index("## Guidance")
        < status.index(BLAST_RADIUS_HEADING)
        < status.index("## Traceability")
    ), "criterion 5: the section follows Guidance and precedes Traceability"
    assert (
        "- y::C.d in y: reads the field the change drops — repaired by S-1" in status
    ), "criterion 5: the architect's impact line names the repair"
    assert finding in status, "criterion 5: the task gate's finding reaches the report"
    assert "recorded, never verified" in status, "criterion 5: the standing limitation is stated"

    # --- 6. The shipped examples show the shape ----------------------------------------------------
    for role in ("architect_design", "developer"):
        assert "## Blast radius" in example_text(
            role
        ), f"criterion 6: the example document for {role} shows a Blast radius section"
