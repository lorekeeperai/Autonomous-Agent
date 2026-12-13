"""End-to-end test of the bounded role context.

One test, eight numbered assertion groups:

1. `compact_lorekeeper_result` on a recorded-shape `trace_dependencies` tree is at most one quarter
   of the input and carries every `id` verbatim;
   unparseable text is returned unchanged;
2. `cap_shell_output` keeps the first and last 40 lines of 2,000 with the marker and leaves a ten-line
   text alone; a shell command with a heredoc is left byte-identical;
3. `ContextBounder` rewrites a stand-in after-tool event's result, leaves its command, writes one
   `context`/`bounded` event with `before_chars > after_chars`, never raises on a result without text
   blocks, is a no-op when disabled; `build_roles` registers one per role Agent, and
   `Settings(bound_context=False)` builds them disabled;
4. `render_requirements` yields the `### Requirement <id>:` headings the report's annotator resolves
   for both ids; `render_design` names every story id and every evidence; `render_tasks` ticks exactly
   the `done` tasks;
5. the three real gates over one ledger write the rendered documents, both hand-off payloads carry the
   stand-in and no authored Overview, and an 8,000-character Overview is one `overview_oversize` event
   and no halt;
6. an `IntegrationPoint` with prose `evidence` validates, `evidence_findings` names it, `design_gate`
   records it and `status.md` carries the `**Evidence:**` line; a clean design renders no line;
7. `architect_design` resolves `read_timeout == 900` with no environment and `developer` `654`
   (`thinking_read_timeout_floor` raises every role's resolved timeout to cover its output ceiling,
   32,000 tokens at 60 tokens/s plus prefill headroom);
   `AA_READ_TIMEOUT_ARCHITECT_DESIGN=1200` wins;
8. the three prompt files and `guidance_section` say the gate renders the document,
   `_developer_run_section` does not say `- [x]`, and README, `docs/architecture.md`,
   `docs/gotchas.md` and docs/operator-guide.md name `AA_BOUND_CONTEXT` and the rendered documents.

Groups 5 and 6 drive the real gates and the real report node over one ledger, in the order a run
would, so the criterion is met by the pipeline rather than by a hand-written trace.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from strands.hooks import AfterToolCallEvent

from autonomous_agent import context_bounds
from autonomous_agent.config import (
    DEFAULT_READ_TIMEOUT_BY_ROLE,
    DEFAULT_READ_TIMEOUT_S,
    READ_TIMEOUT_ENV,
    Settings,
)
from autonomous_agent.context_hook import PHASE_BOUNDED, TRACE_NODE, ContextBounder
from autonomous_agent.contracts import (
    Design,
    Implementation,
    IntegrationPoint,
    Requirement,
    RequirementSet,
    Task,
    TaskPlan,
    Unfinished,
    UserStory,
    evidence_findings,
)
from autonomous_agent.grounding.guidance import guidance_section
from autonomous_agent.ledger import new_run, read_trace
from autonomous_agent.nodes.base import payload_of
from autonomous_agent.nodes.design_gate import DESIGN_KEY, build_design_gate
from autonomous_agent.nodes.render import (
    OVERVIEW_SOFT_LIMIT_CHARS,
    render_design,
    render_requirements,
    render_tasks,
)
from autonomous_agent.nodes.req_gate import build_req_gate
from autonomous_agent.nodes.task_gate import build_task_gate
from autonomous_agent.nodes.terminal import (
    _REQUIREMENT_HEADING,
    HALT_REASON_KEY,
    build_run_report,
)
from autonomous_agent.roles.factory import _developer_run_section, build_roles
from tests.unit.test_roles import _hook_providers
from tests.unit.test_task_gate import BLAST_RADIUS, GUIDANCE

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = ROOT / "autonomous_agent" / "grounding" / "prompts"


def _tree(children: int) -> dict[str, Any]:
    """A `trace_dependencies` result in the shape the Lorekeeper server returns."""

    def node(i: int) -> dict[str, Any]:
        return {
            "id": f"ts-service-{i}@master::pkg{i}.service.ServiceImpl{i}",
            "name": f"pkg{i}.service.ServiceImpl{i}",
            "type": "class",
            "file": f"src/main/java/pkg{i}/service/ServiceImpl{i}.java",
            "line": 20 + i,
            "depth": 1,
            "resolved": True,
            "space_id": f"ts-service-{i}@master",
            "edge": {
                "edge_type": "IMPORTS",
                "source": "ast",
                "confidence": 1.0,
                "evidence": "import edu.fudan.common.entity.Order -> ts-common@master",
            },
            "children": [],
        }

    return {
        "root": "ts-common@master::edu.fudan.common.entity.Order",
        "direction": "upstream",
        "max_depth": 1,
        "node_count": children + 1,
        "edge_count": children,
        "truncated": False,
        "limits_hit": [],
        "unresolved_endpoints": [],
        "complete": True,
        "spaces_read": ["ts-common@master"],
        "space_reads": 1,
        "tree": {
            "id": "ts-common@master::edu.fudan.common.entity.Order",
            "name": "edu.fudan.common.entity.Order",
            "type": "class",
            "file": "src/main/java/edu/fudan/common/entity/Order.java",
            "line": 16,
            "depth": 0,
            "resolved": True,
            "space_id": "ts-common@master",
            "edge": None,
            "children": [node(i) for i in range(children)],
        },
    }


def _story(sid: str, reqs: list[str], points: list[IntegrationPoint] | None = None) -> UserStory:
    return UserStory(
        id=sid,
        requirement_ids=reqs,
        title=f"Story {sid}",
        description=f"What {sid} builds.",
        integration_points=points or [],
        test_plan=[f"Unit: {sid} behaves."],
        measurable_done=f"{sid} is done when its test passes.",
    )


def _design(*stories: UserStory, markdown: str = "One endpoint gains a company key.") -> Design:
    return Design(
        markdown=markdown, stories=list(stories), guidance=GUIDANCE, blast_radius=BLAST_RADIUS
    )


def _requirement(rid: str) -> Requirement:
    return Requirement(
        id=rid,
        statement=f"The system shall satisfy {rid}. It does so always.",
        input="a request",
        logic="the rule",
        measurable_output="a response",
        acceptance_criteria=[f"{rid}.1 the response is correct"],
        existing_surfaces=[],
        assumption=None,
    )


def _requirement_set(*rids: str, markdown: str = "Planners need one count.") -> RequirementSet:
    return RequirementSet(
        status="validated",
        blocked_reason=None,
        requirements=[_requirement(r) for r in rids],
        markdown=markdown,
        guidance=GUIDANCE,
    )


def _task(tid: str, reqs: list[str], stories: list[str], *, done: bool = False) -> Task:
    return Task(
        id=tid, title=f"do {tid}", requirement_ids=reqs, story_ids=stories, steps=["s"], done=done
    )


def _plan(
    *tasks: Task,
    markdown: str = "Two tasks, in order.",
    implementation: Implementation | None = None,
    unfinished: list[Unfinished] | None = None,
) -> TaskPlan:
    return TaskPlan(
        markdown=markdown,
        tasks=list(tasks),
        guidance=GUIDANCE,
        blast_radius=BLAST_RADIUS,
        implementation=implementation,
        unfinished=unfinished or [],
    )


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
            # The 32,000 role ceiling these figures are measured at; the role default is 80,000
            # (`DEFAULT_MAX_TOKENS_BY_ROLE`).
            "AA_MAX_TOKENS": "32000",
            **env,
        }
    )


def _event(name: str, text: str, command: str | None = None) -> Any:
    tool_use: dict[str, Any] = {"toolUseId": "t-1", "name": name, "input": {}}
    if command is not None:
        tool_use["input"]["command"] = command
    agent = SimpleNamespace(messages=[{"role": "assistant", "content": [{"toolUse": tool_use}]}])
    result = {"toolUseId": "t-1", "status": "success", "content": [{"text": text}]}
    return SimpleNamespace(agent=agent, tool_use=tool_use, result=result, selected_tool=None)


async def _run_gates(
    tmp_path: Path, subject: Design, *, run_id: str
) -> tuple[dict[str, Any], str, str, str]:
    """req_gate -> design_gate -> task_gate (plan-only) -> run_report over one ledger.

    Returns the ledger, the Architect's payload text, the Developer's payload text and `status.md`.
    """
    settings = _settings(tmp_path)
    led = new_run(settings, run_id)
    rids = sorted({r for s in subject.stories for r in s.requirement_ids})
    req = _requirement_set(*rids, markdown="Planners need one count without a spreadsheet.")
    accepted = await build_req_gate(led).invoke_async(req.model_dump_json(), led)
    architect_payload = payload_of(accepted.results["req_gate"])
    designed = await build_design_gate(led).invoke_async(subject.model_dump_json(), led)
    developer_payload = payload_of(designed.results["design_gate"])
    plan = _plan(
        *[_task(f"T-{i}", s.requirement_ids, [s.id]) for i, s in enumerate(subject.stories, 1)]
    )
    planned = await build_task_gate(led, settings).invoke_async(plan.model_dump_json(), led)
    assert HALT_REASON_KEY not in json.loads(payload_of(planned.results["task_gate"]))
    await build_run_report(led).invoke_async("{}", led)
    status = (Path(led["run_dir"]) / "status.md").read_text(encoding="utf-8")
    return led, architect_payload, developer_payload, status


async def test_exit_criteria_bounded_role_context(tmp_path: Path) -> None:
    # --- 1. Compaction: a quarter at most, every id verbatim, unparseable unchanged -------------------
    raw = json.dumps(_tree(11), indent=2)
    compact = context_bounds.compact_lorekeeper_result("trace_dependencies", raw)
    assert len(compact) <= len(raw) / 4, (len(compact), len(raw))
    for node_id in re.findall(r'"id": "([^"]+)"', raw):
        assert node_id in compact, node_id
    garbage = "not json at all {"
    assert context_bounds.compact_lorekeeper_result("trace_dependencies", garbage) == garbage

    # --- 2. Caps and elision --------------------------------------------------------------------------
    long_log = "\n".join(f"[INFO] line {i}" for i in range(2_000))
    capped = context_bounds.cap_shell_output(long_log)
    kept = capped.split("\n")
    assert kept[:40] == [f"[INFO] line {i}" for i in range(40)]
    assert kept[-40:] == [f"[INFO] line {i}" for i in range(1_960, 2_000)]
    assert "omitted" in capped and len(capped) < len(long_log)
    short = "\n".join(f"line {i}" for i in range(10))
    assert context_bounds.cap_shell_output(short) == short
    heredoc = (
        "cd svc && cat > src/main/java/A.java <<'EOF'\n"
        + "\n".join(f"body line {i}" for i in range(30))
        + "\nEOF\ngit status --short"
    )
    # No elision: the model's own heredoc bodies stay in its history.
    assert not hasattr(context_bounds, "elide_heredocs")
    assert context_bounds.cap_shell_output(heredoc) is heredoc

    # --- 3. The hook, and its wiring ------------------------------------------------------------------
    hook_led = {"run_dir": str(tmp_path / "hook-run")}
    Path(hook_led["run_dir"]).mkdir()
    event = _event("bash", long_log, heredoc)
    ContextBounder("developer", hook_led)._after_tool_call(event)
    assert event.result["content"][0]["text"] == capped
    assert event.tool_use["input"]["command"] is heredoc and "body line 7" in heredoc
    events = read_trace(hook_led)
    assert [(e["node"], e["phase"]) for e in events] == [(TRACE_NODE, PHASE_BOUNDED)]
    assert events[0]["before_chars"] > events[0]["after_chars"]
    image_only = SimpleNamespace(
        agent=None,
        tool_use={"toolUseId": "t-2", "name": "search_code", "input": {}},
        result={"toolUseId": "t-2", "status": "success", "content": [{"image": {"format": "png"}}]},
    )
    ContextBounder("developer", hook_led)._after_tool_call(image_only)  # must not raise
    assert len(read_trace(hook_led)) == 1, "a result without text blocks writes nothing"
    untouched = _event("trace_dependencies", raw, heredoc)
    ContextBounder("developer", hook_led, enabled=False)._after_tool_call(untouched)
    assert untouched.result["content"][0]["text"] == raw
    assert untouched.tool_use["input"]["command"] == heredoc
    settings = _settings(tmp_path)
    led = new_run(settings, "exit-criteria-wiring")
    roles = build_roles(settings, lorekeeper_tools=[], ledger=led, require_sandbox=False)
    for label, agent in (
        ("business", roles.business),
        ("architect_design", roles.architect_design),
        ("developer", roles.developer),
    ):
        (bounder,) = _hook_providers(agent, AfterToolCallEvent, ContextBounder)
        assert bounder.role == label and bounder.enabled is True
    off = build_roles(
        replace(settings, bound_context=False),
        lorekeeper_tools=[],
        ledger=led,
        require_sandbox=False,
    )
    for agent in (off.business, off.architect_design, off.developer):
        (bounder,) = _hook_providers(agent, AfterToolCallEvent, ContextBounder)
        assert bounder.enabled is False

    # --- 4. The renderers -----------------------------------------------------------------------------
    requirements_md = render_requirements(_requirement_set("R-1", "R-2"))
    headings = [
        m.group("id")
        for line in requirements_md.splitlines()
        if (m := _REQUIREMENT_HEADING.match(line))
    ]
    assert headings == [
        "R-1",
        "R-2",
    ], "one heading per id, the shape annotate_requirements resolves"
    prose = "SeatServiceImpl.getLeftTicketOfInterval in ts-seat-service"
    cited = IntegrationPoint(
        service="ts-seat-service", api="GET /seats", direction="pull", evidence=prose
    )
    proper = IntegrationPoint(
        service="ts-order-service",
        api="POST /orders",
        direction="push",
        evidence="ts-order-service@master::order.service.OrderServiceImpl.create#1:abc123",
    )
    subject = _design(_story("S-1", ["R-1"], [proper]), _story("S-2", ["R-2"], [cited]))
    design_md = render_design(subject)
    for sid in ("S-1", "S-2"):
        assert sid in design_md
    assert prose in design_md and proper.evidence in design_md
    tasks_md = render_tasks(
        _plan(
            _task("T-1", ["R-1"], ["S-1"], done=True),
            _task("T-2", ["R-2"], ["S-2"]),
            implementation=Implementation(
                requirement_ids=["R-1"],
                files_added=["src/a.py"],
                tests_added=["tests/test_a.py"],
                test_command="pytest -q",
            ),
            unfinished=[Unfinished(story_id="S-2", reason="budget")],
        )
    )
    boxes = dict(
        re.findall(r"^- \[(x| )\] (T-\d)\.", tasks_md, flags=re.MULTILINE)[i][::-1]
        for i in range(2)
    )
    assert boxes == {"T-1": "x", "T-2": " "}, tasks_md

    # --- 5. The gates render, hand over fields, report an oversize Overview ---------------------------
    long_overview = ("The design adds one company key and moves nothing that exists. " * 200)[
        :8_000
    ]
    assert len(long_overview) == 8_000 > OVERVIEW_SOFT_LIMIT_CHARS
    oversize = _design(
        _story("S-1", ["R-1"], [proper]), _story("S-2", ["R-2"], [cited]), markdown=long_overview
    )
    gated, architect_payload, developer_payload, status = await _run_gates(
        tmp_path, oversize, run_id="exit-criteria-gates"
    )
    run_dir = Path(gated["run_dir"])
    assert (
        (run_dir / "requirements.md")
        .read_text(encoding="utf-8")
        .startswith("# Requirements Document\n")
    )
    assert (run_dir / "design.md").read_text(encoding="utf-8").startswith("# Design Document\n")
    assert (run_dir / "tasks.md").read_text(encoding="utf-8").startswith("# Implementation Plan\n")
    # The Architect's payload is the hand-off note pointing at the pages under `shared/`; no authored
    # Overview reaches the Architect.
    assert architect_payload.startswith("# Hand-off from req_gate\n")
    assert (
        "without a spreadsheet" not in architect_payload
    ), "no authored Overview reaches the Architect"
    # The Developer's payload is the hand-off note too; the buildable design — Overview as written — is
    # `ledger["design"]`.
    assert developer_payload.startswith("# Hand-off from design_gate\n")
    assert gated[DESIGN_KEY]["markdown"] == long_overview, "the ledger holds the design as written"
    assert (
        long_overview[:200] not in developer_payload
    ), "no authored Overview reaches the Developer"
    assert HALT_REASON_KEY not in architect_payload, "a finding is not a refusal"
    assert HALT_REASON_KEY not in developer_payload, "a finding is not a refusal"
    oversize_events = [e for e in read_trace(gated) if e["phase"] == "overview_oversize"]
    assert oversize_events == [
        {"node": "design_gate", "phase": "overview_oversize", "chars": 8_000}
    ]

    # --- 6. Evidence is a finding, reported in status.md ----------------------------------------------
    assert cited.evidence == prose, "prose evidence validates"
    assert evidence_findings(subject) == [f"S-2 / ts-seat-service GET /seats: {prose!r}"]
    exit_event = next(
        e for e in read_trace(gated) if e["node"] == "design_gate" and e["phase"] == "exit"
    )
    assert exit_event["evidence_findings"] == [f"S-2 / ts-seat-service GET /seats: {prose!r}"]
    assert (
        "**Evidence:** 1 integration point(s) cite evidence that is not a Lorekeeper component id:"
        in status
    )
    assert f"- S-2 / ts-seat-service GET /seats: {prose!r}" in status
    clean = _design(_story("S-1", ["R-1"], [proper]))
    _, _, _, clean_status = await _run_gates(tmp_path, clean, run_id="exit-criteria-clean")
    assert "**Evidence:**" not in clean_status

    # --- 7. The timeout pair --------------------------------------------------------------------------
    assert DEFAULT_READ_TIMEOUT_BY_ROLE == {"architect_design": 900}
    assert DEFAULT_READ_TIMEOUT_S == 600
    assert settings.model_for("architect_design").read_timeout == 900
    # 654, not 600 - `DEFAULT_READ_TIMEOUT_S` is the ladder's last rung, and
    # `thinking_read_timeout_floor` then raises it to cover `max_tokens`.
    assert settings.model_for("developer").read_timeout == 654
    overridden = _settings(tmp_path, **{f"{READ_TIMEOUT_ENV}_ARCHITECT_DESIGN": "1200"})
    assert overridden.model_for("architect_design").read_timeout == 1200

    # --- 8. Prompts and documents ---------------------------------------------------------------------
    for role in ("business", "architect_design", "developer"):
        prompt = (PROMPTS / f"{role}.md").read_text(encoding="utf-8")
        assert "the gate renders" in prompt, role
        assert "[x]" not in prompt, role
        assert "the gate renders from your structured fields" in guidance_section(role), role
    workspace = tmp_path / "ws"
    for implementing in (True, False):
        section = _developer_run_section(workspace, implementing)
        assert "- [x]" not in section and "- [ ]" not in section, implementing
    for path in ("README.md", "docs/architecture.md", "docs/gotchas.md"):
        text = (ROOT / path).read_text(encoding="utf-8")
        assert "AA_BOUND_CONTEXT" in text, path
        assert "rendered" in text, path
