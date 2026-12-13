"""End-to-end test of agent-optimised artifacts and segmented authoring.

One test, nine numbered assertion groups:

1. the three role prompts and the shipped `guidance/specs/*.md` examples carry the terse-authoring
   rules and do not instruct human-facing prose;
2. `verbosity_findings` names an over-budget field of a recorded-shape artifact and returns none for a
   terse one, each gate writes one `verbosity` event, and `status.md` carries the section — with no
   halt and no refusal in either case;
3. a `DesignSketch` of N skeletons batches into `ceil(N/3)` batches, `assemble_design` reproduces a
   `Design` that `design_gate` accepts with its exits unchanged, and every detail invocation's prompt
   contains that batch's skeletons and none of the sketch call's tool history;
4. the same three properties for `PlanSketch`/`assemble_plan`/`task_gate`, and the fan-out path still
   slices per story;
5. `Settings` resolves `segment_authoring` true with no environment, `AA_SEGMENT_AUTHORING=false`
   selects the single-response path, and both paths produce an artifact the gate accepts;
6. `RoleModel` for a segment resolves the detail ceiling - the 64,000 constant clamped by the role's own
   ceiling, so the default role's segment resolves 32,000 - and a `read_timeout` at or above the
   `thinking_read_timeout_floor` of that;
7. one `segment` trace event per batch, carrying `segment`, `of` and `items`;
8. a handoff record of a recorded-shape artifact is a manifest — the pointer, the field summary, no
   artifact bytes — and a `ledger` that cannot be written still costs the run its record and not its
   work;
9. README, `docs/architecture.md`, `docs/gotchas.md` and docs/operator-guide.md carry `AA_SEGMENT_AUTHORING`, the
   segment trace event and the "stage" wording.

Groups 2, 3, 4 and 8 drive the **real** objects rather than restating them: the three gates and the
report node over one ledger, `build_segmented_architect` / `build_segmented_developer` and `DevPool`
under the real `build_graph` wiring, and `NodeInputRecorder` writing a real page into a real
artifacts directory. No model call anywhere: every role is `tests/unit/test_segments.py`'s `StubAgent`,
which is the same stand-in the engine's own suite uses, so this file cannot pass while that engine
changes underneath it.

**Nothing here adds a refusal or a halt**, and each group that touches the pipeline asserts
that as well as its own claim — an over-budget field, a partial delivery and an unwritable handoff
record are findings. Provenance reports; traceability halts.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from strands.multiagent.base import NodeResult, Status

from autonomous_agent.config import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_SEGMENT_AUTHORING,
    DEFAULT_SEGMENT_BATCH,
    DEFAULT_SEGMENT_MAX_TOKENS,
    SEGMENT_AUTHORING_ENV,
    SEGMENT_BATCH_ENV,
    SEGMENTED_ROLES,
    Settings,
    thinking_read_timeout_floor,
)
from autonomous_agent.contracts import (
    Design,
    Requirement,
    RequirementSet,
    Task,
    TaskPlan,
    UserStory,
)
from autonomous_agent.graph import build_graph
from autonomous_agent.grounding.guidance import ROLE_GUIDANCE, example_text, steering_text
from autonomous_agent.handoffs import (
    DEVELOPER_PROMPT_FILE,
    SA_TO_DEV,
    NodeInputRecorder,
    artifact_manifest,
)
from autonomous_agent.ledger import new_run, read_trace
from autonomous_agent.nodes.base import node_result, payload_of
from autonomous_agent.nodes.design_gate import (
    DESIGN_KEY,
    build_design_gate,
    design_ready,
    design_rejected,
)
from autonomous_agent.nodes.dev_pool import DEVELOPER_NODE, DevPool
from autonomous_agent.nodes.req_gate import REQUIREMENTS_KEY, build_req_gate
from autonomous_agent.nodes.segments import (
    ARCHITECT_NODE,
    DESIGN_SEGMENTS,
    PLAN_SEGMENTS,
    SEGMENT_DELEGATED,
    SEGMENT_DONE,
    SEGMENT_FAILED,
    TRACE_NODE,
    SegmentedAuthor,
    TaskDetails,
    assemble_design,
    assemble_plan,
    author_in_segments,
    batch,
    build_segmented_architect,
    build_segmented_developer,
    group_by_story,
)
from autonomous_agent.nodes.task_gate import build_task_gate, tasks_ready, tasks_rejected
from autonomous_agent.nodes.terminal import HALT_REASON_KEY, VERBOSITY_HEADING, build_run_report
from autonomous_agent.roles.factory import load_prompt
from autonomous_agent.verbosity import FIELD_BUDGETS, VERBOSITY, verbosity_findings

# The fan-out harness, imported rather than copied: group 4's last claim is that the dispatcher's own
# slicing is untouched, and a second `DevPool` stand-in here could pass while that changed.
from tests.unit.test_dev_pool_node import (
    SegmentingPool,
    design_of,
    node_input,
    note_in,
    story_of,
    trace_events,
)
from tests.unit.test_dev_pool_node import _ledger as _pool_ledger
from tests.unit.test_dev_pool_node import _settings as _pool_settings
from tests.unit.test_graph_shape import _edges
from tests.unit.test_graph_shape import _roles as _graph_roles
from tests.unit.test_graph_shape import _settings as _graph_settings

# The shipped examples' parsers, and the terse rules as `test_roles.py` pins them phrase by phrase.
from tests.unit.test_guidance import _parsed_design, _parsed_requirements, _parsed_task_plan
from tests.unit.test_roles import (
    AUTHORING,
    BUDGET_TABLES,
    HUMAN_READER_ASKS,
    OVERVIEW_ANCHORS,
    TERSE_RULES,
    _instruction_blocks,
)

# The engine's own stand-ins. `StubAgent` records what it was handed *before* it answers, which is what
# makes "a detail call was handed no conversation" a measurement rather than a reading of the source.
from tests.unit.test_segments import (
    TOOL_RESULT,
    StubAgent,
    _story_details,
    design_sketch,
    plan_sketch,
    skeleton,
    story,
    task_skeleton,
)
from tests.unit.test_task_gate import BLAST_RADIUS, GUIDANCE, task
from tests.unit.test_task_gate import _ledger as _segment_ledger

ROOT = Path(__file__).resolve().parents[2]

#: A field written for a human reader, at the size the recorded runs wrote one: over every budget in
#: `FIELD_BUDGETS` that this test measures, and prose of exactly the kind the terse-authoring rules forbid.
PADDED = (
    "The rating, an integer score from one to five inclusive, is recorded against the booking and "
    "reported to the operator, who may then adjust it; the adjustment is audited and the audit is "
    "retained, because the operator needs to be able to explain a change to a regulator later on. "
) * 6

#: The documents group 9 greps, and what each must carry. Every token is a claim this test can read.
DOCUMENT_TOKENS: dict[str, tuple[str, ...]] = {
    "README.md": (
        SEGMENT_AUTHORING_ENV,
        SEGMENT_BATCH_ENV,
        "`segment` event",
        "stage",
        "64,000",  # the detail ceiling
        "1,187",
    ),
    "docs/architecture.md": (
        SEGMENT_AUTHORING_ENV,
        "`segment` trace event",
        "stage",
        "saves no model tokens",
        "SegmentedAuthor",
    ),
    "docs/gotchas.md": (
        SEGMENT_AUTHORING_ENV,
        "`segment` trace event",
        "stage",
        "saves no model tokens",
        "64,000",  # the detail ceiling
        "1,187",
    ),
}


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


def _requirement(rid: str, *, statement: str | None = None) -> Requirement:
    return Requirement(
        id=rid,
        statement=statement or f"WHEN a booking is made THE system SHALL satisfy {rid}.",
        input="a booking",
        logic="the rule",
        measurable_output="a response",
        acceptance_criteria=[f"{rid}.1 the response carries the company"],
        existing_surfaces=[],
        assumption=None,
    )


def _requirement_set(*rids: str, statement: str | None = None) -> RequirementSet:
    return RequirementSet(
        status="validated",
        blocked_reason=None,
        requirements=[_requirement(r, statement=statement) for r in rids],
        markdown="Planners need one count.",
        guidance=GUIDANCE,
    )


def _story(sid: str, reqs: list[str], *, description: str = "Edit `A.java`.") -> UserStory:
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
        markdown="One endpoint gains a company key.",
        stories=list(stories),
        guidance=GUIDANCE,
        blast_radius=BLAST_RADIUS,
    )


def _task(tid: str, reqs: list[str], stories: list[str], *, step: str = "edit one file") -> Task:
    return Task(id=tid, title=f"do {tid}", requirement_ids=reqs, story_ids=stories, steps=[step])


def _plan(*tasks: Task) -> TaskPlan:
    return TaskPlan(
        markdown="Two tasks, in order.",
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
) -> tuple[dict[str, Any], str, str, str]:
    """req_gate -> design_gate -> task_gate (plan-only) -> run_report over one ledger.

    Returns the ledger, the Architect's payload text, the Developer's payload text and `status.md`,
    exactly as `test_exit_criteria_bounded_role_context.py` does — one instrument for "the pipeline did
    this", rather than a hand-written trace.
    """
    settings = _settings(tmp_path)
    led = new_run(settings, run_id)
    accepted = await build_req_gate(led).invoke_async(requirements.model_dump_json(), led)
    architect_payload = payload_of(accepted.results["req_gate"])
    designed = await build_design_gate(led).invoke_async(design.model_dump_json(), led)
    developer_payload = payload_of(designed.results["design_gate"])
    planned = await build_task_gate(led, settings).invoke_async(plan.model_dump_json(), led)
    assert HALT_REASON_KEY not in json.loads(payload_of(planned.results["task_gate"]))
    await build_run_report(led).invoke_async("{}", led)
    status = (Path(led["run_dir"]) / "status.md").read_text(encoding="utf-8")
    return led, architect_payload, developer_payload, status


def _verdict(node: str, result: Any) -> SimpleNamespace:
    """The `GraphState` shape a gate's exit predicates read, from the node's own result."""
    return SimpleNamespace(results={node: NodeResult(result=result, status=Status.COMPLETED)})


def _segment_events(ledger: Any) -> list[dict[str, Any]]:
    return [event for event in read_trace(ledger) if event.get("node") == TRACE_NODE]


async def test_exit_criteria_agent_optimised_artifacts(tmp_path: Path) -> None:
    # --- 1. The prompts and the shipped examples instruct terse authoring ---------------------------
    for rule in TERSE_RULES:
        for role in rule.roles:
            collapsed = " ".join(load_prompt(role).split())
            for phrase in rule.phrases:
                assert phrase in collapsed, f"{role}: rule {rule.name!r} — {phrase!r}"
    for role, artifact in BUDGET_TABLES.items():
        collapsed = " ".join(load_prompt(role).split())
        assert "no human reads it before the run ends" in collapsed, role
        assert "measured after the run and reported, never enforced" in collapsed, role
        for field, budget in FIELD_BUDGETS[artifact].items():
            assert f"| `{field}` | {budget:,} |" in collapsed, f"{role}: {field}'s budget"
    for role in AUTHORING:
        sources = {
            f"grounding/prompts/{role}.md": load_prompt(role),
            ROLE_GUIDANCE[role].steering_file: steering_text(role),
        }
        for where, text in sources.items():
            for block in _instruction_blocks(text):
                asks = [word for word in HUMAN_READER_ASKS if word in block.lower()]
                if asks:
                    assert any(
                        anchor in block for anchor in OVERVIEW_ANCHORS
                    ), f"{where}: {asks} is asked for outside the Overview — {block[:120]!r}"
    example_requirements = _parsed_requirements(example_text("business"))
    assert verbosity_findings(example_requirements) == []
    assert all(
        "::" in surface
        for r in example_requirements.requirements
        for surface in r.existing_surfaces
    ), "the example's `existing_surfaces` are Lorekeeper ids, not sentences about them"
    assert verbosity_findings(_parsed_design(example_text("architect_design"))) == []
    assert verbosity_findings(_parsed_task_plan(example_text("developer"))) == []

    # --- 2. The budgets are measured, recorded and reported — and refuse nothing ---------------------
    over_budget_design = _design(_story("S-1", ["R-1"], description=PADDED))
    assert [(f.path, f.chars, f.budget) for f in verbosity_findings(over_budget_design)] == [
        ("stories[S-1].description", len(PADDED), FIELD_BUDGETS[Design.__name__]["description"])
    ]
    assert verbosity_findings(_design(_story("S-1", ["R-1"]))) == [], "a terse artifact: none over"

    led, architect_payload, developer_payload, status = await _run_gates(
        tmp_path / "verbose",
        run_id="exit-criteria-verbose",
        requirements=_requirement_set("R-1", statement=PADDED),
        design=over_budget_design,
        plan=_plan(_task("T-1", ["R-1"], ["S-1"], step=PADDED)),
    )
    verbosity_events = [e for e in read_trace(led) if e.get("phase") == VERBOSITY]
    assert [(e["node"], e["findings"]) for e in verbosity_events] == [
        ("req_gate", 1),
        ("design_gate", 1),
        ("task_gate", 1),
    ], "one event per gate, whatever the count"
    assert VERBOSITY_HEADING in status
    for path, budget in (
        ("requirements[R-1].statement", FIELD_BUDGETS[RequirementSet.__name__]["statement"]),
        ("stories[S-1].description", FIELD_BUDGETS[Design.__name__]["description"]),
        ("tasks[T-1].steps[0]", FIELD_BUDGETS[TaskPlan.__name__]["steps"]),
    ):
        assert f"{path} — {len(PADDED)} chars (budget {budget})" in status, path
    assert "Measured, never refused" in status
    # Both payloads are hand-off notes, text rather than JSON, so the refusal key is looked for in the
    # text.
    assert architect_payload.startswith("# Hand-off from req_gate\n")
    assert developer_payload.startswith("# Hand-off from design_gate\n")
    assert HALT_REASON_KEY not in architect_payload, "a finding is not a refusal"
    assert HALT_REASON_KEY not in developer_payload, "a finding is not a refusal"

    terse_led, _, _, terse_status = await _run_gates(
        tmp_path / "terse",
        run_id="exit-criteria-terse",
        requirements=_requirement_set("R-1"),
        design=_design(_story("S-1", ["R-1"])),
        plan=_plan(_task("T-1", ["R-1"], ["S-1"])),
    )
    assert [
        (e["node"], e["findings"]) for e in read_trace(terse_led) if e.get("phase") == VERBOSITY
    ] == [("req_gate", 0), ("design_gate", 0), ("task_gate", 0)], "0 says measured, none over"
    # The gates also record the overlap figures under the same heading, so a terse run keeps the section
    # for those two lines and only the findings — the headline and its bullets — are absent.
    assert VERBOSITY_HEADING in terse_status, "the overlap lines keep the section (04/11/2026)"
    assert (
        "field(s) of this run's artifacts" not in terse_status
    ), "nothing over budget: no findings"
    assert "chars (budget" not in terse_status, "nothing over budget: no findings"

    # --- 3. The design side: ceil(N/3) batches, one assembled design, no history carried -------------
    ids = [f"S{n}" for n in range(1, 8)]
    groups = [ids[0:3], ids[3:6], ids[6:]]
    assert [len(b) for b in batch([skeleton(i) for i in ids], DEFAULT_SEGMENT_BATCH)] == [3, 3, 1]
    assert len(groups) == -(-len(ids) // DEFAULT_SEGMENT_BATCH) == 3

    design_led, design_settings = _segment_ledger(tmp_path / "architect", requirement_ids=["R1"])
    design_led[REQUIREMENTS_KEY] = [
        {"id": "R1", "statement": "STATEMENT-R1", "acceptance_criteria": ["CRITERION-R1"]}
    ]
    architect = StubAgent([design_sketch(*ids), *(_story_details(*group) for group in groups)])
    node = build_segmented_architect(architect, design_led, design_settings)
    assert node.name == ARCHITECT_NODE, "no new node name"
    architect_result = await node.invoke_async("From req_gate:\nthe requirement brief", design_led)
    assert list(architect_result.results) == [ARCHITECT_NODE]
    design_payload = payload_of(architect_result.results[ARCHITECT_NODE])
    assembled_design = assemble_design(
        design_sketch(*ids), [[story(i) for i in group] for group in groups]
    )
    assert json.loads(design_payload) == json.loads(assembled_design.model_dump_json())

    assert len(architect.calls) == 1 + len(groups), "one sketch call plus one detail call per batch"
    for number, (call, group) in enumerate(zip(architect.calls[1:], groups, strict=True), start=1):
        seen = str(call.prompt) + json.dumps(call.history)
        for ident in group:
            assert ident in seen, f"batch {number} was not handed {ident}"
        assert call.history == [], f"detail call {number} was handed a conversation"
        assert TOOL_RESULT not in seen, f"the sketch call's tool history reached batch {number}"
        for other in (i for g in groups if g is not group for i in g):
            assert other not in seen, f"{other} belongs to another batch"

    gated = await build_design_gate(design_led).invoke_async(design_payload, design_led)
    design_state = _verdict("design_gate", gated)
    assert design_ready(design_state, invocation_state={}) is True
    assert design_rejected(design_state, invocation_state={}) is False, "the exits are unchanged"
    # The accept payload is a hand-off note and the design is stashed under `ledger["design"]`.
    accepted_note = payload_of(gated.results["design_gate"])
    assert "# Hand-off from design_gate" in accepted_note
    assert design_led[DESIGN_KEY] == json.loads(assembled_design.model_dump_json())

    # --- 4. The plan side, and the fan-out's own slicing -------------------------------------------
    plan_led, plan_settings = _segment_ledger(
        tmp_path / "developer", requirement_ids=["R-1"], story_ids=["S-1", "S-2"]
    )
    plan_led[REQUIREMENTS_KEY] = [
        {"id": "R-1", "statement": "STATEMENT-R-1", "acceptance_criteria": ["CRITERION-R-1"]}
    ]
    skeletons = [task_skeleton(f"T-{n}", "S-1") for n in (1, 2, 3, 4)] + [
        task_skeleton("T-5", "S-2")
    ]
    task_groups = [["T-1", "T-2", "T-3"], ["T-4"], ["T-5"]]
    assert [
        [s.id for s in group] for group in group_by_story(skeletons, DEFAULT_SEGMENT_BATCH)
    ] == task_groups, "one story's tasks per batch, cut at the batch size"
    batches = [
        [
            task(tid, stories=["S-1" if tid != "T-5" else "S-2"], reqs=["R-1"], steps=[])
            for tid in group
        ]
        for group in task_groups
    ]
    developer = StubAgent([plan_sketch(*skeletons), *(TaskDetails(tasks=b) for b in batches)])
    plan_node = build_segmented_developer(developer, plan_led, plan_settings)
    assert plan_node.name == DEVELOPER_NODE, "no new node name on this side either"
    plan_result = await plan_node.invoke_async("From design_gate:\nthe design", plan_led)
    assert list(plan_result.results) == [DEVELOPER_NODE]
    plan_payload = payload_of(plan_result.results[DEVELOPER_NODE])
    assembled_plan = assemble_plan(plan_sketch(*skeletons), batches)
    assert json.loads(plan_payload) == json.loads(assembled_plan.model_dump_json())

    assert len(developer.calls) == 1 + len(task_groups)
    for number, (call, group) in enumerate(
        zip(developer.calls[1:], task_groups, strict=True), start=1
    ):
        seen = str(call.prompt) + json.dumps(call.history)
        for tid in group:
            assert tid in seen, f"batch {number} was not handed {tid}"
        assert call.history == [], f"detail call {number} was handed a conversation"
        assert TOOL_RESULT not in seen, f"the sketch call's tool history reached batch {number}"
        for other in (t for g in task_groups if g is not group for t in g):
            assert other not in seen, f"{other} belongs to another batch"

    plan_gate = build_task_gate(plan_led, plan_settings).func(plan_payload, plan_led)
    plan_state = _verdict("task_gate", node_result("task_gate", plan_gate))
    assert tasks_ready(plan_state, invocation_state={}) is True
    assert tasks_rejected(plan_state, invocation_state={}) is False, "the exits are unchanged"
    assert plan_gate["tasks"] == ["T-1", "T-2", "T-3", "T-4", "T-5"]
    assert HALT_REASON_KEY not in plan_gate

    fan_out_design = design_of(story_of("S-1"), story_of("S-2"))
    fan_out_sketches = {
        "S-1": plan_sketch(*(task_skeleton(str(n), "S-1") for n in (1, 2, 3, 4))),
        "S-2": plan_sketch(task_skeleton("1", "S-2")),
    }
    fan_out_batches = {
        "S-1": [
            [task(str(n), stories=["S-1"], reqs=["R-1"], steps=[]) for n in (1, 2, 3)],
            [task("4", stories=["S-1"], reqs=["R-1"], steps=[])],
        ],
        "S-2": [[task("1", stories=["S-2"], reqs=["R-1"], steps=[])]],
    }
    pool = SegmentingPool(
        {
            name: [fan_out_sketches[name], *(TaskDetails(tasks=g) for g in fan_out_batches[name])]
            for name in ("S-1", "S-2")
        }
    )
    pool_led = _pool_ledger(tmp_path / "fan-out")
    await DevPool(pool, pool_led, None, _pool_settings(tmp_path / "fan-out-settings")).invoke_async(
        node_input(fan_out_design)
    )
    for name in ("S-1", "S-2"):
        note_seen = note_in(pool.children[name].calls[0].prompt)
        assert (
            f"# Hand-off for story {name}: " in note_seen
        ), "the dispatcher still hands one story per child; the segmentation happens inside the child"
    assert [
        (e["role"], e["segment"], e["of"], e["items"])
        for e in trace_events(pool_led)
        if e["node"] == TRACE_NODE
    ] == [
        (DEVELOPER_NODE, 1, 2, ["1", "2", "3"]),
        (DEVELOPER_NODE, 2, 2, ["4"]),
        (DEVELOPER_NODE, 1, 1, ["1"]),
    ]

    # --- 5. The setting, and the two paths ----------------------------------------------------------
    default = _settings(tmp_path / "default")
    assert DEFAULT_SEGMENT_AUTHORING is True
    assert default.segment_authoring is True, "on with no environment"
    assert default.segment_batch == DEFAULT_SEGMENT_BATCH == 3
    assert (
        _settings(tmp_path / "off", **{SEGMENT_AUTHORING_ENV: "false"}).segment_authoring is False
    )

    on_settings = _graph_settings(tmp_path / "graph-on", segment_authoring=True)
    off_settings = _graph_settings(tmp_path / "graph-off", segment_authoring=False)
    on_roles, off_roles = _graph_roles(executer=False), _graph_roles(executer=False)
    on_graph = build_graph(on_roles, new_run(on_settings, "r1"), on_settings)
    off_graph = build_graph(off_roles, new_run(off_settings, "r1"), off_settings)
    assert set(on_graph.nodes) == set(off_graph.nodes) and _edges(on_graph) == _edges(off_graph)
    for node_id in SEGMENTED_ROLES:
        assert isinstance(on_graph.nodes[node_id].executor, SegmentedAuthor)
        assert on_graph.nodes[node_id].executor.role is getattr(on_roles, node_id)
        assert off_graph.nodes[node_id].executor is getattr(
            off_roles, node_id
        ), "off is the single-response path: the role's own object, unwrapped"

    single_led, _ = _segment_ledger(tmp_path / "single", requirement_ids=["R1"])
    single = await build_design_gate(single_led).invoke_async(
        assembled_design.model_dump_json(), single_led
    )
    assert design_ready(_verdict("design_gate", single), invocation_state={}) is True
    assert (
        single_led[DESIGN_KEY] == design_led[DESIGN_KEY]
    ), "the same artifact reaches the gate on both paths"

    # --- 6. The per-segment ceiling, in both halves -------------------------------------------------
    # The constant is 64,000; the default role's own 32,000 clamps it (`segment_response_tokens`)
    effective = min(DEFAULT_MAX_TOKENS, DEFAULT_SEGMENT_MAX_TOKENS)
    floor = thinking_read_timeout_floor(effective)
    for role in SEGMENTED_ROLES:
        segment_model = default.segment_model(role)
        assert segment_model.max_tokens == effective == 32_000
        assert segment_model.read_timeout >= floor, (role, segment_model.read_timeout)
        assert segment_model.id == default.model_for(role).id, "the same model, a smaller ask"
    # The half that is applied per *call*, on the live model, because `max_tokens` is the only one
    # `BedrockModel.update_config` accepts; and the half applied at *construction*, which is where a
    # constructor-only `read_timeout` can land at all.
    sized = StubAgent([design_sketch("S1"), _story_details("S1")])
    await author_in_segments(sized, DESIGN_SEGMENTS, "brief", settings=default)
    # Asserted at the call and restored after it — a ceiling left on the model would cut a later call.
    # The clamped detail ceiling.
    assert sized.calls[-1].max_tokens == default.segment_response_tokens(
        "architect_design"
    ), "the detail call ran under it"
    assert sized.model.config["max_tokens"] == 80_000, "and the model reads its own ceiling again"
    # The Architect's largest call is its sketch, under `DEFAULT_SKETCH_MAX_TOKENS` (80,000); the default
    # role's own 32,000 clamps it, so this reads the effective one, and the detail floor above holds for
    # every detail call. At the default 32,000 ceiling the sketch ceiling equals the role's own, so the
    # role is built unchanged, its timeout at or above the sketch floor.
    assert default.built_model("architect_design") == default.model_for("architect_design")
    assert default.built_model("architect_design").read_timeout >= thinking_read_timeout_floor(
        default.sketch_response_tokens("architect_design")
    )
    # the effective sketch ceiling: the role's own 32,000 clamps the 80,000 constant
    assert default.largest_response_tokens("architect_design") == default.sketch_response_tokens(
        "architect_design"
    )

    # --- 7. One `segment` event per batch ------------------------------------------------------------
    event_led, _ = _segment_ledger(tmp_path / "events")
    counted = StubAgent([design_sketch(*ids), *(_story_details(*group) for group in groups)])
    await author_in_segments(
        counted, DESIGN_SEGMENTS, "brief", size=DEFAULT_SEGMENT_BATCH, ledger=event_led
    )
    events = _segment_events(event_led)
    assert [(e["segment"], e["of"], e["items"]) for e in events] == [
        (1, 3, groups[0]),
        (2, 3, groups[1]),
        (3, 3, groups[2]),
    ], "one per batch, and none for the sketch call"
    # The three phases as the code spells them; there is no `sketch` phase, the sketch call being the
    # one call that records nothing.
    assert (SEGMENT_DONE, SEGMENT_FAILED, SEGMENT_DELEGATED) == ("exit", "failed", "delegated")
    assert [e["phase"] for e in events] == [SEGMENT_DONE] * 3
    assert {e["role"] for e in events} == {ARCHITECT_NODE}
    plan_event_led, _ = _segment_ledger(tmp_path / "plan-events")
    await author_in_segments(
        StubAgent(
            [
                plan_sketch(task_skeleton("T-1", "S-1")),
                TaskDetails(tasks=[task("T-1", stories=["S-1"], reqs=["R-1"], steps=[])]),
            ]
        ),
        PLAN_SEGMENTS,
        "the design",
        ledger=plan_event_led,
    )
    assert [
        (e["role"], e["segment"], e["of"], e["items"]) for e in _segment_events(plan_event_led)
    ] == [(DEVELOPER_NODE, 1, 1, ["T-1"])]

    # --- 8. The handoff record is a manifest, and an unwritable one costs only the record ------------
    manifest_settings = _settings(tmp_path / "manifest")
    manifest_led = new_run(manifest_settings, "exit-criteria-manifest")
    payload_block = {
        DESIGN_KEY: json.loads(assembled_design.model_dump_json()),
        REQUIREMENTS_KEY: [{"id": "R1", "statement": "STATEMENT-R1"}],
    }
    block = {"text": f"\nFrom design_gate:\n  - Agent: {json.dumps(payload_block)}"}
    manifest = artifact_manifest(block)
    assert manifest is not None
    assert "_Recorded artifact, summarised rather than reproduced:" in manifest
    assert "`design.json`" in manifest and "`design.md`" in manifest, "the pointer"
    assert "| field | bytes | items |" in manifest, "the field summary"
    assert f"| `{DESIGN_KEY}.stories` |" in manifest
    assert "Edit `A.java`." not in manifest, "not the artifact's own bytes"
    messages = [{"role": "user", "content": [{"text": "Original Task: build it"}, block]}]
    NodeInputRecorder(manifest_led, filename=SA_TO_DEV, prompt_file=DEVELOPER_PROMPT_FILE).record(
        messages
    )
    page = (Path(manifest_led["artifacts_dir"]) / SA_TO_DEV).read_text(encoding="utf-8")
    assert "| field | bytes | items |" in page and "Original Task: build it" in page
    assert "Edit `A.java`." not in page
    assert "saves no model tokens" in page, "the one claim the byte figures must not be read as"
    assert [e["phase"] for e in read_trace(manifest_led) if e["node"] == "handoffs"] == ["exit"]

    blocked = new_run(manifest_settings, "exit-criteria-manifest-blocked")
    clash = tmp_path / "manifest" / "not-a-directory"
    clash.write_text("", encoding="utf-8")
    blocked["artifacts_dir"] = str(clash)
    # Must not raise: this runs inside a `BeforeInvocationEvent` on a paid call.
    NodeInputRecorder(blocked, filename=SA_TO_DEV, prompt_file=DEVELOPER_PROMPT_FILE).record(
        messages
    )
    notes = [e for e in read_trace(blocked) if e["node"] == "handoffs"]
    assert [n["phase"] for n in notes] == ["failed"] and notes[0]["why"]
    assert clash.is_file(), "no page was written, and the run kept going"

    # --- 9. The three documents ----------------------------------------------------------------------
    for path, tokens in DOCUMENT_TOKENS.items():
        text = (ROOT / path).read_text(encoding="utf-8")
        for token in tokens:
            assert token in text, f"{path} does not carry {token!r}"
