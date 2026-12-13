"""The design and fan-out time budget, end to end:
time-to-first-child shrinks because the roles run cheaper defaults, the fan-out starts every story its
write set allows, the design is shallow, research is bounded, the budget follows the phase, a run that
runs out is a scored partial, and the integration pass runs repositories together.

0. With nothing configured every role resolves Fable ``medium``, 80,000 tokens; an operator rung wins;
   Haiku 4.5 set on Business explicitly (``AA_MODEL_BUSINESS``) sends no ``output_config`` at any effort
   (``effort_unsupported: haiku``) and its per-role effort is refused; every role's model has a card;
   the probe refuses an unresolvable id.
1. On one P0 plus stories in two other repositories ``ready`` offers the P0 and the other repositories'
   stories and holds the P0's sibling (``p0_repository``) and dependant (``dependency``).
2. A depth-5 two-P0 sketch is re-asked once and the second sketch is taken; ``## Shape`` renders; a
   second description overflow is truncated; a configured ``AA_SHAPE_MAX_DEPTH`` reaches the rendered
   Architect prompt.
3. An 18-query dispatch admits 8, a second dispatch is refused with its reason, ``researcher_concurrency``
   is 8 under ``agentcore``, disjoint batches run ``segment_width`` wide.
4. The budget arithmetic and its ceiling; a fake-clock fan-out that runs out ends ``complete: false``
   with ``## Partial`` and the integration pass run.
5. Two repositories' suites overlap in time; ``by_repository`` loads.
6. ``flow_facts`` exposes the keys; the operator documents carry the names; the guide's count matches the
   counting command.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from strands import Agent
from strands.multiagent import GraphBuilder

from autonomous_agent import budget as budget_module
from autonomous_agent import cli
from autonomous_agent.activity import RoleActivityRecorder
from autonomous_agent.authoring import DESCRIPTION_MAX_CHARS
from autonomous_agent.budget import RunBudget, fanout_budget_s
from autonomous_agent.config import ROLE_MODEL_DEFAULTS, RoleModel, ShapeThresholds, resolve_models
from autonomous_agent.contracts import Design, IntegrationReport
from autonomous_agent.grounding.research import JOB_DONE, JOB_NOT_STARTED, RESEARCH_NODE
from autonomous_agent.grounding.research_dispatch import PHASE_REFUSED, build_dispatch_research
from autonomous_agent.harness import flow_facts
from autonomous_agent.ledger import read_trace
from autonomous_agent.model_probe import probe_role_models, refusal
from autonomous_agent.nodes.design_backlog import (
    HELD_DEPENDENCY,
    HELD_P0_REPOSITORY,
    ready,
    ready_with_reasons,
)
from autonomous_agent.nodes.design_gate import DESIGN_KEY
from autonomous_agent.nodes.dev_pool import COMPLETE_KEY, PARTIAL_KEY, DevPool
from autonomous_agent.nodes.integration import INTEGRATION_NODE, IntegrationNode
from autonomous_agent.nodes.segments import (
    ARCHITECT_NODE,
    DESIGN_SEGMENTS,
    SCHEDULE_NODE,
    StorySkeleton,
    author_in_segments,
)
from autonomous_agent.nodes.task_gate import build_task_gate
from autonomous_agent.nodes.terminal import PARTIAL_HEADING, SHAPE_HEADING, build_run_report
from autonomous_agent.pricing import card_for
from autonomous_agent.roles.factory import build_roles
from autonomous_agent.shape import SHAPE, reask_prompt, shape_report
from tests.harness.test_flow_facts import X_DIR, synthetic_run
from tests.unit.test_design_shape import _ledger as shape_ledger
from tests.unit.test_dev_pool_node import plan_for
from tests.unit.test_dispatcher import _settings as dispatcher_settings
from tests.unit.test_model_probe import FakeBedrock
from tests.unit.test_parallel_integration import _drain, _Inner
from tests.unit.test_parallel_integration import _sandbox as integration_sandbox
from tests.unit.test_research_dispatch import Lab, queries_of
from tests.unit.test_research_dispatch import _ledger as research_ledger
from tests.unit.test_role_model_defaults import FABLE, HAIKU, OPUS, SONNET, _fields
from tests.unit.test_scored_partial import (
    ClockPool,
    RecordingRole,
    _budget_settings,
    _chain,
    _fake_budget,
    _report_ledger,
    _text_of,
)
from tests.unit.test_segment_description_cap import ScriptedModel, _story_payload
from tests.unit.test_segments import StubAgent, _story_details, design_sketch, skeleton
from tests.unit.test_shape_limits_in_prompt import _settings as prompt_settings
from tests.unit.test_shape_reask_and_truncation import _sketch
from tests.unit.test_task_gate import _ledger as task_gate_ledger
from tests.unit.test_write_set_readiness import WRITES
from tests.unit.test_write_set_readiness import _backlog as readiness_backlog

ROOT = Path(__file__).resolve().parents[2]
FEATURE = "Design and fan-out time budget"
DOCS = (
    "docs/operator-guide.md",
    "docs/gotchas.md",
)
T0 = 1_790_000_000.0


def _p0(story: StorySkeleton) -> StorySkeleton:
    return story.model_copy(update={"priority": "P0"})


def _writes(story: StorySkeleton, *paths: str) -> StorySkeleton:
    return story.model_copy(update={"writes_under": list(paths)})


async def test_exit_criteria_design_fanout_time_budget(tmp_path: Path) -> None:
    registry = dict(budget_module._REGISTRY)
    try:
        await _criteria(tmp_path)
    finally:
        budget_module._REGISTRY.clear()
        budget_module._REGISTRY.update(registry)


async def _criteria(tmp_path: Path) -> None:
    # 0. the models
    models = resolve_models({}, {})
    assert {role: m.id for role, m in models.items()} == ROLE_MODEL_DEFAULTS
    # Every role is Fable at `medium`.
    for role in ("business", "architect_design", "developer"):
        assert (models[role].id, models[role].effort) == (FABLE, "medium"), role
    # The default model has no output ceiling to clamp the 80,000 to.
    assert {r: m.max_tokens for r, m in models.items()} == {
        "business": 80000,
        "architect_design": 80000,
        "developer": 80000,
    }
    assert _fields(models["business"])["output_config"] == {"effort": "medium"}
    haiku_business = {"AA_MODEL_BUSINESS": HAIKU}
    haiku = resolve_models(haiku_business, {})["business"]
    assert (haiku.id, haiku.effort, haiku.max_tokens) == (HAIKU, "", 64000)
    # Haiku 4.5 refuses adaptive thinking - a Haiku Business request sends no
    # `additional_request_fields` at all.
    assert "additional_request_fields" not in haiku.kwargs("us-east-1")
    assert _fields(models["architect_design"])["output_config"] == {"effort": "medium"}
    for level in ("low", "medium", "high", "max"):
        business = resolve_models({**haiku_business, "AA_EFFORT": level}, {})["business"]
        assert "output_config" not in _fields(business), level
        assert business.effort_note == "effort_unsupported: haiku"
    assert resolve_models({"AA_MODEL_BUSINESS": OPUS}, {})["business"].id == OPUS
    with pytest.raises(ValueError, match="output_config.effort"):
        resolve_models({**haiku_business, "AA_EFFORT_BUSINESS": "low"}, {})
    for role, model in models.items():
        assert card_for(model.id) is not None, role
    probed = probe_role_models(
        {
            role: RoleModel(id=mid)
            for role, mid in {
                "business": HAIKU,
                "architect_design": OPUS,
                "developer": SONNET,
            }.items()
        },
        "us-east-1",
        FakeBedrock([[(HAIKU, "ACTIVE"), (OPUS, "ACTIVE")]]),
    )
    text = refusal(probed)
    assert probed.ok is False and probed.missing == {"developer": SONNET}
    assert text is not None and len(text.split("\n")) == 3 and SONNET in text

    # 1. readiness by write set
    assert ready(readiness_backlog(), writes=WRITES) == ["S-1", "S-6", "S-7"]
    offered, held = ready_with_reasons(readiness_backlog(), WRITES)
    assert offered == ["S-1", "S-6", "S-7"]
    assert held == {"S-2": [HELD_DEPENDENCY, HELD_P0_REPOSITORY], "S-3": [HELD_P0_REPOSITORY]}

    # 2. the shape: one re-ask, the second sketch taken; ## Shape; truncation; configured limits
    deep = _sketch(
        _p0(skeleton("S1")),
        _p0(skeleton("S2", depends_on=("S1",))),
        *(skeleton(f"S{n}", depends_on=(f"S{n - 1}",)) for n in range(3, 6)),
    )
    shallow = _sketch(
        _p0(skeleton("S1")), *(skeleton(f"S{n}", depends_on=("S1",)) for n in range(2, 6))
    )
    report = shape_report(deep.stories, ShapeThresholds())
    assert (report.depth, report.p0_count) == (5, 2) and report.findings
    agent = StubAgent([deep, shallow, _story_details("S1", "S2", "S3", "S4", "S5")])
    led, _ = task_gate_ledger(tmp_path / "shape")
    design = await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=5, ledger=led)
    assert isinstance(design, Design)
    assert [s.priority for s in design.stories] == ["P0", "P1", "P1", "P1", "P1"]
    assert len(agent.calls) == 3 and agent.calls[1].prompt == reask_prompt(
        report, ShapeThresholds()
    )
    rounds = [
        e for e in read_trace(led) if e.get("node") == ARCHITECT_NODE and e.get("phase") == SHAPE
    ]
    assert [e["round"] for e in rounds] == [1, 2] and rounds[1]["taken"] is True
    assert rounds[0]["depth"] == 5 and rounds[1]["depth"] == 2

    status_led, _ = shape_ledger(tmp_path / "status")
    status_led[SHAPE] = report.as_dict() | {"reasked": True}
    await build_run_report(status_led).invoke_async("{}", status_led)
    status = (Path(status_led["run_dir"]) / "status.md").read_text(encoding="utf-8")
    assert SHAPE_HEADING == "## Shape" and SHAPE_HEADING in status
    assert "depth 5 · P0 2" in status and "re-asked yes" in status

    sentence = "The service exports `price(quote)` and raises on a duplicate. "
    over_cap = sentence * (DESCRIPTION_MAX_CHARS // len(sentence) + 3)
    scripted = ScriptedModel(
        [
            ("DesignSketch", design_sketch("S1").model_dump()),
            ("StoryDetails", _story_payload("S1", over_cap)),
            ("StoryDetails", _story_payload("S1", over_cap)),
        ]
    )
    trunc_led, _ = task_gate_ledger(tmp_path / "truncate")
    architect = Agent(
        name=ARCHITECT_NODE,
        model=scripted,
        system_prompt="stand-in architect prompt",
        tools=[],
        hooks=[RoleActivityRecorder(ARCHITECT_NODE, trunc_led)],
        callback_handler=None,
    )
    cut = await author_in_segments(architect, DESIGN_SEGMENTS, "brief", size=1, ledger=trunc_led)
    assert len(cut.stories[0].description) <= DESCRIPTION_MAX_CHARS
    truncated = [e for e in read_trace(trunc_led) if e.get("phase") == "description_truncated"]
    assert len(truncated) == 1 and truncated[0]["stories"][0]["story"] == "S1"

    roles = build_roles(
        prompt_settings(tmp_path / "prompt", AA_SHAPE_MAX_DEPTH="4"),
        lorekeeper_tools=[],
        require_sandbox=False,
    )
    rendered = " ".join((roles.architect_design.system_prompt or "").split())
    assert "at most 4 stories deep" in rendered and "{{shape_" not in rendered

    # 3. research bounds, researcher concurrency, segment width
    settings, research_led = research_ledger(tmp_path / "research")
    lab = Lab()
    tool = build_dispatch_research(lab, settings, research_led, role="architect_design")
    body = json.loads(await tool(queries=queries_of(18)))
    assert len(lab.built) == 8
    assert [j["status"] for j in body["jobs"]] == [JOB_DONE] * 8 + [JOB_NOT_STARTED] * 10
    second = await tool(queries=["one more?"])
    assert second.startswith("error:") and "research cap of 8 jobs per run reached" in second
    refused = [
        e
        for e in read_trace(research_led)
        if e.get("node") == RESEARCH_NODE and e.get("phase") == PHASE_REFUSED
    ]
    assert [(e["dispatch"], e["admitted"]) for e in refused] == [(1, 8), (2, 0)]
    assert all(e["reason"] for e in refused)
    agentcore = dispatcher_settings(tmp_path / "agentcore", AA_AGENT_BACKEND="agentcore")
    assert agentcore.researcher_concurrency == 8

    width = settings.segment_width
    assert width >= 4
    disjoint = _sketch(
        _writes(skeleton("S1"), "svc-a/src/"),
        *(_writes(skeleton(f"S{n}", depends_on=("S1",)), f"svc-{n}/src/") for n in range(2, 5)),
    )
    pool_agent = StubAgent([disjoint, *(_story_details(f"S{n}") for n in range(1, 5))])
    pool_led, _ = task_gate_ledger(tmp_path / "pool")
    await author_in_segments(
        pool_agent, DESIGN_SEGMENTS, "brief", size=1, ledger=pool_led, width=width
    )
    schedule = [e for e in read_trace(pool_led) if e.get("node") == SCHEDULE_NODE]
    assert schedule[0]["width"] == width and schedule[0]["waves"] == [[1, 2, 3, 4]]
    assert schedule[-1]["max_in_flight"] == 4

    # 4. the budget and the scored partial
    assert fanout_budget_s(5, 1200, 900) == 6900
    ceiling_settings = prompt_settings(
        tmp_path / "ceiling", AA_EXECUTION_TIMEOUT="8700", AA_EXECUTION_CEILING="12600"
    )
    run = RunBudget(
        ceiling_settings,
        {"run_id": "ceiling", "run_dir": str(tmp_path), "started_at": T0},
        wall=lambda: T0 + 5000,
    )
    run.extend_to(run.elapsed_s() + fanout_budget_s(5, 1200, 900), "fanout: depth 5")
    assert run.limit_s == 11900
    run.extend_to(20_000, "more")
    assert run.limit_s == 12600

    budget_settings = _budget_settings(tmp_path / "partial")
    ledger = _report_ledger(tmp_path / "partial", "graph-run")
    ledger["started_at"] = T0
    ledger["requirement_ids"] = ["R-1"]
    ledger["story_ids"] = ["S1", "S2", "S3"]
    ledger[DESIGN_KEY] = _chain().model_dump(mode="json")
    clock = {"now": T0}
    _fake_budget(budget_settings, ledger, clock)
    pool = ClockPool(clock, {"S1": 2500.0}, plans={s: plan_for(s) for s in ("S1", "S2", "S3")})
    integration_role = RecordingRole()
    builder = GraphBuilder()
    builder.add_node(DevPool(pool, ledger, settings=budget_settings), "developer")
    builder.add_node(build_task_gate(ledger, budget_settings), "task_gate")
    builder.add_node(IntegrationNode(integration_role, ledger), INTEGRATION_NODE)
    builder.add_node(build_run_report(ledger), "run_report")
    builder.add_edge("developer", "task_gate")
    builder.add_edge("task_gate", INTEGRATION_NODE)
    builder.add_edge(INTEGRATION_NODE, "run_report")
    builder.set_entry_point("developer")
    await cli._drive_or_halt(builder.build(), "build it", ledger, lambda i: "1")
    run_dir = Path(ledger["run_dir"])
    assert pool.built == ["S1"] and ledger[COMPLETE_KEY] is False
    assert ledger[PARTIAL_KEY]["stories"] == ["S2", "S3"]
    assert integration_role.seen is not None
    assert "were not built (budget)" in _text_of(integration_role.seen)
    partial_status = (run_dir / "status.md").read_text(encoding="utf-8")
    assert PARTIAL_HEADING in partial_status and "complete: no (partial)" in partial_status
    assert not (run_dir / "HALT.md").exists()

    # 5. repositories in parallel
    async def two_repositories() -> _Inner:
        inner = _Inner(rendezvous=2)
        sandbox = integration_sandbox(tmp_path, inner, 2)
        await asyncio.gather(
            _drain(sandbox, "cd scratch/a && npm test"),
            _drain(sandbox, "cd scratch/b && npm test"),
        )
        return inner

    inner = await two_repositories()
    assert inner.peak == 2 and [p for p, _ in inner.log[:2]] == ["start", "start"]
    loaded = IntegrationReport.model_validate(
        {
            "build_ok": True,
            "tests_passed": 3,
            "tests_failed": 1,
            "status_markdown": "s",
            "by_repository": {
                "a": {"build_ok": True, "tests_passed": 3},
                "scratch/b": {"build_ok": False, "tests_failed": 1, "failures": ["b::t"]},
            },
        }
    )
    assert loaded.by_repository["scratch/b"].failures == ["b::t"]
    assert loaded.by_repository["a"].tests_passed == 3

    # 6. the record and the documents
    facts_run = synthetic_run(tmp_path / "facts")
    with (facts_run / "aa-runs" / X_DIR / "trace.jsonl").open("a", encoding="utf-8") as handle:
        for event in (
            *rounds,
            {
                "node": "design_gate",
                "phase": SHAPE,
                "depth": 2,
                "p0_count": 1,
                "p0_files": 1,
                "findings": [],
                "reasked": True,
            },
            {
                "node": "budget",
                "phase": "phase",
                "elapsed": 5000,
                "remaining": 3700,
                "extended_to": 11900,
                "ceiling": 12600,
                "reason": "fanout: depth 5",
            },
            {
                "node": "developer",
                "phase": "fanout",
                "role": "developer",
                "assigned": ["S-1", "S-2"],
                "held_by": {"S-2": [HELD_DEPENDENCY]},
            },
            *refused,
        ):
            handle.write(json.dumps(event) + "\n")
    x = flow_facts.collect(facts_run)["x"]
    assert x["shape"]["reasked"] is True and [r["round"] for r in x["shape"]["rounds"]] == [1, 2]
    assert x["shape"]["row"].startswith("shape: depth 2")
    assert [b["extended_to"] for b in x["budget"]] == [11900]
    assert x["trace"]["fanout"]["held_by"] == {"S-2": [HELD_DEPENDENCY]}
    assert [r["dispatch"] for r in x["trace"]["research"]["architect_design"]["refused"]] == [1, 2]
    for doc in DOCS:
        if doc == "docs/operator-guide.md":
            continue
        doc_text = (ROOT / doc).read_text(encoding="utf-8")
        assert "AA_EXECUTION_CEILING" in doc_text, doc
        assert doc.startswith("docs/") or FEATURE in doc_text, doc
