"""Parallel Architect detail segments.

Detail segments that do not depend on each other run side by side instead of back-to-back.
These tests drive the engine's pool with stand-ins - no
model, no Bedrock: `StubAgent` from `test_segments.py` for the single-instance shape, and `PoolStub` below,
an Agent that can be made to wait, so that concurrency is proven by two detail calls being in flight at
the same instant rather than inferred from timing.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from autonomous_agent.config import SEGMENT_WIDTH_ENV, Settings
from autonomous_agent.contracts import Design
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.segments import (
    DESIGN_SEGMENTS,
    SCHEDULE_NODE,
    SEGMENT_DONE,
    SEGMENT_SCHEDULE,
    TRACE_NODE,
    DesignSketch,
    StoryDetails,
    author_in_segments,
    batch,
    batch_dependencies,
    build_segmented_architect,
    build_segmented_developer,
    schedule_waves,
)
from tests.unit.test_segments import (
    StubAgent,
    _story_details,
    design_sketch,
    plan_sketch,
    skeleton,
    task_skeleton,
)
from tests.unit.test_task_gate import BLAST_RADIUS, GUIDANCE, _ledger

pytestmark = pytest.mark.unit


def sketch_with(*skeletons: Any) -> DesignSketch:
    return DesignSketch(
        markdown="## Overview\n\nOne service.\n",
        stories=list(skeletons),
        guidance=GUIDANCE,
        blast_radius=BLAST_RADIUS,
    )


def _events(ledger: Any, node: str) -> list[dict[str, Any]]:
    return [event for event in read_trace(ledger) if event.get("node") == node]


def _details_for(group_ids: Sequence[str]) -> StoryDetails:
    return _story_details(*group_ids)


class PoolStub:
    """An Agent for the pool: answers the sketch at once and a detail call when its gate opens.

    `gate` is an `asyncio.Event` a test controls (or `None` for "answer at once"); `started`/`finished`
    are shared logs the test reads in order. Each instance keeps its own cumulative counters, as a real
    `EventLoopMetrics` does, so a per-segment figure read off an instance is that instance's own.
    """

    def __init__(
        self,
        number: int | None,
        sketch: DesignSketch,
        *,
        gate: asyncio.Event | None,
        started: list[int],
        finished: list[int],
        in_flight: list[int],
        peak: list[int],
        cancelled: list[int] | None = None,
    ) -> None:
        self.number = number
        self.sketch = sketch
        self.gate = gate
        self.started = started
        self.finished = finished
        self.in_flight = in_flight
        self.peak = peak
        self.cancelled: list[int] = cancelled if cancelled is not None else []
        self.messages: list[dict[str, Any]] = []
        self.calls: list[Any] = []
        self.model = SimpleNamespace(config={"max_tokens": 80_000})
        self.event_loop_metrics = SimpleNamespace(
            accumulated_usage={"inputTokens": 0, "outputTokens": 0, "totalTokens": 0}
        )

    async def invoke_async(
        self,
        prompt: Any = None,
        *,
        invocation_state: dict[str, Any] | None = None,
        structured_output_model: type[BaseModel] | None = None,
        **kwargs: Any,
    ) -> Any:
        self.calls.append(structured_output_model)
        usage = self.event_loop_metrics.accumulated_usage
        usage["inputTokens"] += 1_000
        usage["outputTokens"] += 100
        usage["totalTokens"] = usage["inputTokens"] + usage["outputTokens"]
        if structured_output_model is DesignSketch:
            return SimpleNamespace(structured_output=self.sketch)
        assert self.number is not None, "a detail call reached the primary agent"
        self.started.append(self.number)
        self.in_flight.append(self.number)
        self.peak.append(len(self.in_flight))
        try:
            if self.gate is not None:
                await self.gate.wait()
        except asyncio.CancelledError:
            self.in_flight.remove(self.number)
            self.cancelled.append(self.number)
            raise
        self.in_flight.remove(self.number)
        self.finished.append(self.number)
        ids = [item.id for item in batch(self.sketch.stories, 2)[self.number - 1]]
        return SimpleNamespace(structured_output=_details_for(ids))


class Pool:
    """A sketch, a gate per batch, and a factory the engine calls once per in-flight segment."""

    def __init__(self, sketch: DesignSketch, *, gated: Sequence[int] = ()) -> None:
        self.sketch = sketch
        self.gates = {number: asyncio.Event() for number in gated}
        self.started: list[int] = []
        self.finished: list[int] = []
        self.in_flight: list[int] = []
        self.peak: list[int] = []
        self.cancelled: list[int] = []
        self.instances: dict[int, PoolStub] = {}
        self.primary = self._stub(None)

    def _stub(self, number: int | None) -> PoolStub:
        return PoolStub(
            number,
            self.sketch,
            gate=self.gates.get(number) if number is not None else None,
            started=self.started,
            finished=self.finished,
            in_flight=self.in_flight,
            peak=self.peak,
            cancelled=self.cancelled,
        )

    def factory(self, number: int) -> PoolStub:
        assert number not in self.instances, f"segment {number} was built twice"
        self.instances[number] = self._stub(number)
        return self.instances[number]

    async def run(self, ledger: Any, *, width: int) -> Design:
        artifact = await asyncio.wait_for(
            author_in_segments(
                self.primary,
                DESIGN_SEGMENTS,
                "brief",
                size=2,
                ledger=ledger,
                width=width,
                agent_factory=self.factory,
            ),
            timeout=10,
        )
        assert isinstance(artifact, Design)
        return artifact


# ----------------------------------------------------------------------------------------------------
# batch_dependencies and the waves


def test_batch_dependencies_come_from_the_sketch() -> None:
    """Batch B waits on batch A when a story of B names a story of A; nothing else is an edge."""
    groups = batch(
        [
            skeleton("S1"),
            skeleton("S2", depends_on=("S1",)),  # within batch 1: not an edge
            skeleton("S3", depends_on=("S1",)),  # batch 2 waits on batch 1
            skeleton("S4", depends_on=("S-99",)),  # unknown id: ignored
            skeleton("S5"),  # batch 3 waits on nothing
            skeleton(
                "S6", depends_on=("S3", "S5")
            ),  # S5 is its own batch: not an edge; S3 -> batch 2
        ],
        2,
    )
    assert batch_dependencies(groups) == {1: [], 2: [1], 3: [2]}
    assert schedule_waves({1: [], 2: [1], 3: [2]}) == ([[1], [2], [3]], [])
    assert schedule_waves({1: [], 2: [], 3: [1, 2]}) == ([[1, 2], [3]], [])
    # A cycle: its members are released one per level in document order, and named.
    assert schedule_waves({1: [2], 2: [1], 3: []}) == ([[3], [1], [2]], [1, 2])


# ----------------------------------------------------------------------------------------------------
# the pool


async def test_decoupled_batches_run_concurrently_and_a_dependent_one_waits(tmp_path: Path) -> None:
    """Two batches with no dependency are in flight at the same instant; the third waits for the first.

    Batches 1 and 2 are gated: neither answers until the test opens its gate, so if the engine ran them
    one after the other the second would never start and `wait_for` would time out. Batch 3 (S5 depends
    on S1) must not start before batch 1 has answered.
    """
    sketch = sketch_with(
        skeleton("S1"),
        skeleton("S2"),
        skeleton("S3"),
        skeleton("S4"),
        skeleton("S5", depends_on=("S1",)),
        skeleton("S6"),
    )
    pool = Pool(sketch, gated=(1, 2))
    led, _ = _ledger(tmp_path)
    run = asyncio.ensure_future(pool.run(led, width=10))
    for _ in range(200):
        if sorted(pool.started) == [1, 2]:
            break
        await asyncio.sleep(0.005)
    assert sorted(pool.started) == [
        1,
        2,
    ], f"both decoupled batches should be in flight: {pool.started}"
    assert 3 not in pool.started, "batch 3 depends on batch 1 and must wait"
    pool.gates[2].set()
    for _ in range(200):
        if 2 in pool.finished:
            break
        await asyncio.sleep(0.005)
    await asyncio.sleep(0.02)
    assert 3 not in pool.started, "batch 2 answering does not release batch 3"
    pool.gates[1].set()
    design = await run
    assert [s.id for s in design.stories] == ["S1", "S2", "S3", "S4", "S5", "S6"]
    assert max(pool.peak) >= 2
    assert pool.started.index(3) > len(pool.started) - 2 or pool.finished.index(
        1
    ) < pool.started.index(3)
    events = _events(led, TRACE_NODE)
    by_number = {event["segment"]: event for event in events}
    assert by_number[3]["started_after"] == [1] and by_number[3]["wave"] == 2
    assert by_number[1]["started_after"] == [] and by_number[1]["wave"] == 1
    schedule = _events(led, SCHEDULE_NODE)
    assert schedule[0]["phase"] == SEGMENT_SCHEDULE
    assert schedule[0]["batches"] == 3 and schedule[0]["width"] == 10
    assert schedule[0]["dependencies"] == {"1": [], "2": [], "3": [1]}
    assert schedule[0]["waves"] == [[1, 2], [3]] and schedule[0]["cycle"] == []
    assert schedule[-1]["max_in_flight"] >= 2


async def test_width_one_is_todays_engine_event_for_event(tmp_path: Path) -> None:
    """With `width=1` the batches run in document order on the one agent, as the sequential engine's events read."""
    agent = StubAgent(
        [
            design_sketch("S1", "S2", "S3", "S4", "S5", "S6"),
            _story_details("S1", "S2"),
            _story_details("S3", "S4"),
            _story_details("S5", "S6"),
        ]
    )
    led, _ = _ledger(tmp_path)
    design = await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=2, ledger=led, width=1)
    assert [s.id for s in design.stories] == ["S1", "S2", "S3", "S4", "S5", "S6"]
    assert len(agent.calls) == 4 and all(call.history == [] for call in agent.calls[1:])
    events = _events(led, TRACE_NODE)
    assert [event["segment"] for event in events] == [1, 2, 3]
    assert {event["phase"] for event in events} == {SEGMENT_DONE}
    assert [event["wave"] for event in events] == [1, 1, 1], "three decoupled batches are one level"
    assert all(event["started_after"] == [] for event in events)
    assert _events(led, SCHEDULE_NODE)[0]["width"] == 1


async def test_width_one_keeps_document_order_even_when_the_sketch_declares_dependencies(
    tmp_path: Path,
) -> None:
    """At width 1 `depends_on` is not read: the order is the document's, whatever it says."""
    agent = StubAgent(
        [
            sketch_with(
                skeleton("S1", depends_on=("S3",)), skeleton("S2"), skeleton("S3"), skeleton("S4")
            ),
            _story_details("S1", "S2"),
            _story_details("S3", "S4"),
        ]
    )
    led, _ = _ledger(tmp_path)
    await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=2, ledger=led, width=1)
    assert [event["segment"] for event in _events(led, TRACE_NODE)] == [1, 2]


async def test_assembly_is_identical_whatever_the_completion_order(tmp_path: Path) -> None:
    """Batch 1 answers last; the design is the one the sequential engine assembles."""
    sketch = sketch_with(*(skeleton(f"S{i}") for i in range(1, 7)))
    pool = Pool(sketch, gated=(1,))
    led, _ = _ledger(tmp_path)
    run = asyncio.ensure_future(pool.run(led, width=3))
    for _ in range(200):
        if sorted(pool.finished) == [2, 3]:
            break
        await asyncio.sleep(0.005)
    assert sorted(pool.finished) == [2, 3]
    pool.gates[1].set()
    parallel = await run
    sequential_agent = StubAgent(
        [sketch, _story_details("S1", "S2"), _story_details("S3", "S4"), _story_details("S5", "S6")]
    )
    sequential = await author_in_segments(sequential_agent, DESIGN_SEGMENTS, "brief", size=2)
    assert parallel.model_dump(mode="json") == sequential.model_dump(mode="json")


async def test_each_segment_runs_on_its_own_agent_when_a_factory_is_given(tmp_path: Path) -> None:
    """The primary makes the sketch call only; each batch's event carries its own instance's spend."""
    sketch = sketch_with(*(skeleton(f"S{i}") for i in range(1, 7)))
    pool = Pool(sketch)
    led, _ = _ledger(tmp_path)
    await pool.run(led, width=10)
    assert pool.primary.calls == [DesignSketch]
    assert sorted(pool.instances) == [1, 2, 3]
    assert all(stub.calls == [StoryDetails] for stub in pool.instances.values())
    events = _events(led, TRACE_NODE)
    assert [event["output_tokens"] for event in events] == [
        100,
        100,
        100,
    ], "a segment's spend is its own instance's counters, not a difference on the primary"


async def test_a_cycle_is_released_in_document_order_with_a_finding(tmp_path: Path) -> None:
    """Batches 1 and 2 depend on each other: batch 1 is released first, batch 2 follows; the schedule says so."""
    sketch = sketch_with(
        skeleton("S1", depends_on=("S3",)),
        skeleton("S2"),
        skeleton("S3", depends_on=("S1",)),
        skeleton("S4"),
    )
    pool = Pool(sketch)
    led, _ = _ledger(tmp_path)
    design = await pool.run(led, width=10)
    assert [s.id for s in design.stories] == ["S1", "S2", "S3", "S4"]
    assert pool.started == [1, 2], "released in document order, one at a time"
    schedule = _events(led, SCHEDULE_NODE)[0]
    assert schedule["cycle"] == [1, 2] and schedule["waves"] == [[1], [2]]


async def test_a_failed_segment_cancels_its_peers_and_raises(tmp_path: Path) -> None:
    """One batch failing ends the pool: the still-running peer is cancelled and the failure propagates."""
    sketch = sketch_with(*(skeleton(f"S{i}") for i in range(1, 5)))
    pool = Pool(sketch, gated=(2,))

    class Failing(PoolStub):
        async def invoke_async(self, *a: Any, **k: Any) -> Any:
            raise RuntimeError("Bedrock said no")

    original = pool.factory

    def factory(number: int) -> PoolStub:
        if number == 1:
            stub = Failing(1, sketch, gate=None, started=[], finished=[], in_flight=[], peak=[])
            pool.instances[1] = stub
            return stub
        return original(number)

    led, _ = _ledger(tmp_path)
    with pytest.raises(RuntimeError, match="Bedrock said no"):
        await asyncio.wait_for(
            author_in_segments(
                pool.primary,
                DESIGN_SEGMENTS,
                "brief",
                size=2,
                ledger=led,
                width=2,
                agent_factory=factory,
            ),
            timeout=10,
        )
    assert pool.in_flight == [] and pool.cancelled == [
        2
    ], "the gated peer was cancelled, not left running"


# ----------------------------------------------------------------------------------------------------
# the wrapper: the design fans out, the plan does not


async def test_the_plan_side_stays_sequential(tmp_path: Path) -> None:
    settings = Settings.from_env({"LOREKEEPER_PYTHON": "/tmp/py", SEGMENT_WIDTH_ENV: "10"})
    plan_agent = StubAgent(
        [
            plan_sketch(
                task_skeleton("T1", "S1"), task_skeleton("T2", "S1"), task_skeleton("T3", "S2")
            ),
        ]
    )
    # The plan stub answers each batch with its own task details; two batches (S1's two, S2's one).
    from autonomous_agent.nodes.segments import TaskDetails
    from tests.unit.test_task_gate import task

    plan_agent.answers += [
        TaskDetails(tasks=[task("T1", steps=[]), task("T2", steps=[])]),
        TaskDetails(tasks=[task("T3", steps=[])]),
    ]
    led, _ = _ledger(tmp_path)
    node = build_segmented_developer(plan_agent, led, settings)
    assert node.width == 1 and node.agent_factory is None
    await node.invoke_async("the design", {})
    assert _events(led, SCHEDULE_NODE)[0]["width"] == 1


async def test_the_segmented_architect_passes_the_width_and_the_factory(tmp_path: Path) -> None:
    settings = Settings.from_env({"LOREKEEPER_PYTHON": "/tmp/py", SEGMENT_WIDTH_ENV: "4"})
    sketch = sketch_with(*(skeleton(f"S{i}") for i in range(1, 5)))
    pool = Pool(sketch)
    led, _ = _ledger(tmp_path)
    node = build_segmented_architect(pool.primary, led, settings, factory=pool.factory)
    assert node.width == 4 and node.agent_factory == pool.factory
    result = await node.invoke_async("brief", {})
    assert _events(led, SCHEDULE_NODE)[0]["width"] == 4
    assert sorted(pool.instances) == [1, 2]
    assert (
        result.accumulated_usage["outputTokens"] == 300
    ), "the node's usage sums the primary's sketch call and every segment instance's call"


# ----------------------------------------------------------------------------------------------------
# One Architect per in-flight segment, and the wiring that hands the factory to the node


def test_the_factory_builds_an_architect_per_segment_number(tmp_path: Path) -> None:
    """`build_roles` exposes `architect_segment_factory(number)`: the Architect's prompt, tools and
    guardrail, on an instance of its own with its own model and retry, recording under the segment label.
    """
    from strands.hooks import BeforeToolCallEvent

    from autonomous_agent.activity import RoleActivityRecorder
    from autonomous_agent.ledger import new_run
    from autonomous_agent.roles.factory import build_roles
    from tests.unit.test_roles import _hook_providers
    from tests.unit.test_roles import _settings as roles_settings

    settings = roles_settings(tmp_path)
    ledger = new_run(settings, "r1")
    roles = build_roles(settings, lorekeeper_tools=[], ledger=ledger, require_sandbox=False)
    factory = roles.architect_segment_factory
    assert callable(factory)
    one, two = factory(1), factory(2)
    assert one is not two and one is not roles.architect_design
    assert one.name == "architect_design[segment-1]" and two.name == "architect_design[segment-2]"
    assert set(one.tool_names) == set(roles.architect_design.tool_names)
    assert one.system_prompt == roles.architect_design.system_prompt
    assert one.model is not roles.architect_design.model and one.model is not two.model
    assert one._retry_strategy is not roles.architect_design._retry_strategy
    recorders = _hook_providers(one, BeforeToolCallEvent, RoleActivityRecorder)
    assert [recorder.role for recorder in recorders] == ["architect_design[segment-1]"]


def test_build_graph_hands_the_factory_to_the_segmented_architect(tmp_path: Path) -> None:
    from autonomous_agent.graph import RoleNodes, build_graph
    from autonomous_agent.ledger import new_run
    from autonomous_agent.nodes.segments import SegmentedAuthor
    from tests.unit.test_graph_shape import _settings as graph_settings
    from tests.unit.test_graph_shape import _stub

    settings = graph_settings(tmp_path)
    ledger = new_run(settings, "r1")

    def factory(number: int) -> Any:
        return _stub(f"architect_design[segment-{number}]")

    roles = RoleNodes(
        business=_stub("business"),
        architect_design=_stub("architect_design"),
        developer=_stub("developer"),
        architect_segment_factory=factory,
    )
    graph = build_graph(roles, ledger, settings)
    node = graph.nodes["architect_design"].executor
    assert isinstance(node, SegmentedAuthor)
    assert node.agent_factory is factory and node.width == settings.segment_width
    assert node.role is roles.architect_design
