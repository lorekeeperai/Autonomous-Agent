"""*Parallel Architect detail segments*, end to end.

One test, nine numbered groups; the engine groups
reuse the stand-ins of `tests/unit/test_parallel_architect_detail_segments.py` (no model, no Bedrock, no
docker), the last group reads the four documents.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent import agent_main
from autonomous_agent.config import DEFAULT_MAX_CONCURRENT_DEVELOPERS, SEGMENT_WIDTH_ENV, Settings
from autonomous_agent.nodes import segments as segments_module
from autonomous_agent.nodes.segments import (
    DESIGN_SEGMENTS,
    SCHEDULE_NODE,
    SEGMENT_DONE,
    TRACE_NODE,
    DesignSketch,
    StoryDetails,
    author_in_segments,
    build_segmented_developer,
    schedule_waves,
)
from autonomous_agent.roles import factory as factory_module
from tests.unit.test_parallel_architect_detail_segments import Pool, _events, sketch_with
from tests.unit.test_segments import StubAgent, _story_details, design_sketch, skeleton
from tests.unit.test_task_gate import _ledger

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]


async def _gated_run(tmp_path: Path) -> tuple[Pool, Any]:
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
    return pool, (run, led)


async def test_exit_criteria_parallel_architect_detail_segments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # (1) decoupled batches provably concurrent; a dependent batch never early
    pool, (run, led) = await _gated_run(tmp_path / "one")
    assert sorted(pool.started) == [1, 2] and 3 not in pool.started
    pool.gates[2].set()
    await asyncio.sleep(0.02)
    assert 3 not in pool.started
    pool.gates[1].set()
    design = await run
    assert [s.id for s in design.stories] == ["S1", "S2", "S3", "S4", "S5", "S6"]
    assert max(pool.peak) >= 2
    by_number = {e["segment"]: e for e in _events(led, TRACE_NODE)}
    assert by_number[3]["started_after"] == [1] and by_number[3]["wave"] == 2
    schedule = _events(led, SCHEDULE_NODE)
    assert schedule[0]["waves"] == [[1, 2], [3]] and schedule[-1]["max_in_flight"] >= 2

    # (2) width 1 reproduces the recorded call order and event sequence
    agent = StubAgent(
        [
            design_sketch("S1", "S2", "S3", "S4"),
            _story_details("S1", "S2"),
            _story_details("S3", "S4"),
        ]
    )
    led2, _ = _ledger(tmp_path / "two")
    await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=2, ledger=led2, width=1)
    assert [c.output_model for c in agent.calls] == [DesignSketch, StoryDetails, StoryDetails]
    events = _events(led2, TRACE_NODE)
    assert [(e["segment"], e["phase"]) for e in events] == [(1, SEGMENT_DONE), (2, SEGMENT_DONE)]

    # (3) assembly identical under reversed completion
    sketch = sketch_with(*(skeleton(f"S{i}") for i in range(1, 7)))
    late = Pool(sketch, gated=(1,))
    led3, _ = _ledger(tmp_path / "three")
    run3 = asyncio.ensure_future(late.run(led3, width=3))
    for _ in range(200):
        if sorted(late.finished) == [2, 3]:
            break
        await asyncio.sleep(0.005)
    late.gates[1].set()
    parallel = await run3
    sequential = await author_in_segments(
        StubAgent(
            [
                sketch,
                _story_details("S1", "S2"),
                _story_details("S3", "S4"),
                _story_details("S5", "S6"),
            ]
        ),
        DESIGN_SEGMENTS,
        "brief",
        size=2,
    )
    assert parallel.model_dump(mode="json") == sequential.model_dump(mode="json")

    # (4) per-instance agents and exact per-segment spend
    own = Pool(sketch)
    led4, _ = _ledger(tmp_path / "four")
    await own.run(led4, width=10)
    assert own.primary.calls == [DesignSketch] and sorted(own.instances) == [1, 2, 3]
    assert [e["output_tokens"] for e in _events(led4, TRACE_NODE)] == [100, 100, 100]

    # (5) a cycle is released in document order with its finding
    assert schedule_waves({1: [2], 2: [1], 3: []}) == ([[3], [1], [2]], [1, 2])
    cyclic = Pool(
        sketch_with(
            skeleton("S1", depends_on=("S3",)),
            skeleton("S2"),
            skeleton("S3", depends_on=("S1",)),
            skeleton("S4"),
        )
    )
    led5, _ = _ledger(tmp_path / "five")
    await cyclic.run(led5, width=10)
    assert cyclic.started == [1, 2] and _events(led5, SCHEDULE_NODE)[0]["cycle"] == [1, 2]

    # (6) the setting: default is the fan-out cap, parses, refuses 0 and a bool
    base = {"LOREKEEPER_PYTHON": "/tmp/py", "AA_CONFIG": str(tmp_path / "no-such.toml")}
    assert Settings.from_env(base).segment_width == DEFAULT_MAX_CONCURRENT_DEVELOPERS == 10
    assert Settings.from_env({**base, SEGMENT_WIDTH_ENV: "3"}).segment_width == 3
    for raw in ("0", "true"):
        with pytest.raises(ValueError, match=SEGMENT_WIDTH_ENV):
            Settings.from_env({**base, SEGMENT_WIDTH_ENV: raw})

    # (7) the plan side stays sequential
    settings = Settings.from_env({"LOREKEEPER_PYTHON": "/tmp/py", SEGMENT_WIDTH_ENV: "10"})
    node = build_segmented_developer(StubAgent([]), _ledger(tmp_path / "seven")[0], settings)
    assert node.width == 1 and node.agent_factory is None

    # (8) run_agent hands the factory and the width through (the seams, without a launch)
    seen: dict[str, Any] = {}

    async def fake(agent: Any, segments: Any, task: Any, **kwargs: Any) -> Any:
        seen.update(kwargs)
        raise RuntimeError("stop here")

    monkeypatch.setattr(agent_main, "author_in_segments", fake)
    spec = SimpleNamespace(kind="role", role="architect_design")
    from autonomous_agent.agent_protocol import KIND_ROLE, AgentSpec

    spec = AgentSpec(kind=KIND_ROLE, role="architect_design", label="architect_design")
    settings8 = Settings.from_env({"LOREKEEPER_PYTHON": "/tmp/py", SEGMENT_WIDTH_ENV: "5"})
    with pytest.raises(RuntimeError, match="stop here"):
        await agent_main.author(object(), spec, [], settings8, {}, agent_factory=lambda n: n)
    assert seen["width"] == 5 and seen["agent_factory"] is not None
    roles = SimpleNamespace(architect_design=object(), architect_segment_factory=lambda n: n)
    _, factory = agent_main.build_agent_and_factory(
        spec, settings8, [], {}, roles_builder=lambda s, **kw: roles
    )
    assert factory is roles.architect_segment_factory

    # (9) the documents name the setting, and the images-rebuild sentence
    readme = (ROOT / "README.md").read_text()
    assert "`AA_SEGMENT_WIDTH`" in readme
    assert "dependency-ordered" in readme, "the segmentation paragraph names the pool"
    architecture = (ROOT / "docs" / "architecture.md").read_text()
    assert "segment_width" in architecture and "architect_design[segment-" in architecture
    gotchas = (ROOT / "docs" / "gotchas.md").read_text()
    assert "segment_width" in gotchas and "images" in gotchas.split("segment_width", 1)[1][:2000]
    for module in (segments_module, factory_module, agent_main):
        assert "Parallel Architect detail segments" in (module.__doc__ or ""), module.__name__
