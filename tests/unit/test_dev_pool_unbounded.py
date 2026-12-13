"""The Developer pool under `agentcore`: no slot check.

`DevPool._run` reads `Settings.developer_concurrency`: `None` under `agent_backend = "agentcore"`
means **no slot check** - every ready, write-set-disjoint, P0-gated story starts in the first pass and a
later-ready story starts the moment it is ready - and the fan-out record's `max_concurrent` carries the
word `unbounded` (`config.UNBOUNDED`), never a number, on that path. The `docker` backend keeps its
integer cap and its integer record. `flow_facts` passes the word through and `abx_flow` renders it as
text, without arithmetic, for the fan-out's `max_concurrent` and the research dispatch's `cap` alike.

**Every child here is a stand-in that parks on an event**, counting itself in and out of a shared tally:
"all twelve were in flight before any finished" is a measurement, not a reading of the source. No model,
no container, no network, no paid run. The ordering tests reuse `test_dev_pool_node`'s `Pool`, whose
children record their own entry and exit, for the same reason.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent import project_config
from autonomous_agent.config import BACKEND_AGENTCORE, BACKEND_DOCKER, UNBOUNDED, Settings
from autonomous_agent.harness import abx_flow, flow_facts
from autonomous_agent.nodes.dev_pool import WAVE_LIMIT, DevPool
from tests.unit.test_design_gate import design as design_of
from tests.unit.test_design_gate import story as story_of
from tests.unit.test_dev_pool_node import Pool, Result, fan_out_of, node_input, plan_for, writes

pytestmark = pytest.mark.unit


# --- the harness --------------------------------------------------------------------------------


def _settings(backend: str, cap: int = 4) -> Settings:
    """A `Settings` on `backend` with the cap and nothing else - segmenting off, so a child is one call.
    Under agentcore the cap is the project file's scope value, 0 = unbounded.
    """
    if backend == BACKEND_AGENTCORE:
        cap = project_config.default("max_concurrent_developers", "agentcore")
    return Settings(
        lorekeeper_python=Path("/x"),
        max_concurrent_developers=cap,
        segment_authoring=False,
        agent_backend=backend,
    )


def _p0(story: Any) -> Any:
    return story.model_copy(update={"priority": "P0"})


class Tally:
    """How many parked children are in flight right now, the most there ever were, and how many have
    finished - so a child can record whether anything had finished when it entered."""

    def __init__(self, expect: int) -> None:
        self.expect = expect
        self.live = 0
        self.peak = 0
        self.finished = 0
        self.release = asyncio.Event()


class ParkedChild:
    """A Developer stand-in that enters the tally and parks until `expect` children are in flight at
    once - or for 0.2 s, so a pool narrower than `expect` still finishes - then returns its plan."""

    def __init__(self, story: str, tally: Tally) -> None:
        self.story = story
        self.name = f"developer[{story}]"
        self.tally = tally
        self.event_loop_metrics = SimpleNamespace(accumulated_usage=None)
        #: How many children had already finished when this one entered: 0 for every child means that
        #: every child was in flight before any finished.
        self.finished_before_entry: int | None = None

    async def invoke_async(
        self, prompt: Any = None, *, invocation_state: dict[str, Any] | None = None, **kwargs: Any
    ) -> Any:
        if invocation_state is not None:
            invocation_state["agent"] = self
        tally = self.tally
        tally.live += 1
        tally.peak = max(tally.peak, tally.live)
        self.finished_before_entry = tally.finished
        if tally.live >= tally.expect:
            tally.release.set()
        try:
            try:
                await asyncio.wait_for(tally.release.wait(), 0.2)
            except TimeoutError:
                pass
        finally:
            tally.live -= 1
            tally.finished += 1
        return Result(plan_for(self.story))


class Parking:
    """A `build_child` callable handing out `ParkedChild`ren over one tally."""

    def __init__(self, expect: int) -> None:
        self.tally = Tally(expect)
        self.children: dict[str, ParkedChild] = {}

    def __call__(self, story: str, writes_under: Any = None) -> ParkedChild:
        child = ParkedChild(story, self.tally)
        self.children[story] = child
        return child


TWELVE = [f"S{i}" for i in range(1, 13)]


def _twelve_disjoint() -> list[Any]:
    """Twelve dependency-free stories, each writing under its own path - more than `WAVE_LIMIT` (10)
    and more than the settings' cap (4), so neither width can hide behind the other."""
    assert len(TWELVE) > WAVE_LIMIT > 4
    return [writes(story_of(sid), f"src/{sid}") for sid in TWELVE]


# --- the dev pool -------------------------------------------------------------------------------


async def test_every_disjoint_ready_story_starts_in_the_first_pass_under_agentcore() -> None:
    """Twelve disjoint stories, agentcore settings with a (not applied) cap of 4: all twelve are in
    flight before any finishes; the record reads `max_concurrent == "unbounded"`, `wave` holds all
    twelve, `tail` is empty, and no finding speaks of a cap being reached."""
    parking = Parking(expect=12)
    node = DevPool(parking, None, settings=_settings(BACKEND_AGENTCORE, cap=4))

    result = await node.invoke_async(node_input(design_of(*_twelve_disjoint())))

    assert parking.tally.peak == 12, "every story in flight at once"
    finished_before = {sid: c.finished_before_entry for sid, c in parking.children.items()}
    assert finished_before == dict.fromkeys(TWELVE, 0), "every child entered before any finished"
    record = fan_out_of(result)
    assert record["max_concurrent"] == UNBOUNDED == "unbounded"
    assert isinstance(record["max_concurrent"], str), "a word, never a number"
    assert record["wave"] == TWELVE, "the first pass is the whole backlog"
    assert record["tail"] == []
    assert record["wave_limit"] == WAVE_LIMIT, "the constant is still recorded, as the default"
    assert record["complete"] is True
    assert not any("cap of" in f for f in record["findings"]), record["findings"]


async def test_the_docker_cap_still_bounds_the_wave() -> None:
    """The same twelve under docker settings with a cap of 4: never more than four in flight, the
    record reads the integer 4, the first pass is four wide and the rest started as slots freed."""
    parking = Parking(expect=4)
    node = DevPool(parking, None, settings=_settings(BACKEND_DOCKER, cap=4))

    result = await node.invoke_async(node_input(design_of(*_twelve_disjoint())))

    assert parking.tally.peak == 4, "at most four in flight, and four were measured"
    assert sorted(parking.children) == sorted(TWELVE), "every story was still built"
    record = fan_out_of(result)
    assert record["max_concurrent"] == 4
    assert isinstance(record["max_concurrent"], int)
    assert record["wave"] == TWELVE[:4], "the first pass is the cap wide"
    assert sorted(record["tail"]) == sorted(TWELVE[4:])
    assert any("the cap of 4 was reached" in f for f in record["findings"]), record["findings"]


async def test_the_write_set_and_p0_gates_still_hold_when_unbounded() -> None:
    """Width is the only thing `agentcore` removes. Two stories overlapping in `writes_under`: the
    second waits for the first, while the unrelated third runs beside the first. A P1 story waits for
    the P0 one. The demoted-story finding names the width that applied as `unbounded`, not a number.
    """
    overlapping = (
        writes(story_of("S1"), "src/a"),
        writes(story_of("S2"), "src/a/deep"),
        writes(story_of("S3"), "src/b"),
    )
    pool = Pool(plans={sid: plan_for(sid) for sid in ("S1", "S2", "S3")}, steps={"S3": 8})
    node = DevPool(pool, None, settings=_settings(BACKEND_AGENTCORE))
    result = await node.invoke_async(node_input(design_of(*overlapping)))
    assert not pool.together("S1", "S2"), pool.order()
    assert pool.together("S1", "S3"), pool.order()
    record = fan_out_of(result)
    assert record["max_concurrent"] == UNBOUNDED
    assert record["wave"] == ["S1", "S3"] and record["tail"] == ["S2"]
    assert record["complete"] is True
    demoted = [f for f in record["findings"] if "did not start in the first round" in f]
    assert len(demoted) == 1, record["findings"]
    assert "width unbounded (agentcore)" in demoted[0], demoted[0]
    assert "cap of" not in demoted[0], demoted[0]

    p0_first = (
        writes(_p0(story_of("S1")), "src/a"),
        writes(story_of("S2"), "src/b"),
        writes(story_of("S3"), "src/c"),
    )
    pool = Pool(plans={sid: plan_for(sid) for sid in ("S1", "S2", "S3")})
    node = DevPool(pool, None, settings=_settings(BACKEND_AGENTCORE))
    result = await node.invoke_async(node_input(design_of(*p0_first)))
    assert pool.order() == ["enter:S1", "exit:S1", "enter:S2", "enter:S3", "exit:S2", "exit:S3"]
    record = fan_out_of(result)
    assert record["max_concurrent"] == UNBOUNDED
    assert record["wave"] == ["S1"] and record["tail"] == ["S2", "S3"]
    assert record["complete"] is True


# --- the flow document --------------------------------------------------------------------------


def _unbounded_record() -> dict[str, Any]:
    return {
        "assigned": TWELVE,
        "declared": 12,
        "wave": TWELVE,
        "tail": [],
        "wave_limit": WAVE_LIMIT,
        "max_concurrent": UNBOUNDED,
        "failed": [],
        "attempts": {sid: 1 for sid in TWELVE},
        "stopped": False,
        "produced": TWELVE,
        "demoted": [],
        "missing": [],
        "complete": True,
        "findings": [],
    }


def test_the_unbounded_record_renders_in_the_flow_document(tmp_path: Path) -> None:
    """`flow_facts._fan_out_facts` keeps the word; `abx_flow` renders the fan-out's `max_concurrent`
    and the research dispatch's `cap` as the word - no `—`, no arithmetic, no raise - and an integer
    renders as a number."""
    facts = flow_facts._fan_out_facts(_unbounded_record())
    assert facts is not None
    assert facts["max_concurrent"] == UNBOUNDED and isinstance(facts["max_concurrent"], str)
    assert facts["wave"] == TWELVE and facts["tail"] == []

    # The pure renderers of the two widths.
    assert abx_flow._width_text(UNBOUNDED) == "unbounded"
    assert abx_flow._width_text(10) == "10"
    assert abx_flow._width_text(None) == abx_flow.BLANK
    unbounded_line = abx_flow._fan_out_width(_unbounded_record())
    assert unbounded_line is not None and "unbounded" in unbounded_line
    bounded_line = abx_flow._fan_out_width({**_unbounded_record(), "max_concurrent": 10})
    assert bounded_line is not None and "10" in bounded_line and "unbounded" not in bounded_line
    assert abx_flow._fan_out_width({"wave": TWELVE}) is None, "no width recorded, no line"

    # The research dispatch's `cap` survives `_summarise_trace` as the word.
    summary = abx_flow._summarise_trace(
        [
            {
                "node": "research",
                "phase": "dispatch",
                "role": "business",
                "dispatch": 1,
                "jobs": 12,
                "cap": UNBOUNDED,
                "retries": 0,
                "timeout_s": 300,
            }
        ]
    )
    assert len(summary.research) == 1 and summary.research[0].cap == UNBOUNDED
    bounded = abx_flow._summarise_trace(
        [{"node": "research", "phase": "dispatch", "role": "business", "dispatch": 1, "cap": 10}]
    )
    assert bounded.research[0].cap == 10 and isinstance(bounded.research[0].cap, int)

    # End to end: a run directory whose trace carries both words renders a document that says them.
    run = tmp_path / "benchmark-demo-31102026T1200"
    aa_run = run / "aa-runs" / "demo-x-1"
    aa_run.mkdir(parents=True)
    (run / "run-meta.json").write_text(
        json.dumps({"started_at": 1793448000.0, "task": "demo", "arms": ["x"], "model": "m"}),
        encoding="utf-8",
    )
    events: list[dict[str, Any]] = [
        {"ts": 1793448010.0, "node": "model", "phase": "call", "role": "business"},
        {
            "ts": 1793448020.0,
            "node": "research",
            "phase": "dispatch",
            "role": "business",
            "dispatch": 1,
            "jobs": 12,
            "cap": UNBOUNDED,
            "retries": 0,
            "timeout_s": 300,
        },
        {
            "ts": 1793448080.0,
            "node": "research",
            "phase": "done",
            "role": "business",
            "dispatch": 1,
            "done": 12,
            "failed": 0,
            "not_started": 0,
            "stopped": False,
            "elapsed_s": 60.0,
        },
        *(
            {"ts": 1793448100.0 + i, "node": "model", "phase": "call", "role": f"developer[{sid}]"}
            for i, sid in enumerate(TWELVE)
        ),
        {"ts": 1793448200.0, "node": "developer", "phase": "fanout", **_unbounded_record()},
    ]
    (aa_run / "trace.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in events), encoding="utf-8"
    )

    text = abx_flow.render(abx_flow.collect(run))

    research_lines = [ln for ln in text.splitlines() if "cap " in ln and "jobs" in ln]
    assert research_lines, text
    assert all("cap unbounded" in ln for ln in research_lines), research_lines
    assert not any("cap —" in ln for ln in research_lines), research_lines
    width_lines = [ln for ln in text.splitlines() if "width unbounded" in ln]
    assert width_lines, "the fan-out's width is rendered as the word"
