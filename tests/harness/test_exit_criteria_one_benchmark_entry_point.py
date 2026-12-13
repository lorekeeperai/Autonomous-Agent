"""One entry point, end to end.

One test, four numbered groups:

1. the one entry point carries `--trials` (default 1), the two arm-X ceilings, and `--run-id` says it
   is the resume key;
2. the verdict line is printed through `run_stopped.verdict_text`;
3. the statistics render only at n > 1, and a `budget_stopped` row alone is not a failed trial;
4. the caps are parsed but not applied under `agentcore`: `Settings`, `concurrency_gate`,
   `width_label`, and a `DevPool` driven with stand-in children starts every disjoint ready story at once and
   records the word `unbounded` where the number stood, while `docker` keeps its cap.

**Every child here is a stand-in that parks on an event**, counting itself in and out of a shared tally, so
"all twelve were in flight before any finished" is a measurement, not a reading of the source. No model, no
container, no network, no paid run.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from strands.multiagent.base import MultiAgentResult

from autonomous_agent.config import (
    AGENT_BACKEND_ENV,
    BACKEND_AGENTCORE,
    BACKEND_DOCKER,
    MAX_CONCURRENT_DEVELOPERS_ENV,
    SEGMENT_AUTHORING_ENV,
    UNBOUNDED,
    Settings,
    width_label,
)
from autonomous_agent.contracts import Design, Task, TaskPlan, UserStory
from autonomous_agent.dispatcher import Unbounded, concurrency_gate
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.abx_harness import BUDGET_STOPPED_STATUS
from autonomous_agent.harness.arm_run import (
    EXIT_OK,
    EXIT_TRIAL_FAILED,
    build_parser,
    exit_code_for,
    trials_from_outcomes,
)
from autonomous_agent.nodes.design_gate import DESIGN_KEY
from autonomous_agent.nodes.dev_pool import DEVELOPER_NODE, FAN_OUT_KEY, WAVE_LIMIT, DevPool
from autonomous_agent.nodes.req_gate import REQUIREMENTS_KEY
from tests.harness.test_benchmark_statistics import (
    BLOCK_HEADING,
    PORTED_SECTIONS,
    _block,
    _render,
    _row,
    _section,
    _trial,
)
from tests.harness.test_benchmark_trials import HEADINGS_AT_N_1, _outcome
from tests.harness.test_benchmark_trials import _row as _journal_row
from tests.unit.test_design_gate import BLAST_RADIUS, GUIDANCE, design, story

# --- group (4)'s stand-ins ------------------------------------------------------------------------


def _env(tmp_path: Path, backend: str, cap: int | None = None) -> dict[str, str]:
    """Both configuration sources pinned, so the checkout's own `autonomous_agent.toml` decides nothing;
    segmenting off, so a stand-in child is one call."""
    return {
        "LOREKEEPER_PYTHON": "/tmp/py",
        "AA_CONFIG": str(tmp_path / "absent.toml"),
        "AA_RUNS_DIR": str(tmp_path / "runs"),
        "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
        "AA_AUTHORITY_MODEL": "a-model",
        "AA_IMPLEMENTER_MODEL": "i-model",
        AGENT_BACKEND_ENV: backend,
        **({} if cap is None else {MAX_CONCURRENT_DEVELOPERS_ENV: str(cap)}),
        SEGMENT_AUTHORING_ENV: "false",
    }


class Tally:
    """How many parked children are in flight right now, the most there ever were, and how many have
    finished - so a child can record whether anything had finished when it entered."""

    def __init__(self, expect: int) -> None:
        self.expect = expect
        self.live = 0
        self.peak = 0
        self.finished = 0
        self.release = asyncio.Event()


class Result:
    """Just enough of `AgentResult`: the validated artifact, and the prose beside it."""

    def __init__(self, plan: TaskPlan) -> None:
        self.structured_output = plan
        self.message = {"role": "assistant", "content": [{"text": ""}]}


class ParkedChild:
    """A Developer stand-in that enters the tally and parks until `expect` children are in flight at
    once - or for 0.2 s, so a pool narrower than `expect` still finishes - then returns its plan."""

    def __init__(self, story_id: str, tally: Tally) -> None:
        self.story_id = story_id
        self.name = f"developer[{story_id}]"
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
        return Result(_plan_for(self.story_id))


class Parking:
    """A `build_child` callable handing out `ParkedChild`ren over one tally."""

    def __init__(self, expect: int) -> None:
        self.tally = Tally(expect)
        self.children: dict[str, ParkedChild] = {}

    def __call__(self, story_id: str, writes_under: Any = None) -> ParkedChild:
        child = ParkedChild(story_id, self.tally)
        self.children[story_id] = child
        return child


TWELVE = [f"S{i}" for i in range(1, 13)]


def _plan_for(story_id: str) -> TaskPlan:
    """One story's plan: one task citing that story and the requirement the fixtures use."""
    return TaskPlan(
        markdown=f"# Plan for {story_id}\n\n## Tasks\n\n- [ ] 1.\n",
        tasks=[
            Task(
                id="1",
                title="do 1",
                requirement_ids=["R-1"],
                story_ids=[story_id],
                steps=["s"],
            )
        ],
        guidance=GUIDANCE,
        blast_radius=BLAST_RADIUS,
    )


def _writes(user_story: UserStory, *paths: str) -> UserStory:
    return user_story.model_copy(update={"writes_under": list(paths)})


def _twelve_disjoint() -> Design:
    """Twelve dependency-free stories, each writing under its own path - more than `WAVE_LIMIT` (10)
    and more than the cap given (2), so neither width can hide behind the other."""
    assert len(TWELVE) > WAVE_LIMIT > 2
    return design(*(_writes(story(sid), f"src/{sid}") for sid in TWELVE))


def _node_input(a_design: Design) -> list[dict[str, str]]:
    """The four content blocks `Graph._build_node_input` hands the `developer` node (reproduced from
    `strands/multiagent/graph.py`, as `tests/unit/test_dev_pool_node.node_input` spells them)."""
    payload = {
        DESIGN_KEY: a_design.model_dump(mode="json"),
        REQUIREMENTS_KEY: [
            {"id": "R-1", "statement": "the system shall R-1", "acceptance_criteria": ["R-1.1 so"]}
        ],
    }
    return [
        {"text": "Original Task: build it"},
        {"text": "\nInputs from previous nodes:"},
        {"text": "\nFrom design_gate:"},
        {"text": f"  - Agent: {json.dumps(payload, indent=2)}\n"},
    ]


def _fan_out_of(result: MultiAgentResult) -> dict[str, Any]:
    """The fan-out record out of the one `developer` result's text."""
    assert list(result.results) == [DEVELOPER_NODE], list(result.results)
    agent_results = result.results[DEVELOPER_NODE].get_agent_results()
    assert len(agent_results) == 1, len(agent_results)
    text = str(agent_results[0])
    payload = json.JSONDecoder().raw_decode(text, text.index("{"))[0]
    return dict(payload[FAN_OUT_KEY])


async def _drive_pool(settings: Settings, expect: int) -> tuple[Parking, dict[str, Any]]:
    parking = Parking(expect)
    node = DevPool(parking, None, settings=settings)
    result = await node.invoke_async(_node_input(_twelve_disjoint()))
    return parking, _fan_out_of(result)


async def _admitted_at_once(entrants: int) -> int:
    """How many of `entrants` coroutines `concurrency_gate(None)` holds inside at the same time."""
    gate = concurrency_gate(None)
    assert isinstance(gate, Unbounded)
    inside: list[int] = []
    hold = asyncio.Event()

    async def enter(n: int) -> None:
        async with gate:
            inside.append(n)
            await hold.wait()

    tasks = [asyncio.ensure_future(enter(n)) for n in range(entrants)]
    for _ in range(3):
        await asyncio.sleep(0)
    admitted = len(inside)
    hold.set()
    await asyncio.wait_for(asyncio.gather(*tasks), 1.0)
    return admitted


# --- the test -------------------------------------------------------------------------------------


def test_exit_criteria_one_benchmark_entry_point(tmp_path: Path) -> None:
    # (1) the flags on the one parser: `--trials` defaults to 1, the two arm-X ceilings parse to
    # floats and default to no ceiling, and `--run-id`'s help names it the resume key.
    parser = build_parser()
    plain = parser.parse_args([])
    assert plain.trials == 1
    assert plain.arm_x_budget_usd is None and plain.arm_x_trial_budget_usd is None
    assert plain.run_id is None
    flagged = parser.parse_args(
        [
            "--trials",
            "3",
            "--arm-x-budget-usd",
            "50",
            "--arm-x-trial-budget-usd",
            "20",
            "--run-id",
            "r",
        ]
    )
    assert flagged.trials == 3
    assert flagged.arm_x_budget_usd == 50.0 and flagged.arm_x_trial_budget_usd == 20.0
    assert flagged.run_id == "r"
    run_id_help = next(a.help or "" for a in parser._actions if "--run-id" in a.option_strings)
    assert "resume key" in run_id_help, run_id_help

    # (2) the verdict line printed at the end of a run goes through the one renderer.
    source = Path(abx_benchmark.__file__).read_text(encoding="utf-8")
    assert "print(run_stopped.verdict_text(verdict)" in source
    assert "smoke test: {verdict}" not in source

    # (3) the statistics: one trial per arm renders the plain headings and no block; two trials for
    # one arm render the block with the aggregate and ratio tables. A `budget_stopped` row alone is
    # a disclosed stop, not a failed trial.
    one = _render(tmp_path / "one", [_trial("b", 1), _trial("x", 1)])
    assert BLOCK_HEADING not in one
    assert [ln for ln in one.splitlines() if ln.startswith("## ")] == HEADINGS_AT_N_1
    two = _render(
        tmp_path / "two",
        [
            _trial("a", 1, wall_clock_s=100.0),
            _trial("a", 2, wall_clock_s=140.0),
            _trial("b", 1, input_tokens=2_000_000),
        ],
    )
    assert two.count(BLOCK_HEADING) == 1
    block = _block(two)
    aggregate = _section(block, PORTED_SECTIONS[3])
    assert _row(aggregate, "| trials scored |").strip().strip("|").split("|")[1:] == [" 2 ", " 1 "]
    ratios = _section(block, PORTED_SECTIONS[4])
    assert "×" in _row(ratios, "| arm B ÷ arm A |")
    assert "| arm X ÷ arm B |" in ratios
    assert "arm X ÷ arm A" not in block, "never X ÷ A"
    alone = {"x": _outcome("x", [_journal_row("x", 1, BUDGET_STOPPED_STATUS)])}
    assert exit_code_for(("x",), trials_from_outcomes(alone), alone) == EXIT_OK
    failed = {"x": _outcome("x", [_journal_row("x", 1, "error")])}
    assert exit_code_for(("x",), trials_from_outcomes(failed), failed) == EXIT_TRIAL_FAILED

    # (4) unbounded under agentcore, the cap on docker. The width is a scoped setting: the project
    # file's `[agentcore] max_concurrent_developers = 0` is the default there and a cap the operator
    # names applies on either backend.
    assert (
        Settings.from_env(_env(tmp_path / "capped", BACKEND_AGENTCORE, cap=2)).developer_concurrency
        == 2
    )
    agentcore = Settings.from_env(_env(tmp_path / "ac", BACKEND_AGENTCORE))
    assert agentcore.max_concurrent_developers == 0
    assert agentcore.developer_concurrency is None
    docker = Settings.from_env(_env(tmp_path / "dk", BACKEND_DOCKER, cap=2))
    assert docker.max_concurrent_developers == 2
    assert docker.developer_concurrency == 2
    assert width_label(None) == UNBOUNDED == "unbounded"
    assert width_label(2) == 2
    entrants = max(WAVE_LIMIT, agentcore.max_concurrent_developers) * 5
    assert asyncio.run(_admitted_at_once(entrants)) == entrants, "every entrant inside at once"
    # A `DevPool` over twelve disjoint stories: all twelve in flight before any finished under
    # agentcore, and the record carries the word; under docker never more than the cap of 2.
    parking, record = asyncio.run(_drive_pool(agentcore, expect=len(TWELVE)))
    assert parking.tally.peak == len(TWELVE), "every story in flight at once"
    assert {c.finished_before_entry for c in parking.children.values()} == {0}
    assert record["wave"] == TWELVE and record["tail"] == []
    assert record["max_concurrent"] == UNBOUNDED
    assert isinstance(record["max_concurrent"], str), "a word, never a number"
    parking, record = asyncio.run(_drive_pool(docker, expect=2))
    assert parking.tally.peak == 2, "at most the cap in flight"
    assert sorted(parking.children) == sorted(TWELVE), "every story was still built"
    assert record["max_concurrent"] == 2 and isinstance(record["max_concurrent"], int)
    assert record["wave"] == TWELVE[:2]
