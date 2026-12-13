"""`nodes/dev_pool.DevPool`: the dispatcher that runs one Developer per story.

Its sibling
`test_dev_pool.py` drives the three pure functions; this file drives the node that calls them, so the
split follows the module's own: nothing here re-asserts a partition, a disjointness verdict or a merge
rule, and nothing there constructs an `Agent`.

**Every child here is a stand-in, so what is tested is the dispatcher and never a model.** `Child`
records the task it was handed, the `invocation_state` it was handed, and when it entered and left — the
last of those is what makes "the wave ran concurrently and the tail did not" a measurement rather than a
reading of the source.

Three groups check a property of the SDK or of pydantic that the dispatcher depends on, and each is
marked where it sits:

* the payload is a **wrapper** beside the plan, not a field on it — a key added to a `TaskPlan` is
  silently dropped by pydantic and would have carried nothing;
* `NodeInputRecorder` cannot be put on the dispatcher, because a
  `MultiAgentBase` has no hook registry — so the dispatcher drives the write path itself, and these
  tests hold the two routes to producing the same document;
* each child needs its own `invocation_state`: the SDK does not copy the dict,
  writes the running agent into it, and in this pipeline that dict is the ledger.

**Bounds.** No real `Agent`, no provider, no container and no paid run. What a model does with a
per-story slice is unmeasured, and no test here can measure it.

The per-story input is a **story note**, not a slice — the design is on `ledger["design"]` (or, for
these recorded-shape inputs without a stash, parsed from the JSON block) and each child's task is the
node's input with the JSON block replaced by `dev_pool._story_note`. `note_seen_by`/`note_in` read the
text the child was sent from the first `From <node>:` block on.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from strands.multiagent.base import MultiAgentResult, NodeResult, Status

from autonomous_agent.config import DEFAULT_MAX_CONCURRENT_DEVELOPERS, Settings
from autonomous_agent.contracts import Design, TaskPlan, UserStory
from autonomous_agent.handoffs import SA_TO_DEV_SLICES
from autonomous_agent.ledger import RunLedger
from autonomous_agent.nodes.base import NODE_SECTION_RE, FunctionNode
from autonomous_agent.nodes.delivery import DELIVERY_KEY, DeliverySchedule, delivery_schedule
from autonomous_agent.nodes.design_backlog import DESIGN_BACKLOG_KEY, design_backlog
from autonomous_agent.nodes.design_gate import DESIGN_KEY
from autonomous_agent.nodes.dev_pool import (
    DEVELOPER_NODE,
    FAN_OUT_KEY,
    LEDGER_FAN_OUT,
    PHASE_FANOUT,
    PLAN_KEY,
    WAVE_LIMIT,
    DevPool,
    build_dev_pool,
)
from autonomous_agent.nodes.req_gate import REQUIREMENTS_KEY
from autonomous_agent.nodes.segments import (
    SEGMENT_FAILED,
    TRACE_NODE,
    TaskDetails,
    assemble_plan,
)
from autonomous_agent.nodes.shared_pages import requirement_path, story_path
from autonomous_agent.nodes.task_gate import parse_task_plan
from tests.unit.test_design_gate import design as design_of
from tests.unit.test_design_gate import story as story_of
from tests.unit.test_dev_pool import slice_of

# The segmenting child stand-in is `tests/unit/test_segments.py`'s `StubAgent`, imported rather than
# copied: the claim under test is that a fan-out child authors through the *same* engine, and a second
# agent stand-in here — with its own idea of a fresh conversation and its own token bookkeeping — would
# be able to pass while the engine changed underneath it.
from tests.unit.test_segments import StubAgent, plan_sketch, task_skeleton
from tests.unit.test_task_gate import task

pytestmark = pytest.mark.unit


# --- the harness --------------------------------------------------------------------------------


class Metrics:
    """Just enough of `EventLoopMetrics` for the usage harvest to read."""

    def __init__(self, usage: dict[str, int] | None) -> None:
        self.accumulated_usage = usage


class Result:
    """Just enough of `AgentResult`: the validated artifact, and the prose beside it."""

    def __init__(self, plan: TaskPlan | None, text: str = "") -> None:
        self.structured_output = plan
        self.message = {"role": "assistant", "content": [{"text": text}]}


class Child:
    """One per-story Developer stand-in. Records everything the dispatcher hands it."""

    def __init__(
        self,
        story: str,
        *,
        plan: TaskPlan | None = None,
        raises: BaseException | None = None,
        usage: dict[str, int] | None = None,
        result: Any = None,
        log: list[tuple[str, str]] | None = None,
        steps: int = 3,
    ) -> None:
        self.story = story
        self.name = f"developer[{story}]"
        self.plan = plan
        self.raises = raises
        self.result = result
        self.event_loop_metrics = Metrics(usage)
        self.log = log if log is not None else []
        #: How many times this child yields before it answers — its *duration* on the stand-in clock.
        #: A rolling scheduler is only visible when one child finishes before another, so a test scripts
        #: a short and a long one (`Pool(steps=)`).
        self.steps = steps
        self.calls = 0
        self.seen_task: Any = None
        self.seen_state: Any = None
        self.in_flight = False

    async def invoke_async(
        self, prompt: Any = None, *, invocation_state: dict[str, Any] | None = None, **kwargs: Any
    ) -> Any:
        self.calls += 1
        self.seen_task = prompt
        self.seen_state = invocation_state
        # **The SDK's own write, reproduced.** `Agent._run` does `invocation_state["agent"] = self`
        # (`strands/agent/agent.py:1512`) and `tools/decorator.py` reads it back to fill a tool's `agent`
        # argument. A stand-in that did not do this would let a shared dict pass every test here and
        # still hand a real tool call a peer's agent.
        if invocation_state is not None:
            invocation_state["agent"] = self
        self.in_flight = True
        self.log.append(("enter", self.story))
        # Three yields rather than one: a single `sleep(0)` is enough for two peers to interleave, and
        # three makes the interleaving visible even when the event loop schedules a chain of them.
        for _ in range(self.steps):
            await asyncio.sleep(0)
        self.in_flight = False
        if self.raises is not None:
            self.log.append(("raise", self.story))
            raise self.raises
        self.log.append(("exit", self.story))
        return self.result if self.result is not None else Result(self.plan)


class Pool:
    """A `build_child` callable that hands back scripted children and remembers them."""

    def __init__(
        self,
        *,
        plans: dict[str, TaskPlan] | None = None,
        raises: dict[str, BaseException] | None = None,
        usage: dict[str, dict[str, int]] | None = None,
        results: dict[str, Any] | None = None,
        fails_to_build: set[str] | None = None,
        steps: dict[str, int] | None = None,
        fails_first: dict[str, int] | None = None,
        plan_sequence: dict[str, list[TaskPlan]] | None = None,
    ) -> None:
        self.plans = plans or {}
        #: `story -> [plan for attempt 1, plan for attempt 2, …]`: the n-th child built
        #: for the story answers with the n-th plan (the last one repeats); falls back to `plans`.
        self.plan_sequence = plan_sequence or {}
        self.raises = raises or {}
        self.usage = usage or {}
        self.results = results or {}
        self.fails_to_build = fails_to_build or set()
        self.steps = steps or {}
        #: `story -> k`: the first k children built for that story raise (`attempt n throttled`), the
        #: next one behaves as scripted — the shape a retry has to get past.
        self.fails_first = fails_first or {}
        self.built: list[str] = []
        self.children: dict[str, Child] = {}
        self.log: list[tuple[str, str]] = []
        #: `story -> writes_under` the pool handed each child as its build scope.
        self.scopes: dict[str, Any] = {}

    def __call__(self, story: str, writes_under: Any = None) -> Child:
        self.built.append(story)
        self.scopes[story] = writes_under
        if story in self.fails_to_build:
            raise RuntimeError(f"cannot build a developer for {story}")
        attempt = self.built.count(story)
        raises = self.raises.get(story)
        if attempt <= self.fails_first.get(story, 0):
            raises = RuntimeError(f"attempt {attempt} throttled")
        sequence = self.plan_sequence.get(story)
        scripted = sequence[min(attempt, len(sequence)) - 1] if sequence else self.plans.get(story)
        child = Child(
            story,
            plan=scripted,
            raises=raises,
            usage=self.usage.get(story),
            result=self.results.get(story),
            log=self.log,
            steps=self.steps.get(story, 3),
        )
        self.children[story] = child
        return child

    def entered(self) -> list[str]:
        return [story for kind, story in self.log if kind == "enter"]

    def order(self) -> list[str]:
        return [f"{kind}:{story}" for kind, story in self.log]

    def peak(self) -> int:
        """The most children in flight at once, replayed from the shared log — the cap, measured."""
        running = peak = 0
        for kind, _ in self.log:
            running += 1 if kind == "enter" else -1
            peak = max(peak, running)
        return peak

    def together(self, one: str, other: str) -> bool:
        """Whether the two children were ever in flight at the same time, from their entry and exit."""
        events = self.order()

        def span(story: str) -> tuple[int, int]:
            enter = events.index(f"enter:{story}")
            leave = next(
                i for i, e in enumerate(events) if e in (f"exit:{story}", f"raise:{story}")
            )
            return enter, leave

        a_in, a_out = span(one)
        b_in, b_out = span(other)
        return a_in < b_out and b_in < a_out


def plan_for(story: str, *task_ids: str, **kwargs: Any) -> TaskPlan:
    """One story's plan, its tasks citing that story and the requirement the fixtures use."""
    return slice_of(
        story,
        *(task(tid, stories=[story], reqs=["R-1"]) for tid in (task_ids or ("1",))),
        **kwargs,
    )


def node_input(
    design: Design, *, requirements: list[dict[str, Any]] | None = None, prompt: str = "build it"
) -> list[dict[str, str]]:
    """The four content blocks `Graph._build_node_input` hands the `developer` node.

    Spelled out rather than taken from a fixture because the *shape* is what the dispatcher parses and
    slices: the stakeholder's prompt in its own block, then the two headers, then the payload behind a
    `  - Agent: ` prefix. Reproduced from `strands/multiagent/graph.py:1219-1235`.
    """
    payload = {
        DESIGN_KEY: design.model_dump(mode="json"),
        REQUIREMENTS_KEY: (
            requirements
            if requirements is not None
            else [
                {
                    "id": "R-1",
                    "statement": "the system shall R-1",
                    "acceptance_criteria": ["R-1.1 so"],
                }
            ]
        ),
    }
    return [
        {"text": f"Original Task: {prompt}"},
        {"text": "\nInputs from previous nodes:"},
        {"text": "\nFrom design_gate:"},
        {"text": f"  - Agent: {json.dumps(payload, indent=2)}\n"},
    ]


def writes(story: UserStory, *paths: str) -> UserStory:
    return story.model_copy(update={"writes_under": list(paths)})


def _ledger(tmp_path: Path) -> RunLedger:
    run_dir = tmp_path / "runs" / "r1"
    (run_dir / "workspace").mkdir(parents=True)
    artifacts = tmp_path / "artifacts" / "run"
    artifacts.mkdir(parents=True)
    return {
        "run_id": "r1",
        "run_dir": str(run_dir),
        "workspace": str(run_dir / "workspace"),
        "artifacts_dir": str(artifacts),
    }


def trace_events(ledger: RunLedger) -> list[dict[str, Any]]:
    path = Path(ledger["run_dir"]) / "trace.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def only_result(result: MultiAgentResult) -> str:
    """The one `results` entry's text, the way `Graph._build_node_input` would read it."""
    assert list(result.results) == [DEVELOPER_NODE], list(result.results)
    agent_results = result.results[DEVELOPER_NODE].get_agent_results()
    assert len(agent_results) == 1, len(agent_results)
    return str(agent_results[0])


def payload_of_result(result: MultiAgentResult) -> dict[str, Any]:
    text = only_result(result)
    start = text.index("{")
    return dict(json.JSONDecoder().raw_decode(text, start)[0])


def fan_out_of(result: MultiAgentResult) -> dict[str, Any]:
    return dict(payload_of_result(result)[FAN_OUT_KEY])


def note_seen_by(pool: Pool, story: str) -> str:
    """The text one child was actually sent from its `From <node>:` block on — its story note."""
    return note_in(pool.children[story].seen_task)


def note_in(blocks: Any) -> str:
    """One child's task from the first `From <node>:` block on, whatever kind of child recorded it.

    Searched from that block, the same anchor the dispatcher uses. Not a detail: the child is still sent
    the stakeholder's prompt, so a test whose prompt *contains* a story id or a design would otherwise
    read the prompt's copy back. A bare-string task has no such block and is read whole.
    """
    if isinstance(blocks, str):
        return blocks
    texts = [b["text"] for b in blocks if isinstance(b, dict) and "text" in b]
    first = next((i for i, t in enumerate(texts) if NODE_SECTION_RE.match(t)), 0)
    text = "".join(texts[first:])
    assert "# Hand-off for story " in text, f"no story note in the child's task: {text[:200]!r}"
    return text


#
# --- The payload contract: one entry, one plan, and a status the graph will carry ------------------
#


async def test_the_node_returns_one_results_entry_under_the_developer_name() -> None:
    """N entries would be silently truncated to the first story's plan, not merged.

    `NodeResult.get_agent_results()` flattens N entries into N `- Agent: <text>` lines *and discards the
    dict keys*, and `task_gate.parse_task_plan` takes the first embedded object with a `tasks` key. So
    two entries is not a cosmetic difference: it is one story's plan reaching the gate as though it were
    the run's, which then fails whole-run requirement coverage for a reason naming nothing.
    """
    pool = Pool(plans={"S1": plan_for("S1"), "S2": plan_for("S2")})
    node = DevPool(pool, None)
    result = await node.invoke_async(node_input(design_of(story_of("S1"), story_of("S2"))))
    assert list(result.results) == [DEVELOPER_NODE]
    assert len(result.results[DEVELOPER_NODE].get_agent_results()) == 1


async def test_the_node_always_reports_completed_even_when_every_child_failed() -> None:
    """`FAILED` would hand `task_gate` the stakeholder prompt instead of a plan.

    `Graph._build_node_input` includes a dependency's payload only when the dependency is in
    `completed_nodes`, so a failed status makes the merged work exist and be unreachable. A partial or
    empty fan-out is signalled in the payload; the status is not the channel for it.
    """
    pool = Pool(raises={"S1": RuntimeError("provider said no")})
    node = DevPool(pool, None)
    result = await node.invoke_async(node_input(design_of(story_of("S1"))))
    assert result.status == Status.COMPLETED


async def test_the_merged_plan_reaches_the_gates_parser_through_the_wrapper() -> None:
    """The whole reason the fan-out record can be a sibling: the gate still finds the plan.

    The payload is a
    wrapper whose own object has no `tasks` key, so `extract_json_object` walks on to the plan.
    """
    pool = Pool(plans={"S1": plan_for("S1", "1", "2"), "S2": plan_for("S2", "1")})
    node = DevPool(pool, None)
    result = await node.invoke_async(node_input(design_of(story_of("S1"), story_of("S2"))))
    recovered = parse_task_plan(only_result(result))
    assert [t.id for t in recovered.tasks] == ["S1/1", "S1/2", "S2/1"]


async def test_the_plan_comes_first_in_the_payload_so_the_scan_cannot_reach_a_sibling() -> None:
    """Correct in either order, deterministic in one. Key order is the whole assertion."""
    pool = Pool(plans={"S1": plan_for("S1")})
    node = DevPool(pool, None)
    result = await node.invoke_async(node_input(design_of(story_of("S1"))))
    assert list(payload_of_result(result)) == [PLAN_KEY, FAN_OUT_KEY]


async def test_a_fan_out_record_key_is_not_a_field_on_the_task_plan() -> None:
    """Measured: pydantic's default `extra="ignore"` drops an unknown key from a `TaskPlan`.

    So the sibling is not a stylistic preference over a field — a field would parse, validate, and carry
    nothing — a silent loss.
    """
    pool = Pool(plans={"S1": plan_for("S1")})
    node = DevPool(pool, None)
    result = await node.invoke_async(node_input(design_of(story_of("S1"))))
    plan_object = payload_of_result(result)[PLAN_KEY]
    assert FAN_OUT_KEY not in plan_object
    assert TaskPlan.model_validate(plan_object).model_extra is None


async def test_every_childs_tokens_reach_the_graph_summed() -> None:
    """A node that ran N agents and reported no usage makes every one of those calls unpriced.

    The Graph sums `accumulated_usage` off each node's result and cache tokens exist only at that level,
    so this is the only thing that puts a fan-out's spend in front of the priced view.
    """
    pool = Pool(
        plans={"S1": plan_for("S1"), "S2": plan_for("S2")},
        usage={
            "S1": {"inputTokens": 100, "outputTokens": 10, "totalTokens": 110},
            "S2": {
                "inputTokens": 200,
                "outputTokens": 20,
                "totalTokens": 220,
                "cacheReadInputTokens": 7,
            },
        },
    )
    node = DevPool(pool, None)
    result = await node.invoke_async(node_input(design_of(story_of("S1"), story_of("S2"))))
    assert result.accumulated_usage["inputTokens"] == 300
    assert result.accumulated_usage["outputTokens"] == 30
    assert result.accumulated_usage["totalTokens"] == 330
    assert result.accumulated_usage["cacheReadInputTokens"] == 7


async def test_a_failed_childs_tokens_are_still_reported() -> None:
    """A child that failed still spent: its usage is counted."""
    pool = Pool(
        plans={"S1": plan_for("S1")},
        raises={"S2": RuntimeError("died")},
        usage={
            "S1": {"inputTokens": 10, "outputTokens": 1, "totalTokens": 11},
            "S2": {"inputTokens": 90, "outputTokens": 9, "totalTokens": 99},
        },
    )
    node = DevPool(pool, None)
    result = await node.invoke_async(node_input(design_of(story_of("S1"), story_of("S2"))))
    assert result.accumulated_usage["totalTokens"] == 110


async def test_no_usage_from_any_child_leaves_the_zero_rather_than_inventing_one() -> None:
    pool = Pool(plans={"S1": plan_for("S1")})
    node = DevPool(pool, None)
    result = await node.invoke_async(node_input(design_of(story_of("S1"))))
    assert result.accumulated_usage["totalTokens"] == 0


async def test_a_child_result_with_no_structured_output_is_read_from_its_text() -> None:
    """A second chance rather than a fallback: what it would otherwise cost is a paid child's plan."""
    plan = plan_for("S1")
    pool = Pool(results={"S1": Result(None, text=f"Here you go:\n{plan.model_dump_json()}")})
    node = DevPool(pool, None)
    result = await node.invoke_async(node_input(design_of(story_of("S1"))))
    assert [t.id for t in parse_task_plan(only_result(result)).tasks] == ["S1/1"]


async def test_a_child_result_with_nothing_recoverable_counts_as_no_plan() -> None:
    pool = Pool(results={"S1": Result(None, text="I could not do it, sorry.")})
    node = DevPool(pool, None)
    result = await node.invoke_async(node_input(design_of(story_of("S1"))))
    record = fan_out_of(result)
    assert record["missing"] == ["S1"]
    assert record["complete"] is False


#
# --- The story note: what one child is sent, and what it must still be able to see -----------------
#


async def test_each_child_is_sent_exactly_its_own_story() -> None:
    pool = Pool(plans={"S1": plan_for("S1"), "S2": plan_for("S2")})
    node = DevPool(pool, None)
    await node.invoke_async(node_input(design_of(story_of("S1"), story_of("S2"))))
    for story in ("S1", "S2"):
        other = "S2" if story == "S1" else "S1"
        note = note_seen_by(pool, story)
        assert f"# Hand-off for story {story}: " in note
        assert f"- `{story_path(story)}` — " in note
        assert story_path(other) not in note and f"story {other}" not in note


async def test_the_stakeholders_own_prompt_still_reaches_every_child() -> None:
    """`nodes.base.task_text` drops that block; a child is not a deterministic parser.

    On the benchmark's multi-repo layout the `Original Task:` block holds the repository list, the
    git-daemon URL and the scratch path. Losing it would be invisible in every counter the run keeps.
    """
    pool = Pool(plans={"S1": plan_for("S1")})
    node = DevPool(pool, None)
    await node.invoke_async(
        node_input(design_of(story_of("S1")), prompt="clone git://host/repo.git first")
    )
    text = "".join(b["text"] for b in pool.children["S1"].seen_task)
    assert "Original Task: clone git://host/repo.git first" in text
    assert "From design_gate:" in text


async def test_the_payload_block_keeps_everything_around_the_json() -> None:
    """Replaced in place, not rebuilt: the `  - Agent: ` prefix the SDK wrote is still there.

    What replaces the JSON is the story note, so the block reads `  - Agent: # Hand-off for story S1: …`
    and still ends with the newline the SDK wrote after the payload.
    """
    pool = Pool(plans={"S1": plan_for("S1")})
    node = DevPool(pool, None)
    await node.invoke_async(node_input(design_of(story_of("S1"))))
    blocks = pool.children["S1"].seen_task
    assert len(blocks) == 4
    assert blocks[3]["text"].startswith("  - Agent: # Hand-off for story S1: ")
    assert blocks[3]["text"].endswith("\n")
    assert '"stories"' not in blocks[3]["text"], "the JSON is gone, the note is in its place"


async def test_every_child_is_pointed_at_the_pages_of_the_requirements_its_story_cites() -> None:
    """Each child's note names the page of every requirement its story cites.

    `req_gate` writes one page per requirement and the child reads them with `shared_read`. A
    criterion-level citation (`R-2.1`) is resolved to its requirement's page against the ids the recorded
    payload's brief carries (no ledger here). A child settles its `done` tick against the acceptance
    criteria of the requirements it cites, so the criteria have to arrive intact — from the page.
    """
    brief = [
        {"id": "R-1", "statement": "one", "acceptance_criteria": ["R-1.1 a"]},
        {"id": "R-2", "statement": "two", "acceptance_criteria": ["R-2.1 b"]},
    ]
    pool = Pool(plans={"S1": plan_for("S1"), "S2": plan_for("S2")})
    node = DevPool(pool, None)
    await node.invoke_async(
        node_input(
            design_of(story_of("S1", reqs=["R-1"]), story_of("S2", reqs=["R-2.1", "R-1"])),
            requirements=brief,
        )
    )
    s1, s2 = note_seen_by(pool, "S1"), note_seen_by(pool, "S2")
    assert f"- `{requirement_path('R-1')}` — " in s1 and requirement_path("R-2") not in s1
    assert f"- `{requirement_path('R-2')}` — " in s2 and f"- `{requirement_path('R-1')}` — " in s2
    assert "R-2.1.md" not in s2, "a page per requirement, never per criterion"
    for note in (s1, s2):
        assert "statement" not in note and "acceptance_criteria" not in note


async def test_the_architects_document_is_not_sent_and_the_note_says_where_it_is() -> None:
    """`design.markdown` is 59% of a real design, so the child is not sent it.

    The composed note is the whole task. It carries none of the Overview, tells the child it holds one
    story of N, and names the pages — the delivery contract, the blast radius, the Architect's guidance —
    it is to read instead.
    """
    pool = Pool(plans={"S1": plan_for("S1")})
    node = DevPool(pool, None)
    await node.invoke_async(
        node_input(
            design_of(story_of("S1"), story_of("S2"), markdown="# The whole design\n\nSECRET PROSE")
        )
    )
    note = note_seen_by(pool, "S1")
    assert "SECRET PROSE" not in note
    assert "only story S1" in note and "one of 2" in note
    assert "`delivery.md`" in note and "- `design/blast_radius.md` — " in note
    assert "- `design/guidance.md` — " in note
    assert "`shared_read`" in note and "before planning" in note


async def test_no_design_json_reaches_a_child() -> None:
    """The child sees no design schema: the note names `stories/S1.md`, and the page holds the story."""
    pool = Pool(plans={"S1": plan_for("S1")})
    node = DevPool(pool, None)
    await node.invoke_async(node_input(design_of(story_of("S1"), story_of("S2"))))
    text = "".join(b["text"] for b in pool.children["S1"].seen_task)
    assert '"stories"' not in text and '"blast_radius"' not in text
    assert f"- `{story_path('S1')}` — " in text


async def test_a_sibling_key_in_a_recorded_payload_does_not_reach_the_children() -> None:
    """The payload is replaced whole by the story note — the ledger is the channel between gates, not the
    child's input — so a sibling key in a recorded payload stays in the record and out of the child's
    task."""
    blocks = node_input(design_of(story_of("S1")))
    payload = json.loads(blocks[3]["text"].removeprefix("  - Agent: "))
    payload["something_new"] = {"kept": True}
    blocks[3] = {"text": f"  - Agent: {json.dumps(payload, indent=2)}\n"}
    pool = Pool(plans={"S1": plan_for("S1")})
    node = DevPool(pool, None)
    await node.invoke_async(blocks)
    assert "something_new" not in note_seen_by(pool, "S1")


async def test_no_child_can_change_what_a_peer_was_sent() -> None:
    """Nothing is mutated in place: the blocks the graph handed this node are shared."""
    blocks = node_input(design_of(story_of("S1"), story_of("S2")))
    before = json.dumps(blocks)
    pool = Pool(plans={"S1": plan_for("S1"), "S2": plan_for("S2")})
    node = DevPool(pool, None)
    await node.invoke_async(blocks)
    assert json.dumps(blocks) == before
    assert pool.children["S1"].seen_task is not pool.children["S2"].seen_task


async def test_a_bare_string_task_is_handled_rather_than_refused() -> None:
    """An entry point invoked directly gets a `str`; every other case gets blocks."""
    payload = {
        DESIGN_KEY: design_of(story_of("S1")).model_dump(mode="json"),
        REQUIREMENTS_KEY: [],
    }
    pool = Pool(plans={"S1": plan_for("S1")})
    node = DevPool(pool, None)
    result = await node.invoke_async(json.dumps(payload))
    assert fan_out_of(result)["complete"] is True


#
# --- Concurrency: the rolling schedule ------------------------------------------------------------
#
# The dispatcher runs a `ready` loop: at every step the stories `design_backlog.ready` offers — not
# started, every dependency done, the P0 gate — that do not overlap a *running* story's `writes_under`
# start until `settings.max_concurrent_developers` children are in flight, and a finishing child frees a
# slot for the next. `wave` and `tail` in the record mean "started in the first round" and "started
# later".
#


def _settings_capped(cap: int) -> Settings:
    """A `Settings` with the cap and nothing else — segmenting off, so a `Child` stays one call."""
    return Settings(
        lorekeeper_python=Path("/x"), max_concurrent_developers=cap, segment_authoring=False
    )


def _p0(story: UserStory) -> UserStory:
    return story.model_copy(update={"priority": "P0"})


async def test_independent_stories_with_disjoint_write_sets_run_at_the_same_time() -> None:
    """Two dependency-free stories overlap: both enter before either leaves.

    Measured from the children's own entry and exit records rather than read off the source, because
    "it starts them in one round" and "the two actually overlapped" are different claims and only the
    second is the feature. The write sets are declared and disjoint because a story that
    declares none runs alone (see `test_a_story_without_a_declared_write_set_runs_alone`).
    """
    stories = (writes(story_of("S1"), "src/a"), writes(story_of("S2"), "src/b"))
    pool = Pool(plans={"S1": plan_for("S1"), "S2": plan_for("S2")})
    node = DevPool(pool, None)
    result = await node.invoke_async(node_input(design_of(*stories)))
    assert pool.order() == ["enter:S1", "enter:S2", "exit:S1", "exit:S2"]
    assert fan_out_of(result)["wave"] == ["S1", "S2"], "both started in the first round"


async def test_a_dependency_chain_runs_one_story_at_a_time_in_order() -> None:
    """A dependent may need its predecessor's work on disk, so it is not offered until that is done."""
    stories = (story_of("S1"), story_of("S2", depends_on=["S1"]), story_of("S3", depends_on=["S2"]))
    pool = Pool(plans={sid: plan_for(sid) for sid in ("S1", "S2", "S3")})
    node = DevPool(pool, None)
    result = await node.invoke_async(node_input(design_of(*stories)))
    assert pool.order() == [
        "enter:S1",
        "exit:S1",
        "enter:S2",
        "exit:S2",
        "enter:S3",
        "exit:S3",
    ]
    record = fan_out_of(result)
    assert record["wave"] == ["S1"], "the first round"
    assert record["tail"] == ["S2", "S3"], "started later, in the order they started"


async def test_a_dependent_starts_the_moment_its_dependency_finishes() -> None:
    """The property the rolling schedule adds: a dependent waits for *its* dependency, not the round.

    `S1` is short and `S2` long; `S3` waits on `S1` alone, so it starts as soon as `S1`'s plan lands,
    while `S2` is still running.
    """
    stories = (
        writes(story_of("S1"), "src/a"),
        writes(story_of("S2"), "src/b"),
        writes(story_of("S3", depends_on=["S1"]), "src/c"),
    )
    pool = Pool(plans={sid: plan_for(sid) for sid in ("S1", "S2", "S3")}, steps={"S1": 1, "S2": 6})
    node = DevPool(pool, None)
    result = await node.invoke_async(node_input(design_of(*stories)))
    order = pool.order()
    assert order.index("exit:S1") < order.index("enter:S3"), "not before its dependency is done"
    assert order.index("enter:S3") < order.index("exit:S2"), "and not a moment later than that"
    assert pool.together("S2", "S3"), "the dependent ran beside the unrelated long story"
    record = fan_out_of(result)
    assert record["wave"] == ["S1", "S2"] and record["tail"] == ["S3"]
    assert record["complete"] is True


async def test_never_more_than_the_cap_are_in_flight_and_the_cap_is_the_setting() -> None:
    """Seven independent stories under a cap of three: never more than three children at once, every
    story built, and the cap in the record is the setting's number rather than `WAVE_LIMIT`."""
    names = [f"S{i}" for i in range(1, 8)]
    stories = [writes(story_of(sid), f"src/{sid}") for sid in names]
    pool = Pool(plans={sid: plan_for(sid) for sid in names})
    node = DevPool(pool, None, settings=_settings_capped(3))
    result = await node.invoke_async(node_input(design_of(*stories)))
    assert pool.peak() == 3, pool.order()
    assert sorted(pool.entered()) == sorted(names)
    record = fan_out_of(result)
    assert record["max_concurrent"] == 3
    assert record["wave_limit"] == WAVE_LIMIT, "the constant is still recorded, as the default"
    assert record["complete"] is True
    assert record["wave"] == ["S1", "S2", "S3"], "the first round is the cap wide"
    assert sorted(record["tail"]) == ["S4", "S5", "S6", "S7"], "the rest started as slots freed"


async def test_with_no_settings_the_cap_is_the_module_constant_and_slots_roll() -> None:
    """A `DevPool` built without `Settings` — the dry-run build and every stand-in dispatcher here — is
    capped at `WAVE_LIMIT`, and a slot freed early is refilled at once rather than at the round's end.

    Asserted against the constant, not against `5`, so changing the constant does not silently make this
    test about nothing; `WAVE_LIMIT == DEFAULT_MAX_CONCURRENT_DEVELOPERS` is pinned in
    `test_exit_criteria_fan_out.py`.
    """
    names = [f"S{i}" for i in range(1, WAVE_LIMIT + 3)]
    stories = [writes(story_of(sid), f"src/{sid}") for sid in names]
    # `S1` returns after one yield and every other child after eight: the scheduler's own wake-up costs
    # about two loop iterations (done callback, waiter, `ensure_future`), so a gap of two would not show.
    pool = Pool(
        plans={sid: plan_for(sid) for sid in names},
        steps={"S1": 1, **{sid: 8 for sid in names[1:]}},
    )
    node = DevPool(pool, None)
    result = await node.invoke_async(node_input(design_of(*stories)))
    order = pool.order()
    assert pool.peak() == WAVE_LIMIT, order
    assert sorted(pool.entered()) == sorted(names)
    next_up = f"S{WAVE_LIMIT + 1}"
    assert (
        order.index("exit:S1") < order.index(f"enter:{next_up}") < order.index("exit:S2")
    ), "the slot S1 freed went to the next story while the rest of the first round was still running"
    record = fan_out_of(result)
    assert record["max_concurrent"] == WAVE_LIMIT == DEFAULT_MAX_CONCURRENT_DEVELOPERS


async def test_stories_writing_under_the_same_path_never_run_together() -> None:
    """`S2` writes under a path `S1` claims, so it waits for `S1` — and only for `S1`: the unrelated
    long story `S3` does not hold it."""
    stories = (
        writes(story_of("S1"), "src/a"),
        writes(story_of("S2"), "src/a/deep"),
        writes(story_of("S3"), "src/b"),
    )
    pool = Pool(plans={sid: plan_for(sid) for sid in ("S1", "S2", "S3")}, steps={"S3": 8})
    node = DevPool(pool, None)
    result = await node.invoke_async(node_input(design_of(*stories)))
    assert not pool.together("S1", "S2"), pool.order()
    assert pool.together("S2", "S3"), "held back by the overlap, not by the round"
    assert pool.together("S1", "S3")
    record = fan_out_of(result)
    assert record["disjointness"] == "overlapping"
    assert record["overlaps"] == [["S1", "S2", "src/a/deep"]]
    assert record["wave"] == ["S1", "S3"] and record["tail"] == ["S2"]
    assert record["complete"] is True


async def test_a_story_without_a_declared_write_set_runs_alone() -> None:
    """Nothing is known about where an undeclared story writes, so it overlaps everything: it starts only
    when nothing is running and nothing starts beside it — the conservative reading of
    `DISJOINT_UNDECLARED`."""
    stories = (writes(story_of("S1"), "src/a"), story_of("S2"), writes(story_of("S3"), "src/b"))
    pool = Pool(plans={sid: plan_for(sid) for sid in ("S1", "S2", "S3")})
    node = DevPool(pool, None)
    result = await node.invoke_async(node_input(design_of(*stories)))
    assert pool.together("S1", "S3"), pool.order()
    assert not pool.together("S2", "S1") and not pool.together("S2", "S3"), pool.order()
    assert pool.peak() == 2
    record = fan_out_of(result)
    assert record["disjointness"] == "undeclared", "the verdict still says nothing was established"
    assert record["complete"] is True
    assert sorted(pool.entered()) == ["S1", "S2", "S3"]


async def test_the_p0_gate_holds_other_stories_back() -> None:
    """The rule `design_backlog.ready` applies: while a `P0` story is open nothing else starts,
    even a dependency-free story with a disjoint write set."""
    stories = (
        writes(_p0(story_of("S1")), "src/a"),
        writes(story_of("S2"), "src/b"),
        writes(story_of("S3"), "src/c"),
    )
    pool = Pool(plans={sid: plan_for(sid) for sid in ("S1", "S2", "S3")})
    node = DevPool(pool, None)
    result = await node.invoke_async(node_input(design_of(*stories)))
    assert pool.order() == ["enter:S1", "exit:S1", "enter:S2", "enter:S3", "exit:S2", "exit:S3"]
    record = fan_out_of(result)
    assert record["wave"] == ["S1"] and record["tail"] == ["S2", "S3"]
    assert record["complete"] is True


async def test_a_story_behind_a_failed_dependency_is_not_run_and_reported_missing() -> None:
    """A dependency with no plan is never `done`, so its dependent never becomes ready. It is not run —
    there is nothing to build on — but it still gets an outcome, so the node completes, the record names
    it under `missing` with the reason, and `task_gate` refuses under `PARTIAL_FAN_OUT`.
    """
    stories = (
        writes(story_of("S1"), "src/a"),
        writes(story_of("S2", depends_on=["S1"]), "src/b"),
        writes(story_of("S3"), "src/c"),
    )
    pool = Pool(
        plans={"S2": plan_for("S2"), "S3": plan_for("S3")},
        raises={"S1": RuntimeError("the provider refused")},
    )
    node = DevPool(pool, None)
    result = await node.invoke_async(node_input(design_of(*stories)))
    assert pool.entered() == ["S1", "S3"], "S2 was never started"
    record = fan_out_of(result)
    assert record["complete"] is False
    assert record["missing"] == ["S1", "S2"]
    assert record["assigned"] == ["S1", "S3", "S2"], "every story is assigned, run or not"
    assert any("S2: not run" in f and "S1" in f for f in record["findings"]), record["findings"]


async def test_the_backlog_on_the_ledger_is_the_one_scheduled(tmp_path: Path) -> None:
    """`design_gate` writes `ledger["design_backlog"]`; when it is there the dispatcher schedules
    *that* backlog rather than rebuilding one. Measured by making the ledger's copy disagree with the
    design: the design says `S2` is `P1`, the ledger's row says `P0`, and the P0 gate follows the ledger.
    """
    stories = (writes(story_of("S1"), "src/a"), writes(story_of("S2"), "src/b"))
    design = design_of(*stories)
    backlog = design_backlog(design, delivery_schedule(design))
    backlog.rows[1] = backlog.rows[1].model_copy(update={"priority": "P0"})
    led = _ledger(tmp_path)
    led[DESIGN_BACKLOG_KEY] = backlog.as_dict()
    pool = Pool(plans={"S1": plan_for("S1"), "S2": plan_for("S2")})
    result = await DevPool(pool, led).invoke_async(node_input(design))
    assert pool.order() == ["enter:S2", "exit:S2", "enter:S1", "exit:S1"]
    assert fan_out_of(result)["complete"] is True
    # The dispatcher publishes every move, so the ledger's copy carries the moved statuses — both rows
    # `done` — rather than the gate's `not-started` rows.
    assert DESIGN_BACKLOG_KEY in led
    persisted = {row["id"]: row["status"] for row in led[DESIGN_BACKLOG_KEY]["rows"]}
    assert persisted == {"S1": "done", "S2": "done"}
    assert [row["id"] for row in led[DESIGN_BACKLOG_KEY]["rows"]] == [
        row.id for row in backlog.rows
    ], "the gate's row order is kept"


async def test_without_a_backlog_the_delivery_schedule_on_the_ledger_orders_the_stories(
    tmp_path: Path,
) -> None:
    """No `design_backlog` on the ledger: the backlog is built from the
    design and `ledger["delivery"]`, so the schedule's order is the offer order and the assignment.
    """
    stories = (writes(story_of("S1"), "src/a"), writes(story_of("S2"), "src/b"))
    led = _ledger(tmp_path)
    led[DELIVERY_KEY] = DeliverySchedule(order=["S2", "S1"], waves=[["S2", "S1"]]).as_dict()
    pool = Pool(plans={"S1": plan_for("S1"), "S2": plan_for("S2")})
    result = await DevPool(pool, led).invoke_async(node_input(design_of(*stories)))
    assert pool.entered() == ["S2", "S1"]
    record = fan_out_of(result)
    assert record["assigned"] == ["S2", "S1"]
    assert record["wave"] == ["S2", "S1"]
    # The dispatcher publishes the backlog it built once it moves a row, so the key is there after the
    # run — with both rows `done`.
    assert {r["id"]: r["status"] for r in led[DESIGN_BACKLOG_KEY]["rows"]} == {
        "S1": "done",
        "S2": "done",
    }


async def test_every_story_gets_its_own_agent() -> None:
    """`Agent.concurrent_invocation_mode` defaults to THROW, so one instance twice is a raise.

    Two concurrent `invoke_async` calls on one `Agent` yield
    one result and one `ConcurrencyException`. So "one Agent per story" is a requirement, and each is
    also invoked exactly once.
    """
    names = ["S1", "S2", "S3"]
    pool = Pool(plans={sid: plan_for(sid) for sid in names})
    node = DevPool(pool, None)
    await node.invoke_async(node_input(design_of(*(story_of(sid) for sid in names))))
    assert pool.built == names
    assert len({id(child) for child in pool.children.values()}) == 3
    assert [child.calls for child in pool.children.values()] == [1, 1, 1]


async def test_each_child_gets_its_own_invocation_state() -> None:
    """The SDK does not copy the dict and writes the running agent in.

    `Agent._run` sets `invocation_state["agent"] = self` and `tools/decorator.py` reads it back to fill
    a tool's `agent` argument, so two concurrent children on one dict leave that slot holding whichever
    wrote last — a tool call handed a peer. The children here reproduce that write.
    """
    caller: dict[str, Any] = {"run_id": "r1"}
    pool = Pool(plans={"S1": plan_for("S1"), "S2": plan_for("S2")})
    node = DevPool(pool, None)
    await node.invoke_async(
        node_input(design_of(story_of("S1"), story_of("S2"))), invocation_state=caller
    )
    assert pool.children["S1"].seen_state is not caller
    assert pool.children["S2"].seen_state is not pool.children["S1"].seen_state
    for story in ("S1", "S2"):
        assert pool.children[story].seen_state["run_id"] == "r1"
        assert pool.children[story].seen_state["agent"] is pool.children[story]
    assert "agent" not in caller, "the caller's dict is the ledger in this pipeline"


async def test_no_invocation_state_at_all_is_a_fresh_dict_per_child() -> None:
    pool = Pool(plans={"S1": plan_for("S1"), "S2": plan_for("S2")})
    node = DevPool(pool, None)
    await node.invoke_async(node_input(design_of(story_of("S1"), story_of("S2"))))
    assert pool.children["S1"].seen_state == {"agent": pool.children["S1"]}
    assert pool.children["S2"].seen_state == {"agent": pool.children["S2"]}


#
# --- Failure: one child's, and every child's ------------------------------------------------------
#


async def test_one_childs_failure_does_not_cost_its_peers_their_plans() -> None:
    """No sibling is cancelled: fail-fast would kill peers mid-write.

    The three stories declare disjoint write sets so all three start together (a story declaring nothing
    runs alone), and a terminal failure stops dispatch — the peers already running finish and are merged;
    nothing not yet started is.
    """
    pool = Pool(
        plans={"S1": plan_for("S1"), "S3": plan_for("S3")},
        raises={"S2": RuntimeError("throttled out")},
        steps={"S1": 6, "S2": 2, "S3": 6},
    )
    node = DevPool(pool, None)
    stories = design_of(
        writes(story_of("S1"), "src/s1"),
        writes(story_of("S2"), "src/s2"),
        writes(story_of("S3"), "src/s3"),
    )
    result = await node.invoke_async(node_input(stories))
    assert [t.id for t in parse_task_plan(only_result(result)).tasks] == ["S1/1", "S3/1"]
    record = fan_out_of(result)
    assert record["missing"] == ["S2"]
    assert record["produced"] == ["S1", "S3"]
    assert record["failed"] == ["S2"] and record["stopped"] is True
    assert any("throttled out" in finding for finding in record["findings"])


async def test_no_sibling_is_cancelled_when_one_child_fails() -> None:
    """A cancelled sibling has already part-written the shared workspace — a tree nothing describes."""
    pool = Pool(
        plans={"S1": plan_for("S1"), "S3": plan_for("S3")},
        raises={"S2": RuntimeError("no")},
        steps={"S1": 6, "S2": 2, "S3": 6},
    )
    node = DevPool(pool, None)
    # Disjoint write sets, so the three start together and S2's failure lands while its peers are still
    # in flight.
    await node.invoke_async(
        node_input(
            design_of(
                writes(story_of("S1"), "src/s1"),
                writes(story_of("S2"), "src/s2"),
                writes(story_of("S3"), "src/s3"),
            )
        )
    )
    assert ("exit", "S1") in pool.log
    assert ("exit", "S3") in pool.log
    assert all(not child.in_flight for child in pool.children.values())


async def test_a_child_the_factory_cannot_build_is_a_finding_not_a_crash() -> None:
    pool = Pool(plans={"S1": plan_for("S1")}, fails_to_build={"S2"})
    node = DevPool(pool, None)
    result = await node.invoke_async(node_input(design_of(story_of("S1"), story_of("S2"))))
    assert fan_out_of(result)["missing"] == ["S2"]
    assert [t.id for t in parse_task_plan(only_result(result)).tasks] == ["S1/1"]


async def test_a_cancellation_is_re_raised_and_never_reported_as_a_fan_out() -> None:
    """`return_exceptions=True` hands a `CancelledError` back as a value, and it is not one.

    The CLI's cancellation handling and `autonomous_agent/harness/abx_harness.py`'s `asyncio.wait_for` both depend on it
    still being in flight when this frame unwinds. Swallowing it would report a fan-out about a run that
    was killed, and make a killed trial journal as a scored completion.
    """
    pool = Pool(plans={"S1": plan_for("S1")}, raises={"S2": asyncio.CancelledError()})
    node = DevPool(pool, None)
    with pytest.raises(asyncio.CancelledError):
        await node.invoke_async(node_input(design_of(story_of("S1"), story_of("S2"))))


async def test_any_base_exception_that_is_not_an_exception_is_re_raised() -> None:
    """The branch is `BaseException and not Exception`, so it is driven with exactly that, not with a
    `KeyboardInterrupt`.

    **`KeyboardInterrupt` cannot be driven here**: `Task.__step` special-cases `KeyboardInterrupt` and
    `SystemExit`, setting them on the task *and* re-raising out of the event loop, so one raised inside a
    gathered child escapes `pytest.raises` and aborts the whole pytest session. A private
    `BaseException` subclass exercises the same `isinstance` pair with none of
    that, and the production code names no specific type, so nothing about the branch is left unasserted.
    """

    class Killed(BaseException):
        pass

    pool = Pool(plans={"S1": plan_for("S1")}, raises={"S2": Killed("stop")})
    node = DevPool(pool, None)
    with pytest.raises(Killed):
        await node.invoke_async(node_input(design_of(story_of("S1"), story_of("S2"))))


async def test_one_cancelled_child_wins_over_four_that_finished() -> None:
    """A partial fan-out of a cancelled run is not a result, so the check precedes any reporting."""
    names = ["S1", "S2", "S3", "S4", "S5"]
    pool = Pool(
        plans={sid: plan_for(sid) for sid in names[:-1]},
        raises={"S5": asyncio.CancelledError()},
    )
    node = DevPool(pool, None)
    with pytest.raises(asyncio.CancelledError):
        await node.invoke_async(node_input(design_of(*(story_of(sid) for sid in names))))


async def test_every_child_failing_yields_a_payload_the_gate_refuses() -> None:
    """There is nothing honest to invent: `TaskPlan.tasks` is `min_length=1`, so no plan is no plan.

    The payload carries no `tasks` key at any depth, so `task_gate` refuses with `tasks_rejected`,
    `escalate` writes `HALT.md`, and a human sees it. The refusal carries the gate's reason, which is
    generic but not silent.
    """
    pool = Pool(raises={"S1": RuntimeError("a"), "S2": RuntimeError("b")})
    node = DevPool(pool, None)
    result = await node.invoke_async(node_input(design_of(story_of("S1"), story_of("S2"))))
    assert result.status == Status.COMPLETED
    with pytest.raises(ValueError):
        parse_task_plan(only_result(result))
    record = fan_out_of(result)
    assert record["complete"] is False
    assert sorted(record["missing"]) == ["S1", "S2"]
    assert record["detail"]


async def test_a_design_with_no_recoverable_stories_still_returns_a_result() -> None:
    """Never raises for a decision: there is no `developer -> escalate` edge to carry one."""
    blocks = node_input(design_of(story_of("S1")))
    payload = json.loads(blocks[3]["text"].removeprefix("  - Agent: "))
    payload[DESIGN_KEY]["stories"] = [{"not": "a story"}]
    blocks[3] = {"text": f"  - Agent: {json.dumps(payload)}\n"}
    node = DevPool(Pool(), None, fallback=None)
    result = await node.invoke_async(blocks)
    assert isinstance(result, MultiAgentResult)
    assert result.status == Status.COMPLETED


#
# --- Disjointness: what the wave check does when it fires ------------------------------------------
#


async def test_two_wave_stories_claiming_one_path_do_not_run_together() -> None:
    """An overlap is repaired rather than refused.

    Stronger than a refusal in the property that matters — the tail writes them one after another, so
    the concurrent-write hazard is gone — and it does not throw away a design that has already been paid
    for. The verdict is still recorded.
    """
    stories = (
        writes(story_of("S1"), "src/shared"),
        writes(story_of("S2"), "src/shared/thing.py"),
        writes(story_of("S3"), "src/other"),
    )
    pool = Pool(plans={sid: plan_for(sid) for sid in ("S1", "S2", "S3")})
    node = DevPool(pool, None)
    result = await node.invoke_async(node_input(design_of(*stories)))
    record = fan_out_of(result)
    assert record["wave"] == ["S1", "S3"]
    assert record["tail"] == ["S2"]
    assert record["disjointness"] == "overlapping"
    assert record["overlaps"] == [["S1", "S2", "src/shared/thing.py"]]
    assert pool.order()[-2:] == ["enter:S2", "exit:S2"]


async def test_narrowing_the_wave_still_assigns_every_story() -> None:
    """Nothing is dropped by the repair — the demoted story is built, just not concurrently."""
    stories = (writes(story_of("S1"), "src/a"), writes(story_of("S2"), "src/a"))
    pool = Pool(plans={"S1": plan_for("S1"), "S2": plan_for("S2")})
    node = DevPool(pool, None)
    result = await node.invoke_async(node_input(design_of(*stories)))
    record = fan_out_of(result)
    assert record["assigned"] == ["S1", "S2"]
    assert record["complete"] is True
    assert sorted(pool.entered()) == ["S1", "S2"]


async def test_stories_that_declared_nothing_are_recorded_as_unchecked_not_as_safe() -> None:
    """A story may declare no `writes_under`, so declining is an ordinary outcome — and a zero must stay
    distinguishable from "nothing was examined".

    The dispatcher runs each undeclared story alone, because nothing is known about where it writes. Both
    stories are still built.
    """
    pool = Pool(plans={"S1": plan_for("S1"), "S2": plan_for("S2")})
    node = DevPool(pool, None)
    result = await node.invoke_async(node_input(design_of(story_of("S1"), story_of("S2"))))
    record = fan_out_of(result)
    assert record["disjointness"] == "undeclared"
    assert record["overlaps"] == []
    assert record["wave"] == ["S1"] and record["tail"] == ["S2"], "each ran alone"
    assert not pool.together("S1", "S2")
    assert record["complete"] is True


async def test_declared_and_disjoint_wave_stories_run_together_and_say_so() -> None:
    stories = (writes(story_of("S1"), "src/a"), writes(story_of("S2"), "src/b"))
    pool = Pool(plans={"S1": plan_for("S1"), "S2": plan_for("S2")})
    node = DevPool(pool, None)
    result = await node.invoke_async(node_input(design_of(*stories)))
    assert fan_out_of(result)["disjointness"] == "checked"
    assert pool.order() == ["enter:S1", "enter:S2", "exit:S1", "exit:S2"]


async def test_the_check_is_scoped_to_the_wave_not_to_every_story() -> None:
    """An unscoped check would refuse 43% of the real designs on disk.

    Two stories sharing a file are a hazard only when something writes both at once, and a tail story
    never overlaps a wave story in time. So a shared path between the wave and the tail is not a finding.
    """
    stories = (
        writes(story_of("S1"), "src/shared"),
        writes(story_of("S2", depends_on=["S1"]), "src/shared"),
    )
    pool = Pool(plans={"S1": plan_for("S1"), "S2": plan_for("S2")})
    node = DevPool(pool, None)
    result = await node.invoke_async(node_input(design_of(*stories)))
    record = fan_out_of(result)
    assert record["overlaps"] == []
    assert record["disjointness"] == "checked"


#
# --- Completeness: the report the route check cannot make ------------------------------------------
#


async def test_a_complete_fan_out_says_so_and_names_what_it_assigned() -> None:
    pool = Pool(plans={"S1": plan_for("S1"), "S2": plan_for("S2")})
    node = DevPool(pool, None)
    result = await node.invoke_async(node_input(design_of(story_of("S1"), story_of("S2"))))
    record = fan_out_of(result)
    assert record["complete"] is True
    assert record["missing"] == []
    assert record["assigned"] == ["S1", "S2"]
    assert record["produced"] == ["S1", "S2"]
    assert record["wave_limit"] == WAVE_LIMIT


async def test_a_story_whose_child_produced_nothing_is_the_only_detector_there_is() -> None:
    """The route check cannot see inside a node: an internal fan-out produces no
    `execution_order` entry, so a silently skipped story has no other detector at all. This is that
    report, and it is a report rather than an enforcement — exactly as the route check is."""
    pool = Pool(plans={"S1": plan_for("S1")})
    node = DevPool(pool, None)
    result = await node.invoke_async(
        node_input(design_of(story_of("S1"), story_of("S2"), story_of("S3")))
    )
    record = fan_out_of(result)
    assert record["complete"] is False
    assert record["missing"] == ["S2", "S3"]
    assert any("produced no plan" in finding for finding in record["findings"])


async def test_a_cycle_in_the_story_graph_is_recorded_and_still_fanned_out() -> None:
    """`UserStory.depends_on` is validated nowhere, so refusing here would kill a run over an ordering
    claim nothing ever checked, after the design has been paid for."""
    stories = (
        story_of("S1"),
        story_of("S2", depends_on=["S3"]),
        story_of("S3", depends_on=["S2"]),
    )
    pool = Pool(plans={sid: plan_for(sid) for sid in ("S1", "S2", "S3")})
    node = DevPool(pool, None)
    result = await node.invoke_async(node_input(design_of(*stories)))
    record = fan_out_of(result)
    assert record["partition"] == "cycle"
    assert record["complete"] is True
    assert sorted(record["assigned"]) == ["S1", "S2", "S3"]
    assert any("wait on each other" in finding for finding in record["findings"])


async def test_the_merges_own_findings_reach_the_record() -> None:
    """A dropped cross-slice dependency is a fact about the plan a human is handed, so it is not left
    inside the pure function that found it."""
    pool = Pool(
        plans={
            "S1": slice_of("S1", task("1", stories=["S1"], reqs=["R-1"], depends_on=["99"])),
            "S2": plan_for("S2"),
        }
    )
    node = DevPool(pool, None)
    result = await node.invoke_async(node_input(design_of(story_of("S1"), story_of("S2"))))
    assert any("no slice of this run holds" in f for f in fan_out_of(result)["findings"])


async def test_the_per_slice_test_commands_are_recorded_beside_the_merged_one() -> None:
    """The merge rule requires the originals be kept; the record is where they are kept."""
    from tests.unit.test_task_gate import implementation

    pool = Pool(
        plans={
            "S1": slice_of(
                "S1",
                task("1", stories=["S1"], reqs=["R-1"], done=True),
                impl=implementation(test_command="cd a && mvn test"),
            ),
            "S2": slice_of(
                "S2",
                task("1", stories=["S2"], reqs=["R-1"], done=True),
                impl=implementation(test_command="cd b && mvn test"),
            ),
        }
    )
    node = DevPool(pool, None)
    result = await node.invoke_async(node_input(design_of(story_of("S1"), story_of("S2"))))
    record = fan_out_of(result)
    assert record["test_commands"] == ["cd a && mvn test", "cd b && mvn test"]
    merged_plan = parse_task_plan(only_result(result))
    assert merged_plan.implementation is not None
    assert merged_plan.implementation.test_command == "(cd a && mvn test) && (cd b && mvn test)"


#
# --- The record: `trace.jsonl` and `ledger.json`, and the three consumers it must not disturb -------
#


async def test_the_fan_out_is_recorded_in_both_the_trace_and_the_ledger(tmp_path: Path) -> None:
    """Both, because they answer different questions.

    The trace line is what a reader greps; the ledger key is what survives a crash and what a consumer
    outside the graph reads without parsing the log — an aggregate harvested only at the end is lost by
    every failure before the end.
    """
    led = _ledger(tmp_path)
    pool = Pool(plans={"S1": plan_for("S1")})
    node = DevPool(pool, led)
    await node.invoke_async(node_input(design_of(story_of("S1"))))
    events = [e for e in trace_events(led) if e.get("phase") == PHASE_FANOUT]
    assert len(events) == 1
    assert events[0]["node"] == DEVELOPER_NODE
    assert events[0]["assigned"] == ["S1"]
    assert led[LEDGER_FAN_OUT]["assigned"] == ["S1"]
    assert led[LEDGER_FAN_OUT]["complete"] is True


async def test_the_new_trace_kind_is_invisible_to_all_three_of_its_consumers(
    tmp_path: Path,
) -> None:
    """`docs/operator-guide.md`'s rule for a new kind: check it against `phase == "exit"`, `node == "guidance"`, and
    `recount_events`.

    The traceability matrix keeps `phase == "exit"`, the guidance provenance table keeps
    `node == "guidance"`, and the recount counts only `node in {"model", "tool"}` at `phase == PHASE_CALL`.
    This event is none of those, so it can coexist.
    """
    from autonomous_agent.activity import recount_events

    led = _ledger(tmp_path)
    node = DevPool(Pool(plans={"S1": plan_for("S1")}), led)
    await node.invoke_async(node_input(design_of(story_of("S1"))))
    events = trace_events(led)
    ours = [e for e in events if e.get("phase") == PHASE_FANOUT]
    assert ours, "the event must actually have been written for this test to mean anything"
    for event in ours:
        assert event["phase"] != "exit", "would add a row to the traceability matrix"
        assert event["node"] != "guidance", "would add a row to the guidance provenance table"
        assert event["node"] not in {"model", "tool"}, "would be counted as a turn or a tool call"
    assert recount_events(events) == recount_events([e for e in events if e not in ours])


async def test_the_record_uses_the_existing_role_value_rather_than_a_new_one(
    tmp_path: Path,
) -> None:
    """A new *value* of `role` has to be checked against every reader of that field; `developer` is one
    every reader already folds through `config.role_family` unchanged."""
    led = _ledger(tmp_path)
    node = DevPool(Pool(plans={"S1": plan_for("S1")}), led)
    await node.invoke_async(node_input(design_of(story_of("S1"))))
    event = next(e for e in trace_events(led) if e.get("phase") == PHASE_FANOUT)
    assert event["role"] == DEVELOPER_NODE


async def test_a_ledgerless_dispatcher_records_nothing_and_still_works() -> None:
    """The dry-run build path has no run to write into, and `log_audit_event` already no-ops for it."""
    node = DevPool(Pool(plans={"S1": plan_for("S1")}), None)
    result = await node.invoke_async(node_input(design_of(story_of("S1"))))
    assert fan_out_of(result)["complete"] is True


async def test_a_ledger_that_refuses_a_write_does_not_cost_the_run_its_plan(tmp_path: Path) -> None:
    """The record is observational; the plan is the deliverable."""

    class Hostile(dict):  # type: ignore[type-arg]
        def __setitem__(self, key: Any, value: Any) -> None:
            if key == LEDGER_FAN_OUT:
                raise RuntimeError("no room")
            super().__setitem__(key, value)

    led = Hostile(_ledger(tmp_path))
    node = DevPool(Pool(plans={"S1": plan_for("S1")}), led)  # type: ignore[arg-type]
    result = await node.invoke_async(node_input(design_of(story_of("S1"))))
    assert [t.id for t in parse_task_plan(only_result(result)).tasks] == ["S1/1"]


#
# --- The handoff: one recording of the node's input, written by the node ---------------------------
#


async def test_the_dispatcher_records_the_nodes_input_once(tmp_path: Path) -> None:
    """N children under one filename would leave `sa_to_dev.md` holding whichever slice was written
    first while claiming to be what the node received — and `handoffs.py` makes that first-writer-wins
    rather than a crash, which is precisely why it would be silent."""
    led = _ledger(tmp_path)
    node = DevPool(Pool(plans={"S1": plan_for("S1"), "S2": plan_for("S2")}), led)
    await node.invoke_async(node_input(design_of(story_of("S1"), story_of("S2"))))
    primary = Path(led["artifacts_dir"]) / "sa_to_dev.md"
    assert primary.exists()
    overflow = list((Path(led["artifacts_dir"]) / "handoffs").glob("**/invocation-*.md"))
    assert overflow == [], "one writer, so nothing is diverted to the overflow directory"


async def test_the_recording_is_the_whole_input_not_one_childs_slice(tmp_path: Path) -> None:
    """It is the *node's* input. A recording that held one story would misdescribe the handoff.

    **The design block is a manifest rather than the bytes**, so the whole-input claim is checked against
    the manifest's own item count: `design.stories` carries two, which is what this node received and
    what neither child was sent. `handoffs.py` points at `design.json` in the same run directory instead
    of copying it into this record, so the prose is there and not here. A recording that held one child's
    slice fails this test on the item count.
    """
    led = _ledger(tmp_path)
    node = DevPool(Pool(plans={"S1": plan_for("S1"), "S2": plan_for("S2")}), led)
    await node.invoke_async(
        node_input(
            design_of(story_of("S1"), story_of("S2"), markdown="# whole design\n\nARCHITECT PROSE"),
            prompt="build the thing",
        )
    )
    page = (Path(led["artifacts_dir"]) / "sa_to_dev.md").read_text()
    stories = [line for line in page.splitlines() if line.startswith("| `design.stories` |")]
    assert len(stories) == 1, page
    assert stories[0].endswith("| 2 |"), f"both stories, not one child's slice: {stories[0]}"
    markdown = [line for line in page.splitlines() if line.startswith("| `design.markdown` |")]
    assert len(markdown) == 1 and markdown[0].endswith("| - |"), markdown
    assert "`design.json`" in page, "the manifest names the file that holds the design"
    assert "ARCHITECT PROSE" not in page, "summarised rather than reproduced - the pointer's point"
    assert "Original Task: build the thing" in page
    assert "not the design document" not in page, "that sentence belongs to a slice, not the input"


async def test_the_recording_reports_the_same_block_count_the_agent_hook_would(
    tmp_path: Path,
) -> None:
    """The two routes are one instrument, and this is what holds them to it: the SDK wraps a
    `list[ContentBlock]` as one user message whose content *is* the list, so four blocks in gives one
    message of four blocks — the same page a `NodeInputRecorder` on an Agent would have written."""
    led = _ledger(tmp_path)
    node = DevPool(Pool(plans={"S1": plan_for("S1")}), led)
    await node.invoke_async(node_input(design_of(story_of("S1"))))
    page = (Path(led["artifacts_dir"]) / "sa_to_dev.md").read_text()
    assert "## Input (4 content block(s))" in page
    assert "### Message 1 (user), block 1" in page
    assert "### Message 1 (user), block 4" in page


#
# --- No design in the input: not fanning out, rather than a lost run ------------------------------
#


async def test_a_task_with_no_design_runs_the_single_developer_instead(tmp_path: Path) -> None:
    """Unreachable on the graph's wiring — the only edge in is `design_gate -> developer` on `design_ready`.

    Survivable rather than fatal is the point: this module's own rule is that a fan-out which refuses is
    strictly worse than not fanning out, and the single Developer *is* not fanning out.
    """
    led = _ledger(tmp_path)
    fallback = Child("whole-run", plan=plan_for("S1"))
    node = DevPool(Pool(), led, fallback=fallback)
    result = await node.invoke_async("just some prose, no payload at all")
    assert fallback.calls == 1
    assert fallback.seen_task == "just some prose, no payload at all"
    assert [t.id for t in parse_task_plan(only_result(result)).tasks] == ["1"]


async def test_the_fallback_keeps_the_recording_for_its_own_hook(tmp_path: Path) -> None:
    """The fallback Agent carries its own `NodeInputRecorder`; the dispatcher driving one too would send
    the real recording to the overflow directory."""
    led = _ledger(tmp_path)
    node = DevPool(Pool(), led, fallback=Child("whole-run", plan=plan_for("S1")))
    await node.invoke_async("no payload")
    assert not (Path(led["artifacts_dir"]) / "sa_to_dev.md").exists()


async def test_the_fall_back_is_recorded_so_it_is_never_silent(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    node = DevPool(Pool(), led, fallback=Child("whole-run", plan=plan_for("S1")))
    await node.invoke_async("no payload")
    event = next(e for e in trace_events(led) if e.get("phase") == PHASE_FANOUT)
    assert event["fell_back"] is True
    assert event["complete"] is False
    assert any("no design_gate payload" in finding for finding in event["findings"])


async def test_a_multiagent_result_from_the_fallback_is_passed_straight_back() -> None:
    """A `FunctionNode` already produces one, and re-wrapping would nest it a level deeper and change
    what `Graph._build_node_input` stringifies — `nodes/integration.py` makes the same choice."""
    inner = FunctionNode(lambda text, state: {"tasks": []}, name="developer")
    node = DevPool(Pool(), None, fallback=inner)
    result = await node.invoke_async("no payload")
    assert isinstance(result, MultiAgentResult)
    assert list(result.results) == ["developer"]


async def test_no_fallback_and_no_design_still_returns_a_result_the_gate_can_refuse() -> None:
    node = DevPool(Pool(), None, fallback=None)
    result = await node.invoke_async("no payload")
    assert result.status == Status.COMPLETED
    with pytest.raises(ValueError):
        parse_task_plan(only_result(result))
    assert fan_out_of(result)["complete"] is False


#
# --- The builder ---------------------------------------------------------------------------------
#


def test_the_builder_reads_like_its_neighbour_and_returns_a_fresh_instance() -> None:
    """A fresh instance per `build_graph` call also satisfies the SDK's duplicate-instance check, which
    compares `id(executor)`."""
    pool = Pool()
    first = build_dev_pool(pool, None)
    second = build_dev_pool(pool, None)
    assert isinstance(first, DevPool)
    assert first is not second
    assert first.name == DEVELOPER_NODE


def test_the_dispatcher_holds_no_attribute_the_graph_would_deepcopy() -> None:
    """`GraphNode.__post_init__` deep-copies `messages`, `state` and `_model_state` by `hasattr`, and
    `reset_executor_state` writes them back. A dispatcher holding N Agents under one of those names
    would have them silently copied on every graph build."""
    node = build_dev_pool(Pool(), None)
    for reserved in ("messages", "state", "_model_state"):
        assert not hasattr(node, reserved), reserved


#
# --- Retry accounting: one strategy per child ------------------------------------------------------
#
# A retry strategy shared by the children lets one child's failures consume a peer's bound and a peer's
# success reset the failing child's ladder. These tests drive the real `TransientModelRetry` objects
# `roles.factory.developer_factory` builds, with a `RetryEvent` shim, and measure both directions of
# the hazard against them.


def _timeout_event() -> Any:
    """The `RetryEvent` shim and the transient failure it carries."""
    from types import SimpleNamespace

    from botocore.exceptions import ReadTimeoutError

    return SimpleNamespace(
        exception=ReadTimeoutError(endpoint_url="https://bedrock-runtime.us-east-1.amazonaws.com"),
        stop_response=None,
        retry=False,
        agent=SimpleNamespace(messages=[], system_prompt="", tool_names=[]),
    )


def _success_event() -> Any:
    from types import SimpleNamespace

    return SimpleNamespace(
        exception=None,
        stop_response=SimpleNamespace(stop_reason="end_turn", message={}),
        retry=False,
        agent=SimpleNamespace(messages=[], system_prompt="", tool_names=[]),
    )


def _factory(tmp_path: Path) -> tuple[Any, RunLedger]:
    """The real `developer_factory`, with each child's backoff flattened to zero.

    The strategies are the ones the factory built — that is the point of these tests — and only their
    delay is changed, on the instance, after the fact. `build_model_retry`'s own signature carries
    `initial_delay`/`max_delay` and says they "are here for tests, which must not sleep out a real
    backoff ladder"; `developer_factory` does **not** expose them, so the flattening happens here.
    Without it these five tests would sleep ~40 s.
    """
    from autonomous_agent.config import Settings
    from autonomous_agent.ledger import new_run
    from autonomous_agent.roles.factory import developer_factory

    settings = Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_AUTHORITY_MODEL": "a",
            "AA_IMPLEMENTER_MODEL": "i",
        }
    )
    led = new_run(settings, "r1")
    real = developer_factory(
        settings, lorekeeper_tools=[], workspace=Path(led["workspace"]), ledger=led
    )

    def build(story: str) -> Any:
        agent = real(story)
        agent._retry_strategy._initial_delay = 0
        agent._retry_strategy._max_delay = 0
        return agent

    return build, led


async def test_one_childs_timeout_does_not_consume_a_peers_retry_budget(tmp_path: Path) -> None:
    """The starvation half. Shared, dev 1's single timeout leaves dev 2 with `retry_granted=False` and
    the run dies on a peer's transport blip; each child owning its own strategy is what removes it.
    """
    build, led = _factory(tmp_path)
    strategies = [build(f"S{i}")._retry_strategy for i in (1, 2, 3)]
    assert len({id(s) for s in strategies}) == 3, "one strategy per child, never one shared"
    assert "model_retries" not in led or led["model_retries"] == {}
    for strategy in strategies:
        event = _timeout_event()
        await strategy._handle_after_model_call(event)
        assert event.retry is True, "every child gets its own first retry"
        assert strategy._current_attempt == 1


async def test_a_peers_success_cannot_unbound_another_childs_retry_ladder(tmp_path: Path) -> None:
    """The other half: a child granted more retries than its own bound.

    A shared instance's `_reset_retry_state` fires on a *peer's* success, so the failing child starts a
    fresh ladder every round. Driven here against the real per-child strategies for four rounds: the
    failing child is granted retries up to its own bound and no further.
    """
    build, led = _factory(tmp_path)
    failing = build("S1")._retry_strategy
    succeeding = build("S2")._retry_strategy
    granted = 0
    for _round in range(4):
        fail = _timeout_event()
        await failing._handle_after_model_call(fail)
        granted += 1 if fail.retry else 0
        await succeeding._handle_after_model_call(_success_event())
    bound = failing._max_attempts
    assert granted <= bound, f"granted {granted} retries under a bound of {bound}"
    assert led["model_retries"]["developer[S1]"] <= bound
    assert "developer[S2]" not in led.get("model_retries", {})


async def test_each_childs_retries_are_counted_under_its_own_name(tmp_path: Path) -> None:
    """`ledger['model_retries']` holds one key per child, so
    no child's retries are attributed to another's."""
    build, led = _factory(tmp_path)
    for story in ("S1", "S2"):
        strategy = build(story)._retry_strategy
        await strategy._handle_after_model_call(_timeout_event())
    assert sorted(led["model_retries"]) == ["developer[S1]", "developer[S2]"]
    assert set(led["model_retries"].values()) == {1}


async def test_one_childs_exhaustion_artifact_cannot_overwrite_a_peers(tmp_path: Path) -> None:
    """`_document_exhaustion` names its file from the role, so a shared name would mean last-writer-wins on
    the one artifact that says why a run died."""
    build, led = _factory(tmp_path)
    for story in ("S1", "S2"):
        strategy = build(story)._retry_strategy
        for _ in range(strategy._max_attempts + 2):
            await strategy._handle_after_model_call(_timeout_event())
    written = sorted(p.name for p in Path(led["run_dir"]).rglob("failed-request-*.md"))
    assert written == ["failed-request-developer[S1].md", "failed-request-developer[S2].md"]


def test_a_child_and_the_whole_run_developer_resolve_the_same_configuration(tmp_path: Path) -> None:
    """`Settings.model_for` is a plain dict lookup over `ROLE_TIERS` and raises `KeyError` for
    `developer[S1]` — measured. So the label is folded through `config.role_family` before configuration
    is resolved, while the recorder, guardrail and retry *key* keep it. One is configuration, the other
    is accounting, and this is the assertion that they have not become the same string."""
    build, _ = _factory(tmp_path)
    child = build("S1")
    assert child.name == "developer[S1]"
    assert child._retry_strategy._max_attempts >= 1
    assert child.model.config["model_id"] == "i"


#
# --- The seam to `task_gate` -----------------------------------------------------------------------
#


async def test_the_merged_payload_passes_the_unmodified_task_gate(tmp_path: Path) -> None:
    """The merged payload passes `task_gate`, driven from the dispatcher's own output.

    The gate checks reverse requirement coverage over the union, every cited story known, every task id
    unique, every `depends_on` resolving, and the dependency graph acyclic.
    """
    from tests.unit.test_task_gate import _ledger as gate_ledger

    led, settings = gate_ledger(tmp_path, requirement_ids=["R-1"], story_ids=["S1", "S2"])
    pool = Pool(plans={"S1": plan_for("S1", "1", "2"), "S2": plan_for("S2", "1")})
    node = DevPool(pool, led)
    fanned = await node.invoke_async(node_input(design_of(story_of("S1"), story_of("S2"))))

    from autonomous_agent.nodes.task_gate import build_task_gate, tasks_ready, tasks_rejected

    gated = await build_task_gate(led, settings).invoke_async(only_result(fanned), led)
    # The two edge predicates read the *graph state* rather than a string, so they are asked the way
    # `Graph.should_traverse` asks them — the pair is exhaustive and mutually exclusive by construction,
    # and asserting both is what shows the merged payload did not land in the gap between them.
    state = SimpleNamespace(
        results={"task_gate": NodeResult(result=gated, status=Status.COMPLETED)}
    )
    assert tasks_ready(state, invocation_state={}) is True
    assert tasks_rejected(state, invocation_state={}) is False
    assert led["task_ids"] == ["S1/1", "S1/2", "S2/1"]
    assert (Path(led["run_dir"]) / "tasks.md").exists()


async def test_the_run_records_one_guidance_report_for_the_developer_not_one_per_child(
    tmp_path: Path,
) -> None:
    """Guidance is recorded **once for `developer`**, merged from the children.

    And the route matters, because it is the reason the dispatcher needs no code for this at all:
    `record_guidance` is called by the **gate**, never by a role, so `task_gate` records whatever
    `TaskPlan.guidance` the merged plan carries. `AUTHORING_ROLES` and `SPEC_ARTIFACTS` are joined
    positionally, so a fourth guidance row would give the provenance table a row with no role — which is
    exactly what N children recording under their own labels would have produced.
    """
    from autonomous_agent.contracts import GuidanceRecord
    from tests.unit.test_task_gate import _ledger as gate_ledger

    led, settings = gate_ledger(tmp_path, requirement_ids=["R-1"], story_ids=["S1", "S2"])
    pool = Pool(
        plans={
            "S1": plan_for(
                "S1",
                guidance=GuidanceRecord(
                    queries=["how S1"], sources=["lorekeeper::a"], fallback_used=False, summary="a"
                ),
            ),
            "S2": plan_for(
                "S2",
                guidance=GuidanceRecord(
                    queries=["how S2"],
                    sources=[],
                    fallback_used=True,
                    fallback_file="guidance/steering/tasks.md",
                    summary="b",
                ),
            ),
        }
    )
    node = DevPool(pool, led)
    fanned = await node.invoke_async(node_input(design_of(story_of("S1"), story_of("S2"))))

    from autonomous_agent.nodes.task_gate import build_task_gate

    await build_task_gate(led, settings).invoke_async(only_result(fanned), led)
    rows = [
        event
        for event in trace_events(led)
        if event.get("node") == "guidance" and event.get("phase") == "exit"
    ]
    assert len(rows) == 1, rows
    assert rows[0]["role"] == "developer", "not `developer[S1]`; the table joins on the bare name"
    assert rows[0]["artifact"] == "tasks.md"
    assert rows[0]["queries"] == ["how S1", "how S2"], "the union, so no child's search is lost"
    assert rows[0]["sources"] == ["lorekeeper::a"]
    assert rows[0]["fallback_used"] is True, "any child falling back is the finding"
    assert rows[0]["fallback_file"] == "guidance/steering/tasks.md"


async def test_a_duplicated_story_id_resolves_to_one_story_everywhere(tmp_path: Path) -> None:
    """The story the check looks at must be the story that gets built.

    The disjointness check reads `writes_under` from the story object the loop resolves first-wins. With
    the shape below a last-wins reading would see `S1 -> src/b/deep`, call `S1` and `S2` overlapping and
    demote `S2` out of the wave, while the `S1` actually built claims `src/a` and overlaps nothing. The
    direction that loses work is the inverse: a real overlap between the two stories that *run* going
    unseen. `UserStory.id` is validated nowhere, so this is reachable from real data.
    """
    stories = (
        writes(story_of("S1"), "src/a"),
        writes(story_of("S2"), "src/b"),
        writes(story_of("S1"), "src/b/deep"),
    )
    pool = Pool(plans={"S1": plan_for("S1"), "S2": plan_for("S2")})
    node = DevPool(pool, None)
    result = await node.invoke_async(node_input(design_of(*stories)))
    record = fan_out_of(result)
    assert record["disjointness"] == "checked", record["overlaps"]
    assert record["overlaps"] == []
    assert record["wave"] == ["S1", "S2"], "neither story is demoted, because neither overlaps"
    assert record["assigned"] == ["S1", "S2"], "the duplicate is unassignable, not a third story"
    assert any("declared more than once" in finding for finding in record["findings"])
    # And one note was built for S1, naming the one page `stories/S1.md` — which `design_gate` writes
    # from the *first* S1, the one `partition_stories` kept.
    assert note_seen_by(pool, "S1").count(f"- `{story_path('S1')}` — ") == 1


async def test_a_story_nobody_could_assign_makes_the_fan_out_incomplete(tmp_path: Path) -> None:
    """A story that was never assigned makes the fan-out incomplete.

    `complete` answers "did every **assigned** story produce a plan", and a story that was never assigned
    is not in that question: a design with three stories and two distinct ids builds two children and
    merges two plans, with one story's work never attempted.

    `declared` is what closes it — how many stories the design has, beside how many could be assigned — and
    a **count** rather than a list because the missing story **cannot be named**: it shares its id with the
    one that was built, so there is no id that identifies it. The finding names the cause instead.

    `UserStory.id` is validated nowhere — no format, no uniqueness, no `Design` model validator — so
    `design_gate` accepts this design and the partition repairs rather than refuses it.
    """
    stories = (story_of("S1"), story_of("S1"), story_of("S2"))
    pool = Pool(plans={"S1": plan_for("S1"), "S2": plan_for("S2")})
    node = DevPool(pool, None)

    result = await node.invoke_async(node_input(design_of(*stories)))

    record = fan_out_of(result)
    assert record["declared"] == 3, "three story objects, whatever their ids"
    assert record["assigned"] == ["S1", "S2"], "the duplicate is unassignable, not a third story"
    assert (
        record["missing"] == []
    ), "nothing that was assigned failed, which is why `missing` misses it"
    assert record["complete"] is False, "and the fan-out still did not deliver the design"
    assert any("could not be assigned" in finding for finding in record["findings"]), record[
        "findings"
    ]
    # The plans that did come back are still delivered: this is a refusal downstream, not a lost merge.
    assert [t.id for t in parse_task_plan(only_result(result)).tasks] == ["S1/1", "S2/1"]


async def test_a_design_whose_every_story_was_assigned_reports_that_as_complete() -> None:
    """The other side of the same key, so `declared` cannot quietly refuse every ordinary run."""
    pool = Pool(plans={"S1": plan_for("S1"), "S2": plan_for("S2")})
    result = await DevPool(pool, None).invoke_async(
        node_input(design_of(story_of("S1"), story_of("S2")))
    )
    record = fan_out_of(result)
    assert (record["declared"], record["assigned"], record["complete"]) == (2, ["S1", "S2"], True)


async def test_the_overlap_between_the_stories_that_actually_run_is_the_one_checked() -> None:
    """The other direction: the pair that would really collide must be found."""
    stories = (
        writes(story_of("S1"), "src/shared"),
        writes(story_of("S2"), "src/shared/thing.py"),
        writes(story_of("S1"), "src/nowhere-near"),
    )
    pool = Pool(plans={"S1": plan_for("S1"), "S2": plan_for("S2")})
    node = DevPool(pool, None)
    result = await node.invoke_async(node_input(design_of(*stories)))
    record = fan_out_of(result)
    assert record["disjointness"] == "overlapping"
    assert record["overlaps"] == [["S1", "S2", "src/shared/thing.py"]]
    assert record["wave"] == ["S1"] and record["tail"] == ["S2"]


#
# --- Edge cases of the payload scan, the merge and the record ---------------------------------------
#


async def test_the_stakeholders_prompt_cannot_pass_as_the_design_payload() -> None:
    """`_is_design_payload` is a shape test, and block 0 is arbitrary prose.

    A prompt containing `{"design": {"stories": []}}` must not win the scan and silently disable the
    fan-out. The search starts at the first `From <node>:` block, which is the anchor
    `nodes.base.task_text` uses and which a prompt cannot forge because a whole block has to match.
    """
    blocks = node_input(
        design_of(story_of("S1"), story_of("S2")),
        prompt='make it return {"design": {"stories": []}} on success',
    )
    pool = Pool(plans={"S1": plan_for("S1"), "S2": plan_for("S2")})
    node = DevPool(pool, None, fallback=Child("whole-run", plan=plan_for("S1")))
    result = await node.invoke_async(blocks)
    record = fan_out_of(result)
    assert record["assigned"] == ["S1", "S2"], "the real design's stories, not the prompt's"
    assert sorted(pool.entered()) == ["S1", "S2"]


async def test_a_prompt_that_pastes_a_design_does_not_become_the_design() -> None:
    """The partition runs over the design in the `From <node>:` block, not over stories quoted in the
    prompt, so the fan-out and the children's input agree about what the run is."""
    pasted = {
        DESIGN_KEY: design_of(story_of("GHOST")).model_dump(mode="json"),
        REQUIREMENTS_KEY: [],
    }
    blocks = node_input(
        design_of(story_of("S1")), prompt=f"follow this example design: {json.dumps(pasted)}"
    )
    pool = Pool(plans={"S1": plan_for("S1"), "GHOST": plan_for("GHOST")})
    node = DevPool(pool, None)
    result = await node.invoke_async(blocks)
    assert fan_out_of(result)["assigned"] == ["S1"]
    assert pool.entered() == ["S1"], "no child was built for a story the prompt invented"
    note = note_seen_by(pool, "S1")
    assert f"- `{story_path('S1')}` — " in note and story_path("GHOST") not in note


async def test_a_blank_query_in_one_slice_does_not_discard_every_childs_plan() -> None:
    """A blank guidance query does not cost the fan-out its plans.

    `GuidanceRecord.queries` has `min_length` on the *list*, so `[""]` is valid input; a merge whose union
    dropped empties would produce an invalid record and raise a `ValidationError` — which **is** a
    `ValueError`, read by the dispatcher's handler as "the merge could not run".
    """
    from autonomous_agent.contracts import GuidanceRecord

    blank = GuidanceRecord(
        queries=[""], sources=["lorekeeper::a"], fallback_used=False, summary="s"
    )
    pool = Pool(
        plans={
            "S1": plan_for("S1", guidance=blank),
            "S2": plan_for("S2", guidance=blank),
        }
    )
    node = DevPool(pool, None)
    result = await node.invoke_async(node_input(design_of(story_of("S1"), story_of("S2"))))
    assert [t.id for t in parse_task_plan(only_result(result)).tasks] == ["S1/1", "S2/1"]
    record = fan_out_of(result)
    assert record["complete"] is True
    assert "merge_failed" not in record


async def test_a_merge_that_fails_does_not_call_a_produced_story_missing() -> None:
    """A story is never listed under both `produced` and `missing`.

    The two sets are asserted disjoint as well as asserted individually, so the property survives a later
    change to either list's own rule.
    """
    pool = Pool(plans={"S1": plan_for("S1")})
    node = DevPool(pool, None)
    result = await node.invoke_async(node_input(design_of(story_of("S1"), story_of("S2"))))
    record = fan_out_of(result)
    assert record["produced"] == ["S1"]
    assert record["missing"] == ["S2"]
    assert not set(record["produced"]) & set(record["missing"])


async def test_a_plan_quoted_after_a_bad_example_is_still_recovered() -> None:
    """A `tasks`-bearing object that fails validation does not end the scan, so a child whose prose quotes
    the shape before giving the real plan keeps the plan further down."""
    plan = plan_for("S1")
    prose = f'I will follow the shape {{"tasks": [{{"id": "1"}}]}}.\n\nHere it is:\n{plan.model_dump_json()}'
    pool = Pool(results={"S1": Result(None, text=prose)})
    node = DevPool(pool, None)
    result = await node.invoke_async(node_input(design_of(story_of("S1"))))
    assert [t.id for t in parse_task_plan(only_result(result)).tasks] == ["S1/1"]


async def test_the_trace_line_is_bounded_and_says_what_it_dropped(tmp_path: Path) -> None:
    """`log_audit_event`'s 8 KB budget is enforced by dropping an `args` key this event does not have, so
    the dispatcher caps the fan-out event itself.

    The capped line names every list that was cut and points at the ledger, which keeps all of them.
    """
    names = [f"S{i}" for i in range(1, 31)]
    led = _ledger(tmp_path)
    pool = Pool(plans={sid: plan_for(sid) for sid in names})
    node = DevPool(pool, led)
    await node.invoke_async(node_input(design_of(*(story_of(sid) for sid in names))))
    line = next(
        raw
        for raw in (Path(led["run_dir"]) / "trace.jsonl").read_text().splitlines()
        if f'"{PHASE_FANOUT}"' in raw
    )
    assert len(line.encode()) < 8192, len(line.encode())
    event = json.loads(line)
    assert len(event["assigned"]) == 21, "20 entries plus the count of what was dropped"
    assert "«10 more»" in event["assigned"]
    assert "assigned (30)" in event["truncated_here"]
    assert LEDGER_FAN_OUT in event["truncated_here"]
    # The ledger keeps every one of them, which is the half the trace's cap relies on.
    assert led[LEDGER_FAN_OUT]["assigned"] == names
    assert json.dumps(led[LEDGER_FAN_OUT])


async def test_a_demoted_story_is_recorded_beside_the_finding_that_named_it() -> None:
    """`check_wave_disjoint` composes "would be written at the same time", which is true when it looks
    and false after the wave is narrowed. The record carries the wave that was proposed, the story that
    was demoted, and a line saying the earlier findings describe what would have happened rather than
    what did."""
    stories = (writes(story_of("S1"), "src/a"), writes(story_of("S2"), "src/a/deep"))
    pool = Pool(plans={"S1": plan_for("S1"), "S2": plan_for("S2")})
    node = DevPool(pool, None)
    result = await node.invoke_async(node_input(design_of(*stories)))
    record = fan_out_of(result)
    assert record["proposed_wave"] == ["S1", "S2"]
    assert record["demoted"] == ["S2"]
    assert record["wave"] == ["S1"]
    # The held-back story "did not start in the first round": it starts the moment the one it overlaps
    # is done.
    assert any("did not start in the first round" in f for f in record["findings"])
    assert any("not what did" in f for f in record["findings"])
    assert any("S2 was held back" in f and "S1" in f for f in record["findings"]), record[
        "findings"
    ]


async def test_a_wave_nothing_was_demoted_from_records_no_demotion() -> None:
    stories = (writes(story_of("S1"), "src/a"), writes(story_of("S2"), "src/b"))
    pool = Pool(plans={"S1": plan_for("S1"), "S2": plan_for("S2")})
    node = DevPool(pool, None)
    result = await node.invoke_async(node_input(design_of(*stories)))
    record = fan_out_of(result)
    assert record["demoted"] == []
    assert record["proposed_wave"] == record["wave"]
    assert not any("did not start in the first round" in f for f in record["findings"])


async def test_one_story_listing_one_path_twice_is_not_two_stories() -> None:
    """The duplicate-path finding counts stories, not *claims*: a test file listed in both `tests_added`
    and `files_modified` — the shape the Developer's own prompt asks for — is not reported as
    `claimed by 2 stories (S1, S1)`."""
    from tests.unit.test_task_gate import implementation

    pool = Pool(
        plans={
            "S1": slice_of(
                "S1",
                task("1", stories=["S1"], reqs=["R-1"], done=True),
                impl=implementation(
                    files_modified=["tests/test_thing.py"], tests_added=["tests/test_thing.py"]
                ),
            )
        }
    )
    node = DevPool(pool, None)
    result = await node.invoke_async(node_input(design_of(story_of("S1"))))
    assert not any("claimed by" in f for f in fan_out_of(result)["findings"])


async def test_every_per_story_slice_is_recorded_in_one_file(tmp_path: Path) -> None:
    """`sa_to_dev.md` is what the *node* received, and on a fan-out no child received it.

    So the slices are recorded too, or what each child was actually asked is recoverable only by
    re-deriving it from the code.
    """
    led = _ledger(tmp_path)
    pool = Pool(plans={"S1": plan_for("S1"), "S2": plan_for("S2")})
    node = DevPool(pool, led)
    await node.invoke_async(
        node_input(
            design_of(story_of("S1"), story_of("S2"), markdown="# whole design\n\nARCHITECT PROSE")
        )
    )
    page = (Path(led["artifacts_dir"]) / SA_TO_DEV_SLICES).read_text()
    assert "child developer[S1]" in page
    assert "child developer[S2]" in page
    assert "ARCHITECT PROSE" not in page, "a note does not carry the architect's document"
    assert page.count("# Hand-off for story ") == 2, "one story note per story (24/09/2026)"


async def test_the_slice_record_names_its_story_rather_than_relying_on_order(
    tmp_path: Path,
) -> None:
    """The story a section belongs to is stated, so a reader never has to count sections against an
    assignment list — and no story id reaches a path.
    """
    led = _ledger(tmp_path)
    pool = Pool(plans={"S1": plan_for("S1"), "S2": plan_for("S2")})
    node = DevPool(pool, led)
    await node.invoke_async(
        node_input(design_of(story_of("S2", depends_on=["S1"]), story_of("S1")))
    )
    page = (Path(led["artifacts_dir"]) / SA_TO_DEV_SLICES).read_text()
    # S1 has no dependency so it is the wave and is recorded first, even though the design lists S2 first.
    assert page.index("child developer[S1]") < page.index("child developer[S2]")
    assert not list(Path(led["artifacts_dir"]).glob("**/S1*")), "no story id in any path"


async def test_the_two_recordings_are_written_once_each_and_do_not_collide(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    node = DevPool(Pool(plans={"S1": plan_for("S1")}), led)
    await node.invoke_async(node_input(design_of(story_of("S1"))))
    root = Path(led["artifacts_dir"])
    assert (root / "sa_to_dev.md").exists()
    assert (root / SA_TO_DEV_SLICES).exists()
    assert list((root / "handoffs").glob("**/invocation-*.md")) == []


async def test_a_ledgerless_fan_out_records_no_slices_and_still_runs() -> None:
    node = DevPool(Pool(plans={"S1": plan_for("S1")}), None)
    result = await node.invoke_async(node_input(design_of(story_of("S1"))))
    assert fan_out_of(result)["complete"] is True


#
# --- Segmented children: the fan-out slices, the engine authors, the merge is unchanged ------------
#


def _settings(tmp_path: Path, *, segment_authoring: bool = True) -> Settings:
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_RUNS_DIR": str(tmp_path),
            "AA_SEGMENT_AUTHORING": "1" if segment_authoring else "0",
        }
    )


class SegmentingPool:
    """A `build_child` handing back `StubAgent`s scripted with a sketch and its detail answers."""

    def __init__(
        self, scripts: dict[str, list[Any]], *, fails_on: dict[str, int] | None = None
    ) -> None:
        self.scripts = scripts
        self.fails_on = fails_on or {}
        self.built: list[str] = []
        self.children: dict[str, StubAgent] = {}

    def __call__(self, story: str, writes_under: Any = None) -> StubAgent:
        self.built.append(story)
        child = StubAgent(self.scripts[story], fails_on=self.fails_on.get(story))
        self.children[story] = child
        return child


async def test_a_fan_out_child_is_segmented_and_the_merge_is_unchanged(tmp_path: Path) -> None:
    """Each child authors its own story in segments, and the payload is the one an unsegmented fan-out
    of the same plans produces — byte for byte, the record included.

    The dispatcher's slicing is the same with segmenting on: every child is handed one story's `Design`
    slice, built before any child runs, and
    the segmentation happens *inside* the child's call. So the two arms below differ only in how each
    plan was produced — one response, or a sketch plus per-batch detail calls — and the merged payload,
    `FAN_OUT_COMPLETE`, `produced` and the findings are identical.

    **A child segments only when its one story needs more than one batch**, which is arithmetic rather
    than a rule: `group_by_story` cuts one story's tasks at `segment_batch`, so S-1's four tasks are two
    detail calls and S-2's single task is one. The trace says which, per story, under the role's own name.
    """
    stories = [story_of("S-1"), story_of("S-2")]
    design = design_of(*stories)
    # Plain per-story task ids, because `merge_task_plans` namespaces them with the story: the merged
    # plan below reads `S-1/1`, which is the id a one-response fan-out produces for the same slice.
    sketches = {
        "S-1": plan_sketch(*(task_skeleton(str(n), "S-1") for n in (1, 2, 3, 4))),
        "S-2": plan_sketch(task_skeleton("1", "S-2")),
    }
    batches = {
        "S-1": [
            [task(str(n), stories=["S-1"], reqs=["R-1"], steps=[]) for n in (1, 2, 3)],
            [task("4", stories=["S-1"], reqs=["R-1"], steps=[])],
        ],
        "S-2": [[task("1", stories=["S-2"], reqs=["R-1"], steps=[])]],
    }
    assembled = {story: assemble_plan(sketches[story], batches[story]) for story in ("S-1", "S-2")}
    pool = SegmentingPool(
        {
            story: [sketches[story], *(TaskDetails(tasks=group) for group in batches[story])]
            for story in ("S-1", "S-2")
        }
    )
    led = _ledger(tmp_path / "segmented")

    segmented = await DevPool(pool, led, None, _settings(tmp_path)).invoke_async(node_input(design))

    # The same fan-out, given the same plans in one response each.
    plain = await DevPool(Pool(plans=assembled), _ledger(tmp_path / "plain"), None).invoke_async(
        node_input(design)
    )
    assert payload_of_result(segmented) == payload_of_result(plain)

    record = fan_out_of(segmented)
    assert record["produced"] == ["S-1", "S-2"] and record["missing"] == []
    assert record["complete"] is True
    assert not any(finding.startswith(("S-1:", "S-2:")) for finding in record["findings"]), record[
        "findings"
    ]
    merged = parse_task_plan(only_result(segmented))
    assert merged is not None
    assert [t.id for t in merged.tasks] == ["S-1/1", "S-1/2", "S-1/3", "S-1/4", "S-2/1"]

    # The dispatcher's per-story input, unchanged in shape: one story per child, and the story note
    # reached the sketch call.
    for story in ("S-1", "S-2"):
        seen = note_in(pool.children[story].calls[0].prompt)
        assert f"# Hand-off for story {story}: " in seen
    events = [e for e in trace_events(led) if e["node"] == TRACE_NODE]
    assert [(e["role"], e["segment"], e["of"], e["items"]) for e in events] == [
        (DEVELOPER_NODE, 1, 2, ["1", "2", "3"]),
        (DEVELOPER_NODE, 2, 2, ["4"]),
        (DEVELOPER_NODE, 1, 1, ["1"]),
    ]


async def test_a_child_that_fails_a_segment_is_still_the_dispatcher_own_finding(
    tmp_path: Path,
) -> None:
    """A segment that raises inside a child costs that story and nothing else, so the tenth halt reason
    still fires on the fan-out that lost it.

    `author_in_segments` re-raises the role's own exception by design; `_child` catches `Exception`
    exactly as it does for a one-response child, so the story is named in `missing`, `complete` is
    `False` and `task_gate` refuses with `PARTIAL_FAN_OUT`. Segmentation adds no new outcome.
    """
    design = design_of(story_of("S-1"), story_of("S-2"))
    sketches = {s: plan_sketch(task_skeleton("1", s)) for s in ("S-1", "S-2")}
    pool = SegmentingPool(
        {
            "S-1": [
                sketches["S-1"],
                TaskDetails(tasks=[task("1", stories=["S-1"], reqs=["R-1"], steps=[])]),
            ],
            # S-2 answers its sketch call and then its one detail call raises.
            "S-2": [sketches["S-2"]],
        },
        fails_on={"S-2": 2},
    )
    led = _ledger(tmp_path)

    result = await DevPool(pool, led, None, _settings(tmp_path)).invoke_async(node_input(design))

    record = fan_out_of(result)
    assert record["produced"] == ["S-1"]
    assert record["missing"] == ["S-2"]
    assert record["complete"] is False
    assert any("Bedrock said no" in finding for finding in record["findings"]), record["findings"]
    assert len(pool.children["S-2"].calls) == 2, "the sketch call and the one that failed"
    failed = [
        e for e in trace_events(led) if e["node"] == TRACE_NODE and e["phase"] == SEGMENT_FAILED
    ]
    # `Settings` defaults to two retries, so the story is attempted three times by three fresh children,
    # each failing its one detail call — three `segment failed` events and three `developer/attempt`
    # events, one story missing.
    assert [e["items"] for e in failed] == [["1"]] * 3
    assert pool.built.count("S-2") == 3
    assert record["attempts"]["S-2"] == 3


async def test_children_are_not_segmented_when_the_setting_is_off(tmp_path: Path) -> None:
    """With `segment_authoring` off — and with no `Settings` at all — a child is one call."""
    design = design_of(story_of("S-1"))
    plans = {"S-1": plan_for("S-1", "1")}
    for settings in (_settings(tmp_path, segment_authoring=False), None):
        pool = Pool(plans=plans)
        led = _ledger(tmp_path / f"{settings is None}")
        result = await DevPool(pool, led, None, settings).invoke_async(node_input(design))
        assert fan_out_of(result)["complete"] is True
        assert pool.children["S-1"].calls == 1
        assert [e for e in trace_events(led) if e["node"] == TRACE_NODE] == []


# --- Reporting into the backlog, retries, and the stop ----------------------------------------------
#
# Every child reports into the design backlog (`started` / `done` / `error`, dated log lines, re-rendered
# after every change); a failed child is re-run as a fresh agent up to `settings.developer_retries` more
# times; after the last failure no new child starts and the record says so.


def _settings_retrying(retries: int, *, cap: int = 5, implement_code: bool = False) -> Settings:
    """Retries and a cap, segmenting off so a `Child` stays one call; `implement_code` for the plan-only
    retry, which fires on implementing runs only."""
    return Settings(
        lorekeeper_python=Path("/x"),
        max_concurrent_developers=cap,
        developer_retries=retries,
        segment_authoring=False,
        implement_code=implement_code,
    )


async def test_a_child_that_fails_is_re_run_as_a_fresh_agent_up_to_the_retry_count() -> None:
    """Two failures then a plan: three children built for the one story, the plan merged, attempts recorded."""
    pool = Pool(plans={"S1": plan_for("S1")}, fails_first={"S1": 2})
    node = DevPool(pool, None, settings=_settings_retrying(2))
    result = await node.invoke_async(node_input(design_of(story_of("S1"))))
    assert pool.built == ["S1", "S1", "S1"], "a fresh agent per attempt"
    record = fan_out_of(result)
    assert record["produced"] == ["S1"] and record["complete"] is True
    assert record["attempts"] == {"S1": 3}
    assert record["failed"] == [] and record["stopped"] is False
    # with no retries the first failure is the last
    pool = Pool(plans={"S1": plan_for("S1")}, fails_first={"S1": 1})
    result = await DevPool(pool, None, settings=_settings_retrying(0)).invoke_async(
        node_input(design_of(story_of("S1")))
    )
    assert pool.built == ["S1"]
    assert fan_out_of(result)["missing"] == ["S1"] and fan_out_of(result)["attempts"] == {"S1": 1}


def _stop_scenario() -> tuple[Pool, DevPool, Design]:
    """S1 fails every attempt quickly; S2 runs long; S3 depends on S2 and becomes ready only after it."""
    pool = Pool(
        plans={"S2": plan_for("S2"), "S3": plan_for("S3")},
        fails_first={"S1": 3},
        steps={"S1": 1, "S2": 40, "S3": 1},
    )
    design = design_of(
        writes(story_of("S1"), "src/s1"),
        writes(story_of("S2"), "src/s2"),
        writes(story_of("S3", depends_on=["S2"]), "src/s3"),
    )
    return pool, DevPool(pool, None, settings=_settings_retrying(2)), design


async def test_after_the_last_failure_no_new_child_starts_and_the_record_says_stopped() -> None:
    """S1's third failure lands while S2 is still running; when S2's plan makes S3 ready, S3 is not started."""
    pool, node, design = _stop_scenario()
    result = await node.invoke_async(node_input(design))
    record = fan_out_of(result)
    assert pool.built.count("S1") == 3
    assert "S3" not in pool.built, "dispatch stopped after S1 failed for the last time"
    assert record["stopped"] is True
    assert record["failed"] == ["S1"]
    assert record["attempts"] == {"S1": 3, "S2": 1}
    assert sorted(record["missing"]) == ["S1", "S3"]
    assert record["complete"] is False
    assert any("S3" in f and "stopped" in f for f in record["findings"]), record["findings"]


async def test_children_already_running_finish_and_are_recorded() -> None:
    """The stop starts nothing new; S2, already running, finishes and its plan is merged."""
    pool, node, design = _stop_scenario()
    result = await node.invoke_async(node_input(design))
    assert ("exit", "S2") in pool.log
    assert fan_out_of(result)["produced"] == ["S2"]
    assert [t.id for t in parse_task_plan(only_result(result)).tasks] == ["S2/1"]
    assert all(not child.in_flight for child in pool.children.values())


async def test_every_status_change_re_renders_the_backlog_and_the_task_file(tmp_path: Path) -> None:
    """The document on disk is the progress report: rows and dated log lines after every change."""
    from autonomous_agent.nodes.design_backlog import DESIGN_BACKLOG_DOCUMENT, DESIGN_BACKLOG_KEY

    ledger = _ledger(tmp_path)
    pool = Pool(plans={"S1": plan_for("S1")}, fails_first={"S2": 3})
    node = DevPool(pool, ledger, settings=_settings_retrying(2))
    await node.invoke_async(
        node_input(design_of(writes(story_of("S1"), "src/s1"), writes(story_of("S2"), "src/s2")))
    )
    rows = {row["id"]: row for row in ledger[DESIGN_BACKLOG_KEY]["rows"]}
    assert rows["S1"]["status"] == "done" and rows["S2"]["status"] == "error"
    assert (
        rows["S1"]["comment"] == "0/1 tasks ticked · 0 files · built —"
    ), "the stand-in plan ticks nothing"
    assert rows["S2"]["comment"].startswith("failed after 3 attempts")
    run_dir = Path(ledger["run_dir"])
    table = (run_dir / DESIGN_BACKLOG_DOCUMENT).read_text(encoding="utf-8")
    assert "| S1 | [S1](design_tasks/S1.md) |" in table and "| done |" in table
    assert "| S2 | [S2](design_tasks/S2.md) |" in table and "| error |" in table
    s2 = (run_dir / "design_tasks" / "S2.md").read_text(encoding="utf-8")
    log = s2.split("## Log")[1]
    assert "— started — attempt 1 of 3" in log
    assert "attempt 1 of 3 failed" in log and "attempt 2 of 3 failed" in log
    assert "— error — " in log
    s1 = (run_dir / "design_tasks" / "S1.md").read_text(encoding="utf-8").split("## Log")[1]
    assert "— started —" in s1 and "— done —" in s1


async def test_each_attempt_is_traced_and_logged(tmp_path: Path) -> None:
    """One `developer/attempt` event per failed attempt, naming the story, the attempt, the total and why."""
    from autonomous_agent.ledger import read_trace

    ledger = _ledger(tmp_path)
    pool = Pool(plans={"S2": plan_for("S2")}, fails_first={"S2": 2})
    node = DevPool(pool, ledger, settings=_settings_retrying(2))
    result = await node.invoke_async(node_input(design_of(story_of("S2"))))
    events = [
        e
        for e in read_trace(ledger)
        if e.get("node") == "developer" and e.get("phase") == "attempt"
    ]
    assert [(e["story"], e["attempt"], e["of"]) for e in events] == [("S2", 1, 3), ("S2", 2, 3)]
    assert all("throttled" in e["error"] for e in events)
    assert fan_out_of(result)["attempts"] == {"S2": 3} and fan_out_of(result)["produced"] == ["S2"]


async def test_a_backlog_write_failure_is_a_finding_not_a_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run directory that cannot be written costs the report, never the plans."""
    from autonomous_agent.nodes import dev_pool as module

    def refuse(*args: Any, **kwargs: Any) -> Path:
        raise OSError("read-only run directory")

    monkeypatch.setattr(module, "write_artifact", refuse)
    ledger = _ledger(tmp_path)
    pool = Pool(plans={"S1": plan_for("S1")})
    result = await DevPool(pool, ledger, settings=_settings_retrying(2)).invoke_async(
        node_input(design_of(story_of("S1")))
    )
    record = fan_out_of(result)
    assert record["produced"] == ["S1"] and record["complete"] is True
    assert any("design backlog" in f and "read-only run directory" in f for f in record["findings"])


# --- An empty plan is retried, then reported as not built ---------------------------------------------
#
# On an implementing run a child whose validated plan ticked nothing (and so attached no implementation) is
# a failed attempt while an attempt remains - one `developer`/`attempt` event, a fresh child, usage summed -
# and, when none remains, its plan is accepted and the row reads `not-built`. Dependants start, with a
# finding. A plan-only run is untouched: every plan is empty there by construction.


def _implemented(story: str) -> TaskPlan:
    """One ticked task with the implementation the contract asks for: two paths."""
    from tests.unit.test_dev_pool import implementation

    return slice_of(
        story,
        task("1", stories=[story], reqs=["R-1"], done=True),
        impl=implementation(files_added=["a.py"], tests_added=["t_a.py"]),
    )


def _rows(ledger: RunLedger) -> dict[str, dict[str, Any]]:
    return {row["id"]: row for row in ledger[DESIGN_BACKLOG_KEY]["rows"]}


def _attempt_events(ledger: RunLedger) -> list[dict[str, Any]]:
    from autonomous_agent.ledger import read_trace

    return [
        e
        for e in read_trace(ledger)
        if e.get("node") == "developer" and e.get("phase") == "attempt"
    ]


async def test_an_empty_plan_on_an_implementing_run_is_retried_once_as_a_fresh_child(
    tmp_path: Path,
) -> None:
    ledger = _ledger(tmp_path)
    usage = {"inputTokens": 100, "outputTokens": 10, "totalTokens": 110}
    pool = Pool(plan_sequence={"S1": [plan_for("S1"), _implemented("S1")]}, usage={"S1": usage})
    node = DevPool(pool, ledger, settings=_settings_retrying(2, implement_code=True))
    result = await node.invoke_async(node_input(design_of(story_of("S1"))))
    assert pool.built == ["S1", "S1"], "the empty plan cost one fresh child, the second one landed"
    record = fan_out_of(result)
    assert record["produced"] == ["S1"] and record["attempts"] == {"S1": 2}
    assert record["failed"] == [] and record["stopped"] is False
    events = _attempt_events(ledger)
    assert [(e["story"], e["attempt"], e["of"]) for e in events] == [("S1", 1, 3)]
    assert events[0]["error"] == "plan-only: 0 of 1 tasks ticked and no file changed"
    rows = _rows(ledger)
    assert rows["S1"]["status"] == "done"
    assert rows["S1"]["comment"] == "1/1 tasks ticked · 2 files · built —"
    assert result.accumulated_usage["totalTokens"] == 220, "the plan-only attempt is paid for"
    log = (Path(ledger["run_dir"]) / "design_tasks" / "S1.md").read_text(encoding="utf-8")
    assert "attempt 1 of 3 failed: plan-only: 0 of 1 tasks ticked and no file changed" in log


async def test_an_empty_plan_with_no_retry_left_is_accepted_as_not_built(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    pool = Pool(plans={"S1": plan_for("S1")})
    node = DevPool(pool, ledger, settings=_settings_retrying(0, implement_code=True))
    result = await node.invoke_async(node_input(design_of(story_of("S1"))))
    assert pool.built == ["S1"], "no attempt left: the empty plan is accepted as today"
    record = fan_out_of(result)
    assert record["produced"] == ["S1"] and record["failed"] == [] and record["complete"] is True
    assert _attempt_events(ledger) == []
    rows = _rows(ledger)
    assert rows["S1"]["status"] == "not-built"
    assert rows["S1"]["comment"] == "0/1 tasks ticked · 0 files · built —"
    log = (Path(ledger["run_dir"]) / "design_tasks" / "S1.md").read_text(encoding="utf-8")
    assert "— not-built — the child returned a plan and built nothing" in log
    assert "| not-built |" in (Path(ledger["run_dir"]) / "DESIGN_BACKLOG.md").read_text()


async def test_a_plan_with_a_tick_is_not_retried_and_reads_done(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    pool = Pool(plans={"S1": _implemented("S1")})
    node = DevPool(pool, ledger, settings=_settings_retrying(2, implement_code=True))
    await node.invoke_async(node_input(design_of(story_of("S1"))))
    assert pool.built == ["S1"]
    assert _rows(ledger)["S1"]["status"] == "done" and _attempt_events(ledger) == []


async def test_a_plan_only_run_never_retries_an_empty_plan(tmp_path: Path) -> None:
    """Without a write tool every plan is empty by construction: nothing to retry, `done`."""
    ledger = _ledger(tmp_path)
    pool = Pool(plans={"S1": plan_for("S1")})
    node = DevPool(pool, ledger, settings=_settings_retrying(2, implement_code=False))
    result = await node.invoke_async(node_input(design_of(story_of("S1"))))
    assert pool.built == ["S1"]
    assert fan_out_of(result)["attempts"] == {"S1": 1}
    assert _rows(ledger)["S1"]["status"] == "done" and _attempt_events(ledger) == []


async def test_a_dependant_of_a_not_built_story_starts_with_a_finding(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    pool = Pool(plans={"S1": plan_for("S1"), "S2": _implemented("S2")})
    node = DevPool(pool, ledger, settings=_settings_retrying(0, implement_code=True))
    result = await node.invoke_async(
        node_input(
            design_of(
                writes(story_of("S1"), "src/s1"),
                writes(story_of("S2", depends_on=["S1"]), "src/s2"),
            )
        )
    )
    assert pool.built == ["S1", "S2"], "the dependant started on the not-built story"
    record = fan_out_of(result)
    assert "S2 started on S1, which built nothing" in record["findings"], record["findings"]
    rows = _rows(ledger)
    assert rows["S1"]["status"] == "not-built" and rows["S2"]["status"] == "done"
    assert record["produced"] == ["S1", "S2"] and record["failed"] == []
