"""A design stage retried after a model-service error starts from the sketch
and the detail batches the first attempt finished, and the retry covers the bare in-process design
agent and the requirements stage.

The sketch and every finished detail batch are artifacts of the stage (`nodes/stage_keep.py`):
the run ledger and `<run dir>/stage_keep/<role>/` hold the accepted sketch and each finished
batch as it completes - for a role container or a hosted session that directory is under the
agent directory the host reads after the failure.

The stage is driven through the real role construction (`build_roles`, `build_graph`) on a
scripted provider that fails with a `ServiceUnavailableException` on a detail call.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import json
from collections.abc import AsyncIterable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from botocore.exceptions import ClientError
from strands.models.model import Model

from autonomous_agent import agent_main
from autonomous_agent.agent_protocol import LEDGER_STASH_KEYS, ledger_subset
from autonomous_agent.contracts import Design
from autonomous_agent.dispatcher import ContainerFailed
from autonomous_agent.graph import build_graph
from autonomous_agent.grounding.research import RESEARCH_KEY
from autonomous_agent.ledger import new_run, read_trace
from autonomous_agent.nodes import stage_keep, stage_retry
from autonomous_agent.nodes.contained import ContainedRole
from autonomous_agent.nodes.segments import DESIGN_SEGMENTS, SegmentedAuthor, author_in_segments
from tests.unit.test_roles import Built, _build
from tests.unit.test_segments import design_sketch, story

STAGE = "architect_design"


def _unavailable() -> ClientError:
    return ClientError(
        {
            "Error": {"Code": "ServiceUnavailableException", "Message": "unable to process"},
            "ResponseMetadata": {"HTTPStatusCode": 503},
        },
        "ConverseStream",
    )


def _chunks(use_id: str, name: str, payload: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"messageStart": {"role": "assistant"}},
        {"contentBlockStart": {"start": {"toolUse": {"toolUseId": use_id, "name": name}}}},
        {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(payload)}}}},
        {"contentBlockStop": {}},
        {"messageStop": {"stopReason": "tool_use"}},
        {
            "metadata": {
                "usage": {"inputTokens": 100, "outputTokens": 50, "totalTokens": 150},
                "metrics": {"latencyMs": 1},
            }
        },
    ]


class FailingProvider(Model):
    """A provider answering each call with one scripted output-tool use, or raising the scripted
    error - what the model service did. `calls` holds each request's forced tool and messages."""

    def __init__(self, script: list[tuple[str, dict[str, Any]] | BaseException]) -> None:
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []

    def get_config(self) -> dict[str, Any]:
        return {"model_id": "scripted-fake", "max_tokens": 64_000}

    def update_config(self, **model_config: Any) -> None:
        return None

    async def structured_output(  # type: ignore[override]
        self, output_model: Any, prompt: Any, system_prompt: str | None = None, **kwargs: Any
    ) -> AsyncIterable[dict[str, Any]]:
        raise AssertionError("the product's path is the injected tool")
        yield {}  # pragma: no cover

    async def stream(  # type: ignore[override]
        self,
        messages: Any,
        tool_specs: Any = None,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterable[dict[str, Any]]:
        names = [s.get("name") for s in (tool_specs or [])]
        self.calls.append({"messages": copy.deepcopy(messages), "tools": names})
        assert self.script, f"an unscripted model call, number {len(self.calls)}: {names[-3:]}"
        step = self.script.pop(0)
        if isinstance(step, BaseException):
            raise step
        name, payload = step
        assert name in names, f"call {len(self.calls)} was not asked for a {name}: {names[-3:]}"
        for chunk in _chunks(f"tooluse_{len(self.calls):03d}", name, payload):
            yield chunk


def _one_attempt(agent: Any) -> None:
    """The role's model-call ladder cut to one attempt: the stage's retry is what is under test,
    and the ladder's waits are minutes."""
    strategy = agent._retry_strategy
    strategy._general_budget = (1, 0, 0)
    strategy._service_budget = (1, 0, 0)
    strategy._max_attempts = 1


def _scripted(built: Built, provider: FailingProvider) -> Any:
    """The real roles with the provider under the design role and under every detail agent."""
    roles = built.roles
    _one_attempt(roles.architect_design)
    roles.architect_design.model = provider
    real = roles.architect_segment_factory

    def factory(number: int) -> Any:
        agent = real(number)
        _one_attempt(agent)
        agent.model = provider
        return agent

    return dataclasses.replace(roles, architect_segment_factory=factory)


def _details(*idents: str) -> tuple[str, dict[str, Any]]:
    return ("StoryDetails", {"stories": [story(i).model_dump(mode="json") for i in idents]})


def _retry_events(ledger: Any) -> list[dict[str, Any]]:
    return [e for e in read_trace(ledger) if str(e.get("phase", "")).startswith("stage_retry")]


def _text(result: Any) -> str:
    inner: Any = result.results[STAGE].result
    return str(inner.message["content"][0]["text"])


def _design_node(built: Built, provider: FailingProvider) -> tuple[Any, Any]:
    settings = dataclasses.replace(
        built.settings, contained_roles=False, segment_batch=1, segment_width=1
    )
    roles = _scripted(built, provider)
    graph = build_graph(roles, built.ledger, settings)
    return graph.nodes[STAGE].executor, roles


# -- the segmented design node: the sketch and the finished batches are not authored again ---------


def test_the_second_attempt_authors_only_the_missing_batches(tmp_path: Path) -> None:
    built = _build(tmp_path, implement_code=True)
    sketch = design_sketch("S1", "S2", "S3")
    provider = FailingProvider(
        [
            ("DesignSketch", sketch.model_dump(mode="json")),
            _details("S1"),
            _unavailable(),  # the detail call of S2: the service is unavailable
            _details("S2"),
            _details("S3"),
        ]
    )
    node, _roles = _design_node(built, provider)
    assert isinstance(node, SegmentedAuthor)

    result = asyncio.run(node.invoke_async("the requirements"))

    assert not provider.script, "every scripted answer was consumed and none was asked for twice"
    asked = [call["tools"][-1] for call in provider.calls]
    assert asked.count("DesignSketch") == 1, "the kept sketch is not authored again"
    assert asked.count("StoryDetails") == 4, "S1 once, S2 twice (failed, then answered), S3 once"
    design = Design.model_validate_json(_text(result))
    assert [s.id for s in design.stories] == ["S1", "S2", "S3"]

    decided, outcome = _retry_events(built.ledger)
    assert decided["taken"] is True
    assert decided["reused"]["sketch"] is True
    assert decided["reused"]["detail_batches"] == "1 of 3"
    assert outcome["ok"] is True
    (resumed,) = [e for e in read_trace(built.ledger) if e.get("phase") == stage_keep.PHASE_RESUMED]
    assert resumed["sketch"] is True and resumed["detail_batches"] == [1] and resumed["of"] == 3
    assert stage_keep.KEPT_KEY not in built.ledger, "nothing of it travels on to the next stage"


def test_the_second_attempt_produces_the_design_an_unbroken_one_does(tmp_path: Path) -> None:
    sketch = design_sketch("S1", "S2")
    whole = _build(tmp_path / "whole", implement_code=True)
    unbroken = FailingProvider(
        [("DesignSketch", sketch.model_dump(mode="json")), _details("S1"), _details("S2")]
    )
    node, _ = _design_node(whole, unbroken)
    expected = asyncio.run(node.invoke_async("the requirements"))

    broken = _build(tmp_path / "broken", implement_code=True)
    failing = FailingProvider(
        [
            ("DesignSketch", sketch.model_dump(mode="json")),
            _details("S1"),
            _unavailable(),
            _details("S2"),
        ]
    )
    node, _ = _design_node(broken, failing)
    got = asyncio.run(node.invoke_async("the requirements"))

    assert _text(got) == _text(expected)


def test_a_first_attempt_that_failed_before_its_sketch_keeps_nothing(tmp_path: Path) -> None:
    built = _build(tmp_path, implement_code=True)
    sketch = design_sketch("S1")
    provider = FailingProvider(
        [_unavailable(), ("DesignSketch", sketch.model_dump(mode="json")), _details("S1")]
    )
    node, _ = _design_node(built, provider)
    asyncio.run(node.invoke_async("the requirements"))
    decided = _retry_events(built.ledger)[0]
    assert decided["reused"]["sketch"] is False
    assert decided["reused"]["detail_batches"] == "0 of 0"
    assert not [e for e in read_trace(built.ledger) if e.get("phase") == stage_keep.PHASE_RESUMED]


def test_a_first_run_never_starts_from_a_kept_record(tmp_path: Path) -> None:
    """Only a retry resumes: a record without the retry's mark is replaced, not read."""
    built = _build(tmp_path, implement_code=True)
    stale = design_sketch("OLD")
    stage_keep.keep_sketch(built.ledger, STAGE, stale)
    provider = FailingProvider(
        [("DesignSketch", design_sketch("S1").model_dump(mode="json")), _details("S1")]
    )
    node, _ = _design_node(built, provider)
    result = asyncio.run(node.invoke_async("the requirements"))
    design = Design.model_validate_json(_text(result))
    assert [s.id for s in design.stories] == ["S1"]


def test_the_plan_side_keeps_nothing(tmp_path: Path) -> None:
    ledger = new_run(_build(tmp_path, implement_code=False).settings, "r2")
    stage_keep.keep_sketch(ledger, "developer", design_sketch("S1"))
    assert stage_keep.KEPT_KEY not in ledger
    assert not (Path(str(ledger["run_dir"])) / stage_keep.KEEP_DIR).exists()


# -- a role container, a hosted session: what the failed launch left is read by the host -----------


class _Session:
    """A dispatcher's stand-in whose first launch runs the product's engine in its own agent
    directory - as `agent_main` does - and fails; the second is handed the host's
    ledger stash."""

    def __init__(self, built: Built, host_ledger: Any, root: Path, provider: Any) -> None:
        self.built, self.host, self.root, self.provider = built, host_ledger, root, provider
        self.event_loop_metrics = SimpleNamespace(accumulated_usage={})
        self.launches = 0
        self.last_outcome: Any = None
        self.designs: list[Design] = []

    async def invoke_async(self, task: Any, invocation_state: Any = None) -> Any:
        self.launches += 1
        agent_dir = self.root / f"role-{STAGE}-{self.launches}"
        agent_dir.mkdir(parents=True)
        self.last_outcome = SimpleNamespace(agent_dir=agent_dir)
        # What the launch is handed: the stash keys of the host's ledger, as JSON.
        stash = json.loads(json.dumps(ledger_subset(self.host)))
        local = agent_main.local_ledger(agent_dir, stash)
        from strands import Agent

        agent = Agent(
            name=STAGE, model=self.provider, system_prompt="p", tools=[], callback_handler=None
        )
        try:
            design = await author_in_segments(
                agent, DESIGN_SEGMENTS, task, size=1, ledger=local, settings=self.built.settings
            )
        except Exception as exc:  # noqa: BLE001 - a launch's failure reaches the host in words
            raise ContainerFailed(
                f"{STAGE} (role-{self.launches}): {agent_main.describe_failure(exc)}"
            ) from None
        assert isinstance(design, Design)
        self.designs.append(design)
        return SimpleNamespace(structured_output=design, message={"content": []})


def test_a_session_that_failed_leaves_its_sketch_and_batches_for_the_next(tmp_path: Path) -> None:
    built = _build(tmp_path, implement_code=True)
    sketch = design_sketch("S1", "S2", "S3")
    provider = FailingProvider(
        [
            ("DesignSketch", sketch.model_dump(mode="json")),
            _details("S1"),
            _details("S2"),
            _unavailable(),
            _details("S3"),
        ]
    )
    session = _Session(built, built.ledger, tmp_path / "agents", provider)
    node = ContainedRole(session, STAGE, built.ledger)

    asyncio.run(node.invoke_async("the requirements"))

    assert session.launches == 2 and not provider.script
    first = tmp_path / "agents" / f"role-{STAGE}-1" / stage_keep.KEEP_DIR / STAGE
    assert sorted(p.name for p in first.iterdir()) == [
        "batch-1-of-3.json",
        "batch-2-of-3.json",
        "sketch.json",
    ]
    assert [s.id for s in session.designs[0].stories] == ["S1", "S2", "S3"]
    decided = _retry_events(built.ledger)[0]
    assert decided["reused"]["sketch"] is True
    assert decided["reused"]["detail_batches"] == "2 of 3"
    assert stage_keep.KEPT_KEY in LEDGER_STASH_KEYS
    assert stage_keep.KEPT_KEY not in built.ledger


def test_a_kept_batch_that_does_not_load_is_authored_again(tmp_path: Path) -> None:
    built = _build(tmp_path, implement_code=True)
    ledger = built.ledger
    sketch = design_sketch("S1", "S2")
    stage_keep.keep_sketch(ledger, STAGE, sketch)
    stage_keep.keep_batch(ledger, STAGE, 1, 2, ["S1"], [story("S1")])
    ledger[stage_keep.KEPT_KEY][STAGE]["batches"]["2"] = {
        "of": 2,
        "ids": ["S2"],
        "items": [{"id": "S2"}],  # not a story
    }
    reused = stage_keep.resume(ledger, STAGE)
    assert reused == {"sketch": True, "detail_batches": "2 of 2"}
    kept = stage_keep.begin(ledger, STAGE)
    assert kept is not None
    groups = [[sketch.stories[0]], [sketch.stories[1]]]

    def load(dumps: list[Any]) -> list[Any]:
        return list(DESIGN_SEGMENTS.details_model.model_validate({"stories": dumps}).stories)  # type: ignore[attr-defined]

    batches = stage_keep.batches_of(kept, groups, load)
    assert sorted(batches) == [1], "the batch that does not validate is left to be authored"
    assert [s.id for s in batches[1]] == ["S1"]


# -- the bare in-process design agent and the requirements stage -----------------------------------


def test_the_bare_in_process_design_agent_is_tried_once_more(tmp_path: Path) -> None:
    """Segment authoring off: the design node is the role's Agent, behind the retry."""
    built = _build(tmp_path, implement_code=True)
    settings = dataclasses.replace(built.settings, contained_roles=False, segment_authoring=False)
    built.ledger[RESEARCH_KEY] = [
        {
            "role": STAGE,
            "dispatch": 1,
            "jobs": [{"job": 1, "query": "q", "status": "done", "digest": {"notes": "kept-note"}}],
            "overlap": {},
        }
    ]
    agent = built.roles.architect_design
    _one_attempt(agent)
    design = Design.model_validate(
        {
            **design_sketch("S1").model_dump(mode="json"),
            "stories": [story("S1").model_dump(mode="json")],
        }
    )
    provider = FailingProvider([_unavailable(), ("Design", design.model_dump(mode="json"))])
    agent.model = provider
    graph = build_graph(built.roles, built.ledger, settings)
    node = graph.nodes[STAGE].executor
    assert isinstance(node, stage_retry.RetriedRole) and node.role is agent

    result = asyncio.run(node.invoke_async("the requirements"))

    assert len(provider.calls) == 2
    second = json.dumps(provider.calls[1]["messages"])
    assert "kept-note" in second and stage_retry.REUSE_HEADING in second
    assert len(provider.calls[1]["messages"]) == 1, "a fresh conversation"
    inner: Any = result.results[STAGE].result
    assert (
        Design.model_validate_json(inner.structured_output.model_dump_json()).stories[0].id == "S1"
    )
    assert [e["phase"] for e in _retry_events(built.ledger)] == [
        "stage_retry",
        "stage_retry_result",
    ]


def test_the_requirements_stage_is_tried_once_more(tmp_path: Path) -> None:
    built = _build(tmp_path, implement_code=True)
    settings = dataclasses.replace(built.settings, contained_roles=False)
    agent = built.roles.business
    _one_attempt(agent)
    agent.model = FailingProvider([_unavailable(), _unavailable()])
    graph = build_graph(built.roles, built.ledger, settings)
    node = graph.nodes["business"].executor
    assert isinstance(node, stage_retry.RetriedRole)

    with pytest.raises(Exception, match="ServiceUnavailable"):
        asyncio.run(node.invoke_async("a request"))

    assert len(agent.model.calls) == 2, "once more, and no third time"
    decided, outcome = _retry_events(built.ledger)
    assert decided["node"] == "business" and decided["taken"] is True
    assert "sketch" not in decided["reused"]
    assert outcome["ok"] is False


def test_a_contained_requirements_stage_is_launched_once_more(tmp_path: Path) -> None:
    built = _build(tmp_path, implement_code=False)
    failed = ContainerFailed(
        "business (role-1): EventLoopException: An error occurred (ServiceUnavailableException) "
        "when calling the ConverseStream operation (reached max retries: 2): unable"
    )
    tasks: list[Any] = []

    class Launch:
        event_loop_metrics = SimpleNamespace(accumulated_usage={})

        async def invoke_async(self, task: Any, invocation_state: Any = None) -> Any:
            tasks.append(task)
            if len(tasks) == 1:
                raise failed
            return SimpleNamespace(structured_output=None, message={"content": [{"text": "{}"}]})

    asyncio.run(ContainedRole(Launch(), "business", built.ledger).invoke_async("a request"))
    assert len(tasks) == 2


def test_a_stand_in_node_is_left_as_it_is(tmp_path: Path) -> None:
    """Only a role Agent is put behind the retry: a deterministic stand-in stays the node."""
    stand_in = object()
    assert stage_retry.retried_role(stand_in, "business", None) is stand_in


def test_a_developer_stage_is_still_not_retried(tmp_path: Path) -> None:
    calls: list[Any] = []

    async def attempt(task: Any) -> str:
        calls.append(task)
        raise _unavailable()

    with pytest.raises(ClientError):
        asyncio.run(stage_retry.run_stage("developer", None, "t", attempt))
    assert len(calls) == 1
