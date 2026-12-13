"""The Executer's spend reaches the per-role table.

`ContainedAgent.invoke_async`
returns an `AgentResult` without `metrics`, so `as_multiagent_result`, which reads
`result.metrics.accumulated_usage`, would report zeros for a contained role; the spend is on the
role's `event_loop_metrics.accumulated_usage`, which `IntegrationNode`'s happy path reads as its
failure paths do. The priced figure does not depend on it: `bedrock_cost_usd` is priced over the
ledger harvest, which holds the Executer.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from strands.agent.agent_result import AgentResult
from strands.multiagent.base import MultiAgentResult
from strands.telemetry.metrics import EventLoopMetrics
from strands.types.content import ContentBlock, Message
from strands.types.event_loop import Usage

from autonomous_agent.config import INTEGRATION_LABEL
from autonomous_agent.harness.accounting import usage_by_role
from autonomous_agent.nodes.integration import IntegrationNode
from tests.unit.test_integration_node import PASSING

ROOT = Path(__file__).resolve().parents[2]
OPERATOR_DOCS = ("README.md", "docs/architecture.md", "docs/gotchas.md")

REPORT = PASSING
ROLE_USAGE = {
    "inputTokens": 42,
    "outputTokens": 13551,
    "totalTokens": 705118,
    "cacheReadInputTokens": 643755,
    "cacheWriteInputTokens": 47770,
}
PREFLIGHT_USAGE = {
    "inputTokens": 10,
    "outputTokens": 20658,
    "totalTokens": 300000,
    "cacheReadInputTokens": 250000,
    "cacheWriteInputTokens": 29332,
}


def _metrics_less_result() -> AgentResult:
    """What `dispatcher.result_of` returns for a container launch: no `metrics` worth the name."""
    return AgentResult(
        stop_reason="end_turn",
        message=Message(role="assistant", content=[ContentBlock(text=REPORT.model_dump_json())]),
        metrics=EventLoopMetrics(),
        state={},
        structured_output=REPORT,
    )


class ContainedLikeRole:
    """The `ContainedAgent` shape: the spend lives on `event_loop_metrics.accumulated_usage` after the
    launch, never on the returned result."""

    def __init__(self, usage: dict[str, int]) -> None:
        self._usage = usage
        self.event_loop_metrics = SimpleNamespace(accumulated_usage={})

    async def invoke_async(self, task: Any, invocation_state: Any = None, **kw: Any) -> AgentResult:
        self.event_loop_metrics.accumulated_usage = dict(self._usage)
        return _metrics_less_result()


class PreflightLike:
    """`TestPreflight` after `contain()`: `agent` is the preflight's `ContainedAgent`; `result()` is
    awaited first and here yields no baseline, so the Executer's task is unchanged."""

    def __init__(self, usage: dict[str, int] | None) -> None:
        self.agent = SimpleNamespace(
            event_loop_metrics=SimpleNamespace(accumulated_usage=dict(usage or {}))
        )
        self.finished_at = 1.0

    async def result(self) -> None:
        return None


def _run(node: IntegrationNode) -> MultiAgentResult:
    return asyncio.run(node.invoke_async("build it", invocation_state={}))


def _graph_shaped(result: MultiAgentResult) -> Any:
    """A `GraphResult` stand-in: `results` keyed by node id, as `accounting.usage_by_role` reads it."""
    return SimpleNamespace(results=dict(result.results))


def test_a_contained_executer_result_carries_the_roles_usage() -> None:
    node = IntegrationNode(ContainedLikeRole(ROLE_USAGE), ledger=None)
    out = _run(node)
    node_usage = out.results["integration"].accumulated_usage
    assert node_usage["outputTokens"] == 13551 and node_usage["cacheReadInputTokens"] == 643755
    assert out.accumulated_usage["outputTokens"] == 13551, "both levels, as the graph sums the top"
    inner = out.results["integration"].result
    assert getattr(inner, "structured_output", None) == REPORT, "the report still rides"


def test_the_preflight_instances_usage_is_added() -> None:
    node = IntegrationNode(
        ContainedLikeRole(ROLE_USAGE), ledger=None, preflight=PreflightLike(PREFLIGHT_USAGE)
    )
    out = _run(node)
    got = out.results["integration"].accumulated_usage
    assert got["outputTokens"] == 13551 + 20658
    assert got["cacheWriteInputTokens"] == 47770 + 29332
    assert out.accumulated_usage["totalTokens"] == 705118 + 300000


def test_a_preflight_without_a_figure_adds_nothing() -> None:
    node = IntegrationNode(
        ContainedLikeRole(ROLE_USAGE), ledger=None, preflight=PreflightLike(None)
    )
    out = _run(node)
    assert out.results["integration"].accumulated_usage["outputTokens"] == 13551


def test_an_in_process_result_keeps_its_own_metrics() -> None:
    """A real `EventLoopMetrics` on the result is the SDK's cumulative figure and wins untouched."""

    class InProcessRole:
        def __init__(self) -> None:
            metrics = EventLoopMetrics()
            metrics.accumulated_usage = Usage(inputTokens=1, outputTokens=2, totalTokens=3)
            self.event_loop_metrics = metrics

        async def invoke_async(self, task: Any, invocation_state: Any = None, **kw: Any) -> Any:
            return AgentResult(
                stop_reason="end_turn",
                message=Message(role="assistant", content=[ContentBlock(text="x")]),
                metrics=self.event_loop_metrics,
                state={},
                structured_output=REPORT,
            )

    out = _run(IntegrationNode(InProcessRole(), ledger=None))
    assert dict(out.results["integration"].accumulated_usage) == {
        "inputTokens": 1,
        "outputTokens": 2,
        "totalTokens": 3,
    }


def test_exit_criteria_executer_usage_reaches_ledger() -> None:
    """The Executer's usage reaches the per-role table, through the node and the accounting."""
    node = IntegrationNode(
        ContainedLikeRole(ROLE_USAGE), ledger=None, preflight=PreflightLike(PREFLIGHT_USAGE)
    )
    out = _run(node)
    expected_out = ROLE_USAGE["outputTokens"] + PREFLIGHT_USAGE["outputTokens"]
    assert out.results["integration"].accumulated_usage["outputTokens"] == expected_out
    assert out.accumulated_usage["outputTokens"] == expected_out
    by_role = usage_by_role(_graph_shaped(out))
    assert by_role[INTEGRATION_LABEL]["output_tokens"] == expected_out > 0
    assert by_role[INTEGRATION_LABEL]["cache_creation_tokens"] == 47770 + 29332
    for name in OPERATOR_DOCS:
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "by_role" in text, f"{name} does not name the table"
