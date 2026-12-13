"""The Executer stage's frame: a failure inside it is reported, not fatal.

**What this is about.** A run can produce a gate-clean, invariant-holding tree — stories, tasks
and tests on disk — and then have one late shell-or-editor call refused by the Guardrail, or fail
in any other way. Unframed, *any* exception out of the Executer ends the run at the one node whose
output the report needs least, and `status.md`, `diff.patch`, the traceability matrix and the
fulfilment annotation are lost about work that is already on disk.

So `nodes/integration.py` wraps the role and substitutes a report instead of letting the exception reach
`Graph._execute_node`, which marks the node FAILED and re-raises to stop the graph (fail-fast, SDK
`multiagent/graph.py`). Three properties are asserted here and each of them is the whole point of
one part of the design:

- **`Exception` and never `BaseException`.** `asyncio.CancelledError` and `KeyboardInterrupt` are
  `BaseException` subclasses and must still leave the frame, because the CLI's cancellation handling
  is downstream of this one and `autonomous_agent/harness/abx_harness.py` bounds an arm-X trial with
  `asyncio.wait_for`. A wrapper that swallowed a cancellation would report "the Executer did not
  finish" about a run that was killed, then write files while the task was cancelling.
- **`Status.COMPLETED`, never `Status.FAILED`.** `Graph._build_node_input` includes a dependency's
  payload only when `edge.from_node in self.state.completed_nodes`, so a FAILED executer hands
  `run_report` the stakeholder prompt instead of a report — no build line at all — and the
  `GraphResult` still comes back FAILED. Substituting a result is only worth anything if the result
  is one the graph will carry.
- **`accumulated_usage` forwarded.** `autonomous_agent/harness/accounting.py::usage_by_role` reads
  `node_result.accumulated_usage` per node, and cache tokens exist *only* at that level. A wrapper
  reporting zeros would silently drop the Executer's tokens out of arm X's per-role figures.

**The measured shape the recovery has to cope with, and it is not the obvious one.** A
`GuardrailViolation` does **not** arrive here as a `GuardrailViolation`: Strands' event loop wraps
anything not on its own short list in an `EventLoopException`
(`strands/event_loop/event_loop.py:398-404`), so `isinstance(exc, GuardrailViolation)` is **False**
and the violation sits at `exc.__cause__` / `exc.original_exception`, for both refusal routes
(`check_tool_name` and the path jail), in strands-agents 1.52.0. That is why the tool and
the path are recovered by walking the chain with `getattr` and why an `isinstance` implementation would
pass a hand-rolled test and fail in production.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any

import pytest
from strands.agent.agent_result import AgentResult
from strands.multiagent.base import MultiAgentResult, NodeResult, Status
from strands.telemetry.metrics import EventLoopMetrics
from strands.types.content import ContentBlock, Message
from strands.types.event_loop import Metrics, Usage
from strands.types.exceptions import EventLoopException

from autonomous_agent.activity import recount_events
from autonomous_agent.config import INTEGRATION_LABEL
from autonomous_agent.contracts import IntegrationReport
from autonomous_agent.guardrails.hooks import GuardrailViolation
from autonomous_agent.ledger import RunLedger, append_trace, read_trace
from autonomous_agent.nodes.base import FunctionNode, node_result, payload_of
from autonomous_agent.nodes.integration import (
    INTEGRATION_NODE,
    INTEGRATION_REPORT_KEY,
    PHASE_NO_REPORT,
    PHASE_UNFINISHED,
    REPORT_MISSING,
    IntegrationNode,
    build_integration,
)
from autonomous_agent.nodes.test_preflight import TEST_REPAIRS_KEY, Baseline
from autonomous_agent.toolchain import MAVEN, NODE

pytestmark = pytest.mark.unit


def _ledger(tmp_path: Path) -> RunLedger:
    """A ledger with a real run directory, so `append_trace` writes a real file."""
    run_dir = tmp_path / "runs" / "r1"
    (run_dir / "workspace").mkdir(parents=True)
    return {
        "run_id": "r1",
        "run_dir": str(run_dir),
        "workspace": str(run_dir / "workspace"),
        "implement_code": True,
    }


class Role:
    """The Executer stand-in: neither an `Agent` nor a `MultiAgentBase`, only `invoke_async`.

    Deliberately minimal. The wrapper's contract with the role it wraps is exactly one awaited call,
    so a stand-in that implemented more would let a test pass on something the wrapper is not
    entitled to rely on. `seen` records the arguments, because passing `invocation_state` as a keyword
    is what makes the wrapper work for both an `Agent` (keyword-only) and a `FunctionNode`
    (positional-or-keyword).
    """

    def __init__(self, *, result: Any = None, raises: BaseException | None = None) -> None:
        self.result = result
        self.raises = raises
        self.calls = 0
        self.seen: list[dict[str, Any]] = []

    async def invoke_async(
        self, task: Any, invocation_state: dict[str, Any] | None = None, **kwargs: Any
    ) -> Any:
        self.calls += 1
        self.seen.append({"task": task, "invocation_state": invocation_state, "kwargs": kwargs})
        if self.raises is not None:
            raise self.raises
        return self.result


def agent_result(report: IntegrationReport, *, usage: Usage | None = None) -> AgentResult:
    """An `AgentResult` shaped the way a role Agent's really is: artifact in `structured_output`.

    `str()` of one of these returns `structured_output.model_dump_json()`, which is exactly how the
    `IntegrationReport` JSON reaches `run_report` today — so a wrapper that re-serialised the result
    instead of carrying it would be visible here.
    """
    metrics = EventLoopMetrics()
    if usage is not None:
        metrics.accumulated_usage = usage
        # A latency the forwarding assertion can recognise. Set beside the usage rather than always,
        # because the default `EventLoopMetrics` is what every other test here wants.
        metrics.accumulated_metrics = Metrics(latencyMs=4321)
    return AgentResult(
        stop_reason="end_turn",
        message=Message(role="assistant", content=[ContentBlock(text="built it")]),
        metrics=metrics,
        state={},
        structured_output=report,
    )


PASSING = IntegrationReport(
    build_ok=True,
    compiled=True,
    workspace_present=True,
    tests_passed=3,
    tests_failed=0,
    status_markdown="built and tested",
)


# --- the failure path ---------------------------------------------------------------------------


async def test_an_exception_out_of_the_executer_becomes_a_report_the_graph_carries(
    tmp_path: Path,
) -> None:
    """The stage reports that it did not finish, and the run goes on.

    `Status.COMPLETED` is asserted on both the `MultiAgentResult` and the inner `NodeResult` because
    the graph reads them for different things — the outer one decides whether the node joins
    `completed_nodes` (and so whether `run_report` is handed anything at all), and only a payload
    that reaches `run_report` can put the reason in `status.md`.
    """
    led = _ledger(tmp_path)
    role = Role(raises=RuntimeError("the container went away"))
    node = build_integration(role, led)

    result = await node.invoke_async("build it", invocation_state=led)

    assert result.status is Status.COMPLETED, "a FAILED result is dropped by _build_node_input"
    assert set(result.results) == {INTEGRATION_NODE}
    assert result.results[INTEGRATION_NODE].status is Status.COMPLETED
    payload = json.loads(payload_of(result.results[INTEGRATION_NODE]))
    assert payload["did_not_finish"] == "RuntimeError: the container went away"
    assert payload["build_ok"] is False
    assert payload["compiled"] is None, "the stage never got far enough to observe a compilation"
    assert payload["workspace_present"] is None
    assert payload["tests_passed"] == 0 and payload["tests_failed"] == 0
    assert payload["failures"] == ["RuntimeError: the container went away"]
    assert "the container went away" in payload["status_markdown"]


async def test_the_substituted_report_satisfies_the_contract_it_claims_to_be(
    tmp_path: Path,
) -> None:
    """The payload is an `IntegrationReport`, not a dict that looks like one.

    Worth its own assertion because the value of putting the reason in the contract is that
    `contracts.py` is the one place a reader learns the field exists — and a payload built as a loose
    dict would drift from the model the moment either changed.
    """
    led = _ledger(tmp_path)
    node = build_integration(Role(raises=ValueError("no maven on PATH")), led)

    result = await node.invoke_async("build it", invocation_state=led)

    report = IntegrationReport.model_validate_json(payload_of(result.results[INTEGRATION_NODE]))
    assert report.did_not_finish == "ValueError: no maven on PATH"
    assert report.build_ok is False


async def test_a_guardrail_refusal_arrives_wrapped_and_its_tool_and_path_are_still_recovered(
    tmp_path: Path,
) -> None:
    """The measured shape, and the reason this is not an `isinstance(exc, GuardrailViolation)` check.

    Strands wraps a hook's exception in `EventLoopException`, so the type the frame sees is not the
    type that carries the facts. In strands-agents 1.52.0
    `isinstance(exc, GuardrailViolation)` is False and the violation is at `__cause__` and at
    `original_exception`. Both links are exercised here — `EventLoopException.__init__` sets
    `original_exception`, and `raise ... from ...` sets `__cause__` — because the walker must not
    depend on which one a future SDK keeps.
    """
    led = _ledger(tmp_path)
    violation = GuardrailViolation(
        "path '/tmp/ts-parent/pom.xml' resolves outside the run workspace /workspace",
        tool="sandbox_file_editor",
        path="/tmp/ts-parent/pom.xml",
    )
    wrapped = EventLoopException(violation)
    wrapped.__cause__ = violation
    node = build_integration(Role(raises=wrapped), led)

    result = await node.invoke_async("build it", invocation_state=led)

    payload = json.loads(payload_of(result.results[INTEGRATION_NODE]))
    assert "refused tool: sandbox_file_editor" in payload["did_not_finish"]
    events = [e for e in read_trace(led) if e.get("node") == INTEGRATION_NODE]
    assert len(events) == 1
    assert events[0]["tool"] == "sandbox_file_editor"
    assert events[0]["path"] == "/tmp/ts-parent/pom.xml"
    assert events[0]["cause"] == "GuardrailViolation", "the type a HALT.md would have named"


async def test_the_reason_is_recorded_in_the_trace_log_without_disturbing_its_other_readers(
    tmp_path: Path,
) -> None:
    """One event, and it must be invisible to all three of `trace.jsonl`'s established consumers.

    `nodes/terminal.py` selects `phase == "exit"` for the traceability matrix and
    `node == "guidance"` for the provenance table, and `activity.recount_events` counts only
    `node` in `{"tool", "model"}`. So the event uses none of those: `phase` is `unfinished` and
    `node` is `executer`. The recount matters: a refused call
    is already counted exactly once as a `denied_tool_calls` (an `attempt` with no
    `result`), and a second event that counted would double it.
    """
    led = _ledger(tmp_path)
    append_trace(
        led, {"node": "tool", "phase": "attempt", "role": INTEGRATION_LABEL, "tool": "shell"}
    )
    before = recount_events(read_trace(led))

    node = build_integration(Role(raises=RuntimeError("boom")), led)
    await node.invoke_async("build it", invocation_state=led)

    events = read_trace(led)
    recorded = [e for e in events if e.get("node") == INTEGRATION_NODE]
    assert len(recorded) == 1
    assert recorded[0]["phase"] == PHASE_UNFINISHED
    assert recorded[0]["phase"] != "exit"
    assert recorded[0]["node"] != "guidance"
    assert recorded[0]["role"] == INTEGRATION_LABEL
    assert recorded[0]["error"] == "RuntimeError: boom"
    assert recount_events(events) == before, "no counter may move for a call that never happened"


async def test_a_reason_spanning_several_lines_is_flattened_to_one(tmp_path: Path) -> None:
    """`status.md` renders each `failures` entry as a single `- ` bullet, so a newline breaks the list.

    Not hypothetical: a provider `ValidationException` quotes a
    message index out of a whole conversation, and a Maven failure quotes a stack trace. The reason is
    also interpolated into a note paragraph under the build line, where a newline would end the
    paragraph early and leave the rest reading as body text.
    """
    led = _ledger(tmp_path)
    node = build_integration(Role(raises=RuntimeError("first line\n\tsecond line\n  third")), led)

    result = await node.invoke_async("build it", invocation_state=led)

    payload = json.loads(payload_of(result.results[INTEGRATION_NODE]))
    assert payload["did_not_finish"] == "RuntimeError: first line second line third"
    assert "\n" not in payload["failures"][0]


async def test_an_enormous_reason_is_truncated_by_the_same_bound_the_audit_log_uses(
    tmp_path: Path,
) -> None:
    """A provider error can quote a whole message list, and this string lands in two places.

    `activity.truncate` is reused rather than re-spelled, because `trace.jsonl` is read with `grep`
    and two spellings of "truncated here" would be two things a reader has to know about.
    """
    led = _ledger(tmp_path)
    node = build_integration(Role(raises=RuntimeError("x" * 4000)), led)

    result = await node.invoke_async("build it", invocation_state=led)

    payload = json.loads(payload_of(result.results[INTEGRATION_NODE]))
    assert len(payload["did_not_finish"]) < 700
    assert "more chars)" in payload["did_not_finish"]


# --- what must still get out ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "escaping",
    [asyncio.CancelledError("killed from outside"), KeyboardInterrupt()],
    ids=["asyncio.CancelledError", "KeyboardInterrupt"],
)
async def test_a_cancellation_still_propagates_through_the_frame(
    tmp_path: Path, escaping: BaseException
) -> None:
    """`except Exception`, never `except BaseException` — the falsifiable half of that sentence.

    Both of these are `BaseException` subclasses and neither is an `Exception`, so the handler must
    not see them. This is not tidiness: the CLI's cancellation handling is downstream of
    this frame and depends on the cancellation reaching it, and `autonomous_agent/harness/abx_harness.py` bounds an arm-X
    trial with `asyncio.wait_for`, whose `TimeoutError` contract depends on a `CancelledError` still
    being in flight when the awaited frame unwinds. Swallowing one here would report "the Executer did
    not finish" about a run that was killed, write files while the task was cancelling, and make a
    killed trial journal as a scored completion.

    Nothing is written on this path either — asserted, because a handler that recorded the event and
    *then* re-raised would look correct and would still be logging a stage failure that did not
    happen.
    """
    led = _ledger(tmp_path)
    node = build_integration(Role(raises=escaping), led)

    with pytest.raises(type(escaping)):
        await node.invoke_async("build it", invocation_state=led)

    assert not [e for e in read_trace(led) if e.get("node") == INTEGRATION_NODE]


class _HostileBool:
    """An object that raises when truth-tested. Not exotic: any lazy proxy can behave this way."""

    def __bool__(self) -> bool:
        raise ValueError("I cannot be truth-tested")


class _FalsyCause(Exception):
    """A wrapped exception that is falsy *and* carries the refusal facts, which is the quiet half."""

    tool = "sandbox_file_editor"
    path = "/tmp/x/pom.xml"

    def __len__(self) -> int:
        return 0


class _HostileCause(Exception):
    """An exception whose `__cause__` cannot be truth-tested. A property, so the walk must read it."""

    @property  # type: ignore[override]
    def __cause__(self) -> Any:
        return _HostileBool()


async def test_a_cause_that_cannot_be_truth_tested_does_not_take_the_run_down(
    tmp_path: Path,
) -> None:
    """The chain walk must not choose between its two links with `or`, which truth-tests a provider's
    exception.

    `_attr` is guarded; an `or` around it would not be:
    `_chain(...)` would raise `ValueError: I cannot be truth-tested` and `IntegrationNode.invoke_async`
    would re-raise it — the fatal `Graph._execute_node` outcome this whole module exists to remove,
    reached for a more obscure reason than the one being caught, and out of the `except Exception`
    handler that is the last line of defence.

    Nothing in the failure path may raise, and this test makes that property falsifiable.
    """
    led = _ledger(tmp_path)
    node = build_integration(Role(raises=_HostileCause("boom")), led)

    result = await node.invoke_async("build it", invocation_state=led)

    assert result.status is Status.COMPLETED
    assert json.loads(payload_of(result.results[INTEGRATION_NODE]))["did_not_finish"]
    assert [e["phase"] for e in read_trace(led) if e.get("node") == INTEGRATION_NODE] == [
        PHASE_UNFINISHED
    ]


async def test_a_falsy_cause_is_still_walked_so_the_refused_tool_survives(tmp_path: Path) -> None:
    """The quiet half of the same property: a falsy link is still walked.

    `A or B` skips a link that is merely *falsy*, so an exception whose `__cause__` defines
    `__len__ == 0` would truncate the walk — losing the refused tool and path, the two fields the
    `executer`/`unfinished` event exists to carry ("which tool was refused" is the first thing a
    reader wants).

    **The wrapper here is a plain exception with `__cause__` set and no `original_exception`.**
    Driven through an `EventLoopException`, an `or` would fall through the falsy `__cause__`
    to `original_exception`, which happens to be the same object, so the truncation would be
    invisible. A `raise ... from` with no
    second link is where falsiness alone decides, and that is the shape asserted.
    """
    led = _ledger(tmp_path)
    outer = RuntimeError("the event loop wrapped something")
    outer.__cause__ = _FalsyCause("refused")
    node = build_integration(Role(raises=outer), led)

    await node.invoke_async("build it", invocation_state=led)

    event = next(e for e in read_trace(led) if e.get("node") == INTEGRATION_NODE)
    assert event["tool"] == "sandbox_file_editor"
    assert event["path"] == "/tmp/x/pom.xml"


class RoleWithMetrics(Role):
    """A role that has spent tokens before it fails, the way a real `Agent` has.

    `event_loop_metrics.accumulated_usage` is the same object `activity.py`'s harvest reads, which is
    what makes the forwarded figure and the ledger's figure the same measurement rather than two.
    """

    def __init__(self, usage: Usage, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        metrics = EventLoopMetrics()
        metrics.accumulated_usage = usage
        self.event_loop_metrics = metrics


async def test_the_tokens_burned_before_the_failure_are_not_lost_with_the_report(
    tmp_path: Path,
) -> None:
    """The accounting consequence of substituting a result, and it is measured in dollars.

    With the frame in place a failing Executer leaves a `GraphResult`, so
    `autonomous_agent/harness/abx_harness.py` takes the
    `GraphResult` branch (`if result is None and harvest_usage is not None`) instead of the ledger
    harvest, and a substituted result
    reporting zeros would publish zeros for the whole Executer stage.

    So the role's own accumulated usage rides the substituted result. The **outer** figure is what is
    asserted here, and that is the one that matters rather than a convenience: the graph copies
    `multi_agent_result.accumulated_usage` onto the `NodeResult` it stores and sums that into the graph
    total (`multiagent/graph.py`, the MultiAgentBase branch), and both `usage_from_graph_result` and
    `usage_by_role` read the graph's copies. The inner `NodeResult` this frame builds through
    `nodes.base.node_result` keeps zeros, exactly as every other deterministic node's does, and nothing
    reads it — `tests/integration/test_graph_routing.py` drives the whole path through a real graph.
    """
    led = _ledger(tmp_path)
    usage = Usage(
        inputTokens=90000, outputTokens=4330, totalTokens=94330, cacheReadInputTokens=1234
    )
    node = build_integration(
        RoleWithMetrics(usage, raises=RuntimeError("the container went away")), led
    )

    result = await node.invoke_async("build it", invocation_state=led)

    assert result.status is Status.COMPLETED, "still a report the graph will carry"
    assert result.accumulated_usage["totalTokens"] == 94330
    assert (
        result.accumulated_usage["cacheReadInputTokens"] == 1234
    ), "cache tokens exist only at the per-node level, so dropping them here drops them everywhere"
    assert result.accumulated_usage["inputTokens"] == 90000


async def test_a_role_with_no_usage_to_report_still_gets_its_report(tmp_path: Path) -> None:
    """The forward is a floor and never a requirement: no metrics means zeros, not a lost run.

    A `FunctionNode` stand-in has no `event_loop_metrics` at all, and a role that failed before its
    first model call has nothing accumulated. Both must land on
    zeros, because the failure path may not acquire a new way to fail.
    """
    led = _ledger(tmp_path)
    node = build_integration(Role(raises=RuntimeError("boom")), led)

    result = await node.invoke_async("build it", invocation_state=led)

    assert result.accumulated_usage["totalTokens"] == 0
    assert json.loads(payload_of(result.results[INTEGRATION_NODE]))["build_ok"] is False


# --- the success path carries the role's own result ----------------------------------------------


async def test_a_successful_agent_result_is_carried_through_rather_than_re_serialised(
    tmp_path: Path,
) -> None:
    """The inner `AgentResult` stays the `NodeResult`'s result, so its JSON reaches `run_report`.

    `NodeResult.get_agent_results()` flattens a nested `MultiAgentResult` down to the real
    `AgentResult`, and `Graph._build_node_input` stringifies that — which for a role Agent returns
    `structured_output.model_dump_json()`. Rebuilding the result from its text would work today and
    would quietly drop the structured output the moment a field was added to `IntegrationReport`, so
    identity is the assertion.
    """
    led = _ledger(tmp_path)
    inner = agent_result(PASSING)
    node = build_integration(Role(result=inner), led)

    result = await node.invoke_async("build it", invocation_state=led)

    assert result.status is Status.COMPLETED
    assert result.results[INTEGRATION_NODE].result is inner
    assert result.results[INTEGRATION_NODE].get_agent_results() == [inner]
    assert json.loads(str(inner))["build_ok"] is True
    assert not [e for e in read_trace(led) if e.get("node") == INTEGRATION_NODE]


async def test_the_token_counts_the_role_burned_are_forwarded(tmp_path: Path) -> None:
    """Arm X's per-role figures come off `node_result.accumulated_usage`, so this is money.

    `autonomous_agent/harness/accounting.py::usage_by_role` reads that field per node, and cache tokens exist
    *only* there — the graph level sums three keys and drops them. A wrapper reporting zeros would
    take the Executer out of arm X's per-role token table without any error.
    Both levels are asserted because
    the graph copies the outer one onto the `NodeResult` it stores and sums it into the graph total.
    """
    led = _ledger(tmp_path)
    usage = Usage(
        inputTokens=1200,
        outputTokens=300,
        totalTokens=1500,
        cacheReadInputTokens=900,
    )
    node = build_integration(Role(result=agent_result(PASSING, usage=usage)), led)

    result = await node.invoke_async("build it", invocation_state=led)

    assert result.accumulated_usage["inputTokens"] == 1200
    assert result.accumulated_usage["cacheReadInputTokens"] == 900
    assert result.results[INTEGRATION_NODE].accumulated_usage["outputTokens"] == 300
    assert result.execution_count == 1
    # `accumulated_metrics` too, at both levels: a constant `Metrics(latencyMs=0)` in place of the
    # forward would pass every usage assertion, while `_as_multiagent_result` carries usage *and*
    # metrics.
    assert result.accumulated_metrics["latencyMs"] == 4321
    assert result.results[INTEGRATION_NODE].accumulated_metrics["latencyMs"] == 4321


async def test_a_role_that_already_returns_a_multiagent_result_is_passed_straight_back(
    tmp_path: Path,
) -> None:
    """Both node kinds have to work, and a `FunctionNode` is what every test stand-in here is.

    `Agent.invoke_async` returns an `AgentResult`; a `MultiAgentBase.invoke_async` returns a
    `MultiAgentResult` already. Re-wrapping the second would nest it a level deeper and change what
    `_build_node_input` reads, so it is returned untouched — identity, because that is the only
    assertion that cannot pass by coincidence.
    """
    led = _ledger(tmp_path)
    stand_in = FunctionNode(lambda text, state: PASSING, name="integration")
    node = build_integration(stand_in, led)

    result = await node.invoke_async("build it", invocation_state=led)

    assert isinstance(result, MultiAgentResult)
    assert json.loads(payload_of(result.results["integration"]))["build_ok"] is True


async def test_an_interrupting_role_keeps_its_interrupt_rather_than_reporting_completion(
    tmp_path: Path,
) -> None:
    """The graph's own Agent branch maps `stop_reason == "interrupt"` to INTERRUPTED; so does this.

    Unreachable on today's wiring — only `resolve_gap` on the Business Agent raises an interrupt, and
    the Executer holds no interrupt-capable tool — and asserted anyway, because the failure mode of
    getting it wrong is silent: a COMPLETED result with the interrupts dropped would have the graph
    carry on past a role that was waiting for a human.
    """
    led = _ledger(tmp_path)
    interrupted = AgentResult(
        stop_reason="interrupt",
        message=Message(role="assistant", content=[ContentBlock(text="need a human")]),
        metrics=EventLoopMetrics(),
        state={},
    )
    node = build_integration(Role(result=interrupted), led)

    result = await node.invoke_async("build it", invocation_state=led)

    assert result.status is Status.INTERRUPTED
    assert result.results[INTEGRATION_NODE].status is Status.INTERRUPTED


async def test_the_role_is_invoked_once_with_the_ledger_as_its_invocation_state(
    tmp_path: Path,
) -> None:
    """Exactly one call, and `invocation_state` passed by keyword.

    By keyword because that is the one spelling both node kinds accept: `Agent.invoke_async` declares
    it keyword-only, a `MultiAgentBase.invoke_async` positional-or-keyword. Once, because "each role
    runs exactly once" is the pipeline's invariant and a wrapper is the obvious place to accidentally
    retry.
    """
    led = _ledger(tmp_path)
    role = Role(result=agent_result(PASSING))
    node = build_integration(role, led)

    await node.invoke_async("build it", invocation_state=led)

    assert role.calls == 1
    assert role.seen[0]["invocation_state"] is led
    assert role.seen[0]["task"] == "build it"


# --- the frame may not become the thing that loses the run ---------------------------------------


class _Unprintable(Exception):
    """An exception whose `__str__` raises. Contrived, and the class of thing that reaches here is
    not: the frame's whole purpose is failures nobody enumerated, and a provider exception carrying a
    lazily-rendered payload is one `repr` away from this."""

    def __str__(self) -> str:
        raise ValueError("this exception cannot be rendered")


class _Hostile(Exception):
    """An exception whose attribute lookup raises, which is what the `__cause__` walk does to it."""

    def __getattr__(self, name: str) -> Any:
        raise ValueError(f"attribute {name} is a trap")


@pytest.mark.parametrize(
    "exc", [_Unprintable(), _Hostile()], ids=["bad __str__", "bad __getattr__"]
)
async def test_an_exception_that_cannot_be_described_still_yields_a_report(
    tmp_path: Path, exc: Exception
) -> None:
    """A lost description must not become a lost run — the rule `activity.log_audit_event` states.

    The whole frame exists so a failure inside the Executer costs the run its build verdict and
    nothing else. An unguarded `str(exc)` or `getattr(exc, "tool", None)` inside the handler would
    raise *out of* the handler, reach `Graph._execute_node`, and give back exactly the fatal outcome
    the frame removes — for a more obscure reason than the one it was catching.
    """
    led = _ledger(tmp_path)
    node = build_integration(Role(raises=exc), led)

    result = await node.invoke_async("build it", invocation_state=led)

    assert result.status is Status.COMPLETED
    payload = json.loads(payload_of(result.results[INTEGRATION_NODE]))
    assert type(exc).__name__ in payload["did_not_finish"]


async def test_a_ledger_less_build_records_nothing_and_still_reports(tmp_path: Path) -> None:
    """`build_roles(ledger=None)` is the dry run, and it has no run directory to write into.

    `activity.log_audit_event` already no-ops on a None ledger, so this asserts the frame reaches it
    rather than reimplementing the check — and that the report is produced either way, because the
    absence of a place to log is not a reason to lose the stage's own account of itself.
    """
    node = build_integration(Role(raises=RuntimeError("boom")), None)

    result = await node.invoke_async("build it", invocation_state=None)

    assert result.status is Status.COMPLETED
    assert json.loads(payload_of(result.results[INTEGRATION_NODE]))["did_not_finish"]


# --- the wiring ----------------------------------------------------------------------------------


def test_the_node_keeps_the_executer_name_so_the_graph_is_unchanged(tmp_path: Path) -> None:
    """The node id, and the fact that `RoleNodes.integration` is still the role itself.

    `graph.py` passes the id explicitly, so the wrapper's `name` does not decide it — asserted anyway
    because `tests/integration/test_graph_routing.py` pins `execution_order` as a list of literals and
    `tests/unit/test_roles.py` reads ~25 attributes off `roles.integration`, which only works while
    `build_roles` keeps returning the Agent and the wrapping happens in the graph.
    """
    led = _ledger(tmp_path)
    role = Role()
    node = build_integration(role, led)

    assert isinstance(node, IntegrationNode)
    assert node.name == "integration"
    assert node.role is role


async def test_a_result_shape_the_frame_does_not_understand_is_a_stage_failure_not_a_crash(
    tmp_path: Path,
) -> None:
    """A role returning something that is neither result type is caught by the same handler.

    Deliberate: the conversion sits *inside* the try. Such a return can only be a defect in this
    repo rather than a model's doing, and the honest outcome for a defect at this node is the same as
    for anything else here — the run keeps its documents and the report says the stage did not finish
    and why. Reporting it is a degradation over reporting the build; ending the run is a bigger one.
    """
    led = _ledger(tmp_path)
    node = build_integration(Role(result="a bare string"), led)

    result = await node.invoke_async("build it", invocation_state=led)

    assert result.status is Status.COMPLETED
    assert (
        "did not understand"
        in json.loads(payload_of(result.results[INTEGRATION_NODE]))["did_not_finish"]
    )


def test_node_result_is_not_reused_for_the_success_path(tmp_path: Path) -> None:
    """A guard on a subtle temptation: `nodes.base.node_result` cannot carry a role's own result.

    It stringifies its payload through `_as_text`, which `json.dumps` a non-`BaseModel` — an
    `AgentResult` is not JSON-serialisable, so a success path routed through it would raise inside the
    frame that exists to stop things raising. Asserted here so the reason is recorded where someone
    would look before "simplifying" the two paths into one.
    """
    with pytest.raises(TypeError):
        node_result("integration", agent_result(PASSING))


async def test_the_failure_report_is_a_plain_object_with_no_metrics_of_its_own(
    tmp_path: Path,
) -> None:
    """Zero usage on the failure path is accurate rather than defaulted, and worth saying.

    A role that raised may well have burned tokens, and they are *not* lost: `activity.py` harvests
    usage into the ledger as each model call completes, which is a different
    path from this one and survives exactly this kind of failure. What the graph learns from here is
    zero — a raising node's `NodeResult` carries
    `Usage(0, 0, 0)` too.
    """
    led = _ledger(tmp_path)
    node = build_integration(Role(raises=RuntimeError("boom")), led)

    result = await node.invoke_async("build it", invocation_state=led)

    assert result.accumulated_usage["totalTokens"] == 0
    assert isinstance(result.results[INTEGRATION_NODE], NodeResult)
    assert result.accumulated_metrics == Metrics(latencyMs=0)


# --- a result without a report --------------------------------------------------------------------


SENTENCE = "A failure in the new company code. Let me look at it before moving on."


def _text_result(text: str) -> AgentResult:
    """What `dispatcher.result_of` builds for a contained role that answered in prose, and what an
    in-process role returns when it never called its output tool: an
    `AgentResult` with no `structured_output`."""
    return AgentResult(
        stop_reason="end_turn",
        message=Message(role="assistant", content=[ContentBlock(text=text)]),
        metrics=EventLoopMetrics(),
        state={},
        structured_output=None,
    )


async def test_a_result_without_a_report_is_the_did_not_finish_frame_not_a_completion(
    tmp_path: Path,
) -> None:
    """A role that ends on one sentence of text and no `IntegrationReport` is the stage producing
    no report: the did-not-finish frame, named, on the record - never a finished stage whose
    `run_report` gets prose, renders no build line and a repairs line that says `none`.
    """
    led = _ledger(tmp_path)
    role = RoleWithMetrics(
        Usage(inputTokens=28_591, outputTokens=154, totalTokens=28_745),
        result=_text_result(SENTENCE),
    )
    node = build_integration(role, led)

    result = await node.invoke_async("build it", invocation_state=led)

    assert result.status is Status.COMPLETED
    payload = json.loads(payload_of(result.results[INTEGRATION_NODE]))
    report = IntegrationReport.model_validate(payload)
    assert report.did_not_finish is not None
    assert "returned no IntegrationReport" in report.did_not_finish
    assert SENTENCE in report.did_not_finish and "text only" in report.did_not_finish
    assert report.build_ok is False and report.failures == [report.did_not_finish]
    assert report.compiled is None and report.workspace_present is None
    assert led[INTEGRATION_REPORT_KEY] == REPORT_MISSING
    events = [e for e in read_trace(led) if e.get("node") == INTEGRATION_NODE]
    assert len(events) == 1 and events[0]["phase"] == PHASE_NO_REPORT
    assert (
        events[0]["text_head"].startswith(SENTENCE[:40]) and events[0]["role"] == INTEGRATION_LABEL
    )
    assert events[0]["stop_reason"] == "end_turn"
    # the tokens the role spent ride the substituted result, as they do on the exception path
    assert result.accumulated_usage["outputTokens"] == 154
    # a report result: no event, no key - byte for byte the success path
    led2 = _ledger(tmp_path / "ok")
    inner = agent_result(PASSING)
    result2 = await build_integration(Role(result=inner), led2).invoke_async(
        "build it", invocation_state=led2
    )
    assert result2.results[INTEGRATION_NODE].result is inner
    assert INTEGRATION_REPORT_KEY not in led2
    assert not [e for e in read_trace(led2) if e.get("node") == INTEGRATION_NODE]
    # the exception path names the missing report in the ledger too
    led3 = _ledger(tmp_path / "raised")
    await build_integration(Role(raises=RuntimeError("boom")), led3).invoke_async(
        "x", invocation_state=led3
    )
    assert led3[INTEGRATION_REPORT_KEY] == REPORT_MISSING
    # a bare text result with no text at all is still a missing report, quoted as empty
    led4 = _ledger(tmp_path / "empty")
    result4 = await build_integration(Role(result=_text_result("")), led4).invoke_async(
        "x", invocation_state=led4
    )
    payload4 = json.loads(payload_of(result4.results[INTEGRATION_NODE]))
    assert "returned no IntegrationReport" in payload4["did_not_finish"]


async def test_exit_criteria_missing_executer_report_never_faked(tmp_path: Path) -> None:
    """A missing report is never faked: the frame, the event, the ledger key and the gotcha page."""
    led = _ledger(tmp_path)
    node = build_integration(Role(result=_text_result("A failure in the new company code.")), led)
    result = await node.invoke_async("build it", invocation_state=led)
    assert result.status is Status.COMPLETED
    payload = json.loads(payload_of(result.results[INTEGRATION_NODE]))
    report = IntegrationReport.model_validate(payload)
    assert (
        report.did_not_finish is not None
        and "returned no IntegrationReport" in report.did_not_finish
    )
    assert "A failure in the new company code." in report.did_not_finish
    (event,) = [e for e in read_trace(led) if e.get("node") == INTEGRATION_NODE]
    assert event["phase"] == PHASE_NO_REPORT and "text_head" in event
    assert led[INTEGRATION_REPORT_KEY] == "missing"
    led2 = _ledger(tmp_path / "ok")
    await build_integration(Role(result=agent_result(PASSING)), led2).invoke_async(
        "x", invocation_state=led2
    )
    assert INTEGRATION_REPORT_KEY not in led2
    assert not [e for e in read_trace(led2) if e.get("phase") == PHASE_NO_REPORT]


# --- the toolchain the post-build read follows -----------------------------------------------------

_XUNIT = """<testsuite name="test/unit/handlers.test.js" tests="2" failures="1">
<testcase name="#1 returns 200"/>
<testcase name="#2 rejects an empty body"><failure message="expected 400">expected 400</failure></testcase>
</testsuite>
"""


class _Measured:
    """A finished preflight: `result()` answers its baseline at once."""

    def __init__(self, baseline: Baseline) -> None:
        self.baseline = baseline
        self.finished_at = time.time() - 30.0

    async def result(self) -> Baseline:
        return self.baseline


class _Building(Role):
    """A role whose build writes one JUnit report under `scratch/a/` before it answers."""

    def __init__(self, workspace: Path, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.workspace = workspace

    async def invoke_async(
        self, task: Any, invocation_state: dict[str, Any] | None = None, **kwargs: Any
    ) -> Any:
        report = self.workspace / "scratch" / "a" / "test" / "results" / "xunit.xml"
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(_XUNIT, encoding="utf-8")
        soon = time.time() + 2.0  # unambiguously after the node's own start stamp
        os.utime(report, (soon, soon))
        return await super().invoke_async(task, invocation_state, **kwargs)


async def test_the_node_reads_reports_through_the_toolchain_it_was_built_with(
    tmp_path: Path,
) -> None:
    failed = [
        "a::test/unit/handlers.test.js::1 returns 200",
        "a::test/unit/handlers.test.js::2 rejects an empty body",
    ]
    baseline = Baseline(failed=failed, source="junit", command="npm run test:unit")
    led = _ledger(tmp_path)
    role = _Building(Path(led["workspace"]), result=agent_result(PASSING))
    node = build_integration(role, led, _Measured(baseline), toolchain=NODE)
    assert node.toolchain is NODE

    result = await node.invoke_async("build it", invocation_state=led)

    assert result.status is Status.COMPLETED
    record = led[TEST_REPAIRS_KEY]
    assert record["source"] == "junit"
    assert record["repaired"] == 1 and record["baseline_failing_now"] == [failed[1]]
    assert record["related"] + record["unrelated"] + record["incidental"] == [failed[0]]
    (event,) = [e for e in read_trace(led) if e.get("node") == "test_repairs"]
    assert event["source"] == "junit" and event["phase"] == "done"
    # The same tree under the default toolchain: no surefire report, so the classification falls
    # back to the integration report - `report`.
    led2 = _ledger(tmp_path / "maven")
    role2 = _Building(Path(led2["workspace"]), result=agent_result(PASSING))
    node2 = build_integration(role2, led2, _Measured(baseline))
    assert node2.toolchain is MAVEN and IntegrationNode(role2, led2).toolchain is MAVEN
    await node2.invoke_async("build it", invocation_state=led2)
    assert led2[TEST_REPAIRS_KEY]["source"] == "report"
    assert led2[TEST_REPAIRS_KEY]["repaired"] == 0
    assert led2[TEST_REPAIRS_KEY]["baseline_failing_now"] == failed
