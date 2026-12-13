"""Deterministic graph nodes.

Strands Graph nodes must be an Agent or a MultiAgentBase. FunctionNode adapts a plain Python
function into a node so routing, caps and artifact writing stay out of the model's hands.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any, cast

from pydantic import BaseModel
from strands.agent.agent_result import AgentResult
from strands.multiagent.base import MultiAgentBase, MultiAgentResult, NodeResult, Status
from strands.telemetry.metrics import EventLoopMetrics
from strands.types.content import ContentBlock, Message
from strands.types.event_loop import Metrics, Usage

# `Graph._build_node_input` emits one whole block per upstream node header, spelled exactly
# `f"\nFrom {dep_id}:"`. Anchoring on a whole block, rather than searching the concatenated text,
# is why a stakeholder prompt cannot forge a section header: the prompt always arrives inside the
# single `Original Task: ...` block, which by construction cannot match.
#
# **Public, because a second consumer needs the same anchor and two copies of it would be free to
# drift.** `task_text` uses it to *drop* the prompt block for deterministic parsers;
# `nodes/dev_pool.py::_locate_payload` uses it to bound where it will look for the `design_gate` payload,
# while still handing every block on to its children. Same reasoning either way: an object decoded out of
# the stakeholder's prose must not be able to pass as an upstream node's artifact.
NODE_SECTION_RE = re.compile(r"^\s*From \S+:\s*$")


def _as_text(payload: Any) -> str:
    if isinstance(payload, BaseModel):
        return payload.model_dump_json()
    if isinstance(payload, str):
        return payload
    return json.dumps(payload, indent=2)


def _agent_result(text: str) -> AgentResult:
    return AgentResult(
        stop_reason="end_turn",
        message=Message(role="assistant", content=[ContentBlock(text=text)]),
        metrics=EventLoopMetrics(),
        state={},
    )


#: The `Usage` keys a node may copy off an Agent's `event_loop_metrics.accumulated_usage`: the three the
#: SDK always accumulates, plus the two cache counters it carries only when the model reported them.
#:
#: **Named here because two nodes harvest usage off a role object and a second copy of this tuple
#: would be free to drift.** `nodes/integration.py::_usage_burned` reads it off a role that
#: *failed*, so its report is not zeros; `nodes/dev_pool.py::_child_usage` reads it off each fan-out
#: child, so the Graph sees what N agents inside one node spent. `_as_usage` below drops any key `Usage`
#: does not declare, so a short list here is a silent loss rather than a type error — which is exactly
#: why it is one list.
USAGE_KEYS = (
    "inputTokens",
    "outputTokens",
    "totalTokens",
    "cacheReadInputTokens",
    "cacheWriteInputTokens",
)


def usage_counts(raw: Any) -> dict[str, int] | None:
    """The `USAGE_KEYS` an `accumulated_usage` mapping actually holds, or `None`.

    **It does not raise for anything the SDK produces, which is not the same as "cannot raise"**:
    `raw.get(key)` is a call on whatever was handed in, so a mapping with a hostile `get` would
    propagate. Both callers wrap it (`nodes/integration.py::_usage_burned` inside a frame whose whole
    job is to not raise, `nodes/dev_pool.py::_child_usage` in its own `try`), and the only real
    producer is `EventLoopMetrics.accumulated_usage`, a plain dict.

    `None` rather than `{}` for nothing usable, because `node_result(usage=None)` keeps the zero it
    would have used anyway and a caller can still tell "no figure" from "a figure of zero".

    `bool` is excluded explicitly: it is an `int` subclass, and a `True` reaching a token count would be
    summed as 1 and published as a token nobody spent.
    """
    if not isinstance(raw, dict):
        return None
    counts = {
        key: value
        for key in USAGE_KEYS
        if isinstance(value := raw.get(key), int) and not isinstance(value, bool)
    }
    return counts or None


def _as_usage(counts: dict[str, int] | None) -> Usage:
    """Build the `Usage` TypedDict `MultiAgentResult` requires from loose token counts.

    Counts reach this module as a plain dict because they are summed key by key across a fan-out
    (`DevTier._usage`), a shape `Usage` cannot hold: it *requires* three keys, and a sum that has
    not started yet has none of them. Normalising once, here, is what lets that arithmetic stay on
    an ordinary dict while the Graph is still handed a real `Usage`.

    The three required counters are always present — the Graph reads them with `.get(key, 0)`, so a
    filled-in zero is the number it would have used anyway — and the two optional cache counters are
    carried only when the model reported them, which is exactly how
    `EventLoopMetrics._accumulate_usage` treats them. Keys outside `Usage` are dropped: the only
    producer is `EventLoopMetrics.accumulated_usage`, which never emits any.
    """
    counts = counts or {}
    usage = Usage(
        inputTokens=counts.get("inputTokens", 0),
        outputTokens=counts.get("outputTokens", 0),
        totalTokens=counts.get("totalTokens", 0),
    )
    if "cacheReadInputTokens" in counts:
        usage["cacheReadInputTokens"] = counts["cacheReadInputTokens"]
    if "cacheWriteInputTokens" in counts:
        usage["cacheWriteInputTokens"] = counts["cacheWriteInputTokens"]
    return usage


def add_counts(*parts: dict[str, int] | None) -> dict[str, int] | None:
    """Sum loose token counts key by key over `USAGE_KEYS`; `None` when no part carries a figure.

    The Executer node's spend is the role's plus its preflight instance's, two figures that
    reach the node as plain dicts; a key present in either part is present in the sum.
    """
    total: dict[str, int] = {}
    for part in parts:
        for key, value in (part or {}).items():
            if key in USAGE_KEYS and isinstance(value, int) and not isinstance(value, bool):
                total[key] = total.get(key, 0) + value
    return total or None


def spent(counts: dict[str, int] | None) -> bool:
    """Whether a usage figure holds any token at all - the test for "the result carried no usage"."""
    return any(int(v or 0) > 0 for v in (counts or {}).values())


def with_usage(
    result: MultiAgentResult, name: str, counts: dict[str, int] | None
) -> MultiAgentResult:
    """`result` with `counts` as its `accumulated_usage` at both levels - the node keyed under `name` and
    the top-level figure the graph sums. Nothing else on it changes; `counts` of `None` leaves
    the result untouched.
    """
    if counts is None:
        return result
    usage = _as_usage(counts)
    node = result.results.get(name)
    if node is not None:
        node.accumulated_usage = usage
    result.accumulated_usage = usage
    return result


def node_result(
    name: str,
    payload: Any,
    *,
    status: Status = Status.COMPLETED,
    usage: dict[str, int] | None = None,
) -> MultiAgentResult:
    """Wrap a deterministic payload so the Graph sees the same shape an Agent node produces.

    `usage` carries token counts for work a node did through agents of its own, which
    the Graph would otherwise never see: it sums `accumulated_usage` off each node's
    result, so a node that fans out internally and reports nothing here makes its own
    model calls invisible. A node that made no calls passes None and keeps the zero,
    which is then accurate rather than merely default.
    """
    return MultiAgentResult(
        status=status,
        results={name: NodeResult(result=_agent_result(_as_text(payload)), status=status)},
        accumulated_usage=_as_usage(usage),
    )


def as_multiagent_result(result: Any, name: str) -> MultiAgentResult:
    """One node result in the shape the graph's `MultiAgentBase` branch reads, keyed under `name`.

    Shared by `nodes/integration.IntegrationNode` and `nodes/test_preflight.PreflightGate` (in front
    of the `developer` node), which both convert a bare Agent's `AgentResult` the same way. The inner
    `AgentResult` stays the `NodeResult`'s `result` (so `payload_of` still renders
    `structured_output.model_dump_json()`) and `accumulated_usage` and `accumulated_metrics` are
    forwarded at both levels (so the node's tokens reach the graph total and the per-role table). A
    `MultiAgentResult` is returned untouched; anything else is a `TypeError` the caller decides
    about.
    """
    if isinstance(result, MultiAgentResult):
        return result
    if not isinstance(result, AgentResult):
        raise TypeError(
            f"the {name} frame did not understand a result of type {type(result).__name__!r}: it "
            f"handles the AgentResult a role Agent returns and the MultiAgentResult a FunctionNode "
            f"returns, and nothing else"
        )
    metrics = getattr(result, "metrics", None)
    usage = getattr(metrics, "accumulated_usage", None) or Usage(
        inputTokens=0, outputTokens=0, totalTokens=0
    )
    accumulated = getattr(metrics, "accumulated_metrics", None) or Metrics(latencyMs=0)
    interrupts = getattr(result, "interrupts", None) or []
    status = (
        Status.INTERRUPTED
        if getattr(result, "stop_reason", "end_turn") == "interrupt"
        else Status.COMPLETED
    )
    return MultiAgentResult(
        status=status,
        results={
            name: NodeResult(
                result=result,
                status=status,
                accumulated_usage=usage,
                accumulated_metrics=accumulated,
                execution_count=1,
                interrupts=interrupts,
            )
        },
        accumulated_usage=usage,
        accumulated_metrics=accumulated,
        execution_count=1,
        interrupts=interrupts,
    )


def payload_of(result: NodeResult) -> str:
    """Extract a node's text payload, whether it came from an Agent or a FunctionNode."""
    agent_result = result.result
    if not isinstance(agent_result, AgentResult):
        return str(result)
    # A role Agent is configured with a structured_output_model, so its artifact arrives validated
    # in structured_output. The message text beside it is the model's prose, which is exactly what
    # downstream parsers must not be handed.
    if agent_result.structured_output is not None:
        return agent_result.structured_output.model_dump_json()
    message = agent_result.message
    # Message may be a dict or a Message object
    if isinstance(message, dict):
        content = message.get("content", [])
        if not content:
            return ""
        return content[0].get("text", "")
    return str(result)


def task_text(task: Any) -> str:
    """Normalize a node's incoming task to the text the deterministic nodes parse.

    Strands types a node's task as `MultiAgentInput` — `str | list[ContentBlock] |
    list[InterruptResponseContent]` — and a Graph hands over a bare `str` only to an entry point
    invoked directly. Everything else arrives as a list of blocks, whose `str()` is a Python
    list-of-dicts repr: the leading `{'text': ...}` captures the JSON-object regex every node uses
    to recover its artifact, and `json.loads` then fails on the single quotes. So the text blocks
    are concatenated here, once, rather than repr'd at each call site.

    **Only the upstream sections are kept.** `Graph._build_node_input` emits, as separate blocks,
    `Original Task: <the stakeholder's prompt>`, then `Inputs from previous nodes:`, then one
    `From <node id>:` header per satisfied incoming edge followed by that node's payload. The prompt
    is of no use to a deterministic parser and is actively harmful: prose as ordinary as *make it
    return {"status": "ok"} on success* puts a decodable object ahead of the real artifact, which a
    gate would then fail to validate. Dropping the prompt narrows the parse surface at source
    instead of asking every
    downstream predicate to out-guess it; the shape predicates in `extract_json_object` stay as a
    second line of defence, since a *model* can still wrap its artifact in prose.

    Narrowing is skipped when there is nothing to narrow to, which keeps two callers working:
    an entry point invoked with a bare `str` (returned untouched), and a task of raw content blocks
    with no `From <node>:` header (returned joined).

    Blocks carrying no text (images, tool results, interrupt responses) contribute nothing. A task
    made only of those yields "", which makes the caller's parser raise its "no artifact found"
    error — the loud failure is deliberate, since guessing an artifact would be worse.
    """
    if isinstance(task, str):
        return task
    if isinstance(task, list):
        texts = [
            str(block["text"]) for block in task if isinstance(block, dict) and "text" in block
        ]
        first_section = next(
            (i for i, text in enumerate(texts) if NODE_SECTION_RE.match(text)), None
        )
        if first_section is not None:
            texts = texts[first_section:]
        return "\n".join(texts)
    return str(task)


def extract_json_object(
    text: str, recognises: Callable[[dict[str, Any]], bool] | None = None
) -> dict[str, Any] | None:
    """Return the first JSON object embedded in `text` that `recognises` accepts, else None.

    Every node recovers its artifact from text that also carries prose: the SDK prepends
    `Original Task: <the stakeholder's prompt>` to every downstream node's input. A greedy `{.*}`
    regex therefore spans from the first brace anywhere in that prompt to the last brace in the
    artifact, and a prompt that quotes a payload or uses a {placeholder} breaks the parse — realistic
    input for a pipeline whose premise is natural language in. Asking the JSON decoder itself, at
    each `{` offset, is immune to braces that are not JSON.

    Decoding alone is not enough, though: a stakeholder who writes *the endpoint should return
    {"reach": 123}* has put a perfectly valid object ahead of the artifact. So the caller passes a
    predicate naming the keys of the schema it wants, and document order stops deciding which object
    is the artifact. Without a predicate the first decodable object wins, which is all a caller that
    knows its input is a single clean payload needs.

    Returns the parsed object rather than its source text: this function has already decoded the
    candidate to offer it to the predicate, and a caller re-parsing a substring could only disagree.
    """
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            candidate, _ = decoder.raw_decode(text, index)
        except json.JSONDecodeError:
            continue
        # raw_decode starting at a "{" can only have produced an object.
        obj = cast(dict[str, Any], candidate)
        if recognises is None or recognises(obj):
            return obj
    return None


class FunctionNode(MultiAgentBase):
    """Execute a deterministic Python function as a graph node.

    `func` receives text, not a raw task: `task_text` normalises every incoming shape here, once,
    so the node bodies do no conversion of their own.
    """

    def __init__(self, func: Callable[[str, dict[str, Any]], Any], name: str) -> None:
        super().__init__()
        self.func = func
        self.name = name

    async def invoke_async(
        self, task: Any, invocation_state: dict[str, Any] | None = None, **kwargs: Any
    ) -> MultiAgentResult:
        payload = self.func(task_text(task), invocation_state or {})
        return node_result(self.name, payload)
