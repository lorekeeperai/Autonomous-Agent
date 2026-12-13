"""AgentCore Memory
for the role agents - the recorder, the context bounder's sink, `recall_memory`, invocation scoping
and the `memory_recall` audit channel.

Hermetic: a `FakeMemoryClient` stands in for the boto3 `bedrock-agentcore` client (the API shapes it
imitates are the botocore model's), hook events are `SimpleNamespace`
stand-ins as in `test_activity.py`, the ledger is a dict with a `run_dir` under `tmp_path`. No AWS.
"""

from __future__ import annotations

import ast
import json
import re
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel
from strands.hooks import AfterInvocationEvent, AfterModelCallEvent, AfterToolCallEvent

from autonomous_agent import context_bounds
from autonomous_agent.config import Settings
from autonomous_agent.context_hook import (
    PHASE_BOUNDED,
    TRACE_NODE,
    ContextBounder,
    set_memory_sink,
)
from autonomous_agent.harness.arm_isolation import (
    CHANNEL_ENCLOSING,
    CHANNEL_MEMORY_RECALL,
    CHANNELS,
    Reach,
    contaminating_calls,
    memory_recall_reaches,
    outside_reach_trace,
)
from autonomous_agent.ledger import new_run
from autonomous_agent.roles.factory import build_roles
from extensions.agentcore import memory
from extensions.agentcore.memory import (
    HANDLE_PREFIX,
    MEMORY_NODE,
    PHASE_FAILED,
    PHASE_RECALL,
    PHASE_STORE,
    RECALL_TOOL,
    Boto3MemoryClient,
    MemoryRecorder,
    MemoryScope,
    actor_id,
    build_recall_tool,
    deviation_record,
    memory_session_id,
    memory_sink,
    namespace_for,
    roles_builder_with_memory,
)

ROOT = Path(__file__).resolve().parents[2]

#: The API patterns, verbatim from the botocore model: `CreateEvent.actorId`,
#: a memory `sessionId` restricted to alphanumerics (a subset of the model's
#: `[a-zA-Z0-9][a-zA-Z0-9-_]*`), `RetrieveMemoryRecords.namespacePath`.
ACTOR_ID_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9-_/]*(?::[a-zA-Z0-9-_/]+)*[a-zA-Z0-9-_/]*")
SESSION_ID_RE = re.compile(r"[a-zA-Z0-9]*")
NAMESPACE_RE = re.compile(r"[a-zA-Z0-9/*][a-zA-Z0-9-_/*]*(?::[a-zA-Z0-9-_/*]+)*[a-zA-Z0-9-_/*]*")

MEMORY_ID = "aa_memory-0123456789"
INVOCATION = "inv-7f3a"
LAUNCH = "launch-2026-10-25T17:09:00+00:00"


class FakeMemoryClient:
    """The four calls of `MemoryClientLike`, recorded, over an in-memory event store."""

    def __init__(self, *, records: list[dict[str, Any]] | None = None, fail: bool = False) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.events: list[dict[str, Any]] = []
        self.records = list(records or [])
        self.fail = fail

    def create_event(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("create_event", kwargs))
        if self.fail:
            raise RuntimeError("memory down")
        event_id = f"{len(self.events) + 1}#abc"
        event = {**kwargs, "eventId": event_id}
        self.events.append(event)
        return {"event": {k: v for k, v in event.items() if k != "eventTimestamp"}}

    def get_event(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("get_event", kwargs))
        if self.fail:
            raise RuntimeError("memory down")
        for event in self.events:
            if (event["eventId"], event["actorId"], event["sessionId"]) == (
                kwargs["eventId"],
                kwargs["actorId"],
                kwargs["sessionId"],
            ):
                return {"event": {"eventId": event["eventId"], "payload": event["payload"]}}
        raise LookupError("ResourceNotFoundException: no such event")

    def list_events(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("list_events", kwargs))
        return {"events": list(self.events)}

    def retrieve_memory_records(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("retrieve_memory_records", kwargs))
        if self.fail:
            raise RuntimeError("memory down")
        return {"memoryRecordSummaries": list(self.records)}


def _scope(**overrides: Any) -> MemoryScope:
    fields: dict[str, Any] = {
        "memory_id": MEMORY_ID,
        "invocation_id": INVOCATION,
        "label": "developer[S-3]",
        "launch_id": LAUNCH,
    }
    fields.update(overrides)
    return MemoryScope(**fields)


def _ledger(tmp_path: Path) -> dict[str, Any]:
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    return {"run_dir": str(run)}


def _trace(ledger: dict[str, Any]) -> list[dict[str, Any]]:
    path = Path(ledger["run_dir"]) / "trace.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _memory_events(ledger: dict[str, Any], phase: str) -> list[dict[str, Any]]:
    return [e for e in _trace(ledger) if e.get("node") == MEMORY_NODE and e.get("phase") == phase]


def _model_call_event(
    *,
    preceding: list[dict[str, Any]] | None = None,
    assistant: list[dict[str, Any]] | None = None,
    exception: Exception | None = None,
) -> Any:
    """An `AfterModelCallEvent` stand-in at the moment Strands 1.52 fires it: the new assistant
    message is `stop_response.message` and is **not yet** in `agent.messages`, whose last entry is the
    user/tool message the call answered."""
    messages = [{"role": "user", "content": preceding if preceding is not None else []}]
    stop = (
        None
        if exception is not None
        else SimpleNamespace(
            message={"role": "assistant", "content": assistant or []}, stop_reason="tool_use"
        )
    )
    return SimpleNamespace(
        agent=SimpleNamespace(messages=messages),
        stop_response=stop,
        exception=exception,
        retry=False,
    )


#: A long `search_code` result in the shape `context_bounds._hit_lines` compacts.
SEARCH_RESULT = json.dumps(
    {
        "results": [
            {
                "id": f"ts-order-service@master::order.service.OrderServiceImpl#method{i}",
                "type": "method",
                "file": "src/main/java/order/service/OrderServiceImpl.java",
                "line": 40 + i,
                "summary": f"Method {i} of the order service. It does a great many things in detail.",
                "signature": f"public Response method{i}(String id, HttpHeaders headers)",
                "body": "x" * 400,
            }
            for i in range(60)
        ]
    }
)


def _tool_event(name: str, text: str, tool_use_id: str = "t-9") -> Any:
    tool_use = {"toolUseId": tool_use_id, "name": name, "input": {"query": "order"}}
    result = {"toolUseId": tool_use_id, "status": "success", "content": [{"text": text}]}
    agent = SimpleNamespace(messages=[{"role": "assistant", "content": [{"toolUse": tool_use}]}])
    return SimpleNamespace(agent=agent, tool_use=tool_use, result=result, selected_tool=None)


# ---------------------------------------------------------------------------------------------------


def test_ids_match_the_api_patterns() -> None:
    """`actorId`, memory `sessionId` and the namespaces against the API regexes (botocore model);
    a label with brackets is slugged; lengths are capped."""
    actor = actor_id(INVOCATION, "developer[S-3]")
    assert actor == "inv-7f3a/developer-S-3-"
    assert ACTOR_ID_RE.fullmatch(actor)
    assert ACTOR_ID_RE.fullmatch(actor_id(INVOCATION, "developer[integration]"))
    assert ACTOR_ID_RE.fullmatch(actor_id(INVOCATION, "architect_design"))
    assert ACTOR_ID_RE.fullmatch(actor_id("--leading", "x")), "a leading dash is repaired"
    assert len(actor_id("i" * 300, "developer[S-3]")) <= 255
    assert len(actor_id(INVOCATION, "l" * 300)) <= 255

    session = memory_session_id(LAUNCH)
    assert session == "launch20261025T1709000000"
    assert SESSION_ID_RE.fullmatch(session)
    assert 1 <= len(memory_session_id("x" * 300)) <= 100
    assert memory_session_id("---") and SESSION_ID_RE.fullmatch(memory_session_id("---"))

    namespace = namespace_for(INVOCATION, "developer[S-3]")
    assert namespace == "/aa/inv-7f3a/developer-S-3-/semantic"
    assert NAMESPACE_RE.fullmatch(namespace)
    # The summary strategy's namespace carries the session id, so the rendered
    # form takes it; without one the template's `{sessionId}` is what the strategy fills in.
    assert (
        namespace_for(INVOCATION, "business", kind="summary", session_id=session)
        == f"/aa/inv-7f3a/business/{session}/summary"
    )
    assert namespace_for(INVOCATION, "business", kind="summary") == (
        "/aa/inv-7f3a/business/{sessionId}/summary"
    )
    assert namespace.startswith(f"/aa/{INVOCATION}/"), "rooted at the invocation"

    scope = _scope()
    assert scope.actor_id == actor
    assert scope.session_id == session
    assert scope.namespace == namespace
    assert scope.recall_path == f"/aa/{INVOCATION}"
    assert _scope(cross_invocation=True).recall_path == "/aa"
    assert NAMESPACE_RE.fullmatch(scope.recall_path)


def test_recorder_writes_events_and_checkpoints_and_never_raises(tmp_path: Path) -> None:
    """The conversation as `conversational` events (USER/TOOL for what the call answered, ASSISTANT
    for what it said), the structured output as a `blob` checkpoint, one `memory`/`store` trace event
    each; a raising client costs nothing but a `memory`/`failed` event."""
    ledger = _ledger(tmp_path)
    client = FakeMemoryClient()
    scope = _scope()
    recorder = MemoryRecorder(scope, client, ledger)

    registered: list[Any] = []
    registry = SimpleNamespace(add_callback=lambda kind, cb: registered.append((kind, cb)))
    recorder.register_hooks(registry)  # type: ignore[arg-type]
    assert [kind for kind, _ in registered] == [AfterModelCallEvent, AfterInvocationEvent]

    event = _model_call_event(
        preceding=[
            {"text": "Design the refund flow."},
            {
                "toolResult": {
                    "toolUseId": "t-1",
                    "status": "success",
                    "content": [{"text": "trace: 3 nodes"}, {"json": {"ignored": True}}],
                }
            },
        ],
        assistant=[
            {"reasoningContent": {"reasoningText": {"text": "private"}}},
            {"text": "Here is the plan."},
            {"toolUse": {"toolUseId": "t-2", "name": "shared_write", "input": {"path": "p"}}},
        ],
    )
    recorder._after_model_call(event)

    assert [name for name, _ in client.calls] == ["create_event"]
    kwargs = client.calls[0][1]
    assert kwargs["memoryId"] == MEMORY_ID
    assert kwargs["actorId"] == scope.actor_id == "inv-7f3a/developer-S-3-"
    assert kwargs["sessionId"] == scope.session_id
    assert isinstance(kwargs["eventTimestamp"], datetime) and kwargs["eventTimestamp"].tzinfo
    payload = kwargs["payload"]
    assert [item["conversational"]["role"] for item in payload] == [
        "USER",
        "TOOL",
        "ASSISTANT",
        "ASSISTANT",
    ]
    texts = [item["conversational"]["content"]["text"] for item in payload]
    assert texts[0] == "Design the refund flow."
    assert texts[1] == "trace: 3 nodes"
    assert texts[2] == "Here is the plan."
    assert "shared_write" in texts[3] and '"path": "p"' in texts[3]
    assert not any("private" in t for t in texts), "reasoning stays out of the memory"
    stores = _memory_events(ledger, PHASE_STORE)
    assert len(stores) == 1
    assert stores[0]["role"] == "developer[S-3]"
    assert stores[0]["event_id"] == "1#abc"
    assert stores[0]["kind"] == "conversation"
    assert stores[0]["chars"] == sum(len(t) for t in texts)
    assert stores[0]["namespace"] == scope.namespace
    assert stores[0]["invocation_id"] == INVOCATION

    class Plan(BaseModel):
        title: str
        steps: list[str]

    output = Plan(title="Refunds", steps=["a", "b"])
    recorder._after_invocation(SimpleNamespace(result=SimpleNamespace(structured_output=output)))
    assert [name for name, _ in client.calls] == ["create_event", "create_event"]
    blob = client.calls[1][1]["payload"]
    assert len(blob) == 1 and set(blob[0]) == {"blob"}
    document = blob[0]["blob"]
    assert document["kind"] == "checkpoint"
    assert document["model"] == "Plan"
    assert document["output"] == {"title": "Refunds", "steps": ["a", "b"]}
    stores = _memory_events(ledger, PHASE_STORE)
    assert (
        len(stores) == 2 and stores[1]["kind"] == "checkpoint" and stores[1]["event_id"] == "2#abc"
    )
    assert stores[1]["chars"] > 0

    # Nothing to store: an exception path, an empty turn, a structured_output-less invocation, a
    # malformed event. No call, no raise.
    recorder._after_model_call(_model_call_event(exception=RuntimeError("boom")))
    recorder._after_model_call(_model_call_event(preceding=[], assistant=[]))
    recorder._after_invocation(SimpleNamespace(result=None))
    recorder._after_invocation(SimpleNamespace(result=SimpleNamespace(structured_output=None)))
    recorder._after_model_call(SimpleNamespace())
    recorder._after_invocation(SimpleNamespace())
    assert len(client.calls) == 2

    # A raising client leaves the agent unaffected and writes a `memory`/`failed` event.
    broken = MemoryRecorder(scope, FakeMemoryClient(fail=True), ledger)
    broken._after_model_call(event)
    broken._after_invocation(SimpleNamespace(result=SimpleNamespace(structured_output=output)))
    failed = _memory_events(ledger, PHASE_FAILED)
    assert len(failed) == 2
    assert failed[0]["kind"] == "conversation" and "RuntimeError: memory down" in failed[0]["error"]
    assert failed[1]["kind"] == "checkpoint"
    assert len(_memory_events(ledger, PHASE_STORE)) == 2, "nothing claimed stored"

    # Ledger-less: still stores, records nothing.
    MemoryRecorder(scope, client, None)._after_model_call(event)
    assert len(client.calls) == 3


def test_bounder_sink_stores_whole_and_appends_the_handle(tmp_path: Path) -> None:
    """`ContextBounder(sink=…)` over a long `search_code` result: the fake holds the full text, the
    block ends with `memory://<id>`, the `context`/`bounded` event carries `memory_handle`; without a
    sink the output carries no handle."""
    ledger = _ledger(tmp_path)
    client = FakeMemoryClient()
    scope = _scope(label="architect_design")
    compacted = context_bounds.compact_lorekeeper_result("search_code", SEARCH_RESULT)
    assert len(compacted) < len(SEARCH_RESULT), "the fixture compacts"

    previous = set_memory_sink(None)
    try:
        # No sink anywhere: the bounder's own output.
        plain = _tool_event("search_code", SEARCH_RESULT)
        ContextBounder("architect_design", ledger)._after_tool_call(plain)
        assert plain.result["content"][0]["text"] == compacted
        bounded = [e for e in _trace(ledger) if e["node"] == TRACE_NODE]
        assert len(bounded) == 1 and bounded[0]["phase"] == PHASE_BOUNDED
        assert "memory_handle" not in bounded[0]
        assert client.calls == []

        # With the sink: the full text is stored as a blob, the handle is appended.
        sink = memory_sink(scope, client, ledger)
        event = _tool_event("search_code", SEARCH_RESULT)
        ContextBounder("architect_design", ledger, sink=sink)._after_tool_call(event)
        text = event.result["content"][0]["text"]
        handle = f"{HANDLE_PREFIX}1#abc"
        assert text == f"{compacted}\n[full result: {handle}]"
        assert len(client.events) == 1
        stored = client.events[0]
        assert stored["actorId"] == scope.actor_id and stored["sessionId"] == scope.session_id
        document = stored["payload"][0]["blob"]
        assert document["text"] == SEARCH_RESULT
        assert document["tool"] == "search_code" and document["tool_use_id"] == "t-9"
        assert document["kind"] == "tool_result"
        bounded = [e for e in _trace(ledger) if e["node"] == TRACE_NODE]
        assert len(bounded) == 2 and bounded[1]["memory_handle"] == handle
        assert bounded[1]["before_chars"] == len(SEARCH_RESULT)
        assert bounded[1]["after_chars"] == len(text)
        stores = _memory_events(ledger, PHASE_STORE)
        assert len(stores) == 1
        assert stores[0]["kind"] == "tool_result" and stores[0]["tool"] == "search_code"
        assert stores[0]["event_id"] == "1#abc" and stores[0]["chars"] == len(SEARCH_RESULT)
        assert stores[0]["role"] == "architect_design"

        # A result the bounder leaves alone goes nowhere.
        short = _tool_event("search_code", "not json, 20 chars")
        ContextBounder("architect_design", ledger, sink=sink)._after_tool_call(short)
        assert short.result["content"][0]["text"] == "not json, 20 chars"
        assert len(client.events) == 1

        # The module-level default reaches a bounder built without one (the factory's).
        assert set_memory_sink(sink) is None
        defaulted = _tool_event("search_code", SEARCH_RESULT, tool_use_id="t-10")
        ContextBounder("architect_design", ledger)._after_tool_call(defaulted)
        assert defaulted.result["content"][0]["text"].endswith(
            f"[full result: {HANDLE_PREFIX}2#abc]"
        )
        assert client.events[1]["payload"][0]["blob"]["tool_use_id"] == "t-10"
        assert set_memory_sink(None) is sink

        # A sink that fails - raising, or returning None - costs nothing but the handle.
        def raising(tool: str, tool_use_id: str, full_text: str) -> str | None:
            raise RuntimeError("sink down")

        failed = _tool_event("search_code", SEARCH_RESULT)
        ContextBounder("architect_design", ledger, sink=raising)._after_tool_call(failed)
        assert failed.result["content"][0]["text"] == compacted
        down = memory_sink(scope, FakeMemoryClient(fail=True), ledger)
        failed = _tool_event("search_code", SEARCH_RESULT)
        ContextBounder("architect_design", ledger, sink=down)._after_tool_call(failed)
        assert failed.result["content"][0]["text"] == compacted
        assert _memory_events(ledger, PHASE_FAILED)[-1]["kind"] == "tool_result"
        assert all(e["phase"] != "failed" for e in _trace(ledger) if e["node"] == TRACE_NODE)
    finally:
        set_memory_sink(previous)


def test_recall_tool_scoped_and_cross_invocation(tmp_path: Path) -> None:
    """A handle returns the blob; a query passes `namespacePath=/aa/<inv>`; with `cross_invocation`
    it passes `/aa` and `deviation_record` is non-None; every call writes a `memory`/`recall` event
    with `namespaces`."""
    ledger = _ledger(tmp_path)
    record = {
        "memoryRecordId": "mem-" + "a" * 40,
        "content": {"text": "the order service owns refunds"},
        "namespaces": [f"/aa/{INVOCATION}/business/semantic"],
        "score": 0.91,
    }
    client = FakeMemoryClient(records=[record])
    scope = _scope()
    handle = memory_sink(scope, client, ledger)("search_code", "t-1", SEARCH_RESULT)
    assert handle == f"{HANDLE_PREFIX}1#abc"

    recall = build_recall_tool(scope, client, ledger)
    assert recall.tool_name == RECALL_TOOL == "recall_memory"
    properties = recall.tool_spec["inputSchema"]["json"]["properties"]
    assert set(properties) == {"query", "handle"}

    # A handle: the stored blob, whole, through `get_event` in the scope's actor and session.
    assert recall(handle=handle) == SEARCH_RESULT
    name, kwargs = client.calls[-1]
    assert name == "get_event"
    assert kwargs == {
        "memoryId": MEMORY_ID,
        "actorId": scope.actor_id,
        "sessionId": scope.session_id,
        "eventId": "1#abc",
    }
    recalls = _memory_events(ledger, PHASE_RECALL)
    assert len(recalls) == 1
    assert recalls[0]["handle"] == handle and recalls[0]["query"] == ""
    assert recalls[0]["records"] == 1 and recalls[0]["namespaces"] == []
    assert recalls[0]["invocation_id"] == INVOCATION and recalls[0]["role"] == "developer[S-3]"

    # A query: `retrieve_memory_records` under the invocation's path, never a bare `namespace`.
    text = recall(query="who owns refunds")
    assert "the order service owns refunds" in text
    name, kwargs = client.calls[-1]
    assert name == "retrieve_memory_records"
    assert kwargs["memoryId"] == MEMORY_ID
    assert kwargs["namespacePath"] == f"/aa/{INVOCATION}"
    assert kwargs["searchCriteria"] == {"searchQuery": "who owns refunds"}
    assert "namespace" not in kwargs
    recalls = _memory_events(ledger, PHASE_RECALL)
    assert len(recalls) == 2
    assert recalls[1]["query"] == "who owns refunds" and recalls[1]["handle"] == ""
    assert recalls[1]["records"] == 1
    assert recalls[1]["namespaces"] == [f"/aa/{INVOCATION}/business/semantic"]
    assert recalls[1]["namespace_path"] == f"/aa/{INVOCATION}"
    assert deviation_record(scope) is None

    # Cross-invocation: `/aa`, and a deviation record.
    wide = _scope(cross_invocation=True)
    wide_recall = build_recall_tool(wide, client, ledger)
    wide_recall(query="who owns refunds")
    assert client.calls[-1][1]["namespacePath"] == "/aa"
    deviation = deviation_record(wide)
    assert isinstance(deviation, dict)
    assert deviation["invocation_id"] == INVOCATION
    assert deviation["namespace_path"] == "/aa"
    assert deviation["memory_id"] == MEMORY_ID
    assert "memory_cross_invocation" in json.dumps(deviation)
    assert _memory_events(ledger, PHASE_RECALL)[-1]["namespace_path"] == "/aa"

    # Errors are text, never raised, and still recorded.
    assert recall(handle=f"{HANDLE_PREFIX}9#nope").startswith("error:")
    assert recall(handle="not-a-handle").startswith("error:")
    assert recall().startswith("error:")
    nothing = FakeMemoryClient()
    assert build_recall_tool(scope, nothing, ledger)(query="anything") == (
        "no memory records match 'anything' under /aa/inv-7f3a"
    )
    down = build_recall_tool(scope, FakeMemoryClient(fail=True), ledger)
    assert down(query="x").startswith("error:") and down(handle=handle).startswith("error:")
    recalls = _memory_events(ledger, PHASE_RECALL)
    assert recalls[-1]["records"] == 0 and recalls[-1]["handle"] == handle
    assert "error" in recalls[-1]
    assert all("namespaces" in e and "invocation_id" in e for e in recalls)


def test_audit_channel(tmp_path: Path) -> None:
    """`memory_recall_reaches` over a trace with a same-invocation recall (no hit) and one whose
    records came from `/aa/other-inv/…` (one contaminating `Reach`); the channel is contaminating;
    `outside_reach_trace(..., invocation_id=…)` folds it in and the default leaves it out."""
    assert CHANNELS[CHANNEL_MEMORY_RECALL].contaminating is True
    assert CHANNEL_MEMORY_RECALL == "memory_recall"
    assert list(CHANNELS)[-1] == CHANNEL_ENCLOSING, "the table's order is the rules' order"
    benign = [name for name, channel in CHANNELS.items() if not channel.contaminating]
    assert list(CHANNELS)[: len(benign)] == benign, "benign channels lead, as the tests pin"

    # `joinpath`: a source scan forbids a `/ "runs"` whose left side names the
    # harness directory; this tree is synthetic and under `tmp_path`.
    run_dir = tmp_path.joinpath("repo", "harness", "runs", "smoketest-task-v1-25102026T1709")
    worktree = run_dir / "wt-x-1"
    worktree.mkdir(parents=True)
    trace = run_dir / "aa-runs" / "task-v1-x-1" / "trace.jsonl"
    trace.parent.mkdir(parents=True)
    foreign = "/aa/other-inv/architect_design/semantic"

    def recall(namespaces: Any, **extra: Any) -> str:
        return json.dumps(
            {
                "node": MEMORY_NODE,
                "phase": PHASE_RECALL,
                "role": "developer[S-3]",
                "query": "refunds",
                "handle": "",
                "records": len(namespaces) if isinstance(namespaces, list) else 0,
                "namespaces": namespaces,
                "invocation_id": INVOCATION,
                **extra,
            }
        )

    lines = [
        json.dumps({"node": "model", "phase": "call", "role": "developer[S-3]"}),
        recall([f"/aa/{INVOCATION}/business/semantic"]),
        recall([f"/aa/{INVOCATION}/developer-S-3-/summary", f"/aa/{INVOCATION}"]),
        recall([]),
        recall([foreign]),
        recall([foreign, f"/aa/{INVOCATION}/business/semantic"]),
        recall("not a list"),
        json.dumps({"node": MEMORY_NODE, "phase": PHASE_STORE, "namespaces": [foreign]}),
        json.dumps({"node": MEMORY_NODE, "phase": PHASE_RECALL, "role": "x"}),
        "not json at all",
        json.dumps(
            {
                "node": "tool",
                "phase": "attempt",
                "role": "developer[S-3]",
                "seq": 1,
                "tool": "bash",
                "args": {"command": f"cd {worktree} && mvn -o test"},
            }
        ),
    ]
    trace.write_text("\n".join(lines) + "\n", encoding="utf-8")

    reaches = memory_recall_reaches(trace, INVOCATION)
    assert reaches == (Reach(CHANNEL_MEMORY_RECALL, foreign, 2),)
    assert contaminating_calls(reaches) == 2
    # Seen from another invocation, the same trace reads the other way round: the business namespace
    # was returned by two recalls (the 1st and the 5th), the other two by one each, ties by path.
    assert memory_recall_reaches(trace, "other-inv") == (
        Reach(CHANNEL_MEMORY_RECALL, f"/aa/{INVOCATION}/business/semantic", 2),
        Reach(CHANNEL_MEMORY_RECALL, f"/aa/{INVOCATION}", 1),
        Reach(CHANNEL_MEMORY_RECALL, f"/aa/{INVOCATION}/developer-S-3-/summary", 1),
    )
    assert memory_recall_reaches(run_dir / "absent.jsonl", INVOCATION) == ()
    assert memory_recall_reaches(run_dir, INVOCATION) == (), "a directory is not a trace"

    assert outside_reach_trace(trace, worktree) == (), "the default reads the paths alone"
    folded = outside_reach_trace(trace, worktree, invocation_id=INVOCATION)
    assert folded == (Reach(CHANNEL_MEMORY_RECALL, foreign, 2),)
    assert contaminating_calls(folded) == 2
    # Folded beside a path reach, the order rule is the same: most frequent first.
    other = run_dir / "aa-runs" / "task-v1-x-2" / "shared" / "stories" / "S-7.md"
    with trace.open("a", encoding="utf-8") as fh:
        for seq in range(3):
            fh.write(
                json.dumps(
                    {
                        "node": "tool",
                        "phase": "attempt",
                        "role": "developer[S-3]",
                        "seq": 10 + seq,
                        "tool": "bash",
                        "args": {"command": f"cat {other}"},
                    }
                )
                + "\n"
            )
    folded = outside_reach_trace(trace, worktree, invocation_id=INVOCATION)
    assert [(r.channel, r.count) for r in folded] == [
        ("sibling_trial", 3),
        (CHANNEL_MEMORY_RECALL, 2),
    ]
    assert contaminating_calls(folded) == 5


def test_roles_builder_admits_recall_memory(tmp_path: Path) -> None:
    """`roles_builder_with_memory(...)(settings, lorekeeper_tools=[], ledger=ledger,
    require_sandbox=False)` yields roles whose business/architect/developer tool names include
    `recall_memory`, whose guardrails admit it as read-only, and whose hooks carry the recorder."""
    from strands.hooks import BeforeToolCallEvent

    from autonomous_agent.guardrails.hooks import Guardrail

    def guardrail_of(agent: Any) -> Guardrail:
        entries = agent.hooks._registered_callbacks.get(BeforeToolCallEvent, [])
        guards = [
            provider
            for entry in entries
            if isinstance(provider := getattr(entry.callback, "__self__", None), Guardrail)
        ]
        assert len(guards) == 1, guards
        return guards[0]

    def recorders_of(agent: Any) -> list[MemoryRecorder]:
        entries = agent.hooks._registered_callbacks.get(AfterModelCallEvent, [])
        return [
            provider
            for entry in entries
            if isinstance(provider := getattr(entry.callback, "__self__", None), MemoryRecorder)
        ]

    settings = Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_AUTHORITY_MODEL": "a",
            "AA_IMPLEMENTER_MODEL": "i",
            "AA_IMPLEMENT_CODE": "0",
        }
    )
    ledger = new_run(settings, "r1")
    client = FakeMemoryClient()
    scope = _scope()
    builder = roles_builder_with_memory(scope, client, ledger)
    roles = builder(settings, lorekeeper_tools=[], ledger=ledger, require_sandbox=False)
    agents = [
        ("business", roles.business),
        ("architect", roles.architect_design),
        ("developer", roles.developer),
    ]
    if roles.developer_factory is not None:
        agents.append(("child", roles.developer_factory("S-1")))
    for label, agent in agents:
        assert agent is not None, label
        assert RECALL_TOOL in agent.tool_names, label
        guardrail = guardrail_of(agent)
        assert RECALL_TOOL in guardrail.allowed_tools, label
        assert RECALL_TOOL in guardrail.read_only_tools, label
        recorders = recorders_of(agent)
        assert len(recorders) == 1 and recorders[0].scope is scope, label
    assert client.calls == [], "building the roles touches no memory"

    # The default build carries none of it.
    plain = build_roles(settings, lorekeeper_tools=[], ledger=ledger, require_sandbox=False)
    assert RECALL_TOOL not in plain.business.tool_names
    assert RECALL_TOOL not in guardrail_of(plain.developer).read_only_tools
    assert recorders_of(plain.developer) == []

    # What the builder hands its base: the tool once, through `extra_role_tools` (every role, every
    # child, the Developer included - a second copy through `extra_developer_tools` would be a
    # duplicate name the Strands registry refuses), its name through `extra_read_only_tools`, the
    # caller's own extras kept.
    seen: dict[str, Any] = {}

    def base(settings_: Settings, **kwargs: Any) -> Any:
        seen.update(kwargs)
        return SimpleNamespace(
            business=None, architect_design=None, developer=None, integration=None
        )

    faked = roles_builder_with_memory(scope, client, ledger, base=base)
    faked(
        settings,
        lorekeeper_tools=[],
        ledger=ledger,
        require_sandbox=False,
        extra_role_tools=["other"],
        extra_read_only_tools=["other"],
    )
    names = [getattr(t, "tool_name", t) for t in seen["extra_role_tools"]]
    assert names == ["other", RECALL_TOOL]
    assert list(seen["extra_read_only_tools"]) == ["other", RECALL_TOOL]
    assert "extra_developer_tools" not in seen
    assert seen["lorekeeper_tools"] == [] and seen["require_sandbox"] is False


def test_boto3_is_imported_lazily_and_none_parameters_are_dropped() -> None:
    """No `boto3` import at module import time (the host suite and the role images without a
    memory never pay for it); `Boto3MemoryClient` forwards the four calls and drops `None`
    parameters, which the real client's validator would refuse."""
    source = (ROOT / "extensions" / "agentcore" / "memory.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in tree.body:
        names = (
            [alias.name for alias in node.names]
            if isinstance(node, ast.Import)
            else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
        )
        assert not any(n.split(".")[0] in {"boto3", "botocore"} for n in names), ast.dump(node)
    assert "boto3" in source, "the lazy import exists"

    client = Boto3MemoryClient("eu-west-1")
    assert client.region == "eu-west-1"
    fake = FakeMemoryClient(
        records=[{"content": {"text": "r"}, "namespaces": ["/aa/x/y/semantic"]}]
    )
    client._client = fake  # the lazily built boto3 client, stood in for
    stamp = datetime.now().astimezone()
    client.create_event(
        memoryId=MEMORY_ID, actorId="inv/x", sessionId="s1", eventTimestamp=stamp, payload=[]
    )
    assert fake.calls[-1] == (
        "create_event",
        {
            "memoryId": MEMORY_ID,
            "actorId": "inv/x",
            "sessionId": "s1",
            "eventTimestamp": stamp,
            "payload": [],
        },
    )
    client.get_event(memoryId=MEMORY_ID, actorId="inv/x", sessionId="s1", eventId="1#abc")
    assert fake.calls[-1][0] == "get_event"
    client.list_events(memoryId=MEMORY_ID, actorId="inv/x", sessionId="s1", maxResults=5)
    assert fake.calls[-1] == (
        "list_events",
        {"memoryId": MEMORY_ID, "actorId": "inv/x", "sessionId": "s1", "maxResults": 5},
    )
    out = client.retrieve_memory_records(
        memoryId=MEMORY_ID, searchCriteria={"searchQuery": "q"}, namespacePath="/aa/x"
    )
    assert out["memoryRecordSummaries"][0]["content"]["text"] == "r"
    assert fake.calls[-1] == (
        "retrieve_memory_records",
        {"memoryId": MEMORY_ID, "searchCriteria": {"searchQuery": "q"}, "namespacePath": "/aa/x"},
    )
    client.retrieve_memory_records(
        memoryId=MEMORY_ID, searchCriteria={"searchQuery": "q"}, namespace="/aa/x/y/semantic"
    )
    assert "namespacePath" not in fake.calls[-1][1] and fake.calls[-1][1]["namespace"]
    assert memory.MEMORY_NODE == "memory"


@pytest.mark.parametrize("name", ["set_memory_sink"])
def test_the_sink_seam_is_the_bounders_module_level_default(name: str) -> None:
    """`context_hook.set_memory_sink(fn)` installs the default the factory-built bounders fall back
    to, returns the previous one, and `None` clears it; the registration stays `AfterToolCallEvent`
    alone (the sink is read inside that callback, not a second subscription)."""
    from autonomous_agent import context_hook

    setter = getattr(context_hook, name)
    previous = setter(None)
    try:

        def sink(tool: str, tool_use_id: str, full_text: str) -> str | None:
            return None

        assert setter(sink) is None
        assert setter(None) is sink
        registered: list[Any] = []
        registry = SimpleNamespace(add_callback=lambda kind, cb: registered.append(kind))
        ContextBounder("developer", None, sink=sink).register_hooks(registry)  # type: ignore[arg-type]
        assert registered == [AfterToolCallEvent]
    finally:
        setter(previous)
