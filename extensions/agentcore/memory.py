"""AgentCore Memory for the role agents.

**What is recorded.** `MemoryRecorder` is a Strands `HookProvider` beside `RoleActivityRecorder` and
`ContextBounder`: on `AfterModelCallEvent` it writes the turn as one *short-term* event - the user or
tool content the call answered (`USER`/`TOOL`) and the new assistant message (`ASSISTANT`) as
`conversational` payload items - and on `AfterInvocationEvent` the role's structured output as a
`blob` checkpoint. Strands 1.52 fires the model-call event *before* it appends the assistant message
(`event_loop/event_loop.py`), so the message is `stop_response.message` and `agent.messages[-1]` is
what it answered; reasoning blocks stay out. The context bounder's **sink** (`memory_sink`) stores a
tool result the bounder compacted *whole* as a blob event and hands back `memory://<event-id>`, which
the bounder appends to the compacted text - the role keeps the summary in its context and a handle to
the rest. The *long-term* side is the memory resource's own extraction (SEMANTIC + SUMMARIZATION
strategies over `/aa/{actorId}/semantic` and `/aa/{actorId}/{sessionId}/summary`, created by `deploy apply`;
the summary form carries `{sessionId}`).

**Scope.** `actorId` is `<invocation_id>/<role label slug>` and the memory `sessionId` the launch id
stripped to alphanumerics (the botocore model's patterns:
`actorId` `[a-zA-Z0-9][a-zA-Z0-9-_/]*…` ≤ 255, `sessionId` ≤ 100), so every namespace is rooted at
`/aa/<invocation_id>/`. `recall_memory` reads that root through `namespacePath` and nothing else -
arm isolation forbids prior same-task knowledge in a measurement.
`MemoryScope.cross_invocation` widens the path to `/aa`: `deviation_record` is what the server puts in
`run-meta.json` and the ledger, and `autonomous_agent/harness/arm_isolation.py` reads every `memory`/`recall` event
whose `namespaces` leave the invocation as the contaminating channel `memory_recall`.

**The record.** Every store writes `{"node": "memory", "phase": "store", "role", "kind", "event_id",
"chars", "namespace", "invocation_id"}` and every recall `{"node": "memory", "phase": "recall", "role",
"query", "handle", "records", "namespaces", "namespace_path", "invocation_id"}` to the run's
`trace.jsonl` through `activity.log_audit_event` (never raises, 8 KB budget); a failed store is
`memory`/`failed` with `error`. The other trace readers ignore the node
(`recount_events` counts `tool`/`model`, `nodes/terminal.py` reads `exit`/`guidance`).

**Nothing here may raise into the agent.** The hooks and the sink sit on the path of a paid model
call; a memory failure costs at most the memory. The tool returns text starting with `error:`.

**The client.** Every call goes through `MemoryClientLike`; the real one is `Boto3MemoryClient`, a thin
wrapper over `boto3.client("bedrock-agentcore")` built lazily on first use (no `boto3` import at module
import time: the host suite and a role without a memory never pay for it), and a fake drives the tests.
"""

from __future__ import annotations

import functools
import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol

from strands import tool
from strands.hooks import AfterInvocationEvent, AfterModelCallEvent, HookProvider, HookRegistry

from autonomous_agent.activity import log_audit_event
from autonomous_agent.context_hook import MemorySink
from autonomous_agent.ledger import RunLedger
from autonomous_agent.roles.factory import build_roles

#: The `node` of every event this module writes; `autonomous_agent/harness/arm_isolation.py` duplicates the three
#: names on purpose (it imports nothing of the pipeline).
TRACE_NODE = MEMORY_NODE = "memory"
PHASE_STORE = "store"
PHASE_RECALL = "recall"
PHASE_FAILED = "failed"
#: The read-only tool's name, admitted through `build_roles(extra_read_only_tools=)`.
RECALL_TOOL = "recall_memory"
HANDLE_PREFIX = "memory://"
#: Where every invocation's namespaces are rooted: `/aa/<invocation_id>/<role slug>/<kind>`.
NAMESPACE_ROOT = "/aa"
#: The `kind` of a store: the turn, the structured output, a compacted tool result.
KIND_CONVERSATION = "conversation"
KIND_CHECKPOINT = "checkpoint"
KIND_TOOL_RESULT = "tool_result"
#: The deviation's name in `run-meta.json` and the ledger (`deviation_record`).
DEVIATION = "memory_cross_invocation"
#: API limits, read off the botocore model: `actorId` ≤ 255, `sessionId` ≤ 100, a
#: conversational `Content.text` 1-100,000 characters, ≤ 100 payload items per event, a
#: `searchQuery` ≤ 10,000.
ACTOR_ID_MAX = 255
SESSION_ID_MAX = 100
CONTENT_MAX_CHARS = 100_000
PAYLOAD_MAX_ITEMS = 100
QUERY_MAX_CHARS = 10_000
#: The conversational roles the API admits that this module uses (`OTHER` is not).
ROLE_USER = "USER"
ROLE_ASSISTANT = "ASSISTANT"
ROLE_TOOL = "TOOL"

_SLUG_RE = re.compile(r"[^A-Za-z0-9_-]")
_ALNUM_RE = re.compile(r"[^A-Za-z0-9]")


# -- identifiers --------------------------------------------------------------------------------------


def _slug(text: str, fallback: str) -> str:
    """`text` with every character outside `[A-Za-z0-9_-]` replaced by `-`; `fallback` when empty."""
    return _SLUG_RE.sub("-", text or "") or fallback


def _invocation_slug(invocation_id: str) -> str:
    """The invocation's slug, leading on an alphanumeric as the `actorId` pattern demands."""
    return _slug(invocation_id, "inv").lstrip("-_") or "inv"


def actor_id(invocation_id: str, label: str) -> str:
    """`<invocation_id>/<role label slug>`, within the API's pattern and length (≤ 255).

    `developer[S-3]` becomes `developer-S-3-`: the brackets are outside the pattern, the dashes are
    in it, and a slug is only ever compared with itself (`namespace_for` uses the same one).
    """
    return f"{_invocation_slug(invocation_id)}/{_slug(label, 'role')}"[:ACTOR_ID_MAX]


def memory_session_id(launch_id: str) -> str:
    """The launch id stripped to alphanumerics (≤ 100), `session` when nothing is left."""
    return _ALNUM_RE.sub("", launch_id or "")[:SESSION_ID_MAX] or "session"


def invocation_namespace(invocation_id: str) -> str:
    """`/aa/<invocation_id>`: the root `recall_memory` reads under by default."""
    return f"{NAMESPACE_ROOT}/{_invocation_slug(invocation_id)}"


def namespace_for(
    invocation_id: str, label: str, kind: str = "semantic", session_id: str | None = None
) -> str:
    """What the strategy namespace resolves to for this actor: `/aa/<invocation_id>/<slug>/semantic`
    for the semantic strategy, `/aa/<invocation_id>/<slug>/<session_id>/summary` for the summary one -
    a summary namespace must carry `{sessionId}`, so without a session id the
    template's placeholder is left in place. Both sit under `invocation_namespace`, the prefix recall
    reads and the audit checks.
    """
    head = f"{invocation_namespace(invocation_id)}/{_slug(label, 'role')}"
    if kind == "summary":
        return f"{head}/{session_id or '{sessionId}'}/{kind}"
    return f"{head}/{kind}"


def handle_for(event_id: str) -> str:
    """`memory://<event-id>`, what the bounder appends and `recall_memory(handle=)` takes."""
    return f"{HANDLE_PREFIX}{event_id}"


def event_id_of_handle(handle: str) -> str | None:
    """The event id inside a `memory://…` handle, or `None` for anything else. A closing bracket
    copied along from the bounder's `[full result: memory://…]` line is forgiven."""
    text = (handle or "").strip()
    if not text.startswith(HANDLE_PREFIX):
        return None
    return text[len(HANDLE_PREFIX) :].strip().rstrip("]").strip() or None


@dataclass(frozen=True)
class MemoryScope:
    """One agent's place in the memory: the resource, the invocation, the role, the launch."""

    memory_id: str
    invocation_id: str
    label: str
    launch_id: str
    #: Widen `recall_memory` from `/aa/<invocation_id>` to `/aa` - a recorded, audited deviation.
    cross_invocation: bool = False

    @property
    def actor_id(self) -> str:
        return actor_id(self.invocation_id, self.label)

    @property
    def session_id(self) -> str:
        return memory_session_id(self.launch_id)

    @property
    def namespace(self) -> str:
        return namespace_for(self.invocation_id, self.label)

    @property
    def recall_path(self) -> str:
        """The `namespacePath` every query is made under."""
        if self.cross_invocation:
            return NAMESPACE_ROOT
        return invocation_namespace(self.invocation_id)


# -- the client --------------------------------------------------------------------------------------


class MemoryClientLike(Protocol):
    """The four data-plane calls this module makes, in boto3's spelling (`bedrock-agentcore`)."""

    def create_event(
        self,
        *,
        memoryId: str,
        actorId: str,
        sessionId: str,
        eventTimestamp: datetime,
        payload: Sequence[Mapping[str, Any]],
        **kwargs: Any,
    ) -> Mapping[str, Any]: ...

    def get_event(
        self, *, memoryId: str, actorId: str, sessionId: str, eventId: str
    ) -> Mapping[str, Any]: ...

    def list_events(
        self, *, memoryId: str, actorId: str, sessionId: str, **kwargs: Any
    ) -> Mapping[str, Any]: ...

    def retrieve_memory_records(
        self,
        *,
        memoryId: str,
        searchCriteria: Mapping[str, Any],
        namespace: str | None = None,
        namespacePath: str | None = None,
        **kwargs: Any,
    ) -> Mapping[str, Any]: ...


def _present(params: Mapping[str, Any]) -> dict[str, Any]:
    """`params` without the `None`s: boto3's parameter validator refuses a `None` where the model
    wants a string, and `namespace`/`namespacePath` are alternatives."""
    return {key: value for key, value in params.items() if value is not None}


class Boto3MemoryClient:
    """`MemoryClientLike` over `boto3.client("bedrock-agentcore")`, built on first use.

    `region` is the memory resource's region (`AA_AGENTCORE_REGION` on the runtimes); `None` leaves
    the choice to boto3's own resolution. Credentials are the execution role's - never read here.
    """

    def __init__(self, region: str | None = None) -> None:
        self.region = region
        self._client: Any = None

    def _boto(self) -> Any:
        if self._client is None:
            import boto3  # lazy on purpose - see the module docstring; pinned by a test

            kwargs = {"region_name": self.region} if self.region else {}
            self._client = boto3.client("bedrock-agentcore", **kwargs)
        return self._client

    def create_event(
        self,
        *,
        memoryId: str,
        actorId: str,
        sessionId: str,
        eventTimestamp: datetime,
        payload: Sequence[Mapping[str, Any]],
        **kwargs: Any,
    ) -> Mapping[str, Any]:
        params = {
            "memoryId": memoryId,
            "actorId": actorId,
            "sessionId": sessionId,
            "eventTimestamp": eventTimestamp,
            "payload": list(payload),
            **kwargs,
        }
        response: Mapping[str, Any] = self._boto().create_event(**_present(params))
        return response

    def get_event(
        self, *, memoryId: str, actorId: str, sessionId: str, eventId: str
    ) -> Mapping[str, Any]:
        response: Mapping[str, Any] = self._boto().get_event(
            memoryId=memoryId, actorId=actorId, sessionId=sessionId, eventId=eventId
        )
        return response

    def list_events(
        self, *, memoryId: str, actorId: str, sessionId: str, **kwargs: Any
    ) -> Mapping[str, Any]:
        params = {"memoryId": memoryId, "actorId": actorId, "sessionId": sessionId, **kwargs}
        response: Mapping[str, Any] = self._boto().list_events(**_present(params))
        return response

    def retrieve_memory_records(
        self,
        *,
        memoryId: str,
        searchCriteria: Mapping[str, Any],
        namespace: str | None = None,
        namespacePath: str | None = None,
        **kwargs: Any,
    ) -> Mapping[str, Any]:
        params = {
            "memoryId": memoryId,
            "searchCriteria": dict(searchCriteria),
            "namespace": namespace,
            "namespacePath": namespacePath,
            **kwargs,
        }
        response: Mapping[str, Any] = self._boto().retrieve_memory_records(**_present(params))
        return response


# -- the record --------------------------------------------------------------------------------------


def _log(ledger: RunLedger | None, scope: MemoryScope, phase: str, **fields: Any) -> None:
    log_audit_event(
        ledger,
        {
            "node": TRACE_NODE,
            "phase": phase,
            "role": scope.label,
            "invocation_id": scope.invocation_id,
            **fields,
        },
    )


def _error(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def _event_id_of(response: Any) -> str:
    event = response.get("event") if isinstance(response, Mapping) else None
    event_id = event.get("eventId") if isinstance(event, Mapping) else None
    if not isinstance(event_id, str) or not event_id:
        raise ValueError("create_event returned no eventId")
    return event_id


def store_event(
    scope: MemoryScope,
    client: MemoryClientLike,
    ledger: RunLedger | None,
    payload: Sequence[Mapping[str, Any]],
    *,
    kind: str,
    chars: int,
    **fields: Any,
) -> str | None:
    """One `create_event` in the scope's actor and session, recorded as `memory`/`store` with the
    event id; `None` and a `memory`/`failed` event when the client fails. **Never raises.**"""
    try:
        response = client.create_event(
            memoryId=scope.memory_id,
            actorId=scope.actor_id,
            sessionId=scope.session_id,
            eventTimestamp=datetime.now(UTC),
            payload=list(payload),
        )
        event_id = _event_id_of(response)
    except Exception as exc:  # noqa: BLE001 - a memory failure must cost at most the memory
        _log(ledger, scope, PHASE_FAILED, kind=kind, error=_error(exc), **fields)
        return None
    _log(
        ledger,
        scope,
        PHASE_STORE,
        kind=kind,
        event_id=event_id,
        chars=chars,
        namespace=scope.namespace,
        **fields,
    )
    return event_id


# -- the recorder -------------------------------------------------------------------------------------


def _item(role: str, text: Any) -> dict[str, Any] | None:
    """One `conversational` payload item, or `None` for an empty text; capped at the API's maximum."""
    if not isinstance(text, str):
        return None
    text = text.strip()
    if not text:
        return None
    return {"conversational": {"content": {"text": text[:CONTENT_MAX_CHARS]}, "role": role}}


def _tool_result_text(result: Any) -> str:
    content = result.get("content") if isinstance(result, Mapping) else None
    if not isinstance(content, list):
        return ""
    return "\n".join(
        block["text"]
        for block in content
        if isinstance(block, Mapping) and isinstance(block.get("text"), str)
    )


def _user_items(content: Any) -> Iterable[dict[str, Any]]:
    """The text blocks of a user message as `USER`, its tool results as `TOOL`."""
    if not isinstance(content, list):
        return
    for block in content:
        if not isinstance(block, Mapping):
            continue
        if "text" in block:
            item = _item(ROLE_USER, block.get("text"))
        elif "toolResult" in block:
            item = _item(ROLE_TOOL, _tool_result_text(block.get("toolResult")))
        else:
            continue
        if item is not None:
            yield item


def _assistant_items(content: Any) -> Iterable[dict[str, Any]]:
    """The text blocks of the assistant message, and each tool call as one line; reasoning skipped."""
    if not isinstance(content, list):
        return
    for block in content:
        if not isinstance(block, Mapping):
            continue
        if "text" in block:
            item = _item(ROLE_ASSISTANT, block.get("text"))
        elif isinstance(block.get("toolUse"), Mapping):
            use = block["toolUse"]
            try:
                arguments = json.dumps(use.get("input"), sort_keys=True, default=str)
            except Exception:  # noqa: BLE001 - a shape error is still worth a line
                arguments = str(use.get("input"))
            item = _item(ROLE_ASSISTANT, f"tool_use {use.get('name')} {arguments}")
        else:
            continue
        if item is not None:
            yield item


def conversation_payload(event: Any) -> list[dict[str, Any]]:
    """The turn an `AfterModelCallEvent` describes, as `conversational` payload items: what the call
    answered (`agent.messages[-1]` when it is a user message - the SDK appends the assistant message
    after this hook) and what it said (`stop_response.message`). Empty on the exception path and for
    a message without text, so the caller stores nothing; the last 100 items when there are more."""
    message = getattr(getattr(event, "stop_response", None), "message", None)
    if not isinstance(message, Mapping):
        return []
    items: list[dict[str, Any]] = []
    messages = getattr(getattr(event, "agent", None), "messages", None)
    if isinstance(messages, Sequence) and not isinstance(messages, str) and messages:
        preceding = messages[-1]
        if isinstance(preceding, Mapping) and preceding.get("role") == "user":
            items.extend(_user_items(preceding.get("content")))
    items.extend(_assistant_items(message.get("content")))
    return items[-PAYLOAD_MAX_ITEMS:]


def payload_chars(payload: Iterable[Mapping[str, Any]]) -> int:
    """The characters a conversational payload carries - the `chars` of its `store` event."""
    total = 0
    for item in payload:
        conversational = item.get("conversational")
        content = conversational.get("content") if isinstance(conversational, Mapping) else None
        text = content.get("text") if isinstance(content, Mapping) else None
        if isinstance(text, str):
            total += len(text)
    return total


def checkpoint_document(event: Any, scope: MemoryScope) -> dict[str, Any] | None:
    """The structured output of an `AfterInvocationEvent` as a blob document, or `None` when the
    invocation produced none (`result` is `None` for `structured_output()` calls and on failure)."""
    output = getattr(getattr(event, "result", None), "structured_output", None)
    if output is None:
        return None
    dump = output.model_dump(mode="json") if hasattr(output, "model_dump") else output
    return {
        "kind": KIND_CHECKPOINT,
        "role": scope.label,
        "model": type(output).__name__,
        "output": dump,
    }


class MemoryRecorder(HookProvider):
    """Records one agent's turns and its structured output into the memory. Never raises."""

    def __init__(
        self, scope: MemoryScope, client: MemoryClientLike, ledger: RunLedger | None
    ) -> None:
        self.scope = scope
        self.client = client
        self.ledger = ledger

    def register_hooks(self, registry: HookRegistry, **kwargs: Any) -> None:
        registry.add_callback(AfterModelCallEvent, self._after_model_call)
        registry.add_callback(AfterInvocationEvent, self._after_invocation)

    def _after_model_call(self, event: Any) -> None:
        try:
            payload = conversation_payload(event)
        except Exception as exc:  # noqa: BLE001 - see the module docstring
            _log(self.ledger, self.scope, PHASE_FAILED, kind=KIND_CONVERSATION, error=_error(exc))
            return
        if not payload:
            return
        store_event(
            self.scope,
            self.client,
            self.ledger,
            payload,
            kind=KIND_CONVERSATION,
            chars=payload_chars(payload),
        )

    def _after_invocation(self, event: Any) -> None:
        try:
            document = checkpoint_document(event, self.scope)
            if document is None:
                return
            chars = len(json.dumps(document, default=str))
        except Exception as exc:  # noqa: BLE001 - see the module docstring
            _log(self.ledger, self.scope, PHASE_FAILED, kind=KIND_CHECKPOINT, error=_error(exc))
            return
        store_event(
            self.scope,
            self.client,
            self.ledger,
            [{"blob": document}],
            kind=KIND_CHECKPOINT,
            chars=chars,
        )


# -- the sink -----------------------------------------------------------------------------------------


def memory_sink(
    scope: MemoryScope, client: MemoryClientLike, ledger: RunLedger | None
) -> MemorySink:
    """The context bounder's sink: `(tool, tool_use_id, full_text)` → the full text stored as a
    blob event, `memory://<event-id>` back (or `None` when the store failed - the bounder then
    appends nothing). Install it with `context_hook.set_memory_sink` or pass it to one bounder."""

    def sink(tool_name: str, tool_use_id: str, full_text: str) -> str | None:
        document = {
            "kind": KIND_TOOL_RESULT,
            "role": scope.label,
            "tool": tool_name,
            "tool_use_id": tool_use_id,
            "text": full_text,
        }
        event_id = store_event(
            scope,
            client,
            ledger,
            [{"blob": document}],
            kind=KIND_TOOL_RESULT,
            chars=len(full_text),
            tool=tool_name,
        )
        return handle_for(event_id) if event_id else None

    return sink


# -- recall -------------------------------------------------------------------------------------------


def _event_text(response: Any) -> str:
    """What an event holds, as text: a blob's `text` (the sink's document), a blob string, any other
    blob as JSON, a conversational item's text; several items on their own lines."""
    event = response.get("event") if isinstance(response, Mapping) else None
    payload = event.get("payload") if isinstance(event, Mapping) else None
    if not isinstance(payload, list):
        raise TypeError("the event carries no payload")
    parts: list[str] = []
    for item in payload:
        if not isinstance(item, Mapping):
            continue
        if "blob" in item:
            blob = item["blob"]
            if isinstance(blob, Mapping) and isinstance(blob.get("text"), str):
                parts.append(blob["text"])
            elif isinstance(blob, str):
                parts.append(blob)
            else:
                parts.append(json.dumps(blob, default=str))
        elif isinstance(item.get("conversational"), Mapping):
            content = item["conversational"].get("content")
            text = content.get("text") if isinstance(content, Mapping) else None
            if isinstance(text, str):
                parts.append(text)
    return "\n".join(parts)


def _records(response: Any) -> list[tuple[list[str], str]]:
    """`(namespaces, text)` per returned memory record summary."""
    summaries = response.get("memoryRecordSummaries") if isinstance(response, Mapping) else None
    if not isinstance(summaries, list):
        return []
    records: list[tuple[list[str], str]] = []
    for summary in summaries:
        if not isinstance(summary, Mapping):
            continue
        content = summary.get("content")
        text = content.get("text") if isinstance(content, Mapping) else None
        namespaces = summary.get("namespaces")
        records.append(
            (
                (
                    [ns for ns in namespaces if isinstance(ns, str)]
                    if isinstance(namespaces, list)
                    else []
                ),
                text if isinstance(text, str) else "",
            )
        )
    return records


def recall(
    scope: MemoryScope,
    client: MemoryClientLike,
    ledger: RunLedger | None,
    *,
    query: str = "",
    handle: str = "",
) -> str:
    """What `recall_memory` does: a handle fetches its event (`get_event`, the scope's own actor and
    session - another invocation's handle cannot be read); a query asks `retrieve_memory_records`
    under `scope.recall_path`. Every call writes one `memory`/`recall` event; errors are text."""
    fields: dict[str, Any] = {
        "handle": handle or "",
        "query": query or "",
        "namespace_path": scope.recall_path,
    }
    try:
        if handle:
            event_id = event_id_of_handle(handle)
            if event_id is None:
                raise ValueError(f"{handle!r} is not a {HANDLE_PREFIX} handle")
            response = client.get_event(
                memoryId=scope.memory_id,
                actorId=scope.actor_id,
                sessionId=scope.session_id,
                eventId=event_id,
            )
            text = _event_text(response)
            _log(ledger, scope, PHASE_RECALL, records=1, namespaces=[], **fields)
            return text
        search = (query or "").strip()
        if not search:
            raise ValueError(f"give a query or a {HANDLE_PREFIX} handle")
        response = client.retrieve_memory_records(
            memoryId=scope.memory_id,
            searchCriteria={"searchQuery": search[:QUERY_MAX_CHARS]},
            namespacePath=scope.recall_path,
        )
        records = _records(response)
        namespaces = list(dict.fromkeys(ns for nss, _ in records for ns in nss))
        _log(ledger, scope, PHASE_RECALL, records=len(records), namespaces=namespaces, **fields)
        if not records:
            return f"no memory records match {search!r} under {scope.recall_path}"
        return "\n\n".join(
            f"[{nss[0] if nss else scope.recall_path}] {text}" for nss, text in records
        )
    except Exception as exc:  # noqa: BLE001 - the tool answers in text; see the module docstring
        _log(ledger, scope, PHASE_RECALL, records=0, namespaces=[], error=_error(exc), **fields)
        return f"error: {exc}"


def build_recall_tool(
    scope: MemoryScope, client: MemoryClientLike, ledger: RunLedger | None
) -> Any:
    """The Strands `@tool` `recall_memory(query, handle)` closing over one scope. Called directly it
    runs as a plain function, which is how the tests exercise it."""

    @tool(name=RECALL_TOOL)
    def recall_memory(query: str = "", handle: str = "") -> str:
        """Recall from this run's memory: the full text of a tool result that was compacted in your
        context, or what the long-term memory of this invocation holds about a topic.

        A compacted tool result ends with a line `[full result: memory://…]`; pass that handle as
        `handle` to get the whole original text back. Pass a free-text `query` to search the
        long-term memory (facts and summaries extracted from earlier turns of this invocation) and get
        the matching records, each prefixed with its namespace. Give one of the two; a handle wins.
        Returns text starting with `error:` for an unknown handle, an empty call or a memory failure.

        Args:
            query: What to look for in the long-term memory (e.g. `who owns refunds`).
            handle: A `memory://<event-id>` handle from a compacted tool result.
        """
        return recall(scope, client, ledger, query=query, handle=handle)

    return recall_memory


def deviation_record(scope: MemoryScope) -> dict[str, Any] | None:
    """The `run-meta.json`/ledger entry a cross-invocation scope owes the record; `None` when the
    scope is the default. The harness's audit reads the same fact off the `recall` events."""
    if not scope.cross_invocation:
        return None
    return {
        "deviation": DEVIATION,
        "memory_id": scope.memory_id,
        "invocation_id": scope.invocation_id,
        "actor_id": scope.actor_id,
        "namespace_path": NAMESPACE_ROOT,
        "note": (
            "recall_memory reads every invocation's long-term memory under /aa, not this "
            "invocation's alone; prior same-task knowledge can reach the roles, so no figure of "
            "this run pools with a scoped one (arm-isolation rule of 21/09/2026)"
        ),
    }


# -- the roles ----------------------------------------------------------------------------------------


def _add_recorder(agent: Any, make: Callable[[], MemoryRecorder]) -> None:
    add_hook = getattr(getattr(agent, "hooks", None), "add_hook", None)
    if callable(add_hook):
        add_hook(make())


def attach_recorder(roles: Any, make: Callable[[], MemoryRecorder]) -> None:
    """Give every role agent of a `RoleNodes` - and every child `developer_factory` builds - its own
    `MemoryRecorder`. The scope's label is the launched agent's: in the agent server one launch is
    one agent, so the other roles the builder constructs record nothing."""
    for name in ("business", "architect_design", "developer", "integration"):
        _add_recorder(getattr(roles, name, None), make)
    factory = getattr(roles, "developer_factory", None)
    if not callable(factory):
        return

    def recording_factory(*args: Any, **kwargs: Any) -> Any:
        child = factory(*args, **kwargs)
        _add_recorder(child, make)
        return child

    roles.developer_factory = recording_factory


def roles_builder_with_memory(
    scope: MemoryScope,
    client: MemoryClientLike,
    ledger: RunLedger | None,
    base: Callable[..., Any] = build_roles,
) -> Callable[..., Any]:
    """`build_roles` with the memory wired in - the `roles_builder` the agent server hands
    `agent_main.run_agent`.

    The recall tool goes through `extra_role_tools` - every role's tool list and allowlist, the
    Developer's and every fan-out child's included - and its name through `extra_read_only_tools`, so
    each `Guardrail` admits it beside the shared tools and exempts it from the path jail (its
    arguments are a query and a handle). It is **not** passed through `extra_developer_tools` as
    well: the Developer's list is `[*extra_developer_tools, *extra_role_tools]` and the Strands tool
    registry refuses a duplicate name. A caller's own extras are kept. Every built agent gets a
    `MemoryRecorder` (`attach_recorder`); the bounder's sink is the module-level default
    (`context_hook.set_memory_sink(memory_sink(...))`), set by the server before the build.
    """
    recall_tool = build_recall_tool(scope, client, ledger)

    @functools.wraps(base)
    def builder(settings: Any, **kwargs: Any) -> Any:
        kwargs["extra_role_tools"] = [*kwargs.get("extra_role_tools", ()), recall_tool]
        kwargs["extra_read_only_tools"] = [*kwargs.get("extra_read_only_tools", ()), RECALL_TOOL]
        roles = base(settings, **kwargs)
        attach_recorder(roles, lambda: MemoryRecorder(scope, client, ledger))
        return roles

    return builder
