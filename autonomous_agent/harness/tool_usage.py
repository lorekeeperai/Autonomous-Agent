"""Tools and MCP servers used, per arm and trial - an observation, never a score.

`accounting.parse_stream` walks an
agent arm's `stream-json` transcript and builds an id→name map only to classify `tool_result`
blocks; `autonomous_agent/activity.py` counts per *role* into the ledger, never
per tool. Every `tool_use` block names its tool, and every
arm-X `{"node": "tool", "phase": "attempt"}` trace record carries the raw tool name and the role -
so this module derives from those two sources which tools and
which MCP servers each arm reached for, how often, in what order, and whether Lorekeeper came
first.

**Two naming conventions, one attribution.** The CLI arms see `mcp__<server>__<tool>`; the
in-process pipeline sees the server's raw names (`search_code`) for Lorekeeper and
`mcp__<server>__<tool>` for the *other* servers the harness opens with a prefix (the
same spelling on purpose). `server_of` reads both: a prefixed name is attributed to its server
segment, a raw Lorekeeper name to `lorekeeper`, arm X's injected and structured-output tools to
`pipeline`, and everything else - the CLI's own `Bash`, `Edit`, `Read`, ... - to `builtin`.

**`lorekeeper_first` is the Lorekeeper-first rule observed, not enforced.** For an agent arm it is
whether the trial's first tool call reached Lorekeeper; for arm X whether *every role's* first call
did. `None` where it cannot be observed: no tool call at all, or an arm that was denied Lorekeeper
(arm A). Nothing here enters `summarise` or any figure; it is journalled and rendered beside them.

**`server_status` is what the CLI reported of each server, recorded and shown - the verdict is the
harness's.** The transcript's `system`/`init` event lists `mcp_servers` with a
`status` per server; `mcp_server_statuses` reads it, `usage_from_stream` records it, and
`server_cells` prints a status that is not `connected` beside the count (`lorekeeper×0 (failed)`).
A server that failed and was never called shows as `lorekeeper×0 (failed)`, not a plain
`lorekeeper×0`. `None` on a record
without the field and on arm X's trace-derived record (no transcript to read); `{}` is a measured
*no server reported*. `abx_harness.run_agent_arm` turns a grounded trial's non-`connected` Lorekeeper
into an `error`; this module only reads and renders.

**`expired_credential_errors` counts the CLI's own expired-token events, never the model's words.**
When an arm outlives its
frozen session, Bedrock answers `403 The security token included in the
request is expired`, the CLI writes a synthetic assistant event (`message.model` is `<synthetic>`)
per refused call, then exits on a `result` with `is_error: true`
and the text `AWS authentication failed · refresh your AWS credentials ...`; the container's exit is
non-zero with an empty stderr. The count
is of those two shapes carrying one of `EXPIRED_CREDENTIALS_MARKS`; an assistant event under a model
id quoting the phrase, or a `tool_result` carrying it (a `curl` against Bedrock, say), is the model's
or a tool's, never the CLI's. Read here; the verdict is `abx_harness.run_agent_arm`'s.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from autonomous_agent.grounding.lorekeeper import LOREKEEPER_READ_TOOLS

#: Server labels for the three populations that are not an other server.
LOREKEEPER = "lorekeeper"
BUILTIN = "builtin"
PIPELINE = "pipeline"
MCP_PREFIX = "mcp__"
#: The per-trial record's file name in the run directory.
TOOLS_RECORD = "tools-{arm}-{trial}.json"
#: How many of the first calls the record keeps, in order - enough to see how a trial opened.
FIRST_CALLS = 5
#: The one `mcp_servers` status that needs no note beside the count; every other value (`failed`,
#: `pending`, `needs-auth`, ...) is printed as the CLI spelled it.
SERVER_CONNECTED = "connected"
#: Arm X's status for a granted server no role launch named in an `agent`/`mcp` event:
#: the contained roles hold the Lorekeeper client only, so the other servers the harness
#: grants reach in-process roles alone. Recorded as what it is, never as `connected` or `failed`.
SERVER_NOT_OPENED = "not opened (contained role)"
#: The trace event a contained role writes about its MCP servers (`autonomous_agent.agent_main.MCP_PHASE`).
MCP_PHASE = "mcp"
#: The CLI's own words when Bedrock refuses an expired frozen session:
#: the 403's text, written into a synthetic assistant
#: event per refused call, and the `result` text the CLI exits on. Substrings, case as the CLI spells them.
EXPIRED_CREDENTIALS_MARKS: tuple[str, ...] = (
    "security token included in the request is expired",
    "AWS authentication failed",
)
#: `message.model` of an assistant event the CLI wrote itself - an API error, a retry notice - as
#: opposed to a model id. What makes an expired-token assistant event the CLI's and not the model's.
SYNTHETIC_MODEL = "<synthetic>"

#: The whole advertised Lorekeeper server: the eight canonical reads plus the two doc tools the
#: scoped subsets drop (`lorekeeper_full_scope` grants them to every arm-X role, and arm B's
#: unscoped `mcp__lorekeeper` grant reaches them too).
LOREKEEPER_TOOL_NAMES: frozenset[str] = LOREKEEPER_READ_TOOLS | {"search_docs", "get_document"}

#: Arm X's tools that are neither Lorekeeper nor another MCP server: the harness's parity tools,
#: the pipeline's write and gap tools, the SDK's sandbox tools, and the roles' structured-output
#: tools, which Strands names after their Pydantic models. Anything unrecognised is `builtin`.
PIPELINE_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "bash",
        "file_editor",
        "git_fetch",
        "clone_repository",
        "sandbox_shell",
        "sandbox_file_editor",
        "resolve_gap",
        "RequirementSet",
        "Design",
        "TaskPlan",
        "IntegrationReport",
        "ExecuterReport",  # the integration pass's model as recorded runs name it
    }
)


def server_of(
    name: str,
    *,
    lorekeeper_tools: Iterable[str] = LOREKEEPER_TOOL_NAMES,
    pipeline_tools: Iterable[str] = PIPELINE_TOOL_NAMES,
) -> str:
    """Which MCP server (or which non-MCP population) a tool name belongs to."""
    if name.startswith(MCP_PREFIX):
        rest = name[len(MCP_PREFIX) :]
        server, sep, _ = rest.partition("__")
        return server if sep else rest
    if name in set(lorekeeper_tools) or name in LOREKEEPER_TOOL_NAMES:
        return LOREKEEPER
    if name in set(pipeline_tools):
        return PIPELINE
    return BUILTIN


@dataclass
class ToolUsage:
    """One trial's tool and server usage. `by_server` maps server → {tool → count}; a granted
    server that was never called is present with an empty mapping, so a table can say `×0`."""

    by_tool: dict[str, int] = field(default_factory=dict)
    by_server: dict[str, dict[str, int]] = field(default_factory=dict)
    first_calls: list[str] = field(default_factory=list)
    lorekeeper_first: bool | None = None
    lorekeeper_denied: bool = False
    by_role: dict[str, ToolUsage] | None = None
    #: `system`/`hook_response` events in an agent arm's transcript - the operator's hooks speaking
    #: into the arm's context. Zero for a hook-free arm and, structurally, for arm X
    #: (in-process, no CLI). `None` for a record without the field - *not recorded*, never
    #: a claimed zero.
    hook_injections: int | None = None
    #: `name -> status` as the transcript's `system`/`init` event reported every MCP server.
    #: `{}` is a measured *no server reported* (no init event in the stream); `None` is a
    #: record without the field, or arm X's, which has no transcript - never a claimed value.
    server_status: dict[str, str] | None = None

    def total(self) -> int:
        return sum(self.by_tool.values())

    def server_totals(self) -> dict[str, int]:
        return {server: sum(tools.values()) for server, tools in self.by_server.items()}

    def as_dict(self) -> dict[str, Any]:
        return {
            "by_tool": dict(self.by_tool),
            "by_server": {s: dict(t) for s, t in self.by_server.items()},
            "first_calls": list(self.first_calls),
            "lorekeeper_first": self.lorekeeper_first,
            "lorekeeper_denied": self.lorekeeper_denied,
            "hook_injections": self.hook_injections,
            "server_status": (dict(self.server_status) if self.server_status is not None else None),
            "by_role": (
                {role: usage.as_dict() for role, usage in self.by_role.items()}
                if self.by_role is not None
                else None
            ),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ToolUsage:
        by_role = payload.get("by_role")
        return cls(
            by_tool={str(k): int(v) for k, v in (payload.get("by_tool") or {}).items()},
            by_server={
                str(s): {str(k): int(v) for k, v in (tools or {}).items()}
                for s, tools in (payload.get("by_server") or {}).items()
            },
            first_calls=[str(n) for n in (payload.get("first_calls") or [])],
            lorekeeper_first=payload.get("lorekeeper_first"),
            lorekeeper_denied=bool(payload.get("lorekeeper_denied", False)),
            hook_injections=(
                int(payload["hook_injections"])
                if payload.get("hook_injections") is not None
                else None
            ),
            by_role=(
                {str(r): cls.from_dict(u or {}) for r, u in by_role.items()}
                if isinstance(by_role, dict)
                else None
            ),
            server_status=(
                {str(k): str(v) for k, v in payload["server_status"].items()}
                if isinstance(payload.get("server_status"), Mapping)
                else None
            ),
        )


def _usage_of(
    names: Sequence[str],
    *,
    lorekeeper_tools: Iterable[str],
    other_servers: Iterable[str],
    lorekeeper_denied: bool,
) -> ToolUsage:
    """The record for one ordered sequence of tool names."""
    lk = frozenset(lorekeeper_tools) | LOREKEEPER_TOOL_NAMES
    by_tool = Counter(names)
    by_server: dict[str, dict[str, int]] = {}
    # Granted servers first, at zero, so the table names what was granted and unused.
    if not lorekeeper_denied:
        by_server[LOREKEEPER] = {}
    for server in other_servers:
        by_server.setdefault(server, {})
    for name, count in by_tool.items():
        by_server.setdefault(server_of(name, lorekeeper_tools=lk), {})[name] = count
    if lorekeeper_denied or not names:
        first: bool | None = None
    else:
        first = server_of(names[0], lorekeeper_tools=lk) == LOREKEEPER
    return ToolUsage(
        by_tool=dict(by_tool),
        by_server=by_server,
        first_calls=list(names[:FIRST_CALLS]),
        lorekeeper_first=first,
        lorekeeper_denied=lorekeeper_denied,
    )


def _events(lines: Iterable[str]) -> Iterable[dict[str, Any]]:
    """The JSON objects of a `stream-json` transcript; blank and non-JSON lines skipped."""
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(ev, dict):
            yield ev


def _is_hook_response(ev: Mapping[str, Any]) -> bool:
    return ev.get("type") == "system" and ev.get("subtype") == "hook_response"


def _is_init(ev: Mapping[str, Any]) -> bool:
    return ev.get("type") == "system" and ev.get("subtype") == "init"


def _server_statuses_of(ev: Mapping[str, Any]) -> dict[str, str]:
    """`name -> status` from one `init` event's `mcp_servers`: the CLI writes a list of
    `{name, status}`; a mapping of `name -> status` is read too. An entry with no status is
    `unknown` - recorded as what it is, never as `connected`."""
    servers = ev.get("mcp_servers")
    statuses: dict[str, str] = {}
    if isinstance(servers, Mapping):
        for name, status in servers.items():
            value = status.get("status") if isinstance(status, Mapping) else status
            statuses[str(name)] = str(value or "unknown")
    elif isinstance(servers, list):
        for entry in servers:
            if isinstance(entry, Mapping) and entry.get("name"):
                statuses[str(entry["name"])] = str(entry.get("status") or "unknown")
    return statuses


def mcp_server_statuses(lines: Iterable[str]) -> dict[str, str]:
    """What the transcript's `system`/`init` event reported of every MCP server, `name -> status`.
    `{}` when no init event is in the stream; a later init event (a resumed
    session) updates an earlier one. Read, never judged: the verdict is `abx_harness.run_agent_arm`'s.
    """
    statuses: dict[str, str] = {}
    for ev in _events(lines):
        if _is_init(ev):
            statuses.update(_server_statuses_of(ev))
    return statuses


def _carries_expired_mark(text: str) -> bool:
    return any(mark in text for mark in EXPIRED_CREDENTIALS_MARKS)


def _assistant_text(message: Mapping[str, Any]) -> str:
    """The text of an assistant `message`: its `text` blocks joined (a plain string is read as is);
    tool-use blocks and anything else contribute nothing."""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(block.get("text") or "")
            for block in content
            if isinstance(block, Mapping) and block.get("type") == "text"
        )
    return ""


def _is_expired_credential_event(ev: Mapping[str, Any]) -> bool:
    """One of the two expired-token shapes: a `result` with `is_error` true whose text carries a mark, or an
    `assistant` event the CLI wrote itself (`message.model` is `SYNTHETIC_MODEL`) whose text carries
    one. An assistant event under a model id is the model's prose; a `user`/`tool_result` is a tool's.
    """
    kind = ev.get("type")
    if kind == "result":
        return bool(ev.get("is_error")) and _carries_expired_mark(str(ev.get("result") or ""))
    if kind == "assistant":
        message = ev.get("message")
        return (
            isinstance(message, Mapping)
            and message.get("model") == SYNTHETIC_MODEL
            and _carries_expired_mark(_assistant_text(message))
        )
    return False


def expired_credential_errors(lines: Iterable[str]) -> int:
    """How many of the transcript's events are the CLI's own expired-token messages:
    synthetic assistant events and `is_error` results carrying one of
    `EXPIRED_CREDENTIALS_MARKS` - never the model's prose or a tool result quoting the words. Ten
    refused calls and then the exit read 11. Counted, never judged: the verdict -
    `error`, the reason naming the expired session - is `abx_harness.run_agent_arm`'s."""
    return sum(1 for ev in _events(lines) if _is_expired_credential_event(ev))


def hook_injections(lines: Iterable[str]) -> int:
    """How many times an operator hook spoke into the arm's context: the transcript's
    `system`/`hook_response` events. Other `system` subtypes - `permission_denied`
    is a refusal - do not count."""
    return sum(1 for ev in _events(lines) if _is_hook_response(ev))


def usage_from_stream(
    lines: Iterable[str],
    *,
    other_servers: Iterable[str] = (),
    lorekeeper_denied: bool = False,
) -> ToolUsage:
    """An agent arm's usage from its `stream-json` transcript: every `tool_use` block, in order,
    the count of hook injections and what the `init` event reported of every MCP
    server (`server_status`)."""
    names: list[str] = []
    injected = 0
    statuses: dict[str, str] = {}
    for ev in _events(lines):
        if _is_hook_response(ev):
            injected += 1
            continue
        if _is_init(ev):
            statuses.update(_server_statuses_of(ev))
            continue
        if ev.get("type") != "assistant":
            continue
        msg = ev.get("message") or {}
        for block in msg.get("content") or []:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                names.append(str(block.get("name") or ""))
    usage = _usage_of(
        names,
        lorekeeper_tools=LOREKEEPER_TOOL_NAMES,
        other_servers=other_servers,
        lorekeeper_denied=lorekeeper_denied,
    )
    usage.hook_injections = injected
    usage.server_status = statuses
    return usage


def usage_from_trace(
    events: Iterable[Mapping[str, Any]],
    *,
    lorekeeper_tools: Iterable[str],
    other_servers: Iterable[str] = (),
) -> ToolUsage:
    """Arm X's usage from its `trace.jsonl`: one call per `{"node": "tool", "phase": "attempt"}`
    record - the same records `activity.recount_from_trace` audits, so the total reconciles with
    the journal's `tool_calls` - split per role, with `lorekeeper_first` true only when every
    role's first call reached Lorekeeper."""
    names: list[str] = []
    per_role: dict[str, list[str]] = {}
    # What each role launch said of its MCP servers, `role -> server -> status`.
    statuses_by_role: dict[str, dict[str, str]] = {}
    for ev in events:
        if not isinstance(ev, Mapping):
            continue
        if ev.get("node") == "agent" and ev.get("phase") == MCP_PHASE:
            role = str(ev.get("role") or "?")
            servers = ev.get("servers")
            if isinstance(servers, Mapping):
                seen = statuses_by_role.setdefault(role, {})
                for server, state in servers.items():
                    status = state.get("status") if isinstance(state, Mapping) else state
                    seen[str(server)] = str(status or "unknown")
                per_role.setdefault(role, [])
            continue
        if ev.get("node") != "tool" or ev.get("phase") != "attempt":
            continue
        name = str(ev.get("tool") or "")
        names.append(name)
        per_role.setdefault(str(ev.get("role") or "?"), []).append(name)
    usage = _usage_of(
        names,
        lorekeeper_tools=lorekeeper_tools,
        other_servers=other_servers,
        lorekeeper_denied=False,
    )
    usage.by_role = {
        role: _usage_of(
            role_names,
            lorekeeper_tools=lorekeeper_tools,
            other_servers=other_servers,
            lorekeeper_denied=False,
        )
        for role, role_names in per_role.items()
    }
    for role, seen in statuses_by_role.items():
        usage.by_role[role].server_status = dict(seen)
    if statuses_by_role:
        usage.server_status = _fold_statuses(statuses_by_role, other_servers)
    called = [u for u in usage.by_role.values() if u.by_tool]
    if names and called:
        usage.lorekeeper_first = all(u.lorekeeper_first for u in called)
    # Structurally zero: arm X runs in-process, there is no CLI and no hook to speak.
    usage.hook_injections = 0
    return usage


def _fold_statuses(
    statuses_by_role: Mapping[str, Mapping[str, str]], other_servers: Iterable[str]
) -> dict[str, str]:
    """Arm X's `server_status` from the roles' events: a server is `connected` when every role
    that named it connected, else the first status that was not; a granted server no role named is
    :data:`SERVER_NOT_OPENED`."""
    folded: dict[str, str] = {}
    for seen in statuses_by_role.values():
        for server, status in seen.items():
            current = folded.get(server)
            if current is None or (current == SERVER_CONNECTED and status != SERVER_CONNECTED):
                folded[server] = status
    for server in other_servers:
        folded.setdefault(server, SERVER_NOT_OPENED)
    return folded


def tool_log_line(task_id: str, arm: str, trial: int, usage: ToolUsage) -> str:
    """One stderr line in `accounting.token_log_line`'s shape. **Never raises** - it is printed
    after a paid trial, and losing the remaining trials to a formatting fault would be worse."""
    try:
        return _tool_log_line(task_id, arm, trial, usage)
    except Exception as exc:  # noqa: BLE001 - see the docstring
        return f"[{task_id}] arm {arm} trial {trial}: tool usage unavailable ({exc!r})"


def server_cells(usage: ToolUsage) -> list[str]:
    """`server×count` for every server the arm held, then the standing of Lorekeeper for the arm
    that was not given it.

    **A server the arm was never given is *not granted*, never *denied*.** Arm A makes no
    Lorekeeper call because it holds no Lorekeeper, so nothing was refused, and *denied* beside a
    zero reads as a refusal that happened (`Metrics.denied_tool_calls` counts refusals of any
    tool, a `Write` permission refusal for one, not Lorekeeper attempts).
    The one case that *is* a refusal - a Lorekeeper call the model attempted under the deny rule,
    which the transcript records as a `tool_use` - is named as one: `lorekeeper×N (refused: not
    granted)`.

    **A server the CLI reported as anything but `connected` says so beside its count**:
    `lorekeeper×0 (failed)`, the status spelled as the `init` event spelled it. A record
    without `server_status` prints the plain cell - no status is claimed for it."""
    statuses = usage.server_status or {}
    cells = []
    for server, count in usage.server_totals().items():
        note = " (refused: not granted)" if server == LOREKEEPER and usage.lorekeeper_denied else ""
        reported = statuses.get(server)
        if reported is not None and reported != SERVER_CONNECTED:
            note += f" ({reported})"
        cells.append(f"{server}×{count}{note}")
    if usage.lorekeeper_denied and LOREKEEPER not in usage.by_server:
        cells.append(f"{LOREKEEPER}: not granted")
    return cells


def hooks_cell(usage: ToolUsage) -> str:
    """`none`, `N injected`, or `not recorded` for a record without the count."""
    if usage.hook_injections is None:
        return "not recorded"
    return "none" if usage.hook_injections == 0 else f"{usage.hook_injections} injected"


def first_cell(usage: ToolUsage) -> str:
    """`yes` / `no`, or `n/a` - `n/a (not granted)` for the arm that holds no Lorekeeper."""
    if usage.lorekeeper_first is None:
        return "n/a (not granted)" if usage.lorekeeper_denied else "n/a"
    return "yes" if usage.lorekeeper_first else "no"


def not_granted_summary(usage: ToolUsage | None, executed: int) -> str:
    """The MCP-calls cell for the arm that holds no Lorekeeper: the count, then why it is what it
    is - Lorekeeper was not granted - and what the arm did hold. Without a usage record
    (a trial with no `tools-<arm>-<n>.json`) only the first two are known."""
    head = f"{executed} — Lorekeeper not granted"
    if usage is None:
        return head
    others = {
        s: c for s, c in usage.server_totals().items() if s not in (LOREKEEPER, BUILTIN, PIPELINE)
    }
    if not others:
        return f"{head}; no other server"
    if all(c == 0 for c in others.values()):
        return f"{head}; {', '.join(sorted(others))} granted, not called"
    return f"{head}; " + ", ".join(f"{s}×{c}" for s, c in sorted(others.items()))


def _tool_log_line(task_id: str, arm: str, trial: int, usage: ToolUsage) -> str:
    top = sorted(usage.by_tool.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
    tools = ", ".join(f"{name}×{count}" for name, count in top) or "none"
    if len(usage.by_tool) > 8:
        tools += f" (+{len(usage.by_tool) - 8} more)"
    servers = server_cells(usage)
    return (
        f"[{task_id}] arm {arm} trial {trial}: tools {tools}; "
        f"servers {', '.join(servers) or 'none'}; hooks: {hooks_cell(usage)}; "
        f"lorekeeper-first: {first_cell(usage)}"
    )
