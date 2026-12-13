"""The `blast_radius_of` tool: a space's whole-repository blast radius, cached per space, fetched concurrently.

When an agent needs the blast radius of a space, Lorekeeper's `space_blast_radius` is called with
`space_id=<service>` and the direction - and `format="markdown"` when the server advertises that
argument - and the report is returned; it is stored as markdown so a like call is answered from the
page; when several spaces are needed the calls are made concurrently and the responses aggregated.

**Two answer forms, one page.** A server that takes `format` answers the markdown report, stored
verbatim. A server that does not answers JSON; `report_from_answer` renders it into the same report
layout (`render_report`), so every reader of a page - `prefetch.page_facts`, the roles - sees one
shape. A JSON answer carrying `error`, or a JSON document without the direction's groups, is error
text and is never stored: a page that parses as "no affected services" must be a real answer. That replaces establishing a blast radius
route by route with `trace_dependencies`, `get_component` and `search_code`.

**Why a tool and not a prompt line.** A prompt cannot guarantee that the page is consulted before the
server, that the page is named the same way twice, that the misses are fetched at once, or that one
failing space leaves the others answered. `build_blast_radius_tool` does the four deterministically and
writes one trace event per call, so the calls the pages saved can be counted. The raw
`space_blast_radius` stays callable and is bounded like this tool
(`context_bounds.BLAST_RADIUS_TOOLS`).

**Shape.** The closure shape of `shared_workspace.build_shared_tools`: the inner function's docstring is
what Strands advertises; nothing here raises to the agent — an empty list, an unknown direction, a caller
that raises or answers an error all come back as text. Pages live under the run's shared workspace at
`blast_radius/<page_name(space_id, direction)>` and are written verbatim with the workspace's atomic
replace, so a concurrent reader sees a whole page or none; an error answer is never stored, so a
transient failure is retried on the next call rather than cached for the run.

**Concurrency.** A `@tool` function runs synchronously in the SDK's executor; the misses are fetched in a
`ThreadPoolExecutor(max_workers=width)` through `caller(space_id, direction)`. The factory's caller is
`MCPClient.call_tool_sync` on the roles' own client, which is safe from any thread (it marshals onto the
client's loop — the call `grounding.lorekeeper.list_repositories_via` already makes); the tests' caller is
a fake with a barrier that proves two misses are in flight at once.

**Per-space calls, not `space_ids=[...]`**: Lorekeeper accepts several ids in one
call and returns one merged report; a page per `(space, direction)` is what makes a later request for any
subset a cache hit, and a merged report cannot be split back into pages.

**Herd safety.** Agents that miss together must not
all fetch. A miss first claims `<page>.fetching` with `O_CREAT|O_EXCL` - atomic on the
bind-mounted directory every container of the run shares; the claimant fetches, writes the page atomically
and removes the marker, while a caller that finds the marker polls (`POLL_S`, at most `WAIT_S`) and then
serves the page as `cached` with `waited` in its event. A marker older than `WAIT_S` is a dead claimant's
and is taken over; a failed fetch releases the marker so peers fall back to fetching; a wait that runs out
takes the marker over and fetches. The event's `cache` field says whether the pages directory is the
run's (`shared`) or a container's private fallback (`private`).
"""

from __future__ import annotations

import json
import re
import time
import uuid
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from strands import tool

from autonomous_agent import project_config
from autonomous_agent.activity import log_audit_event
from autonomous_agent.grounding.consumers import advertised_parameters
from autonomous_agent.ledger import RunLedger
from autonomous_agent.shared_workspace import write_text_atomic

#: The tool's name as the roles see it, and the Lorekeeper tool it fetches through.
BLAST_RADIUS_TOOL = "blast_radius_of"
RAW_TOOL = "space_blast_radius"
#: The directory under the run's shared workspace that holds one page per `(space, direction)`.
PAGES_DIR = "blast_radius"
#: Lorekeeper's two directions; anything else is refused as text.
DIRECTIONS: tuple[str, ...] = ("upstream", "downstream")
#: Misses fetched at once. The Lorekeeper server answers one graph pass per call and the roles'
#: research dispatch runs up to ten containers against the same store.
DEFAULT_WIDTH: int = project_config.default("research.blast_radius_width")
#: The trace node of the one event per call. Not `tool`: `recount_events` counts `tool` nodes.
TRACE_NODE = "blast_radius_tool"
PHASE_EXIT = "exit"
#: What the three states are called in the header, the page list and the section titles.
CACHED, FETCHED, ERROR = "cached", "fetched", "error"
#: The event's `cache` field: `shared` when the
#: pages directory is the run's `shared/` (the host, or a container given the mount), `private` when a
#: container fell back to its own directory - a stated fact, never a silent duplicate fetch.
CACHE_SHARED, CACHE_PRIVATE = "shared", "private"
#: Herd safety: the claim marker beside a page, the poll interval and the longest wait for a peer's
#: fetch, which is above the time the largest report takes.
MARKER_SUFFIX = ".fetching"
POLL_S: float = project_config.default("research.blast_radius_poll_s")
WAIT_S: float = project_config.default("research.blast_radius_wait_s")

#: A space id is a filename: everything outside this class becomes `_`. `@` and `.` are kept, so
#: `ts-travel-service@master` reads as itself in a listing.
_UNSAFE = re.compile(r"[^A-Za-z0-9._@-]")

#: The seam the factory fills with the MCP client and the tests with a fake: `(space_id, direction)` ->
#: the server's answer (the markdown report or its JSON form), or text starting with `error:`.
Caller = Callable[[str, str], str]

#: The optional argument an older server takes to answer the markdown report itself.
FORMAT_PARAM = "format"
#: Per direction: the JSON key of the services reached, the key of the seeds that reach nothing, and
#: the words the report uses for them.
_GROUPS_KEY = {"upstream": "affected_spaces", "downstream": "dependency_spaces"}
_SILENT_KEY = {
    "upstream": "seams_without_callers",
    "downstream": "components_without_dependencies",
}
#: One table cell holds at most this many characters.
_CELL_MAX = 200


def page_name(space_id: str, direction: str) -> str:
    """`<space id, sanitised>.<direction>.md` — the page one `(space, direction)` pair lives in."""
    return f"{_UNSAFE.sub('_', space_id.strip())}.{direction}.md"


def page_path(root: Path, space_id: str, direction: str) -> Path:
    return Path(root) / PAGES_DIR / page_name(space_id, direction)


def marker_path(root: Path, space_id: str, direction: str) -> Path:
    """`<page>.fetching` - the claim a fetch in flight holds beside the page it will write."""
    return Path(root) / PAGES_DIR / (page_name(space_id, direction) + MARKER_SUFFIX)


def _is_error(text: str) -> bool:
    return not text.strip() or text.lstrip().lower().startswith("error")


def _dedupe(space_ids: Iterable[Any]) -> list[str]:
    seen: list[str] = []
    for raw in space_ids:
        space = str(raw).strip()
        if space and space not in seen:
            seen.append(space)
    return seen


def _cell(value: Any) -> str:
    """One markdown table cell: one line, pipes escaped, bounded; `-` when empty."""
    if value is None or value == "" or value == [] or value == {}:
        return "-"
    text = ", ".join(str(v) for v in value) if isinstance(value, (list, tuple)) else str(value)
    text = " ".join(text.split()).replace("|", "\\|")
    return text if len(text) <= _CELL_MAX else text[: _CELL_MAX - 1] + "…"


def _table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    head = "| " + " | ".join(headers) + " |\n|" + "|".join(" --- " for _ in headers) + "|\n"
    return head + "".join("| " + " | ".join(_cell(c) for c in row) + " |\n" for row in rows)


def render_report(payload: dict[str, Any], space_id: str, direction: str) -> str:
    """The markdown report of one space from the JSON form of `space_blast_radius`.

    The layout is the server's own report: a title, one italic line of counts and completeness, the
    services table with a section of direct edges and files per service, the seeds that reach
    nothing, and the unresolved endpoints when there are any. A missing key reads as empty.
    """
    upstream = direction == "upstream"
    groups = payload.get(_GROUPS_KEY[direction])
    groups = groups if isinstance(groups, dict) else {}
    entries = {
        str(space): (entry if isinstance(entry, dict) else {}) for space, entry in groups.items()
    }

    def direct(entry: dict[str, Any]) -> list[dict[str, Any]]:
        return [d for d in (entry.get("direct") or []) if isinstance(d, dict)]

    raw_seeds = payload.get("seeds")
    seeds: dict[str, Any] = raw_seeds if isinstance(raw_seeds, dict) else {}
    limits = [str(limit) for limit in (payload.get("limits_hit") or [])]
    unresolved = list(payload.get("unresolved_endpoints") or [])
    truncated = bool(payload.get("truncated")) or payload.get("complete") is False
    status = (
        "truncated (limits hit: " + ", ".join(limits or ["unresolved endpoints"]) + ")"
        if truncated
        else "complete"
    )
    subject = str(payload.get("space_id") or space_id)
    edges = sum(len(direct(entry)) for entry in entries.values())
    out = [
        f"# Blast radius: {subject} ({direction}, max_depth {payload.get('max_depth', '?')})\n\n",
        (
            f"_{len(entries)} {'affected' if upstream else 'dependency'} service(s) · "
            f"{edges} direct {'caller' if upstream else 'target'} edge(s) · "
            f"{seeds.get('count', 0)} seed(s) ({seeds.get('routes', 0)} routes, "
            f"{seeds.get('types', 0)} types) · {status} · "
            f"read {payload.get('space_reads', 0)} space(s)_\n\n"
        ),
        "## Affected services\n\n" if upstream else "## Dependencies\n\n",
    ]
    if not entries:
        out.append(
            f"No service outside {subject} reaches any of its seams.\n\n"
            if upstream
            else f"No dependency outside {subject} is reached from its components.\n\n"
        )
    else:
        out.append(
            _table(
                ["Service", "Direct edges", "Seams hit", "Entry routes", "Nodes"],
                [
                    [
                        space,
                        len(direct(entry)),
                        sorted({str(d.get("seam", "")).split("::", 1)[-1] for d in direct(entry)}),
                        entry.get("entry_routes"),
                        entry.get("nodes"),
                    ]
                    for space, entry in entries.items()
                ],
            )
            + "\n"
        )
        who = "Caller" if upstream else "Target"
        for space, entry in entries.items():
            out.append(f"### {space}\n\n")
            out.append(
                _table(
                    [who, "File", "Line", "Seam", "Edge"],
                    [
                        [
                            d.get("caller") or d.get("target"),
                            d.get("file"),
                            d.get("line"),
                            d.get("seam"),
                            str(d.get("edge", ""))
                            + ("" if d.get("resolved", True) else " (unresolved)"),
                        ]
                        for d in direct(entry)
                    ],
                )
            )
            files = entry.get("files") if isinstance(entry.get("files"), dict) else {}
            if files:
                out.append("\nFiles:\n\n")
                for path, symbols in files.items():
                    names = symbols if isinstance(symbols, (list, tuple)) else [symbols]
                    out.append(f"- `{path}`: {', '.join(str(s) for s in names)}\n")
            out.append("\n")
    out.append(
        "## Seams without callers\n\n" if upstream else "## Components without dependencies\n\n"
    )
    silent = payload.get(_SILENT_KEY[direction])
    silent = {k: v for k, v in silent.items() if v} if isinstance(silent, dict) else {}
    if not silent:
        out.append(
            "Every seam has at least one recorded caller.\n\n"
            if upstream
            else "Every component reaches something beyond the space.\n\n"
        )
    else:
        for kind, ids in silent.items():
            listed = ids if isinstance(ids, (list, tuple)) else [ids]
            out.append(
                f"- **{kind}** ({len(listed)}): " + ", ".join(f"`{i}`" for i in listed) + "\n"
            )
        out.append("\n")
    if unresolved:
        out.append("## Unresolved endpoints\n\n")
        out.append(
            _table(
                ["Endpoint", "Detail"],
                [
                    [(e.get("id") or e.get("endpoint_id")) if isinstance(e, dict) else None, e]
                    for e in unresolved
                ],
            )
            + "\n"
        )
    return "".join(out)


def report_from_answer(text: str, space_id: str, direction: str) -> str:
    """What one answer of `space_blast_radius` is stored and returned as.

    Text that is not a JSON document is the server's own report and is returned unchanged. A JSON
    object carrying `error` is `error: <code>: <message>`; one carrying the direction's groups is
    rendered by `render_report`; any other JSON document is error text naming the missing key, so
    an answer this module cannot read is never mistaken for an empty blast radius.
    """
    stripped = text.lstrip()
    if not stripped.startswith(("{", "[")):
        return text
    try:
        payload = json.loads(stripped)
    except ValueError:
        return text
    if isinstance(payload, dict) and payload.get("error"):
        error = payload["error"]
        if isinstance(error, dict):
            detail = ": ".join(str(error[k]) for k in ("code", "message") if error.get(k))
        else:
            detail = str(error)
        return f"error: {detail or 'the server returned an error'}"
    key = _GROUPS_KEY.get(direction, "")
    if isinstance(payload, dict) and isinstance(payload.get(key), dict):
        return render_report(payload, space_id, direction)
    return f"error: the {RAW_TOOL} answer for {space_id} is JSON without `{key}`; no report to read"


def _fetch_one(caller: Caller, space: str, direction: str) -> tuple[str, str]:
    """`(state, text)` from the caller, the answer in its report form; an exception is an error
    text (nothing raises to the agent)."""
    try:
        text = caller(space, direction)
        if not isinstance(text, str):
            text = str(text)
        text = report_from_answer(text, space, direction)
    except Exception as exc:  # noqa: BLE001 - the module docstring: nothing raises to the agent
        return ERROR, f"error: {type(exc).__name__}: {exc}"
    return (ERROR, text) if _is_error(text) else (FETCHED, text)


def _claim(marker: Path) -> tuple[bool, bool]:
    """`(fetch, holding)`: `(True, True)` this caller holds the marker and fetches; `(False, False)` another
    caller holds it; `(True, False)` the directory refuses the marker (unwritable) - fetch without one.
    """
    try:
        marker.parent.mkdir(parents=True, exist_ok=True)
    except OSError:  # the pages directory cannot be made (unwritable root, a file in the way)
        return True, False
    try:
        marker.touch(exist_ok=False)  # O_CREAT|O_EXCL underneath: atomic on the shared bind mount
    except FileExistsError:
        return False, False
    except OSError:
        return True, False
    return True, True


def _release(marker: Path) -> None:
    try:
        marker.unlink()
    except OSError:
        pass


def _read_page(page: Path) -> str:
    try:
        text = page.read_text(encoding="utf-8") if page.is_file() else ""
    except OSError:
        text = ""
    return text if text.strip() else ""


def _wait_for(
    page: Path,
    marker: Path,
    *,
    wait_s: float,
    poll_s: float,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    """Poll while another caller's marker stands: the page's text once it lands, else `""` - because the
    marker was released without a page (the claimant failed), was stale (older than `wait_s`), or the
    wait ran out; the stale and the timed-out marker are removed here so the caller can claim."""
    started = clock()
    while True:
        text = _read_page(page)
        if text:
            return text
        try:
            age = time.time() - marker.stat().st_mtime
        except OSError:
            return ""
        if age > wait_s or clock() - started > wait_s:
            _release(marker)
            return ""
        sleep(poll_s)


#: One space's outcome: state, text, whether this caller waited on a peer, whether the page could not
#: be stored.
Outcome = tuple[str, str, bool, bool]


def _resolve_one(
    root: Path,
    caller: Caller,
    space: str,
    direction: str,
    *,
    wait_s: float,
    poll_s: float,
) -> Outcome:
    page = page_path(root, space, direction)
    marker = marker_path(root, space, direction)
    for _attempt in range(2):
        fetch, holding = _claim(marker)
        if not fetch:
            text = _wait_for(page, marker, wait_s=wait_s, poll_s=poll_s)
            if text:
                return CACHED, text, True, False
            continue  # the marker is gone (released, stale or taken over): claim and fetch
        try:
            return _fetch_and_store(caller, space, direction, page)
        finally:
            if holding:
                _release(marker)
    return _fetch_and_store(
        caller, space, direction, page
    )  # two lost claims: fetch without a marker


def _fetch_and_store(caller: Caller, space: str, direction: str, page: Path) -> Outcome:
    """Fetch, then store a report as the page; a page that cannot be stored is said so (`unstored`)."""
    state, text = _fetch_one(caller, space, direction)
    unstored = False
    if state == FETCHED:
        try:
            write_text_atomic(page, text)
        except OSError as exc:
            unstored = True
            text = text + f"\n\n(error: page not stored: {exc})"
    return state, text, False, unstored


def _resolve_all(
    root: Path,
    caller: Caller,
    spaces: Sequence[str],
    direction: str,
    width: int,
    *,
    wait_s: float,
    poll_s: float,
) -> dict[str, Outcome]:
    """Every space's outcome, `width` at a time, each through the claim-or-wait rule."""
    if not spaces:
        return {}

    def one(space: str) -> tuple[str, Outcome]:
        return space, _resolve_one(root, caller, space, direction, wait_s=wait_s, poll_s=poll_s)

    with ThreadPoolExecutor(max_workers=max(1, min(width, len(spaces)))) as pool:
        return dict(pool.map(one, spaces))


def caller_for(tools: Iterable[Any]) -> Caller | None:
    """The `caller` over the advertised `space_blast_radius` MCP tool, or `None` when none is advertised.

    The tool object Strands hands the roles (`MCPAgentTool`) carries the client it came from
    (`mcp_client`); the caller asks that client for `space_blast_radius(space_id, direction)` -
    with `format="markdown"` when the tool's advertised schema declares `format` - through
    `call_tool_sync`, safe from the tool's executor thread, and joins the text blocks of the result. An `error` status, an `isError` flag or an exception is `error: ...` text, which the
    tool reports in that space's section and never stores.
    """
    for candidate in tools:
        if getattr(candidate, "tool_name", getattr(candidate, "name", "")) != RAW_TOOL:
            continue
        client = getattr(candidate, "mcp_client", None)
        if client is None or not hasattr(client, "call_tool_sync"):
            continue

        takes_format = FORMAT_PARAM in advertised_parameters(candidate)

        def caller(
            space_id: str,
            direction: str,
            _client: Any = client,
            _takes_format: bool = takes_format,
        ) -> str:
            arguments = {"space_id": space_id}
            if _takes_format:
                arguments[FORMAT_PARAM] = "markdown"
            arguments["direction"] = direction
            try:
                result = _client.call_tool_sync(
                    f"{BLAST_RADIUS_TOOL}-{uuid.uuid4().hex[:12]}",
                    RAW_TOOL,
                    arguments,
                )
            except Exception as exc:  # noqa: BLE001 — one space's failure is isolated as error text
                return f"error: {type(exc).__name__}: {exc}"
            blocks = (
                result.get("content")
                if isinstance(result, dict)
                else getattr(result, "content", None)
            )
            text = "".join(
                str(b.get("text")) if isinstance(b, dict) else str(getattr(b, "text", ""))
                for b in (blocks or [])
                if (b.get("text") if isinstance(b, dict) else getattr(b, "text", None)) is not None
            )
            status = (
                result.get("status")
                if isinstance(result, dict)
                else getattr(result, "status", None)
            )
            is_error = (
                result.get("isError")
                if isinstance(result, dict)
                else getattr(result, "isError", False)
            )
            if status == "error" or is_error:
                text = report_from_answer(text, space_id, direction)
                return (
                    text
                    if _is_error(text)
                    else f"error: {text.strip() or 'the server returned an error'}"
                )
            return text

        return caller
    return None


def build_blast_radius_tool(
    root: Path,
    caller: Caller,
    *,
    ledger: RunLedger | None = None,
    role: str = "",
    width: int = DEFAULT_WIDTH,
    cache_scope: str = CACHE_SHARED,
    poll_s: float = POLL_S,
    wait_s: float = WAIT_S,
) -> Any:
    """The `blast_radius_of` tool for one run, closing over the shared workspace `root` and the `caller`.

    Called directly it runs as a plain function (how the tests exercise it). It never raises.
    `cache_scope` is what the event's `cache` field says about `root`; `poll_s`/`wait_s` bound a
    caller that waits on a peer's fetch.
    """
    root = Path(root)

    @tool(name=BLAST_RADIUS_TOOL)
    def blast_radius_of(space_ids: list[str], direction: str = "upstream") -> str:
        """The whole-repository blast radius of one or more spaces, from Lorekeeper, cached per space.

        Give **every** space you will change or depend on in one call: each id is served from its page
        under `shared/blast_radius/` when one exists and fetched otherwise — the misses are fetched
        concurrently through Lorekeeper's `space_blast_radius` and each report
        is stored as `shared/blast_radius/<space>.<direction>.md` for every later caller. The answer is
        one markdown document: a header (`# Blast radius — N spaces: C cached, F fetched, E errors`),
        one line per page, then one `## <space_id> (cached|fetched|error)` section per space in the
        order asked, each carrying the raw report (`shared_read` the page for anything the context
        bound cut). `upstream` (default) is who depends on the space; `downstream` is what it depends
        on. A space Lorekeeper does not know is an `(error)` section; the others are still answered.
        Call edges only: a space absent from the report may still consume what this space emits through
        events, queues, tables or files — search names to find those.

        Args:
            space_ids: The space ids, as `list_repositories` spells them (e.g. `ts-travel-service@master`).
            direction: `upstream` (default) or `downstream`.
        """
        if direction not in DIRECTIONS:
            return f"error: unknown direction {direction!r}; use one of {', '.join(DIRECTIONS)}"
        spaces = _dedupe(space_ids if isinstance(space_ids, (list, tuple)) else [space_ids])
        if not spaces:
            return "error: space_ids is empty; give one or more space ids such as ts-travel-service@master"
        states: dict[str, tuple[str, str]] = {}
        misses: list[str] = []
        for space in spaces:
            text = _read_page(page_path(root, space, direction))
            if text:
                states[space] = (CACHED, text)
            else:
                misses.append(space)
        waited: list[str] = []
        unstored: list[str] = []
        for space, (state, text, did_wait, not_stored) in _resolve_all(
            root, caller, misses, direction, width, wait_s=wait_s, poll_s=poll_s
        ).items():
            states[space] = (state, text)
            if did_wait:
                waited.append(space)
            if not_stored:
                unstored.append(space)
        counts = {
            s: sum(1 for st, _ in states.values() if st == s) for s in (CACHED, FETCHED, ERROR)
        }
        plural = "space" if len(spaces) == 1 else "spaces"
        header = (
            f"# Blast radius — {len(spaces)} {plural}: {counts[CACHED]} cached, "
            f"{counts[FETCHED]} fetched, {counts[ERROR]} errors"
        )
        lines = [header, ""]
        for space in spaces:
            state = states[space][0]
            lines.append(f"- {space}: shared/{PAGES_DIR}/{page_name(space, direction)} ({state})")
        for space in spaces:
            state, text = states[space]
            lines += ["", f"## {space} ({state})", "", text.rstrip("\n")]
        document = "\n".join(lines) + "\n"
        log_audit_event(
            ledger,
            {
                "node": TRACE_NODE,
                "phase": PHASE_EXIT,
                "role": role,
                "direction": direction,
                "spaces": list(spaces),
                "cached": [s for s in spaces if states[s][0] == CACHED],
                "fetched": [s for s in spaces if states[s][0] == FETCHED],
                "errors": [s for s in spaces if states[s][0] == ERROR],
                "chars": len(document),
                "width": width,
                "cache": cache_scope,
                "unstored": unstored,
                "waited": [s for s in spaces if s in waited],
            },
        )
        return document

    return blast_radius_of
