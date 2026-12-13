"""Pre-fetched blast radius.

Agents asked for a blast radius ask the same page — the start space, `upstream`. So the
**pipeline** fetches, inside `req_gate` and before the Architect reads anything, both
directions of the blast radius for the spaces the task evidently names — the start repository (the run's
workspace directory, resolved against `list_repositories`) and every space a requirement's
`existing_surfaces` names — through the tool's own `_resolve_all`, so the pages land under
`shared/blast_radius/` under the tool's names and an agent's later call is a cache hit. One event per
page, one `done` summary, the record stashed for the hand-off notes and the gate's reach check.

Bounded by `AA_BLAST_RADIUS_PREFETCH_MAX` seeds (the rest is `prefetch_truncated`, named in the finding and
in the hand-off block), total over its inputs:
a name the estate lacks is `unresolved`, a page Lorekeeper cannot answer is `error`, a listing that fails
is recorded — the Architect still runs.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from autonomous_agent import project_config
from autonomous_agent.contracts import RequirementSet
from autonomous_agent.grounding.space_blast_radius import (
    CACHED,
    DIRECTIONS,
    PAGES_DIR,
    POLL_S,
    WAIT_S,
    Caller,
    _read_page,
    _resolve_all,
    page_name,
    page_path,
)
from autonomous_agent.ledger import RunLedger, append_trace, shared_dir
from autonomous_agent.nodes.scope import surface_of

#: The node of every event here, the ledger key of the record, the finding kinds.
PREFETCH_NODE = "blast_radius_prefetch"
PREFETCH_KEY = "blast_radius_prefetch"
#: The record's `affected` names alone, under their own ledger key - a key a
#: contained agent is handed (`agent_protocol.LEDGER_STASH_KEYS`), so a contained design role
#: orders its one look at the finished design (`nodes/reach_reask.py`) as a role in this process
#: does. The record itself is not handed: the researchers' preamble reads `PREFETCH_KEY`.
REACH_AFFECTED_KEY = "reach_affected"
PHASE_DONE = "done"
PREFETCH_TRUNCATED = "prefetch_truncated"
UNRESOLVED = "prefetch_unresolved"
#: The advertised Lorekeeper tool the seed resolution reads.
REPOSITORIES_TOOL = "list_repositories"
SKIPPED_NO_CALLER = "no space_blast_radius caller"

#: A `list_repositories` caller: the space ids the store knows.
RepositoriesCaller = Callable[[], list[str]]

_SPACE_ID = re.compile(r"[\w.\-]+@[\w.\-/]+")
_HEADER_AFFECTED = re.compile(r"_(\d+) affected service\(s\)")
_TABLE_ROW = re.compile(r"^\|\s*([\w.\-]+@[\w.\-/]+)\s*\|", re.MULTILINE)


def repositories_caller_for(tools: Iterable[Any]) -> RepositoriesCaller | None:
    """The caller over the advertised `list_repositories` MCP tool, or `None` — the `caller_for` shape:
    the tool object carries its `mcp_client`; the answer's space ids are read by pattern from the text.
    """
    for candidate in tools:
        if getattr(candidate, "tool_name", getattr(candidate, "name", "")) != REPOSITORIES_TOOL:
            continue
        client = getattr(candidate, "mcp_client", None)
        if client is None or not hasattr(client, "call_tool_sync"):
            continue

        def caller(_client: Any = client) -> list[str]:
            result = _client.call_tool_sync(
                f"prefetch-{uuid.uuid4().hex[:12]}", REPOSITORIES_TOOL, {}
            )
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
            return list(dict.fromkeys(_SPACE_ID.findall(text)))

        return caller
    return None


def resolve_spaces(
    names: Iterable[str], repositories: Sequence[str]
) -> tuple[list[str], list[str]]:
    """`(space ids, unresolved names)`: a name matches a repository by its space name (before `@`),
    case-insensitively; a full space id matches itself. Order kept, duplicates dropped."""
    by_name = {surface_of(r).lower(): r for r in repositories}
    ids = set(repositories)
    resolved: list[str] = []
    unresolved: list[str] = []
    for raw in names:
        name = str(raw).strip()
        if not name:
            continue
        space = name if name in ids else by_name.get(surface_of(name).lower())
        if space is None:
            if name not in unresolved:
                unresolved.append(name)
        elif space not in resolved:
            resolved.append(space)
    return resolved, unresolved


#: The members root's directory of the peer clones: never the start repository.
SCRATCH_DIR: str = project_config.default("guardrails.scratch_dir")


def start_repository_name(workspace: Path) -> str:
    """The start repository's name for the pre-fetch's first seed.
    A workspace that is itself a repository (`.git` present), or is
    not a directory, is named by its directory; a multirepo trial root (`<start>/` + `scratch/<repo>/`,
    the root not a repository) by its one direct child holding `.git` outside `scratch/` and hidden
    directories. No such child, or more than one: the workspace's own name.
    """
    try:
        if (workspace / ".git").exists() or not workspace.is_dir():
            return workspace.name
        repos = [
            child.name
            for child in workspace.iterdir()
            if child.is_dir()
            and child.name != SCRATCH_DIR
            and not child.name.startswith(".")
            and (child / ".git").exists()
        ]
    except OSError:
        return workspace.name
    return repos[0] if len(repos) == 1 else workspace.name


def seed_spaces(
    requirement_set: RequirementSet, workspace_name: str, repositories: Sequence[str]
) -> tuple[list[str], list[str]]:
    """The seeds, in fetch order: the start repository (`start_repository_name` of the workspace) first, then every
    space a requirement's `existing_surfaces` names, each once; the names the estate lacks beside them.
    """
    names: list[str] = [workspace_name] if workspace_name else []
    for req in requirement_set.requirements:
        for surface in req.existing_surfaces:
            names.append(surface_of(surface))
    return resolve_spaces(names, repositories)


def page_facts(text: str) -> dict[str, Any]:
    """What a stored page says about itself: its affected services (the `## Affected services` table's
    first cells; the header's count when the table is absent) and whether the report was truncated.
    """
    if not isinstance(text, str) or not text.strip() or text.lstrip().lower().startswith("error"):
        return {"affected_services": [], "truncated": False}
    affected: list[str] = []
    section = text.split("## Affected services", 1)
    if len(section) == 2:
        body = section[1].split("\n## ", 1)[0]
        for row in _TABLE_ROW.findall(body):
            if row not in affected and row.lower() != "service":
                affected.append(row)
    truncated = (
        "· truncated" in text.split("\n\n", 2)[1]
        if text.count("\n\n") >= 2
        else "truncated" in text[:400]
    )
    return {"affected_services": affected, "truncated": bool(truncated)}


def _fetch_pages(
    ledger: RunLedger,
    spaces: Sequence[str],
    caller: Caller,
    width: int,
    *,
    role: str = "req_gate",
    extra: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[str], int]:
    """Both directions of every space through the tool's `_resolve_all`; one event per page
    (`role`, plus `extra`). Returns `(page entries, affected services in order, error count)`."""
    root = shared_dir(ledger)
    pages: list[dict[str, Any]] = []
    affected: list[str] = []
    errors = 0
    for direction in DIRECTIONS:
        # The tool's own rule: a page already on disk is `cached` and costs no call; the misses go
        # through `_resolve_all` (claim-or-wait markers, the width, atomic writes).
        outcomes: dict[str, tuple[str, str, bool, bool]] = {}
        misses: list[str] = []
        for space in spaces:
            text = _read_page(page_path(root, space, direction))
            if text:
                outcomes[space] = (CACHED, text, False, False)
            else:
                misses.append(space)
        outcomes.update(
            _resolve_all(
                root, caller, misses, direction, max(1, width), wait_s=WAIT_S, poll_s=POLL_S
            )
        )
        for space in spaces:
            state, text, _waited, _unstored = outcomes[space]
            facts = page_facts(text)
            page = f"{PAGES_DIR}/{page_name(space, direction)}"
            entry = {
                "space_id": space,
                "direction": direction,
                "state": state,
                "page": page,
                "affected_services": facts["affected_services"],
                "truncated": facts["truncated"],
            }
            pages.append(entry)
            if state == "error":
                errors += 1
            for service in facts["affected_services"]:
                if service not in affected:
                    affected.append(service)
            append_trace(
                ledger,
                {"node": PREFETCH_NODE, "phase": state, "role": role, **entry, **(extra or {})},
            )
    return pages, affected, errors


def prefetch_blast_radius(
    ledger: RunLedger,
    seeds: Sequence[str],
    caller: Caller,
    *,
    cap: int,
    width: int = 5,
    unresolved: Sequence[str] = (),
    repositories_error: str | None = None,
) -> dict[str, Any]:
    """Fetch both directions for at most `cap` seeds through the tool's `_resolve_all`; record one event
    per page and the `done` summary; stash and return the record. Never raises on a fetch."""
    kept = list(seeds[: max(0, cap)])
    truncated_seeds = list(seeds[max(0, cap) :])
    pages, affected, errors = _fetch_pages(ledger, kept, caller, width)
    findings: list[dict[str, str]] = []
    if truncated_seeds:
        findings.append(
            {
                "kind": PREFETCH_TRUNCATED,
                "text": f"{len(truncated_seeds)} seed(s) past the cap of {cap} not fetched: "
                + ", ".join(truncated_seeds),
            }
        )
    if unresolved:
        findings.append(
            {
                "kind": UNRESOLVED,
                "text": "names the estate's repositories do not hold: " + ", ".join(unresolved),
            }
        )
    record: dict[str, Any] = {
        "seeds": kept,
        "pages": pages,
        "affected": sorted(affected),
        "unresolved": list(unresolved),
        "truncated_seeds": truncated_seeds,
        "errors": errors,
        "findings": findings,
    }
    if repositories_error:
        record["repositories_error"] = repositories_error
    ledger[PREFETCH_KEY] = record
    ledger[REACH_AFFECTED_KEY] = list(record["affected"])
    done: dict[str, Any] = {
        "node": PREFETCH_NODE,
        "phase": PHASE_DONE,
        "role": "req_gate",
        "seeds": len(kept),
        "pages": len(pages),
        "affected": record["affected"],
        "unresolved": list(unresolved),
        "truncated_seeds": truncated_seeds,
        "errors": errors,
        "findings": findings,
    }
    if repositories_error:
        done["repositories_error"] = repositories_error
    append_trace(ledger, done)
    return record


#: The phase of the design gate's event for the seeds it fetched late, under `node:
#: blast_radius`; the key of their list on the stash, that event and the `reach` events.
LATE_FETCH_PHASE = "late_fetch"
LATE_FETCHED = "late_fetched"


def late_fetch_written_seeds(
    ledger: RunLedger,
    written_surfaces: Iterable[str],
    caller: Caller | None,
    *,
    role: str = "architect_design",
    width: int = 5,
) -> list[str]:
    """Fetch the pages of every seed the pre-fetch's cap cut whose surface the design writes;
    return those seeds.

    The cap keeps the pre-fetch bounded before anyone knows what the design will touch; a design
    that then **writes** a truncated seed's surface was checked against no page for it
    (`changed_outside_pages`). Here, at the design gate, each such seed goes through the same writer
    as the pre-fetch (`_fetch_pages`: `_resolve_all`, the cache, the markers; one
    `blast_radius_prefetch` event per page with `late: true`). The stash gains the pages, their
    affected services and `late_fetched`, so the reach record that follows reads them; one
    `blast_radius`/`late_fetch` event names the seeds (and counts the pages that failed). Bounded by
    the truncated seeds; a seed already fetched late is not fetched again. Without a caller, a stash or a truncated seed the
    design writes: nothing, no event. Never raises.
    """
    try:
        stash = ledger.get(PREFETCH_KEY)
        if caller is None or not isinstance(stash, dict):
            return []
        already = [str(s) for s in stash.get(LATE_FETCHED) or []]
        written = {surface_of(str(s)) for s in written_surfaces} - {""}
        seeds = [
            seed
            for seed in dict.fromkeys(str(s) for s in stash.get("truncated_seeds") or [])
            if seed not in already and surface_of(seed) in written
        ]
        if not seeds:
            return []
        pages, affected, errors = _fetch_pages(
            ledger, seeds, caller, width, role=role, extra={"late": True}
        )
        # A seed whose pages all failed is not fetched: it stays named as cut, and a later gate
        # run may ask again.
        answered = {p["space_id"] for p in pages if p["state"] != "error"}
        seeds = [seed for seed in seeds if seed in answered]
        stash["pages"] = [
            *(stash.get("pages") or []),
            *(p for p in pages if p["space_id"] in answered),
        ]
        stash["affected"] = sorted({*(stash.get("affected") or []), *affected})
        stash[LATE_FETCHED] = [*already, *seeds]
        ledger[PREFETCH_KEY] = stash
        ledger[REACH_AFFECTED_KEY] = list(stash["affected"])
        append_trace(
            ledger,
            {
                "node": "blast_radius",
                "phase": LATE_FETCH_PHASE,
                "role": role,
                LATE_FETCHED: seeds,
                "pages": len(pages),
                "affected": sorted(affected),
                "errors": errors,
            },
        )
        return seeds
    except Exception:  # noqa: BLE001 - a convenience, like the pre-fetch; the gate goes on
        return []


def record_skipped(ledger: RunLedger, reason: str) -> None:
    """The one `done` event of a run that could not pre-fetch (no caller, no shared workspace)."""
    append_trace(
        ledger,
        {
            "node": PREFETCH_NODE,
            "phase": PHASE_DONE,
            "role": "req_gate",
            "seeds": 0,
            "pages": 0,
            "affected": [],
            "unresolved": [],
            "truncated_seeds": [],
            "errors": 0,
            "findings": [],
            "skipped": reason,
        },
    )


def prefetch_block(stash: Any) -> str:
    """The hand-off block every role reads, as one text: `prefetch_lines` joined; `""` when nothing
    was fetched."""
    return "\n".join(prefetch_lines(stash))


def _fetched_pages(stash: Any) -> list[dict[str, Any]]:
    """The stash's pages that were fetched, in order; `[]` for anything that is not a stash."""
    if not isinstance(stash, dict):
        return []
    return [
        p for p in (stash.get("pages") or []) if isinstance(p, dict) and p.get("state") != "error"
    ]


def _page_line(p: dict[str, Any]) -> str:
    """One fetched page as the hand-off notes list it: its path, its space and direction, the
    services its report names."""
    affected = ", ".join(p.get("affected_services") or []) or "none"
    truncated = " (truncated)" if p.get("truncated") else ""
    return f"- `{p.get('page')}` — {p.get('space_id')} {p.get('direction')}: affected {affected}{truncated}"


#: The shared directory the pre-fetched pages are under, as `shared_list` takes it.
PAGES_PREFIX = "blast_radius/"


def story_prefetch_lines(stash: Any, surfaces: Iterable[str]) -> tuple[list[str], dict[str, int]]:
    """The hand-off block of one fan-out child: the lines of the fetched pages
    whose space is one of `surfaces` - the surfaces the child's story names - then where the rest
    are listed; with it `{"pages_named", "pages_listed"}` for the child's `first_message` event.
    `([], {})` when nothing was fetched.

    Every page a child reads, and every space it asks `blast_radius_of` for, is of a surface its
    own story names, so only those pages are listed line by line. The run-wide sentences (the
    services affected across every page, the seeds past the cap) are the design's and stay out: a
    page's own line names the services its report reaches.
    """
    pages = _fetched_pages(stash)
    if not pages:
        return [], {}
    own = {s for s in surfaces if s}
    named = [p for p in pages if surface_of(str(p.get("space_id") or "")) in own]
    counts = {"pages_named": len(named), "pages_listed": len(pages)}
    where = (
        f'`shared_list("{PAGES_PREFIX}")` names them (`<space id>.<direction>.md`); open one '
        "only when an edit of yours reaches that space"
    )
    if not named:
        only = (
            f"{len(pages)} blast radius pages are already fetched for this run, none for a space "
            f"your story names: {where} - `blast_radius_of` returns it from the cache."
        )
        return [only], counts
    lines = [
        (
            "Blast radius pages already fetched for the spaces your story names (read the ones "
            "you edit with `shared_read` before planning; `blast_radius_of` returns them from the "
            "cache):"
        ),
        *(_page_line(p) for p in named),
    ]
    rest = len(pages) - len(named)
    if rest:
        lines.append(
            f"{rest} other page{'' if rest == 1 else 's'} of this run {'is' if rest == 1 else 'are'} "
            f"fetched too: {where}."
        )
    return lines, counts


def prefetch_lines(stash: Any) -> list[str]:
    """The hand-off block as lines — the lead sentence, one line per fetched page, the affected services
    once — for notes whose renderer collapses a paragraph to one line; `[]` when nothing was fetched.
    """
    pages = _fetched_pages(stash)
    if not pages:
        return []
    lines = [
        (
            "Blast radius pages already fetched for this run (read them with `shared_read` before "
            "designing or planning; `blast_radius_of` returns them from the cache):"
        )
    ]
    lines.extend(_page_line(p) for p in pages)
    # The seeds the cap cut, by name.
    # A seed the design gate fetched late has its page lines above.
    late = {str(s) for s in stash.get(LATE_FETCHED) or []}
    cut = [str(s) for s in stash.get("truncated_seeds") or [] if str(s) not in late]
    if cut:
        lines.append(
            f"Seeds past the cap, not fetched: {', '.join(cut)} — `blast_radius_of` fetches one "
            "on request."
        )
    affected_all = stash.get("affected") or []
    summary = ", ".join(affected_all) if affected_all else "none"
    lines.append(
        f"Affected services across them: {summary} — each appears in a story (`integration_points`, "
        "`writes_under`, an impact) or is dismissed by name in `blast_radius.summary` with a reason."
    )
    return lines
