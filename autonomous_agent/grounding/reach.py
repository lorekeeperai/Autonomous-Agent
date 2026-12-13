"""The reach check: the design — and then the merged plan — compared with what the pipeline fetched.

The pre-fetched pages name the services a change *reaches* through the call graph; the consumers lookup
names the surfaces that mention what the change *emits* — the
third direction. For every one of them the gate asks: does a story or a task name it (`covered`), does
`blast_radius.summary` dismiss it by name (`dismissed`), or did the design leave it out (`unaddressed`,
the finding `reach_unaddressed`)? And the other way round: is a `changed` component in a space no fetched
page covers (`changed_outside_pages` — the pre-fetch's gap, not the Architect's)? Findings, never a
refusal; pure and total over its inputs.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

from autonomous_agent.nodes.scope import surface_of

#: The `phase` of the gates' event under `node: blast_radius`, and the finding kinds.
REACH_PHASE = "reach"
REACH_UNADDRESSED = "reach_unaddressed"
CHANGED_OUTSIDE_PAGES = "changed_outside_pages"
#: Where a reached surface came from.
FROM_CONSUMERS = "consumers"
#: The ledger keys: the consumers map the design gate stashes, and the reach records by role.
CONSUMERS_KEY = "consumers"
REACH_KEY = "reach"


@dataclass(frozen=True)
class ReachRecord:
    """Every reached surface classified; the lists carry `(surface, source)` pairs."""

    affected: int = 0
    covered: list[dict[str, str]] = field(default_factory=list)
    dismissed: list[dict[str, str]] = field(default_factory=list)
    unaddressed: list[dict[str, str]] = field(default_factory=list)
    changed_outside_pages: list[str] = field(default_factory=list)
    findings: list[dict[str, str]] = field(default_factory=list)
    #: The truncated seeds the design gate fetched because a story writes them.
    late_fetched: list[str] = field(default_factory=list)
    #: The services of `dismissed` that the design gate's record dismissed and this artifact's own
    #: summary does not name, sorted; their rows carry `by: design`. Empty on a design.
    dismissed_by_design: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def dismissed_in(summary: str, services: Iterable[str]) -> set[str]:
    """The services the summary names — by surface name or full id, case-insensitively."""
    text = (summary or "").lower()
    out: set[str] = set()
    for service in services:
        name = surface_of(service).lower()
        if name and (name in text or service.lower() in text):
            out.add(service)
    return out


def _reached(stash: Any, consumers: Any) -> dict[str, str]:
    """`service -> source` (the page that named it, or `consumers`) over the pre-fetch stash's pages and
    the consumers event's surfaces; first source wins."""
    reached: dict[str, str] = {}
    pages = stash.get("pages") if isinstance(stash, Mapping) else None
    for page in pages if isinstance(pages, list) else []:
        if not isinstance(page, Mapping):
            continue
        for service in page.get("affected_services") or []:
            reached.setdefault(str(service), str(page.get("page", "")))
    named = {surface_of(s) for s in reached}
    for surface in consumers if isinstance(consumers, Mapping) else {}:
        # A consumer the pages already name (by space) is one reach, under the page's spelling.
        if surface_of(str(surface)) not in named:
            reached[str(surface)] = FROM_CONSUMERS
    return reached


def _covered_pages(stash: Any) -> set[str]:
    """The spaces a fetched page covers (seeds with at least one non-error page)."""
    pages = stash.get("pages") if isinstance(stash, Mapping) else None
    return {
        surface_of(str(page.get("space_id", "")))
        for page in (pages if isinstance(pages, list) else [])
        if isinstance(page, Mapping) and page.get("state") != "error"
    } - {""}


def reach_record(
    stash: Any,
    named_surfaces: Iterable[str],
    summary: str,
    changed: Iterable[str],
    *,
    consumers: Any = None,
    artifact: str = "design",
    dismissed_at_design: Iterable[str] = (),
) -> ReachRecord:
    """Classify every reached service against the surfaces the artifact names and its summary.

    `named_surfaces` are the design's (`scope.workspace_design_surfaces`) or the plan's; `changed` the artifact's
    `blast_radius.changed` ids; `consumers` the `consumers` event's surface map. `None` anywhere is "nothing".

    `dismissed_at_design` are the services the design gate's record dismissed:
    the plan's record carries them - a service among them that the plan neither names nor dismisses
    itself reads `dismissed` with `by: design`, never `unaddressed`. The Architect's decision stands
    for the Developers, whose merged summary has no reason to repeat it.
    """
    reached = _reached(stash, consumers)
    named = {surface_of(s) for s in named_surfaces} - {""}
    dismissed = dismissed_in(summary, reached)
    carried = {surface_of(str(s)) for s in dismissed_at_design} - {""}
    by_design: list[str] = []
    covered: list[dict[str, str]] = []
    dismissed_rows: list[dict[str, str]] = []
    unaddressed: list[dict[str, str]] = []
    for service, source in reached.items():
        row = {"service": service, "source": source}
        if surface_of(service) in named:
            covered.append(row)
        elif service in dismissed:
            dismissed_rows.append(row)
        elif surface_of(service) in carried:
            dismissed_rows.append({**row, "by": "design"})
            by_design.append(service)
        else:
            unaddressed.append(row)
    pages_cover = _covered_pages(stash)
    outside = (
        sorted({c for c in changed if surface_of(str(c)) and surface_of(str(c)) not in pages_cover})
        if pages_cover
        else []
    )
    findings: list[dict[str, str]] = []
    if unaddressed:
        findings.append(
            {
                "kind": REACH_UNADDRESSED,
                "text": f"the pages named {len(unaddressed)} service(s) the {artifact} left unaddressed — "
                + ", ".join(f"{r['service']} ({r['source']})" for r in unaddressed)
                + ": not named by a story or task, not dismissed in `blast_radius.summary`",
            }
        )
    if outside:
        findings.append(
            {
                "kind": CHANGED_OUTSIDE_PAGES,
                "text": f"{len(outside)} changed component(s) in a space no fetched page covers — "
                + ", ".join(outside)
                + ": a seed the pre-fetch missed, reported as its gap",
            }
        )
    return ReachRecord(
        affected=len(reached),
        covered=covered,
        dismissed=dismissed_rows,
        unaddressed=unaddressed,
        changed_outside_pages=outside,
        findings=findings,
        late_fetched=[
            str(s)
            for s in (stash.get("late_fetched") if isinstance(stash, Mapping) else None) or []
        ],
        dismissed_by_design=sorted(by_design),
    )


def reach_event(role: str, record: ReachRecord) -> dict[str, Any]:
    """The gate's `reach` trace event: counts, the lists and the findings."""
    return {
        "node": "blast_radius",
        "phase": REACH_PHASE,
        "role": role,
        "affected": record.affected,
        "covered": record.covered,
        "dismissed": record.dismissed,
        "unaddressed": record.unaddressed,
        "changed_outside_pages": record.changed_outside_pages,
        "findings": record.findings,
        "late_fetched": record.late_fetched,
        # The dismissals carried from the design gate's record (`[]` on the design's own).
        "dismissed_by_design": record.dismissed_by_design,
    }


def design_dismissals(ledger: Any) -> list[str]:
    """The services the design gate's stashed record dismissed, in its order; `[]` without
    one or on another shape - never raises."""
    record = stashed_reach(ledger, "architect_design") or {}
    rows = record.get("dismissed")
    return [
        str(r["service"])
        for r in (rows if isinstance(rows, list) else [])
        if isinstance(r, Mapping) and r.get("service")
    ]


def stashed_reach(ledger: Mapping[str, Any], role: str) -> dict[str, Any] | None:
    """The reach record a gate stashed for `role`, or `None` — never raises on the ledger's shape."""
    stash = ledger.get(REACH_KEY) if isinstance(ledger, Mapping) else None
    record = stash.get(role) if isinstance(stash, Mapping) else None
    return dict(record) if isinstance(record, Mapping) else None


def reach_line(record: Mapping[str, Any] | None) -> str:
    """One `status.md` line: `affected n · covered n · dismissed n · unaddressed n` (`not recorded`)."""
    if not isinstance(record, Mapping):
        return "not recorded"
    counts = {
        k: (len(v) if isinstance(v, list) else v)
        for k, v in record.items()
        if k in ("covered", "dismissed", "unaddressed")
    }
    return (
        f"affected {record.get('affected', 0)} · covered {counts.get('covered', 0)} · "
        f"dismissed {counts.get('dismissed', 0)} · unaddressed {counts.get('unaddressed', 0)}"
    )
