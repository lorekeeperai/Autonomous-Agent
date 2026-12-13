"""Scope resolution against the estate — the record.

The Business agent resolves the ask's plain words ("staff", "history", "a message") as structured
`ScopeTerm`s looked up in the estate, because an exclusion made there is inherited by every later
stage; this module turns the terms into the record the gates write and `status.md` renders:

* `scope_record(requirement_set, ask)` — the Business layer's counts and findings
  (`scope_excluded_with_surface`, `scope_unresolved`, `scope_unlooked`, `scope_term_oversize`, and the
  caveated heuristic `scope_term_missing` over the ask);
* `surface_of` / `story_surfaces` / `design_surfaces` — one definition of a *surface* (a space name, a
  repository, a module) shared by the two gates, the FLOW and the tests;
* `design_scope_findings(stash, design)` — the Architect-layer cross-check (`scope_excluded_touched`,
  `scope_in_scope_untouched`, `scope_in_scope_unwritten`).

Everything here is pure and total: findings, never refusals, and nothing raises on a shape it does not
know (the record is a convenience; a paid run must never be lost to it).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from autonomous_agent.contracts import (
    SCOPE_EVIDENCE_MAX_ITEMS,
    SCOPE_REASON_MAX_CHARS,
    SCOPE_TERM_MAX_CHARS,
    Design,
    RequirementSet,
    UserStory,
)
from autonomous_agent.ledger import RUN_INPUT_DOCUMENT, RunLedger, prompt_from_document

#: The ledger key the requirements gate stashes the record under, and the `phase` of both gates' events.
SCOPE_KEY = "scope"
PHASE_SCOPE = "scope"

#: The finding kinds. The Business layer's (recorded by `req_gate`):
SCOPE_EXCLUDED_WITH_SURFACE = "scope_excluded_with_surface"
SCOPE_UNRESOLVED = "scope_unresolved"
SCOPE_UNLOOKED = "scope_unlooked"
SCOPE_TERM_OVERSIZE = "scope_term_oversize"
SCOPE_TERM_MISSING = "scope_term_missing"
#: An exclusion the agent assumed although the estate holds a surface for it, and a `basis: ask`
#: exclusion whose quote the ask lacks.
SCOPE_ASSUMED_EXCLUSION = "scope_assumed_exclusion"
SCOPE_BASIS_QUOTE_MISSING = "scope_basis_quote_missing"
#: The Architect's page of assumed exclusions, run-relative under `shared/` (written only with one).
ASSUMED_EXCLUSIONS_PAGE = "scope/assumed_exclusions.md"
#: `design_gate`'s event of the Architect's decisions on them.
ASSUMED_EXCLUSION_PHASE = "assumed_exclusion"
#: The Architect layer's (recorded by `design_gate`):
SCOPE_EXCLUDED_TOUCHED = "scope_excluded_touched"
SCOPE_IN_SCOPE_UNTOUCHED = "scope_in_scope_untouched"
#: An in-scope surface a story names (integration point) but no story writes (`writes_under`) -
#: reached through its existing routes.
SCOPE_IN_SCOPE_UNWRITTEN = "scope_in_scope_unwritten"
#: `design_gate`'s event of those surfaces with the Architect's stated decision on each.
UNWRITTEN_PHASE = "unwritten"

#: What the Architect's sketch is asked about, once - an in-scope surface no story writes and no
#: decision names, and a `reused` decision whose reason cites no component id of the route. The
#: Architect's event of that re-ask, and the ledger flag.
UNWRITTEN_UNDECIDED = "unwritten_undecided"
REUSED_WITHOUT_EVIDENCE = "reused_without_evidence"
SCOPE_REASK_PHASE = "scope_reask"
SCOPE_DESIGN_REASKED_KEY = "scope_design_reasked"
#: How many issues the re-ask quotes - keeps it within 120 words (`shape.REASK_FINDINGS_MAX`'s rule).
SCOPE_REASK_ISSUES_MAX = 4
#: The extra Architect turns a design's scope may cost - the re-ask, then one
#: refusal of an answer that still neither writes nor decides a surface the re-ask named.
SCOPE_REASK_ROUNDS_MAX = 2
#: A Lorekeeper component id inside a sentence (`contracts.COMPONENT_ID_RE`, unanchored).
_COMPONENT_ID_IN_TEXT = re.compile(r"[\w.\-]+@[\w.\-/]+::\S+")

#: Generic nouns an ask uses for an actor, a surface or a channel. A noun present in the ask and in no
#: term is the `scope_term_missing` heuristic — report, never refuse; the finding says it is a heuristic.
GENERIC_SCOPE_NOUNS: tuple[str, ...] = (
    "staff",
    "operator",
    "user",
    "admin",
    "customer",
    "bank",
    "message",
    "notification",
    "history",
    "report",
    "audit",
    "dashboard",
    "screen",
)


@dataclass(frozen=True)
class Finding:
    """One finding: its kind and one sentence a reader of `status.md` or the FLOW can act on."""

    kind: str
    text: str

    def as_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class ScopeRecord:
    """The Business layer's record: every term with its requirement id, the counts, the findings."""

    terms: list[dict[str, Any]] = field(default_factory=list)
    counts: dict[str, dict[str, int]] = field(default_factory=dict)
    findings: list[Finding] = field(default_factory=list)
    #: `"<requirement> <term>"` for every term the Business run's one re-ask named.
    reasked_terms: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "terms": list(self.terms),
            "counts": {k: dict(v) for k, v in self.counts.items()},
            "findings": [f.as_dict() for f in self.findings],
            "reasked_terms": list(self.reasked_terms),
        }


def _word_present(noun: str, text: str) -> bool:
    return re.search(rf"\b{re.escape(noun)}(?:s|'s|s')?\b", text, flags=re.IGNORECASE) is not None


def scope_record(requirement_set: RequirementSet, ask: str) -> ScopeRecord:
    """The record of a validated set's terms against the ask it was written from. Pure, never raises."""
    terms: list[dict[str, Any]] = []
    findings: list[Finding] = []
    by_kind: Counter[str] = Counter()
    by_resolution: Counter[str] = Counter()
    for req in requirement_set.requirements:
        for t in req.scope_terms:
            terms.append(
                {
                    "requirement": req.id,
                    "assumption": req.assumption or "",
                    **t.model_dump(mode="json"),
                }
            )
            by_kind[t.kind] += 1
            by_resolution[t.resolution] += 1
            label = f"{req.id} '{t.term}' ({t.kind})"
            if t.resolution == "excluded" and t.evidence:
                findings.append(
                    Finding(
                        SCOPE_EXCLUDED_WITH_SURFACE,
                        f"{label} is excluded although the estate holds a surface for it — "
                        f"{', '.join(t.evidence)}: {t.reason or 'no reason recorded'}",
                    )
                )
            if t.resolution == "excluded" and t.evidence and t.basis == "assumption":
                findings.append(
                    Finding(
                        SCOPE_ASSUMED_EXCLUSION,
                        f"{label} is excluded on an assumption, not on the ask's words"
                        + (f" (it answers '{t.ask_phrase}')" if t.ask_phrase else "")
                        + f"; the estate holds {', '.join(t.evidence)} - the Architect decides",
                    )
                )
            if t.resolution == "excluded" and t.basis == "ask" and ask.strip():
                from autonomous_agent.scope_basis import in_ask

                if not in_ask(t.basis_quote, ask):
                    findings.append(
                        Finding(
                            SCOPE_BASIS_QUOTE_MISSING,
                            f"{label} is excluded on the ask's words, but the ask does not contain "
                            f"'{t.basis_quote}'",
                        )
                    )
            if t.resolution == "excluded" and not t.evidence:
                findings.append(
                    Finding(
                        SCOPE_UNLOOKED,
                        f"{label} is excluded with no evidence: assumed, not looked up",
                    )
                )
            elif t.resolution == "undecided":
                findings.append(
                    Finding(SCOPE_UNRESOLVED, f"{label} is undecided: the lookup settled nothing")
                )
            oversize = []
            if len(t.term) > SCOPE_TERM_MAX_CHARS:
                oversize.append(f"term {len(t.term)} > {SCOPE_TERM_MAX_CHARS}")
            if len(t.evidence) > SCOPE_EVIDENCE_MAX_ITEMS:
                oversize.append(f"evidence {len(t.evidence)} > {SCOPE_EVIDENCE_MAX_ITEMS}")
            if len(t.reason) > SCOPE_REASON_MAX_CHARS:
                oversize.append(f"reason {len(t.reason)} > {SCOPE_REASON_MAX_CHARS}")
            if oversize:
                findings.append(Finding(SCOPE_TERM_OVERSIZE, f"{label}: {'; '.join(oversize)}"))
    if ask.strip():
        named = " ".join(str(t["term"]) for t in terms).lower()
        missing = [
            noun
            for noun in GENERIC_SCOPE_NOUNS
            if _word_present(noun, ask) and not _word_present(noun, named)
        ]
        if missing:
            findings.append(
                Finding(
                    SCOPE_TERM_MISSING,
                    "heuristic — generic nouns of the ask that no scope term names: "
                    + ", ".join(missing)
                    + " (a word match over a small list; report, do not refuse)",
                )
            )
    counts = {"by_kind": dict(by_kind), "by_resolution": dict(by_resolution)}
    return ScopeRecord(
        terms=terms,
        counts=counts if terms else {},
        findings=findings,
        reasked_terms=list(getattr(requirement_set, "scope_reasked", None) or []),
    )


def assumed_exclusions(stash: Any) -> list[dict[str, Any]]:
    """Every term the stash records as excluded on an assumption with a surface, in record order: the
    requirement, the term, its surfaces, the ask phrase, the Business reason, whether it was re-asked.
    `[]` for a stash without such terms or of an unknown shape."""
    reasked = set(stash.get("reasked_terms") or []) if isinstance(stash, Mapping) else set()
    out: list[dict[str, Any]] = []
    for t in _stashed_terms(stash):
        if t.get("resolution") != "excluded" or t.get("basis") != "assumption":
            continue
        surfaces = list(dict.fromkeys(s for s in (surface_of(e) for e in _evidence(t)) if s))
        if not surfaces:
            continue
        requirement, term = str(t.get("requirement", "?")), str(t.get("term", ""))
        out.append(
            {
                "requirement": requirement,
                "term": term,
                "surfaces": surfaces,
                "ask_phrase": str(t.get("ask_phrase") or ""),
                "reason": str(t.get("reason") or ""),
                "reasked": f"{requirement} {term}" in reasked,
            }
        )
    return out


def assumed_exclusions_page(items: Sequence[Mapping[str, Any]]) -> str:
    """The Architect's page: one section per assumed exclusion and what is asked of the design."""
    lines = [
        "# Assumed exclusions",
        "",
        (
            "The Business Agent excluded these on an assumption, not on the ask's words, although the estate "
            "holds a surface for each. Decide each one: keep the exclusion or reverse it (a story reaches the "
            "surface), and record it in the design's `scope_decisions` as `kept` or `reversed` with a reason."
        ),
    ]
    for item in items:
        lines += [
            "",
            f"## {item.get('requirement', '?')} — {item.get('term', '')}",
            f"- Surfaces: {', '.join(str(s) for s in item.get('surfaces') or []) or 'none'}",
            f"- The ask's words it answers: {item.get('ask_phrase') or 'not named'}",
            f"- Business reason: {item.get('reason') or 'none recorded'}",
            f"- Re-asked once: {'yes' if item.get('reasked') else 'no'}",
        ]
    return "\n".join(lines) + "\n"


def ask_text(ledger: RunLedger) -> str:
    """The verbatim ask out of the run's `prompt.md`, or `""` — never raises."""
    try:
        text = (Path(ledger["run_dir"]) / RUN_INPUT_DOCUMENT).read_text(encoding="utf-8")
    except Exception:  # noqa: BLE001 - a missing or unreadable document is "no ask", not a failure
        return ""
    return prompt_from_document(text) or ""


# --- surfaces -------------------------------------------------------------------------------------


def surface_of(text: str) -> str:
    """The surface a Lorekeeper id, a space id, a workspace path or a service name belongs to.

    `space@branch::component` → `space`; `space@branch` → `space`; `scratch/<repo>/…` → `<repo>`;
    `<module>/…` → `<module>`; anything else as written, stripped.
    """
    value = (text or "").strip()
    if not value:
        return ""
    if "::" in value:
        value = value.split("::", 1)[0]
    if "/" in value and " " not in value:
        segments = [s for s in value.split("/") if s]
        if not segments:
            return ""
        if segments[0] == "scratch" and len(segments) > 1:
            return segments[1]
        value = segments[0]
    if "@" in value and " " not in value:
        value = value.split("@", 1)[0]
    return value


#: What joins two surface names in one string: a slash between spaces, or a comma.
#: A path's slash has no space around it and is not one.
_SURFACE_JOIN = re.compile(r"\s+/\s+|\s*,\s*")


def joined_surfaces(text: str, known: Iterable[str]) -> list[str]:
    """The surfaces one name stands for: `a-service / b-service` or `a-service,
    b-service` is both, in order and once each, **when every part is a surface `known` names** - a
    term's evidence, an integration point or a write path naming it on its own. Anything else is
    `[surface_of(text)]` (a path, a component id, a signature's argument list, a name
    beside a remark), and `[]` for an empty name. Pure."""
    whole = surface_of(text)
    parts = [p for p in _SURFACE_JOIN.split((text or "").strip()) if p]
    if len(parts) > 1:
        names = set(known)
        halves = [surface_of(p) for p in parts]
        if all(h and h in names for h in halves):
            return list(dict.fromkeys(halves))
    return [whole] if whole else []


def _named_alone(texts: Iterable[str]) -> set[str]:
    """The surfaces of the names that join nothing - what a joined name's parts are checked against."""
    return {surface_of(t) for t in texts if not _SURFACE_JOIN.search((t or "").strip())} - {""}


def multirepo_start_repository(workspace: str | None) -> str | None:
    """The start repository of a members root (`<start>/` + `scratch/<repo>/`, the root not a
    repository): its one direct child holding `.git` outside `scratch/` and hidden directories. `None`
    for a workspace that is itself a repository, has no such child or several, or cannot be read
    (`prefetch.start_repository_name`'s reading). Never raises."""
    if not workspace:
        return None
    try:
        root = Path(workspace)
        if not root.is_dir() or (root / ".git").exists():
            return None
        repos = [
            child.name
            for child in root.iterdir()
            if child.is_dir()
            and child.name != "scratch"
            and not child.name.startswith(".")
            and (child / ".git").exists()
        ]
    except OSError:
        return None
    return repos[0] if len(repos) == 1 else None


def write_surface(path: str, start_repo: str | None = None, known: Iterable[str] = ()) -> str:
    """The surface a `writes_under` path belongs to. Without a start repository
    (a workspace that is one repository) `surface_of(path)`. On a members root: `scratch/
    <repo>/…` is `<repo>`; a path whose first segment is the start repository or a `known` surface (one
    the terms or the stories' integration points name) is that surface; any other path is relative to
    the start repository and is its."""
    if not start_repo:
        return surface_of(path)
    segments = [s for s in (path or "").strip().split("/") if s and s != "."]
    if not segments:
        return start_repo if (path or "").strip() else ""
    if segments[0] == "scratch":
        return segments[1] if len(segments) > 1 else ""
    if segments[0] == start_repo or segments[0] in set(known):
        return segments[0]
    return start_repo


def story_surfaces(
    story: UserStory,
    start_repo: str | None = None,
    known: Iterable[str] = (),
    named: Iterable[str] | None = None,
) -> set[str]:
    """The surfaces a story names: integration points (service and evidence) and `writes_under`.
    A `service` joining two surfaces `named` holds (`known` when absent) is both."""
    surfaces: set[str] = set()
    names = set(known) if named is None else set(named)
    for point in story.integration_points:
        surfaces.update(joined_surfaces(point.service, names))
        surfaces.add(surface_of(point.evidence))
    for path in story.writes_under:
        surfaces.add(write_surface(path, start_repo, known))
    surfaces.discard("")
    return surfaces


def design_surfaces(
    design: Design, start_repo: str | None = None, known: Iterable[str] | None = None
) -> dict[str, set[str]]:
    """`surface -> story ids` over every story of the design and its blast-radius impacts.
    `start_repo` / `known` resolve the write paths (`write_surface`)."""
    names = set(_story_calls(design)) if known is None else set(known)
    # What a joined `service` is split against - the names above and the design's own.
    named = names | _design_names(design)
    out: dict[str, set[str]] = {}
    for story in design.stories:
        for surface in story_surfaces(story, start_repo, names, named):
            out.setdefault(surface, set()).add(story.id)
    for impact in design.blast_radius.impacts:
        for surface in joined_surfaces(impact.service, named) or [surface_of(impact.component)]:
            if surface:
                out.setdefault(surface, set()).add(impact.repaired_by)
    return out


def workspace_design_surfaces(
    design: Design, workspace: str | None, stash: Any = None
) -> dict[str, set[str]]:
    """`design_surfaces` as the run's workspace reads them: on a members root
    (`multirepo_start_repository`) a write path without a repository prefix is the start
    repository's, and one whose first segment a stashed term or an integration point names is that
    surface's (`write_surface`). A workspace that is one repository, or none: `design_surfaces
    (design)`. The one reading for every gate that asks what a design touches - the
    consumers' own surfaces, the single-surface check, the reach records of the design and the plan.
    """
    return start_design_surfaces(design, multirepo_start_repository(workspace), stash)


def start_design_surfaces(
    design: Design, start_repo: str | None, stash: Any = None
) -> dict[str, set[str]]:
    """`workspace_design_surfaces` for a start repository already known (a process without the
    workspace is handed the host's): `design_surfaces(design)` without one, else the members-root
    reading."""
    if start_repo is None:
        return design_surfaces(design)
    return design_surfaces(design, start_repo, _known_surfaces(stash, design))


def story_writes(
    design: Design, start_repo: str | None = None, known: Iterable[str] | None = None
) -> dict[str, set[str]]:
    """`surface -> story ids` over the stories' `writes_under` only: what the design changes.
    `start_repo` / `known` resolve the paths (`write_surface`)."""
    names = set(_story_calls(design)) if known is None else set(known)
    out: dict[str, set[str]] = {}
    for story in design.stories:
        for path in story.writes_under:
            surface = write_surface(path, start_repo, names)
            if surface:
                out.setdefault(surface, set()).add(story.id)
    return out


def _design_names(design: Design) -> set[str]:
    """The surfaces a design names on their own: its integration points' evidence and
    unjoined services, its write paths, its impacts' components."""
    names = _named_alone(p.service for s in design.stories for p in s.integration_points)
    names |= {surface_of(p.evidence) for s in design.stories for p in s.integration_points}
    names |= {surface_of(path) for s in design.stories for path in s.writes_under}
    names |= {surface_of(i.component) for i in design.blast_radius.impacts}
    return names - {""}


def _story_calls(design: Design, known: Iterable[str] = ()) -> dict[str, set[str]]:
    """`surface -> story ids` over the stories' integration points (service and evidence). A
    `service` joining two surfaces the design or `known` names is both."""
    names = _design_names(design) | set(known)
    out: dict[str, set[str]] = {}
    for story in design.stories:
        for point in story.integration_points:
            surfaces = {*joined_surfaces(point.service, names), surface_of(point.evidence)}
            for surface in surfaces - {""}:
                out.setdefault(surface, set()).add(story.id)
    return out


def _known_surfaces(stash: Any, design: Design) -> set[str]:
    """The surfaces the stashed terms and the stories' integration points name."""
    terms = set(term_surfaces(stash))
    return terms | set(_story_calls(design, terms))


def unwritten_rows(
    stash: Any,
    writes: Iterable[Iterable[str]],
    calls: Mapping[str, Iterable[str]] | None = None,
    start_repo: str | None = None,
    known: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    """Every surface an `in_scope` term cites that no story writes, sorted by surface: `{surface, terms,
    stories}` - the terms citing it in record order, the stories that call it (`calls`, `surface ->
    story ids`; `[]` when none does). **The one list** behind the sketch's re-ask
    (`sketch_scope_issues`), the `scope_in_scope_unwritten` finding and the gate's `unwritten` event,
    so the three count the same thing. `writes` is one path list per story; `known`
    resolves the paths (`write_surface`; the terms' surfaces when absent). `[]` on an unknown shape.
    Pure, never raises."""
    names = set(term_surfaces(stash)) if known is None else set(known)
    written = {write_surface(str(p), start_repo, names) for paths in writes for p in paths} - {""}
    rows: dict[str, dict[str, Any]] = {}
    for t in _stashed_terms(stash):
        if t.get("resolution") != "in_scope":
            continue
        for surface in sorted({surface_of(e) for e in _evidence(t)} - {""} - written):
            row = rows.setdefault(
                surface,
                {
                    "surface": surface,
                    "terms": [],
                    "stories": sorted((calls or {}).get(surface, ())),
                },
            )
            term = str(t.get("term", ""))
            if term not in row["terms"]:
                row["terms"].append(term)
    return [rows[s] for s in sorted(rows)]


def in_scope_unwritten(
    stash: Any, design: Design, start_repo: str | None = None
) -> list[dict[str, Any]]:
    """`unwritten_rows` of a design: every surface an `in_scope` term cites that no story writes, with
    the stories that call it. A surface no story calls is listed too, with no stories.
    """
    return unwritten_rows(
        stash,
        [story.writes_under for story in design.stories],
        _story_calls(design),
        start_repo,
        _known_surfaces(stash, design),
    )


def _stashed_terms(stash: Any) -> list[Mapping[str, Any]]:
    if not isinstance(stash, Mapping):
        return []
    terms = stash.get("terms")
    held = [t for t in terms if isinstance(t, Mapping)] if isinstance(terms, list) else []
    # An evidence entry joining two surfaces other entries name is both.
    names = _named_alone(e for t in held for e in _evidence(t))
    return [_with_split_evidence(t, names) for t in held]


def _with_split_evidence(term: Mapping[str, Any], names: set[str]) -> Mapping[str, Any]:
    """`term`, its evidence entries that join known surfaces replaced by those surfaces;
    the term itself when none does."""
    evidence = _evidence(term)
    split: list[str] = []
    for entry in evidence:
        parts = joined_surfaces(entry, names)
        split.extend(parts if len(parts) > 1 else [entry])
    return term if split == evidence else {**term, "evidence": split}


def in_scope_surfaces(stash: Any) -> list[str]:
    """The surfaces of every `in_scope` term with evidence, sorted — the line the children's note carries."""
    out: set[str] = set()
    for t in _stashed_terms(stash):
        if t.get("resolution") == "in_scope":
            out.update(surface_of(str(e)) for e in _evidence(t))
    out.discard("")
    return sorted(out)


def _evidence(term: Mapping[str, Any]) -> Iterable[str]:
    evidence = term.get("evidence")
    return [str(e) for e in evidence] if isinstance(evidence, list) else []


def design_scope_findings(
    stash: Any, design: Design, start_repo: str | None = None
) -> list[Finding]:
    """The Architect-layer cross-check of a design against the stashed terms. Pure, never raises.
    `start_repo` is the members root's start repository, `None` on a single repository."""
    findings: list[Finding] = []
    surfaces = design_surfaces(design, start_repo, _known_surfaces(stash, design))
    # A surface an in-scope term cites is the design's to change; an excluded term
    # citing it too is not overridden by a story that reaches it.
    shared = set(in_scope_surfaces(stash))
    for t in _stashed_terms(stash):
        label = f"{t.get('requirement', '?')} '{t.get('term', '')}' ({t.get('kind', '')})"
        evidence_surfaces = sorted({surface_of(e) for e in _evidence(t)} - {""})
        if not evidence_surfaces:
            continue
        if t.get("resolution") == "excluded":
            for surface in evidence_surfaces:
                if surface in shared:
                    continue
                stories = surfaces.get(surface)
                if stories:
                    findings.append(
                        Finding(
                            SCOPE_EXCLUDED_TOUCHED,
                            f"{label} was excluded by the Business Agent, yet {', '.join(sorted(stories))} "
                            f"reach {surface}: the Architect overrode the exclusion — say so in the Overview",
                        )
                    )
        elif t.get("resolution") == "in_scope":
            untouched = [s for s in evidence_surfaces if s not in surfaces]
            if untouched and len(untouched) == len(evidence_surfaces):
                findings.append(
                    Finding(
                        SCOPE_IN_SCOPE_UNTOUCHED,
                        f"{label} is in scope with evidence, yet no story names "
                        f"{', '.join(untouched)}: the quiet narrowing — a fact to read beside recall",
                    )
                )
    # One finding per in-scope term whose surfaces no story writes. A surface no story calls is
    # named too, unless the term was just reported untouched.
    untouched_terms = {
        str(t.get("term", ""))
        for t in _stashed_terms(stash)
        if t.get("resolution") == "in_scope"
        and (cited := {surface_of(e) for e in _evidence(t)} - {""})
        and not cited & set(surfaces)
    }
    by_term: dict[str, list[dict[str, Any]]] = {}
    for row in in_scope_unwritten(stash, design, start_repo):
        for term in row["terms"]:
            by_term.setdefault(term, []).append(row)
    for t in _stashed_terms(stash):
        term = str(t.get("term", ""))
        rows = by_term.pop(term, None) if t.get("resolution") == "in_scope" else None
        if not rows or term in untouched_terms:
            continue
        label = f"{t.get('requirement', '?')} '{term}' ({t.get('kind', '')})"
        called = [r for r in rows if r["stories"]]
        reached = "; ".join(
            (
                f"{r['surface']} by {', '.join(r['stories'])}"
                if r["stories"]
                else f"{r['surface']} (no story calls it)"
            )
            for r in rows
        )
        findings.append(
            Finding(
                SCOPE_IN_SCOPE_UNWRITTEN,
                f"{label} is in scope, yet no story writes its surface — "
                f"{'called through its existing routes: ' if called else ''}{reached}; "
                "a fact to read beside recall",
            )
        )
    return findings


@dataclass(frozen=True)
class ScopeIssue:
    """One thing the sketch is asked about: its kind, the surface, the first term citing it."""

    kind: str
    surface: str
    term: str

    def as_dict(self) -> dict[str, str]:
        return asdict(self)


def _norm_term(term: str) -> str:
    return " ".join(str(term).lower().split())


def sketch_scope_issues(
    stash: Any,
    writes: Iterable[Iterable[str]],
    decisions: Iterable[Any],
    start_repo: str | None = None,
) -> list[ScopeIssue]:
    """The Architect's sketch against the stashed terms, sorted by surface: every
    surface an `in_scope` term cites that no story's `writes_under` (`writes`, one list per story)
    names, when no `scope_decisions` entry names one of its terms (`unwritten_undecided`) or the entry
    is `reused` and its reason cites no component id - no evidence that the route already does what
    the term says (`reused_without_evidence`). `kept`, `reversed` and an evidenced `reused` ask
    nothing. Pure, never raises."""
    # The one list of unwritten in-scope surfaces (`unwritten_rows`).
    return _issues_of(unwritten_rows(stash, writes, None, start_repo), decisions)


def open_surfaces(stash: Any, design: Design, start_repo: str | None = None) -> list[str]:
    """The surfaces of `in_scope_unwritten(design)` that no `scope_decisions` entry names either -
    still neither written nor decided: what the `unwritten` event records as `open`."""
    rows = in_scope_unwritten(stash, design, start_repo)
    decisions = getattr(design, "scope_decisions", None) or []
    return [i.surface for i in _issues_of(rows, decisions) if i.kind == UNWRITTEN_UNDECIDED]


def _issues_of(rows: Iterable[Mapping[str, Any]], decisions: Iterable[Any]) -> list[ScopeIssue]:
    stated = {_norm_term(getattr(d, "term", "")): d for d in decisions or ()}
    issues: list[ScopeIssue] = []
    for row in rows:
        surface, terms = row["surface"], row["terms"]
        decided = next((t for t in terms if _norm_term(t) in stated), None)
        if decided is None:
            issues.append(ScopeIssue(UNWRITTEN_UNDECIDED, surface, terms[0]))
            continue
        decision = stated[_norm_term(decided)]
        reason = str(getattr(decision, "reason", "") or "")
        if getattr(decision, "decision", "") == "reused" and not _COMPONENT_ID_IN_TEXT.search(
            reason
        ):
            issues.append(ScopeIssue(REUSED_WITHOUT_EVIDENCE, surface, decided))
    return issues


def scope_resolution(
    issues: Sequence[ScopeIssue], left: Sequence[ScopeIssue], unwritten: Iterable[str]
) -> dict[str, int]:
    """How one re-ask round's issues ended: `left` - the answer still carries
    the issue; `by_story` - a story of the answer writes the surface; `by_decision` - neither, so a
    stated `scope_decisions` entry settled it and the surface stays unwritten (`unwritten` is the
    answer's unwritten in-scope surfaces, whatever its decisions). Pure, never raises."""
    still = {issue.surface for issue in left}
    unwritten_now = set(unwritten)
    counts = {"by_story": 0, "by_decision": 0, "left": 0}
    for surface in {issue.surface for issue in issues}:
        if surface in still:
            counts["left"] += 1
        elif surface in unwritten_now:
            counts["by_decision"] += 1
        else:
            counts["by_story"] += 1
    return counts


def scope_refusal_prompt(issues: Sequence[ScopeIssue]) -> str:
    """The one refusal of a re-asked sketch that still neither writes nor decides surfaces the re-ask
    named: the surfaces, and the entry asked for each. At most 120 words; the
    next sketch is taken as it is."""
    lines = [
        "Refused: the corrected sketch still neither writes nor decides these in-scope surfaces:"
    ]
    lines += [f"- {i.surface} ('{i.term}')" for i in issues[:SCOPE_REASK_ISSUES_MAX]]
    if len(issues) > SCOPE_REASK_ISSUES_MAX:
        lines.append(f"- (+{len(issues) - SCOPE_REASK_ISSUES_MAX} more)")
    lines += [
        (
            "Add one `scope_decisions` entry per surface, naming its term: `kept` with the ask's "
            "words, or `reused` with the route and the component id that already does it - or give "
            "a story a `writes_under` path in it."
        ),
        "This is the last ask: the next sketch is taken as it is and what it leaves is recorded.",
    ]
    return "\n".join(lines)


def scope_reask_prompt(issues: Sequence[ScopeIssue]) -> str:
    """The one re-ask of the sketch on its scope: the issues, the three ways to settle one.
    At most 120 words; the next sketch is taken whatever it says."""
    lines = ["The sketch leaves in-scope surfaces open:"]
    for issue in issues[:SCOPE_REASK_ISSUES_MAX]:
        if issue.kind == UNWRITTEN_UNDECIDED:
            lines.append(f"- {issue.surface} ('{issue.term}'): no story writes it, no decision")
        else:
            lines.append(f"- {issue.surface} ('{issue.term}'): `reused` cites no component id")
    if len(issues) > SCOPE_REASK_ISSUES_MAX:
        lines.append(f"- (+{len(issues) - SCOPE_REASK_ISSUES_MAX} more)")
    lines += [
        (
            "For each: a story writes it (`writes_under`), or `scope_decisions` says `reused` with "
            "the route and the component id showing it already does what the term asks, or `kept` "
            "with the ask's words."
        ),
        "This is asked once. Call the sketch tool again with the corrected sketch.",
    ]
    return "\n".join(lines)


def decision_counts(decisions: Iterable[Any]) -> dict[str, int]:
    """`{"kept", "reversed", "reused"}` counted over a design's `scope_decisions`."""
    counts = {"kept": 0, "reversed": 0, "reused": 0}
    for d in decisions or ():
        word = str(getattr(d, "decision", ""))
        if word in counts:
            counts[word] += 1
    return counts


def term_surfaces(stash: Any) -> dict[str, list[Mapping[str, Any]]]:
    """`surface -> the stashed terms whose evidence names it` (every resolution), for the single-surface
    finding's quotation of the Business Agent's own words."""
    out: dict[str, list[Mapping[str, Any]]] = {}
    for t in _stashed_terms(stash):
        for surface in {surface_of(e) for e in _evidence(t)} - {""}:
            out.setdefault(surface, []).append(t)
    return out


def scope_event(node: str, *, findings: Sequence[Finding], **fields: Any) -> dict[str, Any]:
    """The `scope` trace event of either gate: `node`, `phase`, the caller's fields, the findings."""
    return {
        "node": node,
        "phase": PHASE_SCOPE,
        **fields,
        "findings": [f.as_dict() for f in findings],
    }


def assumed_exclusion_event(
    stash: Any, design: Design, start_repo: str | None = None
) -> dict[str, Any] | None:
    """`design_gate`'s record of every assumed exclusion: what the Architect stated
    in `scope_decisions` (`kept` | `reversed` | `none`) beside what the design does (`reversed` when a
    story reaches one of the term's surfaces, else `kept`). `None` when there is none. Pure, never raises.
    A surface an in-scope term cites too is the design's to change and does not read as a
    reversal; `start_repo` resolves the write paths.
    """
    items = assumed_exclusions(stash)
    if not items:
        return None
    surfaces = design_surfaces(design, start_repo, _known_surfaces(stash, design))
    shared = set(in_scope_surfaces(stash))
    stated = _decisions_by_term(design)
    rows = []
    for item in items:
        decision = stated.get(" ".join(str(item["term"]).lower().split()))
        reached = sorted(
            {story for s in item["surfaces"] if s not in shared for story in surfaces.get(s, set())}
        )
        rows.append(
            {
                "requirement": item["requirement"],
                "term": item["term"],
                "surfaces": item["surfaces"],
                "reasked": item["reasked"],
                "stated": decision.decision if decision is not None else "none",
                "reason": decision.reason if decision is not None else "",
                "observed": "reversed" if reached else "kept",
                "stories": reached,
            }
        )
    return {"node": "design_gate", "phase": ASSUMED_EXCLUSION_PHASE, "decisions": rows}


def _decisions_by_term(design: Design) -> dict[str, Any]:
    return {
        " ".join(d.term.lower().split()): d for d in getattr(design, "scope_decisions", None) or []
    }


def unwritten_event(
    stash: Any, design: Design, start_repo: str | None = None
) -> dict[str, Any] | None:
    """`design_gate`'s record of every in-scope surface the design only calls: per
    surface its terms, the calling stories and the Architect's stated decision on the first term that
    has one (`reused` | another decision | `none`). `None` without such a surface. Pure, never raises.
    """
    rows = in_scope_unwritten(stash, design, start_repo)
    if not rows:
        return None
    stated = _decisions_by_term(design)
    surfaces = []
    for row in rows:
        decision = next(
            (
                stated[key]
                for key in (" ".join(term.lower().split()) for term in row["terms"])
                if key in stated
            ),
            None,
        )
        surfaces.append({**row, "stated": decision.decision if decision is not None else "none"})
    return {"node": "design_gate", "phase": UNWRITTEN_PHASE, "surfaces": surfaces}
