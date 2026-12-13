"""A finished design is looked at once more.

Every scope check reads the scope terms: a part of the estate no term names cannot be asked about by
the sketch's rounds or by the evidence ask (`scope_evidence`). The consumers lookup does name such
parts - a surface whose code mentions an identifier a story emits (`grounding.consumers`) - but the
design gate runs it after the design is finished, where no role can be asked any more, and the
identifiers it reads (`UserStory.emits`, a `push` point's `api`) are written by the detail calls,
so the sketch has none of them. So the lookup is made once more here, on the **assembled** design,
in the Architect's own process (where its agent and its store client are, in a container too),
and the parts it names that no story writes, no scope term or decision names and no earlier scope
ask named are put to the role in **one** call, in a fresh conversation as a detail call has:

- the answer is `ReachAnswer` - the **added** stories in full and one decision per part that gets
  no story; the design is never re-emitted, and a story is only ever added (never dropped);
- per part the accepted answers are a story that writes it, the id of a component **of that
  part** that already serves the change (in the part, and held by the store: one the lookup found
  there, or one a `StoreLookup` confirms; and one whose name or route carries an identifier the
  part consumes), or `not_needed` with the reason;
- an added story that would break the design (an id the design has, an unknown requirement or
  dependency, a design that no longer validates) is refused and recorded, the design stands;
- one event `architect_design`/`reach_reask` - its own phase, so its effect reads apart from the
  sketch-time `scope_reask` rounds; what stays open is a `reach_open` finding of the design gate
  and a `not_needed` answer a `reach_not_needed` finding with its reason when the part is tied
  to the design by more than a search hit (`link_of`): a component whose name or route carries
  an emitted identifier, or a pre-fetched blast-radius page (the store's caller and callee
  edges) that names the part. The other `not_needed` answers are counted in one `reach` line
  and stay in the event, each marked `link: name`.

Never a halt, never a refusal of the design: a failed lookup or call keeps the design as it is.
At most one model call per design, and none when nothing is named.

The order is by evidence strength: a part a pre-fetched blast-radius page names too (two records
agree) first, then a part the design's `blast_radius.summary` dismissed before one it did not,
then the number of emitted identifiers it consumes, then its name; `REACH_REASK_MAX` bounds the
list and the event says how many it cut and which (`cut`, `cut_parts`, `bound`).

The lookup is `grounding.consumers_lookup.lookup`, the function the design gate calls too, and its
answers travel to the gate as a record (`consumers_lookup.json`). A role in a container reads the
pre-fetched pages' affected names from their own ledger key (`affected_names`), so the order is
the same there. A role without the workspace sets aside the names the design introduces from the
host's names index (`grounding/names_index.py`, the event's `names_index`), so it asks about the
parts the gate's record names.

A part the summary dismissed stays eligible and the event marks it (`dismissed`); a look whose
every part the summary dismissed is asked all the same and marked (`all_dismissed`): a dismissed
part is a needed one more often than the others, so a dismissal is no reason to skip. The ask's
text does not say which parts were dismissed.

The event is cut to the trace's event budget (`fit_reach_event`: reasons first, then `consumes`
and `components` per part, last the lists of names - never the counts, `open` or `added_stories`)
and says how many model calls the look made (`model_calls`).

A `component` answer is read as whole names (`mentions`): an identifier's leaf as whole words of
the component's name, a route path as whole path segments - a leaf inside another word, or
`/order` in `/orders`, is no mention.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from autonomous_agent.activity import MAX_EVENT_BYTES, log_audit_event, truncate
from autonomous_agent.contracts import Design, UserStory, root_tool_schema, tool_schema
from autonomous_agent.grounding import consumers_lookup, handed_layout
from autonomous_agent.grounding.consumers import (
    INTRODUCED_LEAF_MIN_CHARS,
    SKIPPED_NO_CALLER,
    leaf_of,
    search_term,
)
from autonomous_agent.grounding.prefetch import PREFETCH_KEY, REACH_AFFECTED_KEY
from autonomous_agent.grounding.reach import dismissed_in
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.scope import (
    SCOPE_KEY,
    SCOPE_REASK_PHASE,
    Finding,
    story_writes,
    surface_of,
    term_surfaces,
)
from autonomous_agent.nodes.scope_evidence import StoreLookup, component_ids, component_name

#: The trace node and the phase of the one event - not `scope_reask`.
ARCHITECT_NODE = "architect_design"
REACH_REASK_PHASE = "reach_reask"
#: The finding kinds: a part asked about and left without an answer; a part answered `not needed`.
REACH_OPEN = "reach_open"
REACH_NOT_NEEDED = "reach_not_needed"
#: At most this many parts in the one ask, in `ranked`'s order: a pre-fetched page first, then a
#: dismissed part, then identifier count, then the name. An identifier many parts mention is not
#: dropped - a needed part is often named by such an identifier alone.
REACH_REASK_MAX = 24
#: How many of the parts the bound cut the event names (`cut_parts`); `cut` counts them all.
CUT_PARTS_MAX = 40
#: How many identifiers and consuming components one line of the ask quotes.
PART_IDENTIFIERS_MAX = 4
PART_COMPONENTS_MAX = 2
REASON_QUOTE_CHARS = 200

#: The event's own budget - the trace's event budget less the room its stamp takes (the
#: time, and the container's name and sequence number where a host tails it).
REACH_EVENT_MARGIN_BYTES = 160
REACH_EVENT_BUDGET_BYTES = MAX_EVENT_BYTES - REACH_EVENT_MARGIN_BYTES
#: What an event over that budget keeps: of a reason, of a part's identifiers (what the ask's
#: line quoted) and of one identifier or component id.
FITTED_REASON_CHARS = 60
FITTED_CONSUMES_MAX = PART_IDENTIFIERS_MAX
FITTED_NAME_CHARS = 80
#: The lists of names that lose their last entries when the bounds above are not enough, in this
#: order. Never `open`, `added_stories` or the counts.
_LISTS_CUT_ORDER: tuple[str, ...] = ("cut_parts", "issues", "answers")

ANSWERED_STORY = "story"
ANSWERED_COMPONENT = "component"
ANSWERED_NOT_NEEDED = "not_needed"
ANSWERED_NONE = "none"
#: The kind of the one line that counts the `not_needed` answers no link backs.
REACH_NAME_ONLY = "reach"
#: What ties an asked part to the design (an answer's `link`): a component that carries an emitted
#: identifier, the store's caller and callee edges (a blast-radius page names the part), or a
#: search hit alone.
LINK_IDENTIFIER = "identifier"
LINK_EDGE = "edge"
LINK_NAME = "name"
#: The mark of a part a blast-radius page names, in an issue of the event.
ALSO_PAGE = "blast_radius page"
#: Why a component of the part that the store holds is still no answer.
DETAIL_NAMES_NOTHING = "the component names nothing the part consumes"


@dataclass(frozen=True)
class Part:
    """One part the lookup names: the emitted identifiers its code mentions, the components that
    mention them, and whether a pre-fetched blast-radius page names it too (`both`)."""

    part: str
    consumes: tuple[str, ...]
    components: tuple[str, ...] = ()
    both: bool = False
    #: The design's `blast_radius.summary` names the part - the role set it aside while
    #: it wrote the design. Asked all the same; the mark is the record's, not the ask's.
    dismissed: bool = False

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "part": self.part,
            "consumes": list(self.consumes),
            "components": list(self.components[:PART_COMPONENTS_MAX]),
        }
        if self.both:
            out["also"] = ALSO_PAGE
        if self.dismissed:
            out["dismissed"] = True
        return out


def ranked(
    consumers: Mapping[str, Mapping[str, Sequence[str]]],
    *,
    written: Iterable[str],
    named: Iterable[str],
    affected: Iterable[str] = (),
    dismissed: Iterable[str] = (),
) -> list[Part]:
    """Every consumer surface that is neither `written` by a story nor `named` (a scope term's
    surface, a decided one, one an earlier scope ask put to the role), strongest evidence first:
    a part a pre-fetched page names too, then a part the design's summary set aside
    (`dismissed`; each is marked), then the identifiers it consumes, then its name. No identifier
    is set aside for being widely mentioned. Pure."""
    skip = {surface_of(str(s)) for s in [*written, *named]} - {""}
    also = {surface_of(str(s)) for s in affected} - {""}
    aside = {surface_of(str(s)) for s in dismissed} - {""}
    rows = [
        Part(
            part=str(surface),
            consumes=tuple(sorted(str(i) for i in by_id)),
            components=tuple(dict.fromkeys(str(c) for i in sorted(by_id) for c in by_id[i] or ())),
            both=str(surface) in also,
            dismissed=str(surface) in aside,
        )
        for surface, by_id in consumers.items()
        if str(surface) not in skip and by_id
    ]
    rows.sort(key=lambda p: (not p.both, not p.dismissed, -len(p.consumes), p.part))
    return rows


def parts(
    consumers: Mapping[str, Mapping[str, Sequence[str]]],
    *,
    written: Iterable[str],
    named: Iterable[str],
    affected: Iterable[str] = (),
    cap: int = REACH_REASK_MAX,
    dismissed: Iterable[str] = (),
) -> tuple[list[Part], int]:
    """`(the parts to ask about, how many the bound cut)`: `ranked`, bounded by `cap`. Pure."""
    rows = ranked(consumers, written=written, named=named, affected=affected, dismissed=dismissed)
    bound = max(0, int(cap))
    return rows[:bound], max(0, len(rows) - bound)


class ReachDecision(BaseModel):
    """What stands for one named part that gets no story."""

    model_config = ConfigDict(json_schema_extra=tool_schema)

    part: str = Field(description="The part, exactly as the ask names it.")
    answer: Literal["component", "not_needed"] = Field(
        description=(
            "`component`: an existing component of this part already serves the change - give "
            "its id. `not_needed`: this part needs no change for the ask - say why."
        )
    )
    component: str = Field(
        default="", description="The Lorekeeper id of the component of this part, for `component`."
    )
    reason: str = Field(
        description="One sentence: what the component already does, or why no change is needed."
    )


class ReachAnswer(BaseModel):
    """The answer to the one look at the finished design: only what is added."""

    # An output tool of the design role, bounded as every one is.
    model_config = ConfigDict(json_schema_extra=root_tool_schema)

    stories: list[UserStory] = Field(
        default_factory=list,
        description=(
            "Only the NEW stories, each complete, each writing under one of the named parts. "
            "Never a story the design already has. Empty when no part needs a change."
        ),
    )
    decisions: list[ReachDecision] = Field(
        default_factory=list,
        description="One entry per named part that gets no story.",
    )


def reach_prompt(design: Design, asked_parts: Sequence[Part]) -> str:
    """The one ask: the design's stories in a line each, then per part why the record names it."""
    stories = "\n".join(
        f"- {s.id} [{', '.join(s.requirement_ids)}] {s.title} - writes "
        f"{', '.join(str(p) for p in s.writes_under) or '(not stated)'}"
        for s in design.stories
    )
    lines = []
    for p in asked_parts:
        shown = ", ".join(f"`{i}`" for i in p.consumes[:PART_IDENTIFIERS_MAX])
        more = len(p.consumes) - PART_IDENTIFIERS_MAX
        by = ", ".join(p.components[:PART_COMPONENTS_MAX])
        lines.append(
            f"- `{p.part}`: its code mentions {shown}"
            + (f" and {more} more" if more > 0 else "")
            + (f" (in {by})" if by else "")
            + ("; a pre-fetched blast-radius page names it as affected too" if p.both else "")
        )
    return (
        "## One more look at the finished design\n\n"
        "The design is written. Its stories:\n\n"
        f"{stories}\n\n"
        "The stories emit identifiers (routes, events, topics, tables, names). The store was "
        "searched for each: the parts below mention them in their code, and no story writes "
        "them, no scope term names them and you were not asked about them before. A mention "
        "is evidence, not proof - a part may only share a common name.\n\n"
        + "\n".join(lines)
        + "\n\nAnswer once, for every part listed, with exactly one of:\n"
        "- a **story** in `stories` that writes under that part, when what the requirements ask "
        "for is not delivered unless that part changes (a consumer that must handle the new "
        "identifier, a copy of a contract that must carry it). A complete story: a new id, "
        "requirement ids of this design, `writes_under` inside the part, `depends_on` the story "
        "that emits what it consumes;\n"
        "- a `component` decision: the id of an existing component **of that part** that "
        "already serves the change as it is, and what it does - one whose name or route carries "
        "an identifier of that part's line (a component that only looks alike is a `not_needed` "
        "decision with the reason);\n"
        "- a `not_needed` decision: the reason this part needs no change for the ask.\n\n"
        "Do not write a story for a part the ask does not need changed: an unneeded change is "
        "a defect too. Look a part up in the store before you decide when its line does not "
        "tell you. Return only the new stories and the decisions - not the design again."
    )


def affected_names(ledger: Any) -> list[str]:
    """The names a pre-fetched blast-radius page calls affected: the pre-fetch record's where this
    process holds it, else the names handed alone (`REACH_AFFECTED_KEY` - a contained
    role is not handed the record). `[]` without either. Never raises."""
    prefetch = ledger.get(PREFETCH_KEY)
    names = prefetch.get("affected") if isinstance(prefetch, Mapping) else None
    if not names:
        names = ledger.get(REACH_AFFECTED_KEY)
    return [str(n) for n in names] if isinstance(names, (list, tuple)) else []


def _settled(stash: Any, design: Design, events: Iterable[Any]) -> set[str]:
    """The surfaces the scope checks own: every scope term's surface (an in-scope one is asked
    about by the rounds, an excluded one is the Business agent's decision) and every surface an
    earlier scope ask named. Never raises."""
    out: set[str] = set()
    with suppress(Exception):  # a stash this cannot read names nothing
        out |= set(term_surfaces(stash))
    for event in events:
        if not (isinstance(event, Mapping) and event.get("phase") == SCOPE_REASK_PHASE):
            continue
        for issue in event.get("issues") or []:
            if isinstance(issue, Mapping) and issue.get("surface"):
                out.add(str(issue["surface"]))
    return out


def _lookup(design: Design, ledger: Any, settings: Any, caller: Any) -> consumers_lookup.Lookup:
    """The consumers lookup of the assembled design - `consumers_lookup.lookup`, the function
    the design gate calls too, with the settings' caps and the run's space scope."""
    return consumers_lookup.lookup(
        design,
        ledger,
        caller,
        cap=getattr(settings, "emits_lookup_max", None),
        design_cap=getattr(settings, "emits_lookup_design_max", None),
        estate_source=getattr(settings, "estate_source", None),
        estate_names_file=getattr(settings, "estate_names_file", None),
        scope_stash=ledger.get(SCOPE_KEY),
    )


def merged(
    design: Design, stories: Sequence[UserStory], requirement_ids: Iterable[str] = ()
) -> tuple[Design, list[dict[str, str]]]:
    """`design` with the acceptable `stories` appended, and the refused ones with the reason. A
    story is refused when its id is the design's, a requirement id is unknown or a dependency
    names no story; when the design with the additions does not validate, every addition is
    refused. The design's own stories are never touched. Never raises."""
    known = {str(r) for r in requirement_ids} | {
        r for s in design.stories for r in s.requirement_ids
    }
    ids = {s.id for s in design.stories}
    kept: list[UserStory] = []
    refused: list[dict[str, str]] = []
    for story in stories:
        why = ""
        if story.id in ids:
            why = "the design already has a story with this id"
        elif not set(story.requirement_ids) <= known:
            why = "a requirement id the design does not know"
        elif not set(story.depends_on) <= ids:
            why = "a dependency that names no story of the design"
        if why:
            refused.append({"story": str(story.id), "why": why})
            continue
        ids.add(story.id)
        kept.append(story)
    if not kept:
        return design, refused
    try:
        data = design.model_dump(mode="json")
        data["stories"] = [*data["stories"], *(s.model_dump(mode="json") for s in kept)]
        return Design.model_validate(data), refused
    except Exception as exc:  # noqa: BLE001 - additions that break the design are not taken
        why = f"the design with the added stories does not validate: {type(exc).__name__}"
        return design, [*refused, *({"story": str(s.id), "why": why} for s in kept)]


#: The words of a name - split at punctuation and at camel-case humps; digits are a word.
_NAME_WORD = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+")


def _name_words(text: str) -> list[str]:
    return [m.group(0).lower() for m in _NAME_WORD.finditer(text)]


def _path_segments(path: str) -> list[str]:
    """A route path's segments, lower-cased; every `{placeholder}` reads the same."""
    return [
        "{}" if s.startswith("{") and s.endswith("}") else s.lower() for s in path.split("/") if s
    ]


def _side_by_side(wanted: Sequence[str], held: Sequence[str]) -> bool:
    """Whether `wanted` lies in `held` whole: its entries, in order, next to one another."""
    size = len(wanted)
    return bool(size) and any(
        list(held[i : i + size]) == list(wanted) for i in range(len(held) - size + 1)
    )


def mentions(component: str, consumes: Iterable[str]) -> bool:
    """Whether a component's name or route carries one of the identifiers a part consumes,
    in what the id says of the component - never in its space. Read as whole
    names, case-insensitively - the identifier's leaf name (`consumers.leaf_of`, at least
    `INTRODUCED_LEAF_MIN_CHARS` characters) as whole words of the component's name, in order
    and side by side (words: split at punctuation and camel-case humps), or its route path as
    whole path segments of the component's route. A leaf inside another word (`pay` in
    `Repayment`) and a path that only opens another (`/order` in `/orders`) are no mention.
    Pure."""
    name = component_name(component)
    words = _name_words(name)
    route = _path_segments(name[name.index("/") :]) if "/" in name else []
    for identifier in consumes:
        term = search_term(str(identifier))
        leaf = leaf_of(term)
        if len(leaf) >= INTRODUCED_LEAF_MIN_CHARS and _side_by_side(_name_words(leaf), words):
            return True
        path = term.rsplit(" ", 1)[-1]
        if path.startswith("/") and _side_by_side(_path_segments(path), route):
            return True
    return False


def link_of(consumes: Iterable[str], components: Iterable[str], edge: bool = False) -> str:
    """What ties a part to the design: `identifier` when one of its components carries an
    identifier the part consumes (`mentions`), else `edge` when the store's caller and callee
    edges name the part, else `name` - a search hit alone. Pure."""
    held = [str(i) for i in consumes]
    if any(mentions(str(c), held) for c in components):
        return LINK_IDENTIFIER
    return LINK_EDGE if edge else LINK_NAME


def linked(answers: Sequence[dict[str, Any]], asked_parts: Sequence[Part]) -> list[dict[str, Any]]:
    """`answers` with every `not_needed` row marked by its part's `link_of`, read over all the
    components the lookup found there. Copies; the other rows are returned as they are."""
    by_part = {p.part: p for p in asked_parts}
    out: list[dict[str, Any]] = []
    for row in answers:
        part = by_part.get(str(row.get("part")))
        if row.get("answered") == ANSWERED_NOT_NEEDED and part is not None:
            row = {**row, "link": link_of(part.consumes, part.components, part.both)}
        out.append(row)
    return out


def judge(
    asked_parts: Sequence[Part],
    design: Design,
    added: Iterable[str],
    decisions: Sequence[ReachDecision],
    start_repo: str | None,
    holds: Any = None,
) -> list[dict[str, Any]]:
    """Per part what the answer gave: `story` (an added story writes it), `component` (an id in
    the part that the lookup found there or `holds` confirms, and whose name or route carries an
    identifier the part consumes - `mentions`), `not_needed` (with a reason), `none`.
    Never raises."""
    new = set(added)
    names = {p.part for p in asked_parts}
    try:
        writes = story_writes(design, start_repo, names)
    except Exception:  # noqa: BLE001 - a design this cannot read answers nothing by a story
        writes = {}
    stated = {surface_of(d.part) or d.part: d for d in decisions}
    out: list[dict[str, Any]] = []
    for p in asked_parts:
        row: dict[str, Any] = {"part": p.part, "answered": ANSWERED_NONE}
        by = sorted(new & set(writes.get(p.part) or ()))
        decision = stated.get(p.part)
        if by:
            row.update(answered=ANSWERED_STORY, stories=by)
        elif decision is not None:
            reason = " ".join(str(decision.reason).split())[:REASON_QUOTE_CHARS]
            if decision.answer == ANSWERED_NOT_NEEDED and reason:
                row.update(answered=ANSWERED_NOT_NEEDED, reason=reason)
            elif decision.answer == ANSWERED_COMPONENT:
                cited = component_ids(decision.component) or component_ids(decision.reason)
                inside = [c for c in cited if surface_of(c) == p.part]
                found = [
                    c
                    for c in inside
                    if c.split("#", 1)[0] in {k.split("#", 1)[0] for k in p.components}
                    or (holds is not None and holds(c) is True)
                ]
                # The part is asked about for what it consumes, so the component that
                # already serves the change names one of those identifiers; any other component
                # of the part is no answer and the part stays open (a finding, never a halt).
                serving = [c for c in found if mentions(c, p.consumes)]
                if serving:
                    row.update(answered=ANSWERED_COMPONENT, component=serving[0], reason=reason)
                else:
                    row["detail"] = (
                        "no component id"
                        if not cited
                        else (
                            "the component is not in this part"
                            if not inside
                            else (
                                DETAIL_NAMES_NOTHING
                                if found
                                else "the store does not hold the component"
                            )
                        )
                    )
        out.append(row)
    return out


def _bytes(value: Any) -> int:
    return len(json.dumps(value).encode())


def _issues(event: dict[str, Any], change: Any) -> None:
    """Replace every issue of `event` that is a mapping by `change(issue)` - a copy."""
    event["issues"] = [
        change(dict(i)) if isinstance(i, Mapping) else i for i in event.get("issues") or []
    ]


def _bounded(key: str, keep: int) -> Any:
    """An issue with at most `keep` entries under `key`; `consumes_of` keeps the identifiers'
    count, so a reader knows how many more the part consumes."""

    def change(issue: dict[str, Any]) -> dict[str, Any]:
        held = issue.get(key)
        if isinstance(held, list) and len(held) > keep:
            if key == "consumes":
                issue.setdefault("consumes_of", len(held))
            issue[key] = held[:keep]
        return issue

    return change


def _short_names(issue: dict[str, Any]) -> dict[str, Any]:
    for key in ("consumes", "components"):
        if isinstance(issue.get(key), list):
            issue[key] = [truncate(str(n), FITTED_NAME_CHARS) for n in issue[key]]
    return issue


def _without_components(issue: dict[str, Any]) -> dict[str, Any]:
    issue.pop("components", None)
    return issue


def fit_reach_event(event: dict[str, Any], budget: int) -> dict[str, Any]:
    """`event` within `budget` bytes of JSON - the event itself when it already is, as
    `scope_evidence.fit_scope_event` does for a scope round. Over it, one step after the other
    until the line fits: the answers' reasons are shortened to `FITTED_REASON_CHARS`; `consumes`
    is bounded per part to `FITTED_CONSUMES_MAX` (`consumes_of` keeps the count), `components`
    to one, `consumes` to one; an identifier or component id is cut at `FITTED_NAME_CHARS`;
    `components` goes (the lookup's record holds them); the names the bound cut (`cut_parts`)
    lose their last entries; and last the `issues` and the `answers` lose theirs. A list holds
    only what it held - `lists_cut` says
    `[kept, of]` per list and `truncated_here` says all of it in words. `resolved`, `open`,
    `added_stories`, the other counts and the event's identity are never touched. A copy; never
    raises (an event this cannot measure is returned as it is)."""
    try:
        if _bytes(event) <= budget:
            return event
        out = dict(event)
        said: list[str] = []

        def noted() -> dict[str, Any]:
            return {**out, "truncated_here": f"cut to {budget} bytes: {', '.join(said)}"}

        def reasons() -> None:
            out["answers"] = [
                (
                    {**a, "reason": truncate(str(a["reason"]), FITTED_REASON_CHARS)}
                    if isinstance(a, Mapping) and a.get("reason")
                    else a
                )
                for a in out.get("answers") or []
            ]

        steps: tuple[tuple[str, Any], ...] = (
            ("reasons shortened", reasons),
            (
                f"consumes {FITTED_CONSUMES_MAX} per part",
                lambda: _issues(out, _bounded("consumes", FITTED_CONSUMES_MAX)),
            ),
            ("components 1 per part", lambda: _issues(out, _bounded("components", 1))),
            ("consumes 1 per part", lambda: _issues(out, _bounded("consumes", 1))),
            (f"names cut at {FITTED_NAME_CHARS} chars", lambda: _issues(out, _short_names)),
            # What the lookup found in a part is in its record; the part itself is kept longer.
            ("components dropped", lambda: _issues(out, _without_components)),
        )
        for what, step in steps:
            step()
            said.append(what)
            if _bytes(noted()) <= budget:
                return noted()
        totals = {k: len(out[k]) for k in _LISTS_CUT_ORDER if isinstance(out.get(k), list)}
        for key in totals:
            out[key] = list(out[key])

        def listed() -> dict[str, Any]:
            cut = {k: [len(out[k]), n] for k, n in totals.items() if len(out[k]) < n}
            words = ", ".join(f"{k} {kept} of {n}" for k, (kept, n) in cut.items())
            done = noted()
            done["truncated_here"] += f", {words}" if words else ""
            return {**done, "lists_cut": cut} if cut else done

        for key in totals:
            while out[key] and _bytes(listed()) > budget:
                out[key].pop()
            if _bytes(listed()) <= budget:
                break
        return listed()
    except Exception:  # noqa: BLE001 - a record must never cost the event
        return event


def own_model_calls(ledger: Any) -> int | None:
    """How many model calls of a role itself (a label without `[...]`: no researcher's, no
    detail agent's) this process's trace holds; `None` when it cannot be read. The look counts
    its own calls as the difference, so the profile needs no stamp to find them."""
    try:
        return sum(
            1
            for e in read_trace(ledger)
            if e.get("node") == "model"
            and e.get("phase") == "call"
            and "[" not in str(e.get("role"))
        )
    except Exception:  # noqa: BLE001 - a trace this cannot read counts nothing
        return None


def _calls_made(ledger: Any, before: int | None) -> dict[str, int]:
    """`{"model_calls": n}` - the role's own model calls since `before` - or `{}` when either
    count is unknown (a reader then falls back to the call window)."""
    now = own_model_calls(ledger) if before is not None else None
    return {"model_calls": max(0, now - before)} if now is not None and before is not None else {}


async def asked(
    agent: Any,
    design: Design,
    ledger: Any,
    settings: Any,
    invocation_state: dict[str, Any] | None,
    caller: Any,
) -> Design:
    """The one look (module docstring): the lookup, then at most one call; returns the design,
    with the accepted stories added. Never raises; a failure of any step keeps `design`."""
    if ledger is None or not isinstance(design, Design):
        return design
    from autonomous_agent.nodes import segments as seg  # the engine imports this module

    event: dict[str, Any] = {"node": ARCHITECT_NODE, "phase": REACH_REASK_PHASE, "asked": False}
    if caller is None:
        log_audit_event(ledger, {**event, "issues": [], "skipped": SKIPPED_NO_CALLER})
        return design
    started = time.monotonic()
    try:
        found = await asyncio.to_thread(_lookup, design, ledger, settings, caller)
        consumers, own, calls = found.report.consumers, found.own, found.report.calls
        # The answers travel with the design - the gate replays them and searches nothing
        # the role searched. A record that cannot be written costs the gate its own lookup.
        recorded = consumers_lookup.write_record(ledger, design, found)
        # A role without the workspace judges its answer against the host's start repository.
        start_repo = handed_layout.start_repository(ledger)
        affected = affected_names(ledger)
        settled = _settled(ledger.get(SCOPE_KEY), design, read_trace(ledger))
        # What the summary set aside is read over every candidate, before the bound,
        # and orders them - a dismissed part is a needed one more often than the others.
        set_aside = dismissed_in(
            design.blast_radius.summary,
            [p.part for p in ranked(consumers, written=own, named=settled)],
        )
        every = ranked(
            consumers, written=own, named=settled, affected=affected, dismissed=set_aside
        )
        asked_parts, beyond = every[:REACH_REASK_MAX], every[REACH_REASK_MAX:]
        cut = len(beyond)
    except Exception as exc:  # noqa: BLE001 - a lookup that fails asks nothing; the design stands
        log_audit_event(
            ledger, {**event, "issues": [], "skipped": f"lookup failed: {seg._why(exc)}"}
        )
        return design
    event.update(
        issues=[p.as_dict() for p in asked_parts],
        named=len(asked_parts) + cut,
        cut=cut,
        # The bound, and the parts it cut by name (the first `CUT_PARTS_MAX`), in order -
        # so a part a task needed and the ask never named can be read from the event.
        bound=REACH_REASK_MAX,
        cut_parts=[p.part for p in beyond[:CUT_PARTS_MAX]],
        # `dismissed` is named when the summary set a candidate aside.
        ordered_by=", ".join(
            [
                *(["blast_radius page"] if affected else []),
                *(["dismissed"] if set_aside else []),
                "identifiers",
            ]
        ),
        # How many of the asked parts the design's summary had dismissed.
        dismissed_asked=sum(1 for p in asked_parts if p.dismissed),
        # Whether the summary had dismissed every asked part. Such a look is asked all
        # the same - dismissed parts are needed ones more often than the others.
        all_dismissed=bool(asked_parts) and all(p.dismissed for p in asked_parts),
        lookup_calls=calls,
        lookup_s=round(time.monotonic() - started, 1),
        # What the lookup could read, so two lookups of one design can be told apart.
        space_filtered=found.space_filtered,
        workspace_read=found.workspace_read,
        # A role without the workspace read the introduced names from the host's index.
        names_index=found.names_index,
        # ... and the start repository and the surfaces from the host's layout.
        handed_layout=found.handed_layout,
        introduced=len(found.report.introduced),
        truncated_design=len(found.report.truncated_design),
        lookup_record=recorded,
    )
    if not asked_parts:
        log_audit_event(ledger, event)
        return design
    names = [p.part for p in asked_parts]
    attempt = seg.new_attempt()
    held = getattr(agent, "messages", None)
    calls_before = own_model_calls(ledger)
    call_started = time.monotonic()
    try:
        if isinstance(held, list):
            agent.messages = []  # a fresh conversation, as every detail call has
        answer = seg._answer(
            await seg._call(
                agent, reach_prompt(design, asked_parts), ReachAnswer, invocation_state
            ),
            ReachAnswer,
        )
        result, refused = merged(design, answer.stories, ledger.get("requirement_ids") or ())
        added = [s.id for s in result.stories[len(design.stories) :]]
        lookup = StoreLookup(caller)
        answers = linked(
            await asyncio.to_thread(
                judge, asked_parts, result, added, answer.decisions, start_repo, lookup.holds
            ),
            asked_parts,
        )
    except Exception as exc:  # noqa: BLE001 - a failed ask keeps the design; every part is open
        failed = {
            **event,
            "asked": True,
            "taken": False,
            "answers": [],
            "resolved": {"by_story": 0, "by_component": 0, "not_needed": 0, "left": len(names)},
            "open": names,
            "added_stories": [],
            "refused_stories": [],
            "error": seg._why(exc),
            "call_s": round(time.monotonic() - call_started, 1),
            **_calls_made(ledger, calls_before),
            **seg.dropped_stories(ledger, design, None),  # type: ignore[arg-type]
            **attempt,
        }
        log_audit_event(ledger, fit_reach_event(failed, REACH_EVENT_BUDGET_BYTES))
        return design
    count = {
        k: sum(1 for a in answers if a["answered"] == k)
        for k in (ANSWERED_STORY, ANSWERED_COMPONENT, ANSWERED_NOT_NEEDED, ANSWERED_NONE)
    }
    taken = {
        **event,
        "asked": True,
        "taken": True,
        "answers": answers,
        "resolved": {
            "by_story": count[ANSWERED_STORY],
            "by_component": count[ANSWERED_COMPONENT],
            "not_needed": count[ANSWERED_NOT_NEEDED],
            "left": count[ANSWERED_NONE],
        },
        "open": [a["part"] for a in answers if a["answered"] == ANSWERED_NONE],
        "added_stories": added,
        "refused_stories": refused,
        "call_s": round(time.monotonic() - call_started, 1),
        # How many model calls the look made, so the profile finds them without a stamp.
        **_calls_made(ledger, calls_before),
        **seg.dropped_stories(ledger, design, result),  # type: ignore[arg-type]
        **attempt,
    }
    # Within the event budget - a look of `REACH_REASK_MAX` parts passes it when written whole.
    log_audit_event(ledger, fit_reach_event(taken, REACH_EVENT_BUDGET_BYTES))
    return result


def reach_round(events: Iterable[Any]) -> Mapping[str, Any] | None:
    """The run's `reach_reask` event that asked, or `None`."""
    for event in events or ():
        if (
            isinstance(event, Mapping)
            and event.get("phase") == REACH_REASK_PHASE
            and event.get("asked") is True
        ):
            return event
    return None


def _consumed(issue: Mapping[str, Any]) -> str:
    """The identifiers an issue's part consumes, in words; an event cut to its budget
    (`fit_reach_event`) names the first and says how many more."""
    held = [str(c) for c in issue.get("consumes") or []]
    of = issue.get("consumes_of")
    more = of - len(held) if isinstance(of, int) and not isinstance(of, bool) else 0
    return ", ".join(held) + (f" and {more} more" if more > 0 else "")


def _link(answer: Mapping[str, Any], issue: Mapping[str, Any] | None) -> str:
    """The link of a `not_needed` answer: the one the look recorded, else read from the part's
    issue. An issue that holds no list of components cannot say, and its part reads as linked.
    """
    said = answer.get("link")
    if said in (LINK_IDENTIFIER, LINK_EDGE, LINK_NAME):
        return str(said)
    if issue is None or not isinstance(issue.get("components"), list):
        return LINK_IDENTIFIER
    return link_of(
        [str(c) for c in issue.get("consumes") or []],
        [str(c) for c in issue["components"]],
        issue.get("also") == ALSO_PAGE,
    )


def findings(events: Iterable[Any]) -> list[Finding]:
    """One `reach_open` finding per part the one look named and left without a story, a component
    of that part or a stated reason (every asked part when the call failed), then one
    `reach_not_needed` finding, with the reason, per part answered `not needed` that a component
    carrying an emitted identifier or a caller or callee edge ties to the design, then one
    `reach` line counting the parts answered `not needed` on a search hit alone (the event
    names them). Pure, never raises."""
    event = reach_round(events)
    if event is None:
        return []
    issues = {str(i.get("part")): i for i in event.get("issues") or [] if isinstance(i, Mapping)}
    why = {part: _consumed(issue) for part, issue in issues.items()}
    failed = event.get("taken") is not True
    out = [
        Finding(
            REACH_OPEN,
            f"{part} mentions {why.get(str(part), 'an emitted identifier')} and no story writes "
            "it; asked once after the design was finished, "
            + ("and the ask failed" if failed else "it got no story, component or reason")
            + " — read it beside recall: give a story a path in it if the ask needs it changed",
        )
        for part in event.get("open") or []
    ]
    name_only = 0
    for answer in event.get("answers") or []:
        if not (isinstance(answer, Mapping) and answer.get("answered") == ANSWERED_NOT_NEEDED):
            continue
        part = str(answer.get("part"))
        try:
            link = _link(answer, issues.get(part))
        except Exception:  # noqa: BLE001 - an issue this cannot read hides no finding
            link = LINK_IDENTIFIER
        if link == LINK_NAME:
            name_only += 1
            continue
        out.append(
            Finding(
                REACH_NOT_NEEDED,
                f"{part} mentions {why.get(part, 'an emitted identifier')} and the design "
                f"role states it needs no change: {answer.get('reason', '')} — the design "
                "role's decision; read it beside recall",
            )
        )
    if name_only:
        out.append(Finding(REACH_NAME_ONLY, f"{name_only} name-only matches answered not needed"))
    return out


def open_first(sentences: Iterable[str], found: Iterable[Finding]) -> list[str]:
    """The delivery findings with `found` added: the `reach_open` sentences right after the
    leading `scope_open` ones, the `reach_not_needed` ones and the `reach` count at the end."""
    items = list(found)
    lines = list(sentences)
    lead = 0
    while lead < len(lines) and lines[lead].startswith("scope_open:"):
        lead += 1
    return [
        *lines[:lead],
        *(f"{f.kind}: {f.text}" for f in items if f.kind == REACH_OPEN),
        *lines[lead:],
        *(f"{f.kind}: {f.text}" for f in items if f.kind != REACH_OPEN),
    ]
