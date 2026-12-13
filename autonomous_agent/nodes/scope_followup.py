"""A surface the scope rounds leave without a story is put to the design role once more.

The scope rounds (`segments._scope_rounds`, rounds 1-2) and the one extra ask (`scope_evidence`,
round 3) end with a record: a surface left `open`, one answered `not needed`, one the extra ask's
bound cut, one settled by a citation no store could check, one a round put and the answer left.
After those rounds and **before the detail calls** the surfaces still without a story are put to
the role in **one** call:

- **the form is the additions only** (`segments.ScopeFollowup`): the new story skeletons and one
  `left_open` entry per surface that gets none. The sketch is never re-emitted, so the answer
  cannot drop or merge a story, and it is small;
- **a fresh conversation**, as a detail call has: forcing another output tool on the sketch's
  conversation changes the tools list, which loses that conversation's cached prefix and replays
  reasoning blocks bound to the old list.
  The ask therefore carries what the role needs: the sketch's stories in a line each and, per
  surface, the term, the ask's words and how it stands. The role keeps every tool it has; the
  sketch's conversation is put back afterwards, untouched;
- **two answers per surface**: a story that writes it, or `left_open` with a reason - which the
  ask says is recorded as a finding, first on the page. `not needed` and a restated decision are
  not offered: those are what the rounds before already took or refused;
- an added story is taken only when it is new (its id), cites requirement ids the design knows,
  depends on stories the sketch has and **writes one of the named surfaces** - the bound on
  overreach: this ask cannot add a story anywhere else. A sketch that does not validate with
  the additions keeps none of them;
- one event `architect_design`/`scope_followup` - its own phase, so its effect reads apart from
  the `scope_reask` rounds - on every design, `asked: false` when nothing was left.

The list holds at its edges. On a run with no store caller every decision
citing its own surface stands unchecked and joins the list, so its **order** decides what the
bound of `FOLLOWUP_MAX` cuts: by how a surface stands (`STATE_ORDER` - left open first, then
answered `not needed`, never asked, undecided, decided, and the unchecked ones last), by surface
within a state (`in_order`). The cut ones are on the event (`not_asked`, each with its state).
And the ask holds `FOLLOWUP_PROMPT_MAX_CHARS` itself (`followup_prompt`): every story keeps its
line and every surface its line; past the maximum titles are quoted shorter, then fewer paths
per story, then shorter quotes per surface, then each story's line is cut to an equal share.

Never a halt and never a refusal of the sketch: a failed call, an answer of another shape or a
reading that fails keeps the sketch as it is. At most one model call per design, none when no
surface is left.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from autonomous_agent.activity import log_audit_event, truncate
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.scope import (
    SCOPE_KEY,
    SCOPE_REASK_PHASE,
    multirepo_start_repository,
    surface_of,
    term_surfaces,
    write_surface,
)
from autonomous_agent.nodes.scope_evidence import (
    ANSWERED_COMPONENT,
    ANSWERED_NONE,
    EVIDENCE_KIND,
    Standing,
    StoreLookup,
    judge,
)
from autonomous_agent.nodes.scope_round_files import FOLLOWUP_ROUND, SKETCHES_KEY
from autonomous_agent.nodes.scope_round_files import keep as keep_sketches

#: The trace node and the phase of the one event - not `scope_reask`.
ARCHITECT_NODE = "architect_design"
FOLLOWUP_PHASE = "scope_followup"
#: At most this many surfaces in the one ask (the extra scope ask's own bound); the rest are
#: listed `not_asked` on the event and the ask's last line says they are not asked.
FOLLOWUP_MAX = 8
#: How much of the ask's words, of a standing's detail and of a story's title one line quotes.
NEEDED_QUOTE_CHARS = 120
DETAIL_QUOTE_CHARS = 200
TITLE_QUOTE_CHARS = 80
REASON_QUOTE_CHARS = 240

#: The most characters the one ask holds, whatever the sketch.
FOLLOWUP_PROMPT_MAX_CHARS = 16000
#: What the ask falls back to, in turn, to hold that maximum: how much of a story's title a line
#: quotes, how many of its paths (`None`: all; the rest counted), and the two quote lengths of a
#: surface's line.
_PROMPT_STEPS: tuple[tuple[int, int | None, int, int], ...] = (
    (TITLE_QUOTE_CHARS, None, NEEDED_QUOTE_CHARS, DETAIL_QUOTE_CHARS),
    (40, None, NEEDED_QUOTE_CHARS, DETAIL_QUOTE_CHARS),
    (40, 3, NEEDED_QUOTE_CHARS, DETAIL_QUOTE_CHARS),
    (20, 1, NEEDED_QUOTE_CHARS, DETAIL_QUOTE_CHARS),
    (0, 1, 60, 100),
    (0, 0, 0, 0),
)
#: The fewest characters a story's line keeps when the lines themselves must be cut: its id and
#: the opening of its requirement ids.
_STORY_LINE_MIN_CHARS = 24

#: How a surface stands when it is put to the role (`Left.state`).
STATE_OPEN = "open"
STATE_NOT_NEEDED = "not_needed"
STATE_NOT_ASKED = "not_asked"
STATE_UNCHECKED = "unchecked"
STATE_UNDECIDED = "undecided"
STATE_DECIDED = "decided"

#: The order the surfaces are asked in, so the bound cuts the least likely to matter: a
#: surface an ask already left open or dismissed first, one never put to the role next, then the
#: ones only a fresh reading names, and last the decisions no store could check (on a run
#: without a store caller that is every decision citing its own surface).
STATE_ORDER: tuple[str, ...] = (
    STATE_OPEN,
    STATE_NOT_NEEDED,
    STATE_NOT_ASKED,
    STATE_UNDECIDED,
    STATE_DECIDED,
    STATE_UNCHECKED,
)

#: What the answer gave a surface.
ANSWERED_STORY = "story"
ANSWERED_LEFT_OPEN = "left_open"
ANSWERED_NOTHING = "none"

#: The sentence of the ask that says what leaving a surface open means.
LEFT_OPEN_SENTENCE = (
    "A surface left open is not settled: it is recorded as a finding, first in the delivery "
    "and status pages, with your reason."
)


@dataclass(frozen=True)
class Left:
    """One surface the rounds left without a story: the term that names it, the ask's own words
    for what it needs there, how it stands (`state`) and what was read."""

    surface: str
    term: str
    state: str
    needed: str = ""
    detail: str = ""

    def as_dict(self) -> dict[str, str]:
        return {"surface": self.surface, "term": self.term, "state": self.state}


def round_events(events: Iterable[Any]) -> list[Mapping[str, Any]]:
    """The Architect's events of the sketch in hand: everything after its last first shape reading
    (`shape`, `round: 1` - written once per sketch, before any round). Never raises."""
    own: list[Mapping[str, Any]] = []
    for event in events or ():
        if not (isinstance(event, Mapping) and event.get("node") == ARCHITECT_NODE):
            continue
        if event.get("phase") == "shape" and event.get("round") == 1:
            own = []
        own.append(event)
    return own


def _extra(events: Iterable[Any]) -> Mapping[str, Any]:
    """The one extra scope ask's event among `events`, else `{}`."""
    found: Mapping[str, Any] = {}
    for event in events:
        if event.get("phase") == SCOPE_REASK_PHASE and event.get("kind") == EVIDENCE_KIND:
            found = event
    return found


def _surfaces(value: Any) -> set[str]:
    out: set[str] = set()
    for item in value if isinstance(value, list) else []:
        name = item.get("surface") if isinstance(item, Mapping) else item
        if name:
            out.add(str(name))
    return out


def in_order(left: Iterable[Left]) -> list[Left]:
    """`left` in the order it is asked: by state (`STATE_ORDER`, an unknown state
    last), by surface within a state - the same list whatever order it came in. Pure."""
    rank = {state: position for position, state in enumerate(STATE_ORDER)}
    return sorted(left, key=lambda item: (rank.get(item.state, len(rank)), item.surface))


def left_surfaces(standings: Iterable[Standing], events: Iterable[Any] = ()) -> list[Left]:
    """What the one ask names, in the order it is asked (`in_order`): every surface of a fresh judgement of the taken
    sketch (`scope_evidence.judge`, no ask in hand) that no story writes and that is

    * answered `none` - open after the extra ask, answered `not needed` there, cut by its bound,
      never asked, or put by a round and left; or
    * settled by a citation no store could check.

    A surface the extra ask settled by a component of that surface (`answered: component`, not
    unchecked) is not asked again: the store bore the decision out. `events` are the sketch's own
    (`round_events`); the extra ask's record gives each surface its `state`. Pure, never raises."""
    extra = _extra([e for e in events or () if isinstance(e, Mapping)])
    listed = extra.get("answers")
    answers = {
        str(a.get("surface")): a
        for a in (listed if isinstance(listed, list) else [])
        if isinstance(a, Mapping)
    }
    not_needed = _surfaces(extra.get("not_needed"))
    not_asked = _surfaces(extra.get("not_asked"))
    opened = _surfaces(extra.get("open"))
    out: list[Left] = []
    for standing in standings:
        given = answers.get(standing.surface) or {}
        detail = str(given.get("detail") or standing.detail or "")
        if given.get("answered") == ANSWERED_COMPONENT and given.get("unchecked") is not True:
            continue  # the extra ask settled it by a component of the surface the store holds
        if standing.unchecked:
            state = STATE_UNCHECKED
        elif standing.answered != ANSWERED_NONE:
            continue
        elif standing.surface in not_needed:
            state = STATE_NOT_NEEDED
        elif standing.surface in not_asked:
            state = STATE_NOT_ASKED
        elif standing.surface in opened:
            state = STATE_OPEN
        elif not standing.decision:
            state = STATE_UNDECIDED
        else:
            state = STATE_DECIDED
        if state == STATE_UNDECIDED:
            detail = ""  # the state says all there is
        out.append(Left(standing.surface, standing.term, state, standing.needed, detail))
    return in_order(out)


def within_bound(left: Sequence[Left]) -> tuple[list[Left], list[Left]]:
    """The surfaces the one ask names and the ones its bound cuts (not asked, so not answered)."""
    return list(left[:FOLLOWUP_MAX]), list(left[FOLLOWUP_MAX:])


_STATE_SAYS = {
    STATE_OPEN: "asked about once and left without a story or a component of this surface",
    STATE_NOT_NEEDED: "you answered `not needed`",
    STATE_NOT_ASKED: "not asked before - the earlier ask named as many surfaces as it holds",
    STATE_UNCHECKED: "kept out by a decision whose citation could not be looked up",
    STATE_UNDECIDED: "no story writes it and no decision names its term",
    STATE_DECIDED: "kept out by a decision that nothing bears out",
}


def _story_lines(sketch: Any, title_chars: int, paths_max: int | None) -> list[str]:
    """One line per story of the sketch: its id, requirement ids, title (cut at `title_chars`,
    left out at 0) and the paths it writes (the first `paths_max`, the rest counted)."""
    lines = []
    for s in sketch.stories:
        paths = [str(p) for p in s.writes_under]
        shown = paths if paths_max is None else paths[:paths_max]
        more = len(paths) - len(shown)
        if not paths:
            writes = "(not stated)"
        elif not shown:
            writes = f"{len(paths)} paths"
        else:
            writes = ", ".join(shown) + (f" (+{more} more paths)" if more else "")
        title = f" {truncate(str(s.title), title_chars)}" if title_chars else ""
        lines.append(
            f"- {s.id} [{', '.join(str(r) for r in s.requirement_ids)}]{title} - writes {writes}"
        )
    return lines


def _surface_lines(asked: Sequence[Left], cut: int, needed_chars: int, detail_chars: int) -> str:
    lines = []
    for item in asked:
        needed = truncate(" ".join(item.needed.split()), needed_chars) if needed_chars else ""
        said = f'; the ask: "{needed}"' if needed else ""
        detail = truncate(" ".join(item.detail.split()), detail_chars) if detail_chars else ""
        lines.append(
            f"- `{item.surface}` ('{item.term}'{said}): {_STATE_SAYS[item.state]}"
            + (f" ({detail})" if detail else "")
        )
    if cut:
        lines.append(f"- (+{cut} more surfaces, not asked here: they are recorded as not asked)")
    return "\n".join(lines)


def _ask(stories: str, surfaces: str) -> str:
    return (
        "## One more ask before the stories are written out\n\n"
        "The sketch is taken as it stands. Its stories:\n\n"
        f"{stories}\n\n"
        "These surfaces are in scope - a scope term of the requirements names each - and no "
        f"story writes them:\n\n{surfaces}\n\n"
        "Answer once, for every surface listed, with exactly one of:\n"
        "- a **story** in `stories` that writes under that surface, when what the ask says "
        "there is not delivered unless code of that surface changes. A skeleton as the sketch "
        "has them: a new id, requirement ids the sketch already uses, a `writes_under` path "
        "inside the surface, `depends_on` the stories it builds on, one line of intent;\n"
        "- an entry in `left_open` with the surface and the reason no story writes it.\n\n"
        f"{LEFT_OPEN_SENTENCE} A stated decision does not settle a surface here, and `not "
        "needed` is not an answer to this ask. Do not write a story for a surface the ask does "
        "not need changed: an unneeded change is a defect too. Look the surface up in the "
        "store before you decide when its line does not tell you. Return only the new stories "
        "and the entries - not the sketch again."
    )


def followup_prompt(sketch: Any, asked: Sequence[Left], cut: int = 0) -> str:
    """The one ask: the sketch's stories in a line each, then per surface the term, the ask's own
    words and how it stands; a story or `left_open` - never `not needed`.

    The text holds `FOLLOWUP_PROMPT_MAX_CHARS` **here**. Within it nothing is shortened.
    Over it the lines are shortened in turn
    (`_PROMPT_STEPS`: a shorter title, fewer quoted paths with the rest counted, shorter quotes
    per surface), then each story's line is cut to an equal share - never a story's line
    dropped, never a surface's, never the fixed text."""
    stories: list[str] = []
    surfaces = ""
    for title_chars, paths_max, needed_chars, detail_chars in _PROMPT_STEPS:
        stories = _story_lines(sketch, title_chars, paths_max)
        surfaces = _surface_lines(asked, cut, needed_chars, detail_chars)
        text = _ask("\n".join(stories), surfaces)
        if len(text) <= FOLLOWUP_PROMPT_MAX_CHARS:
            return text
    room = FOLLOWUP_PROMPT_MAX_CHARS - len(_ask("", surfaces)) - len(stories)
    share = max(_STORY_LINE_MIN_CHARS, room // max(1, len(stories)))
    return _ask(
        "\n".join(line if len(line) <= share else line[: share - 1] + "…" for line in stories),
        surfaces,
    )


def merged(
    sketch: Any,
    stories: Sequence[Any],
    surfaces: Iterable[str],
    *,
    requirement_ids: Iterable[str] = (),
    start_repo: str | None = None,
    known: Iterable[str] = (),
) -> tuple[Any, list[dict[str, str]], dict[str, list[str]]]:
    """`(sketch with the acceptable stories appended, the refused ones with the reason, surface ->
    the added stories that write it)`. A story is refused when its id is the sketch's, a
    requirement id is unknown, a dependency names no story, or it writes none of `surfaces` (the
    ones the ask named - this ask adds a story nowhere else); when the sketch with the additions
    does not validate, every addition is refused. The sketch's own stories are never touched: the
    result's first stories are the sketch's, as they were. Never raises."""
    named = {str(s) for s in surfaces}
    names = set(known) | named
    ids = {str(s.id) for s in sketch.stories}
    reqs = {str(r) for r in requirement_ids} | {
        str(r) for s in sketch.stories for r in s.requirement_ids
    }
    kept: list[Any] = []
    refused: list[dict[str, str]] = []
    writes: dict[str, list[str]] = {}
    for story in stories:
        sid = str(getattr(story, "id", ""))
        try:
            into = {write_surface(str(p), start_repo, names) for p in story.writes_under} & named
            why = ""
            if sid in ids:
                why = "the sketch already has a story with this id"
            elif not {str(r) for r in story.requirement_ids} <= reqs:
                why = "a requirement id the design does not know"
            elif not {str(d) for d in story.depends_on} <= ids:
                why = "a dependency that names no story of the sketch"
            elif not into:
                why = "it writes none of the surfaces this ask named"
        except Exception as exc:  # noqa: BLE001 - a story this cannot read is not taken
            into, why = set(), f"unreadable: {type(exc).__name__}"
        if why:
            refused.append({"story": sid, "why": why})
            continue
        ids.add(sid)
        kept.append(story)
        for surface in sorted(into):
            writes.setdefault(surface, []).append(sid)
    if not kept:
        return sketch, refused, {}
    try:
        data = sketch.model_dump(mode="json")
        data["stories"] = [*data["stories"], *(s.model_dump(mode="json") for s in kept)]
        return type(sketch).model_validate(data), refused, writes
    except Exception as exc:  # noqa: BLE001 - additions that break the sketch are not taken
        why = f"the sketch with the added stories does not validate: {type(exc).__name__}"
        return sketch, [*refused, *({"story": str(s.id), "why": why} for s in kept)], {}


def answers_of(
    asked: Sequence[Left], writes: Mapping[str, Sequence[str]], left_open: Iterable[Any]
) -> list[dict[str, Any]]:
    """Per asked surface what the answer gave: `story` (the added stories that write it),
    `left_open` (with the reason) or `none`. A story wins over an entry for the same surface."""
    stated = {
        surface_of(str(getattr(e, "surface", ""))) or str(getattr(e, "surface", "")): e
        for e in left_open or ()
    }
    out: list[dict[str, Any]] = []
    for item in asked:
        row: dict[str, Any] = {"surface": item.surface, "answered": ANSWERED_NOTHING}
        entry = stated.get(item.surface)
        if writes.get(item.surface):
            row.update(answered=ANSWERED_STORY, stories=list(writes[item.surface]))
        elif entry is not None:
            reason = truncate(
                " ".join(str(getattr(entry, "reason", "")).split()), REASON_QUOTE_CHARS
            )
            row.update(answered=ANSWERED_LEFT_OPEN, reason=reason)
        out.append(row)
    return out


def _sketches(ledger: Any, sketch: Any, result: Any) -> dict[str, Any]:
    """The event's `sketches` record of this ask (`scope_round_files.keep`), or `{}`."""
    kept = keep_sketches(ledger, FOLLOWUP_ROUND, sketch, result)
    return {} if kept is None else {SKETCHES_KEY: kept}


async def asked(
    agent: Any,
    sketch: Any,
    ledger: Any,
    invocation_state: dict[str, Any] | None,
    lookup: StoreLookup | None = None,
) -> Any:
    """The one ask (module docstring): the surfaces the rounds left, then at most one call;
    returns the sketch, with the accepted stories appended. Never raises; a failure of any step
    keeps `sketch`."""
    if ledger is None:
        return sketch
    from autonomous_agent.nodes import segments as seg  # the engine imports this module

    event: dict[str, Any] = {"node": ARCHITECT_NODE, "phase": FOLLOWUP_PHASE, "asked": False}
    try:
        stash = ledger.get(SCOPE_KEY)
        start_repo = multirepo_start_repository(str(ledger.get("workspace") or ""))
        standings = await asyncio.to_thread(
            judge,
            stash,
            [s.writes_under for s in sketch.stories],
            sketch.scope_decisions,
            None,
            start_repo,
            None,
            lookup,
        )
        left = left_surfaces(standings, round_events(read_trace(ledger)))
    except Exception:  # noqa: BLE001 - a reading that fails asks nothing; the sketch stands
        return sketch
    named, cut = within_bound(left)
    event.update(issues=[i.as_dict() for i in named], not_asked=[i.as_dict() for i in cut])
    if not named:
        log_audit_event(ledger, event)
        return sketch
    surfaces = [i.surface for i in named]
    attempt = seg.new_attempt()
    held = getattr(agent, "messages", None)
    started = time.monotonic()
    try:
        if isinstance(held, list):
            agent.messages = []  # a fresh conversation, as every detail call has
        answer = seg._answer(
            await seg._call(
                agent, followup_prompt(sketch, named, len(cut)), seg.ScopeFollowup, invocation_state
            ),
            seg.ScopeFollowup,
        )
        result, refused, writes = merged(
            sketch,
            answer.stories,
            surfaces,
            requirement_ids=ledger.get("requirement_ids") or (),
            start_repo=start_repo,
            known=term_surfaces(stash),
        )
        answers = answers_of(named, writes, answer.left_open)
    except Exception as exc:  # noqa: BLE001 - a failed ask keeps the sketch; nothing is settled
        log_audit_event(
            ledger,
            {
                **event,
                "asked": True,
                "taken": False,
                "answers": [],
                "resolved": {
                    "by_story": 0,
                    "left_open": 0,
                    "unanswered": len(surfaces),
                    "not_asked": len(cut),
                },
                "open": surfaces,
                "added_stories": [],
                "refused_stories": [],
                "error": seg._why(exc),
                "call_s": round(time.monotonic() - started, 1),
                **seg.dropped_stories(ledger, sketch, None),
                **_sketches(ledger, sketch, None),
                **attempt,
            },
        )
        return sketch
    finally:
        if isinstance(held, list):
            agent.messages = held  # the sketch's conversation, as it was
    count = {
        kind: sum(1 for a in answers if a["answered"] == kind)
        for kind in (ANSWERED_STORY, ANSWERED_LEFT_OPEN, ANSWERED_NOTHING)
    }
    log_audit_event(
        ledger,
        {
            **event,
            "asked": True,
            "taken": True,
            "answers": answers,
            "resolved": {
                "by_story": count[ANSWERED_STORY],
                "left_open": count[ANSWERED_LEFT_OPEN],
                "unanswered": count[ANSWERED_NOTHING],
                "not_asked": len(cut),
            },
            "open": [a["surface"] for a in answers if a["answered"] != ANSWERED_STORY],
            "added_stories": [str(s.id) for s in result.stories[len(sketch.stories) :]],
            "refused_stories": refused,
            "call_s": round(time.monotonic() - started, 1),
            # The same record as every scope ask - here always nothing dropped.
            **seg.dropped_stories(ledger, sketch, result),
            # The sketch before the ask and the sketch with its additions, as files.
            **_sketches(ledger, sketch, result),
            **attempt,
        },
    )
    return result


def followup_round(events: Iterable[Any]) -> Mapping[str, Any] | None:
    """The last `scope_followup` event of a trace that asked, or `None`. Never raises."""
    found: Mapping[str, Any] | None = None
    for event in events or ():
        if (
            isinstance(event, Mapping)
            and event.get("node") == ARCHITECT_NODE
            and event.get("phase") == FOLLOWUP_PHASE
            and event.get("asked") is True
        ):
            found = event
    return found


def followup_note(events: Iterable[Any], surface: str) -> str:
    """What a finding about `surface` adds when the one ask named it: that it was asked for a
    story once more, and how that ended. `""` when it was not named. Pure, never raises."""
    event = followup_round(events)
    if event is None or surface not in _surfaces(event.get("issues")):
        return ""
    if event.get("taken") is not True:
        return "; asked for a story once more before the details, and the ask failed"
    given = event.get("answers")
    for answer in given if isinstance(given, list) else []:
        if isinstance(answer, Mapping) and str(answer.get("surface")) == surface:
            if answer.get("answered") == ANSWERED_LEFT_OPEN:
                return (
                    "; asked for a story once more before the details, the design role left it "
                    f'open: "{answer.get("reason") or "no reason given"}"'
                )
            break
    return "; asked for a story once more before the details, it got none"
