"""What the records say of the ask after the scope rounds and of the rounds' own records.

Small readers `flow_facts` calls:

- `mark_followup_turns` - which of the design role's own model calls were the follow-up's
  (`architect_design`/`scope_followup`): the calls that ended inside its call window, found the
  way the second look's are (`second_look_facts.mark_reach_turns`). They are the phase
  `scope_followup` of `x.profile.design`.
- `followup_facts` - `x.scope.followup`: whether it asked, the surfaces with how each stood, the
  ones its bound cut, the answers, the counts, the stories added and refused, its seconds and
  its whole `error` text.
- `terms_facts` - `x.scope.scope_terms`: the `scope_terms` event's count, start repository and
  terms, cut to a bound (`x.scope.terms` is the requirements gate's list and stays as it is).
- `round_extras` - what each scope round's block gains: `changed` and its `beside_entries`,
  `dropped_behaviour`, `sketches` (where the two sketches of the
  round are kept) and, on the evidence round, `unchecked`.

Every reader is total: a trace without a record reads `not_applicable` with the reason.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from autonomous_agent.harness.second_look_facts import mark_reach_turns

Json = dict[str, Any]

#: The phase of `x.profile.design` that holds the follow-up's calls, and the event's own phase.
DESIGN_SCOPE_FOLLOWUP = "scope_followup"
SCOPE_TERMS_PHASE = "scope_terms"
#: The turn mark `flow_facts.design_profile` reads.
FOLLOWUP_MARK = "followup"
#: How many terms the dump lists, and how much of a term's ask phrase it keeps.
TERMS_LISTED_MAX = 40
TERMS_PHRASE_CHARS = 120
#: The keys of the follow-up's event the dump copies as they are.
FOLLOWUP_EVENT_KEYS: tuple[str, ...] = (
    "asked",
    "taken",
    "issues",
    "not_asked",
    "answers",
    "resolved",
    "open",
    "added_stories",
    "refused_stories",
    "call_s",
    # Where the sketch before the ask and the sketch with its additions are kept.
    "sketches",
)
NO_FOLLOWUP = (
    "the trace holds no scope_followup event: recorded before AA-886, or the design role made "
    "no sketch"
)
NO_TERMS = "the trace holds no scope_terms event: recorded before AA-887, or no term was stashed"
NO_CHANGED = "recorded before AA-894, or the round's call failed: the answer was not compared"
NO_BEHAVIOUR = "recorded before AA-885: a merged story's behaviour was not compared"
NO_UNCHECKED = "recorded before AA-884: a citation no store could check was not listed"
NO_SKETCHES = "recorded before AA-914: the round's two sketches were not kept"


def _na(reason: str) -> Json:
    return {"not_applicable": reason}


def _last(events: Iterable[Any], phase: str) -> Mapping[str, Any] | None:
    found: Mapping[str, Any] | None = None
    for event in events or ():
        if (
            isinstance(event, Mapping)
            and event.get("phase") == phase
            and (phase == SCOPE_TERMS_PHASE or event.get("node") == "architect_design")
        ):
            found = event
    return found


def mark_followup_turns(
    turns: Sequence[Json], event: Mapping[str, Any], stamp_key: str = "at"
) -> int:
    """Mark (`turn["followup"] = True`) the role's own calls that are the follow-up's: the ones
    `mark_reach_turns` finds for the event's call window - walking back from the last call,
    every one that ended inside it and that no scope event claimed. The second look's own marks
    are taken off again: the follow-up runs straight after the rounds, so its span starts where
    theirs ended. Returns how many; none for an event that asked nothing or made no call."""
    marked = mark_reach_turns(turns, event, stamp_key)
    for turn in turns[len(turns) - marked :] if marked else ():
        turn.pop("reach", None)
        turn.pop("reach_start", None)
        turn[FOLLOWUP_MARK] = True
    return marked


def followup_facts(events: Iterable[Any]) -> Json:
    """`x.scope.followup` from the last `scope_followup` event (module docstring); `states`
    counts the asked surfaces by how each stood."""
    event = _last(events, DESIGN_SCOPE_FOLLOWUP)
    if event is None:
        return _na(NO_FOLLOWUP)
    facts: Json = {key: event.get(key) for key in FOLLOWUP_EVENT_KEYS}
    issues = [i for i in event.get("issues") or [] if isinstance(i, Mapping)]
    facts["states"] = dict(Counter(str(i.get("state")) for i in issues))
    # Whole: the reason a paid ask failed is read from here.
    facts["error"] = " ".join(str(event["error"]).split()) if "error" in event else None
    return facts


def terms_facts(events: Iterable[Any]) -> Json:
    """`x.scope.scope_terms` from the last `scope_terms` event: `count`, `start_repo`, the
    resolutions counted over every term, and the first `TERMS_LISTED_MAX` terms - `term`,
    `requirement`, `kind`, `resolution`, the ask phrase cut at `TERMS_PHRASE_CHARS` and the
    number of evidence entries."""
    event = _last(events, SCOPE_TERMS_PHASE)
    if event is None:
        return _na(NO_TERMS)
    terms = [t for t in event.get("terms") or [] if isinstance(t, Mapping)]
    listed = []
    for term in terms[:TERMS_LISTED_MAX]:
        phrase = " ".join(str(term.get("ask_phrase") or "").split())
        if len(phrase) > TERMS_PHRASE_CHARS:
            phrase = phrase[:TERMS_PHRASE_CHARS] + "…"
        evidence = term.get("evidence")
        listed.append(
            {
                "term": term.get("term"),
                "requirement": term.get("requirement"),
                "kind": term.get("kind"),
                "resolution": term.get("resolution"),
                "ask_phrase": phrase,
                "evidence": len(evidence) if isinstance(evidence, list) else 0,
            }
        )
    facts: Json = {
        "count": event.get("count"),
        "start_repo": event.get("start_repo"),
        "resolutions": dict(Counter(str(t.get("resolution")) for t in terms)),
        "terms": listed,
    }
    cut = [
        *([f"terms {len(listed)} of {len(terms)}"] if len(listed) < len(terms) else []),
        *([f"the event: {event['truncated_here']}"] if event.get("truncated_here") else []),
    ]
    if cut:
        facts["truncated_here"] = "; ".join(cut)
    return facts


def round_extras(event: Mapping[str, Any]) -> Json:
    """What one `scope_reask` event's block gains (module docstring), each `not_applicable`
    with its reason on an event without the record."""
    changed = event.get("changed")
    known = isinstance(changed, Mapping) and bool(changed)
    facts: Json = {
        "changed": dict(changed) if isinstance(changed, Mapping) and known else _na(NO_CHANGED),
        "beside_entries": (
            list(changed.get("beside_entries") or [])
            if isinstance(changed, Mapping) and known
            else _na(NO_CHANGED)
        ),
        "dropped_behaviour": (
            event["dropped_behaviour"] if "dropped_behaviour" in event else _na(NO_BEHAVIOUR)
        ),
        "sketches": event["sketches"] if "sketches" in event else _na(NO_SKETCHES),
    }
    if event.get("kind") == "evidence":
        facts["unchecked"] = event["unchecked"] if "unchecked" in event else _na(NO_UNCHECKED)
    return facts
