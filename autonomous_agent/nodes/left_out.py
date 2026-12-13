"""What the design left out, said on the design.

Situations a design goes on past without a mark, each a **finding** `design_gate` reports
- never a refusal, on `nodes/delivery.py`'s terms ("Why never a halt"): the design has been paid for,
and the question a finding raises may be one no later story needs.

* `research_unanswered` - a research job whose every attempt failed, or one the stop after a failed
  job kept from starting: the dispatching role designed without that digest.
* `reused_unchecked` - a `reused` scope decision whose reason does not cite the route or
  component it reuses, or cites it without naming what that already does: the surface was left out of
  the design on a claim nothing in the reason backs.
* `trigger_identity_unstated` - a story that runs a scheduled or event-started job (not one that
  only mentions another story's job) whose own text names no identity it acts under: a triggered
  run carries no caller's credential, so the calls it makes to other services are refused unless
  the design says whose they are.
* `scope_kept_unwritten` - a scope re-ask round the Architect answered without a story:
  every issue it settled, it settled by stating the surface kept or reused, so the surfaces stay
  unwritten - the ceiling of what the design can reach.

* `scope_open_unasked` - an in-scope surface the finished design neither writes nor decides
  that no taken scope re-ask round named: the gate's `unwritten` event lists it under `open`, and
  the Architect was never asked about it.

* `scope_answer_dropped_story` - the answer to a scope ask of the Architect (rounds 1-3)
  lacks a story the sketch it answered had; the answer was taken, the finding says so.
* `scope_open` - an in-scope surface the finished design leaves without a story and
  without evidence: no decision names its term, or the one extra ask of the sketch
  (`scope_evidence`) ended with neither a story nor a component id for it. One finding per surface,
  with the ask's own words for what it needs there; the gate puts these **first**.

* `scope_not_needed` - a surface the one extra ask named that the answer stated `not
  needed` with a reason: one finding per surface with the term, the ask's words and the reason
  given, directly after the `scope_open` ones - a needed surface dropped with a sentence shows.
  Only a surface whose citation lay outside it is answered so; any other stays open.
* `scope_not_asked` - a surface the one extra ask could not name for its bound: "not
  asked for the bound", after the two above; it is not reported open.

* `reused_not_looked_up` - a `reused` decision whose cited component could not be looked
  up in the store (no caller, or the lookup failed): the decision stands unchecked, and
  this says so.

`left_out_findings` gathers them; the gate appends one sentence per finding to the delivery schedule's
`findings` (so `delivery.md` and the design backlog carry them to the Developer), stashes the list under
`ledger[LEFT_OUT_KEY]` and writes one `design_gate`/`left_out` event with the count per kind.
Everything here is pure and total: nothing raises on a shape it does not know.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

from autonomous_agent.activity import truncate
from autonomous_agent.nodes.scope import (
    Finding,
    in_scope_unwritten,
    open_surfaces,
    story_writes,
    term_surfaces,
)
from autonomous_agent.nodes.scope_evidence import (
    ANSWERED_NOT_NEEDED,
    NOT_LOOKED_UP,
    SCOPE_EVIDENCE_ISSUES_MAX,
    evidence_round,
    needed_there,
    reused_lookup,
)
from autonomous_agent.nodes.scope_followup import followup_note

#: The ledger key of the findings (a list of `{kind, text}`), and the `phase` of the gate's event.
LEFT_OUT_KEY = "design_left_out"
PHASE = "left_out"

#: The finding kinds, in the order the event counts them.
RESEARCH_UNANSWERED = "research_unanswered"
REUSED_UNCHECKED = "reused_unchecked"
TRIGGER_IDENTITY_UNSTATED = "trigger_identity_unstated"
SCOPE_KEPT_UNWRITTEN = "scope_kept_unwritten"
SCOPE_OPEN_UNASKED = "scope_open_unasked"
#: A surface still without a story and without a component id - reported first.
SCOPE_OPEN = "scope_open"
#: A surface the extra ask named, answered `not needed` with a stated reason.
SCOPE_NOT_NEEDED = "scope_not_needed"
#: A surface the extra ask could not name for its bound.
SCOPE_NOT_ASKED = "scope_not_asked"
#: The kinds the delivery schedule and `status.md` list before everything else, in this order.
FIRST_KINDS: tuple[str, ...] = (SCOPE_OPEN, SCOPE_NOT_NEEDED, SCOPE_NOT_ASKED)
#: A `reused` decision the store lookup could not check.
REUSED_NOT_LOOKED_UP = "reused_not_looked_up"
#: The answer to a scope ask lacks a story the sketch had.
SCOPE_ANSWER_DROPPED_STORY = "scope_answer_dropped_story"
KINDS: tuple[str, ...] = (
    RESEARCH_UNANSWERED,
    REUSED_UNCHECKED,
    TRIGGER_IDENTITY_UNSTATED,
    SCOPE_KEPT_UNWRITTEN,
    SCOPE_OPEN_UNASKED,
    SCOPE_OPEN,
    SCOPE_NOT_NEEDED,
    SCOPE_NOT_ASKED,
    REUSED_NOT_LOOKED_UP,
    SCOPE_ANSWER_DROPPED_STORY,
)
#: The finding kinds of the one look at the finished design
#: (`nodes/reach_reask.REACH_OPEN`, `REACH_NOT_NEEDED` - spelled here, that module is not
#: imported): the gate hands them to `left_out_event` with the kinds above, so they are counted.
REACH_KINDS: tuple[str, ...] = ("reach_open", "reach_not_needed")
#: The kinds that are about the scope: `status.md`'s `## Scope` findings list them too.
SCOPE_LEFT_OUT_KINDS: frozenset[str] = frozenset(
    {
        REUSED_UNCHECKED,
        SCOPE_KEPT_UNWRITTEN,
        SCOPE_OPEN_UNASKED,
        SCOPE_OPEN,
        SCOPE_NOT_NEEDED,
        SCOPE_NOT_ASKED,
        REUSED_NOT_LOOKED_UP,
        SCOPE_ANSWER_DROPPED_STORY,
    }
)
#: How much of the ask's words a `scope_open` finding quotes.
NEEDED_QUOTE_CHARS = 160

#: The ledger key the research dispatcher writes (`grounding.research_dispatch.UNANSWERED_KEY`).
UNANSWERED_KEY = "research_unanswered"
#: How much of a question and of its reason a finding quotes.
QUERY_QUOTE_CHARS = 200
WHY_QUOTE_CHARS = 160


#: The `research`/`job` statuses of a question that got no digest (`grounding.research.JOB_FAILED`,
#: `JOB_NOT_STARTED`, spelled here as the key above is).
_UNANSWERED_STATUSES = ("failed", "not-started")


def _text(value: Any) -> str:
    return " ".join(str(value or "").split())


def unanswered_research(ledger: Any, events: Iterable[Any]) -> list[dict[str, Any]]:
    """Every research question no attempt answered: the dispatcher's ledger entries, then the
    `research`/`job` events with `status: failed` or `not-started` (a question the stop kept
    from being asked) the ledger does not hold - a dispatching role that ran in another process
    leaves the events and no entry. One row per (role, dispatch, job), the ledger's first; an event
    gives its `query_whole` when the bound cut the query, else `query`. Pure, never raises.
    """
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()

    def add(item: Mapping[str, Any]) -> None:
        key = (str(item.get("role") or ""), str(item.get("dispatch")), str(item.get("job")))
        if key in seen:
            return
        seen.add(key)
        rows.append(
            {
                "role": key[0],
                "dispatch": item.get("dispatch"),
                "job": item.get("job"),
                "query": str(item.get("query_whole") or item.get("query") or ""),
                "why": str(item.get("why") or ""),
            }
        )

    stashed = ledger.get(UNANSWERED_KEY) if isinstance(ledger, Mapping) else None
    for item in stashed if isinstance(stashed, list) else []:
        if isinstance(item, Mapping):
            add(item)
    for event in events or ():
        if (
            isinstance(event, Mapping)
            and event.get("node") == "research"
            and event.get("phase") == "job"
            and event.get("status") in _UNANSWERED_STATUSES
        ):
            add(event)
    return rows


def unanswered_findings(rows: Iterable[Mapping[str, Any]]) -> list[Finding]:
    """One `research_unanswered` finding per row: who asked, what, and why no answer came."""
    return [
        Finding(
            RESEARCH_UNANSWERED,
            f"{row.get('role') or 'a role'} dispatch {row.get('dispatch')} job {row.get('job')} went "
            f"unanswered — {truncate(_text(row.get('query')), QUERY_QUOTE_CHARS)} — "
            f"{truncate(_text(row.get('why')), WHY_QUOTE_CHARS) or 'no reason recorded'}: "
            "the design was written without this answer; check what it assumes there",
        )
        for row in rows
    ]


#: What a `reused` reason cites: a store component id, or a route - a method and a path, or a path
#: of two segments or more.
_COMPONENT_ID = re.compile(r"[\w.\-]+@[\w.\-/]+::\S+")
_ROUTE = re.compile(
    r"\b(?:GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS)\s+/\S*|(?<![\w@:.])/[\w{}.\-:]+(?:/[\w{}.\-:]+)+"
)
_QUOTED = re.compile(r"'[^']*'|\"[^\"]*\"|“[^”]*”")
_WORD = re.compile(r"[A-Za-z][A-Za-z\-]+")
#: Words that say a thing is reused and nothing about what it does.
_REUSE_FILLER = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "been",
        "by",
        "component",
        "components",
        "does",
        "done",
        "endpoint",
        "endpoints",
        "existing",
        "for",
        "from",
        "go",
        "goes",
        "going",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "route",
        "routes",
        "reuse",
        "reused",
        "reuses",
        "reusing",
        "same",
        "service",
        "services",
        "so",
        "surface",
        "surfaces",
        "that",
        "the",
        "their",
        "these",
        "this",
        "those",
        "through",
        "to",
        "unchanged",
        "use",
        "used",
        "uses",
        "using",
        "via",
        "which",
        "with",
        "already",
    ]
)
#: How many words about behaviour a `reused` reason holds at least, beside what it cites.
REUSED_BEHAVIOUR_WORDS_MIN = 3


def reused_unchecked(design: Any) -> list[Finding]:
    """Each `reused` scope decision whose reason is not evidence: it cites no route and no
    component id, or it cites one and - the citation, the quoted words of the ask, the term and the
    filler of reuse set aside - holds fewer than `REUSED_BEHAVIOUR_WORDS_MIN` words on what that
    already does. `kept` and `reversed` are not read. Pure, never raises."""
    findings: list[Finding] = []
    for decision in getattr(design, "scope_decisions", None) or ():
        if str(getattr(decision, "decision", "")) != "reused":
            continue
        term = _text(getattr(decision, "term", ""))
        reason = _text(getattr(decision, "reason", ""))
        cited = [m.group(0) for m in (*_COMPONENT_ID.finditer(reason), *_ROUTE.finditer(reason))]
        if not cited:
            problem = "its reason cites no route or component"
        else:
            rest = _QUOTED.sub(" ", _ROUTE.sub(" ", _COMPONENT_ID.sub(" ", reason)))
            skip = _REUSE_FILLER | {w.lower() for w in _WORD.findall(term)}
            words = {w.lower() for w in _WORD.findall(rest)} - skip
            if len(words) >= REUSED_BEHAVIOUR_WORDS_MIN:
                continue
            problem = f"its reason cites {truncate(cited[0], 80)} and does not say what that does"
        findings.append(
            Finding(
                REUSED_UNCHECKED,
                f"'{term}' is decided `reused` and left out of the design, yet {problem}: nothing "
                "shows the existing route covers the new behaviour — name the route or component "
                "id and what it already does for the term, or give a story a path in the surface",
            )
        )
    return findings


#: A story's own words for "started by a schedule or a timer" and for "started by an event".
_TRIGGER = re.compile(
    r"""@Scheduled\b|\bcron\w*|\bscheduler\b|\bscheduled\s+(?:job|task|run|sweep|method)
    |\btimers?\b|\bperiodic(?:ally)?\b|\bnightly\b|\bsweeps?\b|\bsetInterval\b|\bfixed(?:Delay|Rate)\b
    |\bevery\s+(?:\d+|two|three|four|five|six|ten|few)?\s*(?:seconds?|minutes?|hours?|days?|nights?)\b
    |@\w*Listener\b|\b(?:event|message|topic|queue)\s+(?:listener|handler|consumer|subscriber)\b
    |\bsubscrib(?:es|ed|ing)\s+to\b|\blistens?\s+(?:to|on|for)\b|\btriggered\s+by\b
    |\bconsum(?:es|ing)\s+(?:the\s+|an?\s+|each\s+)?[\w.\-]*\s*(?:events?|messages?|topics?)\b""",
    re.IGNORECASE | re.VERBOSE,
)
#: A story's own words for the identity a run acts under.
_IDENTITY = re.compile(
    r"""\bact(?:s|ing)?\s+(?:as|under)\b|\bidentit(?:y|ies)\b|\bcredentials?\b|\btokens?\b
    |\b(?:service|system|technical|machine)\s+(?:account|user|principal)\b|\bbearer\b|\bapi\s*key\b
    |\bauthori[sz]ation\s+header\b|\bon\s+behalf\s+of\b|\b(?:no|without\s+an?)\s+caller\b
    |\b(?:runs?|calls?)\s+as\s+\w+|\bunauthenticated\b|\bno\s+auth""",
    re.IGNORECASE | re.VERBOSE,
)


#: The trigger words that are a job's *name* rather than its mechanism: a story can say them
#: about a job another story runs ("left for the sweep"), so alone they are a mention.
_TRIGGER_NAME = re.compile(
    r"""\bsweeps?\b|\bscheduler\b|\bscheduled\s+(?:job|task|run|sweep|method)|\btimers?\b
    |\bnightly\b|\bperiodic\b""",
    re.IGNORECASE | re.VERBOSE,
)
#: What introduces a job in a description: an indefinite article or a writing verb, at most two
#: words before the name, none of them a definite article ("a failure the sweep retries" refers),
#: or the name opening a sentence or a list item with no article ("`sweep(now)` walks the rows").
_INTRODUCES = re.compile(
    r"""(?:\b(?:an?|new|adds?|creates?|implements?|introduces?|registers?|schedules?|starts?|writes?
    |builds?)[\s`'"(*]+(?:(?!the\b)[\w.\-/]+[\s`'"(*]+){0,2}[`'"(*]?[\w.\-/]*
    |(?:^|[.;:]\s+|\s-\s+)[`'"(*]?)$""",
    re.IGNORECASE | re.VERBOSE,
)
#: How far around a trigger word another story's id is read as owning it.
_OWNER_WINDOW = 48


def _story_text(story: Any) -> str:
    parts = [getattr(story, "title", ""), getattr(story, "description", "")]
    for point in getattr(story, "integration_points", None) or ():
        parts += [getattr(point, "service", ""), getattr(point, "api", "")]
    return " ".join(_text(part) for part in parts)


def _written_text(story: Any) -> str:
    """What a story says it writes or exposes: its title, `emits`, `writes_under`, integration points."""
    parts = [getattr(story, "title", "")]
    for name in ("emits", "writes_under"):
        value = getattr(story, name, None)
        parts += list(value) if isinstance(value, (list, tuple)) else []
    for point in getattr(story, "integration_points", None) or ():
        parts += [getattr(point, "service", ""), getattr(point, "api", "")]
    return " ".join(_text(part) for part in parts)


def _owned_by_another(text: str, match: re.Match[str], others: Iterable[str]) -> bool:
    """Whether the words around a trigger give it to another story: `<id>'s <trigger>` shortly
    before it, or `<trigger> of|in|from|by <id>` after it, within the sentence."""
    ids = "|".join(re.escape(i) for i in others if i)
    if not ids:
        return False
    before = re.split(r"[.;]\s", text[max(0, match.start() - _OWNER_WINDOW) : match.start()])[-1]
    after = re.split(r"[.;]\s", text[match.end() : match.end() + _OWNER_WINDOW])[0]
    return bool(
        re.search(rf"(?<![\w\-])(?:{ids})(?:'s|’s)\s+(?:[\w\-`]+\s+){{0,2}}[`'\"(]?$", before)
        or re.match(rf"(?:\s+[\w\-`]+){{0,2}}\s+(?:of|in|from|by)\s+(?:{ids})(?![\w\-])", after)
    )


def runs_trigger(story: Any, other_ids: Iterable[str] = ()) -> str | None:
    """The words by which a story *runs* a scheduled or event-started job, `None` when it
    runs none - a story that only mentions a job, by name or as another story's, included. It runs
    one when what it writes names it (title, `emits`, `writes_under`, an integration point), or when
    its description declares the mechanism (an annotation, a cron, an interval, a subscription), or
    introduces the job by name ("add a nightly job", "new `sweep/…`"); a trigger the sentence gives
    to one of `other_ids` (`S-4's sweep`, `the job of S-4`) is not this story's. Wording-based: a
    job a description only refers to with a definite article ("the timer cancels…") while nothing
    the story writes names it reads as a mention. Pure, never raises."""
    others = [str(i) for i in other_ids or ()]
    written = _TRIGGER.search(_written_text(story))
    if written is not None:
        return _text(written.group(0))
    text = _text(getattr(story, "description", ""))
    for match in _TRIGGER.finditer(text):
        if _owned_by_another(text, match, others):
            continue
        named = _TRIGGER_NAME.fullmatch(match.group(0)) is not None
        if not named or _INTRODUCES.search(text[max(0, match.start() - 80) : match.start()]):
            return _text(match.group(0))
    return None


def trigger_identity_unstated(design: Any) -> list[Finding]:
    """Each story that runs a scheduled or event-started job and states no acting identity,
    read from the story's own title, description, `emits`, `writes_under` and integration points.
    A story without such a trigger, one that only mentions a job another story runs
    (`runs_trigger`), and one whose text names an identity, a credential or a token, is not
    a finding. Pure, never raises."""
    findings: list[Finding] = []
    stories = list(getattr(design, "stories", None) or ())
    ids = [str(getattr(s, "id", "")) for s in stories]
    for story in stories:
        own = str(getattr(story, "id", ""))
        trigger = runs_trigger(story, [i for i in ids if i != own])
        if trigger is None or _IDENTITY.search(_story_text(story)):
            continue
        findings.append(
            Finding(
                TRIGGER_IDENTITY_UNSTATED,
                f"{getattr(story, 'id', '?')} is started by a schedule or an event "
                f"('{trigger}') and states no identity it acts under: a triggered "
                "run carries no caller's credential, so its calls to other services may be refused "
                "— say in the story which identity (account, credential or token) those calls carry",
            )
        )
    return findings


def _count(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def scope_kept_unwritten(events: Iterable[Any]) -> list[Finding]:
    """Each taken scope re-ask round that settled issues and none by a story, read from the
    Architect's `scope_reask` events: `resolved.by_story == 0` and `resolved.by_decision > 0`. A
    round that failed, one where a story took a surface, one with every issue left (the `unwritten`
    event's `open` names those) and an event without `resolved` are not findings. Pure."""
    findings: list[Finding] = []
    for event in events or ():
        if not (
            isinstance(event, Mapping)
            and event.get("phase") == "scope_reask"
            and event.get("node") == "architect_design"
            and event.get("taken") is True
            and isinstance(event.get("resolved"), Mapping)
            # The extra ask's `by_decision` is a cited component; `scope_open` reads it.
            and event.get("kind") != "evidence"
        ):
            continue
        resolved = event["resolved"]
        by_decision, left = _count(resolved.get("by_decision")), _count(resolved.get("left"))
        if _count(resolved.get("by_story")) or not by_decision:
            continue
        total = by_decision + left
        findings.append(
            Finding(
                SCOPE_KEPT_UNWRITTEN,
                f"scope re-ask round {event.get('round', 1)} settled {by_decision} of {total} "
                f"in-scope surface(s) by a stated decision and none by a story ({left} left): they "
                "stay unwritten, which bounds what the design can reach — read each decision's "
                "reason against the ask, and give a story a path in a surface the ask needs changed",
            )
        )
    return findings


def scope_open_unasked(open_surfaces: Any, events: Iterable[Any]) -> list[Finding]:
    """Each in-scope surface the design leaves neither written nor decided (`open_surfaces`: the
    `open` list of the gate's `unwritten` event, `scope.open_surfaces`) that no taken `scope_reask`
    round of the Architect named among its `issues`: the sketch passed its scope reading
    and the finished design does not write the surface, so nobody asked. A surface a taken round
    named is not a finding - that round's `resolved` / `left` say how it ended; a round that failed
    asked nothing. A surface the extra ask's bound cut is `scope_not_asked`'s, not this
    one's. Pure, never raises."""
    events = list(events or ())
    asked: set[str] = set(_not_asked(evidence_round(events)))
    for event in events or ():
        if not (
            isinstance(event, Mapping)
            and event.get("phase") == "scope_reask"
            and event.get("node") == "architect_design"
            and event.get("taken") is True
        ):
            continue
        issues = event.get("issues")
        for issue in issues if isinstance(issues, list) else []:
            if isinstance(issue, Mapping):
                asked.add(str(issue.get("surface") or ""))
    surfaces = open_surfaces if isinstance(open_surfaces, (list, tuple)) else []
    return [
        Finding(
            SCOPE_OPEN_UNASKED,
            f"{surface} is in scope, yet no story writes it, no `scope_decisions` entry names "
            "its term and no re-ask round asked about it: the design passed it by unmarked — "
            "give a story a path in the surface, or state the decision (`kept`, `reused` with the "
            "route it reuses) in `scope_decisions`; a fact to read beside recall",
        )
        for surface in dict.fromkeys(str(s) for s in surfaces if s)
        if surface not in asked
    ]


def reused_not_looked_up(events: Iterable[Any]) -> list[Finding]:
    """One finding per `reused` decision the last lookup pass could not check, read from
    the `reused_lookup` event of the Architect's sketch or of the gate: a check recorded
    `not_looked_up` - no store caller, or every call failed. The decision stands; the finding
    says the citation is unchecked. Pure, never raises."""
    event = reused_lookup(events)
    checks = event.get("checks") if event is not None else None
    findings: list[Finding] = []
    for check in checks if isinstance(checks, list) else []:
        if not isinstance(check, Mapping) or check.get("verdict") != NOT_LOOKED_UP:
            continue
        findings.append(
            Finding(
                REUSED_NOT_LOOKED_UP,
                # The decision's own word - any decision no store could check is listed.
                f"'{_text(check.get('term'))}' is decided "
                f"`{_text(check.get('decision')) or 'reused'}` and leaves "
                f"{_text(check.get('surface'))} out of the design, and the store lookup of "
                f"{truncate(_text(check.get('component')), 120) or 'its citation'} was not possible "
                f"({_text(check.get('detail')) or 'no reason recorded'}): the decision stands "
                "unchecked — look the component up, or give a story a path in the surface",
            )
        )
    return findings


def scope_answer_dropped_story(events: Iterable[Any]) -> list[Finding]:
    """One finding per taken scope ask of the Architect whose answer lacks a story the
    sketch had, read from the `scope_reask` events' `dropped_stories` (rounds 1-3): the
    ids, the story counts, the surfaces no story of the answer writes, and - for the round
    that shared its call with the shape re-ask - that a shape change was asked too. The answer was
    taken; nothing was refused. An event without the field, a failed round and one that
    dropped nothing are not findings. A story whose surfaces the answer's stories still
    write is under the event's `merged_stories`, not `dropped_stories` - a round that only merged
    is no finding, and one that also dropped names the merges beside what it lost. A
    story whose surfaces are still written but whose requirement ids or emitted identifiers no
    absorbing story carries is dropped (`dropped_behaviour` on the event names what). Pure, never
    raises."""
    trace = [e for e in events or () if isinstance(e, Mapping)]
    shaped = any(
        e.get("node") == "architect_design"
        and e.get("phase") == "shape"
        and e.get("round") == 2
        and e.get("taken") is True
        for e in trace
    )
    findings: list[Finding] = []
    for event in trace:
        dropped = event.get("dropped_stories")
        if not (
            event.get("phase") == "scope_reask"
            and event.get("node") == "architect_design"
            and event.get("taken") is True
            and isinstance(dropped, list)
            and dropped
        ):
            continue
        round_ = event.get("round", 1)
        counts = event.get("stories")
        went = (
            f" (stories went from {_count(counts.get('before'))} to {_count(counts.get('after'))})"
            if isinstance(counts, Mapping)
            else ""
        )
        writes = event.get("dropped_writes")
        lost = (
            f"; no story writes {', '.join(str(s) for s in writes)} any more"
            if isinstance(writes, list) and writes
            else ""
        )
        also = (
            "; the same ask also asked for a shape change, which may merge stories"
            if shaped and round_ == 1
            else ""
        )
        # A story whose surface is still written and whose behaviour no absorbing story
        # carries - dropped, and the finding says what was lost.
        unkept = event.get("dropped_behaviour")
        for entry in unkept if isinstance(unkept, list) else []:
            if not (isinstance(entry, Mapping) and entry.get("id")):
                continue
            into = entry.get("into")
            names = ", ".join(str(i) for i in into) if isinstance(into, list) else ""
            what = [
                f"{label} {', '.join(str(v) for v in entry[key])}"
                for key, label in (("requirement_ids", "requirement"), ("emits", "identifier"))
                if isinstance(entry.get(key), list) and entry[key]
            ]
            lost += (
                f"; {entry['id']}'s surfaces are still written by {names or 'other stories'}, "
                f"which carry none of its {' and '.join(what) or 'behaviour'}"
            )
        merges = event.get("merged_stories")
        for merge in merges if isinstance(merges, list) else []:
            if isinstance(merge, Mapping) and merge.get("id"):
                into = merge.get("into")
                names = ", ".join(str(i) for i in into) if isinstance(into, list) else ""
                also += f"; {merge['id']} was merged into {names or 'another story'}"
        findings.append(
            Finding(
                SCOPE_ANSWER_DROPPED_STORY,
                f"the answer to scope ask round {round_} no longer holds "
                f"{', '.join(str(i) for i in dropped)}{went}{lost}{also}: the answer was taken as "
                "it is — check that what the dropped stories delivered is still in the design, "
                "and restore a story the ask did not name",
            )
        )
    return findings


def scope_open(
    stash: Any,
    design: Any,
    events: Iterable[Any],
    start_repo: str | None = None,
    unsupported: Mapping[str, str] | None = None,
) -> list[Finding]:
    """One finding per in-scope surface the finished design leaves **open**, sorted by
    surface: no story writes it, and either no `scope_decisions` entry names its term
    (`scope.open_surfaces`) or the Architect's one extra ask (`scope_evidence`, the `scope_reask`
    event of `kind: evidence`) recorded it `open` - asked for a story or for the id of the existing
    component of that surface that already does it, it got neither, or the ask failed;
    also a surface only a decision tied to an in-scope term. Each names the surface
    first, then the ask's own words for what it needs there and why it is open. A surface a story
    of the finished design writes is not open, whatever a round recorded. `unsupported`
    is `surface -> why` for the `reused` decisions the gate's own store lookup did not bear out,
    on a design no sketch lookup read. A surface the extra ask's bound cut is not
    reported here - `scope_not_asked` says it was not asked. Pure, never raises."""
    try:
        rows = {row["surface"]: row for row in in_scope_unwritten(stash, design, start_repo)}
        undecided = set(open_surfaces(stash, design, start_repo))
    except Exception:  # noqa: BLE001 - a shape this cannot read has no finding
        return []
    trace = list(events or ())
    extra = evidence_round(trace)
    for surface in _not_asked(extra):
        rows.pop(surface, None)
    recorded = extra.get("open") if extra is not None else None
    asked_open = {str(s) for s in recorded} if isinstance(recorded, list) else set()
    details: dict[str, str] = {}
    asked_terms: dict[str, str] = {}
    answers = extra.get("answers") if extra is not None else None
    for answer in answers if isinstance(answers, list) else []:
        if isinstance(answer, Mapping):
            details[str(answer.get("surface") or "")] = _text(answer.get("detail"))
            asked_terms[str(answer.get("surface") or "")] = _text(answer.get("term"))
    # A surface only a decision tied to an in-scope term, asked about and left open, is
    # no row of the terms' list; it is open as long as no story of the finished design writes it.
    try:
        written = set(story_writes(design, start_repo, set(term_surfaces(stash)) | asked_open))
    except Exception:  # noqa: BLE001 - a shape this cannot read adds no finding
        written = set(asked_open)
    for surface in sorted(asked_open - set(rows) - written):
        term = asked_terms.get(surface, "")
        rows[surface] = {"surface": surface, "terms": [term] if term else [], "decided": True}
    findings: list[Finding] = []
    for surface in sorted(rows):
        if surface in undecided:
            why = "no story writes it and no decision names its term"
        elif surface in asked_open:
            failed = extra is not None and extra.get("taken") is not True
            why = (
                "asked once more for a story or a component of this surface that already does "
                "it, "
                + ("and the ask failed" if failed else "it got neither")
                + (f" ({details[surface]})" if details.get(surface) else "")
            )
        elif surface in (unsupported or {}):
            why = f"the store does not bear out its decision ({(unsupported or {})[surface]})"
        else:
            continue
        terms = [str(t) for t in rows[surface].get("terms") or []]
        needed = truncate(needed_there(stash, terms), NEEDED_QUOTE_CHARS)
        said = f'the ask needs "{needed}" there' if needed else "the ask names it"
        stands = (
            "is kept out by a decision on an in-scope term and open"
            if rows[surface].get("decided")
            else "is in scope and open"
        )
        # The one ask after the rounds named it too - how that ended.
        why += followup_note(trace, surface)
        findings.append(
            Finding(
                SCOPE_OPEN,
                f"{surface} {stands} — {said} ('{terms[0] if terms else ''}'): {why}; "
                "the design does not change it — give a story a path in it, or name the existing "
                "component of this surface that already delivers it",
            )
        )
    return findings


def _not_asked(extra: Mapping[str, Any] | None) -> dict[str, Mapping[str, Any]]:
    """The surfaces the extra ask's bound cut, each with its entry (`not_asked` on the event)."""
    listed = extra.get("not_asked") if extra is not None else None
    return {
        str(item.get("surface")): item
        for item in (listed if isinstance(listed, list) else [])
        if isinstance(item, Mapping) and item.get("surface")
    }


def _unwritten_of(
    surfaces: Iterable[str], stash: Any, design: Any, start_repo: str | None
) -> list[str]:
    """`surfaces` without the ones a story of the finished design writes, sorted."""
    wanted = set(surfaces)
    try:
        written = set(story_writes(design, start_repo, set(term_surfaces(stash)) | wanted))
    except Exception:  # noqa: BLE001 - a design this cannot read writes nothing it can show
        written = set()
    return sorted(wanted - written)


def _ask_says(stash: Any, term: str) -> str:
    needed = truncate(needed_there(stash, [term] if term else []), NEEDED_QUOTE_CHARS)
    return f'the ask needs "{needed}" there' if needed else "the ask names it"


def scope_not_needed(
    stash: Any, design: Any, events: Iterable[Any], start_repo: str | None = None
) -> list[Finding]:
    """One finding per surface the Architect's one extra ask named that the answer stated `not
    needed`, sorted by surface, read from the event's `answers` (`answered: not_needed`):
    the surface first, then the term, the ask's own words for what it needs there and the reason
    given. The answer was accepted - the surface is not open - and this is where a needed surface
    dropped with a sentence shows. One a story of the finished design writes is not a finding.
    Pure, never raises."""
    extra = evidence_round(events)
    answers = extra.get("answers") if extra is not None else None
    given = {
        str(a.get("surface")): a
        for a in (answers if isinstance(answers, list) else [])
        if isinstance(a, Mapping) and a.get("answered") == ANSWERED_NOT_NEEDED and a.get("surface")
    }
    findings: list[Finding] = []
    for surface in _unwritten_of(given, stash, design, start_repo):
        term = _text(given[surface].get("term"))
        reason = truncate(_text(given[surface].get("detail")), WHY_QUOTE_CHARS + 40)
        findings.append(
            Finding(
                SCOPE_NOT_NEEDED,
                f"{surface} was answered `not needed` — {_ask_says(stash, term)} ('{term}'); the "
                f'reason given: "{reason or "none recorded"}": no story writes it and no '
                "component of it was cited — read the reason against the ask, and give a story a "
                "path in the surface if the ask needs it changed; a fact to read beside recall",
            )
        )
    return findings


def scope_not_asked(
    stash: Any, design: Any, events: Iterable[Any], start_repo: str | None = None
) -> list[Finding]:
    """One finding per surface the Architect's one extra ask could not name for its bound,
    sorted by surface, read from the event's `not_asked`: the surface, the kind it would
    have been asked as, the term and the ask's words. The Architect never saw it named, so it is
    not reported open. One a story of the finished design writes is not a finding. Pure, never
    raises."""
    cut = _not_asked(evidence_round(events))
    findings: list[Finding] = []
    for surface in _unwritten_of(cut, stash, design, start_repo):
        term = _text(cut[surface].get("term"))
        findings.append(
            Finding(
                SCOPE_NOT_ASKED,
                f"{surface} was not asked for the bound — the one extra scope ask names at most "
                f"{SCOPE_EVIDENCE_ISSUES_MAX} surfaces and this one "
                f"(`{_text(cut[surface].get('kind')) or 'unnamed'}`) was past it; "
                f"{_ask_says(stash, term)} ('{term}'): no story writes it and nobody asked — give "
                "a story a path in it, or name the existing component of this surface that "
                "already delivers it",
            )
        )
    return findings


def left_out_findings(
    ledger: Any,
    design: Any,
    events: Iterable[Any],
    open_surfaces: Any = None,
    *,
    stash: Any = None,
    start_repo: str | None = None,
    unsupported: Mapping[str, str] | None = None,
) -> list[Finding]:
    """Every finding of this module for one design: the open in-scope surfaces first
    (`scope_open` over `stash`), directly after them the ones answered `not needed` and
    the ones not asked for the bound, then the others in `KINDS` order; `open_surfaces` is the
    gate's list of in-scope surfaces neither written nor decided. Pure, never raises."""
    trace = list(events or ())
    return [
        *scope_open(stash, design, trace, start_repo, unsupported),
        *scope_not_needed(stash, design, trace, start_repo),
        *scope_not_asked(stash, design, trace, start_repo),
        *unanswered_findings(unanswered_research(ledger, trace)),
        *reused_unchecked(design),
        *trigger_identity_unstated(design),
        *scope_kept_unwritten(trace),
        *scope_open_unasked(open_surfaces, trace),
        *reused_not_looked_up(trace),
        *scope_answer_dropped_story(trace),
    ]


def open_first(sentences: Iterable[str], found: Iterable[Finding]) -> list[str]:
    """The delivery schedule's findings with `found` added: the `scope_open` sentences
    before everything the schedule already holds, then `scope_not_needed` and
    `scope_not_asked` (`FIRST_KINDS`) - the other kinds after it."""
    items = list(found)
    return [
        *delivery_sentences(f for kind in FIRST_KINDS for f in items if f.kind == kind),
        *sentences,
        *delivery_sentences(f for f in items if f.kind not in FIRST_KINDS),
    ]


def delivery_sentences(findings: Iterable[Finding]) -> list[str]:
    """The findings as the delivery schedule's `findings` carry them: `<kind>: <text>`."""
    return [f"{f.kind}: {f.text}" for f in findings]


def left_out_event(findings: Iterable[Finding]) -> dict[str, Any]:
    """The gate's one `left_out` event, on every accept: the count per kind (0 says "checked,
    none") and the findings."""
    items = list(findings)
    return {
        "node": "design_gate",
        "phase": PHASE,
        "counts": {
            kind: sum(1 for f in items if f.kind == kind) for kind in (*KINDS, *REACH_KINDS)
        },
        "findings": [f.as_dict() for f in items],
    }
