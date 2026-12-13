"""A scope decision is checked.

An in-scope surface the Architect's sketch leaves unwritten is not settled by a sentence: a
`scope_decisions` entry alone is no evidence. This module is the reading behind **one more
ask** of the sketch - at most one per design, after the re-ask and its one refusal (`scope.py`),
in the same conversation:

* `evidence_issues` - what the extra ask names: a surface a taken round named that the sketch still
  leaves unwritten under a stated decision whose reason is no evidence (`decided_without_story`);
  and a surface no story writes and no decision names that no taken round put to the
  Architect (`unwritten_unasked`).
* `evidence_prompt` - the ask, per surface: a story that writes it, or the id of the existing
  component that already delivers what the ask says there.
* `judge` - how each surface stands in a sketch: `story` (a `writes_under` path lies in it),
  `component` (its decision's reason cites a component that bears it out), `not_needed`
  or `none`.

A `reused` decision is looked up in the store (`check_reused`, `StoreLookup`
over the store's `search_code` caller). It passes only when a component its reason cites **lies in
the surface** the decision is about, **the store holds it**, and **its name or route mentions a
word of the outcome** the ask names there (`outcome_words`: the term's `ask_phrase` without the
scope terms' own words). One that fails joins the extra ask with the lookup's result
(`reused_unsupported`); without a store it stands and the record says the lookup was not
possible. A decision that is not `reused` is evidenced by a component id the store holds.

A scope answer is evidence. A decision whose term phrases no outcome is
not `supported`: it is `outcome_unstated` and is asked about. A surface a taken round settled by a
decision and no story is asked about whatever its decision cites, unless the lookup bears the
decision out; one kept by a decision no round named is asked too (`decided_unasked`), also when
only the decision ties it to an in-scope term (`decided_rows`). A component answers a surface only
when it lies in **that** surface and serves the outcome the ask phrases; a citation outside its
surface is asked for one inside it or for a stated `not needed`, never for a story.

`<surface>: not needed` answers a surface only with a reason, in
the decision's reason (`not_needed_reason`: `NOT_NEEDED_REASON_WORDS_MIN` words after the phrase
that are neither function words nor the surface's own name, and not the earlier decision repeated
word for word). Every such answer is a finding (`left_out.scope_not_needed`), listed directly
after the open ones. It answers only a surface whose citation lay outside it
(`outside_surface`) - anywhere else the surface stays open (`NOT_NEEDED_NO_ANSWER`). The
surfaces past the ask's bound (`within_bound`) are
**not asked**: they are not judged on the answer and never read `open`
(`left_out.scope_not_asked`).

The length of a `not needed` reason is not its test. No model is asked; the
reason is read against the record (`not_needed_stands`): it must **name the outcome** - a word of
what the ask says for the term (`ask_words`) - and **name what carries it instead**: a story of
the answer's sketch by its id, or a component of another surface that the store holds. A term the
ask does not phrase gives nothing to read a reason against, so it cannot be answered so. A
component answer where the ask phrases no outcome is read
against the ask's words where it has any. What fails is `none`: open, never accepted.

Two words agree as **one word**, not as a shared stem (`same_word`: equal,
or one stem of four letters or more under an inflection each), so `stat` does not open
`station`. A handler whose name says nothing of the outcome fails and is asked. And a
decision - whatever its word - whose citation lies in its
surface and that no store could check is **recorded**: a `not_looked_up` check with the
decision's word, `unchecked` on the answer; it stands, never silently.

A story an answer merged into others is merged only when they carry what
it delivered (`behaviour_lost`: its requirement ids, on a design its emitted identifiers).

Records. A `scope_reask` event over the trace's event budget is cut to it
(`fit_scope_event`: `left` first, then the other unbounded lists from the end, `cut` and
`truncated_here` saying what was kept). The ask's `(+n more)` line says those surfaces are not
asked, and `evidence_prompt` holds `EVIDENCE_PROMPT_MAX_CHARS` itself - shorter quotes, then
shorter lines, never a dropped surface. The terms a rule reads and the workspace's start
repository are on one `scope_terms` event per sketch (`scope_terms_event`; `stash_of` rebuilds
the record from it), so a rule is replayed without the requirements artifact.

The outcome test reads a cited component's name or route only, not what the store's answer
says the component does. The lookup's own answer holds, per hit, a type, a name, a file, a
signature, a docstring and a summary. A check of a component the store holds carries
`described` - what the store's answer says of it (`described_in`, `DESCRIBED_CHARS`) - from
the call the lookup already made: a record only, which no verdict reads.

A surface answered `none` is **open**: `left_out.scope_open` makes it a finding the design gate puts
first. Everything here is pure and total: findings, never refusals, and nothing raises on a shape it
does not know.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from autonomous_agent.activity import MAX_EVENT_BYTES, truncate
from autonomous_agent.nodes.scope import (
    _norm_term,
    _stashed_terms,
    in_scope_unwritten,
    surface_of,
    term_surfaces,
    unwritten_rows,
    write_surface,
)

#: The extra ask's `round` on its `scope_reask` event (1 is the re-ask, 2 its one refusal) and the
#: `kind` that tells it from them.
EVIDENCE_ROUND = 3
EVIDENCE_KIND = "evidence"
#: What the extra ask names. A surface a taken round named, still unwritten, under a decision
#: whose reason is no evidence.
DECIDED_WITHOUT_STORY = "decided_without_story"
#: A surface no story writes and no decision names that no taken round put to the Architect.
UNWRITTEN_UNASKED = "unwritten_unasked"
#: A `reused` decision on an unwritten in-scope surface that the store lookup does not bear out.
REUSED_UNSUPPORTED = "reused_unsupported"
#: A surface left unwritten under a decision that no taken round asked about - the first
#: sketch stated it - and that nothing bears out.
DECIDED_UNASKED = "decided_unasked"
#: The order the issues are asked in, so the ask's bound cuts the least likely to matter.
ISSUE_ORDER: tuple[str, ...] = (
    REUSED_UNSUPPORTED,
    DECIDED_WITHOUT_STORY,
    UNWRITTEN_UNASKED,
    DECIDED_UNASKED,
)
#: The verdicts of `check_reused`, and the phase of the event that records one lookup pass.
SUPPORTED = "supported"
NO_CITATION = "no_citation"
OUTSIDE_SURFACE = "outside_surface"
NOT_FOUND = "not_found"
OUTCOME_UNSERVED = "outcome_unserved"
#: The component exists in the surface, and the ask phrases no outcome its name could show.
OUTCOME_UNSTATED = "outcome_unstated"
NOT_LOOKED_UP = "not_looked_up"
REUSED_LOOKUP_PHASE = "reused_lookup"
LOOKUP_STORE = "store"
LOOKUP_NOT_POSSIBLE = "not possible"
#: How many `search_code` calls one design's scope lookups make at most, and how many of one
#: decision's cited components are looked up.
REUSED_LOOKUP_MAX = 12
REUSED_CITED_MAX = 2
#: A component's leaf name shorter than this is searched together with its owner's name.
LOOKUP_LEAF_MIN_CHARS = 4
#: A word of an outcome and a word of a name agree when they are one word: equal, or
#: one stem of this length or more under an inflection each.
OUTCOME_WORD_MIN_CHARS = 4
#: The endings two forms of one word may differ by.
_INFLECTIONS: tuple[str, ...] = ("", "s", "es", "e", "d", "ed", "ing", "er", "ers")
#: How much of what the store's answer says of a component a check records, and the fields
#: of a hit it is read from, in the order written.
DESCRIBED_CHARS = 240
_DESCRIBED_FIELDS: tuple[str, ...] = ("signature", "docstring", "summary")
#: How many surfaces the extra ask quotes, and how much of the ask's words per surface.
#: At 8 surfaces the ask stays under `EVIDENCE_PROMPT_MAX_CHARS`, the most characters it holds.
SCOPE_EVIDENCE_ISSUES_MAX = 8
EVIDENCE_PROMPT_MAX_CHARS = 5000
NEEDED_QUOTE_CHARS = 80
DETAIL_QUOTE_CHARS = 160
#: How a surface stands: a story writes it, a decision cites a component for it, or neither.
ANSWERED_STORY = "story"
ANSWERED_COMPONENT = "component"
ANSWERED_NONE = "none"
#: A citation outside its surface was asked about, and the answer states that the surface
#: needs no change for this ask (`NOT_NEEDED_WORDS` beside the surface's name, in the reason).
#: Only with a reason (`not_needed_reason`), and only for such a citation.
ANSWERED_NOT_NEEDED = "not_needed"
NOT_NEEDED_WORDS = "not needed"
#: How many distinct words a `not needed` reason holds at least after the phrase, function
#: words and the words of the surface's own name set aside.
NOT_NEEDED_REASON_WORDS_MIN = 4
#: The paragraph of the ask's fixed text that offers the answer - said only when the ask
#: holds a citation outside its surface, and only for such a surface; it requires a reason.
OUTSIDE_SURFACE_PARAGRAPH = (
    "[outside its surface]: the decision cites a component of another surface, and no "
    "story is asked for - cite a component that lies in the surface itself, or, when "
    "this ask needs no change there, write `<surface>: not needed` and why in the "
    "decision's reason: quote the ask's words given on the surface's line and name the story "
    "of this sketch (its id) or the component of another surface that delivers them instead - "
    "in your own words beyond the phrase, not the earlier decision repeated. This answer is "
    "taken only for a surface marked so, and each is listed as a finding beside the open ones."
)
#: What the record says of a `not needed` reason that fails one of its two readings.
NOT_NEEDED_OUTCOME_UNNAMED = "`not needed` names nothing of what the ask says there"
NOT_NEEDED_UNPHRASED = (
    "`not needed` cannot be read against the ask: it phrases nothing for the term"
)
NOT_NEEDED_NO_CARRIER = (
    "`not needed` names no story of the sketch and no component of another surface that the "
    "store holds as delivering it instead"
)
#: What the record says of `not needed` stated for any other asked surface.
NOT_NEEDED_NO_ANSWER = (
    "`not needed` does not answer this surface: it is taken only where the decision asked "
    "about cited a component of another surface"
)

#: A store component id inside a sentence, and the punctuation a sentence leaves on its end.
_COMPONENT_ID = re.compile(r"[\w.\-]+@[\w.\-/]+::[^\s,;'\"`()\[\]]+")
_ID_TRAIL = ".:!?"


def component_ids(text: Any) -> list[str]:
    """Every store component id a sentence cites, in order, once each. Pure."""
    found = (m.group(0).rstrip(_ID_TRAIL) for m in _COMPONENT_ID.finditer(str(text or "")))
    return list(dict.fromkeys(i for i in found if not i.endswith("::")))


#: A `search_code` caller: a query in, the result's text out (`error: ...` text on a failure) -
#: `grounding.consumers.SearchCaller`, spelled here so this module imports nothing of the gate's.
SearchCaller = Callable[[str], str]

#: Words of an ask that say nothing of an outcome.
_FUNCTION_WORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "been",
        "both",
        "by",
        "can",
        "each",
        "either",
        "every",
        "for",
        "from",
        "had",
        "has",
        "have",
        "her",
        "his",
        "in",
        "is",
        "it",
        "its",
        "may",
        "must",
        "no",
        "nor",
        "not",
        "of",
        "on",
        "or",
        "our",
        "shall",
        "so",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "was",
        "were",
        "when",
        "where",
        "which",
        "who",
        "whose",
        "will",
        "with",
        "within",
        "without",
    ]
)
_WORD = re.compile(r"[A-Za-z][A-Za-z]+")
_CAMEL = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+")


def _words(text: Any) -> list[str]:
    return [w.lower() for w in _WORD.findall(str(text or ""))]


def outcome_words(stash: Any, term: str) -> list[str]:
    """The words of the outcome the ask names for `term`: its stashed `ask_phrase` - the
    ask's own words the term answers - without the words of any scope term (they name actors,
    surfaces and data, not what happens), function words and words under three letters. In the
    phrase's order, once each; `[]` when the ask does not phrase it. Pure."""
    terms = _stashed_terms(stash)
    own = next((t for t in terms if _norm_term(str(t.get("term", ""))) == _norm_term(term)), None)
    if own is None:
        return []
    named = {w for t in terms for w in _words(t.get("term"))}
    return list(
        dict.fromkeys(
            w
            for w in _words(own.get("ask_phrase"))
            if len(w) >= 3 and w not in named and w not in _FUNCTION_WORDS
        )
    )


def ask_words(stash: Any, term: str) -> list[str]:
    """The words an answer for `term` is read against: the outcome the ask names
    (`outcome_words`), else - every word of the phrase being a scope term's - the phrase's own
    words (function words and words under three letters aside), in its order, once each. `[]`
    when the ask does not phrase the term: nothing can be read against it. Pure."""
    outcome = outcome_words(stash, term)
    if outcome:
        return outcome
    return list(
        dict.fromkeys(
            w
            for w in _words(needed_there(stash, [term]))
            if len(w) >= 3 and w not in _FUNCTION_WORDS
        )
    )


def component_name(component_id: str) -> str:
    """What a component id says of the component: its path, name or route, without the space and
    the trailing `#arity:hash`."""
    return str(component_id).split("::", 1)[-1].split("#", 1)[0]


def name_words(component_id: str) -> list[str]:
    """The words of a component's name or route: split at punctuation and at camel-case humps."""
    return [m.group(0).lower() for m in _CAMEL.finditer(component_name(component_id))]


def serving_word(outcome: Iterable[str], component_id: str) -> str:
    """The first word of `outcome` the component's name or route mentions - one opens the other
    (`refunded` / `refund`), both `OUTCOME_WORD_MIN_CHARS` long or equal - else `""`."""
    return said_word(outcome, name_words(component_id))


def _stems(word: str) -> set[str]:
    """What `word` is without one inflection (`_INFLECTIONS`), each `OUTCOME_WORD_MIN_CHARS` long
    or more: also with a doubled last letter single (`cancell` / `cancel`) and a last `i` as `y`
    (`notifi` / `notify`)."""
    out: set[str] = set()
    for ending in _INFLECTIONS:
        if ending and not word.endswith(ending):
            continue
        stem = word[: len(word) - len(ending)] if ending else word
        forms = {stem}
        if len(stem) > 1 and stem[-1] == stem[-2]:
            forms.add(stem[:-1])
        if stem.endswith("i"):
            forms.add(stem[:-1] + "y")
        out |= {form for form in forms if len(form) >= OUTCOME_WORD_MIN_CHARS}
    return out


def same_word(word: str, name: str) -> bool:
    """Whether a word of an outcome and a word of a name or a reason are the same word:
    equal, or forms of one stem (`refund` / `refunded`, `releases` / `released`). A shared
    opening is not enough - `stat` is not `station`. Pure."""
    one, other = str(word).lower(), str(name).lower()
    return one == other or bool(_stems(one) & _stems(other))


_agree = same_word


def said_word(wanted: Iterable[str], said: Iterable[str]) -> str:
    """The first word of `wanted` that `said` holds (`_agree`), else `""`."""
    held = list(said)
    return next((word for word in wanted if any(_agree(word, name) for name in held)), "")


def lookup_query(component_id: str) -> str:
    """What the store is searched for to find a component: a route's path, else the component's
    leaf name - with its owner's name when the leaf is under `LOOKUP_LEAF_MIN_CHARS`."""
    name = component_name(component_id)
    if name.startswith("route:"):
        return name.split(":", 2)[-1]
    parts = [p for p in name.split(".") if p]
    if not parts:
        return name
    if len(parts[-1]) < LOOKUP_LEAF_MIN_CHARS and len(parts) > 1:
        return " ".join(parts[-2:])
    return parts[-1]


def _hit_of(data: Any, stem: str) -> Mapping[str, Any] | None:
    """The hit of a decoded store answer whose `id` is `stem` (its `#arity:hash` aside)."""
    if isinstance(data, Mapping):
        if str(data.get("id") or "").split("#", 1)[0] == stem:
            return data
        data = list(data.values())
    if isinstance(data, list):
        for value in data:
            if isinstance(value, Mapping | list) and (found := _hit_of(value, stem)) is not None:
                return found
    return None


def described_in(text: Any, component_id: str) -> str:
    """What a store answer says of one component, within `DESCRIBED_CHARS`: from the
    answer's hit with that id its type, name and `file:line`, then its signature, docstring and
    summary where the store holds any; from an answer that is not the store's JSON, the line
    that carries the id. `""` when the answer does not hold the component. A record only: no
    verdict reads it. Pure, never raises."""
    try:
        stem = str(component_id).split("#", 1)[0]
        raw = str(text or "")
        if not stem or stem not in raw or raw.startswith("error:"):
            return ""
        try:
            hit = _hit_of(json.loads(raw), stem)
        except ValueError:
            line = next((ln for ln in raw.splitlines() if stem in ln), "")
            return truncate(" ".join(line.split()), DESCRIBED_CHARS)
        if hit is None:
            return ""
        where = str(hit.get("file_path") or hit.get("file") or "")
        line_no = hit.get("start_line") or hit.get("line")
        head = [
            str(hit.get("type") or ""),
            str(hit.get("name") or hit.get("qualified_name") or ""),
            f"{where}:{line_no}" if where and line_no else where,
        ]
        said = [" ".join(part.split()) for part in head if part.strip()]
        said += [
            f"{key}: {' '.join(str(hit[key]).split())}"
            for key in _DESCRIBED_FIELDS
            if str(hit.get(key) or "").strip()
        ]
        return truncate(" | ".join(said), DESCRIBED_CHARS)
    except Exception:  # noqa: BLE001 - a record, never a raise
        return ""


def described_by(lookup: Any, component_id: str) -> str:
    """`lookup.described(component_id)`, `""` for a lookup that keeps no such record."""
    try:
        return str(lookup.described(component_id) or "")
    except Exception:  # noqa: BLE001 - a record, never a raise
        return ""


class StoreLookup:
    """Whether the store holds a component id, asked through its `search_code` caller: one
    call per id - the component's name or route, in the id's own space when the caller takes space
    ids - answered `True` when the result's text carries the id (its `#arity:hash` aside), `False`
    when it does not, `None` when the call failed or the bound of `max_calls` is spent. An id is
    asked once. What the answer says of the id is kept (`described`). Never raises."""

    def __init__(self, caller: Any, max_calls: int = REUSED_LOOKUP_MAX) -> None:
        self._caller = caller
        self._max = max_calls
        self._known: dict[str, bool | None] = {}
        self._described: dict[str, str] = {}
        self.calls = 0
        self.elapsed_s = 0.0

    def holds(self, component_id: str) -> bool | None:
        stem = str(component_id).split("#", 1)[0]
        if stem in self._known:
            return self._known[stem]
        if self.calls >= self._max:
            return None
        self.calls += 1
        started = time.monotonic()
        try:
            text = self._ask(lookup_query(component_id), stem.split("::", 1)[0])
        except Exception as exc:  # noqa: BLE001 - a caller that raises is a lookup that failed
            text = f"error: {type(exc).__name__}: {exc}"
        self.elapsed_s += time.monotonic() - started
        found: bool | None = None if text.startswith("error:") else stem in text
        self._known[stem] = found
        if found:
            self._described[stem] = described_in(text, stem)
        return found

    def described(self, component_id: str) -> str:
        """What the store's answer said of a component `holds` found, else `""`."""
        return self._described.get(str(component_id).split("#", 1)[0], "")

    def _ask(self, query: str, space: str) -> str:
        if getattr(self._caller, "accepts_space_ids", False) and "@" in space:
            text = str(self._caller(query, [space]))
            if not text.startswith("error:"):
                return text
        return str(self._caller(query))


@dataclass(frozen=True)
class ReusedCheck:
    """How one `reused` decision stands for one surface (`check_reused`)."""

    term: str
    surface: str
    verdict: str
    component: str = ""
    detail: str = ""
    cited: list[str] = field(default_factory=list)
    outcome: list[str] = field(default_factory=list)
    #: The decision's own word, recorded when it is not `reused`.
    word: str = "reused"
    #: What the store's answer says of the component the verdict is about - a record.
    described: str = ""

    @property
    def passes(self) -> bool:
        """Supported by the lookup, or not looked up - which stands unchecked.
        A component of the surface under a term that phrases no outcome does not pass."""
        return self.verdict in (SUPPORTED, NOT_LOOKED_UP)

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "term": self.term,
            "surface": self.surface,
            "verdict": self.verdict,
            "cited": list(self.cited),
            "outcome": list(self.outcome),
        }
        if self.component:
            out["component"] = self.component
        if self.detail:
            out["detail"] = self.detail
        if self.word and self.word != "reused":
            out["decision"] = self.word
        if self.described:
            out["described"] = self.described
        return out


def check_reused(
    stash: Any,
    surface: str,
    term: str,
    reason: Any,
    lookup: StoreLookup | None,
    word: str = "reused",
) -> ReusedCheck:
    """One decision against the store, for one unwritten surface (a `reused` one or
    any other, `word` being the decision's own).

    * `no_citation` - the reason cites no component id;
    * `outside_surface` - every cited component lies in another surface: it shows that surface
      does something, not this one (no call is made, with or without a store);
    * `not_looked_up` - no store caller, or every lookup failed: the decision stands
      unchecked, and the record says so;
    * `not_found` - the store holds none of the cited components of this surface;
    * `outcome_unstated` - one exists, and the ask phrases no outcome for the term
      (`outcome_words` is empty): nothing shows that the component does what the ask wants;
    * `outcome_unserved` - one exists, and neither its name nor its route mentions a word of the
      outcome the ask names (`outcome_words`): a reader is not a handler for what the ask wants;
    * `supported` - one exists and its name or route mentions the outcome the ask phrases.

    Pure but for the lookup; never raises."""
    cited = component_ids(reason)
    outcome = outcome_words(stash, term)

    def made(verdict: str, component: str = "", detail: str = "", about: str = "") -> ReusedCheck:
        # `about` is the held component the verdict speaks of; what the store said of it.
        described = described_by(lookup, about) if about else ""
        return ReusedCheck(
            term, surface, verdict, component, detail, cited, outcome, word, described
        )

    if not cited:
        return made(NO_CITATION, detail=f"`{word}` cites no component id")
    inside = [c for c in cited if surface_of(c) == surface]
    if not inside:
        return made(
            OUTSIDE_SURFACE,
            detail=f"`{word}` cites {cited[0]}, which lies in {surface_of(cited[0])}, not in "
            "this surface",
        )
    if lookup is None:
        return made(NOT_LOOKED_UP, inside[0], "no store caller: the citation was not looked up")
    held: list[str] = []
    answered = False
    for component in inside[:REUSED_CITED_MAX]:
        found = lookup.holds(component)
        answered = answered or found is not None
        if found:
            held.append(component)
    if not answered:
        return made(NOT_LOOKED_UP, inside[0], "the store lookup failed: the citation is unchecked")
    if not held:
        return made(
            NOT_FOUND, detail=f"`{word}` cites {inside[0]}, and the store holds no such component"
        )
    if not outcome:
        return made(
            OUTCOME_UNSTATED,
            held[0],
            f"`{word}` cites {component_name(held[0])}, which exists, and the ask's words for "
            f"'{term}' name no outcome its name could show",
            held[0],
        )
    serving = next((c for c in held if serving_word(outcome, c)), "")
    if serving:
        return made(SUPPORTED, serving, about=serving)
    return made(
        OUTCOME_UNSERVED,
        detail=f"`{word}` cites {component_name(held[0])}, which exists, and its name says "
        f"nothing of {' / '.join(outcome[:4])}",
        about=held[0],
    )


@dataclass(frozen=True)
class EvidenceIssue:
    """One surface the extra ask names: why (`kind`), the surface, the term that cites it, the ask's
    own words the term answers (`needed`, what the ask needs there) and what was read (`detail`).
    `verdict` is the lookup's reading of the decision asked about, `reason` its words."""

    kind: str
    surface: str
    term: str
    needed: str = ""
    detail: str = ""
    verdict: str = ""
    reason: str = ""

    def as_dict(self) -> dict[str, str]:
        """The event's entry - the shape of the other rounds' issues, with the verdict of a
        decision that cited a component."""
        out = {"kind": self.kind, "surface": self.surface, "term": self.term}
        if self.verdict and self.verdict != NO_CITATION:
            out["verdict"] = self.verdict
        return out


@dataclass(frozen=True)
class Standing:
    """How one surface stands in a sketch (`judge`)."""

    surface: str
    term: str
    answered: str
    decision: str = ""
    component: str = ""
    detail: str = ""
    needed: str = ""
    #: The lookup behind a `reused` decision, when one was read.
    check: ReusedCheck | None = None
    #: How the decision reads against the store, whatever its word; its reason.
    verdict: str = ""
    reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "surface": self.surface,
            "term": self.term,
            "answered": self.answered,
        }
        for key in ("decision", "component", "detail"):
            if getattr(self, key):
                out[key] = getattr(self, key)
        verdict = self.verdict or (self.check.verdict if self.check is not None else "")
        if verdict:
            out["verdict"] = verdict
        if self.unchecked:
            # Taken, and nothing could look the citation up.
            out["unchecked"] = True
        return out

    @property
    def unchecked(self) -> bool:
        """A decision that stands on a citation no store could check."""
        return self.answered == ANSWERED_COMPONENT and self.verdict == NOT_LOOKED_UP


def needed_there(stash: Any, terms: Iterable[str]) -> str:
    """The ask's own words the first of `terms` with any answers (`ask_phrase`), else `""`."""
    by_term = {_norm_term(str(t.get("term", ""))): t for t in reversed(_stashed_terms(stash))}
    for term in terms:
        phrase = " ".join(
            str((by_term.get(_norm_term(term)) or {}).get("ask_phrase") or "").split()
        )
        if phrase:
            return phrase
    return ""


def _written(
    stash: Any, writes: Iterable[Iterable[str]], start_repo: str | None, known: Iterable[str] = ()
) -> set[str]:
    """The surfaces the stories write (`scope.write_surface` over the terms' and `known` names)."""
    names = set(term_surfaces(stash)) | set(known)
    return {write_surface(str(p), start_repo, names) for paths in writes for p in paths} - {""}


def decided_rows(
    stash: Any,
    writes: Iterable[Iterable[str]],
    decisions: Iterable[Any],
    start_repo: str | None = None,
    listed: Iterable[str] = (),
) -> list[dict[str, Any]]:
    """The surfaces only a decision ties to an in-scope term, sorted, in the shape of
    `scope.unwritten_rows`: a `scope_decisions` entry on an `in_scope` term whose reason cites a
    component of a surface no story writes and no in-scope term lists (`listed`: the surfaces
    already read). The Architect named the surface for that term and left it out. A decision on a
    term that is not in scope asks nothing. Pure, never raises."""
    in_scope = {
        _norm_term(str(t.get("term", "")))
        for t in _stashed_terms(stash)
        if t.get("resolution") == "in_scope"
    }
    cited: dict[str, list[str]] = {}
    for decision in decisions or ():
        term = str(getattr(decision, "term", "") or "")
        if _norm_term(term) not in in_scope:
            continue
        for component in component_ids(getattr(decision, "reason", "")):
            surface = surface_of(component)
            if surface and term not in cited.setdefault(surface, []):
                cited[surface].append(term)
    skip = set(listed) | _written(stash, writes, start_repo, cited)
    return [
        {"surface": surface, "terms": cited[surface], "stories": []}
        for surface in sorted(set(cited) - skip)
    ]


def _decision_for(surface: str, terms: Sequence[str], decisions: Iterable[Any]) -> Any:
    """The `scope_decisions` entry that speaks for `surface`: among the entries on one of
    the surface's `terms`, the one whose reason cites a component of the surface, else one whose
    reason names it, else the entry on the first term that has one (the last such
    entry). `None` when no entry names a term of the surface."""
    wanted = [_norm_term(t) for t in terms]
    best: tuple[int, int, int] | None = None
    found: Any = None
    for position, decision in enumerate(decisions or ()):
        term = _norm_term(getattr(decision, "term", ""))
        if term not in wanted:
            continue
        reason = str(getattr(decision, "reason", "") or "")
        if any(surface_of(c) == surface for c in component_ids(reason)):
            rank = 0
        elif surface and surface.lower() in reason.lower():
            rank = 1
        else:
            rank = 2
        key = (rank, wanted.index(term), -position)
        if best is None or key < best:
            best, found = key, decision
    return found


def _same_words(one: Any, other: Any) -> bool:
    return " ".join(str(one or "").lower().split()) == " ".join(str(other or "").lower().split())


def says_not_needed(reason: Any, surface: str) -> bool:
    """Whether a decision's reason states that `surface` needs no change for this ask:
    the surface's name and the words `not needed`, in any case."""
    text = " ".join(str(reason or "").lower().split())
    return bool(surface) and surface.lower() in text and NOT_NEEDED_WORDS in text


def not_needed_reason(reason: Any, surface: str, earlier: Any = None) -> str:
    """The reason a decision gives for leaving `surface` unchanged, or `""` when it gives
    none that counts: the reason must name the surface and say `not needed` (`says_not_needed`),
    hold after the phrase at least `NOT_NEEDED_REASON_WORDS_MIN` distinct words that are neither
    function words nor words of the surface's own name, and must not be `earlier` - the reason of
    the decision the ask was about - repeated word for word. Returns
    the words after the phrase. Pure, never raises."""
    if not says_not_needed(reason, surface):
        return ""
    if earlier and _same_words(reason, earlier):
        return ""
    text = " ".join(str(reason or "").split())
    tail = text[text.lower().index(NOT_NEEDED_WORDS) + len(NOT_NEEDED_WORDS) :].strip(" -:,.;—–")
    own = set(_words(surface))
    said = {w for w in _words(tail) if w not in _FUNCTION_WORDS and w not in own}
    return tail if len(said) >= NOT_NEEDED_REASON_WORDS_MIN else ""


def _names_story(text: str, stories: Iterable[str]) -> str:
    """The first of `stories` (ids of a sketch) that `text` names as a whole word, else `""`."""
    for story in stories:
        if story and re.search(rf"(?<![\w-]){re.escape(str(story))}(?![\w-])", text):
            return str(story)
    return ""


def not_needed_stands(
    stash: Any,
    surface: str,
    term: str,
    reason: Any,
    earlier: Any = None,
    stories: Iterable[str] = (),
    lookup: StoreLookup | None = None,
) -> tuple[bool, str]:
    """Whether a `not needed` reason answers `surface`, and why not when it does not:
    `(True, "")`, or `(False, <what the record says>)`. Beyond a reason that counts
    (`not_needed_reason`: own words, not `earlier` repeated) the words after the phrase must

    * name the outcome - a word of what the ask says for `term` (`ask_words`); a term the ask
      does not phrase gives nothing to read the reason against, and is not answered so;
    * name what carries it instead - one of `stories` (the ids of the answer's sketch) as a whole
      word, or a component of another surface that `lookup` holds (without a store nothing shows
      such a component exists, so only a story counts).

    No model is asked. Pure but for the lookup; never raises."""
    tail = not_needed_reason(reason, surface, earlier)
    if not tail:
        if earlier and _same_words(reason, earlier):
            return False, (
                "the decision is repeated as it stood: `not needed` was the reason asked about"
            )
        return False, "`not needed` is stated with no reason beyond the phrase"
    wanted = ask_words(stash, term)
    if not wanted:
        return False, NOT_NEEDED_UNPHRASED
    if not said_word(wanted, _words(tail)):
        return False, f"{NOT_NEEDED_OUTCOME_UNNAMED} ({' / '.join(wanted[:4])})"
    if _names_story(tail, stories):
        return True, ""
    elsewhere = [c for c in component_ids(tail) if surface_of(c) != surface]
    if lookup is not None and any(lookup.holds(c) is True for c in elsewhere[:REUSED_CITED_MAX]):
        return True, ""
    return False, NOT_NEEDED_NO_CARRIER


def behaviour_lost(gone: Any, into: Iterable[Any]) -> dict[str, list[str]]:
    """What a story an answer no longer has delivered that the stories said to absorb it do not
    carry: its `requirement_ids` and - on a finished design - the identifiers it `emits`
    that none of `into` (the answer's stories that write its surfaces) has. `{}` when everything
    is carried: only then is the story merged, not dropped. A surface is where a story writes,
    not what it delivers. Pure, never raises (`{}` on a shape it cannot read)."""
    try:
        absorbing = list(into)
        lost: dict[str, list[str]] = {}
        for key in ("requirement_ids", "emits"):
            had = [str(v) for v in getattr(gone, key, None) or []]
            kept = {str(v) for story in absorbing for v in getattr(story, key, None) or []}
            missing = [v for v in dict.fromkeys(had) if v not in kept]
            if missing:
                lost[key] = missing
        return lost
    except Exception:  # noqa: BLE001 - a reading of the record, never a raise
        return {}


def within_bound(
    issues: Sequence[EvidenceIssue],
) -> tuple[list[EvidenceIssue], list[EvidenceIssue]]:
    """The issues the one extra ask names and the ones its bound cuts: the first
    `SCOPE_EVIDENCE_ISSUES_MAX` in the order given (`evidence_issues` sorts them by `ISSUE_ORDER`),
    and the rest - **not asked**, so not judged on the answer and never `open`."""
    return list(issues[:SCOPE_EVIDENCE_ISSUES_MAX]), list(issues[SCOPE_EVIDENCE_ISSUES_MAX:])


def judge(
    stash: Any,
    writes: Iterable[Iterable[str]],
    decisions: Iterable[Any],
    surfaces: Iterable[str] | None = None,
    start_repo: str | None = None,
    terms: Mapping[str, str] | None = None,
    lookup: StoreLookup | None = None,
    unwritten: Sequence[Mapping[str, Any]] | None = None,
    asked: Sequence[EvidenceIssue] = (),
    stories: Iterable[str] = (),
) -> list[Standing]:
    """How each in-scope surface stands in a sketch (`writes`, one path list per story, and its
    `decisions`), sorted by surface: every unwritten in-scope surface, or only `surfaces` when given
    (the ones an ask named; `terms` gives the term each was named under) - a named surface a story
    now writes is `story`. An unwritten one is `component` when the decision that speaks for it
    (`_decision_for`) is borne out, else `none`: no decision, or a decision that is no evidence.

    A decision - `reused` or any other - is borne out when `check_reused` passes
    it: a component its reason cites lies in **this** surface, the store holds it and its name or
    route shows the outcome the ask phrases; without a `lookup` a citation inside the surface
    stands, recorded `not_looked_up`. A surface only a decision ties to an
    in-scope term is read too (`decided_rows`). `unwritten` is the list of unwritten in-scope rows
    when the caller already holds it (`judge_design`).

    `asked` is the issues of the ask this sketch answers. On an answer a component
    of the surface is taken where the ask phrases no outcome to test (`outcome_unstated`) unless
    the decision is repeated word for word; and a surface asked about a citation outside it
    (`outside_surface`) is `not_needed` when the reason says so and why (`not_needed_reason`).
    For any other asked surface `not needed` is no answer - the surface is
    `none` unless the reason also cites a component that bears it out, and the detail says so
    (`NOT_NEEDED_NO_ANSWER`).

    `stories` is the story ids of the sketch judged - what a `not needed` reason may
    name as carrying the outcome instead (`not_needed_stands`); and a component answer where the
    ask phrases no outcome is read against the ask's words where it has any (`ask_words`)."""
    paths = [[str(p) for p in story] for story in writes]
    ids = [str(s) for s in stories]
    stated = list(decisions or ())
    listed = unwritten_rows(stash, paths, None, start_repo) if unwritten is None else unwritten
    rows: dict[str, Mapping[str, Any]] = {row["surface"]: row for row in listed}
    if unwritten is None:
        for tied in decided_rows(stash, paths, stated, start_repo, rows):
            rows[tied["surface"]] = tied
    put = {issue.surface: issue for issue in asked}
    named = None if surfaces is None else sorted(set(surfaces))
    written = _written(stash, paths, start_repo, named or ()) if named is not None else set()
    out: list[Standing] = []
    for surface in named if named is not None else sorted(rows):
        row = rows.get(surface)
        if row is None:
            term = (terms or {}).get(surface, "")
            if surface in written or not term or surface not in put:
                out.append(Standing(surface, term, ANSWERED_STORY))
                continue
            # Asked about from a decision, and the answer neither writes it nor cites it.
            row = {"surface": surface, "terms": [term]}
        needed = needed_there(stash, row["terms"])
        decision = _decision_for(surface, row["terms"], stated)
        if decision is None:
            out.append(
                Standing(
                    surface,
                    row["terms"][0],
                    ANSWERED_NONE,
                    detail="no story writes it and no decision names its term",
                    needed=needed,
                )
            )
            continue
        out.append(_decided(stash, surface, decision, needed, lookup, put.get(surface), ids))
    return out


def _decided(
    stash: Any,
    surface: str,
    decision: Any,
    needed: str,
    lookup: StoreLookup | None,
    issue: EvidenceIssue | None,
    stories: Sequence[str] = (),
) -> Standing:
    """How an unwritten surface stands under the decision that speaks for it (`judge`)."""
    term = str(getattr(decision, "term", ""))
    word = str(getattr(decision, "decision", ""))
    reason = getattr(decision, "reason", "")
    unreasoned = ""
    if issue is not None and says_not_needed(reason, surface):
        if issue.verdict != OUTSIDE_SURFACE:
            # Only a citation outside its surface is answered so.
            unreasoned = NOT_NEEDED_NO_ANSWER
        elif (
            stands := not_needed_stands(stash, surface, term, reason, issue.reason, stories, lookup)
        )[0]:
            # With a reason; the phrase alone, or the decision asked about repeated, is none.
            # A reason that names the ask's outcome and what carries it instead.
            return Standing(
                surface,
                term,
                ANSWERED_NOT_NEEDED,
                word,
                detail=truncate(" ".join(str(reason).split()), DETAIL_QUOTE_CHARS),
                needed=needed,
                verdict=OUTSIDE_SURFACE,
                reason=str(reason or ""),
            )
        else:
            unreasoned = stands[1]
    check = check_reused(stash, surface, term, reason, lookup, word or "decision")
    detail = f"{unreasoned}; {check.detail}" if unreasoned and check.detail else check.detail
    detail = detail or unreasoned
    passes = check.passes
    if issue is not None and check.verdict == OUTCOME_UNSTATED:
        # Nothing is there to test a name against; a restated reason is taken, a repeat is not.
        passes = not _same_words(reason, issue.reason)
        if not passes:
            detail = f"the decision is repeated as it stood: {check.detail}"
        elif (wanted := ask_words(stash, term)) and not serving_word(wanted, check.component):
            # The ask has words for the term, and the component's name shows none.
            passes = False
            detail = (
                f"`{word or 'decision'}` cites {component_name(check.component)}, which "
                f"exists, and its name says nothing of {' / '.join(wanted[:4])}"
            )
    return Standing(
        surface,
        term,
        ANSWERED_COMPONENT if passes else ANSWERED_NONE,
        word,
        check.component if passes else "",
        # A citation that stands unchecked says so.
        check.detail if passes and check.verdict == NOT_LOOKED_UP else ("" if passes else detail),
        needed,
        # Any decision no store could check is on the lookup's record, not only `reused`.
        (
            check
            if (word == "reused" and check.verdict != NO_CITATION) or check.verdict == NOT_LOOKED_UP
            else None
        ),
        check.verdict,
        str(reason or ""),
    )


def judge_design(
    stash: Any, design: Any, start_repo: str | None = None, lookup: StoreLookup | None = None
) -> list[Standing]:
    """`judge` over a finished design, on the gate's own list of unwritten in-scope surfaces
    (`scope.in_scope_unwritten`). Never raises: a design this cannot read stands nowhere."""
    try:
        return judge(
            stash,
            [story.writes_under for story in design.stories],
            getattr(design, "scope_decisions", None) or [],
            None,
            start_repo,
            None,
            lookup,
            in_scope_unwritten(stash, design, start_repo),
        )
    except Exception:  # noqa: BLE001 - reported findings must never cost a paid design
        return []


def reused_checks(standings: Iterable[Standing]) -> list[ReusedCheck]:
    """The `reused` lookups behind a judgement, one per surface - and every decision of
    another word whose citation no store could check (`not_looked_up`)."""
    return [s.check for s in standings if s.check is not None]


def unchecked_after(standings: Iterable[Standing]) -> list[str]:
    """The surfaces an answer settles by a citation no store could check."""
    return [s.surface for s in standings if s.unchecked]


def reused_lookup_event(
    node: str, checks: Sequence[ReusedCheck], lookup: StoreLookup | None
) -> dict[str, Any]:
    """The record of one lookup pass over a sketch's or a design's `reused` decisions:
    one check per surface, whether the store could be asked, the calls made and their time."""
    return {
        "node": node,
        "phase": REUSED_LOOKUP_PHASE,
        "lookup": LOOKUP_STORE if lookup is not None else LOOKUP_NOT_POSSIBLE,
        "calls": lookup.calls if lookup is not None else 0,
        "lookup_s": round(lookup.elapsed_s, 1) if lookup is not None else 0.0,
        "checks": [c.as_dict() for c in checks],
    }


def reused_lookup(events: Iterable[Any]) -> Mapping[str, Any] | None:
    """The last `reused_lookup` event of a trace, the Architect's or the gate's, or `None`."""
    found: Mapping[str, Any] | None = None
    for event in events or ():
        if isinstance(event, Mapping) and event.get("phase") == REUSED_LOOKUP_PHASE:
            found = event
    return found


def evidence_issues(
    stash: Any,
    writes: Iterable[Iterable[str]],
    decisions: Iterable[Any],
    *,
    named: Iterable[str] = (),
    quoted: Iterable[str] = (),
    start_repo: str | None = None,
    standings: Sequence[Standing] | None = None,
) -> list[EvidenceIssue]:
    """What the one extra ask names in a sketch the scope rounds are over with, in `ISSUE_ORDER`
    and by surface within a kind: every surface the sketch leaves unwritten under a decision that
    nothing bears out (`judge`: answered `none`). `standings` is the sketch's judgement when the
    caller already made it (with its lookup); judged here, without one, when absent.

    * `reused_unsupported` - a `reused` decision citing a component that the store lookup
      did not bear out, whether or not a round named the surface; also one whose term
      phrases no outcome;
    * `decided_without_story` - any other decision on a surface a taken round named
      (`named`), whatever its reason cites;
    * `unwritten_unasked` - no story and no decision, and no taken round put the surface
      to the Architect (`quoted`: the surfaces a taken round's ask listed - one its bound cut, or
      one of a round that failed, was not asked). One a round did put and the answer left is not
      asked a third time; it is open;
    * `decided_unasked` - any other decision on a surface no taken round named: the
      first sketch stated it, so nobody asked.

    Pure, never raises."""
    asked = set(named)
    put = set(quoted)
    issues: list[EvidenceIssue] = []
    judged = judge(stash, writes, decisions, None, start_repo) if standings is None else standings
    for standing in judged:
        if standing.answered != ANSWERED_NONE:
            continue
        if not standing.decision:
            if standing.surface in put:
                continue
            kind = UNWRITTEN_UNASKED
        elif standing.check is not None:
            kind = REUSED_UNSUPPORTED
        elif standing.surface in asked:
            kind = DECIDED_WITHOUT_STORY
        else:
            kind = DECIDED_UNASKED
        detail = (
            "no story writes it, no decision names it, not asked before"
            if kind == UNWRITTEN_UNASKED
            else standing.detail
        )
        issues.append(
            EvidenceIssue(
                kind,
                standing.surface,
                standing.term,
                standing.needed,
                detail,
                standing.verdict,
                standing.reason,
            )
        )
    return sorted(issues, key=lambda i: (ISSUE_ORDER.index(i.kind), i.surface))


#: What the ask's line says of a surface whose decision needs its own answer.
_MARKS = {OUTCOME_UNSTATED: "outcome unstated", OUTSIDE_SURFACE: "outside its surface"}


#: What the ask's last surface line says of the surfaces past its bound.
NOT_ASKED_SAYS = "not asked: they are recorded as not asked and are not judged on your answer"
#: The quote lengths (`needed`, `detail`) the ask falls back to, in turn, to hold its bound.
_QUOTE_STEPS: tuple[tuple[int, int], ...] = (
    (NEEDED_QUOTE_CHARS, DETAIL_QUOTE_CHARS),
    (60, 100),
    (40, 60),
    (20, 30),
    (0, 0),
)
#: The fewest characters a surface's line keeps when the lines themselves must be cut.
_LINE_MIN_CHARS = 40


def _surface_lines(
    quoted: Sequence[EvidenceIssue], needed_chars: int, detail_chars: int
) -> list[str]:
    lines = []
    for issue in quoted:
        needed = truncate(issue.needed, needed_chars) if needed_chars else ""
        said = f'; the ask: "{needed}"' if needed else ""
        detail = (truncate(issue.detail, detail_chars) if detail_chars else "") or "no evidence"
        mark = f" [{_MARKS[issue.verdict]}]" if issue.verdict in _MARKS else ""
        lines.append(f"- {issue.surface} ('{issue.term}'{said}){mark}: {detail}")
    return lines


def evidence_prompt(issues: Sequence[EvidenceIssue]) -> str:
    """The one extra ask: the surfaces, what the ask needs in each and what was read, then
    what settles one (a story, or a component of that same surface that shows the outcome),
    and - only when the ask holds such a surface - what is asked of a decision whose term phrases
    no outcome and of a citation outside its surface (the only place
    `not needed` is offered, with a reason - `OUTSIDE_SURFACE_PARAGRAPH`). At most
    `SCOPE_EVIDENCE_ISSUES_MAX` surfaces, each quote cut; the next sketch is taken as it is.

    The text holds `EVIDENCE_PROMPT_MAX_CHARS` **here**: over it the
    quotes are shortened (`_QUOTE_STEPS`), then each surface's line is cut to an equal share -
    never a surface dropped, never the fixed text. The `(+n more)` line says those surfaces are
    not asked (`NOT_ASKED_SAYS`)."""
    quoted, cut = within_bound(issues)
    head = "Not settled: a stated decision is not evidence. These in-scope surfaces have no story:"
    more = [f"- (+{len(cut)} more) - {NOT_ASKED_SAYS}"] if cut else []
    fixed = [
        (
            "For each, one of two: give a story a `writes_under` path in the surface, or name in "
            "its `scope_decisions` reason the id of an existing component "
            "(`space@branch::component`, an id the knowledge store holds) that lies in that same "
            "surface and already delivers what the ask says there - its name or route must show it. "
            "A component of another surface, one the store does not hold, or one whose name says "
            "nothing of what the ask wants is not an answer: when no such component exists, the "
            "answer is a story. Look the id up before you cite it; code a story of this design adds "
            "is not an existing component."
        )
    ]
    if any(issue.verdict == OUTCOME_UNSTATED for issue in quoted):
        fixed.append(
            "[outcome unstated]: the ask's words name no outcome for the term, so say in the "
            "reason what the cited component already does for the ask in that surface and cite "
            "the component whose name or route shows it - or write a story. The same decision "
            "repeated is not an answer."
        )
    if any(issue.verdict == OUTSIDE_SURFACE for issue in quoted):
        fixed.append(OUTSIDE_SURFACE_PARAGRAPH)
    fixed.append(
        "Keep every story the sketch has. A surface with no accepted answer is reported open, "
        "first in the delivery and status pages. This is asked once. Call the sketch tool again "
        "with the corrected sketch."
    )

    def text(lines: Sequence[str]) -> str:
        return "\n".join([head, *lines, *more, *fixed])

    lines: list[str] = []
    for needed_chars, detail_chars in _QUOTE_STEPS:
        lines = _surface_lines(quoted, needed_chars, detail_chars)
        if len(text(lines)) <= EVIDENCE_PROMPT_MAX_CHARS:
            return text(lines)
    # Names too long for any quote: every surface keeps its line, cut to an equal share.
    room = EVIDENCE_PROMPT_MAX_CHARS - len(text([])) - len(lines)
    share = max(_LINE_MIN_CHARS, room // max(1, len(lines)))
    return text([line if len(line) <= share else line[: share - 1] + "…" for line in lines])


def open_after(standings: Iterable[Standing]) -> list[str]:
    """The surfaces an answer leaves open: neither a story nor a component of the surface, and
    not stated `not needed` with a reason where the citation lay outside it."""
    return [s.surface for s in standings if s.answered == ANSWERED_NONE]


def evidence_round(events: Iterable[Any]) -> Mapping[str, Any] | None:
    """The Architect's last extra-ask event of a trace, or `None`. Never raises."""
    found: Mapping[str, Any] | None = None
    for event in events or ():
        if (
            isinstance(event, Mapping)
            and event.get("node") == "architect_design"
            and event.get("phase") == "scope_reask"
            and event.get("kind") == EVIDENCE_KIND
        ):
            found = event
    return found


# --- records --------------------------------------------------------------------------------------

#: The phase of the one event that carries the terms a scope rule reads, per sketch.
SCOPE_TERMS_PHASE = "scope_terms"
#: How much of a term's ask phrase and of one evidence entry the event keeps, and how many
#: entries per term. A cut entry still opens with its surface (`scope.surface_of`).
TERMS_PHRASE_CHARS = 300
TERMS_EVIDENCE_CHARS = 160
TERMS_EVIDENCE_MAX = 6
#: What an event keeps free of the trace's budget for the stamp `log_audit_event` adds.
EVENT_MARGIN_BYTES = 256
#: The lists of a `scope_reask` event that have no bound of their own, in the order they are cut
#: from the end: `left` repeats what `open` and `answers` say; an issue is the event's subject.
_CUT_ORDER: tuple[str, ...] = ("left", "not_asked", "answers", "issues")
#: How much of an answer's `detail` an event over its budget keeps before any entry is dropped.
FITTED_DETAIL_CHARS = 60


def _listed(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _bytes(value: Any) -> int:
    return len(json.dumps(value).encode())


def fit_scope_event(event: dict[str, Any], budget: int) -> dict[str, Any]:
    """`event` within `budget` bytes of JSON - the event itself when it already is. Over
    it: each answer's `detail` is shortened to `FITTED_DETAIL_CHARS`, then the unbounded lists
    lose their last entries, one list after the other (`_CUT_ORDER`), until the line fits. A
    list holds only what it held - no marker among its entries; `cut` says `[kept, of]` per
    list and `truncated_here` says it in words. Counts (`resolved`, `stories`), `open`,
    `not_needed` and the event's identity are never touched. A copy; never raises (an event
    this cannot measure is returned as it is)."""
    try:
        if _bytes(event) <= budget:
            return event
        out = dict(event)
        answers = out.get("answers")
        if isinstance(answers, list):
            out["answers"] = [
                (
                    {**a, "detail": truncate(str(a["detail"]), FITTED_DETAIL_CHARS)}
                    if isinstance(a, Mapping) and a.get("detail")
                    else a
                )
                for a in answers
            ]
        if _bytes(out) <= budget:
            return out
        totals = {k: len(out[k]) for k in _CUT_ORDER if isinstance(out.get(k), list)}
        for key in totals:
            out[key] = list(out[key])

        def noted() -> dict[str, Any]:
            cut = {k: [len(out[k]), n] for k, n in totals.items() if len(out[k]) < n}
            said = ", ".join(f"{k} {kept} of {n}" for k, (kept, n) in cut.items())
            return {**out, "cut": cut, "truncated_here": f"cut to {budget} bytes: {said}"}

        for key in totals:
            while out[key] and _bytes(noted()) > budget:
                out[key].pop()
            if _bytes(noted()) <= budget:
                break
        return noted()
    except Exception:  # noqa: BLE001 - a record must never cost the event
        return event


def scope_terms_event(
    node: str, stash: Any, start_repo: str | None, budget: int | None = None
) -> dict[str, Any] | None:
    """The terms a scope rule reads, as one event: per stashed term its `term`,
    `requirement`, `kind`, `resolution`, the ask's own words (`ask_phrase`) and its `evidence`
    (the first `TERMS_EVIDENCE_MAX` entries, each cut at `TERMS_EVIDENCE_CHARS`), with the
    workspace's `start_repo` (`None`: the workspace is one repository) and `count`. Within
    `budget` bytes (the trace's event budget less the stamp's margin by default): over it the
    last terms go and `truncated_here` says how many were kept. `None` when the record holds no
    term. Pure, never raises."""
    try:
        terms = [
            {
                "term": str(t.get("term", "")),
                "requirement": str(t.get("requirement", "")),
                "kind": str(t.get("kind", "")),
                "resolution": str(t.get("resolution", "")),
                "ask_phrase": truncate(
                    " ".join(str(t.get("ask_phrase") or "").split()), TERMS_PHRASE_CHARS
                ),
                "evidence": [
                    truncate(str(e), TERMS_EVIDENCE_CHARS)
                    for e in _listed(t.get("evidence"))[:TERMS_EVIDENCE_MAX]
                ],
            }
            for t in (stash.get("terms") if isinstance(stash, Mapping) else None) or []
            if isinstance(t, Mapping)
        ]
        if not terms:
            return None
        limit = MAX_EVENT_BYTES - EVENT_MARGIN_BYTES if budget is None else budget
        event: dict[str, Any] = {
            "node": node,
            "phase": SCOPE_TERMS_PHASE,
            "start_repo": start_repo,
            "count": len(terms),
            "terms": terms,
        }
        while event["terms"] and _bytes(event) > limit:
            event["terms"] = event["terms"][:-1]
            event["truncated_here"] = (
                f"cut to {limit} bytes: terms {len(event['terms'])} of {len(terms)}"
            )
        return event
    except Exception:  # noqa: BLE001 - a record, never a raise
        return None


def stash_of(events: Iterable[Any]) -> dict[str, Any]:
    """The scope record a rule is replayed on, rebuilt from a trace's last `scope_terms` event:
    `{"terms": [...]}` in the stash's own shape, `{"terms": []}` when the trace holds
    none. Its `start_repo` is the event's. Never raises."""
    found: Mapping[str, Any] = {}
    for event in events or ():
        if isinstance(event, Mapping) and event.get("phase") == SCOPE_TERMS_PHASE:
            found = event
    terms = found.get("terms")
    return {
        "terms": (
            [dict(t) for t in terms if isinstance(t, Mapping)] if isinstance(terms, list) else []
        )
    }
