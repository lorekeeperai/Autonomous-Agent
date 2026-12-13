"""The authored item models — the caps on what the model is *asked for*, not on what the run records.

One job per layer. A length rule the model cannot be refused on is advice, so the caps are pydantic
caps, and they sit on the **output** model of the detail calls — `nodes/segments.StoryDetails` /
`TaskDetails`, which carry the two subclasses below — never on the artifact models. `Design`,
`TaskPlan`, `UserStory` and `Task` are what every recorded `design.json`/`tasks.json` loads through,
what the gates `model_validate`, what `dev_pool` merges and `render` prints; a cap there would refuse
recorded artifacts that were valid when written.

How the refusal reaches the model: Strands' `StructuredOutputTool` turns the `ValidationError` into
a tool result of `status: error` whose text reads
`Field 'stories -> 0 -> description': String should have at most 2400 characters`, returned to the model
in the same conversation — so the retry costs one detail call and names the field and the number. The
field `description`s below restate the limit and the layer rule because the model reads the schema, not
the validator: `maxLength`/`maxItems` are emitted, the reason is not. Reasoning stays in this docstring
and `#:` comments — pydantic copies a nested model's docstring and field descriptions into the
forced-output tool schema, so the class docstrings below are one sentence each.

`assemble_design`/`assemble_plan` accept these as `UserStory`/`Task` instances and `Design(...)`/
`TaskPlan(...)` keep them as-is under pydantic's default `revalidate_instances="never"`; the assembled
artifact is the same JSON the single-response path (`AA_SEGMENT_AUTHORING=false`, uncapped) produces.
This module depends on `contracts` and on the pure identifier rule of `grounding/consumers`
(`is_identifier`), neither of which imports `nodes/segments.py` - so that module can import this one
without a cycle.

Concise tasks. The task record is the fields code reads: `task_gate` reads `id`, `title`,
`requirement_ids`, `story_ids`, `done`, `optional`; the integration pass receives task ids;
`render.py` only prints `steps`. `AuthoredTask.steps` is `SkipJsonSchema` — absent from the schema
the model is shown, so it cannot be padded — with `max_length=STEPS_MAX_ITEMS = 0`, so a batch that
writes a step anyway is refused with the field named (one rule for the field: the schema and
`developer.md` cannot disagree). `contracts.Task.steps` stays optional and uncapped, so every
recorded plan loads and renders, a task without steps as its one checklist line.
"""

from __future__ import annotations

import re
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator
from pydantic.json_schema import SkipJsonSchema

from autonomous_agent.contracts import (
    EMITS_IDENTIFIER_MAX_CHARS,
    NESTED_FIELD_OPENING,  # noqa: F401 - the helper's wording, read from this module by name
    Task,
    UserStory,
    nested_field_named,  # noqa: F401 - the reader's name here (the facts dump)
    nested_field_opening,
    root_tool_schema,
)
from autonomous_agent.grounding.consumers import IDENTIFIER_GRAMMAR, is_identifier

#: Twice the 1,200-char `description` budget of `verbosity.FIELD_BUDGETS`, which stays the
#: target: the refusal catches only the overruns the prompt does not stop, at the cost of one retry.
DESCRIPTION_MAX_CHARS = 2_400
#: An over-cap description at most this many characters over is cut at a sentence end and accepted
#: without a re-ask; a larger overage is refused and asked again once. 10% of the cap: a re-ask is
#: one more model call over the whole answer's context. 0 switches it off.
DESCRIPTION_OVERAGE_ACCEPTED_CHARS = 240
#: The cap's unit and a worked length, as the output tool's field text and the segment prompt state
#: them: a model counts words and lines, not characters.
DESCRIPTION_WORKED_LENGTH = (
    "Every character counts - letters, spaces, line breaks, backticks, the paths and signatures: "
    f"{DESCRIPTION_MAX_CHARS:,} characters is about 300 words, or 30 lines of 80 characters; the "
    "1,200 to aim for is about 150 words, or 15 lines."
)
#: `developer.md`: a task is its title and its ids - write no steps. Zero: the field is not shown to the
#: model (`SkipJsonSchema`) and a step written anyway is refused with the field named.
STEPS_MAX_ITEMS = 0
#: Where a truncated description may end: after one of these, the space kept out.
SENTENCE_ENDS = (". ", ".\n", "! ", "? ")


@dataclass
class DescriptionCapState:
    """One segment's over-cap answers: set by `nodes/segments._segment` around its
    detail call(s); the first overflow is refused, a later one truncated and recorded here."""

    rejections: int = 0
    truncated: list[dict[str, Any]] = field(default_factory=list)
    #: The same rule for `emits` - the first sentence entry is refused, a later
    #: one loads and is recorded here (`{"story", "entries"}`).
    emits_rejections: int = 0
    emits_kept: list[dict[str, Any]] = field(default_factory=list)
    #: The refusal is **per story** - the ids refused once for each field, in
    #: the order they were refused (`rejections` / `emits_rejections` stay their counts). A story
    #: not named here has not been asked yet and is refused, whatever the segment's other stories
    #: cost. `order` is the segment's ids; `held` the stories of a refused answer that validated,
    #: by id, as they were sent (`nodes/segments.StoryDetails` merges them with the answer to the
    #: refusal, so that answer need carry the refused stories only); `merged` the ids the accepted
    #: answer left to `held`.
    description_refused: list[Any] = field(default_factory=list)
    emits_refused: list[Any] = field(default_factory=list)
    #: The same once-per-story rule for the `api` of a `push` integration
    #: point the design gate would set aside (`grounding/consumers.is_identifier`): the ids refused, their
    #: count, and what a later answer kept (`{"story", "entries", "field": "api"}`).
    api_refused: list[Any] = field(default_factory=list)
    api_rejections: int = 0
    api_kept: list[dict[str, Any]] = field(default_factory=list)
    #: Every `(story, entry)` a later answer kept, of either field - what the
    #: per-field rows above cannot say: an entry a story both emits and pushes to is in each row's
    #: count and is one entry (`not_identifier_entries`, as the design gate counts it), and a story
    #: refused on both fields was asked once (`stories_reasked`).
    kept_entries: list[tuple[Any, str]] = field(default_factory=list)
    #: A re-ask is one refused story in one answer. `answers` is the number
    #: of answers validated before the current one (`nodes/segments.StoryDetails` counts them;
    #: outside it every refusal is of answer 0) and `refusals` every `(story, answer, field)`
    #: refused: a story refused on one field in one answer and on another field in the next is
    #: asked twice and counted twice.
    #: `over_cap`: every description refused for its length, with its size - `{"story",
    #: "chars", "over"}`, what the `story_reask` event carries as `over_cap`.
    over_cap: list[dict[str, Any]] = field(default_factory=list)
    #: The length re-ask is made with the story alone. `alone` is set by the
    #: design's `nodes/segments._segment`: a description over the cap by more than the accepted
    #: overage is then not refused inside the segment's conversation - it loads cut at a sentence
    #: end and its whole text waits in `pending` (by story id) for a conversation of its own
    #: (`DescriptionRewrite`). `alone_story` is the story being rewritten, `alone_refused` the
    #: stories whose rewrite was refused once for its length (a second one loads and is cut), and
    #: `alone_asks` one row per lone re-ask - `{"story", "chars", "over", "request_tokens",
    #: "output_tokens", "elapsed_s", "refused_again", "to", "taken"}` and `why` where the ask
    #: failed - what the `story_reask` event carries as `alone`.
    alone: bool = False
    pending: dict[Any, str] = field(default_factory=dict)
    alone_story: Any = None
    alone_refused: list[Any] = field(default_factory=list)
    alone_asks: list[dict[str, Any]] = field(default_factory=list)
    #: One row per description asked for again because it was over its budget and inside the
    #: cap (`nodes/segments._reask_over_budget`): `{"story", "before", "after"}`, `carried` where
    #: names the rewrite dropped were appended, `cut` where the rewrite was over the cap and
    #: `why` where the ask failed - what the `description_budget_reask` event carries.
    budget_asks: list[dict[str, Any]] = field(default_factory=list)
    #: The same for an identifier refusal. With `alone` set, a story's first
    #: `emits` or `push` `api` entry that is not an identifier is recorded as refused and **not
    #: raised**: the answer loads as written and the field waits here, by story id and field
    #: (`"emits"` / `"api"`), as `{"entries": [the entries refused], "refusal": the refusal's
    #: text}`, for the story's one lone ask (`StoryFieldsRewrite`) - the same call that rewrites
    #: its description when that waits in `pending`. Its `alone_asks` row carries `fields`,
    #: `not_identifiers` (entries refused), `left` (entries of the lone answer that still are
    #: not identifiers: loaded as written and recorded as kept, as a second answer in the
    #: segment is) and `refusal`.
    pending_fields: dict[Any, dict[str, dict[str, Any]]] = field(default_factory=dict)
    answers: int = 0
    refusals: list[tuple[Any, int, str]] = field(default_factory=list)
    order: list[str] = field(default_factory=list)
    held: dict[str, Any] = field(default_factory=dict)
    merged: list[str] = field(default_factory=list)

    @property
    def not_identifier_entries(self) -> int:
        """The entries loaded that are not identifiers, per story and per distinct entry."""
        return len(set(self.kept_entries))

    @property
    def stories_reasked(self) -> int:
        """The re-asks over an entry that is not an identifier: one per story and answer,
        whether that answer's refusal named `emits`, a `push` `api` or both."""
        return len({(s, n) for s, n, name in self.refusals if name != "description"})

    @property
    def reasks(self) -> int:
        """Every re-ask of the segment, the description cap's included: one per story and answer."""
        return len({(s, n) for s, n, _ in self.refusals})

    def refused(self, story: Any, name: str) -> None:
        """Record that the current answer refused `story` on the field `name`. Where the
        segment asks alone a story is asked once - one lone call - whatever
        answer refused which of its fields: its refusals share one answer index, -1."""
        self.refusals.append((story, -1 if self.alone else self.answers, name))

    def waits_alone(self, story: Any, name: str, first: bool) -> bool:
        """Whether `story`'s refused identifier field `name` is asked again alone:
        its first refusal where the segment asks alone, or a field already waiting that is
        validated again (a held story, or one sent again) before its lone ask."""
        return self.alone and (first or name in self.pending_fields.get(story, {}))

    def settled(self, story: Any, name: str) -> None:
        """`story`'s field `name` validated: nothing of it is left to ask alone."""
        waiting = self.pending_fields.get(story)
        if waiting is not None and waiting.pop(name, None) is not None and not waiting:
            del self.pending_fields[story]


#: `None` outside a segment, where every over-cap description is refused.
DESCRIPTION_CAP_STATE: ContextVar[DescriptionCapState | None] = ContextVar(
    "description_cap_state", default=None
)


#: What happens past the cap, as the field text and the segment prompt state it.
DESCRIPTION_PAST_THE_CAP = (
    f"A description up to {DESCRIPTION_OVERAGE_ACCEPTED_CHARS} characters over the cap is cut at "
    "its last sentence end within the cap - so write what matters most first; a longer one is "
    # Asked again alone, not refused inside the segment's conversation.
    "handed back to you to be shortened, with its length and how much to cut - one more call: "
    "write within the cap the first time, and do not split the story."
)

#: The `emits` grammar as the detail call's schema states it: the one identifier rule in its own
#: words (`grounding/consumers.IDENTIFIER_GRAMMAR` - the rule the design gate applies), and the
#: length bound as what it is, a finding.
EMITS_GRAMMAR = (
    "Identifiers this story produces for other code to consume: event or message names, topics, "
    "table or collection names, config keys, file formats, API paths - as the code spells them, at "
    f"most 12. Each entry is one identifier: {IDENTIFIER_GRAMMAR}. No lists, no commentary - an "
    "entry that is not an identifier is refused with this field named. Keep a name within "
    f"{EMITS_IDENTIFIER_MAX_CHARS} characters: a longer one that is not a route is reported as "
    "oversize. Omit when the story produces nothing for others."
)


#: A lone rewrite that comes back shorter than this - half the cap - is
#: recorded as `short` on its `alone` row: a finding (did the contract survive?), not a refusal.
#: `nodes/segments._rewrite_alone` answers the question - a short rewrite that lost
#: identifiers of the first text gives way to that text's sentence-end cut when the cut lost fewer.
DESCRIPTION_SHORT_REWRITE_CHARS = DESCRIPTION_MAX_CHARS // 2


def emits_refusal(bad: list[str]) -> str:
    """What an `emits` refusal says: how many entries, the first three, the rule."""
    quoted = "; ".join(repr(e[:40]) for e in bad[:3])
    return (
        f"{len(bad)} entr{'y is' if len(bad) == 1 else 'ies are'} not an identifier ({quoted}): "
        f"write each as {IDENTIFIER_GRAMMAR} - or omit it"
    )


def api_refusal(bad: list[str]) -> str:
    """What a `push` integration point's `api` refusal says, after the opening that
    names the field (`nested_field_opening`, which the validator writes itself)."""
    quoted = "; ".join(repr(e[:40]) for e in bad[:3])
    return (
        f"{len(bad)} `push` integration "
        f"point{'' if len(bad) == 1 else 's'} is "
        f"not an identifier ({quoted}): write each as {IDENTIFIER_GRAMMAR} - one per "
        "integration point, no list, no commentary"
    )


#: Characters a word, as `DESCRIPTION_WORKED_LENGTH` counts them (2,400 characters, about 300 words).
CHARS_PER_WORD = 8


def over_cap_refusal(chars: int, cap: int = DESCRIPTION_MAX_CHARS) -> str:
    """What a length refusal says: the length sent, the cap and the overage, in the cap's unit,
    and the overage again in words."""
    over = chars - cap
    words = -(-over // CHARS_PER_WORD)
    unit = "character" if over == 1 else "characters"
    return (
        f"this description is {chars:,} characters; the cap is {cap:,} characters; it is {over:,} "
        f"{unit} over. Cut at least {over:,} {unit} (about {words:,} "
        f"word{'' if words == 1 else 's'}) - every character counts, spaces and line breaks included; shorten it, do not "
        "split the story"
    )


def truncate_at_sentence(text: str, cap: int = DESCRIPTION_MAX_CHARS) -> str:
    """`text` cut after the last sentence end at or before `cap`, nothing appended; a hard cut at `cap`
    when no sentence ends there."""
    window = text[: cap + 1]
    end = max((window.rfind(mark) for mark in SENTENCE_ENDS), default=-1)
    return text[: end + 1] if 0 <= end < cap else text[:cap]


#: How many of the names a lone rewrite lost are written on its `alone` row;
#: `identifiers_lost` is their whole count.
IDENTIFIERS_LOST_NAMED = 12
_BACKTICKED = re.compile(r"`([^`\n]+)`")
_ARGUMENTS = re.compile(r"\([^()]*\)")
#: A path (`dir/file`, any depth) or a file name with an extension of two to five characters -
#: one letter would read `e.g` and `i.e` as files.
_PATH_LIKE = re.compile(
    r"(?<![\w/.\-])(?:[\w.\-]+/)+[\w.\-]+"
    r"|(?<![\w/.\-])[\w\-]+(?:\.[\w\-]+)*\.[A-Za-z][A-Za-z0-9]{1,4}(?![\w(])"
)
#: An error code: capitals joined by underscores (`LEDGER_CLOSED`) or capitals and a number (`ERR-4012`).
_CODE_LIKE = re.compile(r"(?<!\w)(?:[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+|[A-Z]{1,6}-?\d{2,})(?!\w)")
#: A call signature in plain text: the (dotted) name an opening bracket is attached to.
_SIGNATURE_LIKE = re.compile(r"(?<![\w.])([A-Za-z_][\w.]*)\(")


def contract_identifiers(text: str) -> list[str]:
    """The identifiers a description spells, each once, in this order: the
    names inside backticks (a span is read word by word; of a signature the name before its
    bracket, never its arguments), then - in the text outside backticks - paths and file names,
    error codes, and the names of call signatures. A name is at least three characters and
    holds a letter; surrounding punctuation is not part of it. Pure: what it finds is a unit
    assertion. It is a reading of prose, not a parser: it is used to **record** what a rewrite
    no longer spells (`identifiers_lost`), never to refuse one."""
    found: dict[str, None] = {}

    def add(name: str) -> None:
        name = name.strip(".,;:()[]\"' ")
        if len(name) >= 3 and any(c.isalpha() for c in name):
            found.setdefault(name)

    for span in _BACKTICKED.findall(text):
        for word in _ARGUMENTS.sub("(", span).split():
            add(word.split("(")[0] if "(" in word[1:] else word)
    plain = _BACKTICKED.sub(" ", text)
    for pattern in (_PATH_LIKE, _CODE_LIKE):
        for match in pattern.finditer(plain):
            add(match.group(0))
    for match in _SIGNATURE_LIKE.finditer(plain):
        add(match.group(1))
    return list(found)


def identifiers_lost(first: str, rewrite: str) -> list[str]:
    """The identifiers of `first` (`contract_identifiers`) that `rewrite` does not spell
    anywhere - with or without backticks, whatever its argument list says. In `first`'s order."""
    return [name for name in contract_identifiers(first) if name not in rewrite]


#: What opens the one line that carries, at the end of a description, the
#: identifiers of the Architect's full text that the loaded text no longer spells
#: (`carry_lost_names`). The story page prints the description, so the names reach the child.
CARRIED_NAMES_LEAD = "Also named by the design: "
#: The most that line takes of the cap: a quarter. A name it has no room for is counted (`left`).
CARRIED_NAMES_MAX_CHARS = DESCRIPTION_MAX_CHARS // 4
#: How often the body gives up a sentence to make room for the line before the line is trimmed.
_CARRY_ROUNDS = 6


@dataclass(frozen=True)
class Carried:
    """A description with the names it lost carried at its end (`carry_lost_names`)."""

    text: str
    #: How many identifiers of the first text the text handed in did not spell.
    lost: int
    #: The names appended, in the first text's order.
    names: list[str]
    #: Identifiers of the first text the result still does not spell (no room in the line).
    left: int


def _carried_line(names: list[str], room: int) -> tuple[str, list[str]]:
    """The line for `names` - as many, in order, as fit `room` and `CARRIED_NAMES_MAX_CHARS`."""
    room = min(room, CARRIED_NAMES_MAX_CHARS)
    taken: list[str] = []
    line = ""
    for name in names:
        longer = "\n\n" + CARRIED_NAMES_LEAD + ", ".join(f"`{n}`" for n in [*taken, name]) + "."
        if len(longer) > room:
            break
        taken, line = [*taken, name], longer
    return line, taken


def carry_lost_names(first: str, text: str, cap: int = DESCRIPTION_MAX_CHARS) -> Carried:
    """`text` - a cut or a rewrite of `first` - with the identifiers of `first` it no longer
    spells (`identifiers_lost`) appended as one line, `Also named by the design: ...`, the
    whole within `cap`. A text that lost nothing is returned as it is.
    Where the line has no room the body ends at an earlier sentence end, and a name that
    sentence held joins the line; the line takes at most `CARRIED_NAMES_MAX_CHARS`, and what
    it cannot hold is counted in `left`. Pure: no refusal, no model call."""
    lost = identifiers_lost(first, text)
    if not lost:
        return Carried(text, 0, [], 0)
    body = text.rstrip()
    for _ in range(_CARRY_ROUNDS):
        line, _names = _carried_line(identifiers_lost(first, body), cap)
        room = cap - len(line)
        shorter = body if len(body) <= room else truncate_at_sentence(body, room).rstrip()
        if shorter == body:
            break
        body = shorter
    line, names = _carried_line(identifiers_lost(first, body), cap - len(body))
    result = body + line
    return Carried(result, len(lost), names, len(identifiers_lost(first, result)))


def carried_counts(carried: Carried) -> dict[str, int]:
    """What a `description_truncated` row says of a cut that lost identifiers:
    `identifiers_lost` (of the full text, by the cut), `carried` (appended to the cut) and
    `not_carried` where the line had no room for a name. Nothing for a cut that lost none."""
    if not carried.lost:
        return {}
    return {
        "identifiers_lost": carried.lost,
        "carried": len(carried.names),
        **({"not_carried": carried.left} if carried.left else {}),
    }


def _cut_keeping_names(state: DescriptionCapState, full: str, row: dict[str, Any]) -> str:
    """`full` cut at a sentence end with the names the cut lost carried (`carry_lost_names`),
    recorded on `state.truncated` as `row` with its sizes and `carried_counts`."""
    carried = carry_lost_names(full, truncate_at_sentence(full))
    sizes = {"from": len(full), "to": len(carried.text)}
    asked = {"asked": row["asked"]} if "asked" in row else {}
    state.truncated.append({"story": row.get("story"), **sizes, **asked, **carried_counts(carried)})
    return carried.text


class AuthoredStory(UserStory):
    """A story as the Architect's detail call writes it: a contract of at most 2,400 characters."""

    description: str = Field(
        max_length=DESCRIPTION_MAX_CHARS,
        description=(
            f"The story's contract, at most {DESCRIPTION_MAX_CHARS:,} characters (aim for 1,200): "
            "the files, the exported signatures, the error codes, the observable behaviour. No code "
            "bodies, no pseudo-code, no flowcharts, no diagrams - what several stories share goes to "
            f"a design note the story cites without repeating. {DESCRIPTION_WORKED_LENGTH} "
            f"{DESCRIPTION_PAST_THE_CAP}"
        ),
    )

    #: The grammar the validator below applies, whole - the artifact model's text names no route
    #: form.
    emits: list[str] = Field(
        default_factory=list,
        description=EMITS_GRAMMAR,
        examples=[["OrderSettled", "orders.settled", "table:settled_orders", "POST /orders/{id}"]],
    )

    @field_validator("description", mode="before")
    @classmethod
    def _second_overflow_is_truncated(cls, v: Any, info: ValidationInfo) -> Any:
        """Inside a segment the first over-cap description is refused (with its length, the cap
        and the overage: `over_cap_refusal`; `max_length` stays for the schema) and a later one
        truncated at a sentence end and recorded, so a model that cannot shorten costs one re-ask,
        not an unbounded loop."""
        state = DESCRIPTION_CAP_STATE.get()
        if not isinstance(v, str) or len(v) <= DESCRIPTION_MAX_CHARS:
            if state is not None:
                # Sent again within the cap before its lone re-ask - nothing left to ask.
                state.pending.pop(info.data.get("id"), None)
            return v
        if state is None:
            # The refusal states the length, the cap and the overage.
            raise ValueError(over_cap_refusal(len(v)))
        # Once per story, not once per segment.
        story = info.data.get("id")
        if story in state.pending:
            # Validated again before its lone re-ask (held, or sent again).
            state.pending[story] = v
            return truncate_at_sentence(v)
        if story not in state.description_refused:
            # A small overage is cut and recorded, not asked again - the
            # re-ask is one more model call over the whole answer's context to drop a sentence.
            if len(v) - DESCRIPTION_MAX_CHARS <= DESCRIPTION_OVERAGE_ACCEPTED_CHARS:
                # The names the cut lost are carried at its end, and counted.
                return _cut_keeping_names(state, v, {"story": story, "asked": False})
            state.over_cap.append(
                {"story": story, "chars": len(v), "over": len(v) - DESCRIPTION_MAX_CHARS}
            )
            state.description_refused.append(story)
            state.refused(story, "description")
            state.rejections += 1
            if state.alone:
                # Not refused here - the answer loads with this description
                # cut, and the whole text is asked for again in a conversation of its own.
                state.pending[story] = v
                return truncate_at_sentence(v)
            raise ValueError(over_cap_refusal(len(v)))
        return _cut_keeping_names(state, v, {"story": story})

    @field_validator("emits", mode="after")
    @classmethod
    def _emits_are_identifiers(cls, v: list[str], info: ValidationInfo) -> list[str]:
        """An `emits` entry that is not an identifier is refused with the entries named - once per
        story; a later one loads whole and is recorded (`emits_not_identifiers`), so a model that
        keeps its sentence costs one re-ask, never a loop."""
        # By the design gate's rule - what it would search is not refused.
        bad = [e for e in v if not is_identifier(e)]
        state = DESCRIPTION_CAP_STATE.get()
        story = info.data.get("id")
        if not bad:
            if state is not None:
                state.settled(story, "emits")
            return v
        if state is not None and state.waits_alone(
            story, "emits", story not in state.emits_refused
        ):
            # Not refused here - the answer loads as written and the field
            # is asked for again in a conversation of its own.
            if story not in state.emits_refused:
                state.emits_refused.append(story)
                state.refused(story, "emits")
                state.emits_rejections += 1
            state.pending_fields.setdefault(story, {})["emits"] = {
                "entries": bad,
                "refusal": emits_refusal(bad),
            }
            return v
        if state is not None and story in state.emits_refused:
            state.emits_kept.append({"story": story, "entries": len(bad)})
            state.kept_entries.extend((story, e) for e in bad)
            return v
        if state is not None:
            state.emits_refused.append(story)
            state.refused(story, "emits")
            state.emits_rejections += 1
        raise ValueError(emits_refusal(bad))

    @field_validator("integration_points", mode="after")
    @classmethod
    def _push_apis_are_identifiers(cls, v: list[Any], info: ValidationInfo) -> list[Any]:
        """The `api` of a `push` integration point is looked up by the design gate like an `emits`
        entry, and one that is prose is set aside there (`grounding/consumers.is_identifier` - the
        rule applied here and to `emits`, so what the gate would search is never refused). Refused
        once per story with the entries named; a later one loads as written and is recorded
        (`api_kept`) - one re-ask, never a loop. A `pull` point is not read."""
        bad = [p.api for p in v if p.direction == "push" and not is_identifier(p.api)]
        state = DESCRIPTION_CAP_STATE.get()
        story = info.data.get("id")
        if not bad:
            if state is not None:
                state.settled(story, "api")
            return v
        if state is not None and state.waits_alone(story, "api", story not in state.api_refused):
            # Asked again alone, like `emits` above.
            if story not in state.api_refused:
                state.api_refused.append(story)
                state.refused(story, "api")
                state.api_rejections += 1
            state.pending_fields.setdefault(story, {})["api"] = {
                "entries": bad,
                "refusal": f"{nested_field_opening('api')}{api_refusal(bad)}",
            }
            return v
        if state is not None and story in state.api_refused:
            state.api_kept.append({"story": story, "entries": len(bad), "field": "api"})
            state.kept_entries.extend((story, e) for e in bad)
            return v
        if state is not None:
            state.api_refused.append(story)
            state.refused(story, "api")
            state.api_rejections += 1
        raise ValueError(f"{nested_field_opening('api')}{api_refusal(bad)}")


class DescriptionRewrite(BaseModel):
    """One story description, rewritten to fit its cap."""

    model_config = ConfigDict(json_schema_extra=root_tool_schema)

    #: The answer of a length re-ask made with the story alone
    #: (`nodes/segments.lone_reask_prompt`). No `max_length`: the first rewrite still over the cap
    #: is refused with its figures (`over_cap_refusal`), a second one loads and the caller
    #: cuts it at a sentence end - one refusal, never a loop. Outside a segment
    #: every over-cap rewrite is refused.
    description: str = Field(
        min_length=1,
        description=(
            f"The rewritten description alone, at most {DESCRIPTION_MAX_CHARS:,} characters. "
            f"{DESCRIPTION_WORKED_LENGTH}"
        ),
    )

    @field_validator("description", mode="after")
    @classmethod
    def _first_overflow_is_refused_with_its_figures(cls, v: str) -> str:
        return _rewrite_within_the_cap(v)


def _rewrite_within_the_cap(v: str) -> str:
    """A lone rewrite's length rule: the first one over the cap is refused with its
    figures, a second one loads (the caller cuts it); outside a segment every one is refused."""
    if len(v) <= DESCRIPTION_MAX_CHARS:
        return v
    state = DESCRIPTION_CAP_STATE.get()
    if state is not None:
        if state.alone_story in state.alone_refused:
            return v
        state.alone_refused.append(state.alone_story)
    raise ValueError(over_cap_refusal(len(v)))


class StoryFieldsRewrite(BaseModel):
    """The refused fields of one story, written again: only the fields asked for."""

    model_config = ConfigDict(json_schema_extra=root_tool_schema)

    #: The answer of a lone ask that names an identifier field
    #: (`nodes/segments.lone_fields_prompt`) - the field(s), never the story. The identifier rule
    #: is **not** applied here: an entry that still is not an identifier loads as written and is
    #: recorded by the caller, exactly as a second answer inside the segment is (one ask, never
    #: a loop; the design gate sets the entry aside). `description` follows `DescriptionRewrite`.
    description: str | None = Field(
        default=None,
        description=(
            "Only when the description was asked for: the rewritten description alone, at most "
            f"{DESCRIPTION_MAX_CHARS:,} characters. {DESCRIPTION_WORKED_LENGTH}"
        ),
    )
    emits: list[str] | None = Field(
        default=None,
        description=(
            "Only when `emits` was asked for: the story's whole `emits` list again, each entry "
            f"one identifier: {IDENTIFIER_GRAMMAR}. An entry that cannot be written as one "
            "identifier is left out."
        ),
    )
    apis: list[str] | None = Field(
        default=None,
        description=(
            "Only when the `api` of `push` integration points was asked for: one identifier per "
            "integration point named in the request, in the request's order - the same number "
            "of entries, no list inside an entry, no commentary."
        ),
    )

    @field_validator("description", mode="after")
    @classmethod
    def _first_overflow_is_refused_with_its_figures(cls, v: str | None) -> str | None:
        return v if v is None else _rewrite_within_the_cap(v)


class AuthoredTask(Task):
    """A task as the Developer's detail call writes it: its title and its ids, no steps."""

    #: Not in the emitted schema (`SkipJsonSchema`): the model is never asked for steps. The cap stays
    #: so a batch that sends the field anyway is refused with `steps` named, and `Task`'s
    #: `_absent_is_empty` still turns an omitted or `None` value into `[]`.
    steps: SkipJsonSchema[list[str]] = Field(
        default_factory=list,
        max_length=STEPS_MAX_ITEMS,
        description=(
            "Not part of the task record: a task is its title and its ids. Write no steps; a task "
            "that carries one is refused with this field named."
        ),
    )


# --- the plan sketch's schema, bounded -------------------------------------------------------------
#
# The sketch's output tool is part of every Developer child's first request, so its text is kept
# short: a description says what the field holds and the rule the validator applies to it, an
# example stays when it is short. The text is the models' own - the docstrings, descriptions and
# examples of the classes the sketch nests (`contracts`, `nodes/segments`) are written to the two
# bounds below - so the tool the library builds is the bounded one, for the sketch and for every
# other tool that nests those classes.

#: A description in the plan sketch's output tool is at most this long.
SKETCH_DESCRIPTION_MAX_CHARS = 260
#: An `examples` entry there is at most this long as JSON (`"2.1"`, `["R3"]`, `"S-3"`).
SKETCH_EXAMPLE_MAX_CHARS = 40
