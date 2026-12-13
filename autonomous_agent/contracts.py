"""Typed artifacts exchanged between pipeline stages.

Every constraint the requirements document states about an artifact lives here as
a schema rule, so a violation is a validation error rather than something a
later reviewer has to notice.

**Each authoring role runs exactly once per run**, so there is no verdict type and no repair
channel. The three documents the pipeline produces — `requirements.md`, `design.md`, `tasks.md` —
are carried as the `markdown` field of `RequirementSet`, `Design` and `TaskPlan` respectively. Each
of those three also carries a `GuidanceRecord`, which is the schema-level half of "search Lorekeeper
for the organisation's own authoring guidance before writing anything": the role cannot emit its
artifact without saying what it searched for and whether it fell back to the checked-in steering
file. `Design` and `TaskPlan` also carry a `BlastRadius`, the schema-level half of "establish the
blast radius of every change to existing code before you design or plan it": the role cannot emit
its artifact without naming what it changed, that it traced each changed component, and which story
or task repairs each dependent the change would break.
"""

from __future__ import annotations

import re
from collections.abc import Collection
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic.json_schema import SkipJsonSchema

# Lorekeeper component id: <space_id>::<qualified_name>[#<arity>[:<type-hash>]]
COMPONENT_ID_RE = re.compile(r"^[\w.\-]+@[\w.\-/]+::[\w.\-]+(#\d+(:[0-9a-f]+)?)?$")


_ID_WRAP = "`'\"*"


def split_test_ids(value: str) -> list[str]:
    """One test id per entry from a string the model wrote - the one spelling of the rule, used by
    the validators below, by `nodes.test_preflight._declared_pairs` and by the benchmark harness's
    `REPAIRED_TEST` reader.

    Split on commas; each piece trimmed and stripped of backticks, quotes and trailing punctuation; a piece
    without `#` (`m2`) or starting with `#` (`#m2`) takes the class - package included - of the nearest
    preceding piece that has one; a piece with its own `#` is kept as written; empty pieces are dropped;
    order is kept; a repeated id is kept once. `"A#m1, #m2, m3"` -> `["A#m1", "A#m2", "A#m3"]`;
    `"p.A#m1, q.B#m2"` -> both unchanged; `"none"` -> `["none"]` (the caller decides what `none` means).
    A model may write one class followed by many comma-joined method names into a single
    `VerifiedRepair.test`, or several ids in the `A#m1, #m2` shorthand on one `REPAIRED_TEST` line.
    Pure; never raises.
    """
    out: list[str] = []
    class_name: str | None = None
    for raw in str(value or "").split(","):
        piece = raw.strip().strip(_ID_WRAP).rstrip(".;:").strip(_ID_WRAP).strip()
        if not piece:
            continue
        head, sep, method = piece.partition("#")
        if sep:
            head, method = head.strip(), method.strip()
            if head:
                class_name = head
                ident = f"{head}#{method}" if method else head
            elif class_name:
                ident = f"{class_name}#{method}"
            else:
                ident = piece
        else:
            ident = f"{class_name}#{piece}" if class_name else piece
        if ident not in out:
            out.append(ident)
    return out


def split_declared_ids(value: Any) -> Any:
    """`mode="before"` companion of `absent_list_is_empty` for a list of test ids or repair records:
    `None` -> `[]`; a string entry holding comma-joined ids becomes several strings; a
    dict or model entry whose `test` holds comma-joined ids becomes one entry per id, each inheriting the
    record's other fields (`reason`, `related_file`). An entry without a comma is passed through untouched,
    so a list without commas validates byte-identically. **Split, never rejected**: a rejection would cost a
    re-ask of the whole story artifact for a field the model writes once.
    """
    value = absent_list_is_empty(value)
    if not isinstance(value, list):
        return value
    out: list[Any] = []
    for item in value:
        if isinstance(item, str):
            out.extend(split_test_ids(item) if "," in item else [item])
            continue
        data: Any = item.model_dump() if isinstance(item, BaseModel) else item
        if isinstance(data, dict) and isinstance(data.get("test"), str) and "," in data["test"]:
            out.extend({**data, "test": ident} for ident in split_test_ids(data["test"]))
        else:
            out.append(item)
    return out


#: How a validator on a container names the field of the container's entries it refuses for:
#: the opening of its message. The refusal's path ends at the container, so
#: the message is the only place the nested field is named; the validator builds the opening with
#: `nested_field_opening` and a reader of the refusal (the facts dump's `rejected_fields`) gets the
#: field back with `nested_field_named` - one wording, in one place.
#: The artifact models' own validators open with it too (a sub-model's validator is refused under
#: the field that holds the sub-model).
NESTED_FIELD_OPENING = "the `{field}` of "
_NESTED_FIELD_NAMED = re.compile(
    r"^[:\s]*(?:(?:Value error|Assertion failed),\s*)?"
    + r"(?P<field>[A-Za-z_][A-Za-z0-9_]*)".join(
        re.escape(part.rstrip()) for part in NESTED_FIELD_OPENING.split("{field}")
    )
    + r"\b"
)


def nested_field_opening(field: str) -> str:
    """The opening of a refusal that speaks for `field`, a field of the refused value's entries."""
    return NESTED_FIELD_OPENING.format(field=field)


def nested_field_named(message: str) -> str | None:
    """The nested field a refusal message opens by naming (`nested_field_opening`), else `None`.
    Reads the message as the validator raised it, as pydantic words it (`Value error, ...`, or
    `Assertion failed, ...` for an `assert` or an `AssertionError`) and as
    it follows a refused field's path on a rejection line (`: Value error, ...`). Never raises."""
    if not isinstance(message, str):
        return None
    match = _NESTED_FIELD_NAMED.match(message)
    return match.group("field") if match is not None else None


def whole_list_refusal(message: str) -> str:
    """The message of a list validator that refuses the list **as a whole** - its length, its
    order, a duplicate among its entries - and no field of its entries. The
    refusal's path names the list, which is the refused field, so the message opens with no nested
    field (`nested_field_named` reads `None`). It returns the message as written: the call is the
    statement that marks a whole-list refusal apart from one that opens with
    `nested_field_opening`."""
    return message


def absent_list_is_empty(value: Any) -> Any:
    """`None` becomes `[]` on an optional list field. Everything else passes through untouched.

    **This makes the schema the model is handed *true*.** Strands advertises every field carrying a
    default as nullable — `UserStory.integration_points` is `{"type": ["array", "null"]}`, and so
    is every other optional list here — while pydantic refuses `None` on a list field with
    `Input should be a valid list`. A rejected structured-output emission costs the **whole
    artifact** again. A required field is advertised as a plain `array`, so null is not invited
    there and is still refused: on a `min_length=1` field `[]` is invalid anyway.

    **Why `[]`:** omitting one of these fields is already legal and already yields `[]`, because
    each declares `Field(default_factory=list)`. So `None` is a verbose omission, and mapping it to
    the same value adds no ambiguity that the default did not already carry.

    **What this does not do:** it does not wrap a lone object into a one-element list. For a
    `list[str]` that would silently accept a comma-joined `"1.2, 3.1"` as one malformed citation.
    """
    return [] if value is None else value


#: A story's priority, in four levels: **P0** a blocker —
#: nothing else in the set starts until every P0 is done; **P1** fundamental; **P2** important but not
#: fundamental; **P3** nice-to-have. The `Literal` is the schema the model reads (pydantic emits it as an
#: `enum`), so a fifth spelling is refused by the contract and the prompt only has to say what the four
#: mean. `PRIORITIES` is the same four in rank order, for the code that sorts or gates by them.
type Priority = Literal["P0", "P1", "P2", "P3"]
PRIORITIES: tuple[Priority, ...] = ("P0", "P1", "P2", "P3")
#: The default: a story the Architect did not rank is fundamental, not a blocker and not optional.
DEFAULT_PRIORITY: Priority = "P1"


def absent_priority_is_default(value: Any) -> Any:
    """`None` becomes `DEFAULT_PRIORITY` on a priority field; a string is upper-cased and stripped.
    Everything else passes through to the `Literal`, which refuses it.

    **Not the same correction as `absent_list_is_empty`**: Strands advertises an enum carrying a
    default as a plain `{"enum": ["P0", "P1", "P2", "P3"], "type": "string", "default": "P1"}` —
    *not* nullable, unlike every optional list and unlike `effort` (`["string", "null"]`) — so null
    is not invited here and the schema is already true without this. What this buys is the cost
    argument alone: a refused structured-output emission costs the **whole `Design`** again, and
    `null` for "I did not rank it" and `p1` for `P1` are the two mis-spellings of "the default" a
    model plausibly sends. Neither is a fifth level; both mean what omitting the field means. A
    fifth level — `P4`, `high` — is still refused, by the `Literal`.
    """
    if value is None:
        return DEFAULT_PRIORITY
    if isinstance(value, str):
        return value.strip().upper()
    return value


def _requirement_key(rid: str) -> str:
    """The spelling-free key a requirement id or a citation is compared on.

    The text with one leading `R`/`r` removed when a digit follows it — `R8` → `8`, `r8.5` → `8.5` —
    otherwise unchanged (`R-9`, `RX` are ids in their own right). Whitespace around the id is not part
    of it. Applied to *both* sides of a comparison, so which spelling each role chose stops mattering.
    """
    text = rid.strip()
    return text[1:] if text[:1] in ("R", "r") and text[1:2].isdigit() else text


def resolve_requirement_id(citation: str, known: Collection[str]) -> str | None:
    """The requirement a citation refers to — spelled as `known` spells it — or None when it refers to none.

    **A citation is not required to be a requirement id.** A `RequirementSet` numbers its
    requirements as the Business Agent chooses — `1`, `2`, `3` or `R1`, `R2`, `R3`
    (`Requirement.id` is a free string); `requirements.md` is authored in EARS style, so
    requirement 1's acceptance criteria are numbered `1.1`, `1.2`, `1.3`; and both the steering
    file the Developer follows and the example `tasks.md` it is shown cite work at *that*
    granularity — `_Requirements: 1.1, 1.4, 5.2, 5.5_`. A task saying it discharges criterion 1.4
    is being more precise than one saying it discharges requirement 1.

    Both sides are compared on `_requirement_key` — the id without its optional leading `R` — and
    the value returned is the **known id's own spelling**, so every consumer keeps working with
    the ids the `RequirementSet` actually wrote.

    Resolution strips one trailing `.<segment>` at a time off the key and retries, so the **most
    specific** known id wins: with `{"1", "1.4"}` both known, `R1.4.2` resolves to `1.4` rather than to
    `1`. A citation whose every prefix is unknown returns None and is still an error — that is the
    check's real purpose, and `9.1` against seven requirements must not quietly pass.
    """
    by_key: dict[str, str] = {}
    for rid in known:
        by_key.setdefault(_requirement_key(rid), rid)
    remaining = _requirement_key(citation)
    if not remaining:
        return None
    while remaining:
        if remaining in by_key:
            return by_key[remaining]
        head, dot, _ = remaining.rpartition(".")
        if not dot:
            return None
        remaining = head
    return None


def id_covered(changed_id: str, traced: Collection[str]) -> bool:
    """Whether a `changed` component id counts as traced - the lenient comparison the blast-radius rule
    rests on, and the one `grounding/blast_radius.py` reuses to match a design impact to a plan impact.

    Both sides are `strip()`ped; the changed id is covered when it equals a traced id or when one is a
    prefix of the other. Lenient on purpose, in the direction `resolve_requirement_id` set: a Lorekeeper
    id may carry an `#<arity>[:<type-hash>]` suffix - `a::B.c#2:90dc49` - that a role copies from one
    tool's output and not from another's, so `a::B.c` counts as traced when `a::B.c#2:90dc49` was, and
    vice versa. Refusing over the suffix would cost a whole re-emission of a paid artifact over a
    citation style, and the rule's job is to refuse the role that did not trace at all, not to grade how
    precisely it cited.

    **The accepted false positive.** A plain prefix rule reads `a::B.c` as covering `a::B.cd` - a sibling
    whose name merely extends the traced one - so a changed `a::B.cd` passes when only `a::B.c` was
    traced. Accepted knowingly, and pinned as data in
    `tests/unit/test_contracts.py::test_id_covered_is_lenient_about_the_arity_suffix`: the stricter
    alternative (a prefix only at a `#` or `:` boundary) would also refuse a method changed under its
    traced class (`a::B` traced, `a::B.c` changed), which is the more likely honest shape. A blank id on
    either side covers nothing and is covered by nothing.
    """
    wanted = changed_id.strip()
    if not wanted:
        return False
    for candidate in traced:
        have = candidate.strip()
        if have and (wanted.startswith(have) or have.startswith(wanted)):
            return True
    return False


# --- what an output tool carries of a model -------------------------------------------------------
#
# A role's structured output is a tool whose definition the structured-output library builds from
# the model: the tool's description is the root model's docstring, its input schema is pydantic's
# JSON schema with every nested model inlined - and pydantic puts each model's docstring there as a
# `description` and a `title` on every model and field. So:
#
# - a model's docstring is one short paragraph for the role that fills the model in; the reasoning
#   stands in `#:` comments above the class;
# - every such model sets `json_schema_extra` to one of the two hooks below - pydantic's own
#   extension point, applied to nested models too - which drop the generated titles (a field's
#   name says the same) and, on a root model, the schema's copy of the description.
#
# Nothing a validator reads is touched: types, `required`, lengths, patterns and enums are copied.

#: A model an output tool reaches has a docstring of one paragraph, at most this long: a rule the
#: role that fills the model in must follow is part of that paragraph.
TOOL_DOCSTRING_MAX_CHARS = 350


def tool_schema(schema: dict[str, Any]) -> None:
    """`json_schema_extra` of a model an output tool nests: no generated `title`, on the model or
    on a field. A property named `title` is a field and stays."""
    schema.pop("title", None)
    for field in (schema.get("properties") or {}).values():
        if isinstance(field, dict):
            field.pop("title", None)


def root_tool_schema(schema: dict[str, Any]) -> None:
    """`json_schema_extra` of a model that is an output tool's root: `tool_schema`, and no
    `description` - the tool's own description is the same docstring."""
    tool_schema(schema)
    schema.pop("description", None)


#: What a role searched for its authoring guidance, and where the guidance came from.
#:
#: The requirement this discharges is "search Lorekeeper for guidance on how to write this
#: document; if no specific guidance is found, use the checked-in steering file". Both halves of
#: that are unfalsifiable from prose alone — a role can simply not search and write the document
#: anyway — so both are schema rules here:
#:
#: - `queries` is `min_length=1`, so a role must name the Lorekeeper searches it actually ran. It
#:   cannot report an empty search and still emit an artifact.
#: - `fallback_used` is the *decision*, and the two branches carry different obligations.
#:   Guidance found in Lorekeeper must be attributed (`sources` non-empty); the fallback must name
#:   the file it used (`fallback_file`), which `grounding.guidance.guidance_findings` then checks
#:   against the steering file that role was actually given. A role that claims to have found
#:   organisational guidance and cannot cite it is making the one claim this record exists to stop.
#:
#: `sources` is deliberately free text rather than `COMPONENT_ID_RE`: guidance lives in Confluence
#: pages, README files and Jira tickets as often as in components, and requiring a component id
#: would push a role towards the fallback whenever the real guidance was a wiki page.
#:
#: `fallback_used=True` with a non-empty `sources` is allowed and is not a contradiction: a role
#: may find something relevant but not specific enough to author from, and saying so is more
#: honest than hiding either half.
#:
#: The record's docstring, as the description of a field that nests the record bare. The library
#: that builds an output tool carries a nested model's docstring for an
#: optional field and for a list, and drops it for a field whose type is the model itself: the
#: field's own description stands there, or the stub `The <field>`. So each such field states the
#: rules below itself.
GUIDANCE_RECORD_DESCRIPTION = (
    "What you searched for authoring guidance, and where the guidance came from: `queries` names "
    "at least one search you ran; `fallback_used` true names the steering file in `fallback_file`, "
    "false lists `sources`; `summary` says what the guidance said."
)


class GuidanceRecord(BaseModel):
    """What you searched for authoring guidance, and where the guidance came from: `queries` names
    at least one search you ran; `fallback_used` true names the steering file in `fallback_file`,
    false lists `sources`; `summary` says what the guidance said."""

    model_config = ConfigDict(json_schema_extra=tool_schema)

    #: Each field says what goes in it and the rule the record holds it to:
    #: a field's description travels with the record into every tool that nests it, whatever the
    #: nesting field says, so a role reads the meaning where it fills the value in.
    queries: list[str] = Field(
        min_length=1,
        description="The searches for authoring guidance you actually ran; at least one.",
    )
    #: Free text: component ids, space ids, page titles, file paths.
    sources: list[str] = Field(
        default_factory=list,
        description=(
            "Where the guidance came from - component ids, page titles, file paths; at least one "
            "when `fallback_used` is false."
        ),
    )
    fallback_used: bool = Field(
        description=(
            "true when your searches held no specific guidance and you used the steering file "
            "you were given."
        ),
    )
    #: Checked against the role's steering file by `grounding.guidance.guidance_findings`.
    fallback_file: str | None = Field(
        default=None,
        description="The path of the steering file you used; required when `fallback_used` is true.",
    )
    #: In the role's own words, so a reader can see what shaped the document without re-running
    #: the searches.
    summary: str = Field(
        min_length=1,
        description="What the guidance said, in your own words; never empty.",
    )

    @model_validator(mode="after")
    def _coherent(self) -> GuidanceRecord:
        if self.fallback_used and not self.fallback_file:
            raise ValueError(
                f"{nested_field_opening('fallback_file')}the guidance record is required when "
                "fallback_used is true"
            )
        if not self.fallback_used and not self.sources:
            raise ValueError(
                f"{nested_field_opening('sources')}the guidance record must name where the "
                "guidance came from when fallback_used is false"
            )
        return self

    @field_validator("sources", mode="before")
    @classmethod
    def _absent_is_empty(cls, v: Any) -> Any:
        """`None` -> `[]` for this field, because Strands advertises this field as nullable and
        omitting it already yields `[]`. See `absent_list_is_empty`."""
        return absent_list_is_empty(v)


#: What a scope term may be.
type ScopeTermKind = Literal["actor", "surface", "channel", "clock", "data"]
type ScopeResolution = Literal["in_scope", "excluded", "undecided"]

#: The soft bounds of a `ScopeTerm` — findings the gate traces (`scope_term_oversize`), never refusals.
SCOPE_TERM_MAX_CHARS = 60
SCOPE_EVIDENCE_MAX_ITEMS = 3
SCOPE_REASON_MAX_CHARS = 200


#: One word or phrase of the ask that names an actor, a surface, a channel, a clock or a piece of
#: data, looked up in the estate and resolved. The structured record of what the
#: Business Agent looked at before it kept or excluded a part of the estate; `assumption` keeps the
#: wording of the resolution. Bounds are soft: the gate reports an oversize entry, the schema loads it.
class ScopeTerm(BaseModel):
    """One word or phrase of the ask that names an actor, a surface, a channel, a clock or a piece
    of data, looked up in the estate and resolved. The record of what you looked at before you
    kept or excluded a part of the estate. Bounds are soft: the gate reports an oversize entry,
    the schema loads it."""

    model_config = ConfigDict(json_schema_extra=tool_schema)

    term: str = Field(
        description="The word or phrase as the ask writes it (an actor, a surface, a channel), ≤ 60 chars.",
        examples=["the operator's staff"],
    )
    kind: ScopeTermKind = Field(description="actor | surface | channel | clock | data")
    resolution: ScopeResolution = Field(
        description=(
            "in_scope when the estate holds a surface for it and the ask does not exclude it; excluded "
            "only with the evidence you looked at; undecided when the lookup settled nothing."
        )
    )
    evidence: list[str] = Field(
        default_factory=list,
        description="Up to 3 Lorekeeper component or space ids the lookup returned; may be empty.",
        examples=[["reports-ui@main", "reports-ui@main::screens.OrderHistory"]],
    )
    reason: str = Field(
        default="",
        description="One sentence, ≤ 200 chars: why this resolution, naming what you read.",
    )
    #: Why an exclusion holds. Optional, so a record without it loads; inside a Business run an
    #: excluded term without it is re-asked once (`scope_basis`).
    basis: Literal["ask", "assumption"] | None = Field(
        default=None,
        description=(
            "Required when excluded: 'ask' when the ask's own words rule the term out (quote them in "
            "basis_quote), 'assumption' when the ask is silent or ambiguous and you chose."
        ),
    )
    basis_quote: str = Field(
        default="",
        description="With basis 'ask': the ask's words that rule the term out, copied verbatim.",
        examples=["never by card"],
    )
    ask_phrase: str = Field(
        default="",
        description=(
            "The ask's own words this term answers, copied verbatim (e.g. 'one message'); empty when "
            "the ask does not name it."
        ),
        examples=["one message"],
    )

    @field_validator("evidence", mode="before")
    @classmethod
    def _absent_is_empty(cls, v: Any) -> Any:
        return absent_list_is_empty(v)


class OutcomeProducer(BaseModel):
    """An outcome the criteria state and the system that must produce it."""

    model_config = ConfigDict(json_schema_extra=tool_schema)

    outcome: str = Field(description="As a criterion states it: 'the card declines'.")
    system: str = Field(description="The repository or service that must produce it.")
    today: bool = Field(description="Whether that system can produce it as it is today.")


class Requirement(BaseModel):
    model_config = ConfigDict(json_schema_extra=tool_schema)

    id: str
    statement: str
    input: str
    logic: str
    measurable_output: str
    acceptance_criteria: list[str] = Field(min_length=1)
    existing_surfaces: list[str] = Field(default_factory=list)
    assumption: str | None = None
    #: The ask's actors, surfaces and channels this requirement names, looked up and resolved.
    #: Optional, so a record without it loads.
    scope_terms: list[ScopeTerm] = Field(
        default_factory=list,
        description=(
            "Every actor, surface or channel the ask names in plain words that this requirement touches, "
            "each looked up in the estate before it was resolved. Omit when the requirement names none. "
            "`assumption` keeps the wording of the resolution."
        ),
    )

    #: Who must produce each outcome the criteria state. Optional, so a record without it loads;
    #: `nodes/design_checks.py` reports a producer no story writes, never refuses.
    producers: list[OutcomeProducer] = Field(
        default_factory=list,
        description="One per outcome the criteria state. Omit when you cannot name the system.",
    )

    @field_validator("existing_surfaces", "scope_terms", "producers", mode="before")
    @classmethod
    def _absent_is_empty(cls, v: Any) -> Any:
        """`None` -> `[]` for this field, because Strands advertises this field as nullable and
        omitting it already yields `[]`. See `absent_list_is_empty`."""
        return absent_list_is_empty(v)


#: The Business Agent's artifact: `requirements.md` plus the structured requirements behind it.
#:
#: `markdown` is the document a human reads and the pipeline saves to the artifacts directory;
#: `requirements` is the same content in the shape the downstream gates join on. Both are required
#: for a validated set, because either alone leaves half the pipeline blind: without `markdown`
#: there is no deliverable, and without `requirements` there are no ids for the design and the
#: tasks to trace to.
#:
#: `guidance` and `markdown` are optional *fields* but mandatory for `status="validated"`, the same
#: shape `blocked_reason` has. A run blocked on an irreconcilable conflict in the prompt
#: may legitimately have neither.
class RequirementSet(BaseModel):
    """The Business Agent's artifact: `requirements.md` plus the structured requirements behind it.
    A `validated` set needs `markdown`, at least one requirement and `guidance`; a `blocked` one
    needs `blocked_reason`."""

    model_config = ConfigDict(json_schema_extra=root_tool_schema)

    status: Literal["validated", "blocked"]
    blocked_reason: str | None = Field(
        default=None,
        description=(
            "Required when blocked. A run blocked on an irreconcilable conflict in the prompt "
            "may legitimately have neither `markdown` nor `guidance`."
        ),
    )
    requirements: list[Requirement] = Field(
        default_factory=list,
        description=(
            "The same content in the shape the downstream gates join on: without them there are "
            "no ids for the design and the tasks to trace to."
        ),
    )
    #: `requirements.md`, as authored under the guidance in `guidance`.
    markdown: str = Field(
        default="",
        description=(
            "`requirements.md`: the document a human reads and the pipeline saves to the "
            "artifacts directory; without it there is no deliverable."
        ),
    )
    #: An optional record's description is the one text of it an output tool carries, so the
    #: rules of the record are stated here.
    guidance: GuidanceRecord | None = Field(
        default=None,
        description=(
            "What you searched for authoring guidance, and where the guidance came from. "
            "`queries`: at least one - name the Lorekeeper searches you actually ran; you cannot "
            "report an empty search and still emit an artifact. `fallback_used` is the decision, "
            "and the two branches carry different obligations. Guidance found in Lorekeeper must "
            "be attributed (`sources` non-empty); the fallback must name the file it used "
            "(`fallback_file`), which is checked against the steering file you were actually "
            "given. `sources` is free text, not only component ids: guidance lives in wiki pages, "
            "README files and tickets as often as in components. `fallback_used` true with a "
            "non-empty `sources` is allowed and is not a contradiction: you may find something "
            "relevant but not specific enough to author from, and saying so is more honest than "
            "hiding either half. `summary` says what the guidance said."
        ),
    )
    #: Written by the validator inside a Business run, never asked of the model -
    #: the terms the one scope re-ask named, and the issues the accepted answer still has.
    scope_reasked: SkipJsonSchema[list[str]] = Field(default_factory=list)
    scope_unresolved_basis: SkipJsonSchema[list[str]] = Field(default_factory=list)
    #: Written by the validator inside a Business run, never asked of the model - whether the one
    #: criteria-per-clause re-ask was raised before this answer.
    ask_ratio_reasked: SkipJsonSchema[bool] = False

    @model_validator(mode="after")
    def _size_of_the_ask(self) -> RequirementSet:
        """Inside a Business run the first answer with more acceptance criteria per clause of the ask
        than `criteria_per_clause_max` is refused once; elsewhere this does nothing."""
        from autonomous_agent.ask_clauses import check_requirement_set

        check_requirement_set(self)
        return self

    @model_validator(mode="after")
    def _exclusions_grounded(self) -> RequirementSet:
        """Inside a Business run (`scope_basis.SCOPE_BASIS_STATE` armed) the first
        answer with an ungrounded exclusion is refused once; elsewhere this does nothing."""
        from autonomous_agent.scope_basis import check_requirement_set

        check_requirement_set(self)
        return self

    @model_validator(mode="after")
    def _coherent(self) -> RequirementSet:
        if self.status == "blocked" and not self.blocked_reason:
            # A root model's refusal has no path - the opening names the field.
            raise ValueError(
                f"{nested_field_opening('blocked_reason')}a RequirementSet is required when "
                "status is blocked"
            )
        if self.status == "validated":
            if not self.requirements:
                raise ValueError("a validated RequirementSet needs at least one requirement")
            if not self.markdown.strip():
                raise ValueError("a validated RequirementSet needs the requirements.md markdown")
            if self.guidance is None:
                raise ValueError(
                    "a validated RequirementSet must record the guidance it was written under"
                )
        return self

    @field_validator("requirements", "scope_reasked", "scope_unresolved_basis", mode="before")
    @classmethod
    def _absent_is_empty(cls, v: Any) -> Any:
        """`None` -> `[]` for this field, because Strands advertises this field as nullable and
        omitting it already yields `[]`. See `absent_list_is_empty`."""
        return absent_list_is_empty(v)


#: The kinds of decision two or more stories must agree on.
type ConventionKind = Literal[
    "interface",
    "key_prefix",
    "error_code",
    "event_name",
    "config_key",
    "module_path",
    "data_shape",
    "other",
]
CONVENTION_KINDS: tuple[str, ...] = (
    "interface",
    "key_prefix",
    "error_code",
    "event_name",
    "config_key",
    "module_path",
    "data_shape",
    "other",
)
#: Soft bounds (the gate reports `convention_oversize`; the schema loads an oversize entry - never a
#: `max_length`): a name, one line of value, one sentence of note.
CONVENTION_NAME_MAX_CHARS = 60
CONVENTION_VALUE_MAX_CHARS = 400
CONVENTION_NOTE_MAX_CHARS = 200


#: One decision two or more stories must agree on, as a field of the story that owns it:
#: a cache-key prefix, an error-code family, the constructor of a store one story
#: defines and three call, an event name, a config key, a module path, a data shape.
#: Bounds are soft: the gate reports an oversize entry, the schema loads it.
class SharedConvention(BaseModel):
    """One decision two or more stories must agree on, as a field of the story that owns it: a
    cache-key prefix, an error-code family, the constructor of a store one story defines and
    others call, an event name, a config key, a module path, a data shape. Bounds are soft: the
    gate reports an oversize entry, the schema loads it."""

    model_config = ConfigDict(json_schema_extra=tool_schema)

    name: str = Field(
        description="A short identifier for the decision, ≤ 60 chars: `cacheKeys`, `OrderErrors`.",
        examples=["cacheKeys"],
    )
    kind: ConventionKind = Field(
        description=(
            "interface | key_prefix | error_code | event_name | config_key | module_path | data_shape "
            "| other"
        )
    )
    value: str = Field(
        description=(
            "The exact literal, signature or path every sharing story must use, one line, ≤ 400 chars - "
            "what a consumer copies verbatim."
        ),
        examples=["OrderErrors.<CODE>(detail?) -> OrderError{statusCode, message, field}"],
    )
    owner: str = Field(
        description="The id of the story that defines or creates it.", examples=["S-1"]
    )
    shared_with: list[str] = Field(
        default_factory=list,
        description=(
            "The ids of the stories that consume it; empty when every story in the design does."
        ),
        examples=[["S-3", "S-4", "S-7"]],
    )
    note: str = Field(
        default="", description="Optional, one sentence ≤ 200 chars: why it is shared."
    )

    @field_validator("shared_with", mode="before")
    @classmethod
    def _absent_is_empty(cls, v: Any) -> Any:
        return absent_list_is_empty(v)

    @field_validator("note", mode="before")
    @classmethod
    def _absent_note_is_empty(cls, v: Any) -> Any:
        return "" if v is None else v


#: One seam the design crosses: a service, the API used, which way the data moves, and the
#: Lorekeeper component the architect read to establish that the seam exists.
#:
#: `evidence` is what makes an integration point a citation rather than an assertion — a component id
#: is a lookup a reader can repeat. Its validator refuses nothing: it classifies, and
#: `evidence_findings` reports.
class IntegrationPoint(BaseModel):
    """One seam the design crosses: a service, the API used, which way the data moves, and the
    Lorekeeper component the architect read to establish that the seam exists. `evidence` is what
    makes it a citation rather than an assertion: a component id is a lookup a reader can repeat."""

    model_config = ConfigDict(json_schema_extra=tool_schema)

    #: The service on the other side of the seam, in the architect's own naming.
    service: str
    #: The API used, as a route or a method signature. An endpoint path belongs here, not in
    #: `evidence`.
    api: str
    #: Which way the data moves, from this design's point of view.
    direction: Literal["pull", "push"]
    #: The Lorekeeper component id backing the claim, classified by `_looks_like_a_component_id` below
    #: and reported by `evidence_findings`, never refused.
    #:
    #: **The `description`, `examples` and `pattern` are here because the validator is invisible to the
    #: model that has to satisfy it.** Pydantic emits no custom `field_validator`
    #: into `model_json_schema()`, and that schema *is* the forced-output tool definition the architect
    #: fills, so without them this field crosses to the model as
    #: `{"title": "Evidence", "type": "string"}`. The instruction is "copy it" rather than "format
    #: it": a dropped `@branch`, a bare qualified name, a Java parameter list, `#` as a member
    #: separator and prose are all plausible mis-citations.
    #:
    #: **`Field(pattern=...)` is deliberately not used.** It would enforce
    #: the regex a second time, and because pydantic's core constraints run *before* an `after` field
    #: validator it would run first, replacing the readable message below with the generic
    #: `String should match pattern '...'`. `json_schema_extra` documents without enforcing, and it
    #: carries `COMPONENT_ID_RE.pattern` — the **same object** the validator matches against — so the
    #: rule cannot drift into two spellings that disagree silently, with the schema telling the model to
    #: send what the validator then refuses.
    #:
    #: A description is not an enforcement: it reduces how often the field arrives malformed. Nothing
    #: refuses a malformed value: the validator is a classifier that returns the value,
    #: `evidence_findings` names every point the regex rejects, `design_gate` records the list on its
    #: exit event and the count as one `design_gate`/`evidence` event, and `status.md` renders them
    #: under `## Blast radius`. Provenance reports; only traceability halts.
    evidence: str = Field(
        description=(
            "A Lorekeeper component id, shaped <space_id>::<qualified_name> — the space id carries its "
            "branch (orders-service@main), and an optional #<arity>[:<type-hash>] suffix may follow "
            "the qualified name. Copy it verbatim from the get_component, get_file_components or "
            "search_code output you found the component in: do not paraphrase or shorten it, do not "
            "drop the @branch, do not add a parameter list, and do not put an endpoint path here — the "
            "route belongs in `api`. A value that is not a component id is not refused: it is reported "
            "as a finding in the run's status.md."
        ),
        examples=["orders-service@main::orders.service.OrderServiceImpl.findOpenOrders#2:90dc49"],
        json_schema_extra={"pattern": COMPONENT_ID_RE.pattern},
    )
    #: Who is allowed to call a route or entry point this design opens. Optional, so every
    #: recorded `design.json` loads; `nodes/design_checks.py` reports on it, never refuses.
    caller: str = Field(
        default="",
        description=(
            "Who may call a new entry point: a service name, `end user`, `operator`, `test only`."
        ),
    )

    @field_validator("caller", mode="before")
    @classmethod
    def _absent_caller_is_empty(cls, v: Any) -> Any:
        """`None` -> `""`: an optional string is advertised to the model as nullable."""
        return "" if v is None else v

    @field_validator("evidence")
    @classmethod
    def _looks_like_a_component_id(cls, v: str) -> str:
        """The format rule as a pass-through: the value is returned whatever its shape.

        `COMPONENT_ID_RE` is the schema's documented `pattern`; the classification happens in
        `evidence_findings`, which `design_gate` records and `status.md` renders.
        """
        return v


#: The soft bounds of `UserStory.emits` — findings the gate traces, never refusals.
EMITS_MAX_ITEMS = 12
EMITS_MAX_CHARS = 80
#: An entry is an identifier - one token (`kind:name` included), or an HTTP method
#: and a path - of at most this many characters. A sentence finds no surface in the consumers lookup.
#: One limit - the gate's oversize bound - and a `METHOD /path` entry is exempt from it: a route
#: is as long as its path.
EMITS_IDENTIFIER_MAX_CHARS = EMITS_MAX_CHARS
#: The route form, one definition: the method, one space, a path that opens
#: with a slash - or with one `{placeholder}` for its base before the slash. The identifier rule
#: (`grounding/consumers._METHOD_PATH`) and the oversize exemption below both compile this text.
ROUTE_FORM = r"(?:GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS) (?:\{[^{}\s]+\})?/\S*"
_EMITS_ROUTE = re.compile(ROUTE_FORM)


def is_emits_route(entry: str) -> bool:
    """Whether an `emits` entry is a route (`ROUTE_FORM`: `METHOD /path`, or `METHOD {base}/path`)
    - an identifier at any length."""
    return isinstance(entry, str) and _EMITS_ROUTE.fullmatch(entry.strip()) is not None


#: Whether an entry is an identifier is decided by one rule, `grounding/consumers.is_identifier`;
#: the bound above is the gate's oversize finding about an identifier, not part of the rule.
#: The rule in words stands here, beside the artifact model that states it
#: (`UserStory.emits`); `grounding/consumers` applies it and names this one text as its own, and the
#: detail call's prompt, schema and refusals read it there. What it says is what `is_identifier`
#: does: brackets attached to a name make a signature only when they hold an argument list, a kind
#: prefix has no space after its colon, a route's path opens with a slash (after at most one
#: `{placeholder}` for its base).
#: An argument of several words holds a type, so a short remark in brackets
#: (`name(see note)`) is no argument list.
IDENTIFIER_GRAMMAR = (
    "one name as the code spells it - a token, a dotted name, `kind:name` (no space after the "
    "colon), or a signature whose brackets, attached to the name, hold an argument list (types "
    "and names separated by commas, at most three words an argument, and an argument of several "
    "words holds a type: a capitalised or dotted name, a generic, an array, a pointer, a "
    "primitive type word or `name: type` - not a remark, not a sentence) - or one "
    "route written `METHOD /path` (the method, one space, a path that opens with a slash, or "
    "with one `{placeholder}` for its base before the slash); "
    "several words are a sentence, and so is a name followed by a parenthesised note longer than "
    "the name"
)


class UserStory(BaseModel):
    model_config = ConfigDict(json_schema_extra=tool_schema)

    id: str
    requirement_ids: list[str] = Field(min_length=1)
    title: str
    description: str
    depends_on: list[str] = Field(default_factory=list)
    integration_points: list[IntegrationPoint] = Field(default_factory=list)
    #: What the story produces for other code to consume:
    #: event or message names, topics, table or collection names, config keys,
    #: file formats, API paths. The gate looks each up by name across the estate — the reach the call
    #: graph cannot show. Optional, so every recorded `design.json` loads.
    emits: list[str] = Field(
        default_factory=list,
        description=(
            "Identifiers this story produces for other code to consume: event or message names, topics, "
            "table or collection names, config keys, file formats, API paths - as the code spells them, "
            f"at most {EMITS_MAX_ITEMS}. Each entry is one identifier: {IDENTIFIER_GRAMMAR}. A name "
            f"over {EMITS_MAX_CHARS} characters that is not a route is reported as oversize. "
            "Omit when the story produces nothing for others."
        ),
        examples=[["OrderSettled", "orders.settled", "settled_orders"]],
    )
    #: The decisions this story shares with others:
    #: owned here, consumed by the stories named. Optional, so every
    #: recorded `design.json` loads; the gates report on it, never refuse (`convention_*` findings).
    shared_conventions: list[SharedConvention] = Field(
        default_factory=list,
        description=(
            "The decisions two or more stories must agree on and this story owns (defines or "
            "creates): each with its exact one-line value, this story's id as owner, and the ids of "
            "the consuming stories. One entry per decision; a consuming story does not repeat it. "
            "Omit when nothing of this story is shared."
        ),
    )
    #: Existing identifiers the story names whose body the design role did not read in this run.
    #: Optional, so every recorded `design.json` loads; the task gate counts them against the
    #: deviations that correct them.
    assumed: list[str] = Field(
        default_factory=list,
        description=("Existing identifiers the story names whose body you did not read."),
    )
    test_plan: list[str] = Field(min_length=1)
    measurable_done: str
    #: The Architect's ranking of this story in the set and its build estimate.
    #: Both default — `P1`, unestimated — so every recorded `design.json` keeps validating,
    #: and both are set on the *sketch* (`nodes/segments.StorySkeleton`), the one call that sees every
    #: story at once; `assemble_design` copies them onto the story whatever the detail call said. Nothing
    #: here enforces the P0 gate or orders by effort: the backlog module reads them, this model carries
    #: them. The `description`s are the model's only sight of the rule (pydantic emits no validator into
    #: the forced-output schema), so each states the whole of it.
    priority: Priority = Field(
        default=DEFAULT_PRIORITY,
        description=(
            "This story's priority in the design: P0 a blocker - nothing else in the design starts "
            "until every P0 story is done; P1 fundamental; P2 important but not fundamental; P3 "
            "nice-to-have. P1 when unsure."
        ),
        examples=["P1"],
    )
    effort: str | None = Field(
        default=None,
        description=(
            "Your estimate of the build for this story, as '~Nm' or '~Nh': '~30m', '~2h'. Omit it if "
            "you cannot say."
        ),
        examples=["~30m"],
    )
    #: Workspace-relative paths this story expects to **write** under, as a file or a directory each.
    #:
    #: **The only field on this model that exists for a mechanism rather than for a human.**
    #: `depends_on` is about ordering, and ordering is scheduling —
    #: `nodes/delivery.delivery_schedule` layers it into waves and `dev_pool` runs them one wave at a
    #: time; `dependency_backing` records which edges the design's own record backs. No other field
    #: is a machine-readable claim of which paths a story writes.
    #:
    #: **Optional.** `dev_pool.check_wave_disjoint` **declines** rather than refusing when
    #: a story in the wave is silent — the same "could not look" outcome `terminal.graph_completeness`
    #: records.
    #:
    #: A prefix is compared **segment-wise**, never with `startswith` — `src/a` is not a prefix of
    #: `src/ab`. See `dev_pool.check_wave_disjoint`.
    #:
    #: The example paths are as deep as real claimed paths, so they teach the right granularity.
    writes_under: list[str] = Field(
        default_factory=list,
        description=(
            "Workspace-relative paths this story will write, each a file or a directory: "
            "'orders-service/src/main/java/orders/service/'. Declare the paths this "
            "story creates or edits, not the ones it only reads. Two stories that could be built at "
            "the same time must not name overlapping paths. Omit it if you cannot say."
        ),
        examples=[
            [
                "orders-service/src/main/java/orders/service/OrderServiceImpl.java",
                "orders-service/src/test/java/orders/service/",
            ]
        ],
    )

    @field_validator(
        "depends_on",
        "integration_points",
        "writes_under",
        "emits",
        "shared_conventions",
        "assumed",
        mode="before",
    )
    @classmethod
    def _absent_is_empty(cls, v: Any) -> Any:
        """`None` -> `[]` for these fields, because Strands advertises these fields as nullable and
        omitting them already yields `[]`. See `absent_list_is_empty`.

        `writes_under` is among them: an optional `list[str]` on this model is advertised to the
        model as `{"type": ["array", "null"]}`, so without this coercion the model is *told* the
        field may be null and then refused for sending it. The coercion is invisible in the emitted
        schema.
        """
        return absent_list_is_empty(v)

    @field_validator("priority", mode="before")
    @classmethod
    def _absent_priority_is_default(cls, v: Any) -> Any:
        """`None` -> `P1`, `p1` -> `P1`; anything else reaches the `Literal`. See
        `absent_priority_is_default`."""
        return absent_priority_is_default(v)


#: `Impact`'s docstring is one model-facing sentence **on purpose**: pydantic emits a nested model's
#: docstring as the `description` of the schema node the model fills, so
#: the reasoning lives here where the schema cannot see it. Every field the model has to fill carries a
#: `description` and an example: pydantic emits no validator into
#: the forced-output schema, so a rule the model cannot read is a refusal rather than a constraint. None
#: of the id fields is format-validated; the descriptions steer instead.
class Impact(BaseModel):
    """One dependent a change to existing code would break, and the story or task that repairs it."""

    model_config = ConfigDict(json_schema_extra=tool_schema)

    #: The descriptions of this class and of `BlastRadius` are written for the roles that design;
    #: a Developer child's plan sketch has its own short wording in
    #: `nodes/segments.PlanSketchImpact` / `PlanSketchBlastRadius`.
    component: str = Field(
        description=(
            "The Lorekeeper component id of the dependent that would break - a caller, importer or "
            "route consumer that trace_dependencies reached. Copy it verbatim from the trace output, "
            "as for `evidence`."
        ),
        examples=["billing@main::svc.Billing.charge#1"],
    )
    service: str = Field(
        description="The service the dependent lives in, as its Lorekeeper space names it.",
        examples=["billing"],
    )
    files: list[str] = Field(
        default_factory=list,
        description=(
            "Repository-relative paths of the dependent's files the repair touches. Empty when the "
            "repair is on the changed side - the change reshaped so nothing breaks."
        ),
        examples=[["billing/src/main/java/billing/svc/Billing.java"]],
    )
    effect: str = Field(
        min_length=1,
        description=(
            "What breaks and how, in one sentence: the signature, response shape, route or behaviour "
            "the dependent relies on, and what the change does to it."
        ),
        examples=[
            (
                "The response drops `orderStatus`, which this caller reads to decide whether the "
                "order is refundable."
            )
        ],
    )
    repaired_by: str = Field(
        min_length=1,
        description=(
            "The id of the story (in a design) or task (in a plan) that carries this repair, ordered "
            "before or with the change. It must be one of this artifact's own ids - an id this "
            "artifact does not contain refuses the whole artifact."
        ),
        examples=["S-3", "4.2"],
    )

    @field_validator("files", mode="before")
    @classmethod
    def _absent_is_empty(cls, v: Any) -> Any:
        """`None` -> `[]` for this field, because Strands advertises this field as nullable and
        omitting it already yields `[]`. See `absent_list_is_empty`."""
        return absent_list_is_empty(v)


#: What a change to existing code reaches, and where each dependent it would break is repaired.
#:
#: The schema half of the mandatory blast-radius step, on the same pattern as `GuidanceRecord`:
#: the prompt carries the instruction and names the tools, this record makes the step one the role
#: cannot skip and still emit its artifact, and the gate writes it to `trace.jsonl`. Two rules are
#: refused here rather than reported, because each is a dangling id *inside* one artifact - the same
#: shape as a story citing an unknown requirement:
#:
#: - every `changed` id must be covered by a `traced` id (`id_covered`, lenient about the `#arity`
#:   suffix), so a role cannot say it changed a component it did not trace;
#: - every `Impact.repaired_by` must name a story of the same `Design` or a task of the same
#:   `TaskPlan` - checked by those two models, which hold the ids.
#:
#: A gap *between* artifacts - a design impact the plan does not carry - is provenance, reported by
#: `task_gate`, never a refusal. A purely additive change records an empty `changed` and says so in
#: `summary`, which is the one field an additive record still owes.
class BlastRadius(BaseModel):
    """What a change to existing code reaches, and where each dependent it would break is repaired."""

    model_config = ConfigDict(json_schema_extra=tool_schema)

    changed: list[str] = Field(
        default_factory=list,
        description=(
            "Lorekeeper ids of the existing components this artifact changes - routes, methods, "
            "classes, schemas, configuration a running service reads. Empty means purely additive: "
            "nothing that exists is edited."
        ),
        examples=[["orders@main::svc.Orders.get#1"]],
    )
    traced: list[str] = Field(
        default_factory=list,
        description=(
            "The ids you ran trace_dependencies on. Every changed id must appear here (an #arity "
            "suffix present on one side only is tolerated); a changed id that was not traced refuses "
            "the whole artifact."
        ),
        examples=[["orders@main::svc.Orders.get#1"]],
    )
    impacts: list[Impact] = Field(
        default_factory=list,
        description=(
            "One entry per dependent the change would break, each naming the story or task that "
            "repairs it. Empty when the trace reached nothing that breaks."
        ),
    )
    summary: str = Field(
        min_length=1,
        description=(
            "The blast radius for a human, in your own words: what changed, what the trace reached, "
            "what is repaired where - or that the change is purely additive and why."
        ),
        examples=[
            (
                "Orders.get gains a `points` field; trace_dependencies reached two callers, in "
                "billing and reports-ui, both tolerant of extra fields; nothing breaks."
            )
        ],
    )

    @field_validator("changed", "traced", "impacts", mode="before")
    @classmethod
    def _absent_is_empty(cls, v: Any) -> Any:
        """`None` -> `[]` for these fields, because Strands advertises these fields as nullable and
        omitting them already yields `[]`. See `absent_list_is_empty`."""
        return absent_list_is_empty(v)

    @model_validator(mode="after")
    def _every_change_was_traced(self) -> BlastRadius:
        untraced = [changed for changed in self.changed if not id_covered(changed, self.traced)]
        if untraced:
            raise ValueError(
                f"{nested_field_opening('changed')}the blast radius names "
                f"{len(untraced)} component{'s' if len(untraced) > 1 else ''} not traced: "
                f"{', '.join(repr(c) for c in untraced)} - run trace_dependencies on each and list its "
                f"id in traced"
            )
        return self


def _refuse_dangling_repairs(
    radius: BlastRadius, ids: Collection[str], unit: str, artifact: str
) -> None:
    """Raise when an impact's `repaired_by` names none of `ids` - the story ids of a `Design`, the task
    ids of a `TaskPlan`. One function so the two artifacts refuse with one message shape, and the
    message names the dangling id and the ids that exist, so the re-emission knows what to cite."""
    known = set(ids)
    dangling = [impact for impact in radius.impacts if impact.repaired_by not in known]
    if dangling:
        named = "; ".join(
            f"the impact on {impact.component!r} is repaired_by {impact.repaired_by!r}"
            for impact in dangling
        )
        raise ValueError(
            f"{named} - no {unit} of this {artifact} has that id (the {unit} ids are "
            f"{', '.join(sorted(known)) or 'none'}). Carry the repair as a {unit} of this {artifact} "
            f"and cite its id."
        )


#: The Architect's decision on one exclusion the Business Agent assumed:
#: kept, or reversed by a story that reaches the surface.
class ScopeDecision(BaseModel):
    """The Architect's decision on one exclusion the Business Agent assumed: kept, reversed by a
    story that reaches the surface, or reused."""

    model_config = ConfigDict(json_schema_extra=tool_schema)

    term: str = Field(description="The excluded term as `scope/assumed_exclusions.md` names it.")
    decision: Literal["kept", "reversed", "reused"] = Field(
        description=(
            "kept: the design leaves the surface alone; reversed: a story reaches it; reused: an "
            "in-scope surface the design only calls through its existing routes (name the route and "
            "the component id that shows it already does what the term asks)."
        )
    )
    reason: str = Field(default="", description="One sentence: why, naming the ask's words.")


SCOPE_DECISIONS_DESCRIPTION = (
    "One entry per exclusion listed in scope/assumed_exclusions.md (omit when that page is absent): "
    "kept or reversed, with the reason."
)


#: The Solutions-Architect's artifact: `design.md` plus the stories it decomposes into.
#:
#: `depends_on` is ordering information the task plan is expected to honour: which stories rest
#: on which is part of the design.
class Design(BaseModel):
    """The Solutions-Architect's artifact: `design.md` plus the stories it decomposes into.
    `depends_on` is kept because ordering is real information the task plan is expected to honour,
    and because which stories rest on which is part of the design."""

    model_config = ConfigDict(json_schema_extra=root_tool_schema)

    #: `design.md`: the full design document, with textual/Mermaid diagrams where they help and
    #: implementation-level instruction per requirement.
    markdown: str = Field(min_length=1)
    stories: list[UserStory] = Field(min_length=1)
    guidance: GuidanceRecord = Field(description=GUIDANCE_RECORD_DESCRIPTION)
    #: The mandatory impact analysis. Required, like `guidance`, and for the same reason: a
    #: step the role can skip and still emit its artifact is aspirational. Validated below as well as by
    #: `BlastRadius` itself: an impact `repaired_by` a story this design does not contain is refused.
    blast_radius: BlastRadius = Field(
        description=(
            "The mandatory impact analysis: which existing components this design changes, that each "
            "was traced upstream in Lorekeeper, and the story of this design that repairs each "
            "dependent the change would break. A purely additive design records an empty `changed` "
            "and says so in `summary`."
        ),
    )
    #: Optional, so every recorded `design.json` loads.
    scope_decisions: list[ScopeDecision] = Field(
        default_factory=list, description=SCOPE_DECISIONS_DESCRIPTION
    )

    @field_validator("scope_decisions", mode="before")
    @classmethod
    def _absent_decisions_are_empty(cls, v: Any) -> Any:
        return absent_list_is_empty(v)

    @model_validator(mode="after")
    def _every_impact_is_repaired_by_a_story(self) -> Design:
        _refuse_dangling_repairs(
            self.blast_radius, [story.id for story in self.stories], "story", "design"
        )
        return self


def evidence_findings(design: Design) -> list[str]:
    """Every integration point whose `evidence` is not a Lorekeeper component id, one line each.

    `"<story id> / <service> <api>: <evidence!r>"`, in story order then point order, so a reader of
    `status.md` can find the point in `design.md` and see what was written in place of the id. The rule
    is `COMPONENT_ID_RE` — the same object `IntegrationPoint.evidence` documents as its schema `pattern`,
    so the report can never flag what the schema told the model to send. Pure, and never raises on a
    validated design; `[]` is "checked, none", which `design_gate` records as such: reported, never
    refused.
    """
    return [
        f"{story.id} / {point.service} {point.api}: {point.evidence!r}"
        for story in design.stories
        for point in story.integration_points
        if not COMPONENT_ID_RE.match(point.evidence)
    ]


#: One pre-existing failing test the Developer repaired, and why it was allowed to.
#:
#: A test that failed at the run's preflight is pre-existing; the policy lets the Developer repair it
#: **only** when it directly covers a file the job changes. `related_file` is that file - the class under
#: test or the file whose behaviour the test exercises - and `reason` is the one-line justification.
#: The Executer node and the
#: benchmark harness classify every repair deterministically from the change set
#: (`nodes/test_preflight.classify_repairs`); a declaration counts as `related` only when the file it
#: names is in the change, so it cannot launder an unrelated repair.
class RepairedTest(BaseModel):
    """One pre-existing failing test you repaired because your change covers it: `related_file` is
    the changed file that made the repair yours, `reason` one line."""

    model_config = ConfigDict(json_schema_extra=tool_schema)

    test: str
    related_file: str
    reason: str = ""


#: What the Developer changed, with created and edited files told apart.
#:
#: Only present when the run is configured to implement (`Settings.implement_code`); a plan-only
#: run emits `TaskPlan` with `implementation=None` and touches no file.
#:
#: **`files_added` and `files_modified` are separate fields because they are separate claims, and
#: each is checked against git in the opposite direction** (`nodes.workspace.unverified_paths`): an
#: added path must not have existed before the run, a modified one must actually differ from what
#: did. One field could not be checked at all.
#:
#: **`files_added` carries no `min_length`**, so "this change only edits code that
#: already exists" is sayable. `tests_added` keeps its `min_length=1`: every implemented task is
#: covered by a test, which is a requirement, not a convenience.
#:
#: **A path in both lists is deliberately not a validation error**, because failing the artifact inside
#: the role gives it no correction channel at all. Nothing in `nodes/workspace.py` detects the
#: duplicate; `nodes/dev_pool.py`'s merge deduplicates such a path and returns a finding for it.
#:
#: There is no `story_id`: the implementation is the run's, and `requirement_ids` is what it
#: traces through.
class Implementation(BaseModel):
    """What you changed, as workspace-relative file paths. `files_added`: files that did not exist
    before the run; `files_modified`: files that did and now differ - each claim is checked;
    `tests_added`: at least one; `test_command`: the command that runs them."""

    model_config = ConfigDict(json_schema_extra=tool_schema)

    requirement_ids: list[str] = Field(min_length=1)
    files_added: list[str] = Field(default_factory=list)
    files_modified: list[str] = Field(default_factory=list)
    tests_added: list[str] = Field(min_length=1)
    test_command: str
    #: Every pre-existing failing test this run repaired, with the changed file that made the repair
    #: permitted. Empty when nothing pre-existing was
    #: touched, which is the ordinary case. Rendered under `## Implementation` in `tasks.md`, unioned
    #: across fan-out children like every other list here, and read by the Executer node's
    #: classification as the Developer's declarations.
    repaired_tests: list[RepairedTest] = Field(default_factory=list)

    @field_validator("files_added", "files_modified", "repaired_tests", mode="before")
    @classmethod
    def _absent_is_empty(cls, v: Any) -> Any:
        """`None` -> `[]` for these fields, because Strands advertises these fields as nullable and
        omitting them already yields `[]`. See `absent_list_is_empty`."""
        return absent_list_is_empty(v)

    @field_validator("repaired_tests", mode="before")
    @classmethod
    def _split_repaired(cls, v: Any) -> Any:
        """One `RepairedTest` per id. See `split_declared_ids`."""
        return split_declared_ids(v)


#: One step of `tasks.md`, traced to the requirement(s) it discharges.
#:
#: `requirement_ids` is `min_length=1` because "each task should reference the specific requirement
#: it refers to" is the traceability rule the whole run is scored on, and a task that cites nothing
#: breaks the chain requirement -> task -> test at the only point no later stage can repair.
#:
#: `done` is the checkbox in `tasks.md`. It may only be true in a plan that was implemented, which
#: `TaskPlan` enforces: a plan-only run that ticked its own boxes would be claiming work nobody
#: did, which is the failure mode this pipeline treats as worse than doing nothing.
class Task(BaseModel):
    """One step of `tasks.md`, traced to the requirement(s) it discharges. `done` is its checkbox:
    true only in a plan that attaches an implementation."""

    model_config = ConfigDict(json_schema_extra=tool_schema)

    id: str
    title: str
    requirement_ids: list[str] = Field(min_length=1)
    #: The design's stories this task builds. Optional: a task may be plumbing that serves several.
    story_ids: list[str] = Field(default_factory=list)
    #: What changed where, one line per item. Optional: a task
    #: is a checklist entry, so a title-only task and every recorded plan load. Steps are left out
    #: of the detail call's output schema altogether
    #: (`authoring.AuthoredTask.steps` is `SkipJsonSchema`, refused if written); never capped on this loader.
    steps: list[str] = Field(default_factory=list)
    depends_on: list[str] = Field(default_factory=list)
    #: True for a task that can be skipped for a faster MVP — test sub-tasks, typically.
    optional: bool = False
    #: Ticked when the task was implemented in this run.
    done: bool = False

    @field_validator("story_ids", "steps", "depends_on", mode="before")
    @classmethod
    def _absent_is_empty(cls, v: Any) -> Any:
        """`None` -> `[]` for these fields, because Strands advertises these fields as nullable and
        omitting them already yields `[]`. See `absent_list_is_empty`."""
        return absent_list_is_empty(v)


#: The delivery half of the Architect-to-Developer handover contract. The payload
#: states the scope (every story, in the design's dependency order); these two records are the Developer's
#: own account of where it stopped short of that scope and where it departed from the design. Both are
#: *reported, never verified*, like the ticks. Reasoning stays in `#:` comments and the one-sentence
#: docstrings, as for `Impact`: pydantic emits nested docstrings and field descriptions into the
#: forced-output schema.
class Unfinished(BaseModel):
    """One story the Developer leaves with work not done, and why."""

    model_config = ConfigDict(json_schema_extra=tool_schema)

    story_id: str = Field(
        description=(
            "A story with at least one task not ticked: exactly one entry per such story, none for a "
            "story whose tasks are all done, none on a plan-only run."
        ),
        examples=["S-3"],
    )
    reason: str = Field(
        min_length=1,
        description=(
            "Why the work stopped or never started, in one or two sentences a reader can act on."
        ),
    )


class Deviation(BaseModel):
    """One place the code built differs from what the design said, and why."""

    model_config = ConfigDict(json_schema_extra=tool_schema)

    #: A pointer, not a quotation: a quoted `design_said` is one more copy of the same detail (note,
    #: story, task steps, deviation), and copies drift. No `max_length`: the rule lives in this
    #: description and the Developer's prompt, so a recorded plan that holds a long quotation still
    #: loads for rendering. The description is model-facing: pydantic emits it into the tool schema
    #: the model reads.
    design_said: str = Field(
        min_length=1,
        description=(
            "A pointer to what the design said: the story and its test-plan item or note section "
            "(`S-5 test_plan[3]`). Not a quotation."
        ),
    )
    built: str = Field(
        min_length=1,
        description="What was built instead.",
    )
    why: str = Field(
        min_length=1,
        description="Why the design could not or should not be followed as written.",
    )


class VerifiedRepair(BaseModel):
    """One pre-existing failing test a Developer repaired while verifying its own story, and why."""

    model_config = ConfigDict(json_schema_extra=tool_schema)

    test: str = Field(
        min_length=1,
        description="The test, `Class#method`, from the preflight's failing list.",
    )
    reason: str = Field(
        min_length=1,
        description="Why the repair was yours: how the test relates to the change you made, in one line.",
    )
    related_file: str = Field(
        default="",
        description="The changed file that made the repair yours - its class under test - when you know it.",
    )


#: The Developer's own verification record: what a story child (or the whole-run Developer) built
#: and tested itself, before the
#: integration pass builds the whole tree. Authored in the sketch call like `unfinished` and copied by the
#: assembly; aggregated across a fan-out by `nodes/dev_pool.merge_task_plans`, carried per story in the
#: fan-out record, shown in `DESIGN_BACKLOG.md`'s rows, `tasks.md` and `status.md`. *Reported, never
#: verified* - the gate and the integration pass are the verdicts - and None-shaped by default so every
#: recorded `tasks.json` keeps validating. Reasoning stays in this comment, as for `Unfinished`:
#: pydantic emits docstrings and field descriptions into the forced-output schema.
class Verification(BaseModel):
    """What you built and tested yourself, in the modules you changed, before the integration pass."""

    model_config = ConfigDict(json_schema_extra=tool_schema)

    built: bool | None = Field(
        default=None,
        description=(
            "true when what you changed compiled and its tests ran under your own build; false when "
            "that build failed; null when you ran no build."
        ),
    )
    tests_run: int = Field(default=0, ge=0, description="Tests your own build ran, in total.")
    tests_failed: int = Field(default=0, ge=0, description="Of those, how many failed at the end.")
    failing: list[str] = Field(
        default_factory=list,
        description="The tests still failing when you stopped, `Class#method`; empty when none.",
    )
    repaired: list[VerifiedRepair] = Field(
        default_factory=list,
        description=("Every pre-existing failing test you repaired; empty when none."),
    )
    module_scope: list[str] = Field(
        default_factory=list,
        description="The modules or repositories your test command named, as you named them.",
    )

    @field_validator("failing", "repaired", "module_scope", mode="before")
    @classmethod
    def _absent_is_empty(cls, v: Any) -> Any:
        """`None` -> `[]`, because Strands advertises an optional list as nullable. See
        `absent_list_is_empty`."""
        return absent_list_is_empty(v)

    @field_validator("failing", "repaired", mode="before")
    @classmethod
    def _split_ids(cls, v: Any) -> Any:
        """One entry per test id: a string or a record
        whose `test` holds comma-joined ids becomes several, each inheriting the record's other fields.
        Split, never rejected. See `split_declared_ids`."""
        return split_declared_ids(v)

    @property
    def ran(self) -> bool:
        """Whether this record says anything: a build verdict, a test count or a module named."""
        return self.built is not None or self.tests_run > 0 or bool(self.module_scope)


def absent_verification_is_none_shaped(value: Any) -> Any:
    """`None` -> the None-shaped `Verification` for the field validators below: a plan without the
    field, or a model that wrote `null`, reads as "ran nothing"."""
    return Verification() if value is None else value


#: The Developer's artifact: `tasks.md`, the structured tasks, and the code if it wrote any.
#:
#: `implemented` is **recomputed** from whether an `Implementation` is present: the model's own
#: boolean is advisory, and the artifact it attached is the claim that can actually be checked. A
#: plan that ticks tasks without attaching an implementation is therefore rejected here rather than
#: reaching `status.md` as a run that "completed" nothing.
class TaskPlan(BaseModel):
    """The Developer's artifact: `tasks.md`, the structured tasks, and the code if it wrote any. A
    task marked done needs `implementation` attached, and an attached one needs a task marked done.
    """

    model_config = ConfigDict(json_schema_extra=root_tool_schema)

    #: `tasks.md`: the plan a human reads, with `- [ ]` / `- [x]` checkboxes and a
    #: `_Requirements: ..._` line per task.
    markdown: str = Field(min_length=1)
    tasks: list[Task] = Field(min_length=1)
    guidance: GuidanceRecord = Field(description=GUIDANCE_RECORD_DESCRIPTION)
    #: The mandatory impact analysis, at file level: the Developer starts from the architect's
    #: record and carries each repair as a task of this plan. Required, like `guidance`; an impact
    #: `repaired_by` a task this plan does not contain is refused below.
    blast_radius: BlastRadius = Field(
        description=(
            "The mandatory impact analysis: which existing components this plan changes, that each was "
            "traced in Lorekeeper (the architect's record is the starting point, not the conclusion), "
            "and the task of this plan that repairs each dependent the change would break, ordered "
            "before or with the change. A purely additive plan records an empty `changed` and says so "
            "in `summary`."
        ),
    )
    #: Advisory on input, recomputed on validation from `implementation`.
    implemented: bool = False
    implementation: Implementation | None = None
    #: The Developer's account of the scope it did not deliver. An entry is owed only for a story
    #: with at least one undone task - a complete run needs nothing, and the model never restates
    #: what `done` already says. The rule is
    #: enforced here, beside `_coherent`, because this contract already refuses an incoherent
    #: `implemented`/`implementation` pair; only "the id names a declared story" stays with `task_gate`,
    #: which holds the ledger. Defaults to `[]` (and reads `None` as `[]`) so a recorded `tasks.json`
    #: without the key keeps validating when it is complete.
    unfinished: list[Unfinished] = Field(
        default_factory=list,
        description=(
            "Every story with at least one task not ticked, each with a reason - your own account of "
            "the scope you did not deliver. Exactly those stories, once each: an entry for a story whose "
            "tasks are all done, a story named twice, or any entry when no implementation is attached "
            "refuses the whole plan. Empty when every task is done."
        ),
    )
    #: Report-only: nothing here refuses the plan, because nothing in this pipeline verifies
    #: the work - interface drift is disclosed, not adjudicated. A plan-only run may record
    #: contradictions it found while planning.
    deviations: list[Deviation] = Field(
        default_factory=list,
        description=(
            "Every place the code you built differs from what the design said, with why. Report-only: "
            "nothing here refuses the plan, and a plan-only run may record contradictions found while "
            "planning. Empty when the design was followed as written."
        ),
    )
    #: What the Developer built and tested itself. Report-only, like `deviations`;
    #: None-shaped by default so every recorded plan keeps validating.
    verification: Verification = Field(
        default_factory=Verification,
        description=(
            "What you built and tested yourself in the modules you changed - the build verdict, the test "
            "counts, the tests still failing, every pre-existing failure you repaired with its reason, "
            "and the modules you built. Leave the defaults when you ran no build."
        ),
    )

    @field_validator("verification", mode="before")
    @classmethod
    def _absent_verification(cls, v: Any) -> Any:
        return absent_verification_is_none_shaped(v)

    @field_validator("unfinished", "deviations", mode="before")
    @classmethod
    def _absent_is_empty(cls, v: Any) -> Any:
        """`None` -> `[]` for these fields, because Strands advertises these fields as nullable and
        omitting them already yields `[]`. See `absent_list_is_empty`."""
        return absent_list_is_empty(v)

    @model_validator(mode="after")
    def _coherent(self) -> TaskPlan:
        self.implemented = self.implementation is not None
        if not self.implemented and any(task.done for task in self.tasks):
            raise ValueError(
                "a task is marked done but no implementation was attached; a plan-only run "
                "must leave every checkbox unticked"
            )
        if self.implemented and not any(task.done for task in self.tasks):
            raise ValueError(
                f"{nested_field_opening('implementation')}the plan was attached but no task is "
                "marked done; mark the tasks the "
                "implementation actually completed"
            )
        return self

    @model_validator(mode="after")
    def _unfinished_matches_done(self) -> TaskPlan:
        """`unfinished` names exactly the stories with an undone task, once each; none on a plan-only plan.

        Defined after `_coherent` on purpose: pydantic runs after-validators in definition order, and this
        one reads the `implemented` that `_coherent` recomputes. Every disagreement is reported in **one**
        message - both differences and any repeat - because a refused structured-output emission costs
        the whole artifact again, and a Developer told one difference per attempt pays once per story.

        A task with no `story_ids` and `done` false is deliberately not an error here: the validator cannot
        attribute it to a story, so it owes no entry; `task_gate`'s account reports it as unattributed.
        """
        named = [entry.story_id for entry in self.unfinished]
        if not self.implemented:
            if named:
                raise ValueError(
                    "a plan-only run builds nothing; an unfinished entry would describe work nothing "
                    f"attempted - remove the {len(named)} unfinished "
                    f"{'entry' if len(named) == 1 else 'entries'} ({', '.join(named)}) or attach the "
                    "implementation"
                )
            return self
        undone = list(
            dict.fromkeys(s for task in self.tasks if not task.done for s in task.story_ids)
        )
        problems: list[str] = []
        repeated = list(dict.fromkeys(s for s in named if named.count(s) > 1))
        if repeated:
            problems.append(f"named more than once: {', '.join(repeated)}")
        missing = [s for s in undone if s not in named]
        surplus = list(dict.fromkeys(s for s in named if s not in undone))
        if missing or surplus:
            problems.append(
                "stories with an undone task and no entry: "
                f"{', '.join(missing) if missing else 'none'}; "
                "entries for stories with no undone task: "
                f"{', '.join(surplus) if surplus else 'none'}"
            )
        if problems:
            raise ValueError(
                f"{nested_field_opening('unfinished')}the plan must name exactly the stories "
                "with at least one undone task, once each - " + "; ".join(problems)
            )
        return self

    @model_validator(mode="after")
    def _every_impact_is_repaired_by_a_task(self) -> TaskPlan:
        _refuse_dangling_repairs(
            self.blast_radius, [task.id for task in self.tasks], "task", "plan"
        )
        return self


#: One repository's suite in the integration pass: the pass's own reading, as every
#: `IntegrationReport` field is.
class RepositoryResult(BaseModel):
    """One repository's suite in the integration pass, as the pass read it."""

    model_config = ConfigDict(json_schema_extra=tool_schema)

    build_ok: bool
    tests_passed: int = 0
    tests_failed: int = 0
    failures: list[str] = Field(default_factory=list)

    @field_validator("failures", mode="before")
    @classmethod
    def _absent_is_empty(cls, v: Any) -> Any:
        return absent_list_is_empty(v)


#: What the Executer found when it built and tested — *whether there was anything to build*, and
#: *whether the code compiled*.
#:
#: `build_ok` alone cannot tell "the thing failed" from "the thing was not there": a report reading
#: `Build: failed · Tests passed: 0 · Tests failed: 0` is taken as *the generated code is broken*
#: when the build environment never saw the generated code. `workspace_present` is therefore
#: three-state, and the third state is the point.
#:
#: `roles/sandbox.py::sandbox_session` creates one container per run with the workspace
#: bind-mounted at `SANDBOX_WORKING_DIR`, so on that path `build_ok` is about this run's code and
#: `workspace_present` reads `True`. Attaching to an operator's pre-existing container
#: (`AA_SANDBOX_CONTAINER`) cannot add a mount, so an absent workspace is reachable by
#: configuration; a report without the field reads `None`.
#:
#: **"The code compiled" and "the build command exited 0" are two facts.** They come apart on any
#: corpus whose baseline is already red: `mvn` reports BUILD FAILURE for a tree that compiles when
#: surefire finds test failures, including failures that pre-date the change. `compiled` is the
#: first fact; `build_ok` is the exit status.
#:
#: **One field here is not the Executer's account of anything: `did_not_finish`.** It carries the
#: reason the Executer *stage* did not finish, and
#: `nodes/integration.py` writes it when an exception escapes the role — so a failure inside the one role
#: whose output the rest of the run needs least is reported rather than fatal. When it is set, the
#: three fields above are not statements about a build at all: `build_ok` is `False` because something
#: had to be written, and `compiled` and `workspace_present` are `None` because nothing observed
#: either.
#:
#: The other three fields are the Executer's **self-report**. Nothing in this pipeline inspects the
#: container to check any of them, and none of them — nor the fourth — is evidence that a requirement
#: was met.
class IntegrationReport(BaseModel):
    """What the integration pass found when it built and tested: `build_ok` is the build command's
    exit status, `compiled` whether the code compiled, `workspace_present` whether the run's
    workspace was there to build - leave either null when you cannot say."""

    model_config = ConfigDict(json_schema_extra=root_tool_schema)

    #: The build command exited 0. The exit status is the only thing this field observes, so it is
    #: the only thing it says — a non-zero exit over test failures the corpus already ships is not a
    #: broken tree — and `compiled` carries the claim about the code. Required, so its presence is
    #: what tells `nodes/terminal.py` an Executer ran at all.
    build_ok: bool
    #: Whether the code compiled — the fact that makes a non-zero build exit readable, and the only
    #: field here that speaks about the generated code rather than about a command's exit status.
    #:
    #: - `True` — it compiled, so a `build_ok=False` beside this is **not** a compilation failure.
    #:   `nodes/terminal.py` renders `failed (compiled)` and says in as many words that the failure here
    #:   is not a compilation failure and that the report does not say what it was.
    #: - `False` — compilation itself failed. This is the one value in the whole report that says the
    #:   generated code is broken, and the render (`failed (did not compile)`) is the one state
    #:   documented as saying it.
    #: - `None` (the default) — the Executer did not say. Left unstated rather than defaulted to
    #:   either claim, for the reason `workspace_present` is: `False` would have every report
    #:   without this field accusing the generated code of not compiling, and `True` would have
    #:   every one of them exonerating it. Such a report loads, stays silent, and renders
    #:   `failed (compilation unstated)`.
    #:
    #: The value is matched against `True` and `False` **by identity** where it is read
    #: (`nodes/terminal.py::_compilation`), because the payload reaching `run_report` is raw parsed
    #: JSON rather than a validated instance of this model: `1`, `0`, `"yes"` and `"false"` are all
    #: *unreadable* rather than guessed at. A truthiness test would read `0` as an accusation and
    #: `"false"` as its opposite, which is worse than reading nothing.
    #:
    #: It is the Executer's **self-report**, exactly as `build_ok` and `workspace_present` are:
    #: **nothing inspects the container to check it**, the Executer's inline prompt in
    #: `roles/factory.py` is the only thing that asks for it, and a prompt is not an enforcement. So a
    #: `True` here is a claim by a model about a compiler it ran, not a compilation this pipeline
    #: observed.
    #:
    #: **Not `autonomous_agent/harness/maven.py::GateResult.compiled`, which is spelled identically and is a
    #: different measurement.** That one is a two-state bool the *harness* computes for itself from
    #: Maven's own output — surefire produced per-test results, or `BUILD SUCCESS` appeared in stdout —
    #: about a worktree it built itself in its own container. This one is a three-state self-report by
    #: the model about the build it ran. They are not evidence about each other, and they can
    #: disagree: a model may self-report a failed build about a tree the gate compiles with 0
    #: regressions. Both names stay because recorded journals under the runs directory carry
    #: `GateResult.compiled` and have to keep loading.
    compiled: bool | None = None
    #: Whether the run's workspace was present in the build environment at all — the fact that makes
    #: `build_ok=False` readable.
    #:
    #: - `True` — the workspace was there, so `build_ok` is about this run's code.
    #: - `False` — it was not, so there was nothing of this run to build and `build_ok=False` says
    #:   nothing about the code. This is not a build failure.
    #: - `None` (the default) — the Executer did not say. Left unstated rather than defaulted to
    #:   either claim, because both would be words put in the report's mouth: `False` would have
    #:   every report without this field asserting a missing workspace, and `True`
    #:   would have every one of them asserting that a failure was real. Such a serialised report
    #:   loads, and stays silent.
    #:
    #: **Not `autonomous_agent/harness/corpus.py`'s `workspace_present`, which is spelled identically and asks a
    #: different question.** That one is a two-state bool the *harness* computes for itself, by
    #: stat-ing the host directory at export time: "was there a tree here for me to copy from". This
    #: one is a three-state *self-report by the model*, about whether the run's code was visible
    #: inside its own build environment. They can legitimately disagree in either direction for one
    #: trial — a workspace that exists on the host is not mounted into a container the pipeline
    #: merely *attached* to — so neither is evidence about the other. Both names stay: the harness
    #: key is in recorded journals under the runs directory, and a recorded journal has to keep
    #: loading.
    workspace_present: bool | None = None
    tests_passed: int
    tests_failed: int
    failures: list[str] = Field(default_factory=list)
    #: The pre-existing failing tests (the preflight's list, handed to the Executer in its input) that
    #: **still fail** after the build. Empty when the
    #: run had no preflight. The Executer's own reading; the node's surefire parse is the authority.
    baseline_failing: list[str] = Field(default_factory=list)
    #: The pre-existing failing tests that **now pass** - what changed hands. The node unions this with
    #: what the surefire reports say and classifies every entry related / unrelated / incidental.
    repaired_tests: list[str] = Field(default_factory=list)
    status_markdown: str
    #: Why the Executer stage did not finish — the **one field in this model the pipeline may write on
    #: the role's behalf**, and the only one that is not an account of a build that ran.
    #:
    #: `nodes/integration.py` builds an `IntegrationReport` with this set when an exception escapes the role,
    #: so that a failure inside the Executer costs the run its build verdict and not the run.
    #:
    #: - A non-empty string — the stage did not finish, and this is the reason, on one line: the
    #:   exception's type and message, plus the refused tool where the failure was a guardrail refusal.
    #:   `nodes/terminal.py` renders `not attempted (the Executer stage did not finish)` and quotes it
    #:   under the build line. **When this is set, none of the fields above is a statement about a
    #:   build:** `build_ok` is `False` because the pipeline had to write something, and `compiled` and
    #:   `workspace_present` are `None` because nothing observed either.
    #: - `None` (the default) — no in-code failure was recorded, which is what every report from a
    #:   stage that finished says and what a report without this field says. `None`
    #:   rather than `""` so "never set" and "set to an empty reason" stay distinguishable.
    #:
    #: **It is also settable by the Executer itself, and that is coherent rather than a hole.** The
    #: field is part of the forced-structured-output schema the role fills, so a model that ran out of
    #: room, found no build tool, or otherwise could not complete the stage can say so here — and the
    #: rendering is then exactly right, because the *fact* is the same fact whichever side wrote it:
    #: this stage did not finish, so nothing else in the report is a build verdict. What a model can
    #: still get wrong is setting it about a stage that *did* finish, which costs that run its build
    #: line and gets a self-contradiction note when `build_ok` is true beside it. That errs toward
    #: under-claiming.
    #:
    #: **Hence the `description`.**
    #: These `#:` comments are for readers of this file: Pydantic does not put them in
    #: `model_json_schema()`, so without a description the forced-output tool schema the Executer
    #: fills carries `{"title": "Did Not Finish", "anyOf": [{"type": "string"}, {"type": "null"}]}`
    #: and nothing else. A model filling in `"N/A"`, `"none"` or a sentence
    #: there costs the run its whole build line, because `nodes/terminal.py::_build_state` reads this
    #: field **first** and short-circuits: a fully green report renders
    #: `**Build:** not attempted (the Executer stage did not finish)`.
    #:
    #: Read for a non-empty string and never for truthiness (`nodes/terminal.py::_stage_failure`),
    #: because the payload reaching `run_report` is raw parsed JSON rather than a validated instance of
    #: this model: a value of any other JSON type still says a stage did not finish and is reported as
    #: such with the reason marked unreadable, which is the one place in the build line where an
    #: unusable value is not downgraded to silence. Discarding it would render a build verdict for a
    #: stage that reported it did not run.
    did_not_finish: str | None = Field(
        default=None,
        description=(
            "Leave this null. The pipeline writes it when an exception ends the Executer stage. Set it "
            "only if you could not complete the stage at all — then give the reason in one line, and "
            "expect every other field here to be read as saying nothing about a build. A build that ran "
            "and failed is build_ok false, not this."
        ),
    )

    #: What the Maven run covered and why:
    #: the `-pl … -amd` list the pass ran, or the reason the full reactor ran
    #: instead (`-amd` reached more than half of it, the root `pom.xml` or a shared module changed).
    #: Optional with `None` as the default, so a report without the field still
    #: loads and says nothing about its scope - the same reason `compiled` defaults to `None`.
    build_scope: str | None = Field(
        default=None,
        description=(
            "What the Maven run covered and why: the `-pl <modules> -amd` list you ran, or why the "
            "full reactor ran instead (-amd reached more than half of it, the root pom.xml or a "
            "shared module changed). A second whole-tree run must be justified here."
        ),
    )
    #: How many whole-tree runs the pass made; `None` when unstated. The brief allows one and
    #: asks for a second to be justified in `build_scope`.
    whole_tree_runs: int | None = Field(
        default=None,
        description="How many whole-tree Maven runs you made; a second one must be justified in build_scope.",
    )
    #: Where two stories' readings of one shared convention diverged - the pass may fill it,
    #: nothing requires it.
    convention_divergences: list[str] = Field(
        default_factory=list,
        description=(
            "Every place the built code diverges from a shared convention in design/conventions.md, "
            "one sentence each naming the story and the convention; empty when none."
        ),
    )

    #: Each repository's suite, keyed by its directory:
    #: the pass starts independent repositories' suites in one turn and reports each
    #: here. Optional and empty by default, so every recorded report loads; the whole-tree verdict above
    #: is unchanged.
    by_repository: dict[str, RepositoryResult] = Field(
        default_factory=dict,
        description=(
            "When the tree holds several repositories: each repository's suite, keyed by its directory "
            "(the start repository, scratch/<repo>); empty for one repository."
        ),
    )

    @field_validator(
        "failures", "baseline_failing", "repaired_tests", "convention_divergences", mode="before"
    )
    @classmethod
    def _absent_is_empty(cls, v: Any) -> Any:
        """`None` -> `[]` for these fields, because Strands advertises them as nullable and omitting
        them already yields `[]`. See `absent_list_is_empty`."""
        return absent_list_is_empty(v)

    @field_validator("by_repository", mode="before")
    @classmethod
    def _absent_is_no_repositories(cls, v: Any) -> Any:
        """`None` -> `{}`, for the reason the list fields above take `[]`."""
        return {} if v is None else v


#: The rules a model's docstring states that must reach the role, per model an output tool nests
#: as a bare field (see `GUIDANCE_RECORD_DESCRIPTION` for why such a docstring
#: is not carried): each phrase stands in the text of every tool that nests the model this way -
#: in the nesting field's description, or in the model's own field descriptions.
#: The same holds for a model nested as an optional field that has a
#: description of its own (the description replaces the docstring there too) and, at any depth,
#: for a model in a list. A tool that states a model's rules in its own words declares them in
#: `NESTED_RULES_IN_OTHER_WORDS`.
NESTED_MODEL_RULES: dict[type[BaseModel], tuple[str, ...]] = {
    GuidanceRecord: (
        "`queries` names at least one search you ran",
        "`fallback_used` true names the steering file in `fallback_file`, false lists `sources`",
        "`summary` says what the guidance said",
    ),
    # A definition, which each nesting field gives in its artifact's terms (the story, the task).
    BlastRadius: ("repairs each dependent the change would break",),
    Verification: ("What you built and tested yourself",),
}

#: `(output tool, field path) -> one phrase of that tool per rule of the nested model`, in the
#: order of `NESTED_MODEL_RULES`, where a tool states the rules in words of its own:
#: a requirement set's optional guidance record, whose description replaces the
#: record's docstring and says the same three things at more length.
NESTED_RULES_IN_OTHER_WORDS: dict[tuple[str, str], tuple[str, ...]] = {
    ("RequirementSet", "guidance"): (
        "`queries`: at least one",
        (
            "must be attributed (`sources` non-empty); the fallback must name the file it used "
            "(`fallback_file`)"
        ),
        "`summary` says what the guidance said",
    ),
}
