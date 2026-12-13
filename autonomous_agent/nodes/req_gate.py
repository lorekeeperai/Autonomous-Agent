"""Routes on the Business Agent's verdict, and saves the requirements it validated.

Three exits, exhaustive and mutually exclusive: validated requirements proceed to the architect,
blocked ones halt, and a payload the gate cannot read halts too. The third exists because neither
this node nor an edge condition may raise — see `gate_status`.

It is also the one place the requirement *text* is captured for the rest of the run. Alongside
`ledger["requirement_ids"]` — the ids every later gate's set arithmetic joins on — it stashes
`ledger[REQUIREMENTS_KEY]`: id, statement and acceptance criteria per requirement, which `design_gate`
hands to the Developer in its payload, so the Developer reads each requirement's own statement rather
than only the architect's paraphrase of it and can notice one that was narrowed or half dropped. See
`REQUIREMENTS_KEY` and `requirement_brief`.

The gate is also where the Business Agent's deliverable is banked, for the same reason
`grounding.guidance.record_guidance` is called from here rather than from the role: this is the first
place `requirements.md` exists as a *validated* object rather than as a model's claim about one. Two
things happen on the way out — `write_spec_artifact` puts the document in the run directory and in the
execution artifacts directory, and `record_guidance` writes the role's grounding report to the trace —
and **neither may fail the run**. Both are records of work that has already succeeded; a gate that
raised while filing a copy of a document it had just validated would trade the run for the
deliverable. So both sit inside one narrow guard that records a trace note and continues.

**The document is rendered here.** `requirements.md` is
`nodes/render.py::render_requirements(...)` — the Business Agent's `markdown` is the document's
*Overview*, the sections are the structured requirements. An Overview over
`OVERVIEW_SOFT_LIMIT_CHARS` is a **finding** (`note_overview_oversize`, one `overview_oversize`
trace event), never a refusal.

**The Architect is handed a note, and the fields are pages under `shared/`.** On `validated` the
gate writes `shared/requirements.md` (the index),
`shared/requirements/<id>.md` (one page per requirement, every field) and `shared/guidance/business.md`
(the guidance record) through `ledger.write_shared`, and `architect_payload` returns
`shared_pages.handoff_note(...)` — a heading, the verdict, three sentences of guidance and the file
index with the directory sentence. The pages are written once and read with `shared_read`; the note
is the size of its file list. `gate_status` recognises the note (`_note_status`) before
it tries the JSON, so the note routes on `requirements_validated` and nothing else; the blocked and
unreadable payloads are JSON. The pages are observational writes on the same terms
as `requirements.md` — `_publish_shared_pages` never raises, and one `shared_pages` trace event carries
the count of pages written and, when none or not all were, `why` — and a ledger that records no
`shared` directory gets the note without the pages.
`design_gate` reads the requirement text from `ledger[REQUIREMENTS_KEY]`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autonomous_agent.ask_clauses import ASK_RATIO_PHASE, above, gate_record, run_ask, threshold
from autonomous_agent.config import (
    DEFAULT_BLAST_RADIUS_PREFETCH_MAX,
    DEFAULT_RESEARCH_BUSINESS_DIGESTS,
    Settings,
)
from autonomous_agent.contracts import Design, RequirementSet, TaskPlan
from autonomous_agent.grounding.guidance import record_guidance
from autonomous_agent.grounding.prefetch import (
    PREFETCH_KEY,
    SKIPPED_NO_CALLER,
    RepositoriesCaller,
    prefetch_blast_radius,
    prefetch_lines,
    record_skipped,
    seed_spaces,
    start_repository_name,
)
from autonomous_agent.grounding.research import NOTES_BUDGET_CHARS, RESEARCH_KEY
from autonomous_agent.grounding.run_spaces import space_ids_lines
from autonomous_agent.grounding.space_blast_radius import Caller
from autonomous_agent.ledger import (
    RunLedger,
    append_trace,
    shared_dir,
    write_artifact,
    write_shared,
    write_spec_artifact,
)
from autonomous_agent.nodes.base import FunctionNode, extract_json_object, payload_of
from autonomous_agent.nodes.render import (
    OVERVIEW_SOFT_LIMIT_CHARS,
    producers_line,
    render_requirements,
)
from autonomous_agent.nodes.scope import (
    ASSUMED_EXCLUSIONS_PAGE,
    SCOPE_KEY,
    ask_text,
    assumed_exclusions,
    assumed_exclusions_page,
    scope_event,
    scope_record,
)
from autonomous_agent.nodes.shared_pages import (
    SHARED_PATHS,
    business_research_page,
    guidance_page,
    handoff_note,
    requirement_page,
    requirement_path,
    requirements_index,
)
from autonomous_agent.nodes.terminal import MALFORMED_PAYLOAD, VERBOSITY_KEY
from autonomous_agent.standing import note_standing
from autonomous_agent.verbosity import VERBOSITY, verbosity_findings

# The third answer the gate can give, alongside RequirementSet.status's "validated" and "blocked".
UNREADABLE = "unreadable"

#: Ledger key holding each requirement's id, statement and acceptance criteria — the requirement
#: *text*, as opposed to `ledger["requirement_ids"]`, which is what the gates' set arithmetic joins
#: on. `design_gate` reads it and hands it to the Developer in its payload.
#:
#: **The ledger, not a re-read of `requirements.json`.** The ledger is the object Strands carries
#: as `invocation_state` and persists in the graph checkpoint, so it is handed to every downstream
#: node already; a file read would add a second
#: source for the same fact, one that can disagree with the first (a run directory moved between
#: `run` and `resume`, a partial write) and that can *fail* on the accept path of a design the gate
#: has already validated, where a raise costs the run its `HALT.md` too. It is also where the three
#: joins already live, beside `requirement_ids`, `story_ids` and `task_ids`: one place to look for
#: "what did `req_gate` conclude". The cost is size — statements and acceptance criteria are in
#: `ledger.json` and in the checkpoint — which is bounded by the same document a role already emits.
REQUIREMENTS_KEY = "requirements"

#: The trace phase a gate records when a role's Overview (`markdown`) exceeds
#: `OVERVIEW_SOFT_LIMIT_CHARS`. One spelling for the three gates; see `note_overview_oversize`.
OVERVIEW_OVERSIZE = "overview_oversize"

#: The trace phase for the pages this gate writes under `shared/`: one event on every
#: validated exit, `{"node": "req_gate", "phase": "shared_pages", "pages": n, "files": [...]}`, plus
#: `why` when fewer pages than planned were written. Not `exit`, so the matrix ignores
#: it; not `guidance`; not a `model`/`tool` node, so no activity counter moves.
SHARED_PAGES = "shared_pages"

#: Who the hand-off note says it is from — the `source` of `shared_pages.handoff_note` and the first
#: line `_note_status` recognises the note by. The note is this gate's payload and nothing else's, so the
#: string is owned here.
HANDOFF_SOURCE = "req_gate"
NOTE_HEADING = f"# Hand-off from {HANDOFF_SOURCE}"
_VERDICT_PREFIX = "**Verdict:**"

#: Where the Business Agent's guidance record goes: `guidance/<role>.md`, the role being `business`.
BUSINESS_GUIDANCE_PAGE = f"{SHARED_PATHS.guidance_dir}business.md"

#: The three sentences the Architect is handed with the file index. Guidance for the next agent only
#: — what to build to, what to cite, what wins, what to read first — and nothing the pages already say.
ARCHITECT_GUIDANCE = (
    (
        "Build to the acceptance criteria: every story cites the requirement ids it covers, a whole "
        "requirement (`R7`) or one criterion (`R7.2`, the second criterion of R7), and every id in "
        "the index is covered by at least one story."
    ),
    (
        "The requirement page is the requirement: where this note, the index or your reading of "
        "the prompt paraphrases one, the page wins."
    ),
    (
        "Read `requirements.md` first, then every `requirements/<id>.md` you design for, with "
        "`shared_read`, before you write a story; nothing is pasted here and nothing downstream "
        "re-checks what you skipped."
    ),
)

#: The sentence before the producers the hand-off note lists, one line per requirement.
PRODUCERS_GUIDANCE = (
    "Each outcome below must be produced by the system named beside it; a system marked `not "
    "today` cannot produce it as it is, so a story writes it or the design says why the ask does "
    "not need it."
)


def note_overview_oversize(ledger: RunLedger, node: str, markdown: str) -> None:
    """Record an Overview longer than `OVERVIEW_SOFT_LIMIT_CHARS` as a finding — never a refusal.

    One event, `{"node": <gate>, "phase": "overview_oversize", "chars": n}`, and nothing at all when
    the Overview is within the limit. Shared by the three gates so the event has one spelling, and
    it lives here because the other two gates import from this module. The bound is the prompt's —
    the roles are asked for an Overview under ~400 words — so the gate says when the limit was
    missed and otherwise does nothing. Same posture as the gates' other `append_trace` calls: a
    failure to write the trace is a broken run directory, not a fact about the artifact.
    """
    if len(markdown) > OVERVIEW_SOFT_LIMIT_CHARS:
        append_trace(ledger, {"node": node, "phase": OVERVIEW_OVERSIZE, "chars": len(markdown)})
        # Left standing, so `status.md` lists it.
        note_standing(
            ledger,
            node,
            OVERVIEW_OVERSIZE,
            f"the Overview is {len(markdown)} chars (soft limit {OVERVIEW_SOFT_LIMIT_CHARS})",
        )


def note_verbosity(
    ledger: RunLedger, node: str, artifact: RequirementSet | Design | TaskPlan
) -> None:
    """Measure one artifact's fields against their budgets, record the count, stash the findings.

    `note_overview_oversize`'s twin, and here
    for the same reason: one spelling for the three gates, in the module the other two import
    from. **One event per gate, on every accept** — `{"node": <gate>, "phase": "verbosity",
    "findings": n}` — so `0` says *measured, none over*, which an absent event could not.
    The counts ride the trace and the paths ride the ledger: the log answers "how many" and
    `status.md` answers "which".

    **Appends rather than assigns**, because three gates write this one key and each measures a
    different artifact — the requirements, then the stories, then the tasks — and a run's section is all
    three. A stash of some other shape is replaced rather than grown: this gate's own measurement
    is a fact about the artifact it just validated and must not be lost to one.

    Returns nothing and refuses nothing. `verbosity_findings` never raises on any input, and a length is
    a quality signal rather than a contract violation, so a run whose every field is over budget
    completes exactly as one inside them does — provenance reports, traceability halts.
    """
    findings = verbosity_findings(artifact)
    previous = ledger.get(VERBOSITY_KEY)
    stashed = list(previous) if isinstance(previous, list) else []
    # Plain dicts, not the frozen dataclass: this goes into the ledger, which must stay
    # JSON-serializable for the graph checkpoint (see `REQUIREMENTS_KEY`).
    ledger[VERBOSITY_KEY] = stashed + [
        {"path": finding.path, "chars": finding.chars, "budget": finding.budget}
        for finding in findings
    ]
    append_trace(ledger, {"node": node, "phase": VERBOSITY, "findings": len(findings)})
    if findings:
        # Left standing; the fields themselves are under `## Verbosity`.
        note_standing(
            ledger,
            node,
            VERBOSITY,
            f"{len(findings)} {'field over its budget' if len(findings) == 1 else 'fields over their budgets'}"
            " (listed under Verbosity)",
        )


def note_ask_ratio(
    ledger: RunLedger, requirement_set: RequirementSet, maximum: float | None = None
) -> None:
    """Record a validated set's acceptance criteria per clause of the run's ask - never a refusal.

    One event, `{"node": "req_gate", "phase": "ask_ratio", "clauses", "criteria", "ratio",
    "reasked"}`: the ask is the operator's text - the run's seed record, else the ask section of its
    prompt document, never the document's framing or an appended setup (neither: 0 clauses, ratio 0);
    `reasked` is the mark the Business run's validator left on the set. A set that was asked once and
    is still above `maximum` (`None`: the setting; 0: off) is left standing for `status.md`.
    **Never raises**: the set has validated, and this is a measurement of it.
    """
    if requirement_set.status != "validated":
        return
    try:
        record = gate_record(requirement_set, run_ask(ledger.get("run_dir")))
        append_trace(ledger, record)
        limit = threshold() if maximum is None else maximum
        if record["reasked"] and above(record["ratio"], limit):
            note_standing(
                ledger,
                "req_gate",
                ASK_RATIO_PHASE,
                f"{record['criteria']} acceptance criteria for {record['clauses']} clauses of the "
                f"ask: {record['ratio']} per clause after the one re-ask (threshold {limit})",
            )
    except Exception:  # noqa: BLE001, S110 - a record, never the gate's outcome
        pass


def shared_pages(requirement_set: RequirementSet) -> list[tuple[str, str]]:
    """The pages a validated set becomes under `shared/`, as `(run-relative path, markdown)` in the
    order they are written: the index, one page per requirement, the guidance record. Pure — the
    renderers are `nodes/shared_pages.py`'s and none raises on a validated set — so what the gate
    writes can be read without a ledger. `[]` for a set that is not validated: a blocked set has no
    requirements to page and its payload goes to `escalate` as it came."""
    if requirement_set.status != "validated":
        return []
    pages = [(SHARED_PATHS.requirements_index, requirements_index(requirement_set))]
    pages += [
        (requirement_path(req.id), requirement_page(req)) for req in requirement_set.requirements
    ]
    # The contract requires the record on a validated set; the renderer stays total anyway.
    if requirement_set.guidance is not None:
        pages.append((BUSINESS_GUIDANCE_PAGE, guidance_page(requirement_set.guidance, "business")))
    # The assumed exclusions the Architect decides, only when there is one.
    assumed = _assumed(requirement_set)
    if assumed:
        pages.append((ASSUMED_EXCLUSIONS_PAGE, assumed_exclusions_page(assumed)))
    return pages


def _assumed(requirement_set: RequirementSet) -> list[dict[str, Any]]:
    """The set's assumed exclusions with a surface (no ask needed: the basis is the term's own)."""
    record = scope_record(requirement_set, "")
    return assumed_exclusions(record.as_dict())


def business_digests_on(switch: bool | None = None) -> bool:
    """Whether the Business researchers' digests are handed to the Architect: `switch` when the
    caller states it, else `Settings.research_business_digests` of this process's environment, else
    the project file's default when the settings cannot be read. Never raises."""
    if switch is not None:
        return switch
    try:
        return bool(Settings.from_env().research_business_digests)
    except Exception:  # noqa: BLE001 - an unreadable configuration must not cost the gate its exit
        return bool(DEFAULT_RESEARCH_BUSINESS_DIGESTS)


def business_research(ledger: RunLedger) -> str:
    """The page of the Business researchers' accepted digests, from the ledger's research records,
    each digest's notes cut at the digest budget; `""` when there is none. Never raises."""
    try:
        return business_research_page(ledger.get(RESEARCH_KEY), notes_max=NOTES_BUDGET_CHARS)
    except Exception:  # noqa: BLE001 - the page is a copy of what the ledger already holds
        return ""


def _publish_shared_pages(
    ledger: RunLedger, requirement_set: RequirementSet, *, business_digests: bool = False
) -> list[str]:
    """Write the pages under `shared/`, record one `shared_pages` event, return what was written.

    With `business_digests` the page of the Business researchers' digests (`business_research`) is
    written after the set's own pages, when there is one; a failure to write it leaves the pages
    before it written and is the event's `why`.

    **Never raises**, for the reason `_save_deliverable` gives: the set has already validated and
    `requirements.json` is on disk, so every failure reachable from here is a failure to file a copy
    of it, and a gate that died here would trade the run for the pages — with no `HALT.md`, since a
    raising node aborts the graph. Two failures are expected and neither is worth a run: a ledger that
    records no `shared` directory (`shared_dir`'s `KeyError`) and a file system that refuses the
    write. Both leave the Architect its note and
    fewer pages than the note names, which is a worse run and not a failed one.

    **One event either way**, `{"node": "req_gate", "phase": "shared_pages", "pages": n, "files":
    [...]}` — the count and the run-relative paths actually written, in order — plus `why` when the
    loop stopped early, so `pages: 0` with a `why` says *skipped, and this is why* where an absent
    event could not. The trace write is guarded too: the trace log is the one place left to report a
    failure, and it can fail for the same reasons the page write did.
    """
    written: list[str] = []
    why: str | None = None
    try:
        for relative, text in shared_pages(requirement_set):
            write_shared(ledger, relative, text)
            written.append(relative)
    # Deliberately broad, as `_save_deliverable`'s is: the failures nobody enumerated, on writes that
    # are not the gate's routing decision. `noqa` because the failure is recorded to the trace below.
    except Exception as exc:  # noqa: BLE001
        why = f"{type(exc).__name__}: {exc}"
    research = business_research(ledger) if business_digests and why is None else ""
    if research:
        try:
            write_shared(ledger, SHARED_PATHS.business_research, research)
            written.append(SHARED_PATHS.business_research)
        except Exception as exc:  # noqa: BLE001 - recorded to the trace below, as the loop's is
            why = f"{type(exc).__name__}: {exc}"
    event: dict[str, Any] = {
        "node": "req_gate",
        "phase": SHARED_PAGES,
        "pages": len(written),
        "files": written,
    }
    if why is not None:
        event["why"] = why
    try:
        append_trace(ledger, event)
    # S110 as well as BLE001: there is nowhere left to record this. See `_save_deliverable`.
    except Exception:  # noqa: BLE001, S110
        pass
    return written


def _verdict(requirement_set: RequirementSet) -> str:
    """`validated R1–R9 (9 requirements)`, or `validated R1 (1 requirement)` for a single one: the
    ids as recorded, first and last in the set's own order, and the count so the range cannot be
    misread when the ids are not consecutive."""
    ids = [req.id for req in requirement_set.requirements]
    count = len(ids)
    span = ids[0] if count == 1 else f"{ids[0]}–{ids[-1]}"
    verdict = f"{requirement_set.status} {span} ({count} requirement{'' if count == 1 else 's'})"
    # The ask's looked-up terms: the count and the excluded ones by name, so the
    # Architect reads the narrowing in the verdict line before it opens a page.
    terms = [term for req in requirement_set.requirements for term in req.scope_terms]
    if terms:
        excluded = [t.term for t in terms if t.resolution == "excluded" and t.evidence]
        plural = "" if len(terms) == 1 else "s"
        verdict += f"; {len(terms)} scope term{plural}, {len(excluded)} excluded with evidence"
        if excluded:
            verdict += ": " + ", ".join(excluded)
    return verdict


def architect_payload(
    requirement_set: RequirementSet, ledger: RunLedger, *, business_digests: bool | None = None
) -> dict[str, Any] | str:
    """The Architect's input: the hand-off note, with the requirements written as pages under `shared/`.

    For a validated set this writes the pages —
    `_publish_shared_pages`, which never raises — and returns `shared_pages.handoff_note(...)`: the
    heading, the verdict (`validated R1–Rn (n requirements)`), `ARCHITECT_GUIDANCE` and the file index
    — `requirements.md`, `guidance/business.md`, and `requirements/` in the user's directory sentence
    with the first id as the example. Contents are never pasted: the note is the size of its file list
    (under 4,000 characters, pinned). A `str` rather than a dict, because the note *is* text and
    `nodes.base._as_text` hands a string through unchanged; `gate_status` recognises it by its first
    line and verdict (`_note_status`).

    A ledger that records no `shared` directory gets the note without the pages, and the
    `shared_pages` event says so — skip and hand over, never raise; see `_publish_shared_pages`.

    With the Business digests on (`business_digests`, or the setting when `None`: see
    `business_digests_on`) and at least one accepted digest of a Business dispatch in the ledger, the
    page `research/business.md` is written too and the file index names it. Off, no such digest or
    a page that could not be written: the note is the one described above.

    A `blocked` set is returned as it came: there is no page for a note to point at,
    and its payload goes to `escalate`, which renders the blocked reason.
    """
    if requirement_set.status != "validated":
        return requirement_set.model_dump(mode="json")
    written = _publish_shared_pages(
        ledger, requirement_set, business_digests=business_digests_on(business_digests)
    )
    return handoff_note(
        source=HANDOFF_SOURCE,
        verdict=_verdict(requirement_set),
        # The pre-fetched pages: one line each, after the three sentences.
        # The run's spaces: one line, after the pages.
        guidance=[
            *ARCHITECT_GUIDANCE,
            *prefetch_lines(ledger.get(PREFETCH_KEY)),
            *space_ids_lines(ledger),
            *producer_lines(requirement_set),
        ],
        files=[
            (
                SHARED_PATHS.requirements_index,
                (
                    "the index: one row per requirement — id, statement, number of acceptance "
                    "criteria, existing surfaces, page"
                ),
            ),
            (
                BUSINESS_GUIDANCE_PAGE,
                (
                    "the Business Agent's guidance record: what it searched, where the guidance "
                    "came from, whether it fell back to its steering file"
                ),
            ),
        ]
        + (
            [
                (
                    ASSUMED_EXCLUSIONS_PAGE,
                    (
                        "exclusions the Business Agent assumed although the estate holds a surface: "
                        "decide each, kept or reversed, in the design's scope_decisions"
                    ),
                )
            ]
            if _assumed(requirement_set)
            else []
        )
        + (
            [
                (
                    SHARED_PATHS.business_research,
                    (
                        "what the Business Agent's researchers already found: per question, the "
                        "components, services, files and dependents named, and the notes"
                    ),
                )
            ]
            if SHARED_PATHS.business_research in written
            else []
        ),
        directories=[
            (SHARED_PATHS.requirements_dir, "requirement", requirement_set.requirements[0].id)
        ],
    )


def _note_status(text: str) -> str | None:
    """`"validated"` for the hand-off note `architect_payload` writes; `None` for anything else.

    The note is recognised by the two lines this module owns — `NOTE_HEADING` first, then the
    `**Verdict:**` line beginning with the status — and by nothing looser: a RequirementSet's JSON,
    the refusal dict and a model's prose never start with the heading, so a note can only ever route
    on `requirements_validated`, and everything that is not a note falls through to the JSON reading
    of `gate_status`. Only a validated set is ever written as a note, so a note with any other
    verdict is not one this gate wrote and reads as `None` — which `gate_status` turns into
    `UNREADABLE`, the safe side.

    The heading may follow a label. The Graph wraps this node's `MultiAgentResult` in an outer
    `NodeResult`, and `payload_of` renders that as `str(result)` — `req_gate: # Hand-off from
    req_gate` — which is the same prefix `extract_json_object`'s scan tolerates for the JSON
    payloads; the heading is still the first line, so the label is the one thing allowed before it.
    """
    lines = text.strip().splitlines()
    if not lines:
        return None
    first = lines[0].strip()
    if first != NOTE_HEADING and not first.endswith(f": {NOTE_HEADING}"):
        return None
    for line in lines[1:]:
        if line.startswith(_VERDICT_PREFIX):
            verdict = line.removeprefix(_VERDICT_PREFIX).strip()
            return "validated" if verdict.startswith("validated") else None
    return None


def _is_requirement_set(data: dict[str, Any]) -> bool:
    """`status` is required on a RequirementSet and `requirements` carries it, so either key marks
    the artifact — and neither is likely to head a JSON object a stakeholder quoted in their prompt.
    Matching on shape rather than on full validation keeps pydantic's field-level error for a
    genuinely malformed artifact, instead of reporting it as a missing one."""
    return "status" in data or "requirements" in data


def parse_requirement_set(text: str) -> RequirementSet:
    """Recover the artifact from a node payload.

    Agent nodes with structured_output_model emit clean JSON, but a fake or a retried model may
    wrap it in prose — and the SDK prepends the stakeholder's prompt, which may itself quote JSON.
    So take the first embedded object shaped like a RequirementSet, not merely the first that parses.
    """
    data = extract_json_object(text, _is_requirement_set)
    if data is None:
        raise ValueError(f"no RequirementSet found in node payload: {text[:120]!r}")
    return RequirementSet.model_validate(data)


def requirement_brief(requirement_set: RequirementSet) -> list[dict[str, Any]]:
    """What the Developer needs to read a requirement rather than only cite its id.

    Three fields, not the whole `Requirement`. `id` is what every citation resolves against;
    `statement` is the sentence the requirement *is*: without it the Developer would see a
    requirement only through the architect's
    paraphrase and could not notice one the architect narrowed or dropped half of. `acceptance_criteria`
    is what "done" means in the requirement's own words, at the granularity the Developer is told to
    cite (`1.2`, `3.1`), which is what makes a citation checkable by a human rather than merely
    resolvable by `resolve_requirement_id`.

    `input`, `logic`, `measurable_output`, `existing_surfaces` and `assumption` are deliberately left
    out: the design is the architect's answer to those, the Developer is handed the design in the same
    payload, and repeating them would grow the heaviest prompt in the pipeline to restate what the
    document beside them already says. Plain dicts rather than models because this goes into the
    ledger, which must stay JSON-serializable for the graph checkpoint.

    A requirement that names producers carries them under `producers` (`outcome`, `system`,
    `today`): the design role's sketch is measured against them and the design gate reports the
    ones no story writes. A requirement without any has no such key.
    """
    return [
        {
            "id": requirement.id,
            "statement": requirement.statement,
            "acceptance_criteria": list(requirement.acceptance_criteria),
            # Who must produce each outcome, only when the requirement names any.
            **(
                {"producers": [p.model_dump(mode="json") for p in requirement.producers]}
                if requirement.producers
                else {}
            ),
        }
        for requirement in requirement_set.requirements
    ]


def producer_lines(requirement_set: RequirementSet) -> list[str]:
    """The hand-off note's lines about producers: one sentence that says what they are, then one
    line per requirement that names any (`render.producers_line`). `[]` when none does."""
    named = [
        f"{requirement.id}: {producers_line(requirement.producers)}"
        for requirement in requirement_set.requirements
        if requirement.producers
    ]
    return [PRODUCERS_GUIDANCE, *named] if named else []


def stashed_requirements(ledger: RunLedger) -> list[dict[str, Any]]:
    """The requirement briefs `req_gate` stashed, or `[]` — and **never raises**.

    Read on `design_gate`'s accept path, where the design has already been validated and written to
    both roots. A `KeyError` there would abort the graph with `Status.FAILED` and no `HALT.md`, losing
    a run over a missing audit field — the same trade `record_guidance`'s findings make, and the wrong
    way round. So every failure is a `[]`: a ledger without the key, a ledger that is not a mapping
    at all, or a value of some other shape entirely. The Developer then works from the design
    alone, which is a worse run and not a failed one.

    Non-dict entries are dropped rather than passed on, because the consumer is a JSON payload a model
    reads: a stray string among the briefs is noise in the one place the requirement text has to be
    unambiguous.
    """
    try:
        stashed = ledger[REQUIREMENTS_KEY]
    # TypeError for a ledger that is not a mapping, KeyError for one without the key. Both
    # are "there is nothing stashed", and neither is worth a run.
    except KeyError, TypeError:
        return []
    if not isinstance(stashed, list):
        return []
    return [item for item in stashed if isinstance(item, dict)]


def latest_payload(state: Any, node_id: str) -> str:
    result = state.results.get(node_id)
    if result is None:
        raise KeyError(f"node {node_id} has not produced a result yet")
    return payload_of(result)


def _save_deliverable(ledger: RunLedger, requirement_set: RequirementSet) -> list[str]:
    """Bank `requirements.md` and the role's grounding report, and return the guidance findings.

    **Never raises**, and that is the whole reason it is a function. By the time it is called the
    artifact has already validated and `requirements.json` is already on disk, so every failure
    reachable from here is a failure to file a *copy* or a note: `write_spec_artifact`'s
    artifacts-directory half already degrades on its own, but its run-directory half raises, and
    `record_guidance` appends to the trace, which a full disk or a read-only mount can refuse. A gate
    that died there would throw away a validated requirement set — and, because a raising node aborts
    the graph, it would do so with no `HALT.md` either.

    One guard covers both calls, so there is a single statement of the trade. The document is written
    first because it is the customer's deliverable and the trace note is the audit trail; if the run
    directory is broken enough to fail the first call, the second would almost certainly fail too.

    The document written is `render_requirements(requirement_set)`, and an oversize Overview is
    noted in the trace from inside the same guard — a finding about work that has already
    succeeded, on the same terms as the other two writes.
    """
    findings: list[str] = []
    try:
        # A `blocked` set has no markdown (the contract permits it, since a run blocked on an
        # irreconcilable conflict never wrote a document), and writing an empty `requirements.md`
        # would put a file in the artifacts directory that reads as a lost deliverable.
        if requirement_set.status == "validated":
            # Rendered from the fields: the Business Agent's `markdown` is the Overview
            # under `## Introduction`, the sections are the structured requirements, and the heading
            # per requirement is the shape `terminal.annotate_requirements` anchors on.
            # `render_requirements` never raises on a validated set.
            write_spec_artifact(ledger, "requirements.md", render_requirements(requirement_set))
            note_overview_oversize(ledger, "req_gate", requirement_set.markdown)
        findings = record_guidance(ledger, "business", requirement_set.guidance)
    # Deliberately broad: the point is the failures nobody enumerated, on writes that are not the
    # gate's routing decision. `noqa` because BLE001 exempts a blind except that logs, and this one
    # records to the trace instead.
    except Exception as exc:  # noqa: BLE001
        try:
            append_trace(
                ledger,
                {
                    "node": "req_gate",
                    "phase": "failed",
                    "what": "saving requirements.md and the guidance record",
                    "why": f"{type(exc).__name__}: {exc}",
                },
            )
        # S110 as well as BLE001: there is deliberately nowhere left to record this. The trace log is
        # the thing that just failed, and this gate has no logger — swallowing it keeps a validated
        # requirement set moving, which is the entire point of the guard.
        except Exception:  # noqa: BLE001, S110
            pass
    return findings


def _prefetch(
    ledger: RunLedger,
    requirement_set: RequirementSet,
    blast_caller: Caller | None,
    repositories: RepositoriesCaller | None,
    prefetch_max: int,
) -> None:
    if requirement_set.status != "validated":
        return
    if blast_caller is None:
        record_skipped(ledger, SKIPPED_NO_CALLER)
        return
    try:
        shared_dir(ledger)
    except KeyError as exc:
        record_skipped(ledger, str(exc))
        return
    repositories_error: str | None = None
    known: list[str] = []
    if repositories is not None:
        try:
            known = list(repositories())
        except Exception as exc:  # noqa: BLE001 - a failed listing is recorded, the seeds fall back
            repositories_error = f"{type(exc).__name__}: {exc}"
    # A multirepo trial root is named by its start repository, not the harness's directory.
    workspace = str(ledger.get("workspace") or "")
    workspace_name = start_repository_name(Path(workspace)) if workspace else ""
    # On a workspace that is itself the repository the name is the directory's own
    # (a harness worktree's, an operator's): a seed when the estate holds a space of that name, never
    # recorded `unresolved` - nobody stated it.
    own_directory = bool(workspace) and workspace_name == Path(workspace).name
    if known:
        seeds, unresolved = seed_spaces(requirement_set, workspace_name, known)
        if own_directory:
            unresolved = [name for name in unresolved if name != workspace_name]
    else:
        # No listing: the surfaces' own spellings are the seeds, the workspace name is recorded unresolved.
        seeds = []
        for req in requirement_set.requirements:
            for surface in req.existing_surfaces:
                space = surface.split("::", 1)[0].strip()
                if space and "@" in space and space not in seeds:
                    seeds.append(space)
        unresolved = [workspace_name] if workspace_name and not own_directory else []
    try:
        prefetch_blast_radius(
            ledger,
            seeds,
            blast_caller,
            cap=prefetch_max,
            unresolved=unresolved,
            repositories_error=repositories_error,
        )
    except Exception as exc:  # noqa: BLE001 - the pre-fetch is a convenience; the run goes on
        record_skipped(ledger, f"prefetch failed: {type(exc).__name__}: {exc}")


def build_req_gate(
    ledger: RunLedger,
    *,
    blast_caller: Caller | None = None,
    repositories: RepositoriesCaller | None = None,
    prefetch_max: int = DEFAULT_BLAST_RADIUS_PREFETCH_MAX,
    business_digests: bool | None = None,
    criteria_per_clause_max: float | None = None,
) -> FunctionNode:
    """The gate. `blast_caller` / `repositories` are the Lorekeeper callers the
    pre-fetch runs through — `space_blast_radius.caller_for` and `prefetch.repositories_caller_for` over
    the roles' tools, wired by `graph.build_graph`; without the first the pre-fetch records `skipped`.
    `business_digests` states whether the Business researchers' digests are handed to the Architect;
    `None` reads the setting (`business_digests_on`). `criteria_per_clause_max` is the ratio above
    which a set that was already asked once is left standing; `None` reads the setting, 0 is off.
    """

    def gate(task: str, invocation_state: dict[str, Any]) -> Any:
        try:
            requirement_set = parse_requirement_set(task)
        except ValueError as exc:
            # Raising here would abort the graph on a traceback with no HALT.md. Returning the
            # failure as this node's payload lets `requirements_unreadable` route it to `escalate`,
            # which reports it under MALFORMED_PAYLOAD. pydantic's ValidationError is a ValueError,
            # so this covers both "no artifact found" and "artifact does not validate".
            #
            # The refusal payload names its own halt reason, so `escalate` renders this detail as
            # HALT.md's "Why" instead of guessing from the text. `gate_status` still reports
            # UNREADABLE for it — the payload carries neither `status` nor `requirements`, so
            # `parse_requirement_set` cannot read it either, which is exactly what keeps the gate's
            # three exits exhaustive: this dict routes on `requirements_unreadable` and nothing else.
            detail = f"req_gate could not read a RequirementSet.\n\n{type(exc).__name__}: {exc}"
            append_trace(
                ledger, {"node": "req_gate", "phase": "exit", "status": UNREADABLE, "why": detail}
            )
            return {"halt_reason": MALFORMED_PAYLOAD, "detail": detail}
        write_artifact(ledger, "requirements.json", requirement_set.model_dump_json(indent=2))
        ledger["requirement_ids"] = [r.id for r in requirement_set.requirements]
        # The ids are what the gates' set arithmetic joins on; this is the requirement *text*, stashed
        # for `design_gate` to hand to the Developer. Written unconditionally, beside the ids and from
        # the same validated artifact, so the two cannot disagree about which requirements a run has —
        # a `blocked` set has no requirements and gets `[]`, which is a different fact from a ledger
        # without the key. See `REQUIREMENTS_KEY` for why the ledger rather than a file read.
        ledger[REQUIREMENTS_KEY] = requirement_brief(requirement_set)
        findings = _save_deliverable(ledger, requirement_set)
        # The per-field budgets: measured, recorded, never a refusal. Before the exit
        # event, which stays the last thing this gate records; see `note_verbosity`.
        note_verbosity(ledger, "req_gate", requirement_set)
        # Criteria per clause of the ask: measured, recorded, never a refusal.
        note_ask_ratio(ledger, requirement_set, criteria_per_clause_max)
        # The scope record: the ask's looked-up terms against the ask itself, stashed for
        # `design_gate` and `status.md`, one event — findings, never a refusal; the exit event
        # stays last.
        record = scope_record(requirement_set, ask_text(ledger))
        ledger[SCOPE_KEY] = record.as_dict()
        append_trace(
            ledger,
            scope_event(
                "req_gate",
                terms=len(record.terms),
                counts=record.counts,
                # The terms the Business run's one re-ask named, and every term
                # with its basis (the dump reads `terms` off the stash, the event keeps the count).
                reasked_terms=record.reasked_terms,
                basis=[
                    {"requirement": t["requirement"], "term": t["term"], "basis": t.get("basis")}
                    for t in record.terms
                    if t.get("resolution") == "excluded"
                ],
                findings=record.findings,
            ),
        )
        # The pre-fetch: before the Architect's note is assembled, so the note can name the pages.
        # Never raises, never a refusal: a run without a caller or a shared workspace records one
        # `done` event saying so.
        _prefetch(ledger, requirement_set, blast_caller, repositories, prefetch_max)
        # The pages and the note: the pages are written and their `shared_pages` event
        # recorded here, before the exit event, for the same reason. Never raises.
        payload = architect_payload(requirement_set, ledger, business_digests=business_digests)
        append_trace(
            ledger,
            {
                "node": "req_gate",
                "phase": "exit",
                "status": requirement_set.status,
                "requirement_ids": ledger["requirement_ids"],
                # Recorded, never fatal; see `grounding.guidance`'s module docstring for why the
                # traceability rules halt a run and this one only reports.
                "guidance_findings": findings,
            },
        )
        # The note, not the fields or the document: see `architect_payload`.
        return payload

    return FunctionNode(gate, name="req_gate")


def gate_status(state: Any) -> str:
    """ "validated", "blocked", or "unreadable" — and never raises.

    `should_traverse` has no exception handling and neither do its callers, so a `ValidationError`
    from here would end the run at `Status.FAILED` with no `escalate`, no `HALT.md` and no
    explanation. The three answers are exhaustive and mutually exclusive — `RequirementSet.status` is
    a two-value Literal, and everything else, including the gate's own refusal payload, is
    `UNREADABLE` — so `req_gate` can neither stall nor fork.

    **Three exception types.** `ValueError` covers the payloads: no artifact embedded, or one
    pydantic refuses. A *state* this cannot read at all is covered too — `latest_payload` raises
    `KeyError` when `req_gate` has no result yet, and `AttributeError` when the state has no
    `results` at all. Not reachable through Strands, because
    `Graph._is_node_ready_with_conditions` only evaluates an edge whose `from_node` just completed;
    caught anyway, because the cost of being wrong about that is the whole run with no `HALT.md`, and
    because the other two gates (`design_gate._halt_reason`, `task_gate._halt_reason`) catch it too.

    The validated payload is the hand-off note, so the note is read first
    (`_note_status`) and the JSON second: the note
    routes as `validated` and nothing else, a `blocked` set is its JSON, and everything else —
    the refusal dict, prose, a note with a verdict this gate never writes — is `UNREADABLE`.
    """
    try:
        text = latest_payload(state, "req_gate")
    except KeyError, AttributeError:
        return UNREADABLE
    status = _note_status(text)
    if status is not None:
        return status
    try:
        return parse_requirement_set(text).status
    except ValueError:
        return UNREADABLE


def requirements_validated(state: Any, *, invocation_state: dict[str, Any], **kwargs: Any) -> bool:
    return gate_status(state) == "validated"


def requirements_blocked(state: Any, *, invocation_state: dict[str, Any], **kwargs: Any) -> bool:
    return gate_status(state) == "blocked"


def requirements_unreadable(state: Any, *, invocation_state: dict[str, Any], **kwargs: Any) -> bool:
    return gate_status(state) == UNREADABLE
