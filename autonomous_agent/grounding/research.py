"""Distributed Architect research: the digest contract, the overlap, the records and the rendered result.

**Why a research job exists.** The Solutions-Architect's
blast-radius step is one Agent's tool loop: it calls `search_code`, `trace_dependencies`,
`find_call_chain` and `get_file_components` itself, and every result lands in its own conversation,
which costs input tokens and time on every later call. Strands already runs the tool calls
of *one turn* concurrently; a research **job** is a multi-hop trace done by a separate
researcher whose tool results never enter the Architect's context, returned as a **digest** - with a cap,
a per-job retry and a record. The Architect asks several independent questions in one `dispatch_research`
call, reads the digests, and reconciles what two of its changes both reach.

**This module is the pure half, and it is a leaf on purpose** - the `nodes/segments.py` split, applied
again. It holds the contract a researcher is forced to emit (`ResearchDigest`, `Dependent`), the
reconciliation the Architect is owed (`overlap`), the record types the ledger and `status.md` read
(`JobRecord`, `DispatchRecord`), the one text the Architect reads (`render_result`), the label every
researcher records under (`research_label`) and the constants the trace consumers and the tool registry
key on. **No I/O, no ledger, no model call, no trace**, and no import from `roles/`, `nodes/`,
`activity` or `ledger`: it reaches `config` for `role_label` and `contracts` for `absent_list_is_empty`
and nothing else, so every claim here - what an overlap is, what a record carries, what the Architect is
told - is a unit assertion, and a fault in the engine cannot be a fault in the arithmetic. The **engine**
(`grounding/research_dispatch.py`) builds on it: the `DevPool._run`/`_child` loop reduced to
independent jobs - a semaphore, a fresh researcher per attempt, `asyncio.wait_for` per attempt, a stop
after the last failure while running jobs finish - and the `@tool` closure that hands `render_result`'s
text back to the Architect. Import direction: `research_dispatch -> research`, `roles/factory ->
research_dispatch`, `nodes/terminal -> research` only.

**The digest is a pydantic model the model is handed, so it follows `contracts.py`'s rules.** One
model-facing sentence per docstring (pydantic emits a nested docstring as the schema node's
`description`), `Field(description=..., examples=[...])` on every field the researcher fills,
`absent_list_is_empty` on every list (Strands advertises a field with a default as nullable; the schema
has to be true), and the repo-facing reasoning in `#:` comments and here. **Every id is copied verbatim
and nothing here validates the component-id format**: a format validator refuses the whole digest and
costs a full re-emission, so a digest that spells an id oddly is a digest the Architect reads,
not a paid call refused. `via` is a string with examples for the same reason: an edge kind Lorekeeper
returns that this file did not enumerate must not refuse the digest.

**The overlap is computed in code, not asked of the model.** `overlap` keeps only a name two or more
*distinct* jobs cite, under four maps (`components`, `services`, `files`, `shared_resources`), each
`name -> [job numbers]`, keys sorted, numbers sorted and deduplicated, comparison after `strip()`. A
dependent a job reached counts as a citation of its component, its service and its file: a dependent
two changes both reach is exactly the resource the Architect must carry once, whether or not the
researcher also listed it under `components`. The instruction the Architect is owed rides in the result
(`render_result`) and not only in a prompt, because the result is what it reads at the moment it decides.

**Stop is a state of the record, not an exception.** `DispatchRecord.stopped` and `stopped_after` say
that the dispatch stopped starting jobs after a job failed its last attempt; every job still has a status
(`done | failed | not-started`) and a `not-started` job carries the reason in `why`. Nothing here raises
on a record. **A digest is recorded, never verified**: every figure in a record is what a researcher
reported, and nothing in this pipeline checks it against Lorekeeper.

**The dispatching role is a parameter, not a second copy.** The Architect and the Business Agent
both dispatch, so `research_label` takes the `family` its spend folds to, `RESEARCH_ROLES`/`research_role` name the
guardrail per family, and `DispatchRecord.role` says who asked - defaulting to the Architect, so a
record without a role reads as the Architect's. Alongside `overlap`
(what two or more digests name), `gaps` is the cheap half of *missing*: the `done` jobs whose digest
names no component are what Lorekeeper answered with nothing, and the result says so, because a null
result is not evidence of absence and the Business Agent has `resolve_gap` for exactly that. What a
requirement *should* have asked is not visible in code and stays the role's own judgement.

**The notes are measured, never refused.** `ResearchDigest.notes` has no bound: a model writes to a
stated limit and misses high, so a fixed cap refuses paid
work, and each refusal is one more researcher call. The prompt states a
**budget** (`NOTES_BUDGET_TOKENS`, through this repository's `CHARS_PER_TOKEN` calibration - an
estimate, labelled as one wherever it is written); `notes_measure` reads the accepted digest once, where
it lands, and the engine carries the figures on the `JobRecord`, the `research/job` event and
`render_result` (`notes_chars`/`notes_tokens_est` per job, the over-budget jobs under `over_budget`).
Nothing halts, nothing is refused, nothing is truncated: the dispatching role reads the whole digest.

**The id lists carry no bound.** A researcher asked for a bounded list writes to the bound, and
the dispatching role reads
the digest in place of the tool results, so an id left out is a component it never saw. The schema
text and both prompts ask for every id the trace returned, and nothing cuts a list.
`DIGEST_PURPOSE` says who reads the digest and what the lists hold.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from autonomous_agent import project_config
from autonomous_agent.config import role_label
from autonomous_agent.contracts import absent_list_is_empty, root_tool_schema, tool_schema

#: The tool the Architect calls; the name the Guardrail admits for the Architect only.
RESEARCH_TOOL = "dispatch_research"
#: The `node` every research trace event carries. Not a graph node: no `exit` phase is ever written
#: under it, so the route check's node-exit count is untouched.
RESEARCH_NODE = "research"
#: The ledger key under which the engine records the list of dispatch records.
RESEARCH_KEY = "research"
#: The Guardrail role of an Architect researcher: `workspace=None`, the Lorekeeper read tools,
#: `ResearchDigest`. `RESEARCH_ROLES` is the per-family map.
RESEARCH_ROLE = "architect_research"
#: The role an Architect researcher's usage folds to through `config.role_family`, and the
#: default `family` of `research_label` and `role` of a `DispatchRecord` - a record without a role
#: is the Architect's.
RESEARCH_FAMILY = "architect_design"
#: The Guardrail role of a Business researcher.
BUSINESS_RESEARCH_ROLE = "business_research"
#: Dispatching family -> the Guardrail role of its researchers. The two roles that dispatch;
#: `research_role` is the reader, and it does not raise on a family this map does not name.
RESEARCH_ROLES = {RESEARCH_FAMILY: RESEARCH_ROLE, "business": BUSINESS_RESEARCH_ROLE}

#: The four trace phases. Deliberately none is `exit`: the three trace consumers count node exits
#: by that phase, and a research event is not a node leaving the graph.
PHASE_DISPATCH = "dispatch"
PHASE_ATTEMPT = "attempt"
PHASE_JOB = "job"
PHASE_DONE = "done"

#: The three terminal statuses of a job. `not-started` is spelled with the hyphen the design backlog
#: uses for the same state (`nodes/design_backlog.py`), so a reader meets one spelling.
JOB_DONE = "done"
JOB_FAILED = "failed"
JOB_NOT_STARTED = "not-started"

#: The budget on `ResearchDigest.notes`, in tokens - a **budget, not a bound**.
#: A model writes to a stated limit and misses
#: high, so a fixed cap refuses paid work and each refusal is one more researcher call. The prompt
#: states this figure; `notes_measure` reports against it; nothing refuses, truncates or halts.
NOTES_BUDGET_TOKENS: int = project_config.default("research.notes_budget_tokens")
#: Characters per token: this repository's calibration, an estimate labelled as one everywhere it is
#: written (`notes_tokens_est`). The provider is not asked to count.
CHARS_PER_TOKEN = 4
#: The budget in characters, what the prompt quotes as "roughly 40,000 characters" and what
#: `notes_measure` compares against.
NOTES_BUDGET_CHARS = NOTES_BUDGET_TOKENS * CHARS_PER_TOKEN

#: The four maps of an `Overlap`, in the order they render.
OVERLAP_FIELDS = ("components", "services", "files", "shared_resources")
#: The list fields of a digest a report sizes it by, in the order they render.
DIGEST_LIST_FIELDS = ("components", "services", "files", "dependents", "shared_resources")

#: What the digest is for, in one sentence, as both researcher prompts carry it:
#: who reads the digest and what the lists hold - every id the trace returned.
DIGEST_PURPOSE = (
    "The digest is what the role that asked reads in place of your tool results - `notes` carries the "
    "findings and the lists every id the trace returned."
)


#: The fixed sentence every result carries: what the Architect owes for an `overlap` entry.
OVERLAP_INSTRUCTION = (
    "Every entry under overlap is a resource two or more of your changes reach (the job numbers say "
    "which): carry its repair in one story or order the two stories with depends_on, and record it "
    "once in blast_radius.impacts."
)
#: Appended when the dispatch stopped: the queries it never started are unanswered.
STOPPED_INSTRUCTION = (
    "The dispatch stopped after {after} failed: the not-started queries were not answered, and a "
    "failed or not-started query is yours to trace directly in this conversation or to leave out of "
    "changed."
)
#: Appended when `gaps` is non-empty: a done job whose digest names
#: no component is a question Lorekeeper answered with nothing, which is not the same as an answer.
GAPS_INSTRUCTION = (
    "Every entry under gaps is a question Lorekeeper answered with nothing - not evidence of absence: "
    "ask it directly in this conversation, or resolve it through resolve_gap and record the assumption "
    "when you are the Business Agent."
)


# --- the contract --------------------------------------------------------------------------------


class Dependent(BaseModel):
    """One component the traced change reaches, and what the change would do to it."""

    model_config = ConfigDict(json_schema_extra=tool_schema)

    component: str = Field(
        description=(
            "The Lorekeeper component id of the dependent - a caller, importer or route consumer "
            "the upstream trace reached. Copy it verbatim from the tool output."
        ),
        examples=["billing-service@main::billing.service.BillingServiceImpl.refundOrder#1:9b1e00"],
    )
    service: str = Field(
        description="The service the dependent lives in, as its Lorekeeper space names it.",
        examples=["billing-service"],
    )
    file: str | None = Field(
        default=None,
        description=(
            "The repository-relative path of the file the dependent lives in, as get_file_components "
            "or the trace reported it; null when the trace did not return one."
        ),
        examples=["billing-service/src/main/java/billing/service/BillingServiceImpl.java"],
    )
    via: str = Field(
        description=(
            "The edge kind that connects the dependent to the component you were asked about, as the "
            "trace names it: CALLS, IMPORTS, CALLS_REMOTE, or route for a route consumer."
        ),
        examples=["CALLS", "IMPORTS", "CALLS_REMOTE", "route"],
    )
    effect: str = Field(
        min_length=1,
        description=(
            "What a change to the traced component would do to this dependent, in one sentence: the "
            "signature, response shape, route or behaviour it relies on."
        ),
        examples=[
            (
                "Reads `orderStatus` from the response to decide whether the order is refundable; "
                "a renamed field breaks it."
            )
        ],
    )


class ResearchDigest(BaseModel):
    """What one research question established in Lorekeeper, digested for the Solutions-Architect."""

    model_config = ConfigDict(json_schema_extra=root_tool_schema)

    query: str = Field(
        min_length=1,
        description="The question you were asked, copied verbatim.",
        examples=["What reaches orders-service getOrderById upstream, and through which edges?"],
    )
    components: list[str] = Field(
        default_factory=list,
        description=(
            "Lorekeeper component ids this question reached - the one you were asked about and every "
            "one the trace returned - copied verbatim from the tool output."
        ),
        examples=[["orders-service@main::orders.service.OrderServiceImpl.getOrderById#1:3f2a1c"]],
    )
    services: list[str] = Field(
        default_factory=list,
        description="The services the components belong to, as their Lorekeeper spaces name them.",
        examples=[["orders-service", "billing-service"]],
    )
    files: list[str] = Field(
        default_factory=list,
        description="Repository-relative paths of the files the components live in.",
        examples=[["orders-service/src/main/java/orders/service/OrderServiceImpl.java"]],
    )
    dependents: list[Dependent] = Field(
        default_factory=list,
        description=(
            "One entry per dependent the upstream trace reached, with the edge kind and what a change "
            "would do to it. Empty when the trace reached nothing."
        ),
    )
    shared_resources: list[str] = Field(
        default_factory=list,
        description=(
            "Types, tables, topics, queues and configuration that another service also reads or "
            "writes, named as the code names them."
        ),
        examples=[["orders table", "OrderStatus enum", "order-events topic"]],
    )
    notes: str = Field(
        description=(
            "What the Solutions-Architect must know that the fields above do not say; empty when there "
            f"is nothing. Aim for at most about {NOTES_BUDGET_TOKENS:,} tokens (roughly "
            f"{NOTES_BUDGET_CHARS:,} characters); a longer answer is accepted and its length is reported, "
            "never refused. A null result is not evidence of absence - say what you searched and did "
            "not find."
        ),
        examples=["Both callers tolerate extra fields; no route consumer found for /orders/{id}."],
    )

    @field_validator(
        "components", "services", "files", "dependents", "shared_resources", mode="before"
    )
    @classmethod
    def _absent_is_empty(cls, v: Any) -> Any:
        """`None` -> `[]` for these fields, because Strands advertises these fields as nullable and
        omitting them already yields `[]`. See `absent_list_is_empty`."""
        return absent_list_is_empty(v)


def notes_measure(text: str) -> tuple[int, int, bool]:
    """`(chars, tokens_est, over_budget)` for a digest's `notes`: `len(text)`,
    `ceil(chars / CHARS_PER_TOKEN)` and `chars > NOTES_BUDGET_CHARS`.

    The one measurement of the budget, taken where the digest lands. The token figure is an
    estimate under this repository's calibration and is named as one (`notes_tokens_est`); the provider
    is not asked. Never raises: a value that is not a string measures as empty.
    """
    chars = len(text) if isinstance(text, str) else 0
    return chars, math.ceil(chars / CHARS_PER_TOKEN), chars > NOTES_BUDGET_CHARS


# --- the overlap ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Overlap:
    """The names two or more jobs cited, each with the sorted numbers of the jobs that cited it."""

    components: dict[str, list[int]] = field(default_factory=dict)
    services: dict[str, list[int]] = field(default_factory=dict)
    files: dict[str, list[int]] = field(default_factory=dict)
    shared_resources: dict[str, list[int]] = field(default_factory=dict)

    def as_dict(self) -> dict[str, dict[str, list[int]]]:
        return {name: dict(getattr(self, name)) for name in OVERLAP_FIELDS}

    def counts(self) -> dict[str, int]:
        """How many shared names each map holds - the figures the `done` trace event carries."""
        return {name: len(getattr(self, name)) for name in OVERLAP_FIELDS}


def overlap(digests: Sequence[tuple[int, ResearchDigest]]) -> Overlap:
    """The names two or more *distinct* jobs cite, under the four maps, with the citing job numbers.

    Comparison is after `strip()`, so whitespace around an id does not split one resource in two; an
    empty name is not a citation. A name one job cites twice is cited by one job, so it is not an
    overlap; a job number handed in twice is one job. A dependent counts as a citation of its
    `component`, `service` and `file`. Keys come back sorted and each job list sorted and deduplicated,
    so two dispatches over the same digests render the same text. Never raises on any sequence of pairs.
    """
    buckets: dict[str, dict[str, set[int]]] = {name: {} for name in OVERLAP_FIELDS}
    for job, digest in digests:
        for name in OVERLAP_FIELDS:
            _cite(buckets[name], getattr(digest, name, ()), job)
        for dependent in digest.dependents:
            _cite(buckets["components"], (dependent.component,), job)
            _cite(buckets["services"], (dependent.service,), job)
            _cite(buckets["files"], (dependent.file,), job)
    return Overlap(**{name: _shared(buckets[name]) for name in OVERLAP_FIELDS})


def _cite(bucket: dict[str, set[int]], names: Iterable[str | None], job: int) -> None:
    for raw in names:
        if not isinstance(raw, str):
            continue
        name = raw.strip()
        if name:
            bucket.setdefault(name, set()).add(job)


def _shared(bucket: dict[str, set[int]]) -> dict[str, list[int]]:
    return {name: sorted(jobs) for name, jobs in sorted(bucket.items()) if len(jobs) >= 2}


# --- the records ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class JobRecord:
    """One research job's terminal outcome: what was asked, what came back, what it cost."""

    #: 1-based position of the query in the dispatch call.
    job: int
    query: str
    #: `JOB_DONE`, `JOB_FAILED` or `JOB_NOT_STARTED`.
    status: str
    #: Researchers built for this job; `0` for a job the stop kept from starting.
    attempts: int
    elapsed_s: float
    #: The last attempt's reason when failed; the stop's reason when not started; `None` when done.
    why: str | None
    digest: ResearchDigest | None
    #: The harvested usage of every attempt, failed ones included; `None` when nothing ran.
    usage: dict[str, int] | None
    #: Read from the ledger's activity counters under the job's labels by the engine; `None` when
    #: nothing was recorded. Never computed here.
    model_calls: int | None
    tool_calls: int | None
    #: The container the last attempt ran in, `None` for an in-process researcher.
    container: str | None = None
    #: The job's last attempt asked the query reworded as a neutral lookup (after
    #: the ordinary attempts ended with the provider's content filter).
    reworded: bool = False
    #: The accepted digest's `notes`, measured once by `notes_measure` where it landed:
    #: its characters, `ceil(chars / CHARS_PER_TOKEN)` - an
    #: estimate, never a provider count - and whether it exceeded `NOTES_BUDGET_CHARS`. The record's
    #: last three fields, with defaults: 0 / 0 / False for a job
    #: without a digest. Reported, never enforced: nothing refuses or truncates on these.
    notes_chars: int = 0
    notes_tokens_est: int = 0
    notes_over_budget: bool = False

    def as_dict(self) -> dict[str, Any]:
        """JSON-ready: the digest as `model_dump(mode="json")` or `None`, plus its per-field counts and
        the notes measure."""
        digest = None if self.digest is None else self.digest.model_dump(mode="json")
        return {
            "job": self.job,
            "query": self.query,
            "status": self.status,
            "attempts": self.attempts,
            "elapsed_s": self.elapsed_s,
            "why": self.why,
            "reworded": self.reworded,
            "digest": digest,
            "digest_counts": digest_counts(self.digest),
            "usage": None if self.usage is None else dict(self.usage),
            "model_calls": self.model_calls,
            "tool_calls": self.tool_calls,
            "notes_chars": self.notes_chars,
            "notes_tokens_est": self.notes_tokens_est,
            "notes_over_budget": self.notes_over_budget,
        }


def digest_counts(digest: ResearchDigest | None) -> dict[str, int] | None:
    """How many entries each list of the digest holds, or `None` for no digest."""
    if digest is None:
        return None
    return {name: len(getattr(digest, name)) for name in DIGEST_LIST_FIELDS}


@dataclass(frozen=True)
class DispatchRecord:
    """One `dispatch_research` call: its bounds, every job's outcome, the overlap and whether it stopped."""

    #: 1-based count of `dispatch_research` calls in the run.
    dispatch: int
    #: The width that was applied: the cap number, or `config.UNBOUNDED` (`"unbounded"`) when the gate
    #: admitted every job (the `agentcore` backend).
    #: A word there, never a number, so a report reads the cap that was applied.
    cap: int | str
    retries: int
    timeout_s: int
    jobs: list[JobRecord]
    overlap: Overlap
    #: True when a job failed its last attempt and no further job was started.
    stopped: bool
    #: The job whose last failure stopped the dispatch; `None` when it did not stop.
    stopped_after: int | None
    elapsed_s: float
    #: The family that dispatched (`architect_design` or `business`); the report groups by it. Last,
    #: with a default, so a positional construction without it builds the same record and
    #: a record without a role reads as the Architect's.
    role: str = RESEARCH_FAMILY

    def counts(self) -> dict[str, int]:
        """Jobs by terminal status, keyed `done`, `failed`, `not_started`."""
        statuses = [job.status for job in self.jobs]
        return {
            "done": statuses.count(JOB_DONE),
            "failed": statuses.count(JOB_FAILED),
            "not_started": statuses.count(JOB_NOT_STARTED),
        }

    def as_dict(self) -> dict[str, Any]:
        """JSON-ready: the shape `ledger[RESEARCH_KEY]` holds and `status.md` reads."""
        return {
            "role": self.role,
            "dispatch": self.dispatch,
            "cap": self.cap,
            "retries": self.retries,
            "timeout_s": self.timeout_s,
            "jobs": [job.as_dict() for job in self.jobs],
            "overlap": self.overlap.as_dict(),
            "counts": self.counts(),
            "stopped": self.stopped,
            "stopped_after": self.stopped_after,
            "elapsed_s": self.elapsed_s,
        }


#: The key that marks a dispatch record rebuilt from the trace's `research`
#: events - the ledger never held it - and the keys only such a record carries: the overlap as the
#: `done` event counted it (the names were on the record that did not land) and how many of the
#: dispatch's jobs have no `job` event.
FROM_TRACE = "from_trace"
OVERLAP_COUNTS = "overlap_counts"
UNRECORDED = "unrecorded"


def _dispatch_key(item: Mapping[str, Any]) -> tuple[str, str]:
    role = item.get("role")
    return (role if isinstance(role, str) and role else RESEARCH_FAMILY, str(item.get("dispatch")))


def records_from_trace(events: Any, known: Any = ()) -> list[dict[str, Any]]:
    """The dispatches the trace holds and `known` (the ledger's records) does not, each rebuilt from
    its `research` events in `DispatchRecord.as_dict()`'s shape as far as the events carry it:
    the bounds from `dispatch`, one job per `job` event (the last one wins; the
    query and the reason are the event's bounded copies, no digest), the stop and the overlap
    **counts** from `done`. A dispatch whose role wrote another ledger, or one cut before its record
    was stored, is thereby still on `status.md`. In first-seen order; pure, never raises."""
    try:
        held = {
            _dispatch_key(record)
            for record in (known if isinstance(known, list | tuple) else ())
            if isinstance(record, Mapping)
        }
        found: dict[tuple[str, str], dict[str, Any]] = {}
        jobs: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
        asked: dict[tuple[str, str], int] = {}
        for event in events or ():
            if not isinstance(event, Mapping) or event.get("node") != RESEARCH_NODE:
                continue
            phase = event.get("phase")
            if phase not in (PHASE_DISPATCH, PHASE_JOB, PHASE_DONE):
                continue
            key = _dispatch_key(event)
            if key in held:
                continue
            record = found.setdefault(
                key,
                {
                    "role": key[0],
                    "dispatch": event.get("dispatch"),
                    "cap": None,
                    "retries": None,
                    "timeout_s": None,
                    "jobs": [],
                    "overlap": {},
                    OVERLAP_COUNTS: None,
                    "stopped": False,
                    "stopped_after": None,
                    "elapsed_s": None,
                    FROM_TRACE: True,
                },
            )
            if phase == PHASE_DISPATCH:
                record.update({k: event.get(k) for k in ("cap", "retries", "timeout_s")})
            elif phase == PHASE_DONE:
                record.update({k: event.get(k) for k in ("stopped", "stopped_after", "elapsed_s")})
                # A dispatch cut mid-flight closes with `cancelled: true`.
                if event.get("cancelled") is True:
                    record["cancelled"] = True
                counts = event.get("overlap")
                record[OVERLAP_COUNTS] = dict(counts) if isinstance(counts, Mapping) else None
            else:
                jobs.setdefault(key, {})[str(event.get("job"))] = {
                    "job": event.get("job"),
                    "query": str(event.get("query_whole") or event.get("query") or ""),
                    "status": event.get("status"),
                    "attempts": event.get("attempts"),
                    "elapsed_s": event.get("elapsed_s"),
                    "why": event.get("why"),
                    "notes_chars": event.get("notes_chars"),
                    "notes_tokens_est": event.get("notes_tokens_est"),
                    "notes_over_budget": event.get("notes_over_budget"),
                }
            if phase != PHASE_DONE:
                of = event.get("jobs") if phase == PHASE_DISPATCH else event.get("of")
                if isinstance(of, int) and not isinstance(of, bool):
                    asked[key] = max(asked.get(key, 0), of)
        for key, record in found.items():
            record["jobs"] = list(jobs.get(key, {}).values())
            statuses = [job.get("status") for job in record["jobs"]]
            record["counts"] = {
                "done": statuses.count(JOB_DONE),
                "failed": statuses.count(JOB_FAILED),
                "not_started": statuses.count(JOB_NOT_STARTED),
            }
            record[UNRECORDED] = max(0, asked.get(key, 0) - len(record["jobs"]))
        return list(found.values())
    except Exception:  # noqa: BLE001 - a reader of the report, never a reason to lose it
        return []


# --- the result the Architect reads ----------------------------------------------------------------

#: The job fields the Architect acts on. The accounting fields (`usage`, `model_calls`, `tool_calls`,
#: `elapsed_s`, `digest_counts`, `notes_over_budget`) stay in the ledger: a token the Architect reads is
#: a token it pays for. The two notes figures ride along so each job's length is stated
#: beside its status; which jobs are over budget is the `over_budget` list, not a flag per job.
RESULT_JOB_FIELDS = (
    "job",
    "query",
    "status",
    "attempts",
    "why",
    "digest",
    "notes_chars",
    "notes_tokens_est",
)


def gaps(record: DispatchRecord) -> list[dict[str, Any]]:
    """The `done` jobs whose digest names no component, each `{"job", "query"}`, in job order.

    A gap is what Lorekeeper answered with nothing. The reading of *names a component* is `overlap`'s:
    an id under `components` or a dependent's `component`, non-blank after `strip()`. A failed or
    not-started job is not a gap - it was not answered at all, and the stopped sentence owns it. Never
    raises on any record.
    """
    return [
        {"job": job.job, "query": job.query}
        for job in record.jobs
        if job.status == JOB_DONE and job.digest is not None and not _names_a_component(job.digest)
    ]


def _names_a_component(digest: ResearchDigest) -> bool:
    ids = list(digest.components) + [dependent.component for dependent in digest.dependents]
    return any(isinstance(raw, str) and raw.strip() for raw in ids)


def over_budget(record: DispatchRecord) -> list[dict[str, int]]:
    """The jobs whose notes exceeded the budget, each `{"job", "notes_chars", "notes_tokens_est"}`,
    in job order; empty when none did.

    Read from the record's own flags (`JobRecord.notes_over_budget`), never re-measured here, so the
    list and the ledger agree. A report, not a verdict: an over-budget digest is a `done` job the
    dispatching role reads whole. Never raises on any record.
    """
    return [
        {
            "job": job.job,
            "notes_chars": job.notes_chars,
            "notes_tokens_est": job.notes_tokens_est,
        }
        for job in record.jobs
        if job.notes_over_budget
    ]


def render_result(record: DispatchRecord) -> str:
    """The JSON text handed back as the tool result: `dispatch`, `jobs`, `overlap`, `gaps`,
    `over_budget`, `stopped`, `stopped_after`, `instructions`.

    `instructions` is the fixed overlap sentence and, when the dispatch stopped, the sentence naming the
    `not-started` queries as unanswered, and, when `gaps` is non-empty, the sentence that a gap is not
    evidence of absence - stated in the result and not only in the prompt, because the result is what
    the dispatching role reads at the moment it decides.
    """
    body = {
        "dispatch": record.dispatch,
        "jobs": [
            {key: value for key, value in job.as_dict().items() if key in RESULT_JOB_FIELDS}
            for job in record.jobs
        ],
        "overlap": record.overlap.as_dict(),
        "gaps": gaps(record),
        "over_budget": over_budget(record),
        "stopped": record.stopped,
        "stopped_after": record.stopped_after,
        "instructions": instructions(record),
    }
    return json.dumps(body, indent=2, ensure_ascii=False)


def instructions(record: DispatchRecord) -> str:
    """The sentence(s) the dispatching role is owed for this record; see `render_result`.

    Always the overlap sentence; then the stopped sentence when the dispatch stopped; then the gaps
    sentence when `gaps` is non-empty. Appended in that order, never substituted.
    """
    parts = [OVERLAP_INSTRUCTION]
    if record.stopped:
        after = "a job" if record.stopped_after is None else f"job {record.stopped_after}"
        parts.append(STOPPED_INSTRUCTION.format(after=after))
    if gaps(record):
        parts.append(GAPS_INSTRUCTION)
    return " ".join(parts)


# --- the label -----------------------------------------------------------------------------------


def research_label(job: int, attempt: int, family: str = RESEARCH_FAMILY) -> str:
    """`<family>[research-<job>.<attempt>]`: the name one researcher attempt records under.

    Folds to `family` through `config.role_family` - the Architect by default, the Business Agent when it
    dispatched - so every token, call and context figure reaches the total of the role that asked;
    carries the attempt, so a retry does not overwrite the first attempt's usage.
    The two-argument call is the Architect's.
    """
    return role_label(family, f"research-{job}.{attempt}")


def research_role(family: str) -> str:
    """The Guardrail role of a researcher dispatched by `family`: `RESEARCH_ROLES[family]` when named,
    else `<family>_research`.

    Never raises: a refusal names *what kind of role* was refused, and a family this file did not
    enumerate still gets a name of the same shape rather than a `KeyError` inside the factory.
    """
    return RESEARCH_ROLES.get(family, f"{family}_research")
