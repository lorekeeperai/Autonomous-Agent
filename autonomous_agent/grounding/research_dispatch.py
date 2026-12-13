"""Distributed Architect research: the engine that runs the jobs, and the `dispatch_research` tool.

**Why this is a second module and not more of `research.py`.**
`grounding/research.py` is the leaf: the digest contract, the overlap arithmetic, the record
types and the text the Architect reads, with no I/O, no ledger and no model call, so every claim about
*what* a record says is a unit assertion. This module is everything that has a clock, a semaphore, an agent
or a file in it - the `nodes/segments.py` split applied again. The engine calls the leaf and the leaf never
calls back; `roles/factory` imports this module and `nodes/terminal` imports only the leaf. What this module
must not import is `nodes/dev_pool`, whose loop it copies: the two dispatchers have different units (a story
with a workspace and a plan; a question with a digest), and sharing a frame would tie a change in one to a
paid run of the other. The three-line `_why` and the two usage helpers are copied for that reason, not
imported.

**The loop is `DevPool._run`/`_child` reduced to independent jobs.** A job is one query; a dispatch runs at
most `cap` of them at once from a `running` set drained by `asyncio.wait(FIRST_COMPLETED)`, and a slot freed
starts the next job unless the dispatch has stopped. Every attempt is a **fresh** researcher
(`build_researcher(job, attempt)`, labelled `<role>[research-<job>.<attempt>]` for the dispatching
role - `architect_design` or `business`; the number is the researcher's **run** number,
`job_offset + j`, so a second call never re-uses a label, and the per-call `j` lives on in the
prompt and the record) under the shared
`semaphore` - acquired per attempt, released in `finally` - and under `asyncio.wait_for(..., timeout)`. An
attempt that raises `Exception`, exceeds the wall clock, or returns a result without a `ResearchDigest` is
a failed attempt: traced (`research/attempt`) and retried while attempts remain. The semaphore and the
`cap` bound the same thing at two scopes: the cap is *this* dispatch's width and drives the loop; the
semaphore is built once per Architect by `build_dispatch_research` and shared by every call of the run, so
two `dispatch_research` calls emitted in one turn cannot exceed it together.

**Stop is a state of the dispatch, not an exception.** After a job's last attempt fails, the job is `failed`
with its query and reason recorded verbatim and `stopped` is set: no job not yet started is started (each is
`not-started` with `stopped_reason(N)`), and the jobs already running finish and are recorded - `DevPool`'s
shape, for its reason: a stall in Lorekeeper would fail every later job too, and a cancelled job's
spend is unaccounted. The engine then completes with a record in which every job has a status, and the tool
returns it as text. Nothing here raises into the Architect's turn over a failed job, so a failure costs the
Architect a paragraph to read and never the design; a `changed` id it could not trace still refuses the
design at the schema (`changed ⊆ traced`), which is where the enforcement already lives.

**A `BaseException` that is not an `Exception` propagates, after cancelling the running jobs** and
after closing the trace: a `job` event and an unanswered entry per job without
an outcome and a `done` event with `cancelled: true` - still no stored record. The
`_outcome_of` rule: a `CancelledError`, a `KeyboardInterrupt` or a `SystemExit` is the CLI's cancellation
or the harness's `wait_for` reaching this frame, and both depend on it still being in flight when the frame
unwinds. Recording a dispatch about a run that was killed would make a killed trial read as a completed one.

**What is recorded, and what is not verified.** Four trace events under `node: "research"` - `dispatch`,
`attempt` (one per *failed* attempt), `job` (one per job, its terminal outcome) and `done` - and none is
`exit`, because the three trace consumers count node exits by that phase and a research event is not a node
leaving the graph. Usage is harvested off every attempt's agent, failed attempts included, because a
failed call is paid for; `model_calls`/`tool_calls` are read back from the ledger's activity counters under
the attempt labels and never computed here; `ledger["research"]` gains the record's `as_dict()`. **A digest
is recorded, never verified**: every figure is what a researcher reported.

Two readings a maintainer should know. `timed out after N s` is raised by `asyncio.wait_for`, and a
`TimeoutError` the researcher itself raised (`socket.timeout` is one) reads the same way - either is a
failed attempt and is retried, so the difference is in the wording of one trace line. And `cap` may be
omitted by a caller that has only the semaphore: the record then reads the semaphore's free slots at entry
(asyncio's `_value`, read through `getattr` with a default, so a renamed attribute records 1 and raises
nothing), which equals the cap when no other dispatch holds a slot.

**The gate may be unbounded.** `semaphore` is any `Gate` -
an async context manager entered once per attempt: `asyncio.Semaphore`, or `dispatcher.Unbounded`, which
admits every entrant and is what a caller with no cap hands in with `cap=None`. Then every job starts at
once, and `_width` records `config.UNBOUNDED` - the word `"unbounded"`, never a number - on the record, the
ledger stash and the `dispatch` event, so a report reads the width that was applied. A caller that hands in
a semaphore and a cap (`docker`; `agentcore` with `researcher_concurrency`) records the number.

**Research is bounded per role per run**: `ResearchBudget` admits a call's
queries up to `research_max_jobs` and refuses a dispatch past `research_max_dispatches` unless jobs are
left and the remaining budget beats twice the median job time; the tool and the host broker apply it
before `dispatch()`, and a refused or capped call writes `research`/`refused`. Within one dispatch a
file is researched once and, with `research_jobs_per_repository`, the jobs follow the repositories the
questions name (`ResearchBudget.admit`); every dropped question is reported with its reason.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import math
import os
import re
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any, Protocol

from strands import tool
from strands.types.tools import AgentTool

from autonomous_agent import project_config
from autonomous_agent.activity import (
    ACTIVITY_KEY,
    MAX_EVENT_BYTES,
    MODEL_CALLS,
    TOOL_CALLS,
    context_tokens,
    log_audit_event,
    truncate,
)
from autonomous_agent.config import width_label
from autonomous_agent.grounding.prefetch import PREFETCH_KEY, prefetch_block
from autonomous_agent.grounding.research import (
    JOB_DONE,
    JOB_FAILED,
    JOB_NOT_STARTED,
    PHASE_ATTEMPT,
    PHASE_DISPATCH,
    PHASE_DONE,
    PHASE_JOB,
    RESEARCH_FAMILY,
    RESEARCH_KEY,
    RESEARCH_NODE,
    RESEARCH_TOOL,
    DispatchRecord,
    JobRecord,
    ResearchDigest,
    notes_measure,
    overlap,
    render_result,
    research_label,
)
from autonomous_agent.grounding.run_spaces import research_preamble
from autonomous_agent.guardrails.tool_breaker import recorded_lines
from autonomous_agent.ledger import RunLedger
from autonomous_agent.nodes.base import usage_counts

# The type only: at runtime this module imports the four modules the leaf's split names and
# `config.UNBOUNDED` and `config.width_label` - the word an unbounded gate records and its one
# renderer, spelled once there so the fan-out record and this record agree (`research` reaches `config` for
# `role_label`; this module reads three `Settings` attributes).
if TYPE_CHECKING:
    from autonomous_agent.config import Settings


class Gate(Protocol):
    """What `dispatch` asks of its `semaphore`: an async
    context manager entered once per attempt and left in `finally`. `asyncio.Semaphore` fits it, and so
    does `dispatcher.Unbounded`, which admits every entrant; structural, so neither subclasses anything
    here and the engine imports nothing from the dispatcher (which imports this module)."""

    async def __aenter__(self) -> object: ...

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> object: ...


#: `(job, attempt) -> agent`: builds one fresh researcher. `roles.factory.research_factory` is the
#: production one; a test hands in a stand-in.
BuildResearcher = Callable[[int, int], Any]

#: The reason recorded when a researcher returned but its result carried no `ResearchDigest`.
NO_DIGEST = "the researcher returned no ResearchDigest"

#: How many `queries` the `dispatch` trace event lists; the rest is the count in `jobs`.
DISPATCH_EVENT_QUERIES: int = project_config.default("research.dispatch_event_queries")

#: The fixed frame around one question. The job number and count are there so a researcher's transcript
#: is readable on its own; the closing sentence names the forced output so a model that ignores the
#: schema is still told what is owed.
PROMPT = (
    "Research question {job} of {of} from the Solutions-Architect:\n\n{query}\n\n"
    "Answer with a ResearchDigest."
)


#: The research broker's files, spelled once here and read by
#: `dispatcher.ResearchBroker` on the host: a contained role writes `request-<n>.json` under its
#: `/agent/research/` and reads `digest-<n>.txt`.
BROKER_REQUEST_TEMPLATE = "request-{n}.json"
BROKER_DIGEST_TEMPLATE = "digest-{n}.txt"
BROKER_POLL_S: float = project_config.default("research.broker_poll_s")
BROKER_SLACK_S: float = project_config.default("research.broker_slack_s")

#: The event a refused or capped call writes - `research`/`refused`.
PHASE_REFUSED = "refused"
#: The ledger key of the run's execution budget; absent, the settings' timeout applies.
EXECUTION_BUDGET_KEY = "execution_budget_s"


#: The stop reason of a turn the provider's content filter ended, as an attempt's
#: error carries it (`agent_main.CONTENT_FILTERED`, copied like `_why` - see the module docstring).
CONTENT_FILTERED = "content_filtered"
#: The ledger key of the research questions no attempt answered: `{role, dispatch, job, query, why}`.
UNANSWERED_KEY = "research_unanswered"
#: How many names the reworded query keeps.
NEUTRAL_LOOKUP_NAMES_MAX = 12
NEUTRAL_LOOKUP_TEMPLATE = (
    "Look up each of these names and report where it is defined and what it does: {names}"
)
#: A token that is a name and not prose: a path, a dotted or scoped name, a component id, a
#: hyphenated or underscored name, or a word with an inner capital.
_NAME_SHAPES = re.compile(r"[./@:#_\-]|[a-z0-9][A-Z]")
_NAME_STRIP = " \t\n,;:!?()[]{}<>\"'`."


def neutral_lookup(query: str) -> str | None:
    """`query` reworded as a neutral lookup, in code: the names it holds - paths, dotted or
    scoped names, component ids, hyphenated / underscored / inner-capital words - in their order, once
    each, at most `NEUTRAL_LOOKUP_NAMES_MAX`, and none of the prose around them. `None` when the
    query names nothing: there is then nothing neutral to ask. Never a model call, never raises."""
    names: list[str] = []
    for raw in str(query).split():
        token = raw.strip(_NAME_STRIP)
        if len(token) < 3 or not any(c.isalnum() for c in token):
            continue
        if _NAME_SHAPES.search(token) and token not in names:
            names.append(token)
    if not names:
        return None
    return NEUTRAL_LOOKUP_TEMPLATE.format(names=", ".join(names[:NEUTRAL_LOOKUP_NAMES_MAX]))


#: The frame of a prose question's neutral wording, and the words that are the
#: grammar of a question and not its topic (a topic word has `NEUTRAL_TERM_MIN_CHARS` letters or more).
NEUTRAL_TERMS_TEMPLATE = (
    "Look up each of these terms in the code and report where it is handled and what happens "
    "there: {terms}"
)
NEUTRAL_TERM_MIN_CHARS = 4
_GRAMMAR_WORDS = frozenset(
    [
        "about",
        "above",
        "after",
        "afterwards",
        "again",
        "against",
        "already",
        "also",
        "always",
        "among",
        "another",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "cannot",
        "could",
        "does",
        "doing",
        "done",
        "down",
        "during",
        "each",
        "either",
        "else",
        "ever",
        "every",
        "from",
        "have",
        "having",
        "here",
        "into",
        "itself",
        "just",
        "later",
        "made",
        "make",
        "makes",
        "many",
        "might",
        "more",
        "most",
        "much",
        "must",
        "need",
        "needs",
        "never",
        "once",
        "only",
        "other",
        "others",
        "over",
        "same",
        "said",
        "says",
        "shall",
        "should",
        "since",
        "some",
        "such",
        "tell",
        "tells",
        "than",
        "that",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "told",
        "under",
        "until",
        "upon",
        "very",
        "were",
        "what",
        "when",
        "where",
        "whether",
        "which",
        "while",
        "whom",
        "whose",
        "will",
        "with",
        "within",
        "without",
        "would",
        "your",
        "yours",
    ]
)
_WORD_ONLY = re.compile(r"[A-Za-z]+")


def neutral_wording(query: str) -> str | None:
    """The one reworded question a filtered job is asked: `neutral_lookup(query)`
    when the query names something; else - a question in plain prose - a lookup of its topic words:
    the alphabetic words of `NEUTRAL_TERM_MIN_CHARS` letters or more that are not `_GRAMMAR_WORDS`,
    lower-cased, in their order, once each, at most `NEUTRAL_LOOKUP_NAMES_MAX`, without the sentence
    around them. `None` when nothing is left. Never a model call, never raises."""
    named = neutral_lookup(query)
    if named is not None:
        return named
    terms: list[str] = []
    for word in _WORD_ONLY.findall(str(query)):
        term = word.lower()
        if len(term) < NEUTRAL_TERM_MIN_CHARS or term in _GRAMMAR_WORDS or term in terms:
            continue
        terms.append(term)
    if not terms:
        return None
    return NEUTRAL_TERMS_TEMPLATE.format(terms=", ".join(terms[:NEUTRAL_LOOKUP_NAMES_MAX]))


def jobs_cap_reason(max_jobs: int) -> str:
    """The `why` of a query dropped by the jobs cap, and the head of the refusal naming that rule."""
    return f"research cap of {max_jobs} jobs per run reached"


#: The fewest jobs the repository rule leaves a dispatch.
REPOSITORY_CAP_FLOOR = 4


def repository_cap_reason(cap: int, repositories: int, per_repository: int) -> str:
    """The `why` of a query dropped by the repository rule: the dispatch's cap and how it was set."""
    named = "1 repository" if repositories == 1 else f"{repositories} repositories"
    return (
        f"research cap of {cap} jobs for a dispatch whose questions name {named} reached "
        f"({per_repository} per repository, at least {REPOSITORY_CAP_FLOOR})"
    )


def same_file_reason(job: int, path: str) -> str:
    """The `why` of a query dropped because an earlier query of the dispatch names its file."""
    return f"same file as job {job} ({path}): one researcher per file"


#: A space id in a question: `<repo>@<branch>`. A branch that is a version number is a package.
_REPOSITORY = re.compile(r"(?<![\w@./-])([A-Za-z0-9][\w.-]*)@([A-Za-z0-9][\w./-]*)")
_VERSION = re.compile(r"v?\d+(\.\d+)*")
#: The file a `get_file_components` call in a question targets.
_FILE_COMPONENTS_TARGET = re.compile(
    r"get_file_components\W{1,4}(?:file_path\s*=\s*)?[\"'`]?([^\s\"'`(),=]+)"
)
_FILE_SUFFIX = re.compile(r"\.[A-Za-z][A-Za-z0-9]{0,9}$")
_LINE_SUFFIX = re.compile(r"(:\d+(-\d+)?|#L\d+(-L?\d+)?)$")


def repositories_named(queries: Sequence[str]) -> list[str]:
    """The distinct repositories (`<repo>@<branch>`) the queries name, in their order. Never raises."""
    named: list[str] = []
    for query in queries:
        for repo, branch in _REPOSITORY.findall(str(query)):
            branch = branch.rstrip("./-_")
            if not branch or _VERSION.fullmatch(branch):
                continue
            space = f"{repo}@{branch}"
            if space not in named:
                named.append(space)
    return named


def files_named(query: str) -> list[str]:
    """The source files a query names, in their order, once each: every `get_file_components`
    target, and every path - a token with a `/` whose last segment has a file suffix - without a
    leading `./` or a trailing line number. A repository id is not a file. Never raises."""
    text = str(query)
    found = [_file_key(target) for target in _FILE_COMPONENTS_TARGET.findall(text)]
    for raw in text.split():
        token = _file_key(raw)
        if "/" not in token or _REPOSITORY.fullmatch(token):
            continue
        if _FILE_SUFFIX.search(token.rsplit("/", 1)[-1]):
            found.append(token)
    return list(dict.fromkeys(key for key in found if key))


def _file_key(token: str) -> str:
    key = _LINE_SUFFIX.sub("", token.strip(_NAME_STRIP))
    return key.removeprefix("./")


@dataclass(frozen=True)
class Admission:
    """What `ResearchBudget.admit` allows one call: `admitted` queries start, `dropped` do not; a
    `refusal` (then `admitted == 0`) names the rule that held.

    `kept` holds the positions of the queries that start, in order, and `whys` each dropped
    position with its reason; `split` applies both to the queries."""

    admitted: int
    refusal: str | None
    dropped: int
    kept: tuple[int, ...] = ()
    whys: tuple[tuple[int, str], ...] = ()

    @property
    def reason(self) -> str | None:
        """The rule of a capped call: the cap that dropped a query, else the first reason."""
        if not self.whys:
            return None
        reasons = [why for _, why in self.whys]
        return next((why for why in reasons if why.startswith(CAP_REASON_HEAD)), reasons[0])

    def split(self, queries: Sequence[str]) -> tuple[list[str], list[str], list[str]]:
        """`queries` as the ones that start, the dropped ones and the dropped ones' reasons."""
        return (
            [queries[index] for index in self.kept],
            [queries[index] for index, _ in self.whys],
            [why for _, why in self.whys],
        )


#: How both cap reasons begin (`jobs_cap_reason`, `repository_cap_reason`).
CAP_REASON_HEAD = "research cap of "


class ResearchBudget:
    """One dispatching role's research bound for the run.

    At most `max_jobs` jobs in all and `max_dispatches` dispatches; a dispatch past that count is
    admitted only while jobs are left **and** `remaining_s()` is known and above twice the median
    elapsed time of the earlier dispatches' done jobs (`record_jobs`; no measurement yet reads 0).
    Applied identically by the in-process tool and the host `ResearchBroker`.

    Handed the queries themselves, `admit` also applies two rules to one dispatch: a query naming
    only files an earlier kept query names (`files_named`) is dropped as that job's duplicate, and
    with `jobs_per_repository` above 0 a dispatch whose queries name n repositories
    (`repositories_named`) starts at most `max(REPOSITORY_CAP_FLOOR, n x jobs_per_repository)` jobs;
    one naming none keeps the run's cap.
    """

    def __init__(
        self,
        max_jobs: int,
        max_dispatches: int,
        remaining_s: Callable[[], float | None],
        *,
        jobs_per_repository: int = 0,
    ) -> None:
        self.max_jobs = max(1, int(max_jobs))
        self.max_dispatches = max(1, int(max_dispatches))
        self.remaining_s = remaining_s
        self.jobs_per_repository = max(0, int(jobs_per_repository))
        self.dispatches = 0
        self.jobs_admitted = 0
        self.elapsed: list[float] = []

    def admit(self, queries: int | Sequence[str]) -> Admission:
        """Admit a call: its queries, or - a count - that many queries no rule can tell apart."""
        asked = [""] * max(0, queries) if isinstance(queries, int) else [str(q) for q in queries]
        requested = len(asked)
        left = self.max_jobs - self.jobs_admitted
        if left <= 0:
            return Admission(0, self._refusal(jobs_cap_reason(self.max_jobs)), requested)
        if self.dispatches >= self.max_dispatches:
            held = f"research cap of {self.max_dispatches} dispatch(es) per run reached"
            remaining = self.remaining_s()
            if remaining is None:
                return Admission(
                    0, self._refusal(f"{held} and the remaining budget is unknown"), requested
                )
            median = statistics.median(self.elapsed) if self.elapsed else 0.0
            if remaining <= 2 * median:
                return Admission(
                    0,
                    self._refusal(
                        f"{held} and the remaining budget ({remaining:.0f} s) is not more than "
                        f"twice the median job time ({median:.0f} s)"
                    ),
                    requested,
                )
        cap, cap_reason = left, jobs_cap_reason(self.max_jobs)
        repositories = len(repositories_named(asked)) if self.jobs_per_repository else 0
        if repositories:
            by_repository = max(REPOSITORY_CAP_FLOOR, repositories * self.jobs_per_repository)
            if by_repository < cap:
                cap = by_repository
                cap_reason = repository_cap_reason(cap, repositories, self.jobs_per_repository)
        kept: list[int] = []
        whys: list[tuple[int, str]] = []
        #: Each file a kept query names -> that query's job number.
        job_of_file: dict[str, int] = {}
        for index, query in enumerate(asked):
            files = files_named(query)
            if files and all(path in job_of_file for path in files):
                whys.append((index, same_file_reason(job_of_file[files[0]], files[0])))
            elif len(kept) >= cap:
                whys.append((index, cap_reason))
            else:
                kept.append(index)
                for path in files:
                    job_of_file.setdefault(path, len(kept))
        self.dispatches += 1
        self.jobs_admitted += len(kept)
        return Admission(len(kept), None, len(whys), tuple(kept), tuple(whys))

    def record_jobs(self, elapsed: Sequence[float]) -> None:
        """The done jobs' elapsed seconds of a finished dispatch - the median's sample."""
        self.elapsed.extend(float(value) for value in elapsed)

    def _refusal(self, rule: str) -> str:
        """The refusal a role reads: the rule that held, then jobs used / cap -
        the two numbers the `refused` event carries as `used` and `cap` (`log_refused`)."""
        return (
            f"{rule} ({self.jobs_admitted} of {self.max_jobs} jobs used in {self.dispatches} "
            "dispatch(es)); continue with the digests you have and trace anything else directly"
        )


def remaining_seconds(
    settings: Settings, ledger: RunLedger | None, *, wall: Callable[[], float] = time.time
) -> Callable[[], float | None]:
    """`remaining_s` for a `ResearchBudget`: the ledger's `execution_budget_s` when present, else
    `settings.execution_timeout_seconds`, less the wall time since `ledger["started_at"]` (epoch
    seconds); `None` when the start or the budget is unknown. Never raises."""

    def remaining() -> float | None:
        if ledger is None:
            return None
        try:
            started = ledger.get("started_at")
            budget = ledger.get(EXECUTION_BUDGET_KEY)
            if budget is None:
                budget = settings.execution_timeout_seconds
            if started is None or budget is None:
                return None
            return float(budget) - (wall() - float(started))
        except Exception:  # noqa: BLE001 - an unreadable budget is an unknown one
            return None

    return remaining


def research_budget(settings: Settings, ledger: RunLedger | None) -> ResearchBudget:
    """One role's budget from the settings and the run ledger."""
    return ResearchBudget(
        settings.research_max_jobs,
        settings.research_max_dispatches,
        remaining_seconds(settings, ledger),
        jobs_per_repository=settings.research_jobs_per_repository,
    )


def log_refused(
    ledger: RunLedger | None,
    *,
    role: str,
    dispatch_number: int,
    requested: int,
    admission: Admission,
    budget: ResearchBudget,
) -> None:
    """The `research`/`refused` event of a refused or capped call; nothing for a whole admission.

    `cap` and `used` are the budget's own `max_jobs` and `jobs_admitted` - the
    numbers the refusal text names, from the one object that decides (not the `dispatch` event's
    width, `max_concurrent_researchers`)."""
    if admission.refusal is None and admission.dropped == 0:
        return
    log_audit_event(
        ledger,
        {
            "node": RESEARCH_NODE,
            "phase": PHASE_REFUSED,
            "role": role,
            "dispatch": dispatch_number,
            "requested": requested,
            "admitted": admission.admitted,
            "reason": admission.refusal or admission.reason or jobs_cap_reason(budget.max_jobs),
            "cap": budget.max_jobs,
            "used": budget.jobs_admitted,
        },
    )


def with_dropped(
    record: DispatchRecord,
    queries: Sequence[str],
    max_jobs: int,
    *,
    ledger: RunLedger | None = None,
    reasons: Sequence[str] | None = None,
) -> DispatchRecord:
    """`record` with the queries the jobs cap dropped appended to `jobs` as `not-started`, numbered on
    after the admitted ones, `why` the cap - so the rendered result names every question asked.
    `reasons`, one per query (`Admission.split`), replaces the cap as each one's `why`.

    With a `ledger` each dropped question is also recorded as the unanswered
    question it is: one `research`/`job` event (`not-started`, `of` the questions the call asked) and
    one `ledger[UNANSWERED_KEY]` entry with the cap as its reason. Without one this is pure.
    """
    if not queries:
        return record
    start = len(record.jobs)
    whys = [*(reasons or [])][: len(queries)]
    whys += [jobs_cap_reason(max_jobs)] * (len(queries) - len(whys))
    dropped = [
        JobRecord(
            job=start + index,
            query=str(query),
            status=JOB_NOT_STARTED,
            attempts=0,
            elapsed_s=0.0,
            why=whys[index - 1],
            digest=None,
            usage=None,
            model_calls=None,
            tool_calls=None,
        )
        for index, query in enumerate(queries, start=1)
    ]
    for job in dropped:
        _record_job(ledger, record.dispatch, start + len(dropped), job, record.role)
        _stash_unanswered(ledger, record.dispatch, job, record.role)
    return replace(record, jobs=[*record.jobs, *dropped])


def done_elapsed(record: DispatchRecord) -> list[float]:
    return [job.elapsed_s for job in record.jobs if job.status == JOB_DONE]


def research_prompt(job: int, of: int, query: str, preamble: str = "") -> str:
    """The prompt one researcher is sent: `PROMPT` filled for this job — behind `preamble` (the
    pre-fetched blast-radius pages, `prefetch.prefetch_block`) when the run has one."""
    text = PROMPT.format(job=job, of=of, query=query)
    return f"{preamble.rstrip()}\n\n{text}" if preamble.strip() else text


def with_tool_state(preamble: str, ledger: RunLedger | None) -> str:
    """`preamble` followed by one line per tool under the failure limit that the run has withdrawn
    or seen fail (`tool_breaker.recorded_lines`), read now. `preamble` as it came when nothing is
    recorded. Never raises."""
    try:
        lines = recorded_lines(ledger) if ledger is not None else []
    except Exception:  # noqa: BLE001 - a line never costs a researcher its question
        lines = []
    if not lines:
        return preamble
    return "\n\n".join(part for part in (preamble.rstrip(), "\n".join(lines)) if part)


def stopped_reason(job: int) -> str:
    """The `why` of every `not-started` job: `dispatch stopped after job N failed`."""
    return f"dispatch stopped after job {job} failed"


@dataclass
class _Stop:
    """Whether this dispatch has stopped starting jobs, and after which job. One per dispatch."""

    stopped: bool = False
    after: int | None = None

    def set(self, job: int) -> None:
        if not self.stopped:
            self.stopped = True
            self.after = job


# --- the engine ----------------------------------------------------------------------------------


#: The `dispatch` event's key for the overlap of its questions with the earlier role's page.
EARLIER_PAGE_KEY = "earlier_page"
#: The role whose research page a later role's dispatch is measured against, and the page.
EARLIER_PAGE_ROLE = "business"
EARLIER_PAGE = "research/business.md"
#: A file as a question names it: a path or a bare name ending in a letter-led extension.
_NAMED_FILE = re.compile(r"(?<![\w./-])((?:[\w.-]+/)*[\w-]+\.[A-Za-z][A-Za-z0-9]{0,5})(?![\w/-])")


def named_files(question: str) -> list[str]:
    """The files `question` names, each once, in order: a path, or a bare name with an
    extension, that holds an upper-case letter or a `/` - so `e.g.` and a version are not one."""
    found = [
        name
        for name in _NAMED_FILE.findall(str(question))
        if "/" in name or any(ch.isupper() for ch in name)
    ]
    return list(dict.fromkeys(found))


def page_overlap(questions: Sequence[str], page: str) -> dict[str, Any]:
    """How much of what `questions` ask about `page` already names: the questions, those that
    name a file, the files named, the files the page names (by path, or by file name as a
    whole word), the questions whose every named file is on the page, and `[files, on page]`
    per question."""
    rows: list[list[int]] = []
    for question in questions:
        files = named_files(question)
        on_page = sum(
            1
            for name in files
            if name in page
            or re.search(rf"(?<![\w.-]){re.escape(name.rsplit('/', 1)[-1])}(?![\w-])", page)
        )
        rows.append([len(files), on_page])
    return {
        "questions": len(rows),
        "naming_files": sum(1 for files, _ in rows if files),
        "files": sum(files for files, _ in rows),
        "on_page": sum(on_page for _, on_page in rows),
        "all_on_page": sum(1 for files, on_page in rows if files and files == on_page),
        "per_question": rows,
    }


def earlier_page_overlap(questions: Sequence[str], ledger: Any, role: str) -> dict[str, Any] | None:
    """`page_overlap` of `questions` with the earlier role's research page under the run's
    shared directory; `None` for that role's own dispatch, a run without the page or a ledger
    without a shared directory. Never raises."""
    try:
        if str(role).split("[", 1)[0] == EARLIER_PAGE_ROLE or ledger is None:
            return None
        shared = ledger.get("shared")
        if not shared:
            return None
        page = Path(str(shared)) / EARLIER_PAGE
        if not page.is_file():
            return None
        return page_overlap(questions, page.read_text(encoding="utf-8", errors="replace"))
    except Exception:  # noqa: BLE001 - a measurement never costs a dispatch
        return None


async def dispatch(
    queries: Sequence[str],
    build_researcher: BuildResearcher,
    *,
    semaphore: Gate,
    retries: int,
    timeout: float,
    ledger: RunLedger | None,
    dispatch_number: int,
    cap: int | None = None,
    now: Callable[[], float] = time.monotonic,
    role: str = RESEARCH_FAMILY,
    job_offset: int = 0,
    preamble: str = "",
    jobs_cap: int | None = None,
) -> DispatchRecord:
    """Run every query as a job and return the record. Never raises over a job; see the module docstring.

    `job_offset` numbers the *researchers* by the run: the researcher of per-call job
    `j` is built as `build_researcher(job_offset + j, attempt)` and labelled `research-<job_offset + j>.<attempt>`,
    while the prompt ("question j of N"), `JobRecord.job`, the rendered result, the overlap and the
    `dispatch`/`attempt`/`job` events keep `j` - the number the dispatching role reads against its query
    order. The host tool passes the jobs it has numbered so far; the contained broker passes a range it
    reserved on the dispatcher, so a second call re-uses no label, container name or agent directory.

    `retries` is how many *more* attempts a failed job gets (`Settings.research_retries`); `timeout` is
    the wall clock of one attempt in seconds (`Settings.research_timeout`); `cap` is this dispatch's width
    (the tool passes `Settings.max_concurrent_researchers`, the figure the record and the `dispatch` event
    carry; the host broker passes `Settings.researcher_concurrency` - an `Unbounded` gate with
    `cap=None` still records `UNBOUNDED`, see
    `_width`). `now` is injectable so a test can pin the clock; the default is the monotonic one.
    `jobs_cap` is the role's jobs budget for the run (`ResearchBudget.max_jobs`),
    written on the `dispatch` event beside the width so the two caps are not read as one; absent when
    the caller has no budget. The `dispatch` event of a role that follows another role's research
    page carries `earlier_page` (`earlier_page_overlap`): a count, never a reason to skip a job.
    """
    questions = [str(query) for query in queries]
    of = len(questions)
    total = 1 + max(0, retries)
    width = _width(cap, semaphore)
    # The loop's own bound: the cap, or - unbounded - every job of this dispatch at once.
    limit = width if isinstance(width, int) else of
    began = now()
    on_earlier_page = earlier_page_overlap(questions, ledger, role)
    log_audit_event(
        ledger,
        {
            "node": RESEARCH_NODE,
            "phase": PHASE_DISPATCH,
            "role": role,
            "dispatch": dispatch_number,
            "jobs": of,
            "cap": width,
            **({"jobs_cap": int(jobs_cap)} if jobs_cap is not None else {}),
            "retries": max(0, retries),
            "timeout_s": _whole_seconds(timeout),
            "queries": [truncate(query) for query in questions[:DISPATCH_EVENT_QUERIES]],
            **({EARLIER_PAGE_KEY: on_earlier_page} if on_earlier_page is not None else {}),
        },
    )
    stop = _Stop()
    pending = list(range(1, of + 1))
    running: dict[asyncio.Future[JobRecord], int] = {}
    records: dict[int, JobRecord] = {}
    try:
        while True:
            while pending and not stop.stopped and len(running) < limit:
                job = pending.pop(0)
                task = asyncio.ensure_future(
                    _job(
                        job,
                        of,
                        questions[job - 1],
                        build_researcher,
                        stop=stop,
                        semaphore=semaphore,
                        total=total,
                        timeout=timeout,
                        ledger=ledger,
                        dispatch_number=dispatch_number,
                        now=now,
                        role=role,
                        job_offset=job_offset,
                        preamble=preamble,
                    )
                )
                running[task] = job
            if not running:
                break
            done, _ = await asyncio.wait(list(running), return_when=asyncio.FIRST_COMPLETED)
            for finished in [task for task in running if task in done]:
                job = running.pop(finished)
                record = _outcome_of(job, questions[job - 1], finished)
                records[job] = record
                _record_job(ledger, dispatch_number, of, record, role, job_offset)
                # Every job that ends without a digest is unanswered - the failed
                # one and a job the stop kept from starting once it held a slot.
                if record.status != JOB_DONE:
                    _stash_unanswered(ledger, dispatch_number, record, role)
                if record.status == JOB_FAILED:
                    stop.set(job)
    except BaseException:
        for live in running:
            live.cancel()
        # The cancellation still propagates, and no record is stored - but the
        # trace is closed first, so a dispatch cut mid-flight reads as one and not as an open one.
        _close_cancelled(
            ledger,
            dispatch_number,
            questions,
            records,
            finished={job: task for task, job in running.items() if task.done()},
            pending=pending,
            stop=stop,
            elapsed_s=round(now() - began, 3),
            role=role,
            job_offset=job_offset,
        )
        raise
    for job in pending:
        record = _not_started(job, questions[job - 1], stop)
        records[job] = record
        _record_job(ledger, dispatch_number, of, record, role, job_offset)
        # A question the stop left not-started was never asked - unanswered, with the stop's reason.
        _stash_unanswered(ledger, dispatch_number, record, role)
    jobs = [records[job] for job in range(1, of + 1)]
    record_of_dispatch = DispatchRecord(
        dispatch=dispatch_number,
        cap=width,
        retries=max(0, retries),
        timeout_s=_whole_seconds(timeout),
        jobs=jobs,
        overlap=overlap([(job.job, job.digest) for job in jobs if job.digest is not None]),
        stopped=stop.stopped,
        stopped_after=stop.after,
        elapsed_s=round(now() - began, 3),
        role=role,
    )
    counts = record_of_dispatch.counts()
    log_audit_event(
        ledger,
        {
            "node": RESEARCH_NODE,
            "phase": PHASE_DONE,
            "role": role,
            "dispatch": dispatch_number,
            "jobs": of,
            "done": counts["done"],
            "failed": counts["failed"],
            "not_started": counts["not_started"],
            "stopped": stop.stopped,
            "stopped_after": stop.after,
            "overlap": record_of_dispatch.overlap.counts(),
            "elapsed_s": record_of_dispatch.elapsed_s,
        },
    )
    _stash(ledger, record_of_dispatch)
    return record_of_dispatch


#: The `why` of a job a cancelled dispatch left without a digest - one that was
#: in flight (`failed`: asked, its spend unaccounted) and one not yet released (`not-started`).
CANCELLED_RUNNING = "dispatch cancelled while the job was running"
CANCELLED_PENDING = "dispatch cancelled before the job started"


def _close_cancelled(
    ledger: RunLedger | None,
    dispatch_number: int,
    questions: Sequence[str],
    records: dict[int, JobRecord],
    *,
    finished: dict[int, asyncio.Future[JobRecord]],
    pending: Sequence[int],
    stop: _Stop,
    elapsed_s: float,
    role: str,
    job_offset: int,
) -> None:
    """Close the trace of a dispatch a `BaseException` cut: one `job` event and one
    unanswered entry per job without an outcome - a job released and not harvested as `failed`, a
    `pending` one as `not-started`, the cancellation as `why` - then a `done` event with
    `cancelled: true` and the counts over every job. A job in `finished` (its task ended with a
    record in the tick the cancellation arrived) keeps the outcome it has. No `DispatchRecord` is
    stored: the dispatch did not complete, and `research.records_from_trace` rebuilds what the
    events hold. Never raises - the caller re-raises the cancellation whatever happens here."""
    try:
        of = len(questions)
        for job, task in sorted(finished.items()):
            if task.cancelled() or task.exception() is not None:
                continue
            ended = task.result()
            if not isinstance(ended, JobRecord):
                continue
            records[job] = ended
            _record_job(ledger, dispatch_number, of, ended, role, job_offset)
            if ended.status != JOB_DONE:
                _stash_unanswered(ledger, dispatch_number, ended, role)
        cut = [
            (job, JOB_FAILED, CANCELLED_RUNNING)
            for job in range(1, of + 1)
            if job not in records and job not in pending
        ]
        cut += [(job, JOB_NOT_STARTED, CANCELLED_PENDING) for job in pending]
        for job, status, why in sorted(cut):
            record = replace(
                _failed_outside_an_attempt(job, questions[job - 1], why), status=status
            )
            records[job] = record
            _record_job(ledger, dispatch_number, of, record, role, job_offset)
            _stash_unanswered(ledger, dispatch_number, record, role)
        statuses = [record.status for record in records.values()]
        log_audit_event(
            ledger,
            {
                "node": RESEARCH_NODE,
                "phase": PHASE_DONE,
                "role": role,
                "dispatch": dispatch_number,
                "jobs": of,
                "done": statuses.count(JOB_DONE),
                "failed": statuses.count(JOB_FAILED),
                "not_started": statuses.count(JOB_NOT_STARTED),
                "stopped": stop.stopped,
                "stopped_after": stop.after,
                "cancelled": True,
                "elapsed_s": elapsed_s,
            },
        )
    except Exception:  # noqa: BLE001 - a lost closing event must not replace the cancellation
        return


async def _job(
    job: int,
    of: int,
    query: str,
    build_researcher: BuildResearcher,
    *,
    stop: _Stop,
    semaphore: Gate,
    total: int,
    timeout: float,
    ledger: RunLedger | None,
    dispatch_number: int,
    now: Callable[[], float],
    role: str = RESEARCH_FAMILY,
    job_offset: int = 0,
    preamble: str = "",
) -> JobRecord:
    """One job, up to `total` fresh researchers, one digest or one reason. Catches `Exception`, never more.

    A job is *started* when its first researcher is built. A job the loop released that finds the dispatch
    stopped once it holds a slot - possible only when another dispatch of the same Architect held the
    semaphore meanwhile - is `not-started`, so the stop rule stays true across calls. A job already started
    completes every attempt it has left, as a fan-out child does.
    """
    usage: dict[str, int] | None = None
    labels: list[str] = []
    elapsed = 0.0
    why = NO_DIGEST
    # After the ordinary attempts end with the provider's content filter the job
    # gets ONE further attempt, its query reworded in code as a neutral lookup (`neutral_wording`).
    asked, reworded, attempt = query, False, 0
    while True:
        attempt += 1
        async with semaphore:
            if attempt == 1 and stop.stopped:
                return _not_started(job, query, stop)
            # The researcher's number is the run's (`job_offset + job`); `job` stays the
            # question's position in this call everywhere the dispatching role reads it.
            labels.append(research_label(job_offset + job, attempt, family=role))
            agent: Any = None
            began = now()
            try:
                agent = build_researcher(job_offset + job, attempt)
                # Read when the attempt starts: a sibling's failure since the dispatch began counts.
                briefed = with_tool_state(preamble, ledger)
                result = await asyncio.wait_for(
                    agent.invoke_async(
                        research_prompt(job, of, asked, briefed), invocation_state={}
                    ),
                    timeout,
                )
                usage = _add_usage(usage, _researcher_usage(agent))
                digest = getattr(result, "structured_output", None)
                if isinstance(digest, ResearchDigest):
                    elapsed += now() - began
                    calls, tools = _activity_counts(ledger, labels)
                    # The one measurement of the notes budget, taken where the digest lands:
                    # reported, never enforced.
                    chars, tokens_est, over = notes_measure(digest.notes)
                    return JobRecord(
                        job=job,
                        query=query,
                        status=JOB_DONE,
                        attempts=attempt,
                        elapsed_s=round(elapsed, 3),
                        why=None,
                        digest=digest,
                        usage=usage,
                        model_calls=calls,
                        tool_calls=tools,
                        notes_chars=chars,
                        notes_tokens_est=tokens_est,
                        notes_over_budget=over,
                        container=container_of(agent),
                        reworded=reworded,
                    )
                why = NO_DIGEST
            except TimeoutError:
                usage = _add_usage(usage, _researcher_usage(agent))
                why = f"timed out after {timeout:g} s"
            except Exception as exc:  # noqa: BLE001 - see the docstring; never BaseException
                usage = _add_usage(usage, _researcher_usage(agent))
                why = _why(exc)
            took = now() - began
            elapsed += took
        log_audit_event(
            ledger,
            {
                "node": RESEARCH_NODE,
                "phase": PHASE_ATTEMPT,
                "role": role,
                "dispatch": dispatch_number,
                "job": job,
                "of": of,
                "attempt": attempt,
                "of_attempts": max(total, attempt),
                # Only on the one attempt that asked the reworded query.
                **({"reworded": True} if reworded else {}),
                # The run-unique label this attempt recorded under - the key that
                # joins the event to `usage_by_role`, `containers.jsonl` and the agent directory.
                "label": labels[-1],
                "error": why,
                "elapsed_s": round(took, 3),
                # The container this attempt ran in, `None` in process.
                "container": container_of(agent),
            },
        )
        if attempt < total:
            continue
        # A question that names nothing is reworded too, as a lookup of its topic words.
        neutral = None if reworded or CONTENT_FILTERED not in why else neutral_wording(query)
        if neutral is None:
            break
        asked, reworded = neutral, True
    calls, tools = _activity_counts(ledger, labels)
    return JobRecord(
        job=job,
        query=query,
        status=JOB_FAILED,
        attempts=attempt,
        reworded=reworded,
        elapsed_s=round(elapsed, 3),
        why=why,
        digest=None,
        usage=usage,
        model_calls=calls,
        tool_calls=tools,
        container=container_of(agent),
    )


def _not_started(job: int, query: str, stop: _Stop) -> JobRecord:
    """The record of a job the stop kept from starting: no attempt, no digest, no spend."""
    after = job if stop.after is None else stop.after
    return JobRecord(
        job=job,
        query=query,
        status=JOB_NOT_STARTED,
        attempts=0,
        elapsed_s=0.0,
        why=stopped_reason(after),
        digest=None,
        usage=None,
        model_calls=None,
        tool_calls=None,
    )


def _outcome_of(job: int, query: str, task: asyncio.Future[Any]) -> JobRecord:
    """A finished job task as a record. `Exception` becomes a failed job; anything else propagates.

    `_job` catches `Exception` itself - precisely so a failed attempt's tokens are still harvested - so
    the arm below is the belt to those braces, and a record it makes has `attempts=0`: no attempt
    completed its accounting. A `CancelledError`, a `KeyboardInterrupt` or a `SystemExit` is **not**
    absorbed: `task.result()` re-raises it and the loop re-raises it in turn.
    """
    try:
        result = task.result()
    except Exception as exc:  # noqa: BLE001 - see the docstring; never BaseException
        return _failed_outside_an_attempt(job, query, _why(exc))
    if isinstance(result, JobRecord):
        return result
    return _failed_outside_an_attempt(job, query, f"unexpected result {type(result).__name__}")


def _failed_outside_an_attempt(job: int, query: str, why: str) -> JobRecord:
    return JobRecord(
        job=job,
        query=query,
        status=JOB_FAILED,
        attempts=0,
        elapsed_s=0.0,
        why=why,
        digest=None,
        usage=None,
        model_calls=None,
        tool_calls=None,
    )


def _record_job(
    ledger: RunLedger | None,
    dispatch_number: int,
    of: int,
    record: JobRecord,
    role: str,
    job_offset: int = 0,
) -> None:
    """The one `research/job` event a job gets: its terminal outcome, what it cost and
    the notes measure the record carries (`notes_chars`, `notes_tokens_est`, `notes_over_budget`;
    0 / 0 / False without a digest).
    """
    usage = record.usage or {}
    event: dict[str, Any] = {
        "node": RESEARCH_NODE,
        "phase": PHASE_JOB,
        "role": role,
        "dispatch": dispatch_number,
        "job": record.job,
        "of": of,
        # The run-unique label of the job's last attempt (`None` when no attempt ran).
        "label": (
            research_label(job_offset + record.job, record.attempts, family=role)
            if record.attempts
            else None
        ),
        "status": record.status,
        "attempts": record.attempts,
        "elapsed_s": record.elapsed_s,
        "query": truncate(record.query),
        "why": None if record.why is None else truncate(record.why),
        # The last attempt asked the query reworded as a neutral lookup.
        "reworded": record.reworded,
        # The summed prompt tokens of every call the job's attempts made - `activity.context_tokens`'s
        # arithmetic over a cumulative mapping - and its output tokens; `None` when nothing was read.
        "context_tokens": context_tokens(usage) if record.usage else None,
        "output_tokens": usage.get("outputTokens") if record.usage else None,
        "model_calls": record.model_calls,
        "tool_calls": record.tool_calls,
        "notes_chars": record.notes_chars,
        "notes_tokens_est": record.notes_tokens_est,
        "notes_over_budget": record.notes_over_budget,
        # The last attempt's container, `None` in process.
        "container": record.container,
    }
    # A job that ended without a digest keeps its whole question when the bound
    # above cut it, so an unanswered question read back from the trace is the one asked. As
    # much of it as the line's byte budget holds, and `query_whole_cut` when that is not all of it.
    if record.status != JOB_DONE and truncate(record.query) != record.query:
        event.update(_whole_query(event, record.query))
    log_audit_event(ledger, event)


#: What `_whole_query` leaves free under `MAX_EVENT_BYTES` - the truncation marker
#: (its ellipsis is six bytes on the line), the `query_whole_cut` key, and the JSON around both.
QUERY_WHOLE_SLACK_BYTES = 128


def _whole_query(event: dict[str, Any], query: str) -> dict[str, Any]:
    """The keys that carry `query` whole on a `job` event, bounded so the
    serialised line stays within `activity.MAX_EVENT_BYTES`: `query_whole` alone when the question
    fits; else its longest head that fits, ending in `truncate`'s marker, with
    `query_whole_cut: True`. Measured on the line as `json.dumps` writes it - a non-ASCII character
    is six bytes there. No second copy when the room left holds no more than `query` already does.
    Never raises: an event that cannot be measured gets the bounded `query` it already has."""
    try:
        room = MAX_EVENT_BYTES - len(json.dumps({**event, "query_whole": ""}).encode())
        if len(json.dumps(query)) - 2 <= room:
            return {"query_whole": query}
        room -= QUERY_WHOLE_SLACK_BYTES
        low, high = 0, len(query)
        while low < high:  # the longest head whose escaped form fits in `room`
            middle = (low + high + 1) // 2
            if len(json.dumps(query[:middle])) - 2 <= room:
                low = middle
            else:
                high = middle - 1
        if low <= len(truncate(query)):
            return {"query_whole_cut": True}
        return {"query_whole": truncate(query, low), "query_whole_cut": True}
    except Exception:  # noqa: BLE001 - a lost second copy must not cost the job its event
        return {}


def _stash(ledger: RunLedger | None, record: DispatchRecord) -> None:
    """Append the record's dict to `ledger["research"]`, a list. Never raises; no ledger, no stash."""
    if ledger is None:
        return
    try:
        existing = ledger.get(RESEARCH_KEY)
        if not isinstance(existing, list):
            existing = []
            ledger[RESEARCH_KEY] = existing
        existing.append(record.as_dict())
    except Exception:  # noqa: BLE001 - a lost record must not cost the Architect its result
        return


def _stash_unanswered(
    ledger: RunLedger | None, dispatch_number: int, record: JobRecord, role: str
) -> None:
    """Append the question of a job that ended without a digest to `ledger[UNANSWERED_KEY]`
    (a not-started job too, with the stop's reason): the role, the
    dispatch and job numbers, the query as the role wrote it and the last attempt's reason. The
    design gate turns the list into a finding and `status.md` into a line. Never raises."""
    if ledger is None:
        return
    try:
        existing = ledger.get(UNANSWERED_KEY)
        if not isinstance(existing, list):
            existing = []
            ledger[UNANSWERED_KEY] = existing
        existing.append(
            {
                "role": role,
                "dispatch": dispatch_number,
                "job": record.job,
                "query": record.query,
                "why": record.why or NO_DIGEST,
            }
        )
    except Exception:  # noqa: BLE001 - a lost record must not cost the dispatching role its result
        return


def _width(cap: int | None, semaphore: Gate) -> int | str:
    """This dispatch's width as the record carries it: `cap` when given (at least 1); else a semaphore's
    free slots at entry (at least 1); else - a gate that is no semaphore, `dispatcher.Unbounded` -
    `UNBOUNDED`, the word and never a number, so a report reads the width applied.
    """
    applied: int | None
    if cap is not None:
        applied = max(1, int(cap))
    elif isinstance(semaphore, asyncio.Semaphore):
        free = getattr(semaphore, "_value", None)
        applied = max(1, free) if isinstance(free, int) and not isinstance(free, bool) else 1
    else:
        applied = None
    return width_label(applied)


def _whole_seconds(timeout: float) -> int:
    """The record's `timeout_s`: an integer count of seconds, rounded up so it never claims a bound
    tighter than the one applied (a fractional timeout is a test's; `Settings.research_timeout` is
    an `int`)."""
    return max(0, math.ceil(timeout))


def _activity_counts(
    ledger: RunLedger | None, labels: Sequence[str]
) -> tuple[int | None, int | None]:
    """`model_calls` and `tool_calls` summed over the attempt labels, from the ledger's activity
    counters. `None` for a counter no label recorded. Never raises."""
    calls: int | None = None
    tools: int | None = None
    try:
        by_role = ledger.get(ACTIVITY_KEY) if isinstance(ledger, dict) else None
        if not isinstance(by_role, dict):
            return None, None
        for label in labels:
            counters = by_role.get(label)
            if not isinstance(counters, dict):
                continue
            calls = _add_count(calls, counters.get(MODEL_CALLS))
            tools = _add_count(tools, counters.get(TOOL_CALLS))
    except Exception:  # noqa: BLE001 - a missing counter must not cost the job its record
        return None, None
    return calls, tools


def _add_count(total: int | None, more: Any) -> int | None:
    if not isinstance(more, int) or isinstance(more, bool):
        return total
    return more if total is None else total + more


def _researcher_usage(agent: Any) -> dict[str, int] | None:
    """What one researcher spent, off its own `event_loop_metrics`. Cannot raise.

    Read off the *agent* rather than the result because an attempt that failed has no result and its
    tokens were still spent (`nodes/dev_pool._child_usage`, copied).
    """
    try:
        return usage_counts(
            getattr(getattr(agent, "event_loop_metrics", None), "accumulated_usage", None)
        )
    except Exception:  # noqa: BLE001 - a missing token count must not cost the job its record
        return None


def _add_usage(total: dict[str, int] | None, more: dict[str, int] | None) -> dict[str, int] | None:
    """Two usage dicts summed key by key; `None` when neither knows anything (over attempts)."""
    if more is None:
        return total
    if total is None:
        return dict(more)
    merged = dict(total)
    for key, value in more.items():
        merged[key] = merged.get(key, 0) + value
    return merged


def _why(exc: BaseException) -> str:
    """`Type: message`, on one line, bounded - and it cannot raise (`nodes/dev_pool._why`, copied)."""
    try:
        return truncate(" ".join(f"{type(exc).__name__}: {exc}".split()))
    except Exception:  # noqa: BLE001 - a lost description must not become a lost record
        try:
            return type(exc).__name__
        except Exception:  # noqa: BLE001
            return "unknown exception"


# --- the tool ------------------------------------------------------------------------------------


def container_of(agent: Any) -> str | None:
    """The container a `dispatcher.ContainedAgent`'s last launch ran in; `None` for an in-process
    researcher, which has no `last_outcome`. Cannot raise."""
    outcome = getattr(agent, "last_outcome", None)
    name = getattr(outcome, "name", None)
    return name if isinstance(name, str) and name else None


def broker_request_path(directory: Path, number: int) -> Path:
    return directory / BROKER_REQUEST_TEMPLATE.format(n=number)


def broker_digest_path(directory: Path, number: int) -> Path:
    return directory / BROKER_DIGEST_TEMPLATE.format(n=number)


def _listed(directory: Path, name: str) -> bool:
    """Whether `directory`'s listing holds `name`; an unreadable directory holds nothing."""
    try:
        return name in os.listdir(directory)
    except OSError:
        return False


async def broker_request(
    directory: Path,
    number: int,
    queries: Sequence[str],
    *,
    timeout_s: float,
    poll_s: float = BROKER_POLL_S,
    now: Callable[[], float] = time.monotonic,
) -> str:
    """Inside a contained role: ask the host to
    dispatch, by file. Writes `request-<n>.json` (`{"queries": [...], "dispatch": n}`) beside then
    renamed, waits for `digest-<n>.txt` - the host `dispatcher.ResearchBroker` runs the real
    `dispatch()` over contained researchers and writes `render_result(record)` there - and returns its
    text verbatim, so the tool's result is byte for byte what the in-process tool returns. Past
    `timeout_s` the result is a tool error string in `_problem_with`'s shape, never an exception: the
    dispatching role reads it and goes on, as it does for a failed job."""
    directory.mkdir(parents=True, exist_ok=True)
    request = broker_request_path(directory, number)
    tmp = request.with_suffix(".tmp")
    tmp.write_text(json.dumps({"queries": list(queries), "dispatch": number}), encoding="utf-8")
    tmp.replace(request)
    digest = broker_digest_path(directory, number)
    began = now()
    while True:
        # The name is looked for in a listing of the directory, not asked
        # for by itself. On a network file system (a hosted session's agent directory) a name
        # looked up before the host wrote it is answered "absent" from the client's cache until
        # the directory's cached attributes expire, and a listing re-reads the directory.
        if _listed(directory, digest.name):
            try:
                return digest.read_text(encoding="utf-8")
            except OSError:
                pass
        if now() - began >= timeout_s:
            return (
                f"error: the research broker did not answer request {number} within "
                f"{timeout_s:g} s; the run's dispatcher may have stopped - continue without it"
            )
        await asyncio.sleep(poll_s)


#: The model-facing description of `dispatch_research` (names the jobs cap).
DISPATCH_RESEARCH_DOC = """Run independent research questions in parallel, each by its own researcher against
    Lorekeeper, and get back one digest per question.

    Use it in the blast-radius step when you have two or more components, routes or services to
    trace: put every question that does not depend on another's answer in ONE call. A question that
    needs another's answer goes in a later call, after you have read the first digests. Each question
    should name the component, route or service and what to establish about it (what reaches it
    upstream, through which edges, what a change would break). Ask at most {max_jobs} questions in all, in one call:
    questions past that cap are not started, and a further call is refused unless time is left.
    {rules}

    What comes back is JSON: `jobs` (one per question, in order: `status` done | failed |
    not-started, the `digest` with the component ids, services, files, dependents and shared
    resources the researcher reached, or `why` it failed), `overlap` (every component, service, file
    and shared resource two or more digests name, with the job numbers), `stopped` (true when a
    question failed its last attempt and the remaining ones were not started) and `instructions`.
    A resource in `overlap` is reached by two of your changes: carry its repair in one story or order
    the two with depends_on, and record it once in blast_radius.impacts. A failed or not-started
    question is yours to trace directly or to leave out of `changed`.

    Args:
        queries: The independent research questions, one string each, non-empty; at most
            {max_jobs} questions in all, in one call - each one runs a researcher of its own, and
            questions past that cap are not started.
    """


#: What the description says of the two rules of one call (`ResearchBudget.admit`).
SAME_FILE_RULE = (
    "Ask about one file in one question: a later question naming the same file is not started."
)
REPOSITORY_RULE = (
    "A call whose questions name repositories (`<repo>@<branch>`) starts at most {per} "
    "question(s) per repository named, and never fewer than {floor}: put first the questions "
    "you need most."
)


def dispatch_rules(jobs_per_repository: int) -> str:
    """The sentences of `DISPATCH_RESEARCH_DOC` on the rules of one call."""
    if jobs_per_repository <= 0:
        return SAME_FILE_RULE
    rule = REPOSITORY_RULE.format(per=jobs_per_repository, floor=REPOSITORY_CAP_FLOOR)
    return f"{SAME_FILE_RULE} {rule}"


def build_dispatch_research(
    build_researcher: BuildResearcher,
    settings: Settings,
    ledger: RunLedger | None,
    *,
    role: str = RESEARCH_FAMILY,
    broker_dir: Path | None = None,
) -> AgentTool:
    """The `dispatch_research` tool for one Architect: one semaphore and one dispatch counter per closure.

    The semaphore is created here, once, so every call of the run shares it; the counter numbers the
    dispatches the trace and the ledger record. The docstring of the inner function is the model-facing
    description Strands advertises. Bad input is refused as a text starting with `error:` without a
    dispatch, so a malformed call costs the Architect a sentence and no researcher.
    """
    width = max(1, settings.max_concurrent_researchers)
    retries = max(0, settings.research_retries)
    timeout = max(1, settings.research_timeout)
    semaphore = asyncio.Semaphore(width)
    numbers = itertools.count(1)
    # The research jobs this role has numbered so far, so every call's researchers
    # continue the run's numbering (labels unique across calls); advanced before the first await, so
    # two calls gathered in one turn get disjoint ranges. A refused call advances nothing.
    jobs_numbered = 0

    budget = research_budget(settings, ledger)
    description = DISPATCH_RESEARCH_DOC.format(
        max_jobs=budget.max_jobs, rules=dispatch_rules(budget.jobs_per_repository)
    )

    if broker_dir is not None:
        # Inside a contained role: no researcher starts here - the request goes to the host
        # by file and the answer is the host's rendered result, the host's budget applied.
        # The bound is what the host could take at most: every job, every attempt, its timeout, plus
        # a minute for the launches.
        directory = broker_dir

        async def dispatch_research_brokered(queries: list[str]) -> str:
            problem = _problem_with(queries)
            if problem is not None:
                return f"error: {problem}"
            # One more attempt per job - the reworded one a filtered job may get.
            bound = timeout * (2 + retries) * max(1, len(queries)) + BROKER_SLACK_S
            return await broker_request(directory, next(numbers), queries, timeout_s=bound)

        dispatch_research_brokered.__doc__ = description
        return tool(name=RESEARCH_TOOL)(dispatch_research_brokered)

    async def dispatch_research(queries: list[str]) -> str:
        problem = _problem_with(queries)
        if problem is not None:
            return f"error: {problem}"
        nonlocal jobs_numbered
        requested = len(queries)
        admission = budget.admit(queries)
        if admission.refusal is not None:
            #: Refused before a number is taken - the event names the next one.
            log_refused(
                ledger,
                role=role,
                dispatch_number=budget.dispatches + 1,
                requested=requested,
                admission=admission,
                budget=budget,
            )
            return f"error: {admission.refusal}"
        admitted, dropped, reasons = admission.split(queries)
        number = next(numbers)
        log_refused(
            ledger,
            role=role,
            dispatch_number=number,
            requested=requested,
            admission=admission,
            budget=budget,
        )
        offset = jobs_numbered
        jobs_numbered += len(admitted)
        record = await dispatch(
            admitted,
            build_researcher,
            semaphore=semaphore,
            retries=retries,
            timeout=timeout,
            ledger=ledger,
            dispatch_number=number,
            cap=width,
            jobs_cap=budget.max_jobs,
            role=role,
            job_offset=offset,
            # The pre-fetched pages: read at call time, so a dispatch after the
            # requirements gate sees what it fetched; an unled or earlier run passes nothing.
            # And the run's spaces, which the researcher's `search_code` defaults to.
            preamble=(
                research_preamble(prefetch_block(ledger.get(PREFETCH_KEY)), ledger)
                if ledger is not None
                else ""
            ),
        )
        budget.record_jobs(done_elapsed(record))
        return render_result(
            with_dropped(record, dropped, budget.max_jobs, ledger=ledger, reasons=reasons)
        )

    dispatch_research.__doc__ = description
    return tool(name=RESEARCH_TOOL)(dispatch_research)


def _problem_with(queries: Any) -> str | None:
    """Why `queries` cannot be dispatched, or `None` when it can: a non-empty list of non-empty strings."""
    if not isinstance(queries, list | tuple):
        return "queries must be a list of research questions"
    if not queries:
        return "queries is empty; pass at least one research question"
    for index, query in enumerate(queries, start=1):
        if not isinstance(query, str):
            return f"query {index} of {len(queries)} is not a string"
        if not query.strip():
            return f"query {index} of {len(queries)} is empty; every query must be a question"
    return None
