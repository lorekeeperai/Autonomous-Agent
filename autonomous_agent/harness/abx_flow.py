"""The benchmark's flow document, one per run: `ABX_BENCHMARK_FLOW.md` (`LEGACY_FLOW_NAME`,
`ABX_SMOKETEST_FLOW.md`, is the name a recorded run directory may hold instead).

A timeline, not a measurement report: what each arm did, in order, with the actual start, end and
duration of every step the record can bound, produced from the run directory alone. One section per
arm that ran, in `a`, `b`, `x` order, then **the flow charts last**, one mermaid `flowchart TD` per arm.

**Two halves, `abx_sections`' discipline.** `collect` does every filesystem read - run-meta,
orchestration, the journal, arm X's `aa-runs/` directory (artifact mtimes, `trace.jsonl`, the design
backlog and its story logs, the artifact JSON, the patch), an agent arm's stream `result` event,
tools record and patch - and **never raises**: what it cannot read is an absent field. `render` is a
pure function of the inventory (no I/O, no clock), so a re-render is byte-identical and every figure
in the document is one the record holds.

**Where the durations come from, and where they do not.** `trace.jsonl` has no clock, so no per-call
duration is ever claimed. Arm X's stage boundaries are the mtimes of the artifacts each gate writes
(second resolution); a story's duration is the `started`/`done` minutes the dispatcher wrote into the
backlog; a research job's is the `elapsed_s` the dispatcher measured; an agent arm's session is the
harness's own span and the stream's `result.duration_ms`, so per-tool timing is not claimed for it
either. The document says all of this in its *How to read* section rather than inventing a figure.

**Every `done`, every tick and every digest is a self-report.** The failures list is computed from
the record - refused tool results, retried attempts, stopped dispatches, halts, denied calls, hook
injections - and closes by saying what it cannot show, which is that any of the work happened.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from autonomous_agent.config import INTEGRATION_LABEL, role_family
from autonomous_agent.grounding.blast_radius import (
    BLAST_RADIUS_NODE,
    BLAST_RADIUS_RECORD_PHASE,
    blast_radius_counts,
)
from autonomous_agent.harness.abx_harness import Trial, load_journal
from autonomous_agent.harness.durations import wall_clock_text

#: The document's file name; `LEGACY_FLOW_NAME` is the name a recorded run may hold instead, read
#: when this one is absent. A re-render writes `FLOW_NAME` beside whatever the run holds.
FLOW_NAME = "ABX_BENCHMARK_FLOW.md"
LEGACY_FLOW_NAME = "ABX_SMOKETEST_FLOW.md"

ARM_ORDER: tuple[str, ...] = ("a", "b", "x")
_ARM_RANK = {arm: rank for rank, arm in enumerate(ARM_ORDER)}
_ARM_LETTER = {"a": "A", "b": "B", "x": "X"}
BLANK = "—"
NOT_RECORDED = "not recorded"

#: Arm X's artifacts whose mtimes bound its stages, in the order the graph writes them.
ARTIFACTS: tuple[str, ...] = (
    "prompt.md",
    "requirements.json",
    "design.json",
    "tasks.json",
    "status.md",
    "HALT.md",
)
#: The Lorekeeper MCP server's tools, so a tool count can say how many reached the knowledge graph.
#: The set the tools record's `by_server.lorekeeper` names; carried here because `trace.jsonl`
#: records the tool name only.
LOREKEEPER_TOOLS: frozenset[str] = frozenset(
    {
        "list_repositories",
        "search_spaces",
        "get_space_overview",
        "search_code",
        "get_component",
        "trace_dependencies",
        "find_call_chain",
        "get_file_components",
        "search_docs",
        "get_document",
    }
)
#: A `research` event that carries no `role` is the Architect's dispatch.
DEFAULT_RESEARCH_ROLE = "architect_design"
#: How much of a research query the tables quote.
QUERY_CHARS = 90
#: How much of an error message the failures list quotes (first line only).
ERROR_CHARS = 160

_RESEARCH_LABEL = re.compile(r"^(?P<family>[^\[]+)\[research-(?P<job>\d+)\.(?P<attempt>\d+)\]$")
_BACKLOG_ROW = re.compile(r"^\|\s*(S-\d+)\s*\|")
_STORY_LOG_LINE = re.compile(
    r"^- (?P<date>\d{2}/\d{2}/\d{4}) (?P<time>\d{2}:\d{2}) — (?P<status>started|done|error) — (?P<text>.*)$"
)
_HALT_HEADING = re.compile(r"^# Run halted — (?P<reason>.+?)\s*$", re.MULTILINE)
_BUILD_LINE = re.compile(r"\*\*Build:\*\* (?P<build>[^·\n]+)")
_TESTS_PASSED = re.compile(r"\*\*Tests passed:\*\* (?P<n>\d+)")
_TESTS_FAILED = re.compile(r"\*\*Tests failed:\*\* (?P<n>\d+)")


# --- the inventory ------------------------------------------------------------------------------


@dataclass(frozen=True)
class ResearchJob:
    """One `research/job` event: a researcher's terminal record for one query."""

    job: int
    of: int | None
    status: str
    attempts: int | None
    elapsed_s: float | None
    model_calls: int | None
    tool_calls: int | None
    context_tokens: int | None
    output_tokens: int | None
    query: str
    why: str | None
    #: The notes measure the dispatcher writes on the event: the accepted digest's `notes` in
    #: characters and whether it exceeded the 10,000-token budget - measured and reported, never
    #: refused. `None` on an event without the measure, which the table renders as `—`. Last, with
    #: defaults, so a positional construction without them builds the same record.
    notes_chars: int | None = None
    notes_over_budget: bool | None = None


@dataclass(frozen=True)
class ResearchAttempt:
    """One `research/attempt` event: a failed attempt of one job (a successful one writes none)."""

    job: int
    attempt: int | None
    of_attempts: int | None
    error: str
    elapsed_s: float | None


@dataclass(frozen=True)
class ResearchDispatch:
    """One `dispatch_research` call, assembled from its `dispatch`, `job`, `attempt` and `done` events."""

    role: str
    dispatch: int
    jobs: int | None = None
    #: The width that applied: the cap number, or the word `unbounded` as the `dispatch` event carries it
    #: under `agentcore` - kept as text, rendered by `_width_text`, never summed.
    cap: int | str | None = None
    retries: int | None = None
    timeout_s: float | None = None
    done: int | None = None
    failed: int | None = None
    not_started: int | None = None
    stopped: bool | None = None
    stopped_after: Any = None
    elapsed_s: float | None = None
    overlap: dict[str, Any] = field(default_factory=dict)
    job_records: tuple[ResearchJob, ...] = ()
    attempts: tuple[ResearchAttempt, ...] = ()
    #: Model and tool calls under this dispatch's researcher labels, from the trace.
    model_calls: int = 0
    tool_calls: int = 0
    lorekeeper_calls: int = 0

    @property
    def researcher_seconds(self) -> float:
        return sum(j.elapsed_s or 0.0 for j in self.job_records)


@dataclass(frozen=True)
class DeveloperAttempt:
    """One `developer/attempt` event: a failed attempt of one child."""

    story: str
    attempt: int | None
    of: int | None
    error: str


@dataclass(frozen=True)
class ToolFailure:
    """Every `ok: false` result of one tool under one role family, by label."""

    family: str
    tool: str
    count: int
    by_label: tuple[tuple[str, int], ...]
    first_error: str


@dataclass(frozen=True)
class StoryLogEntry:
    date: str
    time: str
    status: str
    text: str
    #: Minutes since the epoch when the line parsed as a date, else None.
    minute: int | None


@dataclass(frozen=True)
class Child:
    """One fan-out child: a backlog row plus its story log and its trace labels."""

    story: str
    title: str
    priority: str
    depends: str
    effort: str
    status: str
    date: str
    comment: str
    log: tuple[StoryLogEntry, ...]
    model_calls: int
    tool_calls: int
    lorekeeper_calls: int
    tool_errors: tuple[tuple[str, int], ...]

    @property
    def started(self) -> StoryLogEntry | None:
        return next((e for e in self.log if e.status == "started"), None)

    @property
    def ended(self) -> StoryLogEntry | None:
        return next((e for e in reversed(self.log) if e.status in ("done", "error")), None)

    @property
    def minutes(self) -> int | None:
        first, last = self.started, self.ended
        if first is None or last is None or first.minute is None or last.minute is None:
            return None
        return max(0, last.minute - first.minute)

    @property
    def log_attempts(self) -> int:
        return sum(1 for e in self.log if e.status == "started")


@dataclass(frozen=True)
class ActivityRun:
    """A maximal run of consecutive agent tool calls of one class.

    `kind` is one of `ACTIVITY_CLASSES`' values; `start_ts` is the first call's stream timestamp,
    `end_ts` the next run's first timestamp (the last run ends at the `result` event, or at its own
    last call when there is none); `calls` counts the `tool_use` blocks folded in; `errored` says a
    `tool_result` answering one of them read `is_error: true`.
    """

    kind: str
    start_ts: float
    end_ts: float
    calls: int
    errored: bool = False


#: Tool name -> activity class. Anything not listed is `other`; an MCP tool is `lorekeeper` when its
#: server is Lorekeeper and `mcp` otherwise.
ACTIVITY_CLASSES: dict[str, str] = {
    "Read": "read",
    "Grep": "read",
    "Glob": "read",
    "LS": "read",
    "WebFetch": "read",
    "WebSearch": "read",
    "Edit": "edit",
    "Write": "edit",
    "MultiEdit": "edit",
    "NotebookEdit": "edit",
    "Bash": "shell",
    "Agent": "agent",
    "Task": "agent",
}
#: A run shorter than this many seconds sandwiched between two runs of one class is folded into them.
ACTIVITY_MERGE_S = 60.0


def _activity_class(tool: str) -> str:
    if tool.startswith("mcp__lorekeeper__"):
        return "lorekeeper"
    if tool.startswith("mcp__"):
        return "mcp"
    return ACTIVITY_CLASSES.get(tool, "other")


def _event_ts(event: Mapping[str, Any]) -> float | None:
    raw = event.get("timestamp")
    if not isinstance(raw, str) or not raw:
        return None
    try:
        return datetime.fromisoformat(raw).timestamp()
    except ValueError:
        return None


def _content_blocks(event: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    message = event.get("message")
    content = message.get("content") if isinstance(message, Mapping) else None
    if not isinstance(content, list):
        return []
    return [b for b in content if isinstance(b, Mapping)]


def activity_runs(events: Sequence[Mapping[str, Any]]) -> tuple[ActivityRun, ...]:
    """The agent's tool calls as runs of one class, from the stream's per-event timestamps.

    Pure over the event list. A stream whose events carry no `timestamp` yields `()` - nothing is
    inferred from event order alone. Consecutive calls of one class are one run; a run shorter than
    `ACTIVITY_MERGE_S` between two runs of the same class is folded into them (a 20-second `Read`
    between two shell stretches is part of the shell work); every run ends where the next begins,
    the last at the `result` event's timestamp.
    """
    calls: list[tuple[float, str, str]] = []  # (ts, class, tool_use id)
    errored_ids: set[str] = set()
    result_ts: float | None = None
    for event in events:
        kind = event.get("type")
        if kind == "result":
            result_ts = _event_ts(event)
            continue
        ts = _event_ts(event)
        for block in _content_blocks(event):
            if block.get("type") == "tool_use" and ts is not None:
                name = block.get("name")
                calls.append((ts, _activity_class(str(name)), str(block.get("id") or "")))
            elif block.get("type") == "tool_result" and block.get("is_error") is True:
                errored_ids.add(str(block.get("tool_use_id") or ""))
    if not calls:
        return ()
    calls.sort(key=lambda c: c[0])
    runs: list[list[Any]] = []  # [kind, start, count, errored]
    for ts, kind, tool_id in calls:
        errored = tool_id in errored_ids
        if runs and runs[-1][0] == kind:
            runs[-1][2] += 1
            runs[-1][3] = runs[-1][3] or errored
        else:
            runs.append([kind, ts, 1, errored])
    ends = [r[1] for r in runs[1:]] + [result_ts if result_ts is not None else calls[-1][0]]
    spans = [[r[0], r[1], e, r[2], r[3]] for r, e in zip(runs, ends, strict=True)]
    changed = True
    while changed and len(spans) >= 3:
        changed = False
        for i in range(1, len(spans) - 1):
            before, short, after = spans[i - 1], spans[i], spans[i + 1]
            if short[2] - short[1] < ACTIVITY_MERGE_S and before[0] == after[0] != short[0]:
                spans[i - 1 : i + 2] = [
                    [
                        before[0],
                        before[1],
                        after[2],
                        before[3] + short[3] + after[3],
                        before[4] or short[4] or after[4],
                    ]
                ]
                changed = True
                break
    return tuple(ActivityRun(k, s, e, n, bool(err)) for k, s, e, n, err in spans)


@dataclass(frozen=True)
class TraceSummary:
    """What `trace.jsonl` yields, counted once."""

    events: int
    model_by_family: dict[str, int]
    tools_by_family: dict[str, int]
    lorekeeper_by_family: dict[str, int]
    model_by_label: dict[str, int]
    tools_by_label: dict[str, int]
    lorekeeper_by_label: dict[str, int]
    failures: tuple[ToolFailure, ...]
    errors_by_label: dict[str, dict[str, int]]
    research: tuple[ResearchDispatch, ...]
    segments_by_family: dict[str, int]
    developer_attempts: tuple[DeveloperAttempt, ...]
    fanout: dict[str, Any] | None
    gate_exits: dict[str, dict[str, Any]]
    deliveries: dict[str, dict[str, Any]]
    verbosity: dict[str, int]
    evidence_findings: int | None
    blast_radius: dict[str, dict[str, Any]]
    resolve_gaps: int
    fulfilment: dict[str, Any] | None
    #: The gates' `dependencies` events — the declared edges and the unbacked ones.
    dependencies: dict[str, dict[str, Any]] = field(default_factory=dict)

    def researcher_model_calls(self, family: str) -> int:
        return sum(d.model_calls for d in self.research if d.role == family)

    def researcher_tool_calls(self, family: str) -> int:
        return sum(d.tool_calls for d in self.research if d.role == family)


@dataclass(frozen=True)
class ArmXRecord:
    """Arm X's own record: the `aa-runs/<task>-x-<n>` directory."""

    aa_run_dir: str | None
    mtimes: dict[str, float | None]
    halt_reason: str | None
    trace: TraceSummary | None
    children: tuple[Child, ...]
    backlog_present: bool
    requirements: int | None
    requirement_ids: tuple[str, ...]
    acceptance_criteria: int | None
    stories: int | None
    integration_points: int | None
    tasks: int | None
    tasks_done: int | None
    unfinished: int | None
    deviations: int | None
    build: str | None
    tests_passed: int | None
    tests_failed: int | None
    diff_files: tuple[str, ...] | None
    missing: tuple[str, ...]
    #: The test preflight as the dump has it (`flow_facts.preflight_stage`);
    #: `None` where the dump has no such stage.
    preflight: Mapping[str, Any] | None = None
    #: The blast-radius counts of the artifacts in the run directory, by role family
    #: (`design.json`, `tasks.json`): what a row reads when the trace has no record for the family.
    artifact_blast_radius: Mapping[str, Mapping[str, int]] = field(default_factory=dict)

    def blast_radius_of(self, family: str) -> Mapping[str, Any] | None:
        """The counts of `family`'s record: the trace's, else the artifact's, else `None`."""
        if self.trace is not None and family in self.trace.blast_radius:
            return self.trace.blast_radius[family]
        return self.artifact_blast_radius.get(family)


@dataclass(frozen=True)
class AgentArmRecord:
    """An agent arm's record: the stream's `result` event, the tools record, the patch."""

    stream_name: str | None
    stream_mtime: float | None
    result_present: bool
    duration_ms: float | None
    num_turns: int | None
    total_cost_usd: float | None
    is_error: bool | None
    tools: dict[str, Any] | None
    diff_files: tuple[str, ...] | None
    missing: tuple[str, ...]
    #: The stream's own clock — the first event's `timestamp`, the `result`
    #: event's, and the tool-call activity runs `activity_runs` classified from every `tool_use`
    #: block's timestamp. All `None`/empty on a stream without timestamps (nothing is inferred).
    first_ts: float | None = None
    result_ts: float | None = None
    activity: tuple[ActivityRun, ...] = ()


@dataclass(frozen=True)
class ArmRecord:
    """Everything the document says about one arm."""

    arm: str
    trial: int | None
    started_at: float | None
    finished_at: float | None
    status: str | None
    reason: str
    wall_clock_s: float | None
    turns: int | None
    tool_calls: int | None
    denied_tool_calls: int | None
    cost_usd: float | None
    billed_tokens: int | None
    recall: float | None
    no_regressions: bool | None
    gate_summary: str
    regressions: tuple[str, ...]
    complete: bool | None
    implement_code: bool | None
    fan_out_developers: bool | None
    developer_fan_out: dict[str, Any]
    x: ArmXRecord | None = None
    agent: AgentArmRecord | None = None
    #: The journal row's Bedrock-priced cost and the rate card's source
    #: (`price-list-api …` or the static table); `None`/`""` on a journal without them.
    bedrock_cost_usd: float | None = None
    pricing_source: str = ""
    #: The digest of the snapshot the arm was seeded from (`Trial.cache_baseline_digest`);
    #: `""` on a journal without it or a run that seeded none - the header reads `cache unset`.
    cache_baseline_digest: str = ""
    #: Where the arm's reads were bounded (`Trial.read_boundary`: `container` | `cli`),
    #: `""` on a journal without it or on arm X; and every `is_error` tool result by cause
    #: (`Metrics.denial_causes`), `None` when the journal cannot say.
    read_boundary: str = ""
    denial_causes: dict[str, int] | None = None
    #: The surefire reports the gate moved to `surefire-reports.pre-gate` before it
    #: ran Maven (`GateResult.moved_aside`: `{"modules", "reports"}`); `None` on a journal without
    #: it, on a gate that never ran, or when a rename failed (the gate's `findings` say which).
    moved_aside: dict[str, Any] | None = None
    #: How many trials of the arm the journal holds; `trial` is the last
    #: journalled one - the trial the facts dump's single-trial keys read.
    trials: int = 1

    @property
    def letter(self) -> str:
        return _ARM_LETTER.get(self.arm, self.arm.upper())


@dataclass(frozen=True)
class FlowInventory:
    """Everything `render` needs, collected once from the run directory."""

    run_dir: str
    run_id: str
    started_at: float | None
    task: str | None
    model: str | None
    declared_arms: tuple[str, ...]
    journal_end: float | None
    arms: tuple[ArmRecord, ...]
    missing: tuple[str, ...]
    #: Run-meta's measured `inner_sandbox` reading and
    #: the operator's `inner_sandbox_decision` beside it; `None` when the meta does not carry them.
    inner_sandbox: str | None = None
    inner_sandbox_decision: str | None = None
    #: Run-meta's `toolchain` - `maven` for a run-meta without the key - which decides the gate's
    #: report kind in the per-arm table.
    toolchain: str = "maven"


#: The gate's report files by toolchain, as the per-arm table's `… reports moved aside` row names
#: them: the Maven gate moves surefire reports aside, the Node gate's are
#: JUnit XML and it moves none - the row then reads `not recorded`, the gate having recorded `None`.
REPORT_KIND_LABELS: dict[str, str] = {"maven": "Surefire", "node": "JUnit XML"}


# --- tolerant reads -----------------------------------------------------------------------------


def _read_json(path: Path) -> Any:
    """The parsed JSON, or None when absent or unreadable."""
    try:
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return None


def _read_text(path: Path) -> str | None:
    try:
        if not path.is_file():
            return None
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _mtime(path: Path) -> float | None:
    try:
        return path.stat().st_mtime if path.is_file() else None
    except OSError:
        return None


def _read_jsonl(path: Path) -> list[dict[str, Any]] | None:
    text = _read_text(path)
    if text is None:
        return None
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            loaded = json.loads(line)
        except ValueError:
            continue
        if isinstance(loaded, dict):
            rows.append(loaded)
    return rows


def _patch_files(path: Path) -> tuple[str, ...] | None:
    text = _read_text(path)
    if text is None:
        return None
    return tuple(ln[6:].strip() for ln in text.splitlines() if ln.startswith("+++ b/"))


def _int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value)


def _width(value: Any) -> int | str | None:
    """A recorded width: the cap as an int, or the marker word (`unbounded`) kept as the word.

    The research `dispatch` event's `cap` and the fan-out record's `max_concurrent` carry
    `"unbounded"` under `agentcore`; the word is kept so it does not read as *not recorded*.
    """
    if isinstance(value, str):
        return value.strip() or None
    return _int(value)


def _float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _text(value: Any) -> str:
    return "" if value is None else str(value)


# --- the trace -----------------------------------------------------------------------------------


def _summarise_trace(events: Sequence[Mapping[str, Any]]) -> TraceSummary:
    model_by_family: Counter[str] = Counter()
    tools_by_family: Counter[str] = Counter()
    lk_by_family: Counter[str] = Counter()
    model_by_label: Counter[str] = Counter()
    tools_by_label: Counter[str] = Counter()
    lk_by_label: Counter[str] = Counter()
    errors: dict[tuple[str, str], Counter[str]] = {}
    first_errors: dict[tuple[str, str], str] = {}
    errors_by_label: dict[str, Counter[str]] = {}
    dispatches: dict[tuple[str, int], dict[str, Any]] = {}
    jobs: dict[tuple[str, int], list[ResearchJob]] = {}
    attempts: dict[tuple[str, int], list[ResearchAttempt]] = {}
    segments: Counter[str] = Counter()
    dev_attempts: list[DeveloperAttempt] = []
    fanout: dict[str, Any] | None = None
    gate_exits: dict[str, dict[str, Any]] = {}
    deliveries: dict[str, dict[str, Any]] = {}
    dependencies: dict[str, dict[str, Any]] = {}
    verbosity: dict[str, int] = {}
    evidence: int | None = None
    blast: dict[str, dict[str, Any]] = {}
    gaps = 0
    fulfilment: dict[str, Any] | None = None

    for e in events:
        node, phase = e.get("node"), e.get("phase")
        label = _text(e.get("role"))
        family = role_family(label) if label else ""
        if node == "model" and phase == "call":
            model_by_family[family] += 1
            model_by_label[label] += 1
        elif node == "tool" and phase == "attempt":
            tools_by_family[family] += 1
            tools_by_label[label] += 1
            if e.get("tool") in LOREKEEPER_TOOLS:
                lk_by_family[family] += 1
                lk_by_label[label] += 1
        elif node == "tool" and phase == "result" and e.get("ok") is False:
            tool = _text(e.get("tool"))
            err_key = (family, tool)
            errors.setdefault(err_key, Counter())[label] += 1
            first_errors.setdefault(err_key, _text(e.get("error")))
            errors_by_label.setdefault(label, Counter())[tool] += 1
        elif node == "research":
            role = _text(e.get("role")) or DEFAULT_RESEARCH_ROLE
            dkey = (role, _int(e.get("dispatch")) or 1)
            if phase == "dispatch":
                dispatches.setdefault(dkey, {}).update(
                    jobs=_int(e.get("jobs")),
                    cap=_width(e.get("cap")),
                    retries=_int(e.get("retries")),
                    timeout_s=_float(e.get("timeout_s")),
                )
            elif phase == "job":
                jobs.setdefault(dkey, []).append(
                    ResearchJob(
                        job=_int(e.get("job")) or 0,
                        of=_int(e.get("of")),
                        status=_text(e.get("status")) or NOT_RECORDED,
                        attempts=_int(e.get("attempts")),
                        elapsed_s=_float(e.get("elapsed_s")),
                        model_calls=_int(e.get("model_calls")),
                        tool_calls=_int(e.get("tool_calls")),
                        context_tokens=_int(e.get("context_tokens")),
                        output_tokens=_int(e.get("output_tokens")),
                        query=_text(e.get("query")),
                        why=None if e.get("why") is None else _text(e.get("why")),
                        notes_chars=_int(e.get("notes_chars")),
                        notes_over_budget=(
                            e.get("notes_over_budget")
                            if isinstance(e.get("notes_over_budget"), bool)
                            else None
                        ),
                    )
                )
                dispatches.setdefault(dkey, {})
            elif phase == "attempt":
                attempts.setdefault(dkey, []).append(
                    ResearchAttempt(
                        job=_int(e.get("job")) or 0,
                        attempt=_int(e.get("attempt")),
                        of_attempts=_int(e.get("of_attempts")),
                        error=_text(e.get("error")),
                        elapsed_s=_float(e.get("elapsed_s")),
                    )
                )
                dispatches.setdefault(dkey, {})
            elif phase == "done":
                overlap = e.get("overlap")
                dispatches.setdefault(dkey, {}).update(
                    done=_int(e.get("done")),
                    failed=_int(e.get("failed")),
                    not_started=_int(e.get("not_started")),
                    stopped=e.get("stopped") if isinstance(e.get("stopped"), bool) else None,
                    stopped_after=e.get("stopped_after"),
                    elapsed_s=_float(e.get("elapsed_s")),
                    overlap=dict(overlap) if isinstance(overlap, Mapping) else {},
                )
                if "jobs" not in dispatches[dkey] or dispatches[dkey].get("jobs") is None:
                    dispatches[dkey]["jobs"] = _int(e.get("jobs"))
        elif node == "segment":
            segments[family] += 1
        elif node == "developer" and phase == "attempt":
            dev_attempts.append(
                DeveloperAttempt(
                    story=_text(e.get("story")),
                    attempt=_int(e.get("attempt")),
                    of=_int(e.get("of")),
                    error=_text(e.get("error")),
                )
            )
        elif node == "developer" and phase == "fanout":
            fanout = dict(e)
        elif node in ("req_gate", "design_gate", "task_gate"):
            if phase == "exit":
                gate_exits[str(node)] = dict(e)
            elif phase == "delivery":
                deliveries[str(node)] = dict(e)
            elif phase == "dependencies":
                dependencies[str(node)] = dict(e)
            elif phase == "verbosity":
                verbosity[str(node)] = _int(e.get("findings")) or 0
            elif phase == "evidence":
                evidence = _int(e.get("findings"))
        elif node == BLAST_RADIUS_NODE:
            # The record is the event of the record phase; the gates' later events under the
            # same node carry no lists and must not replace it.
            counts = blast_radius_counts(e) if phase == BLAST_RADIUS_RECORD_PHASE else None
            if counts is not None:
                findings = e.get("findings")
                blast[family] = {
                    **counts,
                    "findings": len(findings) if isinstance(findings, list) else 0,
                }
        elif node == "resolve_gap":
            gaps += 1
        elif node == "requirements_fulfilment" and phase == "exit":
            fulfilment = dict(e)

    research: list[ResearchDispatch] = []
    # Trace order, not alphabetical: the Business Agent dispatches before the Architect does.
    for (role, number), d in dispatches.items():
        labels = [
            lbl
            for lbl in set(model_by_label) | set(tools_by_label)
            if (m := _RESEARCH_LABEL.match(lbl)) and m.group("family") == role
        ]
        research.append(
            ResearchDispatch(
                role=role,
                dispatch=number,
                jobs=d.get("jobs"),
                cap=d.get("cap"),
                retries=d.get("retries"),
                timeout_s=d.get("timeout_s"),
                done=d.get("done"),
                failed=d.get("failed"),
                not_started=d.get("not_started"),
                stopped=d.get("stopped"),
                stopped_after=d.get("stopped_after"),
                elapsed_s=d.get("elapsed_s"),
                overlap=d.get("overlap") or {},
                job_records=tuple(sorted(jobs.get((role, number), []), key=lambda j: j.job)),
                attempts=tuple(attempts.get((role, number), [])),
                model_calls=sum(model_by_label[lbl] for lbl in labels),
                tool_calls=sum(tools_by_label[lbl] for lbl in labels),
                lorekeeper_calls=sum(lk_by_label[lbl] for lbl in labels),
            )
        )

    failures = tuple(
        ToolFailure(
            family=family,
            tool=tool,
            count=sum(counter.values()),
            by_label=tuple(sorted(counter.items())),
            first_error=first_errors[(family, tool)],
        )
        for (family, tool), counter in sorted(errors.items())
    )
    return TraceSummary(
        events=len(events),
        model_by_family=dict(model_by_family),
        tools_by_family=dict(tools_by_family),
        lorekeeper_by_family=dict(lk_by_family),
        model_by_label=dict(model_by_label),
        tools_by_label=dict(tools_by_label),
        lorekeeper_by_label=dict(lk_by_label),
        failures=failures,
        errors_by_label={k: dict(v) for k, v in errors_by_label.items()},
        research=tuple(research),
        segments_by_family=dict(segments),
        developer_attempts=tuple(dev_attempts),
        fanout=fanout,
        gate_exits=gate_exits,
        deliveries=deliveries,
        dependencies=dependencies,
        verbosity=verbosity,
        evidence_findings=evidence,
        blast_radius=blast,
        resolve_gaps=gaps,
        fulfilment=fulfilment,
    )


# --- arm X's directory ----------------------------------------------------------------------------


def _story_log(text: str | None) -> tuple[StoryLogEntry, ...]:
    if text is None:
        return ()
    entries = []
    for line in text.splitlines():
        m = _STORY_LOG_LINE.match(line.strip())
        if m is None:
            continue
        minute: int | None
        try:
            stamp = datetime.strptime(f"{m['date']} {m['time']}", "%d/%m/%Y %H:%M").replace(
                tzinfo=UTC
            )
            minute = int(stamp.timestamp() // 60)
        except ValueError:
            minute = None
        entries.append(StoryLogEntry(m["date"], m["time"], m["status"], m["text"], minute))
    return tuple(entries)


def _backlog_rows(text: str | None) -> list[dict[str, str]]:
    if text is None:
        return []
    rows = []
    for line in text.splitlines():
        if not _BACKLOG_ROW.match(line):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 9:
            continue
        rows.append(
            {
                "story": cells[0],
                "title": cells[2],
                "priority": cells[3],
                "depends": cells[4].replace("~~", "") or BLANK,
                "effort": cells[5],
                "status": cells[6],
                "date": cells[7],
                "comment": cells[8],
            }
        )
    return rows


def _children(aa_run: Path, trace: TraceSummary | None) -> tuple[tuple[Child, ...], bool]:
    rows = _backlog_rows(_read_text(aa_run / "DESIGN_BACKLOG.md"))
    backlog_present = bool(rows)
    if not rows and trace is not None:
        # No backlog: the children are the `developer[S-n]` labels.
        labels = sorted(
            lbl
            for lbl in set(trace.model_by_label) | set(trace.tools_by_label)
            if role_family(lbl) == "developer"
            and lbl != "developer"
            and not _RESEARCH_LABEL.match(lbl)
        )
        rows = [
            {
                "story": lbl[len("developer[") : -1],
                "title": BLANK,
                "priority": BLANK,
                "depends": BLANK,
                "effort": BLANK,
                "status": NOT_RECORDED,
                "date": BLANK,
                "comment": BLANK,
            }
            for lbl in labels
        ]
    children = []
    for row in rows:
        label = f"developer[{row['story']}]"
        errors = trace.errors_by_label.get(label, {}) if trace is not None else {}
        children.append(
            Child(
                story=row["story"],
                title=row["title"],
                priority=row["priority"],
                depends=row["depends"],
                effort=row["effort"],
                status=row["status"],
                date=row["date"],
                comment=row["comment"],
                log=_story_log(_read_text(aa_run / "design_tasks" / f"{row['story']}.md")),
                model_calls=trace.model_by_label.get(label, 0) if trace is not None else 0,
                tool_calls=trace.tools_by_label.get(label, 0) if trace is not None else 0,
                lorekeeper_calls=(
                    trace.lorekeeper_by_label.get(label, 0) if trace is not None else 0
                ),
                tool_errors=tuple(sorted(errors.items())),
            )
        )
    return tuple(children), backlog_present


def _aa_run_dir(root: Path, trial: Trial | None, task: str | None) -> Path | None:
    candidates: list[Path] = []
    recorded = trial.artifacts.get("aa_run_dir") if trial is not None else None
    if recorded:
        candidates.append(Path(recorded))
        candidates.append(root / "aa-runs" / Path(recorded).name)
    n = trial.trial if trial is not None else 1
    if task:
        candidates.append(root / "aa-runs" / f"{task}-x-{n}")
    aa = root / "aa-runs"
    try:
        subdirs = sorted(p for p in aa.iterdir() if p.is_dir()) if aa.is_dir() else []
    except OSError:
        subdirs = []
    if len(subdirs) == 1:
        candidates.append(subdirs[0])
    for c in candidates:
        try:
            if c.is_dir():
                return c
        except OSError:
            continue
    return None


def _preflight_of(root: Path, aa_run: Path) -> Mapping[str, Any] | None:
    """The dump's test-preflight stage: the stage data comes from the module that writes
    the dump, so the generated table and the dump agree on which stages exist. Imported here, not
    at the top: the dump's module is the larger one and only this row needs it."""
    try:
        from autonomous_agent.harness import flow_facts

        return flow_facts.preflight_stage(root, aa_run)
    except Exception:  # noqa: BLE001 - a row of the document, never the document
        return None


def _collect_arm_x(root: Path, trial: Trial | None, task: str | None) -> ArmXRecord:
    aa_run = _aa_run_dir(root, trial, task)
    missing: list[str] = []
    if aa_run is None:
        return ArmXRecord(
            aa_run_dir=None,
            mtimes={name: None for name in ARTIFACTS},
            halt_reason=None,
            trace=None,
            children=(),
            backlog_present=False,
            requirements=None,
            requirement_ids=(),
            acceptance_criteria=None,
            stories=None,
            integration_points=None,
            tasks=None,
            tasks_done=None,
            unfinished=None,
            deviations=None,
            build=None,
            tests_passed=None,
            tests_failed=None,
            diff_files=None,
            missing=("aa-runs/<task>-x-<n>/",),
        )
    mtimes = {name: _mtime(aa_run / name) for name in ARTIFACTS}
    halt_text = _read_text(aa_run / "HALT.md")
    halt_reason: str | None = None
    if halt_text is not None:
        m = _HALT_HEADING.search(halt_text)
        halt_reason = m["reason"] if m else "reason not stated in HALT.md"
    events = _read_jsonl(aa_run / "trace.jsonl")
    if events is None:
        missing.append("trace.jsonl")
    trace = _summarise_trace(events) if events is not None else None
    children, backlog_present = _children(aa_run, trace)
    if not backlog_present:
        missing.append("DESIGN_BACKLOG.md")

    requirements = _read_json(aa_run / "requirements.json")
    req_list = requirements.get("requirements") if isinstance(requirements, Mapping) else None
    req_rows = (
        [r for r in req_list if isinstance(r, Mapping)] if isinstance(req_list, list) else None
    )
    design = _read_json(aa_run / "design.json")
    stories = design.get("stories") if isinstance(design, Mapping) else None
    points = design.get("integration_points") if isinstance(design, Mapping) else None
    tasks = _read_json(aa_run / "tasks.json")
    task_list = tasks.get("tasks") if isinstance(tasks, Mapping) else None
    task_rows = (
        [t for t in task_list if isinstance(t, Mapping)] if isinstance(task_list, list) else None
    )
    unfinished = tasks.get("unfinished") if isinstance(tasks, Mapping) else None
    deviations = tasks.get("deviations") if isinstance(tasks, Mapping) else None
    artifact_blast = {
        family: counts
        for family, artifact in (("architect_design", design), ("developer", tasks))
        if isinstance(artifact, Mapping)
        and (counts := blast_radius_counts(artifact.get("blast_radius"))) is not None
    }
    status_text = _read_text(aa_run / "status.md")
    build = tests_passed = tests_failed = None
    if status_text is not None:
        b = _BUILD_LINE.search(status_text)
        build = b["build"].strip() if b else None
        p = _TESTS_PASSED.search(status_text)
        tests_passed = int(p["n"]) if p else None
        f = _TESTS_FAILED.search(status_text)
        tests_failed = int(f["n"]) if f else None
    if mtimes["status.md"] is None and mtimes["HALT.md"] is None:
        missing.append("status.md or HALT.md")
    return ArmXRecord(
        aa_run_dir=str(aa_run),
        mtimes=mtimes,
        halt_reason=halt_reason,
        trace=trace,
        children=children,
        backlog_present=backlog_present,
        requirements=len(req_rows) if req_rows is not None else None,
        requirement_ids=tuple(_text(r.get("id")) for r in req_rows) if req_rows is not None else (),
        acceptance_criteria=(
            sum(len(r.get("acceptance_criteria") or []) for r in req_rows)
            if req_rows is not None
            else None
        ),
        stories=len(stories) if isinstance(stories, list) else None,
        integration_points=len(points) if isinstance(points, list) else None,
        tasks=len(task_rows) if task_rows is not None else None,
        tasks_done=(
            sum(1 for t in task_rows if t.get("done") is True) if task_rows is not None else None
        ),
        unfinished=len(unfinished) if isinstance(unfinished, list) else None,
        deviations=len(deviations) if isinstance(deviations, list) else None,
        build=build,
        tests_passed=tests_passed,
        tests_failed=tests_failed,
        diff_files=_patch_files(aa_run / "diff.patch"),
        missing=tuple(missing),
        preflight=_preflight_of(root, aa_run),
        artifact_blast_radius=artifact_blast,
    )


# --- an agent arm's files ----------------------------------------------------------------------------


def _collect_agent(root: Path, trial: Trial | None, arm: str) -> AgentArmRecord:
    disk_arm = trial.disk_arm if trial is not None else arm
    n = trial.trial if trial is not None else 1
    artifacts = trial.artifacts if trial is not None else {}
    stream_name = artifacts.get("stream") or f"stream-{disk_arm}-{n}.jsonl"
    tools_name = artifacts.get("tools") or f"tools-{disk_arm}-{n}.json"
    missing: list[str] = []
    stream = root / stream_name
    events = _read_jsonl(stream)
    result: Mapping[str, Any] | None = None
    if events is None:
        missing.append(stream_name)
    else:
        result = next((e for e in reversed(events) if e.get("type") == "result"), None)
        if result is None:
            missing.append(f"{stream_name}: result event")
    tools = _read_json(root / tools_name)
    if not isinstance(tools, Mapping):
        tools = None
        missing.append(tools_name)
    patch = root / f"diff-{disk_arm}-{n}.patch"
    diff_files = _patch_files(patch)
    if diff_files is None:
        missing.append(patch.name)
    stamps = [ts for ts in (_event_ts(e) for e in events or []) if ts is not None]
    return AgentArmRecord(
        stream_name=stream_name if events is not None else None,
        stream_mtime=_mtime(stream),
        result_present=result is not None,
        duration_ms=_float(result.get("duration_ms")) if result else None,
        num_turns=_int(result.get("num_turns")) if result else None,
        total_cost_usd=_float(result.get("total_cost_usd")) if result else None,
        is_error=(
            result.get("is_error") if result and isinstance(result.get("is_error"), bool) else None
        ),
        tools=dict(tools) if tools is not None else None,
        diff_files=diff_files,
        missing=tuple(missing),
        first_ts=min(stamps) if stamps else None,
        result_ts=_event_ts(result) if result else None,
        activity=activity_runs(events) if events else (),
    )


# --- the collector -------------------------------------------------------------------------------


def _load_trials(root: Path) -> list[Trial]:
    try:
        return load_journal(root)
    except Exception:  # noqa: BLE001 - a torn or foreign journal is an absent record here
        return []


def _arm_record(
    root: Path,
    arm: str,
    trial: Trial | None,
    span: Mapping[str, Any],
    task: str | None,
    trials: int = 1,
) -> ArmRecord:
    metrics = trial.metrics if trial is not None else None
    score = trial.score if trial is not None else None
    billed: int | None = None
    if metrics is not None:
        try:
            billed = int(metrics.usage.billed_tokens)
        except AttributeError, TypeError, ValueError:
            billed = None
    return ArmRecord(
        arm=arm,
        trial=trial.trial if trial is not None else None,
        started_at=_float(span.get("started_at")),
        finished_at=_float(span.get("finished_at")),
        status=trial.status if trial is not None else None,
        reason=trial.reason if trial is not None else "",
        wall_clock_s=_float(metrics.wall_clock_s) if metrics is not None else None,
        turns=_int(metrics.turns) if metrics is not None else None,
        tool_calls=_int(metrics.tool_calls) if metrics is not None else None,
        denied_tool_calls=_int(metrics.denied_tool_calls) if metrics is not None else None,
        cost_usd=_float(metrics.cost_usd) if metrics is not None else None,
        billed_tokens=billed,
        recall=score.recall if score is not None else None,
        no_regressions=score.no_regressions if score is not None else None,
        gate_summary=score.gate_summary if score is not None else "",
        regressions=tuple(score.regressions) if score is not None else (),
        complete=trial.complete if trial is not None else None,
        implement_code=metrics.implement_code if metrics is not None else None,
        fan_out_developers=metrics.fan_out_developers if metrics is not None else None,
        developer_fan_out=dict(trial.developer_fan_out) if trial is not None else {},
        x=_collect_arm_x(root, trial, task) if arm == "x" else None,
        agent=_collect_agent(root, trial, arm) if arm != "x" else None,
        bedrock_cost_usd=_float(getattr(trial, "bedrock_cost_usd", None)) if trial else None,
        pricing_source=str(getattr(trial, "pricing_source", "") or "") if trial else "",
        read_boundary=str(getattr(trial, "read_boundary", "") or "") if trial else "",
        denial_causes=(
            dict(metrics.denial_causes)
            if metrics is not None and isinstance(metrics.denial_causes, Mapping)
            else None
        ),
        cache_baseline_digest=(
            str(getattr(trial, "cache_baseline_digest", "") or "") if trial else ""
        ),
        moved_aside=_moved_aside_of(score),
        trials=trials,
    )


def collect(run_dir: Path) -> FlowInventory:
    """Every filesystem read the document needs. Never raises on a run directory in any state."""
    root = Path(run_dir)
    missing: list[str] = []
    meta = _read_json(root / "run-meta.json")
    if not isinstance(meta, Mapping):
        meta = {}
        missing.append("run-meta.json")
    orchestration = _read_json(root / "orchestration.json")
    spans: Mapping[str, Any] = {}
    if isinstance(orchestration, Mapping) and isinstance(orchestration.get("arms"), Mapping):
        spans = orchestration["arms"]
    else:
        missing.append("orchestration.json")
    journal = root / "trials.jsonl"
    trials = _load_trials(root) if journal.is_file() else []
    if not journal.is_file():
        missing.append("trials.jsonl")
    task = _text(meta.get("task")) or (trials[0].task_id if trials else None) or None

    declared = [str(a) for a in meta.get("arms") or [] if isinstance(a, str)]
    arms = set(declared) | {str(a) for a in spans} | {t.arm for t in trials}
    records = []
    for arm in sorted(arms, key=lambda a: (_ARM_RANK.get(a, 9), a)):
        # The arm's last JOURNALLED row - the rule of the facts dump's single-trial keys
        # (`flow_facts._last_trials`) - not its highest trial number: the two differ when a trial
        # was journalled out of order, and the stage table and the dump must show one trial.
        own = [t for t in trials if t.arm == arm]
        raw_span = spans.get(arm)
        span: Mapping[str, Any] = raw_span if isinstance(raw_span, Mapping) else {}
        records.append(
            _arm_record(
                root, arm, own[-1] if own else None, span, task, len({t.trial for t in own}) or 1
            )
        )
    return FlowInventory(
        run_dir=str(root),
        run_id=root.name,
        started_at=_float(meta.get("started_at")),
        task=task,
        model=_text(meta.get("model")) or None,
        declared_arms=tuple(declared),
        journal_end=_mtime(journal),
        arms=tuple(records),
        missing=tuple(missing),
        inner_sandbox=_text(meta.get("inner_sandbox")) or None,
        inner_sandbox_decision=_text(meta.get("inner_sandbox_decision")) or None,
        toolchain=_text(meta.get("toolchain")) or "maven",
    )


# --- rendering helpers ----------------------------------------------------------------------------


def _hms(ts: float | None) -> str:
    if ts is None:
        return BLANK
    return datetime.fromtimestamp(ts, UTC).strftime("%H:%M:%S")


def _date(ts: float | None) -> str:
    if ts is None:
        return BLANK
    return datetime.fromtimestamp(ts, UTC).strftime("%d/%m/%Y")


def _span(start: float | None, end: float | None) -> str:
    if start is None or end is None:
        return BLANK
    return wall_clock_text(end - start)


def _n(value: float | None) -> str:
    if value is None:
        return BLANK
    return f"{value:,}"


def _width_text(value: Any) -> str:
    """A width as the record carries it: the cap through `_n`, the word `unbounded` verbatim, `—` for
    none. Text, never arithmetic - `_n` would raise on the word."""
    width = _width(value)
    if isinstance(width, str):
        return width
    return _n(width)


def _fan_out_record_of(x: ArmXRecord, arm: ArmRecord) -> Mapping[str, Any]:
    """The fan-out record to read: the journal row's copy first, the trace's `fanout` event second -
    `_attempts_map`'s order - and `{}` when neither recorded one."""
    if arm.developer_fan_out:
        return arm.developer_fan_out
    if x.trace is not None and x.trace.fanout:
        return x.trace.fanout
    return {}


def _fan_out_width(record: Mapping[str, Any]) -> str | None:
    """`width unbounded` or `width 10` from the fan-out record's `max_concurrent`; `None` when the record
    carries no width, or there is no record at all."""
    if "max_concurrent" not in record:
        return None
    return f"width {_width_text(record.get('max_concurrent'))}"


def _money(value: float | None) -> str:
    return BLANK if value is None else f"${value:,.4f}"


def _recall(value: float | None) -> str:
    if value is None:
        return BLANK
    return f"{value:.1f}" if float(value).is_integer() else f"{value:.3f}".rstrip("0")


def _plural(count: int | None, noun: str, plural: str | None = None) -> str:
    many = plural or f"{noun}s"
    if count is None:
        return f"{BLANK} {many}"
    return f"{count:,} {noun if count == 1 else many}"


def _regressions(arm: ArmRecord) -> str:
    if arm.no_regressions is None:
        return BLANK
    if arm.no_regressions:
        return "0 regressions"
    if arm.regressions:
        return _plural(len(arm.regressions), "regression")
    return "gate did not pass"


def _complete(value: bool | None) -> str:
    return BLANK if value is None else ("yes" if value else "no")


def _yes_no(value: bool | None) -> str:
    return NOT_RECORDED if value is None else ("yes" if value else "no")


def _first_line(text: str, limit: int = ERROR_CHARS) -> str:
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    # A validator refusal's first line is boilerplate; the field line after it is the message.
    line = lines[-1] if len(lines) > 1 and lines[0].startswith("Validation failed") else ""
    line = line or (lines[0] if lines else "")
    line = line.lstrip("- ").replace("`", "'")
    return line if len(line) <= limit else line[: limit - 1] + "…"


def _abridge(text: str, limit: int = QUERY_CHARS) -> str:
    flat = " ".join(text.split()).replace("|", "/")
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def _cell(text: str) -> str:
    return text.replace("|", "/").replace("\n", " ")


def _range(ids: Sequence[str]) -> str:
    if not ids:
        return BLANK
    return ids[0] if len(ids) == 1 else f"{ids[0]}–{ids[-1]}"


def _wall(arm: ArmRecord) -> str:
    if arm.wall_clock_s is not None:
        return wall_clock_text(arm.wall_clock_s)
    return _span(arm.started_at, arm.finished_at)


def _status(arm: ArmRecord) -> str:
    return arm.status or NOT_RECORDED


# --- arm X: stages ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Stage:
    """One row of the stage table and one node of the chart."""

    index: str
    name: str
    kind: str  # agent | gate | io | halt | sub
    start: float | None
    end: float | None
    inline: bool
    model_calls: str
    tool_calls: str
    outcome: str
    role: str = ""

    @property
    def duration(self) -> str:
        if self.inline:
            return "in-line"
        return _span(self.start, self.end)


#: The Developer family's two labels that are *not* story children: the integration
#: pass and the test preflight. Their calls fold into the family's totals and are their own stages here.
_RESERVED_DEVELOPER_LABELS = (INTEGRATION_LABEL, "developer[test_preflight]")


def _reserved_slices(by_label: Mapping[str, int], family: str) -> int:
    """The family's calls that belong to the integration pass or the test preflight, so the Developer
    fan-out stage counts its children alone."""
    if family != "developer":
        return 0
    return sum(by_label.get(label, 0) for label in _RESERVED_DEVELOPER_LABELS)


def _calls(trace: TraceSummary | None, family: str) -> tuple[str, str]:
    if trace is None:
        return NOT_RECORDED, NOT_RECORDED
    if family == INTEGRATION_LABEL:
        # The integration pass is counted by its label: its family is `developer`, which
        # would merge it with the story children.
        total = trace.model_by_label.get(family, 0)
        tools = trace.tools_by_label.get(family, 0)
        lk = trace.lorekeeper_by_label.get(family, 0)
        return str(total), f"{tools} ({lk} Lorekeeper)"
    total = trace.model_by_family.get(family, 0) - _reserved_slices(trace.model_by_label, family)
    research = trace.researcher_model_calls(family)
    tools = trace.tools_by_family.get(family, 0) - _reserved_slices(trace.tools_by_label, family)
    research_tools = trace.researcher_tool_calls(family)
    lk = trace.lorekeeper_by_family.get(family, 0) - _reserved_slices(
        trace.lorekeeper_by_label, family
    )
    if research:
        models = f"{total} ({total - research} own + {research} in researchers)"
        tool_text = f"{tools} ({tools - research_tools} own + {research_tools} in researchers; {lk} Lorekeeper)"
    else:
        models = str(total)
        tool_text = f"{tools} ({lk} Lorekeeper)"
    return models, tool_text


def _gate_outcome(x: ArmXRecord, node: str) -> str:
    trace = x.trace
    if trace is None:
        return NOT_RECORDED
    exit_event = trace.gate_exits.get(node)
    parts: list[str] = []
    if node == "req_gate":
        if exit_event is not None:
            parts.append(
                f"{_text(exit_event.get('status')) or 'exited'} "
                f"{_range([str(r) for r in exit_event.get('requirement_ids') or []])}"
            )
            parts.append(
                _plural(len(exit_event.get("guidance_findings") or []), "guidance finding")
            )
    elif node == "design_gate":
        delivery = trace.deliveries.get(node)
        if exit_event is not None:
            stories = exit_event.get("stories")
            count = len(stories) if isinstance(stories, (Mapping, list)) else x.stories
            parts.append(f"{_plural(count, 'story', 'stories')} accepted")
            parts.append(
                _plural(len(exit_event.get("blast_radius_findings") or []), "blast-radius finding")
            )
        if delivery is not None:
            parts.append(
                f"delivery {_n(_int(delivery.get('waves')))} waves / width "
                f"{_n(_int(delivery.get('width')))}"
            )
        dependencies = trace.dependencies.get(node)
        if dependencies is not None:
            # The declared edges and the unbacked ones, beside the waves they made.
            unbacked = dependencies.get("unbacked")
            parts.append(
                f"dependencies {_n(_int(dependencies.get('edges')))} declared · "
                f"{len(unbacked) if isinstance(unbacked, list) else 0} unbacked"
            )
        if x.backlog_present:
            parts.append(f"DESIGN_BACKLOG.md ({len(x.children)} rows)")
        if trace.evidence_findings is not None:
            parts.append(_plural(trace.evidence_findings, "evidence finding"))
    elif node == "task_gate":
        delivery = trace.deliveries.get(node)
        if exit_event is not None:
            parts.append("accepted")
        if delivery is not None:
            parts.append(
                f"delivery {_n(_int(delivery.get('built')))} built / "
                f"{_n(_int(delivery.get('partial')))} partial / "
                f"{_n(_int(delivery.get('not_built')))} not built"
            )
            parts.append(_plural(_int(delivery.get("deviations")), "deviation"))
    if node in trace.verbosity:
        parts.append(_plural(trace.verbosity[node], "verbosity finding"))
    return "; ".join(parts) if parts else NOT_RECORDED


def _agent_outcome(x: ArmXRecord, arm: ArmRecord, family: str) -> str:
    trace = x.trace
    parts: list[str] = []
    if family == "business":
        if x.requirements is not None:
            parts.append(f"{_plural(x.requirements, 'requirement')} {_range(x.requirement_ids)}")
        if x.acceptance_criteria is not None:
            parts.append(f"{x.acceptance_criteria} acceptance criteria")
        if trace is not None and trace.resolve_gaps:
            parts.append(f"{_plural(trace.resolve_gaps, 'gap')} resolved")
    elif family == "architect_design":
        if x.stories is not None:
            parts.append(_plural(x.stories, "story", "stories"))
        if x.integration_points:
            parts.append(_plural(x.integration_points, "integration point"))
        if (b := x.blast_radius_of(family)) is not None:
            parts.append(
                f"blast radius {b['changed']} changed / {b['traced']} traced / {b['impacts']} impacts"
            )
    elif family == "developer":
        if x.tasks is not None:
            parts.append(f"{_plural(x.tasks, 'task')}, {_n(x.tasks_done)} ticked")
        if x.children:
            attempts = _attempts_map(x, arm)
            summary = ", ".join(
                f"{c.story} ×{attempts[c.story]}"
                for c in x.children
                if attempts.get(c.story, 1) > 1
            )
            parts.append(
                _plural(len(x.children), "child", "children")
                + (f" (retried: {summary})" if summary else "")
            )
        if x.unfinished:
            parts.append(f"{x.unfinished} unfinished")
        if x.deviations:
            parts.append(_plural(x.deviations, "deviation"))
        if (b := x.blast_radius_of(family)) is not None:
            parts.append(
                f"blast radius {b['changed']} changed / {b['traced']} traced / {b['impacts']} impacts"
            )
    elif family in ("executer", INTEGRATION_LABEL):
        if x.build is not None:
            parts.append(f"build {x.build}")
        if x.tests_passed is not None or x.tests_failed is not None:
            parts.append(f"{_n(x.tests_passed)} passed / {_n(x.tests_failed)} failed")
    if trace is not None and trace.segments_by_family.get(family):
        parts.append(_plural(trace.segments_by_family[family], "segment"))
    return "; ".join(parts) if parts else NOT_RECORDED


def _attempts_map(x: ArmXRecord, arm: ArmRecord) -> dict[str, int]:
    recorded: Mapping[str, Any] = {}
    if isinstance(arm.developer_fan_out.get("attempts"), Mapping):
        recorded = arm.developer_fan_out["attempts"]
    elif (
        x.trace is not None
        and x.trace.fanout
        and isinstance(x.trace.fanout.get("attempts"), Mapping)
    ):
        recorded = x.trace.fanout["attempts"]
    out: dict[str, int] = {}
    for c in x.children:
        value = _int(recorded.get(c.story)) if recorded else None
        out[c.story] = value if value is not None else max(1, c.log_attempts)
    return out


def _dispatch_stage(index: str, d: ResearchDispatch) -> Stage:
    wall = wall_clock_text(d.elapsed_s) if d.elapsed_s is not None else BLANK
    researcher = d.researcher_seconds
    duration = f"{wall} wall" + (
        f" ({wall_clock_text(researcher)} of researcher time)" if researcher else ""
    )
    outcome = (
        f"{_n(d.jobs)} jobs: {_n(d.done)} done, {_n(d.failed)} failed, {_n(d.not_started)} not started"
        + (
            "; overlap "
            + " / ".join(
                f"{_n(_int(v))} {k}" for k, v in d.overlap.items() if k != "shared_resources"
            )
            if d.overlap
            else ""
        )
        + ("; stopped" if d.stopped else "")
    )
    return Stage(
        index=index,
        name=f"↳ `dispatch_research` ({d.role}, dispatch {d.dispatch})",
        kind="sub",
        start=None,
        end=None,
        inline=False,
        model_calls=str(d.model_calls),
        tool_calls=f"{d.tool_calls} ({d.lorekeeper_calls} Lorekeeper)",
        outcome=f"{duration} · {outcome}",
        role=d.role,
    )


def _dispatches(x: ArmXRecord, family: str) -> list[ResearchDispatch]:
    if x.trace is None:
        return []
    return [d for d in x.trace.research if d.role == family]


def stages(x: ArmXRecord, arm: ArmRecord, inv: FlowInventory) -> tuple[Stage, ...]:
    """The stage rows in graph order; a halted run ends at its `HALT` row."""
    m = x.mtimes
    trace = x.trace
    rows: list[Stage] = []
    prompt = m["prompt.md"]
    rows.append(
        Stage(
            "0",
            "Harness preflight",
            "io",
            inv.started_at,
            prompt if prompt is not None else arm.started_at,
            False,
            BLANK,
            BLANK,
            "run-meta.json; the arm's graph starts",
        )
    )
    rows.append(
        Stage(
            "1",
            "Trigger → `prompt.md`, `seed.json`",
            "io",
            prompt,
            None,
            True,
            BLANK,
            BLANK,
            "the ask, verbatim" if prompt is not None else "prompt.md not recorded",
        )
    )
    if prompt is None:
        rows.append(_terminal_row(x, arm, "Business Agent", prompt, prompt))
        return tuple(rows)
    if x.preflight is not None:
        rows.append(_preflight_row(x.preflight, trace))

    def gate_passed(node: str, next_artifact: str) -> bool:
        if m.get(next_artifact) is not None:
            return True
        return trace is not None and node in trace.gate_exits

    # The build stage: a run recorded under the Executer role keeps that name and
    # its family; a run whose build stage ran as `developer[integration]` is the Integration pass,
    # counted by its label (its family is `developer`, the children's).
    recorded_executer = trace is not None and trace.model_by_family.get("executer", 0) > 0
    build_name = "Executer" if recorded_executer else "Integration pass"
    build_family = "executer" if recorded_executer else INTEGRATION_LABEL
    build_ran = (
        recorded_executer
        or (trace is not None and trace.model_by_label.get(INTEGRATION_LABEL, 0) > 0)
        or arm.implement_code is True
    )
    dev_name = "Developer fan-out" if x.children or arm.fan_out_developers else "Developer"
    chain: list[tuple[str, str, str, str, str]] = [
        ("2", "agent", "Business Agent", "prompt.md", "requirements.json"),
        ("3", "gate", "req_gate", "requirements.json", "design.json"),
        ("4", "agent", "Solutions-Architect", "requirements.json", "design.json"),
        ("5", "gate", "design_gate", "design.json", "tasks.json"),
        ("6", "agent", dev_name, "design.json", "tasks.json"),
        ("7", "gate", "task_gate", "tasks.json", "status.md"),
        ("8", "agent", build_name, "tasks.json", "status.md"),
        ("9", "io", "run_report", "status.md", "status.md"),
    ]
    families = {
        "Business Agent": "business",
        "Solutions-Architect": "architect_design",
        dev_name: "developer",
        build_name: build_family,
    }
    last_ts: float | None = prompt
    for index, kind, name, opens, closes in chain:
        start, end = m.get(opens), m.get(closes)
        if kind == "agent":
            family = families[name]
            if name == build_name and not build_ran:
                rows.append(
                    Stage(
                        index,
                        build_name,
                        "agent",
                        None,
                        None,
                        False,
                        BLANK,
                        BLANK,
                        "did not run (plan-only run)",
                        role=family,
                    )
                )
                continue
            if end is None:
                rows.append(_terminal_row(x, arm, name, last_ts, None, role=family))
                return tuple(rows)
            models, tools = _calls(trace, family)
            rows.append(
                Stage(
                    index,
                    f"**{name}**",
                    "agent",
                    start,
                    end,
                    False,
                    models,
                    tools,
                    _agent_outcome(x, arm, family),
                    role=family,
                )
            )
            for k, d in enumerate(_dispatches(x, family)):
                rows.append(_dispatch_stage(f"{index}{'abcdefghij'[k % 10]}", d))
            last_ts = end
        elif kind == "gate":
            if not gate_passed(name, closes):
                rows.append(_terminal_row(x, arm, name, last_ts, None))
                return tuple(rows)
            rows.append(
                Stage(
                    index,
                    f"`{name}`",
                    "gate",
                    start,
                    None,
                    True,
                    BLANK,
                    BLANK,
                    _gate_outcome(x, name),
                )
            )
        else:  # run_report
            outcome = "status.md"
            if trace is not None and trace.fulfilment is not None:
                annotated = trace.fulfilment.get("annotated") or []
                outcome += f"; requirements.md re-issued with fulfilment markers ({_range([str(a) for a in annotated])})"
            rows.append(
                Stage(index, "`run_report`", "io", start, None, True, BLANK, BLANK, outcome)
            )
            last_ts = start
    gate = " · ".join(
        p
        for p in (
            arm.gate_summary or "",
            f"moved aside {_moved_aside_cell(arm)}" if arm.moved_aside is not None else "",
            f"recall {_recall(arm.recall)}" if arm.recall is not None else "",
            _regressions(arm) if arm.no_regressions is not None else "",
            f"status {_status(arm)}",
        )
        if p
    )
    rows.append(
        Stage(
            "10",
            "Harness: diff, gate, report",
            "io",
            last_ts,
            arm.finished_at,
            False,
            BLANK,
            BLANK,
            gate,
        )
    )
    return tuple(rows)


#: The labels the test preflight's calls are recorded under, in the order they are looked up.
_PREFLIGHT_LABELS = ("developer[test_preflight]", "executer[test_preflight]")


def _preflight_row(preflight: Mapping[str, Any], trace: TraceSummary | None) -> Stage:
    """The test preflight's row, from the dump's stage data: it runs beside
    Business and the Architect, so the row says `overlapped` - its duration is not a slice of the
    arm's span - and whether it was on the critical path, with the slack between its end and the
    first child's start (`at least` where the roles ran in-process and the slack is a lower
    bound), or why the slack is not known. Kind `sub`: a row of the table, no node of the chart."""
    critical = preflight.get("critical_path")
    critical = critical if isinstance(critical, Mapping) else {}
    slack = critical.get("slack_s")
    if isinstance(slack, (int, float)) and not isinstance(slack, bool):
        bound = "at least " if critical.get("source") == "artifacts" else ""
        path = (
            f"on the critical path: it ended {wall_clock_text(-slack)} after the first child "
            "could start"
            if critical.get("on_critical_path")
            else f"off the critical path, slack {bound}{wall_clock_text(slack)}"
        )
    else:
        reason = critical.get("not_applicable") or NOT_RECORDED
        path = f"slack not recorded: {reason}"
    models = tools = NOT_RECORDED
    if trace is not None:
        models = str(sum(trace.model_by_label.get(label, 0) for label in _PREFLIGHT_LABELS))
        tools = str(sum(trace.tools_by_label.get(label, 0) for label in _PREFLIGHT_LABELS))
    start, end = preflight.get("start_epoch"), preflight.get("end_epoch")
    return Stage(
        "1a",
        "Test preflight (`developer[test_preflight]`)",
        "sub",
        float(start) if isinstance(start, (int, float)) else None,
        float(end) if isinstance(end, (int, float)) else None,
        False,
        models,
        tools,
        f"baseline of the failing tests; overlapped (beside Business and the Architect) · {path}",
        role="developer[test_preflight]",
    )


def _terminal_row(
    x: ArmXRecord,
    arm: ArmRecord,
    in_flight: str,
    start: float | None,
    end: float | None,
    *,
    role: str = "",
) -> Stage:
    """The row that ends a table with no `status.md`: the halt, or the absence of any terminal artifact."""
    halt = x.mtimes.get("HALT.md")
    if x.halt_reason is not None:
        models, tools = _calls(x.trace, role) if role else (BLANK, BLANK)
        return Stage(
            "H",
            f"**HALT** — `{x.halt_reason}`",
            "halt",
            start,
            halt,
            False,
            models,
            tools,
            f"halted during {in_flight}: {x.halt_reason}",
            role=role,
        )
    why = arm.reason or _status(arm)
    return Stage(
        "?",
        "no terminal artifact",
        "halt",
        start,
        arm.finished_at,
        False,
        BLANK,
        BLANK,
        f"neither status.md nor HALT.md; in flight: {in_flight}; journal says {why}",
        role=role,
    )


# --- arm X: the section ----------------------------------------------------------------------------


def _stage_table(rows: Iterable[Stage]) -> list[str]:
    lines = [
        "| # | Stage (node) | Start | End | Duration | Model calls | Tool calls | What came out |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in rows:
        end = BLANK if s.inline else _hms(s.end)
        lines.append(
            f"| {s.index} | {_cell(s.name)} | {_hms(s.start)} | {end} | {s.duration} | "
            f"{_cell(s.model_calls)} | {_cell(s.tool_calls)} | {_cell(s.outcome)} |"
        )
    return lines


def _research_section(x: ArmXRecord) -> list[str]:
    if x.trace is None or not x.trace.research:
        return []
    lines = [
        "### Research",
        "",
        (
            "One block per `dispatch_research` call, from the `research` events. Job durations are the "
            "`elapsed_s` the dispatcher measured; the dispatch's wall clock is its `done` event's. Every "
            "digest is the researcher's own report. `Notes` is the digest's `notes` in characters as the "
            "dispatcher measured it (`notes_chars`, since 24/09/2026; `—` on an older event), flagged "
            "`over budget` where it exceeded the 10,000-token budget - reported, never refused."
        ),
        "",
    ]
    for d in x.trace.research:
        wall = wall_clock_text(d.elapsed_s) if d.elapsed_s is not None else BLANK
        researcher = d.researcher_seconds
        overlap = (
            " · overlap "
            + " / ".join(
                f"{_n(_int(v))} {k}" for k, v in d.overlap.items() if k != "shared_resources"
            )
            if d.overlap
            else ""
        )
        lines += [
            f"#### {d.role} · dispatch {d.dispatch}",
            "",
            (
                f"{_n(d.jobs)} jobs · cap {_width_text(d.cap)} · retries {_n(d.retries)} · timeout "
                f"{_n(_int(d.timeout_s))} s · {_n(d.done)} done · {_n(d.failed)} failed · "
                f"{_n(d.not_started)} not started · wall {wall}"
                + (f" for {wall_clock_text(researcher)} of researcher time" if researcher else "")
                + f" · {d.model_calls} model calls · {d.tool_calls} tool calls "
                f"({d.lorekeeper_calls} Lorekeeper)"
                + overlap
                + (
                    f" · **stopped after job {d.stopped_after}**"
                    if d.stopped
                    else (" · not stopped" if d.stopped is False else "")
                )
            ),
            "",
            "| Job | Status | Attempts | Elapsed | Model calls | Tool calls | Context | Output | Notes | Query (abridged) |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for j in d.job_records:
            elapsed = wall_clock_text(j.elapsed_s) if j.elapsed_s is not None else BLANK
            lines.append(
                f"| {j.job} | {j.status} | {_n(j.attempts)} | {elapsed} | {_n(j.model_calls)} | "
                f"{_n(j.tool_calls)} | {_n(j.context_tokens)} | {_n(j.output_tokens)} | "
                f"{_notes_cell(j)} | {_abridge(j.query)} |"
            )
        if not d.job_records:
            lines.append(f"| {BLANK} | no `job` event recorded | | | | | | | | |")
        lines.append("")
    return lines


def _notes_cell(j: ResearchJob) -> str:
    """The `Notes` cell: `{chars} ch`, plus ` · over budget` when the dispatcher flagged the digest;
    `—` for a `job` event without the measure. Read from the event, never
    re-measured - the flag is the dispatcher's, and the figure is a report, not a verdict."""
    if j.notes_chars is None:
        return BLANK
    return f"{_n(j.notes_chars)} ch" + (" · over budget" if j.notes_over_budget else "")


def _children_section(x: ArmXRecord, arm: ArmRecord) -> list[str]:
    lines = ["### Children", ""]
    if not x.children:
        lines += [
            (
                "One Developer for the whole plan: no `DESIGN_BACKLOG.md` rows and no `developer[S-n]` "
                "labels in the trace."
            ),
            "",
        ]
        return lines
    attempts = _attempts_map(x, arm)
    width = _fan_out_width(_fan_out_record_of(x, arm))
    lines += [
        (
            "From `DESIGN_BACKLOG.md`, each story's `design_tasks/S-n.md` log (minute resolution) and the "
            "`developer[S-n]` labels of the trace. Segments are counted per stage, not per child - a "
            "`segment` event carries the role, not the child's label. A `done` row is the Developer's own "
            "report."
        ),
        "",
        # The width that applied, as the fan-out record carries it: the cap number
        # under `docker`, the word `unbounded` under `agentcore` - never a number computed here.
        *(
            [
                (
                    f"Fan-out {width} - the record's `max_concurrent`: the cap that was applied, or "
                    "`unbounded` where no width slot held a ready story (`agentcore`)."
                ),
                "",
            ]
            if width is not None
            else []
        ),
        (
            "| Story | Title | Priority | Depends on | Attempts | Ran | Duration | Model calls | "
            "Tool calls | Status | Comment | Tool errors |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for c in x.children:
        first, last = c.started, c.ended
        ran = f"{first.time}–{last.time}" if first and last else (first.time if first else BLANK)
        minutes = c.minutes
        duration = f"{minutes} min" if minutes is not None else BLANK
        errors = ", ".join(f"{n} `{tool}`" for tool, n in c.tool_errors) or BLANK
        lines.append(
            f"| {c.story} | {_cell(c.title)} | {c.priority} | {_cell(c.depends)} | {attempts[c.story]} | "
            f"{ran} | {duration} | {c.model_calls} | {c.tool_calls} ({c.lorekeeper_calls} Lorekeeper) | "
            f"{c.status} | {_cell(c.comment)} | {errors} |"
        )
    lines.append("")
    return lines


def _self_report_sentence() -> str:
    return (
        "**Recorded, never verified.** Every `done` row, every tick, every digest and every build line "
        "is a self-report - the Developer's, the researcher's, the integration pass's; nothing in this document "
        "verifies that any of the work happened."
    )


def _arm_x_failures(x: ArmXRecord, arm: ArmRecord) -> list[str]:
    items: list[str] = []
    trace = x.trace
    if trace is not None:
        for f in trace.failures:
            kind = (
                "refused by the validator"
                if f.first_error.startswith("Validation failed")
                else "failed"
            )
            labels = ", ".join(f"`{lbl}` ×{n}" for lbl, n in f.by_label)
            items.append(
                f"`{f.tool}` returned `ok: false` {f.count}× under `{f.family}` ({labels}) — {kind}; "
                f"first error: {_first_line(f.first_error) or NOT_RECORDED}"
            )
        for da in trace.developer_attempts:
            items.append(
                f"Developer child `{da.story}` attempt {_n(da.attempt)} of {_n(da.of)} failed — "
                f"{_first_line(da.error) or NOT_RECORDED}; a fresh agent took the next attempt"
            )
        for d in trace.research:
            for ra in d.attempts:
                elapsed = (
                    f" after {wall_clock_text(ra.elapsed_s)}" if ra.elapsed_s is not None else ""
                )
                items.append(
                    f"Research job {ra.job} ({d.role}, dispatch {d.dispatch}) attempt "
                    f"{_n(ra.attempt)} of {_n(ra.of_attempts)} failed{elapsed} — "
                    f"{_first_line(ra.error) or NOT_RECORDED}"
                )
            for j in d.job_records:
                if j.status != "done":
                    items.append(
                        f"Research job {j.job} ({d.role}, dispatch {d.dispatch}) ended `{j.status}`"
                        + (f" — {_first_line(j.why)}" if j.why else "")
                    )
            if d.stopped:
                items.append(
                    f"Research dispatch {d.dispatch} ({d.role}) **stopped** after job {d.stopped_after}: "
                    "the remaining jobs never started"
                )
        fanout = trace.fanout or {}
        if fanout.get("stopped") is True or arm.developer_fan_out.get("stopped") is True:
            failed = fanout.get("failed") or arm.developer_fan_out.get("failed") or []
            items.append(
                "Developer fan-out **stopped** after the first terminal failure"
                + (f" (failed: {', '.join(map(str, failed))})" if failed else "")
                + "; the stories after it were not started"
            )
    if x.halt_reason is not None:
        items.append(f"**HALT** — `{x.halt_reason}` (`HALT.md`); the graph wrote no `status.md`")
    if arm.status not in (None, "ok"):
        items.append(
            f"Journal status `{arm.status}`"
            + (f": {_first_line(arm.reason)}" if arm.reason else "")
        )
    if arm.denied_tool_calls:
        items.append(f"{arm.denied_tool_calls} tool calls denied by the guardrail")
    if trace is None:
        items.append("`trace.jsonl` not recorded: no per-role counts, no research, no tool results")
    for name in x.missing:
        if name != "trace.jsonl":
            items.append(f"`{name}` not recorded")
    lines = ["### Failures and stalls", ""]
    if items:
        lines += [f"{i}. {text}" for i, text in enumerate(items, 1)]
    else:
        lines.append(
            "Nothing in the record: no refused tool result, no retried attempt, no stopped dispatch or "
            "fan-out, no halt, no denied call."
        )
    lines += ["", _self_report_sentence(), ""]
    return lines


def _arm_x_section(arm: ArmRecord, inv: FlowInventory) -> list[str]:
    x = arm.x
    lines = [f"## Arm {arm.letter} — {_status(arm)} in {_wall(arm)}", ""]
    if x is None or x.aa_run_dir is None:
        lines += [
            (
                f"_Arm X's `aa-runs/` directory is {NOT_RECORDED}: no stage, research or child "
                "table can be computed; the harness figures are in the header._"
            ),
            "",
        ]
        return lines
    lines += [
        f"Record: `{x.aa_run_dir}` · pipeline wall clock {_wall(arm)} · arm span "
        f"{_hms(arm.started_at)} → {_hms(arm.finished_at)} ({_span(arm.started_at, arm.finished_at)})"
        + (f" · implementing code: {_yes_no(arm.implement_code)}")
        + (f" · fan-out: {_yes_no(arm.fan_out_developers)}"),
        "",
        "### Stages",
        "",
    ]
    if arm.trials > 1:
        lines += [
            (
                f"_Trial {arm.trial} of {arm.trials}: the arm's last journalled trial, the one the "
                "facts dump's single-trial keys read (`x.trial`); every trial's record is under "
                "`trials.x` of the dump._"
            ),
            "",
        ]
    lines += _stage_table(stages(x, arm, inv))
    lines.append("")
    lines += _research_section(x)
    lines += _children_section(x, arm)
    lines += _arm_x_failures(x, arm)
    return lines


# --- an agent arm: the section ---------------------------------------------------------------------


def _agent_session(arm: ArmRecord, toolchain: str = "maven") -> list[str]:
    a = arm.agent
    assert a is not None
    tools = a.tools or {}
    raw_tools = tools.get("by_tool")
    by_tool: Mapping[str, Any] = raw_tools if isinstance(raw_tools, Mapping) else {}
    top = sorted(by_tool.items(), key=lambda kv: (-int(kv[1]), kv[0]))[:10]
    raw_servers = tools.get("by_server")
    by_server: Mapping[str, Any] = raw_servers if isinstance(raw_servers, Mapping) else {}
    servers = ", ".join(
        f"{name}×{sum(int(v) for v in calls.values())}"
        for name, calls in sorted(by_server.items())
        if isinstance(calls, Mapping) and calls
    )
    if a.tools is None:
        first = hooks = NOT_RECORDED
    else:
        lk_first = tools.get("lorekeeper_first")
        if lk_first is None:
            first = "n/a (not granted)" if tools.get("lorekeeper_denied") else NOT_RECORDED
        else:
            first = "yes" if lk_first else "no"
        hooks = _n(_int(tools.get("hook_injections")))
    duration = (
        wall_clock_text(a.duration_ms / 1000.0) if a.duration_ms is not None else NOT_RECORDED
    )
    lines = [
        "### Session",
        "",
        "| Step | Value |",
        "|---|---|",
        f"| Session start | {_hms(arm.started_at)} (orchestration `started_at`) |",
        f"| Session end | {_hms(a.stream_mtime)} (the stream's mtime) |",
        f"| Duration | {duration} (`result.duration_ms`) · arm span {_span(arm.started_at, arm.finished_at)} · journal {_wall(arm)} |",
        f"| Turns | {_n(a.num_turns if a.num_turns is not None else arm.turns)} |",
        f"| Tool calls | {_n(arm.tool_calls)}"
        + (" · " + ", ".join(f"{n}×{c}" for n, c in top) if top else "")
        + " |",
        f"| MCP servers | {servers or NOT_RECORDED} |",
        f"| Lorekeeper first | {first} |",
        f"| Read boundary | {arm.read_boundary or NOT_RECORDED} |",
        f"| Denied calls | {_denied_cell(arm)} |",
        (
            f"| {REPORT_KIND_LABELS.get(toolchain, 'Surefire')} reports moved aside | "
            f"{_moved_aside_cell(arm)} |"
        ),
        f"| Hook injections | {hooks} |",
        f"| Cost | {_money(a.total_cost_usd if a.total_cost_usd is not None else arm.cost_usd)} |",
        f"| Billed tokens | {_n(arm.billed_tokens)} |",
        f"| Files changed | {_n(len(a.diff_files)) if a.diff_files is not None else NOT_RECORDED} |",
        f"| Recall | {_recall(arm.recall)} |",
        f"| Regressions | {_regressions(arm)}"
        + (f" ({arm.gate_summary})" if arm.gate_summary else "")
        + " |",
        "",
    ]
    return lines


def _moved_aside_of(score: Any) -> dict[str, Any] | None:
    """`score.detail["gate"]["moved_aside"]` as a dict, else `None` (no such key, no gate, a failed rename)."""
    detail = getattr(score, "detail", None) if score is not None else None
    gate = detail.get("gate") if isinstance(detail, Mapping) else None
    moved = gate.get("moved_aside") if isinstance(gate, Mapping) else None
    return dict(moved) if isinstance(moved, Mapping) else None


def _moved_aside_cell(arm: ArmRecord) -> str:
    """The `Surefire reports moved aside` cell: `k reports in n modules`, `0`, or
    `not recorded` when the journal cannot say."""
    moved = arm.moved_aside
    if moved is None:
        return NOT_RECORDED
    modules = _int(moved.get("modules")) or 0
    reports = _int(moved.get("reports")) or 0
    if modules == 0 and reports == 0:
        return "0"
    return f"{reports} reports in {modules} modules"


def _denial_split(arm: ArmRecord) -> str:
    """` (read_block r · approval a)` from `denial_causes`, or `""` when the journal
    cannot say - the two causes that are the CLI's permission layer, in the order the report states them.
    """
    causes = arm.denial_causes
    if not causes:
        return ""
    return f" (read_block {_n(causes.get('read_block'))} · approval {_n(causes.get('approval'))})"


def _denied_cell(arm: ArmRecord) -> str:
    """The `Denied calls` cell: the CLI's count, the split by cause, and the tool failures that are not
    denials - `3 (read_block 2 · approval 1) · tool failures 2` - or the bare count on a journal without causes.
    """
    cell = _n(arm.denied_tool_calls)
    causes = arm.denial_causes
    if not causes:
        return cell
    return f"{cell}{_denial_split(arm)} · tool failures {_n(causes.get('tool_failure'))}"


def _agent_failures(arm: ArmRecord) -> list[str]:
    a = arm.agent
    assert a is not None
    items: list[str] = []
    if a.is_error is True:
        items.append("the stream's `result` event reads `is_error: true`")
    if arm.denied_tool_calls:
        items.append(
            f"{arm.denied_tool_calls} tool calls denied by the permission layer{_denial_split(arm)}"
        )
    hooks = _int((a.tools or {}).get("hook_injections"))
    if hooks:
        items.append(
            f"{hooks} hook injections: an operator hook spoke into the arm's context (the trial is an "
            "`error` for it)"
        )
    if arm.status not in (None, "ok"):
        items.append(
            f"Journal status `{arm.status}`"
            + (f": {_first_line(arm.reason)}" if arm.reason else "")
        )
    if arm.no_regressions is False:
        items.append(
            "the gate did not pass"
            + (
                f": {', '.join(arm.regressions)}"
                if arm.regressions
                else " (ran, compiled or clean: no)"
            )
        )
    for name in a.missing:
        items.append(f"`{name}` not recorded")
    lines = ["### Failures and stalls", ""]
    if items:
        lines += [f"{i}. {text}" for i, text in enumerate(items, 1)]
    else:
        lines.append("Nothing in the record: `is_error: false`, no denied call, no hook injection.")
    lines += [
        "",
        (
            "**Recorded, never verified.** The session's own final message is the agent's self-report; "
            "the diff and the gate verdict are the evidence. Per-tool timing is read from the stream's "
            "per-event `timestamp` for the gantt's Activity bars (26/09/2026, AA-229) and claimed nowhere else."
        ),
        "",
    ]
    return lines


def _agent_section(arm: ArmRecord, inv: FlowInventory | None = None) -> list[str]:
    lines = [f"## Arm {arm.letter} — {_status(arm)} in {_wall(arm)}", ""]
    if arm.agent is None:
        lines += [f"_{NOT_RECORDED}_", ""]
        return lines
    lines += _agent_session(arm, inv.toolchain if inv is not None else "maven")
    lines += _agent_failures(arm)
    return lines


# --- the charts ------------------------------------------------------------------------------------


def _escape(text: str) -> str:
    """A mermaid label: quotes, angle brackets and semicolons as entity codes so no label can break the fence."""
    return (
        text.replace("#", "#35;")
        .replace('"', "#quot;")
        .replace("<", "#lt;")
        .replace(">", "#gt;")
        .replace(";", "#59;")
    )


def _label(*lines: str) -> str:
    return "<br/>".join(_escape(ln.replace("; ", " · ")) for ln in lines if ln)


def _node_id(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", text)


_CLASS_DEFS = (
    "    classDef agent fill:#dbeafe,stroke:#1d4ed8,color:#111;",
    "    classDef gate fill:#fef3c7,stroke:#b45309,color:#111;",
    "    classDef child fill:#dcfce7,stroke:#15803d,color:#111;",
    "    classDef io fill:#f3f4f6,stroke:#6b7280,color:#111;",
)


def _stage_span_text(s: Stage) -> str:
    if s.inline:
        return _hms(s.start)
    return f"{_hms(s.start)} → {_hms(s.end)} · {s.duration}"


def _arm_x_chart(arm: ArmRecord, inv: FlowInventory) -> list[str]:
    x = arm.x
    out = ["```mermaid", "flowchart TD"]
    if x is None or x.aa_run_dir is None:
        out += [
            f'    N["Arm X · {_escape(NOT_RECORDED)}<br/>{_escape(_status(arm))}"]:::io',
            *_CLASS_DEFS,
            "```",
        ]
        return out
    chain: list[str] = []
    for s in stages(x, arm, inv):
        if s.kind == "sub":
            continue  # rendered inside its role's subgraph below
        if s.kind == "io" and s.index == "0":
            continue  # the preflight is the harness's, not a step of the graph
        if s.kind == "agent":
            nid = _node_id(s.role or s.name)
            title = f"{s.name.strip('*')} · {_stage_span_text(s)}"
            calls = f"{s.model_calls} model calls · {s.tool_calls} tool calls"
            dispatches = _dispatches(x, s.role)
            if s.role == "developer" and x.children:
                attempts = _attempts_map(x, arm)
                out.append(f'    subgraph {nid}["{_escape(title)}"]')
                out.append("        direction TB")
                for c in x.children:
                    first, last = c.started, c.ended
                    ran = f"{first.time} → {last.time}" if first and last else BLANK
                    minutes = c.minutes
                    out.append(
                        f'        {_node_id(c.story)}["'
                        + _label(
                            f"{c.story} {c.priority} {c.title}" if c.title != BLANK else c.story,
                            f"{ran} · {minutes} min" if minutes is not None else ran,
                            f"{c.model_calls} model calls · {c.tool_calls} tool calls · "
                            f"attempts {attempts[c.story]} · {c.status}",
                        )
                        + '"]:::child'
                    )
                out.append("    end")
            elif dispatches:
                out.append(f'    subgraph {nid}["{_escape(title)}"]')
                out.append("        direction TB")
                own = f'        {nid}_own["{_label(s.name.strip("*"), calls)}"]:::agent'
                out.append(own)
                previous = f"{nid}_own"
                for d in dispatches:
                    did = f"{nid}_dispatch{d.dispatch}"
                    wall = wall_clock_text(d.elapsed_s) if d.elapsed_s is not None else BLANK
                    out.append(
                        f'        {did}["'
                        + _label(
                            f"dispatch_research {d.dispatch} · {_n(d.jobs)} jobs · "
                            f"cap {_width_text(d.cap)}",
                            f"{wall} wall · {_n(d.done)} done · {_n(d.failed)} failed",
                            f"{d.model_calls} model calls · {d.tool_calls} tool calls",
                        )
                        + '"]:::child'
                    )
                    out.append(f"        {previous} --> {did}")
                    previous = did
                out.append("    end")
            else:
                out.append(
                    f'    {nid}["{_label(s.name.strip("*"), _stage_span_text(s), calls, s.outcome)}"]:::agent'
                )
            chain.append(nid)
        elif s.kind == "gate":
            nid = _node_id(s.name.strip("`"))
            out.append(
                f'    {nid}{{"{_label(s.name.strip("`"), _hms(s.start), s.outcome)}"}}:::gate'
            )
            chain.append(nid)
        elif s.kind == "halt":
            nid = "HALT"
            out.append(
                f'    {nid}["{_label("HALT — " + (x.halt_reason or NOT_RECORDED), _stage_span_text(s), s.outcome)}"]:::gate'
            )
            chain.append(nid)
        else:  # io: trigger, run_report, harness
            nid = _node_id(s.name.strip("`").split(" ")[0]) if s.index != "1" else "T"
            if s.index == "1":
                out.append(
                    f'    T["{_label("Trigger: prompt.md + seed.json", _hms(s.start))}"]:::io'
                )
            elif s.index == "9":
                nid = "RR"
                out.append(f'    RR["{_label("run_report", _hms(s.start), s.outcome)}"]:::io')
            else:
                nid = "H"
                out.append(
                    f'    H["{_label("Harness: diff · gate · report", _stage_span_text(s), s.outcome)}"]:::io'
                )
            chain.append(nid)
    if chain:
        out.append("")
        out.append("    " + " --> ".join(chain))
    out += ["", *_CLASS_DEFS, "```"]
    return out


def _agent_chart(arm: ArmRecord) -> list[str]:
    a = arm.agent
    out = ["```mermaid", "flowchart TD"]
    if a is None:
        out += [f'    N["Arm {arm.letter} · {_escape(NOT_RECORDED)}"]:::io', *_CLASS_DEFS, "```"]
        return out
    duration = wall_clock_text(a.duration_ms / 1000.0) if a.duration_ms is not None else BLANK
    turns = _n(a.num_turns if a.num_turns is not None else arm.turns)
    files = _plural(len(a.diff_files), "file") if a.diff_files is not None else NOT_RECORDED
    out += [
        f'    P["{_label("Prompt", _hms(arm.started_at))}"]:::io',
        f'    S["{_label("Claude Code session", f"{_hms(arm.started_at)} → {_hms(a.stream_mtime)} · {duration}", f"{turns} turns · {_n(arm.tool_calls)} tool calls · {_money(a.total_cost_usd if a.total_cost_usd is not None else arm.cost_usd)}")}"]:::agent',
        f'    D["{_label(f"diff-{arm.arm}-{arm.trial or 1}.patch", files)}"]:::io',
        f'    G{{"{_label("Harness gate", f"{_hms(a.stream_mtime)} → {_hms(arm.finished_at)} · {_span(a.stream_mtime, arm.finished_at)}", f"recall {_recall(arm.recall)} · {_regressions(arm)} · {_status(arm)}")}"}}:::gate',
        "",
        "    P --> S --> D --> G",
        "",
        *_CLASS_DEFS,
        "```",
    ]
    return out


# --- the gantt -------------------------------------------------------------------------------------

#: The init directive every gantt opens with: the four colours the legend names. `taskBkgColor` is
#: an untagged bar (blue), `doneTaskBkgColor` a `done` bar (green), `activeTaskBkgColor` an `active`
#: bar (amber), `critBkgColor` a `crit` bar (red).
GANTT_INIT = (
    "%%{init: {'theme': 'base', 'themeVariables': {'taskBkgColor': '#4C78A8', "
    "'taskBorderColor': '#2F4B7C', 'doneTaskBkgColor': '#59A14F', 'doneTaskBorderColor': '#2E6B27', "
    "'activeTaskBkgColor': '#F2A93B', 'activeTaskBorderColor': '#B8791A', 'critBkgColor': '#E15759', "
    "'critBorderColor': '#A62E30', 'critBkgColor2': '#E15759', 'taskTextColor': '#FFFFFF', "
    "'taskTextDarkColor': '#000000'}}}%%"
)
GANTT_DATE_FORMAT = "YYYY-MM-DD HH:mm"
#: The legend under every gantt: colour, tag, meaning. Every bar is a fact of the record; a `done`
#: story or stage is the pipeline's own self-report and verifies nothing.
GANTT_LEGEND: tuple[tuple[str, str, str], ...] = (
    ("`#4C78A8` blue", "*(none)*", "a stage or step bounded by the record"),
    (
        "`#59A14F` green",
        "`done`",
        "a story or stage the record marks complete — a self-report, never verified",
    ),
    (
        "`#F2A93B` amber",
        "`active`",
        "a partial story (ticks < tasks) or a step still running when the record ends",
    ),
    (
        "`#E15759` red",
        "`crit`",
        (
            "a failed or refused attempt, a retried segment, a halt, an `is_error` result, an "
            "expired-credential mark"
        ),
    ),
    ("◆", "`milestone`", "a gate verdict or the harness's scoring point"),
)
_STORY_TICKS = re.compile(r"(?P<done>\d+)/(?P<total>\d+) tasks ticked")


def _gantt_time(ts: float) -> str:
    return datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%d %H:%M")


def _gantt_minutes(start: float, end: float) -> int:
    return max(1, math.ceil((end - start) / 60.0)) if end > start else 1


def _gantt_label(text: str) -> str:
    """A gantt task label: the colon is mermaid's separator and `#`/`;` open a comment or end a line."""
    return re.sub(
        r"\s+", " ", text.replace(":", " -").replace(";", ",").replace("#", "no. ")
    ).strip()


def _gantt_task(label: str, start: float, end: float | None, *tags: str) -> str:
    prefix = "".join(f"{tag}, " for tag in tags)
    if end is None:
        return f"    {_gantt_label(label)} :{prefix}{_gantt_time(start)}, 1m"
    return f"    {_gantt_label(label)} :{prefix}{_gantt_time(start)}, {_gantt_minutes(start, end)}m"


def _gantt_milestone(label: str, ts: float) -> str:
    return f"    {_gantt_label(label)} :milestone, {_gantt_time(ts)}, 0m"


def _gantt_head(arm: ArmRecord, inv: FlowInventory) -> list[str]:
    return [
        "```mermaid",
        GANTT_INIT,
        "gantt",
        f"    title arm {arm.letter} — {inv.run_id} (UTC)",
        f"    dateFormat {GANTT_DATE_FORMAT}",
        "    axisFormat %H:%M",
    ]


def _legend_lines(source_sentence: str) -> list[str]:
    lines = ["| Colour | Tag | Means |", "|---|---|---|"]
    lines += [f"| {colour} | {tag} | {means} |" for colour, tag, means in GANTT_LEGEND]
    lines += ["", f"Where the times come from: {source_sentence}"]
    return lines


def _story_bars(c: Child) -> list[str]:
    """One bar per attempt that was refused (`crit`), then the story's own bar."""
    entries = [e for e in c.log if e.minute is not None]
    if not entries:
        return []
    bars: list[str] = []
    open_at: float | None = None
    attempt = 0
    story_start: float | None = None
    for e in entries:
        ts = float(e.minute or 0) * 60.0
        if e.status == "started":
            if "failed" in e.text.lower() and open_at is not None:
                bars.append(
                    _gantt_task(f"{c.story} attempt {attempt} (refused)", open_at, ts, "crit")
                )
                open_at = None
                continue
            attempt += 1
            open_at = ts
            story_start = ts
        elif e.status in ("done", "error"):
            start = open_at if open_at is not None else story_start
            if start is None:
                start = ts
            ticks = _STORY_TICKS.search(c.comment or "")
            tags: tuple[str, ...]
            suffix = ""
            if e.status == "error" or c.status == "error":
                tags = ("crit",)
            elif ticks and int(ticks["done"]) < int(ticks["total"]):
                tags, suffix = ("active",), " (partial)"
            else:
                tags = ("done",)
            if attempt > 1:
                suffix = " (retried)" + suffix
            bars.append(_gantt_task(f"{c.story}{suffix}", start, ts, *tags))
            open_at = None
    if open_at is not None:  # still running when the record ends
        end = max(open_at + 60.0, float(entries[-1].minute or 0) * 60.0)
        bars.append(_gantt_task(f"{c.story} (running)", open_at, end, "active"))
    return bars


def _arm_x_gantt(arm: ArmRecord, inv: FlowInventory) -> list[str]:
    x = arm.x
    out = _gantt_head(arm, inv)
    if x is None or x.aa_run_dir is None:
        out += [
            "    section Roles",
            _gantt_task(f"Arm X · {NOT_RECORDED}", inv.started_at or 0.0, arm.finished_at),
            "```",
            "",
        ]
        out += _legend_lines("no `aa-runs/` record; the one bar is the harness's own span.")
        return out
    rows = stages(x, arm, inv)
    role_start: dict[str, float] = {}
    roles: list[str] = []
    for s in rows:
        if s.kind == "agent" and s.start is not None:
            role_start[s.role] = s.start
            if s.end is None:
                continue
            roles.append(_gantt_task(s.name.strip("*"), s.start, s.end, "done"))
        elif s.kind == "gate" and s.start is not None:
            roles.append(_gantt_milestone(s.name.strip("`"), s.start))
        elif s.kind == "halt" and s.start is not None:
            roles.append(
                _gantt_task(f"HALT — {x.halt_reason or NOT_RECORDED}", s.start, s.end, "crit")
            )
        elif s.kind == "io" and s.index == "10" and s.start is not None:
            roles.append(_gantt_task("Harness gate + scoring", s.start, s.end))
    if roles:
        out += ["    section Roles", *roles]
    research: list[str] = []
    if x.trace is not None:
        for d in x.trace.research:
            start = role_start.get(d.role)
            if start is None or d.elapsed_s is None:
                continue
            research.append(
                _gantt_task(
                    f"{d.role} dispatch ({_n(d.jobs)} jobs, cap {_width_text(d.cap)})",
                    start,
                    start + d.elapsed_s,
                )
            )
    if research:
        out += ["    section Research", *research]
    p0 = [bar for c in x.children if c.priority == "P0" for bar in _story_bars(c)]
    waves = [bar for c in x.children if c.priority != "P0" for bar in _story_bars(c)]
    if p0:
        out += ["    section P0 chain", *p0]
    if waves:
        out += ["    section P1/P2 waves", *waves]
    out += ["```", ""]
    out += _legend_lines(
        "stage boundaries are artifact mtimes (second resolution), story bars are the "
        "`started`/`done` minutes in `DESIGN_BACKLOG.md` and `design_tasks/S-n.md`, a research "
        "dispatch bar starts at its role's start and lasts the dispatcher's measured `elapsed_s` "
        "(`trace.jsonl` has no clock), gate diamonds sit at the artifact each gate wrote, and the "
        "harness bar ends at the arm's `finished_at`."
    )
    return out


def _agent_gantt(arm: ArmRecord, inv: FlowInventory) -> list[str]:
    a = arm.agent
    out = _gantt_head(arm, inv)
    if a is None:
        out += [
            "    section Session",
            _gantt_task(
                f"Arm {arm.letter} · {NOT_RECORDED}",
                arm.started_at or inv.started_at or 0.0,
                arm.finished_at,
            ),
            "```",
            "",
        ]
        out += _legend_lines("no stream was recorded; the one bar is the harness's own span.")
        return out
    clock = a.first_ts is not None
    start = a.first_ts if a.first_ts is not None else arm.started_at
    end = a.result_ts if a.result_ts is not None else a.stream_mtime
    out.append("    section Session")
    if start is not None:
        out.append(
            _gantt_task("Claude Code session", start, end, *(("crit",) if a.is_error else ()))
        )
    if a.activity:
        out.append("    section Activity")
        for run in a.activity:
            out.append(
                _gantt_task(
                    f"{run.kind} ×{run.calls}",
                    run.start_ts,
                    run.end_ts,
                    *(("crit",) if run.errored else ()),
                )
            )
    gate_start = end if end is not None else arm.started_at
    if gate_start is not None:
        out.append("    section Gate")
        out.append(_gantt_task("Harness gate + scoring", gate_start, arm.finished_at))
        if arm.finished_at is not None:
            out.append(_gantt_milestone(f"Verdict {_status(arm)}", arm.finished_at))
    out += ["```", ""]
    if clock:
        sentence = (
            "the session and every Activity bar are the stream's per-event `timestamp` (the first "
            "event, each `tool_use` block, the `result` event); the gate bar runs from the `result` "
            "event to the arm's `finished_at` in `orchestration.json`."
        )
    else:
        sentence = (
            "the stream records no per-event timestamp, so there is no Activity section; the session "
            "bar is the harness's `started_at` to the stream file's mtime, and the gate bar ends at "
            "the arm's `finished_at`."
        )
    out += _legend_lines(sentence)
    return out


def _gantt_block(arm: ArmRecord, inv: FlowInventory) -> list[str]:
    return _arm_x_gantt(arm, inv) if arm.arm == "x" else _agent_gantt(arm, inv)


# --- the document ----------------------------------------------------------------------------------


def _result_line(arm: ArmRecord) -> str:
    return (
        f"**Arm {arm.letter}:** {_status(arm)} in {_wall(arm)} · cost {_money(arm.cost_usd)}"
        + (" (Bedrock, not provider-priced)" if arm.arm == "x" and arm.cost_usd is None else "")
        + (
            f" · Bedrock ${arm.bedrock_cost_usd:.4f}"
            + (f" ({arm.pricing_source})" if arm.pricing_source else "")
            if arm.bedrock_cost_usd is not None
            else ""
        )
        + f" · {_n(arm.billed_tokens)} billed tokens · {_n(arm.turns)} model calls · "
        f"{_n(arm.tool_calls)} tool calls · recall {_recall(arm.recall)} · {_regressions(arm)} · "
        f"complete {_complete(arm.complete)}"
        # Which snapshot seeded the arm - two documents on different snapshots
        # read as such; `unset` when the row carries none.
        + (
            f" · cache {arm.cache_baseline_digest[:12]}"
            if arm.cache_baseline_digest
            else " · cache unset"
        )
        + (f" · reason: {_first_line(arm.reason)}" if arm.reason else "")
    )


def _how_to_read() -> list[str]:
    return [
        "## How to read the durations",
        "",
        (
            "- **Stage boundaries (arm X)** are the mtimes of the artifacts each gate writes, second "
            "resolution: `prompt.md` opens the Business Agent; `requirements.json`, `design.json` and "
            "`tasks.json` close the stage before each; `status.md` (or `HALT.md`) closes the graph; the "
            "arm's `finished_at` in `orchestration.json` closes the harness gate; `run-meta.json`'s "
            "`started_at` opens the preflight. A gate is *in-line*: it runs at the timestamp of the "
            "artifact it wrote."
        ),
        (
            "- **Story (child) durations** are the `started`/`done` entries the dispatcher wrote into "
            "`DESIGN_BACKLOG.md` and `design_tasks/S-n.md`, minute resolution."
        ),
        (
            "- **Research job durations** are the `elapsed_s` the dispatcher measured per job "
            "(`research`/`job` events); a dispatch's wall clock is its `done` event's `elapsed_s`. A "
            "`research` event from before 23/09/2026 carries no `role` and is the Architect's. A job's "
            "**Notes** cell is the `notes_chars` the dispatcher measured on the accepted digest and its "
            "`notes_over_budget` flag against the 10,000-token budget (24/09/2026, *Research notes "
            "measured, not refused*); an event without the key reads `—`."
        ),
        (
            "- **An agent arm's steps** are the harness's own span (`orchestration.json`) and the "
            "stream's `result` event (`duration_ms`, `num_turns`, `total_cost_usd`, `is_error`); the "
            "stream file's mtime ends the session; what remains before `finished_at` is diff and gate. "
            "Since 26/09/2026 (AA-229) the stream's per-event `timestamp` is read for the gantt's Session and "
            "Activity bars; before that day no per-tool timing was claimed."
        ),
        (
            "- **`trace.jsonl` has no clock**, so no per-call duration is claimed anywhere. Call counts are "
            "per role *family*: a fan-out child `developer[S-n]` and a researcher `<role>[research-j.a]` "
            "fold to their role, and a `segment` event carries the role, not the child's label."
        ),
        "- A `—` is a value the record does not hold; nothing here is estimated. Times are UTC.",
        "",
    ]


def _inner_sandbox_segment(note: str | None, decision: str | None) -> str:
    """The `**Run:**` header's inner-sandbox segment:
    ` · inner sandbox unavailable (declined <date>)` when run-meta carries the measured
    reading and a `declined …` decision, ` · inner sandbox <reading>` when it carries the reading
    alone (no decision, or `ok`/`unmeasured`, whose decision adds nothing), `""` when the meta
    has neither - nothing is claimed that the record does not hold. The reading is the note's first
    word (`ok`, `unavailable`, `unmeasured`); bubblewrap's reason stays in run-meta."""
    if not note:
        return ""
    reading = note.split(":", 1)[0].strip()
    if decision and decision.startswith("declined"):
        date = decision.removeprefix("declined").strip().split(" ", 1)[0]
        return f" · inner sandbox {reading} (declined {date})"
    return f" · inner sandbox {reading}"


def render(inventory: FlowInventory) -> str:
    """The document, pure over `inventory`: no I/O, no clock."""
    inv = inventory
    lines = [f"# Flow of `{inv.run_id}`", ""]
    arms = ", ".join(a.letter for a in inv.arms) or NOT_RECORDED
    lines.append(
        f"**Run:** `{inv.run_id}` · task `{inv.task or NOT_RECORDED}` · arms {arms} · model "
        f"`{inv.model or NOT_RECORDED}` · harness start {_date(inv.started_at)} {_hms(inv.started_at)} UTC"
        + (f" · journal closed {_hms(inv.journal_end)}" if inv.journal_end is not None else "")
        + _inner_sandbox_segment(inv.inner_sandbox, inv.inner_sandbox_decision)
        + f" · run directory `{inv.run_dir}`"
    )
    for arm in inv.arms:
        lines.append(_result_line(arm))
    if not inv.arms:
        lines.append(
            f"**Arms:** {NOT_RECORDED} — no arm in run-meta, orchestration or the journal."
        )
    if inv.missing:
        lines.append(
            "**Not recorded:** "
            + ", ".join(f"`{name}`" for name in inv.missing)
            + " — the cells that depend on them read `—`."
        )
    lines.append("")
    lines += _how_to_read()
    for arm in inv.arms:
        lines += _arm_x_section(arm, inv) if arm.arm == "x" else _agent_section(arm, inv)
    lines += ["## Flow charts", ""]
    if not inv.arms:
        lines += [f"_{NOT_RECORDED}: no arm to chart._", ""]
    for arm in inv.arms:
        lines.append(f"**Arm {arm.letter}**")
        lines.append("")
        lines += _arm_x_chart(arm, inv) if arm.arm == "x" else _agent_chart(arm)
        lines.append("")
        lines += _gantt_block(arm, inv)
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def write_flow(run_dir: Path, *, out: Path | None = None) -> Path:
    """Write the document for `run_dir`; never raises, and the file exists after every call that can write."""
    target = Path(out) if out is not None else Path(run_dir) / FLOW_NAME
    try:
        text = render(collect(Path(run_dir)))
    except Exception as exc:  # noqa: BLE001 - the document must exist whatever the record holds
        text = (
            f"# Flow of `{Path(run_dir).name}`\n\n"
            f"**not recorded** — {type(exc).__name__}: {exc}\n"
        )
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    except OSError as exc:
        print(f"abx_flow: could not write {target}: {exc}", file=sys.stderr)
    return target


def main(argv: Sequence[str] | None = None) -> int:
    """`python -m autonomous_agent.harness.abx_flow --run-dir DIR [--out PATH]`: 0, or 2 when DIR is not a directory."""
    parser = argparse.ArgumentParser(
        prog="python -m autonomous_agent.harness.abx_flow",
        description=f"Render a benchmark run directory's flow document ({FLOW_NAME}).",
    )
    parser.add_argument(
        "--run-dir", required=True, type=Path, help="a run directory (<runs directory>/<id>)"
    )
    parser.add_argument(
        "--out", type=Path, default=None, help=f"where to write (default: <run-dir>/{FLOW_NAME})"
    )
    args = parser.parse_args(argv)
    if not args.run_dir.is_dir():
        print(f"abx_flow: run directory does not exist: {args.run_dir}", file=sys.stderr)
        return 2
    path = write_flow(args.run_dir, out=args.out)
    print(f"flow: {path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
