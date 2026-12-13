"""Gantts by script - the four FLOW gantts rendered from the run record.

`python -m autonomous_agent.harness.flow_gantt <run-dir> [--only harness|x|a|b] [--into <flow-file>]` renders
**Gantt - Harness**, **Gantt — arm X**, **Gantt — arm A** and **Gantt — arm B** as mermaid blocks,
each followed by the colour legend table and a `Times:` paragraph naming the source file of every
section. Without `--into` the blocks are printed (each under its heading, paste-ready); with
`--into` they replace the body of the matching `## Gantt …` section of the FLOW file and leave
every other byte of it alone (`splice`).

Sources - only timestamped ones, never the trace's untimestamped sub-stages:

* the harness gantt reads `harness-activity.jsonl` through `autonomous_agent.harness.activity_log` (`spans` pairs
  the `start`/`end` events; a `mark` or a lone `end` is a milestone, an unpaired `start` is drawn to
  the last event and labelled `(open)`); a run with no activity log falls back to the
  record for its arm sections (the stream's first and `result` timestamps for A/B, the container
  record and `status.md` for X, `finished_at` for the gate) and says so in its Times paragraph;
* the arm-X gantt reads `flow_facts.collect`'s `x.containers` (one bar per container, sections
  Roles / Business research / Architect research / Children) whatever its `source` —
  `containers.jsonl` on docker, `launches.jsonl` on AgentCore; every sentence that names the
  source names the one read —, the artifact mtimes and the shared
  hand-off pages' mtimes as milestones, and the surefire reports the gate moved aside as the
  Integration pass bar;
* the agent-arm gantts read the stream timeline: the session span, one bar per tool call with
  consecutive calls of one tool merged when they start under `MERGE_WINDOW_S` apart, the `result`
  milestone.

Rules the renderer enforces and
`lint_block` checks on any rendered text: `dateFormat YYYY-MM-DD HH:mm:ss` and `axisFormat %H:%M`;
every bar starts at its recorded second (UTC, no minute padding) and lasts its recorded whole
seconds, minimum `1s`, milestones `0s`; no label contains `:`, `#`, `;` or a newline - a colon
becomes ` - `, a clock time `13h05m37s` (mermaid's gantt lexer ends a label at the first colon, so a
`13:05:37` in a label breaks the whole chart); rows inside a section are in
start order (stable for ties) and sections in the order of their earliest row. Durations follow
`fmt_duration` - under a minute `N s`, under an hour `mm:ss`, else `h:mm:ss` - in
prose; inside a label the same rule is written without the colon (`fmt_duration_label`: `24 s`,
`05m03s`, `1h12m16s`), because the colon is forbidden there.

A run with several trials per arm (the dump then holds `trials`): each of the
three arm sections holds one chart per trial of that arm, in trial order - a whole fragment each
(mermaid block, legend, Times paragraph), `trial n of N` in its title, read from that trial's
stream or arm-X directory alone (`render_key`). The headings stay the four above; the harness
chart is one chart, the run's.

This module does not import `autonomous_agent`: it is the harness side, beside `flow_facts`.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from pathlib import Path
from typing import Any

from autonomous_agent.harness.activity_log import Event, Span, read_events, spans
from autonomous_agent.harness.flow_facts import collect

Json = dict[str, Any]
Legend = tuple[tuple[str, str, str], ...]

#: The theme line of every FLOW gantt:
#: blue plain bars, green `done`, amber `active`, red `crit`.
THEME = (
    "%%{init: {'theme': 'base', 'themeVariables': {'taskBkgColor': '#4C78A8', "
    "'taskBorderColor': '#2F4B7C', 'doneTaskBkgColor': '#59A14F', 'doneTaskBorderColor': '#2E6B27', "
    "'activeTaskBkgColor': '#F2A93B', 'activeTaskBorderColor': '#B8791A', 'critBkgColor': '#E15759', "
    "'critBorderColor': '#A62E30', 'critBkgColor2': '#E15759', 'taskTextColor': '#FFFFFF', "
    "'taskTextDarkColor': '#000000'}}}%%"
)
DATE_FORMAT = "YYYY-MM-DD HH:mm:ss"
AXIS_FORMAT = "%H:%M"
#: Mermaid's tags, in the order the renderer writes them.
TAGS: tuple[str, ...] = ("done", "active", "crit", "milestone")
#: The four gantts, in document order, and the heading each one lives under in a FLOW file.
KEYS: tuple[str, ...] = ("harness", "x", "a", "b")
HEADINGS: dict[str, str] = {
    "harness": "## Gantt - Harness",
    "x": "## Gantt — arm X",
    "a": "## Gantt — arm A",
    "b": "## Gantt — arm B",
}
#: A missing gantt section is inserted before this heading when the FLOW has it.
ANCHOR_HEADING = "## Research dispatches"
#: Consecutive calls of one tool that start closer than this are one Activity bar.
MERGE_WINDOW_S = 2.0
#: A label's cap: a word-wrapping viewer splits a longer row at the space before its colon
#: (mermaid itself accepts it).
LABEL_MAX = 100
HEAD_MAX = 70
#: A note that sits beside data contributes only its first clause, this long at most.
NOTE_CLAUSE_MAX = 40
#: No task line is longer than this, and its ` :` colon sits at or before this 1-based column:
#: 4 (indent) + LABEL_MAX + 1 (space) = 106; the longest tag text `crit, milestone, ` (17), the
#: 19-character start and `, NNNNNs` (8) fill the rest of 150. `render` raises, `lint_block` reports.
TASK_LINE_MAX = 150
TASK_COLON_MAX = 4 + LABEL_MAX + 2

#: The activity log's steps by section; `cleanup` and `cleanup.*` join the first.
PRE_LAUNCH_STEPS: frozenset[str] = frozenset({"credentials", "dry_run"})
LAUNCH_STEPS: frozenset[str] = frozenset({"launch"})
CLOSE_OUT_STEPS: frozenset[str] = frozenset(
    {"harness_exit", "archive", "suite", "flow_generation", "memory", "tmp_cleanup"}
)
_ARM_STEP = re.compile(r"^(?P<kind>arm|gate|score)\.(?P<arm>[abx])$")
#: A span whose `status`/`verdict`/… data says one of these is drawn `crit`.
_INCIDENT_WORDS: frozenset[str] = frozenset(
    {"error", "fail", "failed", "failure", "refused", "timeout", "timed_out", "halt", "halted"}
)
_VERDICT_KEYS: tuple[str, ...] = ("status", "verdict", "result", "outcome", "ok")
_EXIT_KEYS: tuple[str, ...] = ("exit", "exit_code", "returncode", "code")
#: The exit code that is *not* an incident for a step (a dry run passes with 4).
_EXPECTED_EXIT: dict[str, str] = {"dry_run": "4"}
_DURATION_KEYS: frozenset[str] = frozenset(
    {"wall", "wall_s", "wall_clock_s", "seconds", "elapsed", "elapsed_s", "duration", "duration_s"}
)
_ROLE_NAMES: dict[str, str] = {
    "business": "Business",
    "architect_design": "Architect",
    "developer": "Developer",
    "executer": "Executer",
}
#: The artifacts drawn as milestones in the arm-X Roles section, with what each one marks.
_ARTIFACT_MARKS: tuple[tuple[str, str], ...] = (
    ("prompt.md", "the prompt document, the run's first artifact"),
    ("requirements.json", "req gate passed, Business done"),
    ("design.json", "design gate passed, Architect done"),
    ("tasks.json", "task gate, fan-out over"),
    ("status.md", "integration pass done, the arm's last artifact"),
)

HARNESS_LEGEND: Legend = (
    ("`#4C78A8` blue", "*(none)*", "a harness or runbook step bounded by the record"),
    (
        "`#59A14F` green",
        "`done`",
        (
            "an arm's execution - the span between its `arm.<arm>` start and end events "
            "(its own gantt below has the detail)"
        ),
    ),
    ("`#F2A93B` amber", "`active`", "a step still open when the record ends (a start with no end)"),
    (
        "`#E15759` red",
        "`crit`",
        "an incident - a step whose data says error, failed or refused, an arm that did not end ok",
    ),
    (
        "◆",
        "`milestone`",
        "a mark - the launch, an arm's start, a scoring point, the exit, the memory update",
    ),
)
ARM_X_LEGEND: Legend = (
    ("`#4C78A8` blue", "*(none)*", "a stage or step bounded by the record"),
    ("`#59A14F` green", "`done`", "a container that exited 0 - a self-report, never verified"),
    ("`#F2A93B` amber", "`active`", "a container still running when the record ends"),
    (
        "`#E15759` red",
        "`crit`",
        "a container that exited non-zero (a failed or refused attempt, a halt)",
    ),
    ("◆", "`milestone`", "an artifact or a shared hand-off page written (its mtime)"),
)
ARM_AGENT_LEGEND: Legend = (
    (
        "`#4C78A8` blue",
        "*(none)*",
        "a tool call, or consecutive calls of one tool merged, bounded by the stream's timestamps",
    ),
    (
        "`#59A14F` green",
        "`done`",
        "the session, from the first timestamped event to the `result` event",
    ),
    (
        "`#F2A93B` amber",
        "`active`",
        "a session with no `result` event (still running when the record ends)",
    ),
    ("`#E15759` red", "`crit`", "a tool call whose result is `is_error`"),
    ("◆", "`milestone`", "the `result` event, the arm's last artifact"),
)


# --- model --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Bar:
    """One mermaid task: a label, its start and its length in seconds, mermaid tags.

    `seconds` is drawn as whole seconds, at least `1s`; a bar tagged `milestone` is `0s` whatever
    its `seconds`. `start` may be naive (taken as UTC) or aware (converted to UTC).
    """

    label: str
    start: datetime
    seconds: float = 0.0
    tags: tuple[str, ...] = ()

    @property
    def milestone(self) -> bool:
        return "milestone" in self.tags

    @property
    def whole_seconds(self) -> int:
        if self.milestone:
            return 0
        return max(1, round(self.seconds))

    @property
    def start_utc(self) -> datetime:
        return _utc(self.start)


@dataclass
class Section:
    """A mermaid `section`; rows are sorted by start when rendered, an empty section is dropped."""

    title: str
    bars: list[Bar] = field(default_factory=list)

    @property
    def earliest(self) -> datetime | None:
        return min((bar.start_utc for bar in self.bars), default=None)


@dataclass
class Gantt:
    """One chart with its legend and Times paragraph; `notes` are `%%` comments inside the block."""

    title: str
    sections: list[Section]
    legend: Legend
    times: str
    notes: tuple[str, ...] = ()


# --- time and text helpers ----------------------------------------------------------------------


def _utc(when: datetime) -> datetime:
    if when.tzinfo is None:
        return when.replace(tzinfo=UTC)
    return when.astimezone(UTC)


def parse_ts(value: Any) -> datetime | None:
    """An ISO-8601 string (`Z` or an offset; naive = UTC), epoch seconds or a datetime → aware UTC.

    Anything else, including an empty string or an unparseable one, is None (the caller skips the
    row and counts it, never raises).
    """
    if isinstance(value, datetime):
        return _utc(value)
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        try:
            return datetime.fromtimestamp(float(value), UTC)
        except OverflowError, OSError, ValueError:
            return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return _utc(datetime.fromisoformat(text))
        except ValueError:
            return None
    return None


def seconds_between(start: datetime, end: datetime) -> float:
    return (_utc(end) - _utc(start)).total_seconds()


def fmt_start(when: datetime) -> str:
    """A bar's start as mermaid reads it under `dateFormat YYYY-MM-DD HH:mm:ss`: UTC, the second."""
    return _utc(when).strftime("%Y-%m-%d %H:%M:%S")


def clock(when: datetime) -> str:
    """A clock time for a label: `13h05m37s` (a `13:05:37` would end the label at its colon)."""
    return _utc(when).strftime("%Hh%Mm%Ss")


def _whole(seconds: float) -> int:
    try:
        return max(0, round(float(seconds)))
    except OverflowError, ValueError, TypeError:
        return 0


def fmt_duration(seconds: float) -> str:
    """A duration for prose: `N s` under a minute, `mm:ss` under an hour, `h:mm:ss` from an hour."""
    total = _whole(seconds)
    if total < 60:
        return f"{total} s"
    minutes, secs = divmod(total, 60)
    if total < 3600:
        return f"{minutes:02d}:{secs:02d}"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}"


def fmt_duration_label(seconds: float) -> str:
    """`fmt_duration` for a label, where a colon is forbidden: `24 s`, `05m03s`, `1h12m16s`."""
    total = _whole(seconds)
    if total < 60:
        return f"{total} s"
    minutes, secs = divmod(total, 60)
    if total < 3600:
        return f"{minutes:02d}m{secs:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m{secs:02d}s"


_CLOCK_HMS = re.compile(r"(?<!\d)(\d{1,2}):(\d{2}):(\d{2})(?:\.\d+)?(?!\d)")
_CLOCK_HM = re.compile(r"(?<![\d:])(\d{1,2}):(\d{2})(?![\d:])")
_DURATION_TEXT = re.compile(r"^(?:(\d+):)?(\d{1,2}):(\d{2})$")
_SPACES = re.compile(r"\s+")


def sanitise_label(text: Any) -> str:
    """A label mermaid's gantt lexer reads whole: no `:` (clock times `13h05m37s`, other colons
    ` - `), no `#`, `;` or newline, whitespace collapsed, at most `LABEL_MAX` characters, never
    empty (`-`) and never starting with the `%%` comment marker."""
    value = str(text).replace("\r", " ").replace("\n", " ")
    value = _CLOCK_HMS.sub(lambda m: f"{m.group(1)}h{m.group(2)}m{m.group(3)}s", value)
    value = _CLOCK_HM.sub(lambda m: f"{m.group(1)}h{m.group(2)}m", value)
    value = value.replace(":", " - ").replace("#", " ").replace(";", ",")
    value = _SPACES.sub(" ", value).strip()
    while value.startswith("%%"):
        value = value[2:].lstrip()
    if len(value) > LABEL_MAX:
        value = value[: LABEL_MAX - 1].rstrip() + "…"
    return value or "-"


def _head(text: Any, limit: int = HEAD_MAX) -> str:
    value = sanitise_label(text) if text is not None else ""
    if value == "-" and not str(text or "").strip():
        return ""
    if len(value) > limit:
        return value[: limit - 1].rstrip() + "…"
    return value


def _dict(value: Any) -> Json:
    return dict(value) if isinstance(value, Mapping) else {}


def _get(mapping: Any, *keys: str) -> Any:
    current = mapping
    for key in keys:
        if not isinstance(current, Mapping):
            return None
        current = current.get(key)
    return current


def _number_text(key: str, value: float) -> str:
    if key in _DURATION_KEYS or key.endswith(("_s", "_seconds")):
        return fmt_duration_label(value)
    if isinstance(value, float):
        if value.is_integer():
            return f"{value:.1f}"
        return f"{round(value, 3):g}"
    return str(value)


def _value_text(key: str, value: Any) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (int, float)):
        return _number_text(key, value)
    if isinstance(value, str):
        match = _DURATION_TEXT.match(value.strip())
        if match and (key in _DURATION_KEYS or key.endswith(("_s", "_seconds"))):
            hours, minutes, secs = match.groups()
            total = int(hours or 0) * 3600 + int(minutes) * 60 + int(secs)
            return fmt_duration_label(total)
        if key in _DURATION_KEYS or key.endswith(("_s", "_seconds")):
            try:  # the CLI and the harness write data values as strings: "2003.0" is seconds too
                return fmt_duration_label(float(value))
            except ValueError:
                pass
        return _head(value, 80)
    if value is None:
        return "none"
    return _head(repr(value), 80)


def _note_clause(note: str) -> str:
    """A note's first clause: the raw text before its first colon (`derived: the gate runs …` →
    `derived`), else the sanitised text before its first ` - `, at most `NOTE_CLAUSE_MAX`."""
    raw = note.replace("\r", " ").replace("\n", " ")
    clause = raw.split(":", 1)[0] if ":" in raw else sanitise_label(raw).split(" - ", 1)[0]
    return _head(clause, NOTE_CLAUSE_MAX)


def _data_text(data: Mapping[str, Any] | None, note: str | None) -> str:
    """` (k v, k v) - note` for a span's data and note, both optional. Beside data the note is its
    first clause only: the data is the figure, the note an explanation that belongs to the
    Times paragraph (`harness_gantt` says it there); a note alone stays whole up to `LABEL_MAX`."""
    parts = [f"{key} {_value_text(str(key), value)}" for key, value in (data or {}).items()]
    out = f" ({', '.join(parts)})" if parts else ""
    if note:
        out += f" - {_note_clause(note) if parts else _head(note, LABEL_MAX)}"
    return out


# --- render and lint ----------------------------------------------------------------------------


def _task_line(bar: Bar) -> str:
    tags = "".join(f"{tag}, " for tag in TAGS if tag in bar.tags)
    label = sanitise_label(bar.label)
    line = f"    {label} :{tags}{fmt_start(bar.start)}, {bar.whole_seconds}s"
    colon = 4 + len(label) + 2  # 1-based column of the ` :` colon
    if len(line) > TASK_LINE_MAX:
        raise ValueError(
            f"task line longer than {TASK_LINE_MAX} characters ({len(line)}): {line!r}"
        )
    if colon > TASK_COLON_MAX:
        raise ValueError(f"task line colon past column {TASK_COLON_MAX} ({colon}): {line!r}")
    return line


def render(gantt: Gantt) -> str:
    """The mermaid block, the legend table and the Times paragraph, as one markdown fragment."""
    lines = [
        "```mermaid",
        THEME,
        "gantt",
        f"    title {sanitise_label(gantt.title)}",
        f"    dateFormat {DATE_FORMAT}",
        f"    axisFormat {AXIS_FORMAT}",
    ]
    lines.extend(f"    %% {sanitise_label(note)}" for note in gantt.notes)
    sections = sorted(
        (section for section in gantt.sections if section.bars),
        key=lambda section: section.earliest or datetime.min.replace(tzinfo=UTC),
    )
    if not sections and not gantt.notes:
        lines.append("    %% no timestamped source - nothing to draw")
    for section in sections:
        lines.append(f"    section {sanitise_label(section.title)}")
        lines.extend(_task_line(bar) for bar in sorted(section.bars, key=lambda b: b.start_utc))
    lines.append("```")
    legend = ["| Colour | Tag | Means |", "|---|---|---|"]
    legend.extend(f"| {colour} | {tag} | {means} |" for colour, tag, means in gantt.legend)
    return (
        "\n".join(lines)
        + "\n\n"
        + "\n".join(legend)
        + "\n\n"
        + "Times: "
        + gantt.times.strip()
        + "\n"
    )


_TASK_ROW = re.compile(
    r"^    (?P<label>.*?) :(?P<tags>(?:(?:done|active|crit|milestone), )*)"
    r"(?P<start>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}), (?P<secs>\d+)s$"
)
_SECTION_ROW = re.compile(r"^    section (?P<title>.*)$")


def lint_block(text: str) -> list[str]:
    """Every rule the renderer enforces, checked on a rendered fragment; empty when it holds.

    For the tests and for a reader who edits a block by hand: the fences and the theme line, the
    date and axis formats, every row a `section` or a task row, no `:`/`#`/`;` in a label, `0s` only
    on milestones and never on a bar, rows in start order inside a section, sections in the order
    of their earliest row, the legend table and the Times paragraph present, and no task
    line longer than `TASK_LINE_MAX` or with its ` :` past column `TASK_COLON_MAX`.
    """
    problems: list[str] = []
    if not text.startswith("```mermaid\n"):
        return ["the block does not start with a ```mermaid fence"]
    body, fence, rest = text[len("```mermaid\n") :].partition("\n```")
    if not fence:
        return ["the mermaid block is not closed"]
    lines = body.split("\n")
    if not lines or lines[0] != THEME:
        problems.append("the first line is not the theme init line")
    if len(lines) < 2 or lines[1] != "gantt":
        problems.append("the second line is not `gantt`")
    if len(lines) < 3 or not lines[2].startswith("    title "):
        problems.append("the third line is not the title")
    elif ":" in lines[2][len("    title ") :]:
        problems.append("colon in the title")
    if f"    dateFormat {DATE_FORMAT}" not in lines:
        problems.append(f"dateFormat {DATE_FORMAT} missing")
    if f"    axisFormat {AXIS_FORMAT}" not in lines:
        problems.append(f"axisFormat {AXIS_FORMAT} missing")
    section_title = None
    starts: list[str] = []
    earliest: list[tuple[str, str]] = []
    for line in lines[3:]:
        if not line.strip() or line.startswith(
            ("    title ", "    dateFormat ", "    axisFormat ", "    %%")
        ):
            continue
        section = _SECTION_ROW.match(line)
        if section:
            if starts:
                earliest.append((min(starts), section_title or ""))
            section_title = section.group("title")
            starts = []
            if any(ch in section_title for ch in ":#;"):
                problems.append(f"forbidden character in section title {section_title!r}")
            continue
        row = _TASK_ROW.match(line)
        if row is None:
            problems.append(f"not a task row: {line.strip()!r}")
            continue
        if section_title is None:
            problems.append(f"a row before any section: {line.strip()!r}")
        label = row.group("label")
        if len(line) > TASK_LINE_MAX:
            problems.append(
                f"task line longer than {TASK_LINE_MAX} characters ({len(line)}): {label!r}"
            )
        if 4 + len(label) + 2 > TASK_COLON_MAX:
            problems.append(f"colon past column {TASK_COLON_MAX} ({4 + len(label) + 2}): {label!r}")
        if ":" in label:
            problems.append(f"colon in label {label!r}")
        if "#" in label or ";" in label:
            problems.append(f"forbidden character in label {label!r}")
        tags = [tag for tag in row.group("tags").split(", ") if tag]
        secs = int(row.group("secs"))
        if "milestone" in tags and secs != 0:
            problems.append(f"milestone {label!r} is not 0s")
        if "milestone" not in tags and secs == 0:
            problems.append(f"bar {label!r} lasts 0s (minimum 1s)")
        if starts and row.group("start") < starts[-1]:
            problems.append(f"row {label!r} is out of start order in section {section_title!r}")
        starts.append(row.group("start"))
    if starts:
        earliest.append((min(starts), section_title or ""))
    for (previous, previous_title), (current, title) in pairwise(earliest):
        if current < previous:
            problems.append(f"section {title!r} starts before section {previous_title!r}")
    if "| Colour | Tag | Means |" not in rest:
        problems.append("legend table missing")
    if "\nTimes: " not in rest:
        problems.append("Times paragraph missing")
    return problems


# --- the harness gantt --------------------------------------------------------------------------


def _as_events(events: Iterable[Any]) -> list[Event]:
    """`Event`s as they are; the facts dump's plain dicts (`activity`) coerced; the rest skipped."""
    out: list[Event] = []
    for event in events:
        if isinstance(event, Event):
            out.append(event)
        elif isinstance(event, Mapping):
            try:
                out.append(
                    Event(
                        ts=str(event["ts"]),
                        actor=event["actor"],
                        step=str(event["step"]),
                        phase=event["phase"],
                        note=event.get("note"),
                        data=(
                            dict(event["data"]) if isinstance(event.get("data"), Mapping) else None
                        ),
                    )
                )
            except KeyError, TypeError:
                continue
    return out


def _is_incident(span: Span) -> bool:
    data = span.data or {}
    for key in _VERDICT_KEYS:
        value = data.get(key)
        if isinstance(value, bool):
            if not value:
                return True
        elif isinstance(value, str):
            words = set(re.findall(r"[a-z_]+", value.lower()))
            if words & _INCIDENT_WORDS:
                return True
    for key in _EXIT_KEYS:
        value = data.get(key)
        if value is None or isinstance(value, bool):
            continue
        if str(value).strip() != _EXPECTED_EXIT.get(span.step, "0"):
            return True
    return False


def _step_label(step: str, trial: int | None = None) -> str:
    """`arm X`, `gate B`, `score A` for an arm's step, with ` trial <n>` when the chart is of a run
    with several trials per arm; any other step as it is."""
    match = _ARM_STEP.match(step)
    if match:
        named = f" trial {trial}" if trial is not None else ""
        return f"{match.group('kind')} {match.group('arm').upper()}{named}"
    return step


def _event_trial(data: Mapping[str, Any] | None) -> int | None:
    """The `trial` an arm, gate or score event carries, as a number; `None` for an event
    without one."""
    value = (data or {}).get("trial")
    try:
        number = int(str(value))
    except ValueError:
        return None
    return number if number > 0 else None


def _several_trials(facts: Mapping[str, Any], spans_: Iterable[Span]) -> bool:
    """Whether the harness chart is of a run with several trials of an arm: the dump's
    `run.trials` says so, or an arm, gate or score event names a trial. A second `arm.<arm>` span
    alone does not: a one-trial run resumed after a harness error has two."""
    counts = _dict(_get(facts, "run", "trials"))
    if any(isinstance(n, int) and not isinstance(n, bool) and n > 1 for n in counts.values()):
        return True
    return any(
        _ARM_STEP.match(span.step) is not None and _event_trial(span.data) is not None
        for span in spans_
    )


def _span_bar(
    span: Span, chart_end: datetime | None, *, done: bool = False, trial: int | None = None
) -> Bar | None:
    """One bar for a span: a milestone for an instant, `(open)` to the chart's end for an open
    start, else its recorded interval; `crit` when its data names an incident, `done` for an arm.
    `trial` is the trial of an arm's span on a run with several: it is in the bar's name,
    so the `trial` among the span's data is not repeated."""
    start = parse_ts(span.start)
    if start is None:
        return None
    data = span.data
    if trial is not None and data:
        data = {key: value for key, value in data.items() if key != "trial"}
    label = _step_label(span.step, trial) + _data_text(data, span.note)
    incident = _is_incident(span)
    if span.kind == "instant":
        return Bar(label, start, 0.0, ("crit", "milestone") if incident else ("milestone",))
    if span.kind == "open" or span.end is None:
        end = chart_end if chart_end is not None and chart_end > start else start
        return Bar(
            f"{label} (open)",
            start,
            seconds_between(start, end),
            ("crit",) if incident else ("active",),
        )
    end = parse_ts(span.end) or start
    tags: tuple[str, ...] = ("crit",) if incident else (("done",) if done else ())
    return Bar(label, start, seconds_between(start, end), tags)


#: The least wait drawn as its own bar: a bar is at least one whole second.
GATE_WAIT_MIN_S = 1.0


def _gate_wait_split(span: Span, bar: Bar, trial: int | None = None) -> tuple[Bar, Bar] | None:
    """A closed `gate.<arm>` span as two bars when its data carry the gate's real start:
    the wait for a slot, from the span's start (the request) to `gate_started_at`,
    and the gate's run from there to the span's end, which keeps the span's label and tags.
    `None` - one bar - for a span that is not a closed interval, data without a
    readable `gate_started_at`, a start outside the span, or a
    wait under `GATE_WAIT_MIN_S`."""
    if span.kind != "span" or span.end is None:
        return None
    begin, end = parse_ts(span.start), parse_ts(span.end)
    real = parse_ts((span.data or {}).get("gate_started_at"))
    if begin is None or end is None or real is None:
        return None
    begin, end, real = _utc(begin), _utc(end), _utc(real)
    if not begin < real < end or seconds_between(begin, real) < GATE_WAIT_MIN_S:
        return None
    wait = Bar(
        f"{_step_label(span.step, trial)} waiting for its slot",
        begin,
        seconds_between(begin, real),
        (),
    )
    return wait, Bar(bar.label, real, seconds_between(real, end), bar.tags)


def _arm_fallback_bars(facts: Mapping[str, Any], arm: str) -> list[Bar]:
    """An arm's span, gate and finish from the record when the log has no `arm.<arm>` events."""
    arm_facts = _dict(_get(facts, "arms", arm))
    upper = arm.upper()
    status = arm_facts.get("status")
    status_text = f", status {status}" if isinstance(status, str) and status else ""
    # On a run with several trials `arms.<arm>` is the arm's last journalled trial and
    # says which; the bars name it and the stream of that trial.
    number = arm_facts.get("trial") if _several_trials(facts, ()) else None
    number = number if isinstance(number, int) and not isinstance(number, bool) else None
    upper = f"{upper} trial {number}" if number is not None else upper
    bars: list[Bar] = []
    end: datetime | None
    if arm in ("a", "b"):
        stream = _dict(arm_facts.get("stream"))
        first = parse_ts(stream.get("first_ts"))
        end = parse_ts(_get(stream, "result", "ts")) or parse_ts(stream.get("last_ts"))
        if first is not None and end is not None:
            bars.append(
                Bar(
                    f"arm {upper} session (stream-{arm}-{number or 1}.jsonl{status_text}, "
                    f"no activity log)",
                    first,
                    seconds_between(first, end),
                    ("done",),
                )
            )
        gate_label = f"arm {upper} gate (the result event to finished_at)"
    else:
        containers = _dict(_get(facts, "x", "containers"))
        launches = [
            when
            for when in (
                parse_ts(_dict(c).get("launched")) or parse_ts(_dict(c).get("launched_epoch"))
                for c in containers.values()
            )
            if when is not None
        ]
        exits = [
            when
            for when in (
                parse_ts(_dict(c).get("exited")) or parse_ts(_dict(c).get("exited_epoch"))
                for c in containers.values()
            )
            if when is not None
        ]
        first = min(launches, default=None)
        end = parse_ts(_get(facts, "x", "artifacts", "status.md", "mtime")) or max(
            exits, default=None
        )
        if first is not None and end is not None:
            bars.append(
                Bar(
                    f"arm {upper} pipeline ({container_source(containers)} to status.md"
                    f"{status_text}, "
                    f"no activity log)",
                    first,
                    seconds_between(first, end),
                    ("done",),
                )
            )
        gate_label = f"arm {upper} gate (status.md to finished_at)"
    finished = parse_ts(arm_facts.get("finished_at"))
    if finished is not None:
        if end is not None and finished > end:
            bars.append(Bar(gate_label, end, seconds_between(end, finished), ()))
        bars.append(
            Bar(f"arm {upper} finished (trials.jsonl finished_at)", finished, 0.0, ("milestone",))
        )
    return bars


def harness_gantt(facts: Mapping[str, Any], events: Iterable[Any]) -> Gantt:
    """**Gantt - Harness** from the activity log: Pre-launch cleanup, Launch, Arm A/B/X, Close-out."""
    run_id = str(_get(facts, "run", "id") or "run")
    evs = _as_events(events)
    instants = [when for when in (parse_ts(e.ts) for e in evs) if when is not None]
    last = max(instants, default=None)
    titles = ("Pre-launch cleanup", "Launch", "Arm A", "Arm B", "Arm X", "Close-out", "Other steps")
    sections = {title: Section(title) for title in titles}
    arms_with_span: set[str] = set()
    waited_gates: list[str] = []  # the gates drawn as a wait and a run
    clipped: dict[str, list[str]] = (
        {}
    )  # a span's full note, by note, when its label kept one clause
    paired = spans(evs)
    several = _several_trials(facts, paired)
    arm_spans: dict[str, int] = {}  # how many `arm.<arm>` spans have begun, by arm
    own_order: dict[tuple[str, str], int] = {}  # the n-th gate / score of an arm with no arm span
    inferred: list[str] = []  # the labels whose trial is the order's, not the event's
    for span in paired:
        step = span.step
        done = False
        trial: int | None = None
        if span.note and span.data:
            clipped.setdefault(" ".join(str(span.note).split()), []).append(step)
        arm_match = _ARM_STEP.match(step)
        if arm_match:
            kind, arm = arm_match.group("kind"), arm_match.group("arm")
            section = sections[f"Arm {arm.upper()}"]
            if kind == "arm":
                arm_spans[arm] = arm_spans.get(arm, 0) + 1
            if several:
                # The event's own trial; else the order's: the n-th `arm.<arm>` span is trial n,
                # and a gate or a score belongs to the arm span begun last before it.
                trial = _event_trial(span.data)
                if trial is None:
                    own_order[(kind, arm)] = own_order.get((kind, arm), 0) + 1
                    trial = arm_spans.get(arm) or own_order[(kind, arm)]
                    inferred.append(_step_label(step, trial))
            if kind == "arm":
                done = True
                arms_with_span.add(arm)
                started = parse_ts(span.start)
                if started is not None:
                    sections["Launch"].bars.append(
                        Bar(f"{_step_label(step, trial)} started", started, 0.0, ("milestone",))
                    )
        elif step == "cleanup" or step.startswith("cleanup.") or step in PRE_LAUNCH_STEPS:
            section = sections["Pre-launch cleanup"]
        elif step in LAUNCH_STEPS or step.startswith("preflight."):
            section = sections["Launch"]
        elif step in CLOSE_OUT_STEPS:
            section = sections["Close-out"]
        else:
            section = sections["Other steps"]
        bar = _span_bar(span, last, done=done, trial=trial)
        if bar is not None:
            # A gate that waited for its slot is the wait, then the gate from its real start.
            halves = (
                _gate_wait_split(span, bar, trial)
                if arm_match and arm_match.group("kind") == "gate"
                else None
            )
            if halves is not None:
                waited_gates.append(_step_label(step, trial))
                section.bars.extend(halves)
            else:
                section.bars.append(bar)
    fallback_arms: list[str] = []
    if not evs:
        started = parse_ts(_get(facts, "meta", "started_at"))
        if started is not None:
            sections["Launch"].bars.append(
                Bar("harness started (run-meta.json started_at)", started, 0.0, ("milestone",))
            )
    for arm in ("a", "b", "x"):
        if arm in arms_with_span:
            continue
        bars = _arm_fallback_bars(facts, arm)
        if bars:
            sections[f"Arm {arm.upper()}"].bars.extend(bars)
            fallback_arms.append(arm.upper())

    parts: list[str] = []
    if evs:
        parts.append(
            f"Pre-launch cleanup, Launch, Close-out and Other steps rows: `harness-activity.jsonl` "
            f"({len(evs)} events; actor `agent` for the runbook's steps, `harness` for the preflights, "
            f"the arms' start and end, the gates, the scores and the exit). Arm sections: the "
            f"`arm.<arm>` span (green), the `gate.<arm>` span and the `score.<arm>` mark of the same "
            f"file; an arm's start is also a milestone in Launch. Timestamps carry microseconds and "
            f"every bar is drawn at its recorded second, no minute padding"
            + (
                f"; an open span (a start with no end) is drawn to the last event ({clock(last)}) "
                f"and labelled (open)."
                if last is not None
                else "."
            )
        )
    else:
        parts.append(
            "There is no harness-activity.jsonl in this run directory (the log began on 02/10/2026, "
            "AA-305), so the pre-launch, launch and close-out steps are not drawn; the Launch "
            "milestone is `run-meta.json` `started_at`."
        )
    if fallback_arms:
        parts.append(
            f"Arm {', '.join(fallback_arms)} fall back to the record (no `arm.<arm>` events): arm A "
            f"and B from the stream's first timestamped event to its `result` event "
            + (
                "(`stream-<arm>-<trial>.jsonl` of the arm's last journalled trial, the one each "
                "bar names; the earlier trials are not drawn here)"
                if several
                else "(`stream-<arm>-1.jsonl`)"
            )
            + ", arm X from the first container launch in "
            f"`{container_source(_dict(_get(facts, 'x', 'containers')))}` "
            f"to `status.md`'s mtime; the gate bar runs from that end to `finished_at` in "
            f"`trials.jsonl` when the journal carries it (runs before 02/10/2026 do not)."
        )
    if several and evs:
        parts.append(
            "The run made several trials of an arm, so each `arm.<arm>`, `gate.<arm>` and "
            "`score.<arm>` bar names its trial"
            + (
                f"; for {len(inferred)} of them the trial is inferred from the order of the arm's "
                "spans, because their events carry no `trial` (a log written before the harness "
                "wrote it on every run of several trials): the n-th `arm.<arm>` span is trial n, "
                "and a gate or a score is of the arm span begun last before it."
                if inferred
                else ", read from the event's `trial`."
            )
        )
    if waited_gates:
        parts.append(
            f"{', '.join(waited_gates)}: the `gate.<arm>` span starts at the request; the bar "
            f"labelled waiting for its slot runs from there to `gate_started_at` on the span's end "
            f"event, and the gate's own bar starts at that moment."
        )
    for note, steps in clipped.items():
        parts.append(
            f"The {', '.join(f'`{step}`' for step in steps)} label{'s' if len(steps) > 1 else ''} "
            f"keep{'' if len(steps) > 1 else 's'} only the first clause of the span's note; the "
            f"note in full: {note}"
        )
    parts.append("No instant in this chart has only minute resolution.")
    return Gantt(
        title=f"Harness — {run_id} (UTC) — pre-launch cleanup, launch, arms, gates, close-out",
        sections=list(sections.values()),
        legend=HARNESS_LEGEND,
        times=" ".join(parts),
        notes=() if evs else ("no harness-activity.jsonl - arm sections from the record",),
    )


# --- the arm-X gantt ----------------------------------------------------------------------------


def _page_role(relpath: str) -> str:
    """Who writes a `shared/` page, by its path (the pipeline's layout)."""
    story = re.match(r"^notes/(S-[^/.]+)", relpath)
    if story:
        return f"developer[{story.group(1)}]"
    if relpath.startswith(("requirements", "notes/business", "guidance/business", "blast_radius")):
        return "business"
    if relpath.startswith(("design", "stories", "guidance/architect")):
        return "architect_design"
    if relpath.startswith("integration"):
        return "developer[integration]"
    if relpath.startswith("baseline_tests"):
        return "developer[test_preflight]"
    if relpath.startswith("delivery"):
        return "pipeline (task gate)"
    return "pipeline"


NO_CONTAINER_RECORD = "containers.jsonl / launches.jsonl"
"""The two container records a run may carry, named when neither was read."""


def container_source(containers: Mapping[str, Any]) -> str:
    """The record `x.containers` was folded from, read from the entries' `source`:
    `containers.jsonl` on docker, `launches.jsonl` on AgentCore; entries
    without a `source` are docker's. Mixed sources are named together; with no entry
    at all (neither record read) both are named."""
    sources = sorted(
        {
            str(_dict(c).get("source") or "containers.jsonl")
            for c in containers.values()
            if isinstance(c, Mapping)
        }
    )
    return " / ".join(sources) if sources else NO_CONTAINER_RECORD


def _trial_title(trial: tuple[int, int] | None) -> str:
    """` — trial n of N` for a chart of one trial of a run with several, else nothing."""
    return f" — trial {trial[0]} of {trial[1]}" if trial is not None else ""


def arm_x_gantt(facts: Mapping[str, Any], trial: tuple[int, int] | None = None) -> Gantt:
    """**Gantt — arm X** from the container record (`containers.jsonl` on docker, `launches.jsonl`
    on AgentCore — `x.containers` whatever its `source`), the artifact and shared-page mtimes and
    the surefire reports the gate moved aside; execution only, to `status.md`. `trial` is
    `(n, N)` when `facts` is the view of trial n of a run with N: the title and the tree named in
    the Times paragraph are that trial's."""
    run_id = str(_get(facts, "run", "id") or "run")
    tree = f"wt-x-{trial[0] if trial is not None else 1}"
    x = _dict(facts.get("x"))
    x_dir = str(x.get("dir") or _get(facts, "run", "x_dir") or "aa-runs/<task>-x-1")
    # The dump lists the agent arms' AgentCore sessions among the containers
    # (`kind: arm`); this chart is arm X's, the arms have the per-arm gantt.
    containers = {
        short: c for short, c in _dict(x.get("containers")).items() if _dict(c).get("kind") != "arm"
    }
    source_text = (
        f"`{x_dir}/{container_source(containers)}`"
        if containers
        else f"`{x_dir}/containers.jsonl` or `{x_dir}/launches.jsonl` (neither read)"
    )
    artifacts = _dict(x.get("artifacts"))
    shared = _dict(x.get("shared"))
    surefire = _dict(x.get("surefire"))
    pre_gate = _dict(surefire.get("pre_gate"))
    # Under local-first the dump names why no span was read (`reason`).
    surefire_reason = surefire.get("reason") if not pre_gate else None
    # The note names the surefire reports for a
    # Maven run only; a run-meta without the key was gated by Maven.
    toolchain = str(_get(facts, "meta", "toolchain") or "maven")

    status_mtime = parse_ts(_get(artifacts, "status.md", "mtime"))
    launches: list[datetime] = []
    exits: list[datetime] = []
    for raw in containers.values():
        c = _dict(raw)
        launched = parse_ts(c.get("launched")) or parse_ts(c.get("launched_epoch"))
        exited = parse_ts(c.get("exited")) or parse_ts(c.get("exited_epoch"))
        if launched is not None:
            launches.append(launched)
        if exited is not None:
            exits.append(exited)
    chart_end = max([t for t in (status_mtime, *launches, *exits) if t is not None], default=None)

    roles = Section("Roles")
    children = Section("Children")
    integration = Section("Integration pass")
    pages = Section("Shared pages")
    other = Section("Other containers")
    research: dict[str, Section] = {}
    undrawn: list[str] = []
    for short, raw in containers.items():
        c = _dict(raw)
        launched = parse_ts(c.get("launched")) or parse_ts(c.get("launched_epoch"))
        if launched is None:
            undrawn.append(str(short))
            continue
        exited = parse_ts(c.get("exited")) or parse_ts(c.get("exited_epoch"))
        label = str(c.get("label") or short)
        attempt = c.get("attempt")
        if isinstance(attempt, int) and not isinstance(attempt, bool) and attempt > 1:
            label += f" attempt {attempt}"
        tags: tuple[str, ...]
        if exited is None:
            end = chart_end if chart_end is not None and chart_end > launched else launched
            seconds = seconds_between(launched, end)
            tags = ("active",)
            label += " (open)"
        else:
            elapsed = c.get("elapsed_s")
            if isinstance(elapsed, (int, float)) and not isinstance(elapsed, bool) and elapsed > 0:
                seconds = float(elapsed)
            else:
                seconds = seconds_between(launched, exited)
            code = c.get("exit_code")
            if code is None:
                tags = ()
            elif code == 0:
                tags = ("done",)
            else:
                tags = ("crit",)
                label += f" exit {code}"
        kind = str(c.get("kind") or "")
        role = str(c.get("role") or "")
        if kind in ("role", "preflight"):
            section = roles
        elif kind == "researcher":
            section = research.setdefault(role, Section(f"{_ROLE_NAMES.get(role, role)} research"))
        elif kind == "child":
            section = children
        else:
            section = other
        section.bars.append(Bar(label, launched, seconds, tags))

    for name, meaning in _ARTIFACT_MARKS:
        when = parse_ts(_get(artifacts, name, "mtime"))
        if when is not None:
            roles.bars.append(Bar(f"{name} written - {meaning}", when, 0.0, ("milestone",)))
    for relpath, mtime in sorted(shared.items()):
        when = parse_ts(mtime)
        if when is not None:
            pages.bars.append(
                Bar(f"shared/{relpath} ({_page_role(str(relpath))})", when, 0.0, ("milestone",))
            )
    first_report = parse_ts(pre_gate.get("first"))
    last_report = parse_ts(pre_gate.get("last"))
    if first_report is not None and last_report is not None:
        integration.bars.append(
            Bar(
                f"surefire reports moved aside by the gate - {pre_gate.get('reports')} reports in "
                f"{pre_gate.get('modules')} modules (first to last mtime)",
                first_report,
                seconds_between(first_report, last_report),
                (),
            )
        )

    sections = [roles, *research.values(), children, integration, pages, other]
    parts = [
        (
            f"Role, research and child bars: {source_text} (the `launched` and `exited` "
            f"rows' `at`, the length `elapsed_s`; exit code 0 is `done`, non-zero `crit` with the code "
            f"in the label, a container with no `exited` row is drawn `active` to the chart's end and "
            f"labelled (open); a retried child carries its attempt number). Milestones in Roles: the "
            f"artifact mtimes under `{x_dir}` (prompt.md, requirements.json, design.json, tasks.json, "
            f"status.md). Shared pages: the mtimes under `{x_dir}/shared/`, attributed to the role "
            f"that writes that path. "
            + (
                f"Integration pass: no report span - {surefire_reason}."
                if surefire_reason
                else (
                    "Integration pass: the surefire reports the gate moved aside under "
                    f"`{tree}/*/target/surefire-reports.pre-gate` (first and last report mtime)."
                    if toolchain == "maven"
                    else "Integration pass: no report spans - the Node gate runs on copies of the "
                    "clones."
                )
            )
        )
    ]
    if chart_end is not None:
        what = (
            "status.md"
            if status_mtime is not None and chart_end == status_mtime
            else "the last container event"
        )
        parts.append(
            f"The chart ends at {clock(chart_end)} ({what}); the harness gate and the scoring are in *Gantt - Harness*."
        )
    if undrawn:
        parts.append(
            f"{len(undrawn)} container{'s' if len(undrawn) != 1 else ''} without a launch row not "
            f"drawn: {', '.join(sorted(undrawn))}."
        )
    if not containers:
        parts.append(
            f"No container record ({NO_CONTAINER_RECORD}) was read: no role, research or child bar "
            "is drawn."
        )
    parts.append(
        "Every instant is a file time (microsecond or better) drawn at its second - none has only "
        "minute resolution. The trace's sub-stages carry no timestamps and are not drawn."
    )
    notes: tuple[str, ...] = (
        () if containers else (f"no container record ({NO_CONTAINER_RECORD}) - no container bars",)
    )
    return Gantt(
        title=f"arm X — {run_id} (UTC){_trial_title(trial)} — execution only, to status.md",
        sections=sections,
        legend=ARM_X_LEGEND,
        times=" ".join(parts),
        notes=notes,
    )


# --- the agent-arm gantts -----------------------------------------------------------------------


@dataclass
class _Group:
    tool: str
    head: str
    start: datetime
    end: datetime
    last_start: datetime
    count: int = 1
    errors: int = 0
    with_result: int = 0


def _merge_timeline(timeline: Iterable[Any]) -> tuple[list[_Group], int, int]:
    """Timeline entries to Activity groups: consecutive calls of one tool that start under
    `MERGE_WINDOW_S` apart are one group. Returns (groups, calls drawn, calls without a timestamp).
    """
    groups: list[_Group] = []
    untimed = 0
    drawn = 0
    for raw in timeline:
        entry = _dict(raw)
        start = parse_ts(entry.get("ts"))
        if start is None:
            untimed += 1
            continue
        drawn += 1
        result_ts = parse_ts(entry.get("result_ts"))
        has_result = result_ts is not None
        end = (
            result_ts
            if result_ts is not None and result_ts > start
            else start + timedelta(seconds=1)
        )
        tool = str(entry.get("tool") or "tool")
        error = bool(entry.get("is_error"))
        previous = groups[-1] if groups else None
        if (
            previous is not None
            and previous.tool == tool
            and 0 <= seconds_between(previous.last_start, start) < MERGE_WINDOW_S
        ):
            previous.count += 1
            previous.last_start = start
            previous.end = max(previous.end, end)
            previous.errors += int(error)
            previous.with_result += int(has_result)
        else:
            groups.append(
                _Group(
                    tool,
                    _head(entry.get("head")),
                    start,
                    end,
                    start,
                    1,
                    int(error),
                    int(has_result),
                )
            )
    return groups, drawn, untimed


def arm_agent_gantt(
    facts: Mapping[str, Any], arm: str, trial: tuple[int, int] | None = None
) -> Gantt:
    """**Gantt — arm A / B** from the stream timeline: Session, Activity (merged tool calls), Result.
    `trial` is `(n, N)` when `facts` is the view of trial n of a run with N: the title
    and the stream named are that trial's."""
    run_id = str(_get(facts, "run", "id") or "run")
    upper = arm.upper()
    arm_facts = _dict(_get(facts, "arms", arm))
    stream_name = f"stream-{arm}-{trial[0] if trial is not None else 1}.jsonl"
    title = (
        f"arm {upper} — {run_id} (UTC){_trial_title(trial)} — execution only, to the result event"
    )
    stream = arm_facts.get("stream")
    if not isinstance(stream, Mapping) or not stream:
        return Gantt(
            title=title,
            sections=[],
            legend=ARM_AGENT_LEGEND,
            times=(
                f"There is no {stream_name} in this run directory (the arm was not run, or it died "
                f"before its first event): nothing is drawn. The harness's view of the arm, when it "
                f"has one, is in *Gantt - Harness*."
            ),
            notes=(f"no timestamped source - {stream_name} is missing",),
        )
    first = parse_ts(stream.get("first_ts"))
    last = parse_ts(stream.get("last_ts"))
    result = _dict(stream.get("result"))
    result_ts = parse_ts(result.get("ts"))
    end = result_ts or last
    timeline = stream.get("timeline")
    entries = list(timeline) if isinstance(timeline, list) else []
    groups, drawn, untimed = _merge_timeline(entries)

    session = Section("Session")
    activity = Section("Activity")
    result_section = Section("Result")
    turns = (
        result.get("num_turns") if result.get("num_turns") is not None else arm_facts.get("turns")
    )
    tool_uses = stream.get("tool_uses") if stream.get("tool_uses") is not None else len(entries)
    status = arm_facts.get("status")
    if first is not None and end is not None:
        bits = [f"{turns} turns" if turns is not None else "", f"{tool_uses} tool calls"]
        if isinstance(result.get("subtype"), str):
            bits.append(str(result["subtype"]))
        if isinstance(status, str) and status:
            bits.append(f"status {status}")
        detail = ", ".join(bit for bit in bits if bit)
        if result_ts is not None:
            session.bars.append(
                Bar(
                    f"arm {upper} session ({detail})", first, seconds_between(first, end), ("done",)
                )
            )
        else:
            session.bars.append(
                Bar(
                    f"arm {upper} session ({detail}) (open)",
                    first,
                    seconds_between(first, end),
                    ("active",),
                )
            )
    for group in groups:
        label = f"{group.tool} ×{group.count}" if group.count > 1 else group.tool
        if group.head:
            label += f" - {group.head}"
        tags: tuple[str, ...] = ("crit",) if group.errors else ()
        activity.bars.append(Bar(label, group.start, seconds_between(group.start, group.end), tags))
    if result_ts is not None:
        bits = [str(result.get("subtype") or "result")]
        if turns is not None:
            bits.append(f"{turns} turns")
        if result.get("is_error"):
            bits.append("is_error")
        tags = ("crit", "milestone") if result.get("is_error") else ("milestone",)
        result_section.bars.append(
            Bar(
                (
                    f"result {', '.join(bits[:1])} ({', '.join(bits[1:])})"
                    if len(bits) > 1
                    else f"result {bits[0]}"
                ),
                result_ts,
                0.0,
                tags,
            )
        )

    with_result = sum(group.with_result for group in groups)
    parts = [
        f"Session and Result: `{stream_name}` - the first timestamped event"
        + (f" ({clock(first)})" if first is not None else "")
        + (
            f" to the `result` event ({clock(result_ts)})."
            if result_ts is not None
            else (
                f" to the last event ({clock(last)}); the stream has no `result` event, so the session is open."
                if last is not None
                else "; the stream has no timestamped event."
            )
        ),
        (
            f"Activity: one bar per `tool_use` block of the same file, from the block's event "
            f"timestamp to its `tool_result`'s ({with_result} of {drawn} calls have one; a call "
            f"without a result is drawn 1 s), consecutive calls of one tool starting under "
            f"{MERGE_WINDOW_S:g} s apart merged into one bar labelled `tool ×n` ({len(groups)} bars "
            f"from {drawn} calls)."
        ),
        (
            f"{untimed} tool call{'s' if untimed != 1 else ''} carried no timestamp and "
            f"{'are' if untimed != 1 else 'is'} not drawn; the `init` event carries none either."
        ),
        (
            "Every instant is the stream's own millisecond timestamp drawn at its second - none has "
            "only minute resolution. The harness gate and the scoring are in *Gantt - Harness*."
        ),
    ]
    return Gantt(
        title=title,
        sections=[session, activity, result_section],
        legend=ARM_AGENT_LEGEND,
        times=" ".join(parts),
    )


# --- splice and the CLI -------------------------------------------------------------------------


def _heading_pattern(heading: str) -> re.Pattern[str]:
    return re.compile(rf"^{re.escape(heading)}[ \t]*$", re.MULTILINE)


def splice(flow_text: str, heading: str, body: str) -> str:
    """Replace the body of the `heading` section (to the next `## ` line or EOF) with `body`,
    leaving every other byte of `flow_text` as it was.

    A missing heading is inserted, with its body, before `## Research dispatches` when the text
    has that heading, else appended at the end.
    """
    content = body.strip("\n")
    match = _heading_pattern(heading).search(flow_text)
    if match is not None:
        after = match.end()
        next_heading = flow_text.find("\n## ", after)
        if next_heading == -1:
            return flow_text[:after] + "\n\n" + content + "\n"
        return flow_text[:after] + "\n\n" + content + "\n" + flow_text[next_heading:]
    anchor = _heading_pattern(ANCHOR_HEADING).search(flow_text)
    if anchor is not None:
        before = flow_text[: anchor.start()]
        gap = "" if before.endswith("\n\n") or not before else "\n"
        return before + gap + heading + "\n\n" + content + "\n\n" + flow_text[anchor.start() :]
    if not flow_text:
        return heading + "\n\n" + content + "\n"
    base = flow_text if flow_text.endswith("\n") else flow_text + "\n"
    return base + "\n" + heading + "\n\n" + content + "\n"


_LENIENT_HEADINGS: dict[str, re.Pattern[str]] = {
    "harness": re.compile(r"^## Gantt\s*[-—–]\s*Harness[ \t]*$", re.MULTILINE | re.IGNORECASE),
    "x": re.compile(r"^## Gantt\s*[-—–]\s*arm X[ \t]*$", re.MULTILINE | re.IGNORECASE),
    "a": re.compile(r"^## Gantt\s*[-—–]\s*arm A[ \t]*$", re.MULTILINE | re.IGNORECASE),
    "b": re.compile(r"^## Gantt\s*[-—–]\s*arm B[ \t]*$", re.MULTILINE | re.IGNORECASE),
}


def find_heading(flow_text: str, key: str) -> str:
    """The FLOW's own spelling of a gantt heading (hyphen or dash, case), else the canonical one."""
    match = _LENIENT_HEADINGS[key].search(flow_text)
    return match.group(0).rstrip() if match is not None else HEADINGS[key]


def build(
    key: str,
    facts: Mapping[str, Any],
    events: Iterable[Any],
    trial: tuple[int, int] | None = None,
) -> Gantt:
    """The gantt behind one key: `harness`, `x`, `a` or `b`; `trial` as the arm gantts take it."""
    if key == "harness":
        return harness_gantt(facts, events)
    if key == "x":
        return arm_x_gantt(facts, trial)
    if key in ("a", "b"):
        return arm_agent_gantt(facts, key, trial)
    raise ValueError(f"unknown gantt {key!r}; one of {', '.join(KEYS)}")


def trials_of(facts: Mapping[str, Any], key: str) -> list[int]:
    """The trials an arm chart is drawn for: the numbers under `trials[<arm>]` of the dump
    of a run with several trials, ascending; `[]` for the harness chart - it is the run's - and
    for a run of one trial per arm, whose dump has no `trials`."""
    blocks = _dict(_dict(facts.get("trials")).get(key)) if key != "harness" else {}
    return sorted(int(n) for n in blocks if str(n).isdigit())


def trial_view(facts: Mapping[str, Any], key: str, number: int) -> Json:
    """The dump as an arm chart reads it, for one trial of a run with several: `arms[<arm>]` is
    that trial's block and, for arm X, `x` and `run.x_dir` are that trial's."""
    block = _dict(_get(facts, "trials", key, str(number)))
    view: Json = dict(facts)
    view["arms"] = {
        **_dict(facts.get("arms")),
        key: {name: value for name, value in block.items() if name != "x"},
    }
    if key == "x":
        view["x"] = block.get("x")
        view["run"] = {**_dict(facts.get("run")), "x_dir": _dict(block.get("x")).get("dir")}
    return view


def render_key(key: str, facts: Mapping[str, Any], events: Iterable[Any]) -> str:
    """The body of one `## Gantt …` section. A run of one trial per arm, and the harness chart of
    any run: one rendered chart. An arm of a run with several trials: one chart
    per trial, in trial order, each a whole fragment (mermaid block, legend, Times) with
    `trial n of N` in its title and read from that trial's record alone."""
    numbers = trials_of(facts, key)
    if not numbers:
        return render(build(key, facts, events))
    return "\n".join(
        render(build(key, trial_view(facts, key, n), events, (n, len(numbers)))) for n in numbers
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m autonomous_agent.harness.flow_gantt",
        description=(
            "Render the FLOW gantts of a recorded smoke-test run as mermaid blocks (with the legend "
            "and a Times paragraph), or splice them into a FLOW file."
        ),
    )
    parser.add_argument("run_dir", help="the run directory (<runs directory>/<run-id>)")
    parser.add_argument(
        "--only", choices=KEYS, help="render one gantt: harness, x, a or b (default: all four)"
    )
    parser.add_argument(
        "--into",
        type=Path,
        metavar="FLOW_FILE",
        help="replace the matching `## Gantt …` section(s) of this file instead of printing",
    )
    args = parser.parse_args(argv)
    run_dir = Path(args.run_dir)
    if not run_dir.is_dir():
        print(f"flow_gantt: {run_dir} is not a directory", file=sys.stderr)
        return 2
    into: Path | None = args.into
    if into is not None and not into.is_file():
        print(f"flow_gantt: {into} is not a file", file=sys.stderr)
        return 2
    facts = collect(run_dir)
    events = read_events(run_dir)
    keys = [args.only] if args.only else list(KEYS)
    blocks = {key: render_key(key, facts, events) for key in keys}
    if into is not None:
        text = into.read_text(encoding="utf-8")
        for key in keys:
            text = splice(text, find_heading(text, key), blocks[key])
        into.write_text(text, encoding="utf-8")
        print(f"flow_gantt: {len(keys)} gantt{'s' if len(keys) != 1 else ''} spliced into {into}")
        return 0
    sys.stdout.write("\n".join(f"{HEADINGS[key]}\n\n{blocks[key]}" for key in keys))
    return 0


if __name__ == "__main__":
    sys.exit(main())
