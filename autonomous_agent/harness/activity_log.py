"""The harness activity log: one JSONL file per run recording what the operator and the harness did.

`<run-dir>/harness-activity.jsonl` holds one JSON object per line - an `Event` with a UTC
timestamp, who acted (`agent` = the operator's steps, `harness` = `autonomous_agent.harness.arm_run`), which
step, and whether the step started, ended or simply happened (`mark`). The harness gantt is
drawn from these events, so the record covers the activities no other file times: the pre-launch
cleanup and its sub-steps, the credential refresh, the dry run, the launch, the archive and the
steps that follow a run.

Two writers share the file. The operator's steps call the CLI::

    python -m autonomous_agent.harness.activity_log <run-dir> mark <step> <start|end|mark> [--note N] [--data k=v ...]
    python -m autonomous_agent.harness.activity_log --runs-root <root> --run-id <id> mark <step> <phase> [...]

The second form is for the steps that run before the harness has created the run directory: the
CLI creates it and writes the file the harness will later append to. The harness itself imports
`append` and wraps its calls in its own `try`/`except`; `append` raises on a bad actor, phase or
step so a programming error is loud at the one place that can afford it, the CLI.

Reading: `read_events` returns every well-formed line as an `Event` (a missing file is no events; a
malformed line is skipped, and `read_log` says how many were). `spans` pairs each step's `start`
with its next `end` into a `Span`: a `start` that never ends is *open*, a lone `end` or a `mark` is
an *instant*. Steps are paired per actor, so the harness's and the agent's events never close each
other's intervals.

A leaf: standard library only.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, get_args

#: The file every run's activity goes to, beside `trials.jsonl` and `harness.log`.
LOG_NAME = "harness-activity.jsonl"

Actor = Literal["agent", "harness"]
Phase = Literal["start", "end", "mark"]
SpanKind = Literal["span", "open", "instant"]
_Key = tuple[Actor, str]  # (actor, step): the pairing key of `spans`

ACTORS: tuple[str, ...] = get_args(Actor)
PHASES: tuple[str, ...] = get_args(Phase)

_REQUIRED_FIELDS = ("ts", "actor", "step", "phase")


@dataclass(frozen=True)
class Event:
    """One line of the log.

    `ts` is ISO-8601 UTC with microseconds (`2026-10-02T14:40:00.123456+00:00`), so lines sort as
    strings in time order. `data` is a small JSON object; the CLI writes every value as a string.
    """

    ts: str
    actor: Actor
    step: str
    phase: Phase
    note: str | None = None
    data: dict[str, Any] | None = None

    @property
    def when(self) -> datetime:
        return datetime.fromisoformat(self.ts)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, separators=(", ", ": "))


@dataclass(frozen=True)
class ActivityLog:
    """What `read_log` found: the events in file order and how many lines it could not read."""

    path: Path
    events: list[Event]
    malformed: int


@dataclass(frozen=True)
class Span:
    """A step's interval: a `start` paired with its next `end`, or a single event.

    `kind` is `span` (both ends recorded), `open` (a `start` with no `end`, `end` is None) or
    `instant` (a `mark`, or an `end` whose `start` was never written; `end == start`). `note` is
    the last note either event carried; `data` merges the start's and the end's, the end winning.
    """

    actor: Actor
    step: str
    start: str
    end: str | None
    kind: SpanKind
    note: str | None = None
    data: dict[str, Any] | None = None

    @property
    def seconds(self) -> float | None:
        if self.end is None:
            return None
        return (
            datetime.fromisoformat(self.end) - datetime.fromisoformat(self.start)
        ).total_seconds()


def log_path(run_dir: Path | str) -> Path:
    return Path(run_dir) / LOG_NAME


def now_iso() -> str:
    """The timestamp format every event carries: UTC, microseconds, explicit offset."""
    return datetime.now(UTC).isoformat(timespec="microseconds")


def canonical_ts(ts: str) -> str:
    """`ts` as the log writes it: parsed as ISO-8601, converted to UTC, microseconds, explicit
    offset - so an instant captured elsewhere sorts with the ones stamped here. A naive or
    unparsable value is a `ValueError`: a log mixing naive and aware stamps would not sort."""
    try:
        parsed = datetime.fromisoformat(ts)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"ts must be an ISO-8601 timestamp, not {ts!r}") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"ts must carry a UTC offset such as +00:00 or Z, not {ts!r}")
    return parsed.astimezone(UTC).isoformat(timespec="microseconds")


def append(
    run_dir: Path | str,
    actor: Actor,
    step: str,
    phase: Phase,
    note: str | None = None,
    data: Mapping[str, Any] | None = None,
    ts: str | None = None,
) -> Event:
    """Append one event to `<run_dir>/harness-activity.jsonl`, creating the directory.

    Raises `ValueError` for an actor or phase outside the contract, an empty step or a `ts` that
    is not an aware ISO-8601 instant - before anything is written. The harness guards its own
    calls; the CLI reports the message and exits 2.

    `ts` is for a step whose instant was captured before the run directory existed - the
    harness's Lorekeeper health check runs before `run_dir.mkdir` - and is canonicalised by
    `canonical_ts`; `None`, the default, stamps now.
    """
    if actor not in ACTORS:
        raise ValueError(f"actor must be one of {', '.join(ACTORS)}, not {actor!r}")
    if phase not in PHASES:
        raise ValueError(f"phase must be one of {', '.join(PHASES)}, not {phase!r}")
    if not step or not step.strip():
        raise ValueError("step must be a non-empty name such as 'cleanup' or 'arm.a'")
    event = Event(
        ts=canonical_ts(ts) if ts is not None else now_iso(),
        actor=actor,
        step=step,
        phase=phase,
        note=note,
        data=dict(data) if data is not None else None,
    )
    path = log_path(run_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(event.to_json() + "\n")
    return event


def _parse_event(line: str) -> Event | None:
    """One line to an Event, or None when the line is not one (the caller counts it)."""
    try:
        row = json.loads(line)
    except json.JSONDecodeError:
        return None
    if not isinstance(row, dict):
        return None
    if any(not isinstance(row.get(field), str) for field in _REQUIRED_FIELDS):
        return None
    if row["actor"] not in ACTORS or row["phase"] not in PHASES:
        return None
    note = row.get("note")
    data = row.get("data")
    if note is not None and not isinstance(note, str):
        return None
    if data is not None and not isinstance(data, dict):
        return None
    return Event(
        ts=row["ts"],
        actor=row["actor"],
        step=row["step"],
        phase=row["phase"],
        note=note,
        data=data,
    )


def read_log(run_dir: Path | str) -> ActivityLog:
    """Every well-formed event in file order, with the count of lines that were not events."""
    path = log_path(run_dir)
    if not path.exists():
        return ActivityLog(path=path, events=[], malformed=0)
    events: list[Event] = []
    malformed = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        event = _parse_event(line)
        if event is None:
            malformed += 1
            continue
        events.append(event)
    return ActivityLog(path=path, events=events, malformed=malformed)


def read_events(run_dir: Path | str) -> list[Event]:
    """The events of a run; a missing file reads as none, a malformed line is skipped."""
    return read_log(run_dir).events


def _merged_data(
    first: Mapping[str, Any] | None, second: Mapping[str, Any] | None
) -> dict[str, Any] | None:
    if first is None and second is None:
        return None
    merged: dict[str, Any] = dict(first or {})
    merged.update(second or {})
    return merged


def spans(events: Sequence[Event]) -> list[Span]:
    """Pair each (actor, step)'s `start` with its next `end`; keep lone events as instants.

    Events are taken in the order given (the file's order, which is time order). A second `start`
    for a step still open closes the first as `open` and begins a new interval. The result is in the
    order the intervals began.
    """
    ordered: list[tuple[int, Span]] = []
    open_starts: dict[_Key, tuple[int, Event]] = {}

    def close_open(key: _Key) -> None:
        index, start = open_starts.pop(key)
        ordered.append(
            (
                index,
                Span(
                    actor=start.actor,
                    step=start.step,
                    start=start.ts,
                    end=None,
                    kind="open",
                    note=start.note,
                    data=_merged_data(start.data, None),
                ),
            )
        )

    for index, event in enumerate(events):
        key: _Key = (event.actor, event.step)
        if event.phase == "start":
            if key in open_starts:
                close_open(key)
            open_starts[key] = (index, event)
        elif event.phase == "end" and key in open_starts:
            start_index, start = open_starts.pop(key)
            ordered.append(
                (
                    start_index,
                    Span(
                        actor=start.actor,
                        step=start.step,
                        start=start.ts,
                        end=event.ts,
                        kind="span",
                        note=event.note if event.note is not None else start.note,
                        data=_merged_data(start.data, event.data),
                    ),
                )
            )
        else:  # a `mark`, or an `end` whose start was never written
            ordered.append(
                (
                    index,
                    Span(
                        actor=event.actor,
                        step=event.step,
                        start=event.ts,
                        end=event.ts,
                        kind="instant",
                        note=event.note,
                        data=_merged_data(event.data, None),
                    ),
                )
            )
    for key in list(open_starts):
        close_open(key)
    ordered.sort(key=lambda item: item[0])
    return [span for _, span in ordered]


def _parse_data(pairs: Sequence[str]) -> dict[str, str] | None:
    """`--data k=v` arguments to a dict of strings; a pair without `=` is a usage error."""
    if not pairs:
        return None
    data: dict[str, str] = {}
    for pair in pairs:
        key, separator, value = pair.partition("=")
        if not separator or not key:
            raise argparse.ArgumentTypeError(f"--data expects k=v, got {pair!r}")
        data[key] = value
    return data


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m autonomous_agent.harness.activity_log",
        description=(
            "Append one event to a run's harness-activity.jsonl. Name the run directory, or "
            "--runs-root and --run-id for a run the harness has not created yet."
        ),
    )
    parser.add_argument(
        "run_dir",
        nargs="?",
        type=Path,
        metavar="run-dir",
        help="the run directory (created if missing); omit when using --runs-root/--run-id",
    )
    parser.add_argument("--runs-root", type=Path, help="the runs directory")
    parser.add_argument("--run-id", help="the run id under --runs-root")
    parser.add_argument("command", choices=("mark",), help="the only command: mark")
    parser.add_argument("step", help="the step name, e.g. cleanup, cleanup.leftovers, launch")
    parser.add_argument("phase", choices=PHASES, help="start, end or mark")
    parser.add_argument(
        "--actor", choices=ACTORS, default="agent", help="who acts (default: agent)"
    )
    parser.add_argument("--note", help="a free-text note")
    parser.add_argument(
        "--data",
        action="append",
        default=[],
        metavar="k=v",
        help="a data field, repeatable; values are kept as strings",
    )
    return parser


def _resolve_run_dir(parser: argparse.ArgumentParser, args: argparse.Namespace) -> Path:
    run_dir: Path | None = args.run_dir
    runs_root: Path | None = args.runs_root
    run_id: str | None = args.run_id
    if run_dir is not None and (runs_root is not None or run_id is not None):
        parser.error("give either run-dir or --runs-root with --run-id, not both")
    if run_dir is not None:
        return run_dir
    if runs_root is None or run_id is None:
        parser.error("a run-dir, or both --runs-root and --run-id, is required")
    if not run_id.strip() or Path(run_id).name != run_id:
        parser.error(f"--run-id must be a single directory name, got {run_id!r}")
    return runs_root / run_id


def main(argv: Sequence[str] | None = None) -> int:
    """`python -m autonomous_agent.harness.activity_log … mark …`: append the event, print it, exit 0."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    run_dir = _resolve_run_dir(parser, args)
    try:
        data = _parse_data(args.data)
    except argparse.ArgumentTypeError as exc:
        parser.error(str(exc))
    try:
        event = append(run_dir, args.actor, args.step, args.phase, note=args.note, data=data)
    except (ValueError, OSError) as exc:
        print(f"activity_log: {exc}", file=sys.stderr)
        return 2
    print(event.to_json())
    return 0


if __name__ == "__main__":  # pragma: no cover - the module form is the operator's entry point
    sys.exit(main())
