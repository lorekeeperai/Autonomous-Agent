"""The same ad hoc arm launch several times, one after another, and the spread of its figures.

`run_repeated(n, run_once)` calls the command's single launch `n` times in sequence - never two at
once - and stops early only when a launch was refused before anything started: the same refusal
would repeat. `summary_lines(records)` is what the command prints after the last run: one line per
run and, per arm, the minimum, median and maximum of duration and list cost over the runs the arm
completed, with how many runs passed their gate.

Nothing here launches, reads a run directory or prints: the local command and the hosted client
hand in their own single launch and print the lines.
"""

from __future__ import annotations

import argparse
import math
import re
import statistics
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

#: The status of an arm that completed; only such runs enter the spread.
STATUS_OK = "ok"
NOT_RECORDED = "not recorded"
REPEAT_HELP = (
    "run the same launch N times, one after another, each as its own run, and print the spread "
    "(minimum, median, maximum of duration and list cost per arm) after the last (default 1)"
)

_ARM_LINE = re.compile(
    r"^\s*arm (?P<arm>\S+): (?P<status>.+?) in (?P<took>.+?), "
    r"(?:list cost \$(?P<cost>[0-9][0-9,]*(?:\.[0-9]+)?)|cost not recorded)"
    r"(?: - (?P<note>.*))?$"
)
_SECONDS = re.compile(r"\(?([0-9][0-9,]*) s\)?$")


@dataclass(frozen=True)
class ArmFigures:
    """One arm's figures in one run. `gate_passed` is `None` when the run does not say."""

    arm: str
    status: str
    duration_s: float | None = None
    cost_usd: float | None = None
    gate_passed: bool | None = None
    coverage: str = ""
    reason: str = ""


@dataclass(frozen=True)
class RunRecord:
    """One run of the loop: its id, its exit code, its arms' figures and, for a run that failed or
    was never launched, why."""

    run_id: str
    exit_code: int
    arms: tuple[ArmFigures, ...] = ()
    reason: str = ""
    launched: bool = True


def repeat_count(value: str) -> int:
    """`--repeat N`: an integer of at least 1."""
    try:
        count = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"--repeat takes an integer of at least 1, not {value!r}"
        ) from None
    if count < 1:
        raise argparse.ArgumentTypeError(f"--repeat takes an integer of at least 1, not {count}")
    return count


def add_repeat_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--repeat", type=repeat_count, default=1, metavar="N", help=REPEAT_HELP)


def spread(values: Iterable[float]) -> tuple[float, float, float]:
    """`(minimum, median, maximum)`; a `ValueError` without a value."""
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("no value to take a spread of")
    return ordered[0], float(statistics.median(ordered)), ordered[-1]


def duration_text(seconds: float | None) -> str:
    """Seconds under a minute, `mm:ss` under an hour, `hh:mm:ss` from there."""
    if seconds is None or isinstance(seconds, bool) or not math.isfinite(seconds) or seconds < 0:
        return NOT_RECORDED
    whole = round(seconds)
    if whole < 60:
        return f"{whole} s"
    hours, rest = divmod(whole, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


def cost_text(cost: float | None) -> str:
    return f"${cost:.2f}" if cost is not None else NOT_RECORDED


def _duration_of(text: str) -> float | None:
    found = _SECONDS.search(text.strip())
    return float(found.group(1).replace(",", "")) if found else None


def figures_from_closing(lines: Iterable[str]) -> tuple[ArmFigures, ...]:
    """The arms of a run's closing summary (`arm B: ok in 02:05 (125 s), list cost $1.50 - <what
    the gate verified>`), in the order printed. The gate's verdict is not on those lines."""
    found: list[ArmFigures] = []
    for line in lines:
        match = _ARM_LINE.match(str(line))
        if match is None:
            continue
        cost = match.group("cost")
        found.append(
            ArmFigures(
                arm=match.group("arm"),
                status=match.group("status"),
                duration_s=_duration_of(match.group("took")),
                cost_usd=float(cost.replace(",", "")) if cost else None,
                coverage=match.group("note") or "",
            )
        )
    return tuple(found)


def run_repeated(n: int, run_once: Callable[[int], RunRecord]) -> tuple[list[RunRecord], int]:
    """Call `run_once(1)` … `run_once(n)` in sequence and return the records with the loop's exit
    code: 0 when every run's was 0, else the first that was not. A run that was not launched ends
    the loop."""
    records: list[RunRecord] = []
    for index in range(1, n + 1):
        record = run_once(index)
        records.append(record)
        if not record.launched:
            break
    return records, next((r.exit_code for r in records if r.exit_code != 0), 0)


def _gate_text(passed: bool | None) -> str:
    if passed is None:
        return f"gate {NOT_RECORDED}"
    return "gate passed" if passed else "gate not passed"


def _arm_text(figures: ArmFigures) -> str:
    status = figures.status + (f" ({figures.reason})" if figures.reason else "")
    text = (
        f"arm {figures.arm}: {status} in {duration_text(figures.duration_s)}, "
        f"list cost {cost_text(figures.cost_usd)}, {_gate_text(figures.gate_passed)}"
    )
    return text + (f" - {figures.coverage}" if figures.coverage else "")


def _run_line(index: int, record: RunRecord) -> str:
    parts = [record.reason] if record.reason else []
    arms = "; ".join(_arm_text(figures) for figures in record.arms)
    if arms:
        parts.append(arms)
    body = " - ".join(parts) or f"exit code {record.exit_code}"
    return f"  run {record.run_id or index}: {body}"


def _spread_text(values: Sequence[float], render: Callable[[float], str]) -> str:
    if not values:
        return NOT_RECORDED
    low, middle, high = spread(values)
    return f"min {render(low)} / median {render(middle)} / max {render(high)}"


def summary_lines(records: Sequence[RunRecord]) -> list[str]:
    """The header, one line per run, and one line per arm over the launched runs."""
    count = len(records)
    passed = sum(1 for record in records if record.exit_code == 0)
    lines = [f"repeat: {count} run{'' if count == 1 else 's'}, {passed} with exit code 0"]
    lines += [_run_line(index, record) for index, record in enumerate(records, start=1)]
    launched = [record for record in records if record.launched]
    arms: list[str] = []
    for record in launched:
        arms += [figures.arm for figures in record.arms if figures.arm not in arms]
    for arm in arms:
        rows = [figures for record in launched for figures in record.arms if figures.arm == arm]
        done = [figures for figures in rows if figures.status == STATUS_OK]
        durations = [f.duration_s for f in done if f.duration_s is not None]
        costs = [f.cost_usd for f in done if f.cost_usd is not None]
        gated = sum(1 for figures in rows if figures.gate_passed)
        lines.append(
            f"  arm {arm}: completed {len(done)} of {len(launched)} runs; "
            f"duration {_spread_text(durations, duration_text)}; "
            f"list cost {_spread_text(costs, cost_text)}; "
            f"gate passed in {gated} of {len(launched)} runs"
        )
    return lines
