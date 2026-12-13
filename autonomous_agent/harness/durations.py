"""Wall-clock durations as the reports print them.

A duration over 120 seconds is written as `mm:ss` with the total seconds in parentheses; once the
minutes exceed 59 it is written with hours, `6:34:59 (23,699 s)`, no leading zero on the hours.
One function serves every site that prints a **measured** duration - the benchmark report's
executive-summary and per-trial rows, its `## Trials and statistics` per-trial column and aggregate
mean, the arm-scheduling cell's overlap and the benchmark's stderr verdict line - so the shape
cannot drift between them.

What it does not touch: caps and timeouts (`cap 9000s`, `--agent-timeout` - configuration, not
measurement), the cost and wall-clock *ratios* (`3.25×`), the CV percentages, and every figure on
disk (`wall_clock_s`, `overlap_s` stay numbers in the journal, `orchestration.json` and run-meta),
so a re-render of a run changes no figure.
"""

from __future__ import annotations

import math

#: Above this many seconds a duration renders as `mm:ss (N s)`; up to and including it, as `N s`.
WALL_CLOCK_MMSS_ABOVE_S = 120
#: From this many seconds (rounded) a duration renders as `H:MM:SS (N s)`, hours unpadded.
WALL_CLOCK_HOURS_FROM_S = 3600


def wall_clock_text(seconds: float | None, *, blank: str = "—") -> str:
    """A measured duration: `N s` up to 120 s, `mm:ss (N s)` above it, `H:MM:SS (N s)` from 3,600 s.

    `1733.4 -> "28:53 (1,733 s)"`, `100 -> "100 s"`, `121 -> "02:01 (121 s)"`,
    `23698.7 -> "6:34:59 (23,699 s)"`. Minutes fold into hours from 3,600 s with no leading
    zero on the hours (`5690 -> "1:34:50 (5,690 s)"`). The 120 s threshold is applied to the
    measured value and the digits to its rounding, so `119.6` is `120 s` and `120.4` is
    `02:00 (120 s)`; the hour boundary is on the rounded value, so `3599.4` is `59:59 (3,599 s)`
    and `3599.6` is `1:00:00 (3,600 s)` - the seconds in parentheses and the clock always agree.

    Never raises on what a journal can hold: `None`, a string, a boolean, a negative number or
    a non-finite float are not durations and render as `blank`: one bad cell must not lose the
    report.
    """
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
        return blank
    if not math.isfinite(seconds) or seconds < 0:
        return blank
    total = round(seconds)
    if seconds <= WALL_CLOCK_MMSS_ABOVE_S:
        return f"{total:,} s"
    if total < WALL_CLOCK_HOURS_FROM_S:
        minutes, rest = divmod(total, 60)
        return f"{minutes:02d}:{rest:02d} ({total:,} s)"
    hours, rest = divmod(total, WALL_CLOCK_HOURS_FROM_S)
    minutes, rest = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{rest:02d} ({total:,} s)"
