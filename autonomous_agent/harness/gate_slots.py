"""The gate's serialisation as a recorded, resizable width.

The arms of one run execute concurrently and every gate shares one cache (`.m2`, `.npm`), so
`abx_harness.GATE_LOCK` serialises the gates. The default width is 1 on both backends - a 2 vCPU
orchestrator session cannot run two installs faster than one. The width is a knob
(`AA_GATE_WIDTH`, read pre-spend
and written into `run-meta.json`) and every gate records the seconds it waited for its slot (`Slot`).

`GateSlots(1)` is lock-compatible: `acquire(blocking, timeout)`, `release()`, `locked()` and
the context manager behave as `threading.Lock`'s, so a probe of the lock from another thread
and every `with GATE_LOCK:` work as with a lock. Standard library only.
"""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Self

from autonomous_agent.harness import harness_config

#: The environment variable the width is read from pre-spend; unset means `DEFAULT_GATE_WIDTH`.
GATE_WIDTH_ENV = "AA_GATE_WIDTH"
#: One gate at a time - what suits the shared cache and the 2 vCPU session.
DEFAULT_GATE_WIDTH: int = harness_config.default("gate.width")


def configured_gate_width() -> int:
    """`[harness.gate] width` under the operator's overlay: the width when neither the flag
    nor the variable names one. A value under 1 is refused as the variable's is."""
    return _checked(int(harness_config.value("gate.width")), "[harness.gate] width")


def gate_width(env: Mapping[str, str]) -> int:
    """`AA_GATE_WIDTH` as a positive integer, `DEFAULT_GATE_WIDTH` when unset or blank-less absent.

    `0`, a negative number, a fraction or a word is a `ValueError` naming the variable: a width of
    zero is no gate, and a misspelling must fail loud before any arm is paid for."""
    raw = env.get(GATE_WIDTH_ENV)
    if raw is None:
        return configured_gate_width()
    text = raw.strip()
    try:
        width = int(text)
    except ValueError as exc:
        raise ValueError(
            f"{GATE_WIDTH_ENV}={raw!r} is not an integer; the gate width is a positive integer "
            f"(default {DEFAULT_GATE_WIDTH})"
        ) from exc
    return _checked(width, f"{GATE_WIDTH_ENV}={raw!r}")


#: What `resolve_gate_width` names as the origin of the width (run-meta's reader and the stderr line).
GATE_WIDTH_FLAG = "--gate-width"
GATE_WIDTH_DEFAULT_SOURCE = "default"


def resolve_gate_width(flag: int | None, env: Mapping[str, str]) -> tuple[int, str]:
    """The run's gate width and where it came from: the `--gate-width` flag when
    given, else `AA_GATE_WIDTH` (`gate_width`), else `DEFAULT_GATE_WIDTH` - `(width, source)` with
    source `--gate-width`, `AA_GATE_WIDTH` or `default`. A flag under 1 is a `ValueError` naming the
    flag, as the variable's refusal names the variable."""
    if flag is not None:
        return _checked(int(flag), f"{GATE_WIDTH_FLAG} {flag}"), GATE_WIDTH_FLAG
    if env.get(GATE_WIDTH_ENV) is not None:
        return gate_width(env), GATE_WIDTH_ENV
    return configured_gate_width(), GATE_WIDTH_DEFAULT_SOURCE


def _checked(width: int, what: str) -> int:
    if width < 1:
        raise ValueError(f"{what}: the gate width must be at least 1 (a width of 0 is no gate)")
    return width


# --- the gate containers' limits ---------------------------------------------------------------
#
# A gate container without a processor or memory limit takes what the box has beside running
# arms. Two settings, read where a gate container's argv is built: unset - the default - adds
# no option to the argv.

#: `--cpus <n>` for every gate container: a positive number (`2`, `1.5`).
GATE_CPUS_ENV = "AA_GATE_CPUS"
#: `--memory <size>` for every gate container: the runtime's own form (`6g`, `512m`, bytes).
GATE_MEMORY_ENV = "AA_GATE_MEMORY"
_MEMORY = re.compile(r"^[1-9]\d*(?:\.\d+)?[bkmgBKMG]?$|^0?\.\d*[1-9]\d*[bkmgBKMG]?$")


def _limit(env: Mapping[str, str], name: str, key: str) -> tuple[str | None, str]:
    """One limit and where it was set: the environment variable, else `[local.harness] <key>` of
    the project file under the operator's overlay; `None` when neither is."""
    raw = env.get(name)
    text = raw.strip() if isinstance(raw, str) else ""
    if text:
        return text, name
    configured = str(harness_config.value(key, "docker", env) or "").strip()
    return configured or None, f"[local.harness] {key}"


#: Why the limits do not apply to a gate that runs in the harness's own process.
IN_PROCESS_GATE_WHY = (
    "the gate runs in the harness's own process, not in a container: no processor or memory "
    "limit can be set on it"
)


def gate_limits_record(
    env: Mapping[str, str], *, in_process: bool = False
) -> dict[str, str | bool | None]:
    """`{"cpus", "memory"}` as the operator set them, `None` for one that is unset or blank - the
    run record's `gate_limits`. A value the runtime would refuse is a `ValueError` naming the
    variable (it fails before any arm is paid for).

    `in_process` is a gate that runs in the harness's own process - the
    hosted orchestrator's: no container takes the options, so the record says
    `{"applies": false, "why": IN_PROCESS_GATE_WHY}` beside the two values as they were set."""
    cpus, cpus_source = _limit(env, GATE_CPUS_ENV, "gate.cpus")
    memory, memory_source = _limit(env, GATE_MEMORY_ENV, "gate.memory")
    if cpus is not None:
        try:
            positive = float(cpus) > 0
        except ValueError:
            positive = False
        if not positive:
            raise ValueError(f"{cpus_source}={cpus!r}: a positive number of processors (2, 1.5)")
    if memory is not None and not _MEMORY.match(memory):
        raise ValueError(
            f"{memory_source}={memory!r}: a size as the container runtime takes it (6g, 512m)"
        )
    if in_process:
        return {"applies": False, "why": IN_PROCESS_GATE_WHY, "cpus": cpus, "memory": memory}
    return {"cpus": cpus, "memory": memory}


def gate_container_limits(env: Mapping[str, str]) -> list[str]:
    """The options a gate container's `run` gains, right after `--rm`: `--cpus <n>` and
    `--memory <size>` for the settings that are set, `[]` when neither is."""
    record = gate_limits_record(env)
    argv: list[str] = []
    if record["cpus"] is not None:
        argv += ["--cpus", str(record["cpus"])]
    if record["memory"] is not None:
        argv += ["--memory", str(record["memory"])]
    return argv


def gate_limits_line(env: Mapping[str, str], *, in_process: bool = False) -> str:
    """The launch line; `""` when no limit is set. For a gate in the harness's own process
    a limit that is set is said not to apply."""
    argv = gate_container_limits(env)
    if not argv:
        return ""
    if in_process:
        return f"gate limits: not applied ({' '.join(argv)}) - {IN_PROCESS_GATE_WHY}"
    return f"gate limits: {' '.join(argv)}"


# --- what gates in sequence cost a run -----------------------------------------------------------
#
# With one gate at a time a trial waits for the slot
# and, under `--defer-gates`, for its own arm's gate worker. Each gate row carries the two waits;
# the run record carries them per trial and summed, so the cost of the sequence is one figure.


def _clock(seconds: float) -> str:
    """The duration rule: `N s` under a minute, `mm:ss` under an hour, `h:mm:ss` from an hour."""
    total = round(seconds)
    if total < 60:
        return f"{total} s"
    minutes, secs = divmod(total, 60)
    if total < 3600:
        return f"{minutes:02d}:{secs:02d}"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}"


def gate_wait_record(
    waits: Iterable[tuple[str, int, float, float]], *, width: int | None
) -> dict[str, Any]:
    """The run record's `gate_wait` from `(arm, trial, slot wait, queue wait)` of every trial whose
    gate ran: `gate_wait_s` per trial (`<arm>-<trial>`: the seconds between the trial's arm end
    and its gate's start - the two waits summed), `total_s`, `gates`, the `width` and the trial
    that waited `longest` (`None` without a gate)."""
    per_trial = {
        f"{arm}-{trial}": round(max(float(slot), 0.0) + max(float(queued), 0.0), 3)
        for arm, trial, slot, queued in waits
    }
    longest = max(per_trial, key=lambda key: per_trial[key]) if per_trial else None
    return {
        "gate_wait_s": per_trial,
        "total_s": round(sum(per_trial.values()), 3),
        "gates": len(per_trial),
        "width": width,
        "longest": longest,
    }


def gate_wait_text(record: Mapping[str, Any]) -> str:
    """`<total> over <n> gates at width <w> (longest <trial> <wait>)`, or `none (no gate ran)`."""
    gates = int(record.get("gates") or 0)
    if not gates:
        return "none (no gate ran)"
    per_trial = record.get("gate_wait_s") or {}
    longest = record.get("longest")
    width = record.get("width")
    at = f" at width {width}" if width else ""
    tail = f" (longest {longest} {_clock(float(per_trial.get(longest, 0.0)))})" if longest else ""
    plural = "" if gates == 1 else "s"
    return f"{_clock(float(record.get('total_s') or 0.0))} over {gates} gate{plural}{at}{tail}"


def gate_wait_line(record: Mapping[str, Any]) -> str:
    """The harness-exit line of `gate_wait_record`."""
    return f"gate wait: {gate_wait_text(record)}"


@dataclass(frozen=True)
class Slot:
    """What one holder learned on entry: how long it waited for the slot and how many there are."""

    waited_s: float
    width: int
    #: The wall clock (epoch seconds) at the moment the slot was taken - when the holder's work
    #: really started; the request was ``waited_s`` earlier.
    taken_at: float = 0.0


class GateSlots:
    """`width` concurrent holders, lock-compatible, with the wait measured per holder.

    A `threading.Condition` over a counter rather than a `BoundedSemaphore`, so `locked()` and
    `resize()` can read and change the width under the same lock the takers use. `resize` refuses
    while any slot is held: the width is set once pre-spend (`abx_benchmark` reads `gate_width`), and
    a gate must never see the room it was admitted into shrink under it.
    """

    def __init__(
        self,
        width: int = DEFAULT_GATE_WIDTH,
        *,
        clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
    ) -> None:
        self._width = _checked(width, f"GateSlots({width})")
        self._held = 0
        self._cv = threading.Condition()
        self._clock = clock
        self._wall = wall

    @property
    def width(self) -> int:
        return self._width

    def acquire(self, blocking: bool = True, timeout: float | None = -1) -> bool:
        """`threading.Lock.acquire`'s contract: block (optionally up to `timeout` seconds; `-1` or
        `None` = forever) until a slot is free, or return `False` at once with `blocking=False`."""
        with self._cv:
            if self._held < self._width:
                self._held += 1
                return True
            if not blocking:
                return False
            wait = None if timeout is None or timeout < 0 else timeout
            if not self._cv.wait_for(lambda: self._held < self._width, timeout=wait):
                return False
            self._held += 1
            return True

    def release(self) -> None:
        with self._cv:
            if self._held == 0:
                raise RuntimeError("release of a gate slot that is not held")
            self._held -= 1
            self._cv.notify()

    def locked(self) -> bool:
        """Whether no slot is free - `threading.Lock.locked()` for width 1."""
        with self._cv:
            return self._held >= self._width

    def resize(self, width: int) -> None:
        """Set the width; refused (`RuntimeError`) while a slot is held, `ValueError` under 1."""
        with self._cv:
            if self._held:
                raise RuntimeError(
                    f"the gate width cannot change while {self._held} gate(s) hold a slot "
                    f"(width {self._width})"
                )
            self._width = _checked(width, f"GateSlots.resize({width})")
            self._cv.notify_all()

    def __enter__(self) -> Self:
        self.acquire()
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()

    @contextmanager
    def slot(self) -> Iterator[Slot]:
        """Hold one slot for the block and yield how long the taker waited (3 dp), the width and
        the wall clock at the moment the slot was taken (``taken_at``)."""
        since = self._clock()
        self.acquire()
        waited = round(self._clock() - since, 3)
        taken_at = self._wall()
        try:
            yield Slot(waited_s=waited, width=self._width, taken_at=taken_at)
        finally:
            self.release()
