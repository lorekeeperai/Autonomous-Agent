"""The orchestrator: the selected arms run at once, one worker each, and one record per run.

    orchestrator = ArmOrchestrator(arms, scheduling=scheduling_for(arms, sequential=args.sequential))
    outcomes = orchestrator.run(job)          # job(arm) -> the trials that arm journalled
    orchestrator.write_record(run_dir)        # orchestration.json, beside the journal

**What this is for.** A selection of two or more arms runs **concurrently by default**, so a
three-arm run takes the longest arm's wall clock rather than the sum. The orchestrator is
deterministic code rather than a model: it collects each arm's outcome (`ArmOutcome` - the trials
the arm journalled, the harness exception it raised if any, when it started and finished), analyses
them (which arms overlapped and for how long, `overlap_s`; which arm produced nothing), summarises
them into `orchestration.json` (`write_record`) plus one deviation sentence
(`scheduling_deviation`), and hands the entry point's own renderer what it needs to generate
`ABX_BENCHMARK_REPORT.md` (`read_record`, `scheduling_cell`).
No model writes
any part of a report: every figure derives from the journal, and a re-render changes
nothing.

**Threads, not processes, and why that is safe here.** Arm A and arm B are one `subprocess.run`
each (the agent CLI); arm X drives the pipeline in-process through `asyncio.run`, which is fine in
a worker thread because `cli.drive` installs no signal handler. The work is I/O-bound, so one
process shares the gate object, the Maven baseline and the journal without any re-entry plumbing.
Three things are shared and are serialised where they live: journal appends and `results.json`
writes (`Journal`, one lock per run), `git worktree add`/`remove` on the one corpus checkout
(`corpus.WORKTREE_LOCK`), and the Maven gate (`abx_harness.GATE_LOCK` - two `mvn` runs sharing
one `.m2` are not safe). The gate runs after an arm's own clock has stopped, so serialising it
moves no wall-clock figure. Nothing a worker does mutates `os.environ`; `export_role_models` and
the preflight wall run once, in `main`, before the first worker starts.

**Inside a worker.** An arm's trials run in order - journalled before anything else can fail,
the cost ceiling checked between arm-X trials, recorded trials skipped on resume - so at most
one pipeline run is in flight in the process. What concurrency moves is the *wall clock*: arms
sharing one box, one
Bedrock quota and one Lorekeeper store may run slower, or retry more, than alone. That is why a
concurrent run is a **disclosed deviation** (`scheduling_deviation`), written into the single
pre-spend `run-meta` write so a re-render carries it, and why both reports render an *arm
scheduling* row (`scheduling_cell`) - `not recorded` for a run directory without the record,
which under-claims rather than invents.

**The last arm in spend order runs on the calling thread.** Arm X, whenever it is selected: a
`KeyboardInterrupt` reaches the pipeline directly (it is never captured here -
only `Exception` becomes an `ArmOutcome.error`), while the terminal's SIGINT reaches the agent
arms' `claude` children directly, so their workers see a non-zero exit, journal the interrupted
trial as `error`, and the process exits once they return. A harness exception inside one arm is
that arm's outcome and the other arms finish: a raise out of one arm never takes the other arms'
remaining trials with it.
"""

from __future__ import annotations

import json
import queue
import sys
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from autonomous_agent.harness.abx_harness import (
    ARM_NAMING,
    CostCeiling,
    Trial,
    append_journal,
    write_results,
)
from autonomous_agent.harness.durations import wall_clock_text
from autonomous_agent.harness.task import Task

#: The two ways a run may schedule its arms. Recorded in `orchestration.json` and rendered in
#: both reports; a run directory without the record renders as *not recorded*.
SCHEDULING_CONCURRENT = "concurrent"
SCHEDULING_SEQUENTIAL = "sequential"
SCHEDULINGS = (SCHEDULING_CONCURRENT, SCHEDULING_SEQUENTIAL)

#: The orchestrator's own record, beside `trials.jsonl`. **Not `run-meta.json`**: both entry
#: points' `main` write run-meta exactly once, pre-spend, and `test_abx_harness.py` pins that with
#: an AST scan; this file is written after the arms finish and is a different kind of fact.
RECORD_NAME = "orchestration.json"

#: What a report says when a run directory holds no record - a run that predates the record, and
#: any run that died before its arms returned. It under-claims; it never invents.
NOT_RECORDED = "not recorded (run predates the orchestration record)"


def scheduling_for(arms: Sequence[str], *, sequential: bool) -> str:
    """Concurrent for two or more arms unless `--sequential` was passed; one arm is sequential."""
    if sequential or len(arms) < 2:
        return SCHEDULING_SEQUENTIAL
    return SCHEDULING_CONCURRENT


def scheduling_deviation(arms: Sequence[str], scheduling: str) -> str:
    """The disclosed deviation of a concurrent multi-arm run; `""` when there is none to disclose.

    Written into the deviation list *before* the single pre-spend run-meta write, so the sentence
    rides that write and a re-render renders it - the same route the mono-layout confound takes.
    """
    if len(arms) < 2 or scheduling != SCHEDULING_CONCURRENT:
        return ""
    return (
        "arms ran concurrently (the default for two or more arms; pass `--sequential` for the "
        "cheapest-first order): wall-clock figures were measured under shared load — one box, one "
        "Bedrock quota, one Lorekeeper store — and do not pool with a sequential generation, and "
        "the cheapest-first fail-fast order did not apply"
    )


@dataclass
class ArmOutcome:
    """What one arm's job produced: its trials, or the harness error that ended it, and its span.

    `trials` are the rows the job returned - it journalled them itself through the `Journal` -
    so a job that raised half-way still has its earlier trials on disk and here. `error` is
    `"<Type>: <message>"` for an `Exception` the job raised and `""` otherwise; a
    `BaseException` (`KeyboardInterrupt`) is never captured into it.
    """

    arm: str
    started_at: float
    finished_at: float
    trials: list[Trial] = field(default_factory=list)
    error: str = ""

    @property
    def wall_clock_s(self) -> float:
        return max(0.0, self.finished_at - self.started_at)

    def as_dict(self) -> dict[str, Any]:
        return {
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "wall_clock_s": round(self.wall_clock_s, 3),
            "trials": len(self.trials),
            "error": self.error,
        }


class Journal:
    """The run's trial list, `trials.jsonl` and `trials.json`, appended under one lock.

    After every trial - `trials.append(t)`, `append_journal(run_dir, t)`,
    `write_results(run_dir, task, trials, ceiling)` - behind a
    lock so that two arms finishing at once cannot interleave a journal line or write
    `results.json` from a stale list. `snapshot` is what the cost ceiling reads: a copy, so a
    caller iterating it is never surprised by an append from another arm.
    """

    def __init__(
        self,
        run_dir: Path,
        task: Task,
        *,
        ceiling: CostCeiling | None = None,
        trials: Iterable[Trial] = (),
    ) -> None:
        self.run_dir = run_dir
        self.task = task
        self.ceiling = ceiling
        self._trials: list[Trial] = list(trials)
        self._lock = threading.Lock()

    def append(self, trial: Trial) -> None:
        with self._lock:
            self._trials.append(trial)
            # Persist before anything else can fail.
            append_journal(self.run_dir, trial)
            write_results(self.run_dir, self.task, self._trials, self.ceiling)

    def snapshot(self) -> list[Trial]:
        with self._lock:
            return list(self._trials)

    def __len__(self) -> int:
        with self._lock:
            return len(self._trials)


class DeferredGates:
    """One arm's gate worker under `--defer-gates`: the second step of each of
    the arm's trials - scoring, the gate, the teardown, the journal row - taken in the order the
    sessions ended, on one thread named `gate-<arm>`, while the arm's own worker runs the next
    trial's session.

    **One worker per arm, first in first out**, so an arm's rows reach the journal in trial order
    with the option as without it, and "the arm's last row" is the same row either way. The
    gate itself takes a slot of `abx_harness.GATE_LOCK` inside the finish: the width bounds
    the gates across arms, and at most one gate per arm runs at a time whatever
    the width.

    `submit(row, finish, abandon)` queues one trial: `row` is the trial as its session left it
    (priced, not yet journalled - `pending()` is what arm X's dollar ceiling adds to the journal
    before the next trial may start), `finish()` takes the second step and journals. A `finish`
    that raises is kept as `error` (the first one) and the trials queued behind it are still
    finished: they are paid for. `close()` joins the worker; `close(cancel=True)` - the interrupt
    path - lets the running finish end and calls `abandon()` for every trial not yet started
    (its row is not journalled, so a resume runs that trial again). The thread is not a daemon
    and is always joined by the arm's job: no gate outlives the harness.
    """

    def __init__(self, arm: str) -> None:
        self.arm = arm
        self.error: Exception | None = None
        self._queue: queue.SimpleQueue[
            tuple[Trial, Callable[[], None], Callable[[], None] | None] | None
        ] = queue.SimpleQueue()
        self._pending: list[Trial] = []
        self._lock = threading.Lock()
        self._cancelled = threading.Event()
        self._thread: threading.Thread | None = None
        self._closed = False

    def submit(
        self,
        row: Trial,
        finish: Callable[[], None],
        abandon: Callable[[], None] | None = None,
    ) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError(f"arm {self.arm}: the gate worker is closed")
            self._pending.append(row)
            if self._thread is None:
                self._thread = threading.Thread(target=self._work, name=f"gate-{self.arm}")
                self._thread.start()
        self._queue.put((row, finish, abandon))

    def pending(self) -> list[Trial]:
        """The trials whose session ended and whose finish has not returned, oldest first."""
        with self._lock:
            return list(self._pending)

    def close(self, *, cancel: bool = False) -> None:
        """Join the worker (idempotent). With `cancel` the trials not yet started are abandoned."""
        if cancel:
            self._cancelled.set()
        with self._lock:
            first = not self._closed
            self._closed = True
            thread = self._thread
        if first:
            self._queue.put(None)
        if thread is not None:
            thread.join()

    def _work(self) -> None:
        while (item := self._queue.get()) is not None:
            row, finish, abandon = item
            try:
                if not self._cancelled.is_set():
                    finish()
                elif abandon is not None:
                    abandon()
            except Exception as exc:  # noqa: BLE001 - the trials queued behind are paid for
                if self.error is None:
                    self.error = exc
                print(
                    f"arm {self.arm} trial {row.trial}: deferred gate failed "
                    f"({type(exc).__name__}: {exc})",
                    file=sys.stderr,
                )
            finally:
                with self._lock:
                    self._pending = [p for p in self._pending if p is not row]


def overlap_s(outcomes: Mapping[str, ArmOutcome] | Iterable[ArmOutcome]) -> float:
    """Seconds during which two or more arms were running, counted once however many overlapped.

    A sweep over the arms' `(started_at, finished_at)` spans: an end at the same instant as a
    start is not an overlap. One arm, or a sequential run, is `0.0`.
    """
    spans = list(outcomes.values()) if isinstance(outcomes, Mapping) else list(outcomes)
    events: list[tuple[float, int]] = []
    for o in spans:
        events.append((o.started_at, +1))
        events.append((o.finished_at, -1))
    # Ends sort before starts at the same instant (-1 < +1), so touching spans do not overlap.
    events.sort()
    active = 0
    total = 0.0
    previous: float | None = None
    for at, delta in events:
        if active >= 2 and previous is not None:
            total += at - previous
        active += delta
        previous = at
    return total


class ArmOrchestrator:
    """Runs the arm jobs - one worker per arm, or one after another - and keeps their outcomes.

    `job(arm)` is whatever the entry point does for one arm: the benchmark's per-arm trial loop
    (one trial by default). It returns the trials it journalled. Under
    `SCHEDULING_CONCURRENT` every arm but the last gets a thread named `arm-<id>` and the last
    runs on the calling thread (see the module docstring for why); under `SCHEDULING_SEQUENTIAL`
    the arms run in the order given, which `parse_arms` already makes the spend order.
    """

    def __init__(
        self,
        arms: Sequence[str],
        *,
        scheduling: str,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if not arms:
            raise ValueError("no arms selected: the orchestrator needs at least one")
        if scheduling not in SCHEDULINGS:
            raise ValueError(f"unknown scheduling {scheduling!r}; use one of {SCHEDULINGS}")
        self.arms: tuple[str, ...] = tuple(arms)
        self.scheduling = scheduling
        self.clock = clock
        self.outcomes: dict[str, ArmOutcome] = {}

    def run(self, job: Callable[[str], Sequence[Trial]]) -> dict[str, ArmOutcome]:
        """Run every arm; return the outcomes in spend order. Never swallows a `BaseException`."""
        self.outcomes = {}
        if self.scheduling == SCHEDULING_SEQUENTIAL or len(self.arms) == 1:
            for arm in self.arms:
                self.outcomes[arm] = self._run_one(arm, job)
            return dict(self.outcomes)

        workers = [
            threading.Thread(target=self._worker, args=(arm, job), name=f"arm-{arm}")
            for arm in self.arms[:-1]
        ]
        for worker in workers:
            worker.start()
        try:
            # The most expensive arm, on the thread the operator's Ctrl-C reaches.
            self.outcomes[self.arms[-1]] = self._run_one(self.arms[-1], job)
        finally:
            # Also on the interrupt path: the agent arms' `claude` children got the same SIGINT
            # and return promptly, and their outcomes belong in the record if one is written.
            for worker in workers:
                worker.join()
        return {arm: self.outcomes[arm] for arm in self.arms if arm in self.outcomes}

    def _worker(self, arm: str, job: Callable[[str], Sequence[Trial]]) -> None:
        # Distinct keys per thread, so the dict assignment needs no lock of its own.
        self.outcomes[arm] = self._run_one(arm, job)

    def _run_one(self, arm: str, job: Callable[[str], Sequence[Trial]]) -> ArmOutcome:
        started = self.clock()
        trials: list[Trial] = []
        error = ""
        try:
            trials = list(job(arm))
        except Exception as exc:  # noqa: BLE001 - one arm's fault must not cost the other arms
            error = f"{type(exc).__name__}: {exc}"
            print(f"arm {arm}: harness error {error}", file=sys.stderr)
        return ArmOutcome(
            arm=arm, started_at=started, finished_at=self.clock(), trials=trials, error=error
        )

    def record(self) -> dict[str, Any]:
        """The run's orchestration record: scheduling, per-arm spans and outcomes, overlap."""
        return {
            "scheduling": self.scheduling,
            "arm_naming": ARM_NAMING,
            "arms": {
                arm: self.outcomes[arm].as_dict() for arm in self.arms if arm in self.outcomes
            },
            "overlap_s": round(overlap_s(self.outcomes), 3),
        }

    def write_record(self, run_dir: Path) -> Path | None:
        """Write `orchestration.json`; a run must not be lost to its own bookkeeping, so never raise."""
        path = run_dir / RECORD_NAME
        try:
            path.write_text(json.dumps(self.record(), indent=2), encoding="utf-8")
        except OSError as exc:
            print(f"> warning: could not write {RECORD_NAME}: {exc}", file=sys.stderr)
            return None
        return path


def read_record(run_dir: Path) -> dict[str, Any] | None:
    """The record a run directory holds, or `None` when it holds none (or a torn file)."""
    try:
        data = json.loads((run_dir / RECORD_NAME).read_text(encoding="utf-8"))
    except OSError, ValueError:
        return None
    return data if isinstance(data, dict) else None


def scheduling_cell(record: Mapping[str, Any] | None) -> str:
    """The *arm scheduling* cell both reports render from a record, or the not-recorded text."""
    if not record:
        return NOT_RECORDED
    scheduling = record.get("scheduling")
    if scheduling == SCHEDULING_SEQUENTIAL:
        return "sequential"
    if scheduling == SCHEDULING_CONCURRENT:
        arms = record.get("arms") or {}
        n = len(arms)
        overlap = record.get("overlap_s")
        span = (
            f"{wall_clock_text(overlap)} overlapping"
            if isinstance(overlap, (int, float))
            else "overlap not recorded"
        )
        return f"concurrent — {n} arm{'s' if n != 1 else ''}, {span}"
    return f"not recorded (unknown scheduling {scheduling!r})"
