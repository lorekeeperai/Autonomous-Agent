"""A run stopped by a signal records what it cut.

A SIGTERM or SIGINT closes the run out: the trials in flight are journalled with what they had
spent, the run's containers are removed, and the sizes, the report and the verdict line are
written.

Four pieces, none of which knows the harness:

* `LiveTrials` (`LIVE`) - the trials between their start and their journal row, each with the
  stage it reached (`STAGE_SESSION`: the arm is running; `STAGE_GATE`: the session ended, its
  usage is priced, the diff is on disk, the gate waits or runs) and the row object the harness is
  filling. `cut_all()` hands them to the stop and marks them cut, so a row a worker still journals
  afterwards for the same trial is refused (`finish` answers false).
* `StopSignal` (`STOP`) - the SIGTERM / SIGINT handlers of one run. The first signal starts the
  close-out on a thread of its own (a handler runs between two bytecodes of the main thread and
  must not take the locks that thread may hold) and the process exits with what it returns
  (`EXIT_STOPPED`); a second signal exits at once.
* `containers_of_run` / `remove_containers` - the running containers that bind-mount a path under
  the run directory (every arm, run and gate container of the run does) or carry its label, and
  their forced removal.
* the words: `stopped_reason`, `stopped_verdict`, `GATE_SKIPPED_STOPPED`.

Standard library only; imports nothing of the harness.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from autonomous_agent.harness import harness_config

#: The exit code of a run stopped by a signal. 0 PASS, 1 a trial failed, 2 refused at preflight,
#: 3 harness error, 4 dry run and 5 re-rendered are taken (`abx_benchmark`'s `EXIT_*`).
EXIT_STOPPED = 6
#: The journal status of a trial the stop cut (`abx_harness.STOPPED_STATUS` is this word).
STOPPED_STATUS = "stopped"
#: The stages a live trial is cut at.
STAGE_SESSION = "session"
STAGE_GATE = "gate"
#: The gate summary of a trial whose session ended after the signal: no gate is started for it.
GATE_SKIPPED_STOPPED = "gate: skipped - the run was stopped"
#: How long the close-out waits for the sessions it stopped to return what they harvested.
SETTLE_S: float = harness_config.default("stop_settle_s")
#: The word a run's verdict line opens with: `<word>: PASS`, `<word>: FAIL - <reason>`.
VERDICT_WORD: str = harness_config.default("verdict_word")
#: The words a recorded verdict line may open with: the configured one and the one recorded runs
#: carry.
RECORDED_VERDICT_WORDS: tuple[str, ...] = tuple(dict.fromkeys((VERDICT_WORD, "benchmark")))
#: The signals handled.
SIGNALS: tuple[signal.Signals, ...] = (signal.SIGTERM, signal.SIGINT)
#: The label every role container carries (`autonomous_agent.containers.RUN_LABEL`).
RUN_LABEL = "aa.run_id"


def stopped_reason(signal_name: str, stage: str, session_status: str = "") -> str:
    """The journal reason of a cut trial: the signal, where the trial was, and - past its session -
    how the session had ended."""
    if stage == STAGE_GATE:
        ended = f" (its session had ended `{session_status}`)" if session_status else ""
        return f"stopped by {signal_name} before its gate finished{ended}"
    return f"stopped by {signal_name} in its session"


def verdict_text(verdict: str) -> str:
    """A run's verdict line: `verdict` behind `VERDICT_WORD`."""
    return f"{VERDICT_WORD}: {verdict}"


def read_verdict(line: str) -> str | None:
    """What follows the word on a verdict line, or `None` when `line` is not one. The line may
    open with any of `RECORDED_VERDICT_WORDS` and may carry a log's timestamp before the word."""
    text = line.strip()
    for word in RECORDED_VERDICT_WORDS:
        opening = f"{word}: "
        if text.startswith(opening):
            return text[len(opening) :]
        stamp, _, rest = text.partition(" ")
        if stamp[:1].isdigit() and rest.startswith(opening):
            return rest[len(opening) :]
    return None


def stopped_verdict(journalled: int, cut: int) -> str:
    """What follows the word on a stopped run's verdict line."""
    return f"STOPPED - {journalled} trials journalled, {cut} cut"


@dataclass
class LiveTrial:
    """One trial between its start and its journal row: `row` is the harness's own object, still
    being filled by the trial's worker."""

    arm: str
    trial: int
    row: Any
    stage: str = STAGE_SESSION
    started_at: float = 0.0


class LiveTrials:
    """The process's live trials (module docstring). Thread-safe; nothing here raises."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._live: dict[tuple[str, int], LiveTrial] = {}
        self._cut: set[tuple[str, int]] = set()

    def start(self, row: Any) -> None:
        """A trial's session is about to start; `row` carries `arm` and `trial`."""
        key = (str(getattr(row, "arm", "")), int(getattr(row, "trial", 0) or 0))
        with self._lock:
            self._live[key] = LiveTrial(key[0], key[1], row, started_at=time.time())

    def session_ended(self, row: Any) -> None:
        """The trial's session ended: its row is priced and its diff is on disk."""
        key = (str(getattr(row, "arm", "")), int(getattr(row, "trial", 0) or 0))
        with self._lock:
            entry = self._live.get(key)
            if entry is not None:
                entry.row, entry.stage = row, STAGE_GATE

    def finish(self, arm: str, trial: int) -> bool:
        """The trial is about to be journalled: false when the stop cut it first - the stop's row
        is the trial's, and the caller journals nothing."""
        with self._lock:
            self._live.pop((arm, trial), None)
            return (arm, trial) not in self._cut

    def snapshot(self) -> list[LiveTrial]:
        with self._lock:
            return sorted(self._live.values(), key=lambda e: (e.arm, e.trial))

    def cut_all(self) -> list[LiveTrial]:
        """Every live trial, marked cut and no longer live, in arm and trial order."""
        with self._lock:
            entries = sorted(self._live.values(), key=lambda e: (e.arm, e.trial))
            self._cut.update((e.arm, e.trial) for e in entries)
            self._live.clear()
            return entries

    def clear(self) -> None:
        """Forget everything - the start of a run, and the tests."""
        with self._lock:
            self._live.clear()
            self._cut.clear()


#: The live trials of this process; `abx_benchmark` clears it when a run starts.
LIVE = LiveTrials()


def wait_for_sessions(
    live: LiveTrials,
    settle_s: float = SETTLE_S,
    *,
    poll_s: float = 0.2,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """Wait until no live trial is still in its session, at most `settle_s`: a stopped session
    returns what it harvested within seconds, and only then is the row priced. True when every
    session ended in time."""
    deadline = clock() + max(settle_s, 0.0)
    while any(entry.stage == STAGE_SESSION for entry in live.snapshot()):
        if clock() >= deadline:
            return False
        sleep(poll_s)
    return True


def _exit_now(code: int) -> None:
    """Leave the process with `code` although worker threads are alive: the streams are flushed,
    nothing else is waited for."""
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            stream.flush()
    os._exit(code)


class StopSignal:
    """The signal handlers of one run (module docstring). `install(close_out)` on the main thread
    before the arms start, `restore()` when they returned; installed anywhere else it does nothing
    and says so by returning false - Python delivers signals to the main thread only."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._previous: dict[signal.Signals, Any] = {}
        self._close_out: Callable[[str], int] | None = None
        self._exit: Callable[[int], None] = _exit_now
        self.signal_name = ""
        self.at = 0.0

    @property
    def signalled(self) -> bool:
        return bool(self.signal_name)

    def install(
        self,
        close_out: Callable[[str], int],
        *,
        exit_with: Callable[[int], None] | None = None,
    ) -> bool:
        if threading.current_thread() is not threading.main_thread():
            return False
        self.clear()
        self._close_out = close_out
        self._exit = exit_with or _exit_now
        for sig in SIGNALS:
            self._previous[sig] = signal.signal(sig, self._handle)
        return True

    def restore(self) -> None:
        """Put the earlier handlers back (idempotent); a stop in progress keeps going."""
        if threading.current_thread() is not threading.main_thread():
            return
        while self._previous:
            sig, handler = self._previous.popitem()
            with contextlib.suppress(Exception):
                signal.signal(sig, handler)

    def clear(self) -> None:
        """Forget an earlier signal - the start of a run, and the tests."""
        self.signal_name, self.at = "", 0.0

    def _handle(self, signum: int, frame: Any) -> None:
        del frame
        with self._lock:
            first = not self.signalled
            if first:
                self.signal_name = signal.Signals(signum).name
                self.at = time.time()
        if not first:
            # A second signal: exit without waiting for the close-out.
            with contextlib.suppress(Exception):
                print(verdict_text("STOPPED - second signal, exiting at once"), file=sys.stderr)
            self._exit(EXIT_STOPPED)
            return
        threading.Thread(target=self._run, name="aa-stop", daemon=True).start()

    def _run(self) -> None:
        code = EXIT_STOPPED
        try:
            if self._close_out is not None:
                code = self._close_out(self.signal_name)
        except BaseException as exc:  # noqa: BLE001 - the process must still exit, with the word
            with contextlib.suppress(Exception):
                print(verdict_text(f"STOPPED - close-out failed ({exc!r})"), file=sys.stderr)
        self._exit(code)


#: The one signal state of this process.
STOP = StopSignal()


def containers_of_run(
    runtime: str,
    run_dir: Path,
    *,
    labels: Iterable[str] = (),
    runner: Callable[..., Any] = subprocess.run,
) -> list[str]:
    """The ids of the running containers that belong to the run: one that bind-mounts a path at or
    under `run_dir` (an arm's tree, the pipeline's trial root, a gate's copy), or whose `RUN_LABEL`
    is one of `labels` or the run directory's own name - the value an agent
    arm's container carries. `[]` when the
    runtime cannot be asked; never raises."""
    try:
        listed = runner(
            [runtime, "ps", "-q", "--no-trunc"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        ids = [line.strip() for line in (listed.stdout or "").splitlines() if line.strip()]
        if not ids:
            return []
        inspected = runner(
            [runtime, "inspect", *ids], capture_output=True, text=True, timeout=60, check=False
        )
        records = json.loads(inspected.stdout or "[]")
    except Exception:  # noqa: BLE001 - a stop never fails on its own cleanup
        return []
    root = os.path.realpath(run_dir)
    wanted = {str(label) for label in labels} | {Path(run_dir).name}
    found: list[str] = []
    for record in records if isinstance(records, list) else []:
        if not isinstance(record, Mapping):
            continue
        config = record.get("Config")
        held = config.get("Labels") if isinstance(config, Mapping) else None
        label = held.get(RUN_LABEL) if isinstance(held, Mapping) else None
        mounts = record.get("Mounts")
        sources = [
            os.path.realpath(str(m.get("Source")))
            for m in (mounts if isinstance(mounts, list) else [])
            if isinstance(m, Mapping) and m.get("Source")
        ]
        inside = any(src == root or src.startswith(root + os.sep) for src in sources)
        if (inside or (label is not None and str(label) in wanted)) and record.get("Id"):
            found.append(str(record["Id"]))
    return found


def remove_containers(
    runtime: str | None,
    run_dir: Path,
    *,
    labels: Iterable[str] = (),
    runner: Callable[..., Any] = subprocess.run,
) -> list[str]:
    """Stop and remove the run's containers (`containers_of_run`); the ids it asked the runtime to
    remove. Nothing without a runtime; never raises."""
    if not runtime:
        return []
    ids = containers_of_run(runtime, run_dir, labels=labels, runner=runner)
    if ids:
        with contextlib.suppress(Exception):
            runner(
                [runtime, "rm", "-f", *ids],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
    return ids


def stopped_record(
    signal_name: str,
    at: float,
    journalled: int,
    cut: Sequence[Mapping[str, Any]],
    containers_removed: Sequence[str],
) -> dict[str, Any]:
    """`run-meta.json` -> `stopped`."""
    return {
        "signal": signal_name,
        "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(at or time.time())),
        "journalled": int(journalled),
        "cut": len(cut),
        "cut_trials": [dict(entry) for entry in cut],
        "containers_removed": len(containers_removed),
    }
