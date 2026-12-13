"""Stopping a run when an agent arm ends with an API error before its first turn.

An agent arm whose CLI is refused by the API (`API Error: 400 ... does not support this model`)
ends at $0 within seconds; the run is stopped rather than left to spend on the other arms.
Three pieces:

* `arm_api_error(lines)` reads an agent arm's stream: the `result` record says `is_error` with
  `terminal_reason: api_error`, and no assistant record came from a model (the CLI writes one
  `<synthetic>` assistant per refused call). The harness journals such an arm `error` with
  `ARM_API_ERROR_PREFIX` and the API's message as its reason.
* `RunStop` - one per process (`RUN_STOP`), like the gate lock: `request(reason)` sets it and runs
  every live *stopper*, the callable each running arm registered for its own way of ending (a
  `docker kill` of the arm's container; the AgentCore launcher polls `requested` and stops its
  session; arm X's drive is cancelled by `drive_unless_stopped`, the cancellation its own cap
  uses). The first reason is kept.
* `api_error_stop_reason(trial, enabled=...)` - the one-line reason a finished row gives for
  stopping the run, or `None`; `--stop-on-arm-api-error` (default on) is `enabled`.

Such an arm is not gated - its diff is empty by
construction - and the stop is requested when the arm returns, before its diff, scoring and gate:
`ended_before_first_turn(status, reason)` is the predicate, `GATE_SKIPPED_API_ERROR` the row's gate
summary, and `RunStop.stop_on_arm_api_error` carries the option to the harness.

Standard library only; imports nothing of the harness.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading
from collections.abc import Callable, Coroutine, Iterable, Iterator
from typing import Any

#: The reason prefix of an agent arm that ended with an API error before its first turn.
ARM_API_ERROR_PREFIX = "API error before the first turn: "
#: The gate summary of such an arm's row: no gate ran, and why.
GATE_SKIPPED_API_ERROR = "gate: skipped - api error before the first turn"
#: The reason prefix of an arm the harness stopped because the run was.
STOPPED_PREFIX = "stopped by the harness: "
#: The stream's own words: the `result` record's `terminal_reason`, and the model name of an
#: assistant record the CLI wrote itself.
TERMINAL_API_ERROR = "api_error"
SYNTHETIC_MODEL = "<synthetic>"
#: How much of the API's message a reason carries.
MESSAGE_CHARS = 500
#: The arm that never stops a run this way: the pipeline is not a CLI.
_PIPELINE_ARM = "x"


def arm_api_error(lines: Iterable[str]) -> str | None:
    """The API's message when an agent arm's stream ended with an API error before any model turn,
    else `None`. A line that is not JSON is skipped; a stream with no `result` record says nothing.
    """
    result: dict[str, Any] | None = None
    model_turns = 0
    for line in lines:
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if not isinstance(record, dict):
            continue
        if record.get("type") == "assistant":
            message = record.get("message")
            model = message.get("model") if isinstance(message, dict) else None
            if model != SYNTHETIC_MODEL:
                model_turns += 1
        elif record.get("type") == "result":
            result = record
    if result is None or model_turns:
        return None
    if result.get("is_error") is not True or result.get("terminal_reason") != TERMINAL_API_ERROR:
        return None
    text = result.get("result")
    message = " ".join(text.split()) if isinstance(text, str) else ""
    return message[:MESSAGE_CHARS] or "API error (the stream carries no message)"


def ended_before_first_turn(status: str, reason: str) -> bool:
    """Whether a row's `(status, reason)` is an agent arm that ended with an API error before its
    first turn - the row `run_agent_arm` journals `error` with
    `ARM_API_ERROR_PREFIX`. A `timeout` or an `ok` is never one."""
    return status == "error" and (reason or "").startswith(ARM_API_ERROR_PREFIX)


def stopped_reason(reason: str) -> str:
    """The journal reason of an arm that was running when the run was stopped."""
    return f"{STOPPED_PREFIX}{reason}"


def api_error_stop_reason(trial: Any, *, enabled: bool) -> str | None:
    """One line - why the run stops - when `trial` is an agent arm's row journalled with
    `ARM_API_ERROR_PREFIX` and the option is on; else `None`."""
    reason = getattr(trial, "reason", "") or ""
    arm = getattr(trial, "arm", "")
    if not enabled or arm == _PIPELINE_ARM or getattr(trial, "status", "") != "error":
        return None
    if not reason.startswith(ARM_API_ERROR_PREFIX):
        return None
    message = " ".join(reason[len(ARM_API_ERROR_PREFIX) :].split())
    return f"arm {arm} ended with an API error before its first turn: {message}"


class RunStopped(Exception):
    """A running arm was cancelled because the run was stopped; the message is the reason."""


class RunStop:
    """The process-wide stop request (module docstring). Thread-safe; nothing here raises."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._stoppers: dict[int, Callable[[], object]] = {}
        self._next = 0
        self.reason = ""
        #: `--stop-on-arm-api-error` as the harness reads it when an arm
        #: returns; `abx_benchmark` sets it where it clears the stop, and `clear` keeps it.
        self.stop_on_arm_api_error = True

    @property
    def requested(self) -> bool:
        return self._event.is_set()

    def request(self, reason: str) -> bool:
        """Stop the run: true for the first request, whose reason is kept; every live stopper runs
        once, a failing one costing nothing."""
        with self._lock:
            if self._event.is_set():
                return False
            self.reason = reason
            self._event.set()
            stoppers = list(self._stoppers.values())
        for stopper in stoppers:
            with contextlib.suppress(Exception):
                stopper()
        return True

    def clear(self) -> None:
        """Forget the request - the start of a run, and the tests. The option
        (`stop_on_arm_api_error`) is the caller's and stays."""
        with self._lock:
            self._event.clear()
            self.reason = ""

    @contextlib.contextmanager
    def stopper(self, stop: Callable[[], object]) -> Iterator[None]:
        """Register `stop` for the block: called by `request`, or at once when the run was already
        stopped on entry."""
        with self._lock:
            key = self._next
            self._next += 1
            self._stoppers[key] = stop
            already = self._event.is_set()
        if already:
            with contextlib.suppress(Exception):
                stop()
        try:
            yield
        finally:
            with self._lock:
                self._stoppers.pop(key, None)


#: The one stop request of this process; `abx_benchmark` clears it when a run starts.
RUN_STOP = RunStop()


async def drive_unless_stopped[T](
    coro: Coroutine[Any, Any, T], stop: RunStop, *, poll_s: float = 1.0
) -> T:
    """Await `coro` in the calling task; when `stop` is requested meanwhile, cancel it - the way
    `asyncio.wait_for`'s cap does - and raise `RunStopped(stop.reason)`. Wrapped by the caller's own
    `wait_for`, so the cap still ends it with `TimeoutError`; any other cancellation passes through.
    """
    task = asyncio.current_task()
    fired = False

    async def watch() -> None:
        nonlocal fired
        while not stop.requested:
            await asyncio.sleep(poll_s)
        fired = True
        if task is not None:
            task.cancel()

    watcher = asyncio.ensure_future(watch())
    try:
        return await coro
    except asyncio.CancelledError:
        if fired and task is not None:
            task.uncancel()
            raise RunStopped(stop.reason) from None
        raise
    finally:
        watcher.cancel()
