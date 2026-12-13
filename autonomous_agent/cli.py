"""Command line entry point.

`run_pipeline` is the seam every trigger shares: it owns the run directory, the ledger, and the
single graph invocation. Roles are injected so tests can supply deterministic stand-ins.

It is also where the invocation's **two long-lived resources** are held, because their scope is the
whole run and nothing narrower can close them: the one Lorekeeper MCP client (`_grounded` — one per
agent would spawn one `serve` subprocess per agent) and, for a run that implements code, the
Executer's container (`_run_sandbox` — created with this run's workspace mounted, and removed on
every exit path including the halting ones).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

from autonomous_agent import mcp_access, processes
from autonomous_agent.config import Mode, Settings
from autonomous_agent.containers import ImagesMissing, missing_images
from autonomous_agent.corpus_registry import commands as corpus_commands
from autonomous_agent.graph import RoleNodes, build_graph
from autonomous_agent.grounding.lorekeeper import (
    CorpusNotIngested,
    list_repositories_via,
    lorekeeper_client,
    preflight,
)
from autonomous_agent.grounding.run_spaces import with_space_ids
from autonomous_agent.ledger import (
    RunLedger,
    append_trace,
    ledger_document,
    new_run,
    write_artifact,
    write_prompt_document,
)
from autonomous_agent.nodes.dev_pool import COMPLETE_KEY, WHY_BUDGET, note_partial
from autonomous_agent.nodes.integration import INTEGRATION_NODE
from autonomous_agent.nodes.req_gate import latest_payload
from autonomous_agent.nodes.terminal import (
    BUILD_OK,
    COMPLETENESS_CHECKED,
    GRAPH_NOT_COMPLETED,
    HALT_DOCUMENT,
    KEPT_THROUGH_COMPLETION,
    LEDGER_ATTEMPT_KEYS,
    LEDGER_BUILD_STATE,
    LEDGER_REPORT_EARLIER_HALT,
    LEDGER_REPORT_WRITTEN,
    NODE_NEVER_RAN,
    PIPELINE_ERROR,
    RUN_CANCELLED,
    STATUS_DOCUMENT,
    STOP_LIMIT,
    SUPERSEDE_ABSENT,
    SUPERSEDE_OUTCOMES,
    SUPERSEDED_BY_COMPLETION,
    TERMINAL_ARTIFACT_UNKNOWN,
    Completeness,
    GraphOutcome,
    build_run_report,
    graph_completeness,
    graph_outcome,
    halt_reason_written,
    record_unchecked_completeness,
    terminal_artifact_written,
    write_cancellation_halt,
    write_incomplete_halt,
    write_never_ran_halt,
    write_pipeline_halt,
)
from autonomous_agent.nodes.test_preflight import start_test_preflight
from autonomous_agent.roles.sandbox import RUNTIME_ENV, SandboxRequired, find_container_runtime
from autonomous_agent.triggers.base import Seed
from autonomous_agent.triggers.cli_trigger import CliTrigger


async def drive(graph: Any, prompt: Any, ledger: RunLedger, respond: Callable[[Any], str]) -> Any:
    """Invoke the graph, answering interrupts until the run stops asking.

    Interactive mode's guarantee lives here: the graph is only re-invoked once every raised
    interrupt has a response, so nothing continues on an unresolved gap.

    **The ledger is passed by reference and comes back written into.** The gates read
    `invocation_state`, and it is the same object so they read the run's own state — but the SDK
    treats it as scratch space too and leaves five keys of its own in it, one a non-serialisable
    `Agent`. Every `ledger.json` write therefore goes through `ledger.ledger_document`.
    """
    from strands.multiagent.base import Status

    # The Business Agent's input names the run's spaces, as every later role's
    # hand-off does; a run without a resolved list sends the prompt as it came.
    result = await graph.invoke_async(with_space_ids(prompt, ledger), invocation_state=ledger)
    while result.status == Status.INTERRUPTED:
        responses = [
            {
                "interruptResponse": {
                    "interruptId": interrupt.id,
                    "response": respond(interrupt),
                }
            }
            for interrupt in result.interrupts
        ]
        append_trace(ledger, {"node": "interrupt", "phase": "resolved", "count": len(responses)})
        result = await graph.invoke_async(responses, invocation_state=ledger)
    return result


def console_respond(interrupt: Any) -> str:
    reason = interrupt.reason or {}
    print(f"\nGap: {reason.get('gap', '')}")
    for index, option in enumerate(reason.get("options", []), start=1):
        print(f"  {index}. {option['label']}: {option['detail']}")
    return input("Choose 1, 2, or type your own resolution: ").strip()


class PipelineHalted(RuntimeError):
    """A run stopped on an exception no node routed around. `HALT.md` in `run_dir` explains it."""

    def __init__(self, ledger: RunLedger, cause: BaseException) -> None:
        super().__init__(
            f"run {ledger['run_id']!r} halted on {type(cause).__name__}: {cause} — "
            f"see {ledger['run_dir']}/HALT.md"
        )
        self.run_dir = str(ledger["run_dir"])
        self.reason = PIPELINE_ERROR


class RunNotCompleted(RuntimeError):
    """The graph handed back a result saying it had not completed, and raised nothing doing it.

    A sibling of `PipelineHalted` rather than a subclass of it: `PipelineHalted` is "a run stopped
    on an exception no node routed around", its constructor takes that exception, and its message is
    worded from it. **There is no exception here.** Nothing raised anywhere; the graph returned a
    `GraphResult` whose `status` is not `COMPLETED` and every frame above it succeeded.

    `main` catches both in one handler and returns 1 for both.

    `reason` and `run_dir` are spelled exactly as `PipelineHalted` spells them, because the one handler
    reads both classes.
    """

    def __init__(self, ledger: RunLedger, outcome: GraphOutcome, where: str) -> None:
        super().__init__(
            f"{GRAPH_NOT_COMPLETED}: the graph reported status {outcome.status!r} and raised nothing, "
            f"so this run did not complete; {where}"
        )
        self.run_dir = str(ledger.get("run_dir"))
        self.reason = GRAPH_NOT_COMPLETED
        self.outcome = outcome


class NodeNeverRan(RuntimeError):
    """The graph reported completing, and its own edges say it could not have. `HALT.md` may explain it.

    A sibling of `RunNotCompleted` rather than a subclass: there is **no exception** (nothing raised
    anywhere), the status is **`COMPLETED`** (so `RunNotCompleted`'s message would contradict
    itself), and nobody cancelled anything. What this reports is a route: a node the graph
    was built with never ran, and a node that did run could not have become ready without it.

    `main` catches all three in one handler and returns 1 for all three.

    `reason` and `run_dir` are spelled exactly as `PipelineHalted` and `RunNotCompleted` spell them,
    because the one handler reads all three classes.
    """

    def __init__(self, ledger: RunLedger, completeness: Completeness, where: str) -> None:
        # `headline` and not `never_ran`: the union of every gap's nodes over-claims where a node has
        # several predecessors (`escalate` has three, and at least one of them should have run, not all
        # three), and a one-line message is exactly where that would be read as a claim. The rest are
        # counted here and enumerated in `trace.jsonl` and in `HALT.md`.
        others = len(completeness.gaps) - 1
        more = (
            f", and {others} further observation{'' if others == 1 else 's'} like it"
            if others > 0
            else ""
        )
        super().__init__(
            f"{NODE_NEVER_RAN}: the graph reported status {completeness.status!r} and raised nothing, but "
            f"its execution order is not a route its own edges permit — {completeness.headline}{more} — so "
            f"this run did not complete; {where}"
        )
        self.run_dir = str(ledger.get("run_dir"))
        self.reason = NODE_NEVER_RAN
        self.completeness = completeness


def _halt_on_never_ran(ledger: RunLedger, completeness: Completeness) -> NodeNeverRan:
    """Write the halt for a skipped node and build the exception that reports it. Never raises.

    Returns rather than raises, so the three `raise`s in `_drive_or_halt` that are not an exception
    passing through stay visible next to each other.

    **Five branches, exhaustive, and worded from what actually landed.** The declining branches are
    the common case: most shapes already hold a routed `escalate` halt (with the wrong reason,
    because a skipped node's successor gate saw no payload) or a `status.md`, so the sentence says
    what the directory really contains.

    The ledger is where `activity.py` accumulates **token usage** as each model call completes, so
    `ledger.json` is rewritten here to keep a stopped run's spend on disk.
    """
    written: str | None = None
    try:
        written = write_never_ran_halt(ledger, completeness)
    # `write_never_ran_halt` is itself guarded and cannot raise; this guard is a second one —
    # `written` stays `None`, which is the honest answer, because no document landed.
    except Exception:  # noqa: BLE001, S110
        pass
    try:
        write_artifact(ledger, "ledger.json", ledger_document(ledger))
    # The guard is about the **write** alone (`ledger.ledger_document` makes the ledger serialisable):
    # a disk failure is still a failure, and on this path a lost record must never replace the reason
    # the run stopped.
    except Exception:  # noqa: BLE001, S110
        pass

    run_dir = ledger.get("run_dir")
    # Read a second time rather than threaded out of the writer: `write_never_ran_halt` keeps the
    # signature of its two siblings, and a declined write leaves a document behind where a failed
    # one does not.
    existing = None if written is not None else terminal_artifact_written(ledger)
    if written is not None:
        where = f"see HALT.md in {run_dir}"
    elif existing is None:
        where = (
            f"no HALT.md could be written to {run_dir} — the write itself failed, and `trace.jsonl` may "
            f"not have landed either, since it writes to the same directory"
        )
    elif STATUS_DOCUMENT in existing:
        where = (
            f"the run directory is {run_dir}, and it contradicts itself — a {STATUS_DOCUMENT} reporting "
            f"a completed run is already there, written by a node that cannot see the graph and so does "
            f"not mention the skipped one, and this halt declined rather than overwrite a whole report; "
            f"nothing here picked a winner, and `trace.jsonl` records which node never ran"
        )
    elif existing == TERMINAL_ARTIFACT_UNKNOWN:
        where = (
            f"the run directory is {run_dir}, which could not be read, so whether a terminal document "
            f"was already there was never established and none was written; `trace.jsonl` records the "
            f"node that never ran, if it could be written either"
        )
    else:
        where = (
            f"the run directory is {run_dir}, where a terminal document was already present so no "
            f"HALT.md was written — on this route that is usually a routed halt whose reason describes "
            f"the *consequence* of the skipped node rather than the skip, so read the "
            f"`pipeline`/`never_ran` event in `trace.jsonl` for what actually happened"
        )
    return NodeNeverRan(ledger, completeness, where)


def _halt_on_incomplete_graph(ledger: RunLedger, outcome: GraphOutcome) -> RunNotCompleted:
    """Write the halt for a non-completed graph and build the exception that reports it. Never raises.

    Returns the exception rather than raising it, so the one `raise` stays visible in `_drive_or_halt`
    beside the cancellation branch's — the two are the frame's only two ways out that are not an
    exception passing through.

    **The caller-facing sentence is worded from what actually landed**: `write_incomplete_halt`'s
    answer decides the clause, and the `status.md` case says that the two records in that directory
    disagree and nothing here picked a winner.

    **Five branches, exhaustive**, because "no HALT.md was written" has four different meanings:
    written, the write *failed*, the directory could not be read, a `status.md` contradicts the
    graph, or a terminal document was already there. The failed-write branch is the one only
    reachable by reading `existing` back — a declined write leaves a document behind and a failed
    one leaves the directory empty.

    The ledger is where `activity.py` accumulates **token usage** as each model call completes, so
    `ledger.json` is rewritten here to keep a stopped run's spend on disk.
    """
    written: str | None = None
    try:
        written = write_incomplete_halt(ledger, outcome)
    # `write_incomplete_halt` is itself guarded and cannot raise; this guard is a second one —
    # `written` stays `None`, which is the honest answer, because no document landed.
    except Exception:  # noqa: BLE001, S110
        pass
    try:
        write_artifact(ledger, "ledger.json", ledger_document(ledger))
    # The guard is about the **write** alone (`ledger.ledger_document` makes the ledger serialisable):
    # a disk failure is still a failure, and on this path a lost record must never replace the reason
    # the run stopped.
    except Exception:  # noqa: BLE001, S110
        pass

    run_dir = ledger.get("run_dir")
    # Read a second time rather than threaded out of the writer: `write_incomplete_halt` keeps
    # `write_cancellation_halt`'s signature — `str | None`, the reason or nothing. The answer cannot
    # have changed between the two reads (a declined write touched nothing), and
    # `TERMINAL_ARTIFACT_UNKNOWN` keeps "could not tell" out of the other two branches.
    existing = None if written is not None else terminal_artifact_written(ledger)
    if written is not None:
        where = f"see HALT.md in {run_dir}"
    elif existing is None:
        # Nothing is there *and* nothing was written, so the write itself is what failed.
        # Distinguishable only because `existing` is read: a declined write leaves a document
        # behind and a failed one does not.
        where = (
            f"no HALT.md could be written to {run_dir} — the write itself failed, and `trace.jsonl` may "
            f"not have landed either, since it writes to the same directory"
        )
    elif STATUS_DOCUMENT in existing:
        where = (
            f"the run directory is {run_dir}, and it contradicts itself — a {STATUS_DOCUMENT} saying "
            f"the run completed is already there, so no HALT.md was written and neither record was "
            f"overwritten; nothing here picked a winner, and `trace.jsonl` records the contradiction"
        )
    elif existing == TERMINAL_ARTIFACT_UNKNOWN:
        where = (
            f"the run directory is {run_dir}, which could not be read, so whether a terminal document "
            f"was already there was never established and none was written; `trace.jsonl` records what "
            f"the graph reported, if it could be written either"
        )
    else:
        where = (
            f"the run directory is {run_dir}, where a terminal document was already present so no "
            f"HALT.md was written; `trace.jsonl` records what the graph reported"
        )
    return RunNotCompleted(ledger, outcome, where)


def _halt_on_cancellation(
    ledger: RunLedger, exc: BaseException | None, *, absorbed: bool = False
) -> str | None:
    """Record a cancelled run, in `HALT.md` and in the trace, and never raise doing it.

    **Returns the halt reason when a `HALT.md` was written, and `None` when the write declined** —
    `write_cancellation_halt`'s own contract passed through, so the caller words its sentence from
    what landed.

    Synchronous from end to end, and that is a requirement: this is called from inside
    an `except asyncio.CancelledError:` handler, and a fresh `await` in such a handler is itself
    cancelled by the *next* `cancel()`. `asyncio.shield` does not help, because a shield must be
    awaited too. So the halt path awaits nothing.

    The ledger is where `activity.py` accumulates the **token usage** as each model call
    completes, so `ledger.json` is rewritten here to keep a cancelled run's spend on disk.

    Both writes are guarded independently: a cancelled run is already losing its report, and it must not
    also lose the one line that says why because the *other* write failed first.
    """
    written: str | None = None
    try:
        written = write_cancellation_halt(ledger, exc, absorbed=absorbed)
    # `write_cancellation_halt` is itself guarded and cannot raise; this guard is a second one,
    # because the caller of this function is unwinding a cancellation and a second
    # exception raised here would replace it. `written` stays `None` here, which is the honest answer:
    # if the writer itself failed, no document landed.
    except Exception:  # noqa: BLE001, S110
        pass
    try:
        write_artifact(ledger, "ledger.json", ledger_document(ledger))
    # The guard is about the **write** alone (`ledger.ledger_document` makes the ledger serialisable):
    # a disk failure is still a failure, and on this path a lost record must never replace the reason
    # the run stopped.
    except Exception:  # noqa: BLE001, S110
        pass
    return written


#: The nodes after `architect_design` whose completion makes a limit stop a scored partial rather than
#: a halt. `escalate` is not one: it wrote its own `HALT.md`.
AFTER_ARCHITECT = frozenset({"design_gate", "developer", "task_gate", INTEGRATION_NODE})


def _status_exists(ledger: RunLedger) -> bool:
    try:
        return (Path(str(ledger["run_dir"])) / STATUS_DOCUMENT).exists()
    except Exception:  # noqa: BLE001 - unreadable is "not established", never a partial
        return True


def _scored_partial(
    ledger: RunLedger, outcome: GraphOutcome, result: Any, *, status_before: bool
) -> bool:
    """A graph that stopped at its execution limit after a node beyond the
    Architect completed ends as a scored partial, not `graph_not_completed`: when `run_report` ran in
    this attempt its `status.md` stands; otherwise `status.md` is written here (with the integration
    pass's payload when it ran). `ledger["complete"] = False`, a `pipeline`/`partial` event, the ledger
    persisted. `False` - the halt path - for any other stop, a `status.md` from an earlier attempt, a
    routed `escalate`, or nothing after the Architect. Never raises."""
    try:
        executed = set(outcome.executed)
        if outcome.stop != STOP_LIMIT or status_before or "escalate" in executed:
            return False
        if "run_report" in executed and ledger.get(LEDGER_REPORT_WRITTEN) is True:
            by = "run_report"
        elif executed & AFTER_ARCHITECT and terminal_artifact_written(ledger) is None:
            note_partial(ledger, why=WHY_BUDGET)
            try:
                payload = latest_payload(result, INTEGRATION_NODE)
            except Exception:  # noqa: BLE001 - no integration payload: no build line
                payload = "{}"
            build_run_report(ledger).func(payload, ledger)
            by = "pipeline"
        else:
            return False
        ledger[COMPLETE_KEY] = False
        append_trace(
            ledger,
            {
                "node": "pipeline",
                "phase": "partial",
                "reason": GRAPH_NOT_COMPLETED,
                "status": outcome.status,
                "stop": outcome.stop,
                "executed": list(outcome.executed),
                "budget_s": outcome.budget_s,
                "status_by": by,
            },
        )
        write_artifact(ledger, "ledger.json", ledger_document(ledger))
        return True
    except Exception:  # noqa: BLE001 - the halt path is the fallback
        return False


async def _drive_or_halt(
    graph: Any,
    prompt: Any,
    ledger: RunLedger,
    respond: Callable[[Any], str],
    *,
    budget_s: int | None = None,
) -> None:
    """Run the graph, and guarantee a HALT.md for anything the graph itself could not route.

    A run either completes or halts with a human-readable explanation. The
    graph's own gates cover every failure the pipeline can *decide* about; this covers the rest —
    a `StructuredOutputException`, Bedrock throttling, a contract assertion, a payload a node's
    parser could not read.

    **It covers a cancellation too.** `asyncio.CancelledError` is a bare `BaseException` —
    `issubclass(CancelledError, Exception)` is False — so it has a clause of its own.

    The two clauses are asymmetric, and the asymmetry is the contract:

    * an **exception** is re-raised as `PipelineHalted`, because it is the pipeline's own failure and
      `main` turns it into "error: ..." and exit 1;
    * a **cancellation** is re-raised **bare and unwrapped**, because it is the *caller's* decision and
      the caller has to be able to see it: a bare `raise` reaches
      `asyncio.wait_for` as `TimeoutError` (the harness journals `timeout`), wrapping it in a
      `RuntimeError` subclass reaches the caller as that class (the harness journals `error` and loses
      the `exceeded Ns` row), and swallowing it makes `wait_for` **return the value** — a killed trial
      journalled as a scored completion.

      **The `TimeoutError` half holds for one cancel request and not for two**:
      `asyncio/timeouts.py::__aexit__` converts only when
      `task.uncancel() <= self._cancelling`, so a supervisor `cancel()` arriving alongside the caller's
      own expiry leaves the caller seeing `CancelledError`. The `HALT.md` lands either way.

    `except asyncio.CancelledError` and never `except BaseException`: widening would also catch
    `SystemExit` and the second Ctrl-C's `KeyboardInterrupt`, so an operator hammering Ctrl-C would
    start writing documents instead of stopping.

    **It covers a graph that returned without completing.** The SDK's `set_execution_timeout` does
    not raise, so a run that exhausts `AA_EXECUTION_TIMEOUT` hands back
    `GraphResult(status=FAILED)`. `budget_s` exists only so the halt can print
    the declared budget beside the elapsed time the graph reported — it is the number an operator would
    change, and it is **passed in from `settings.execution_timeout_seconds` rather than read off the
    graph object**, so this stays out of the small set of modules that read SDK internals.

    **It covers a graph that reported `COMPLETED` having skipped a node.** A `CancelledError` raised
    *inside* a node's body is absorbed by the SDK's
    `asyncio.gather(..., return_exceptions=True)`, so the node vanishes from `execution_order`,
    `cancelling()` stays 0 because nobody cancelled the task, and the graph reports `COMPLETED`.
    `graph_completeness`
    compares the executed list against the built graph's own **edges** — not against its node set, which
    every legitimate run is a proper subset of — and this frame halts on a positive finding.

    **The four checks after a normal return are ordered.** The
    cancellation delta comes first: a cancellation is the *caller's* decision and must reach it as a
    cancellation, so a run that was both cancelled and reported non-completed is reported as cancelled and
    `RunNotCompleted` never gets to displace `CancelledError`. The status check is second and runs only
    when nothing was cancelled — its fact (the graph said so) is stronger than the third check's inference,
    and a timed-out run's executed list would trip the third check too, so inverting them would relabel
    every run that exhausted its budget. The route check is third and runs only when the graph claimed to
    have completed; the fourth is not a check but a record, for the case where the route check could not
    look. None of them runs on the exception routes above at all — they re-raise — so nothing here can
    swallow a real exception.
    """
    # The cancellation-request count *before* the graph runs. The check after it is a delta and not an
    # absolute: a caller that entered this frame with a request already pending is being torn down by
    # something above us, and whatever happened to that request did not happen here.
    task = asyncio.current_task()
    requested_before = task.cancelling() if task is not None else 0
    status_before = _status_exists(ledger)
    try:
        # The result is kept: the graph's own status is the only place "the graph gave up" is
        # recorded.
        result = await drive(graph, prompt, ledger, respond)
    # Before the broad clause for readability only — `CancelledError` is not an `Exception`, so the
    # order is not load-bearing. The first Ctrl-C arrives here too, as a `CancelledError` rather than a
    # `KeyboardInterrupt`: `asyncio.runners.Runner._on_sigint` cancels the main task and converts the
    # re-raised cancellation back to `KeyboardInterrupt` for `main`. The second Ctrl-C raises
    # `KeyboardInterrupt` straight from the signal handler and is genuinely unprotectable.
    except asyncio.CancelledError as exc:
        _halt_on_cancellation(ledger, exc)
        raise
    # Deliberately broad: the point is the failures nobody enumerated. Re-raised as PipelineHalted.
    except Exception as exc:
        write_pipeline_halt(ledger, exc)
        write_artifact(ledger, "ledger.json", ledger_document(ledger))
        raise PipelineHalted(ledger, exc) from exc
    # **The graph returned, but did it finish?** A `CancelledError` raised inside one node is absorbed
    # by the SDK — `Graph._execute_nodes_parallel` fans nodes out as tasks and ends with
    # `asyncio.gather(*tasks, return_exceptions=True)`, and `_stream_node_to_queue` catches only
    # `Exception` — so the node is silently skipped and the graph reports `COMPLETED`. The same
    # absorption applied to an *external* cancellation would leave a document claiming a completed
    # run for a cancelled one.
    #
    # `task.cancelling()` is the mechanism. A flag set by the handler above cannot see a
    # cancellation the handler never received. Comparing `execution_order` against an
    # expected node set would have to know the routed shape of *this* run (escalate or run_report,
    # implement branch or not), and would call a legitimately routed halt a cancellation. The count is
    # asyncio's own bookkeeping: it goes up on every `cancel()` and down only on `uncancel()`, so a
    # delta greater than zero after a *normal* return means a cancellation was requested during the
    # invocation and nothing consumed it. Raising a fresh `CancelledError` on that reading still
    # reaches `asyncio.wait_for` as `TimeoutError`, so the caller's contract is identical to the
    # delivered case.
    #
    # **The bounds: there are two of them in opposite directions.**
    #
    # *False negative.* An absorber that also calls `uncancel()` puts the count back and is invisible
    # here. The SDK's own `wait_for(queue.get(), timeout=0.1)` poll is not such an absorber:
    # `asyncio/timeouts.py::__aexit__` converts only when
    # `task.uncancel() <= self._cancelling`, so a second, external `cancel()` makes that poll **re-raise**
    # the `CancelledError` rather than swallow it.
    #
    # *False positive.* `Task.cancel()` increments `cancelling()` **synchronously**, so a cancellation
    # that lands between `drive()` returning and this line reads as `absorbed: true` for a cancellation
    # that was merely late. What that costs is one mislabelled trace field: the halt then declines,
    # because a terminal artifact exists on any path where `drive()` returned, so the absorbed prose is
    # not written.
    if task is not None and task.cancelling() > requested_before:
        written = _halt_on_cancellation(ledger, None, absorbed=True)
        # Fresh, because there is no original to re-raise — the point is that nothing arrived here.
        # Raising is not optional: returning would let `run_pipeline` report a completed run and
        # `_run_command` print "run complete" for a run its caller had stopped.
        # `.get`, not `[...]`: this expression is the last thing standing between a cancellation and
        # the caller, and a `KeyError` from a ledger missing a field would replace an honest
        # cancellation with an unrelated exception — the failure mode `PipelineHalted` exists to avoid.
        #
        # The second clause is worded from what actually landed, because on this route the halt usually
        # **declines**: `drive()` returned, so a terminal node ran, so `status.md` is normally already
        # there.
        where = (
            f"see HALT.md in {ledger.get('run_dir')}"
            if written is not None
            else f"the run directory is {ledger.get('run_dir')}, where a terminal document was already "
            f"present so no HALT.md was written; `trace.jsonl` records the cancellation"
        )
        raise asyncio.CancelledError(
            f"{RUN_CANCELLED}: the graph returned a result while a cancellation was pending on this "
            f"task, so the run did not complete; {where}"
        )

    # **The graph returned and nothing was cancelled — but did it say it finished?** There is no
    # exception anywhere: the SDK's own execution-limit check sets `Status.FAILED` and `return`s;
    # nothing raises.
    #
    # Second and not first: the cancellation branch above owns the case where both are true,
    # because a cancellation is the caller's decision and has to arrive as one. `graph_outcome` cannot
    # raise and `.completed` is true only for a status that *names* a completed graph, so an unreadable
    # status halts rather than being waved through — `None` means "did not say".
    outcome = graph_outcome(result, budget_s=budget_s)
    if not outcome.completed and _scored_partial(
        ledger, outcome, result, status_before=status_before
    ):
        return
    if not outcome.completed:
        # Raising, not returning: a return would print `run complete` for this. The exception is
        # built by the helper so the halt is written before anything unwinds, and its message is worded
        # from what actually landed on disk rather than from what was attempted.
        raise _halt_on_incomplete_graph(ledger, outcome)

    # **The graph said it completed — but did every node it was built with actually run?** Nothing
    # raised, nothing was cancelled *that this process can see*
    # (`asyncio.current_task().cancelling()` reads 0, because nobody cancelled the task — the cancellation
    # was raised inside a node's own body), and the status is `COMPLETED`.
    #
    # **What is compared is a route, not a node count**: this graph has two terminal nodes and every
    # legitimate run reaches exactly one, so the executed list is a proper subset of the node set on
    # *every* run. `graph_completeness` checks the property the SDK's own readiness rule guarantees —
    # a node runs only in the batch after a node with an edge into it finished — against the built
    # graph's own edges.
    #
    # **Third, in order after the two checks above it.** A
    # cancellation is the caller's and comes first. A graph that *admitted* to not completing comes second,
    # because its status is a stronger fact than this check's inference and its halt already prints the
    # budget an operator would change — and its executed list would trip this check too, so an inverted
    # order would relabel every timed-out run. This one is last and runs only when the graph claimed
    # success.
    completeness = graph_completeness(graph, outcome)
    if completeness.broken:
        # Raising, for the reason the branch above raises: a return would print `run complete`.
        raise _halt_on_never_ran(ledger, completeness)
    if completeness.checked != COMPLETENESS_CHECKED:
        # **The check could not look, and that must not read as "nothing was wrong".** Not fatal — a check
        # with a blind spot has found nothing, and halting a healthy run over the audit's own failure would
        # trade the deliverable for the audit trail — but not silent either, or a disabled check and a
        # clean run would produce the same log.
        record_unchecked_completeness(ledger, completeness)


async def run_pipeline(
    seed: Seed,
    roles: RoleNodes,
    settings: Settings,
    run_id: str,
    respond: Callable[[Any], str],
    ledger: RunLedger | None = None,
) -> RunLedger:
    """Own the run directory, the ledger and the single graph invocation.

    `ledger` is injectable because roles have to be built *against* a run — the Developer's path
    jail and `resolve_gap`'s audit trail both need `workspace`/`run_dir` — so the entry point
    creates it before `build_roles` and hands the same one here. With None the run creates its
    own, for tests that inject fake roles.
    """
    ledger = new_run(settings, run_id) if ledger is None else ledger
    write_artifact(ledger, "ledger.json", ledger_document(ledger))
    write_artifact(
        ledger,
        "seed.json",
        json.dumps(
            {"prompt": seed.prompt, "source": seed.source, "reference": seed.reference}, indent=2
        ),
    )
    # `prompt.md` beside `seed.json`, and it is not a duplicate of it. `seed.json` is the machine
    # copy in the run directory — `resume_pipeline` reads the prompt back out of it — and it never
    # reaches the artifacts directory. This writes the same text as a document, to **both** roots,
    # through the same writer as the other three.
    #
    # **Before the graph.** Every other document is written by the role that authored it,
    # so a run that halts at `req_gate` has none of them; this one exists from the first line of the
    # run.
    write_prompt_document(ledger, seed.prompt, source=seed.source, reference=seed.reference)
    graph = build_graph(roles, ledger, settings)
    # The test preflight starts here, beside the
    # Business Agent, so the baseline is measured while the authoring roles work; the `developer` node's
    # gate awaits it. A `RoleNodes` without a runner is a no-op.
    start_test_preflight(roles)
    # The declared budget travels with the drive, not read back off the graph: `build_graph` handed this
    # same value to `set_execution_timeout`, so it is the number the halt should print when the graph
    # reports having run past it — and passing it keeps `cli.py` out of the set of modules that read SDK
    # attributes (`pyproject.toml` pins the SDK narrowly to bound the two that already do).
    await _drive_or_halt(
        graph, seed.prompt, ledger, respond, budget_s=settings.execution_timeout_seconds
    )
    write_artifact(ledger, "ledger.json", ledger_document(ledger))
    return ledger


async def resume_pipeline(
    run_id: str, roles: RoleNodes, settings: Settings, respond: Callable[[Any], str]
) -> RunLedger:
    """Continue a run that stopped on an interrupt, using its persisted ledger.

    Resume replays the graph with the persisted ledger, so the
    documents the original run already produced (`requirements.md`, `design.md`, `tasks.md`) are on
    disk and the run's recorded identity — its id, workspace, artifacts directory and trace log — is
    the one the replay writes into. It does not restore Strands' own agent conversation state, so
    resume is correct for a run that paused during the Business Agent stage, which is the only stage
    that raises `resolve_gap` interrupts.

    **There is no budget for a resume to reset.** Each role runs exactly once and the graph is
    acyclic, so "the same run does not get more attempts than the requirements allow" is a property
    of the graph's shape rather than of a counter carried in the ledger.
    """
    ledger_path = settings.runs_dir / run_id / "ledger.json"
    if not ledger_path.exists():
        raise FileNotFoundError(f"no ledger for run {run_id!r} at {ledger_path}")
    ledger: RunLedger = json.loads(ledger_path.read_text(encoding="utf-8"))
    # **The rehydrate is the one path an earlier attempt's per-attempt facts can arrive by, so they are
    # dropped here.** A plain `run` cannot inherit them — `new_run`
    # returns a fresh dict — but this reads the previous attempt's `ledger.json`, and if that attempt
    # completed it recorded that *it* wrote `status.md`, which of the eight build states it rendered, and
    # what it made of a `HALT.md` beside it. None of the three is true of the replay until the replay makes
    # it true, and `_report_completion` gates exit 0 on the first of them.
    for stale in LEDGER_ATTEMPT_KEYS:
        ledger.pop(stale, None)
    seed_path = settings.runs_dir / run_id / "seed.json"
    seed_record = json.loads(seed_path.read_text(encoding="utf-8"))
    prompt = seed_record["prompt"]
    # Written here too, the same bytes: the replay is the same run with the same prompt, so this is
    # idempotent, and it puts `prompt.md` in the directory of a run that has none.
    # `source` and `reference` come from `seed.json` because that is where this attempt's prompt came
    # from.
    write_prompt_document(
        ledger,
        prompt,
        source=seed_record.get("source") or "",
        reference=seed_record.get("reference"),
    )
    graph = build_graph(roles, ledger, settings)
    start_test_preflight(roles)  # the same overlap as `run_pipeline`'s
    # Same budget, same reason as `run_pipeline`. A replay gets the graph's whole allowance again:
    # `set_execution_timeout` bounds one
    # invocation and there is no per-run clock in the ledger for a resume to inherit.
    await _drive_or_halt(
        graph, prompt, ledger, respond, budget_s=settings.execution_timeout_seconds
    )
    write_artifact(ledger, "ledger.json", ledger_document(ledger))
    return ledger


def _run_id(seed: Seed) -> str:
    # Callers own identity; derive a stable id from the reference when there is one.
    return seed.reference or f"cli-{hashlib.sha1(seed.prompt.encode()).hexdigest()[:8]}"


def _settings_for(mode: str | None) -> Settings:
    """Environment settings, with `--mode` taking precedence over `AA_MODE`, so
    `autonomous-agent run --mode interactive` keeps its human-in-the-loop guarantee.
    """
    settings = Settings.from_env()
    if mode is None:
        return settings
    return replace(settings, mode=cast(Mode, mode))


def _grounded(settings: Settings, use_tools: Callable[[list[Any]], None]) -> None:
    """Open one Lorekeeper MCP client for the whole invocation and hand its tools to `use_tools`.

    The roles are built inside `use_tools`, with the tools and against the run's ledger: without
    tools every agent would have `tools=[]` and no grounding, and without a ledger the Developer's
    `Guardrail` has `workspace=None` and refuses every path.

    The client's `with` block spans the entire graph invocation — every role's grounding search, from
    the Business Agent's to the Developer's: MCP-backed tools stop working once their client's context
    closes, and one client per agent would spawn one `lorekeeper.cli serve` subprocess per agent.
    """
    client = lorekeeper_client(settings)
    with client:
        tools = client.list_tools_sync()
        # Before anything is designed: with no ingested corpus the agents would invent a system to
        # build against, and every artifact after that point would be fiction.
        preflight(tools, lambda: list_repositories_via(client))
        use_tools(tools)


#: How a container this run could not remove is recorded. Deliberately *not* `phase="exit"`:
#: `nodes/terminal.py` builds the run report from the `exit` events of nodes it knows, and this is
#: bookkeeping about a container rather than a stage of the pipeline.
SANDBOX_NODE = "sandbox"
TEARDOWN_FAILED = "teardown_failed"


def _sandbox_lifecycle(
    settings: Settings, ledger: RunLedger, *, required: bool = True
) -> AbstractContextManager[Any]:
    """The Executer's container as a context manager, scoped to one run.

    One line, and it earns its own function twice over. It is the **only** place the lifecycle's
    signature is spelled, so `roles/sandbox.py` can settle how a container is named, mounted and
    removed without `cli.py` knowing; and it is the seam the tests replace, which is what keeps a suite
    that exercises an implementing run hermetic and free of any need for a Docker daemon.

    Both arguments come from the ledger and neither is optional here. The **workspace** is what gets
    bind-mounted, and it is the whole point of the exercise: without it the Executer builds the image's
    own contents rather than the code the Developer just wrote. The **run id** only names the container,
    but it is passed because the alternative is worse than a default — `sandbox_session` falls back to
    the workspace's parent directory, which is the run id for a workspace `ledger.new_run` built and
    something else entirely for a harness that points `ledger["workspace"]` at a corpus worktree.

    Imported late for the same reason `build_roles` is: `roles/sandbox.py` reaches a container runtime,
    and a plan-only run — the default — must not pay for that import or depend on it being installed.
    """
    from autonomous_agent.roles.sandbox import sandbox_session

    return sandbox_session(
        settings,
        Path(ledger["workspace"]),
        run_id=str(ledger["run_id"]),
        required=required,
    )


def _close_sandbox(
    lifecycle: AbstractContextManager[Any], exc: BaseException | None, ledger: RunLedger
) -> None:
    """Remove the container, and never let that cost the run its report.

    A failed `docker rm` is a cleanup problem: `status.md` is already on disk by the time this runs, and
    trading the deliverable for a container that has to be reaped by hand anyway would be the wrong way
    round. So the failure is swallowed and recorded — the discipline `activity.py`'s hooks and
    `autonomous_agent/harness/accounting.py::token_log_line` already follow — because swallowing it silently would
    hide a leaked container from the operator who has to go and remove it.

    The exception in flight is passed on to the lifecycle, so a session that wants to keep a container
    for inspection on a failed run can see that the run failed. What is *not* honoured is a `True`
    return: a cleanup step may not suppress the run's own failure, since `HALT.md` has already been
    written and `main`'s exit code is decided from that exception.
    """
    try:
        if exc is None:
            lifecycle.__exit__(None, None, None)
        else:
            lifecycle.__exit__(type(exc), exc, exc.__traceback__)
    # Broad and terminal: see the docstring. A cleanup failure is reported
    # in the trace and nowhere else.
    except Exception as failure:  # noqa: BLE001
        try:
            append_trace(
                ledger,
                {
                    "node": SANDBOX_NODE,
                    "phase": TEARDOWN_FAILED,
                    "error": type(failure).__name__,
                    "detail": str(failure),
                },
            )
        # A trace write is a file open per call and can fail on its own.
        except Exception:  # noqa: BLE001
            return


#: Printed once when contained roles make the host sandbox settings moot.
CONTAINED_SANDBOX_IGNORED = (
    "note: AA_CONTAINED_ROLES is on - the Developers and the integration pass run inside their own image "
    "(aa-developer) with the workspace mounted, so AA_SANDBOX_CONTAINER and AA_SANDBOX_IMAGE are ignored "
    "for this run"
)
#: The roles whose images every contained run needs: the integration
#: pass and the test preflight run in the developer image.
CONTAINED_IMAGE_ROLES: tuple[str, ...] = ("business", "architect_design", "developer")


def _inspect(argv: list[str]) -> int:
    return processes.run(argv, capture_output=True, text=True, check=False).returncode


def images_preflight(
    settings: Settings,
    *,
    runtime: str | None = None,
    runner: Callable[[list[str]], int] | None = None,
) -> list[str]:
    """Refuse a contained run before any spend when a role image is missing.

    Returns the images the run needs (empty when the switch is off). A missing image is
    `containers.ImagesMissing` - a `ValueError`, so `main` prints it and exits 2 like every other
    configuration error; a box with no container runtime at all is a `ValueError` naming the switch.
    Runs before the Lorekeeper client is opened and before `new_run` writes a directory, so a refused
    run costs nothing and leaves nothing.

    `runner` defaults to this module's `_inspect` looked up **at call time**, so a test that patches
    `cli._inspect` reaches it.
    """
    if not settings.contained_roles:
        return []
    if runner is None:
        runner = _inspect
    needed = [settings.role_image(role) for role in CONTAINED_IMAGE_ROLES]
    found = runtime or find_container_runtime()
    if not found:
        raise ValueError(
            "AA_CONTAINED_ROLES is on but no container runtime answers `images`; install one, name "
            f"it with {RUNTIME_ENV}, or set AA_CONTAINED_ROLES=false"
        )
    missing = missing_images(found, needed, runner)
    if missing:
        raise ImagesMissing(missing)
    return needed


def sweep_containers(roles: Any) -> list[str]:
    """Remove every container still carrying this run's label - the run's last act on
    every exit path, so no agent container outlives `autonomous-agent run`. Never raises."""
    dispatcher = getattr(roles, "dispatcher", None)
    if dispatcher is None:
        return []
    try:
        removed = list(dispatcher.sweep())
    except Exception:  # noqa: BLE001 - a sweep that fails must not change the run's exit code
        return []
    if removed:
        print(f"swept {len(removed)} agent container(s) left by this run", file=sys.stderr)
    return removed


@contextmanager
def _run_sandbox(settings: Settings, ledger: RunLedger, *, required: bool = True) -> Iterator[Any]:
    """Own the Executer's container for exactly as long as this run needs it.

    This is the second resource whose scope is the whole invocation, and it is held in the same place
    and on the same discipline as the first: `_grounded` keeps one Lorekeeper MCP client open across
    every role's grounding search. The container is that shape of thing for a sharper reason — with
    `AA_SANDBOX_IMAGE` it is *created*, with `runs/<id>/workspace` bind-mounted into it, so nothing else
    can be relied on to remove it, and every exit path has to lead through here: a completed run, a gate
    refusal that reached `escalate`, `_drive_or_halt`'s exception route, an execution timeout. (With
    `AA_SANDBOX_CONTAINER` the session attaches to a container the operator started and removes
    nothing — that is `roles/sandbox.py`'s decision, and this end of the wiring is the same either way.)

    Two properties are structural rather than defensive:

    **A plan-only run creates nothing.** `implement_code` false means the Executer is not built and the
    graph has no build stage, so a container would be started, paid for, and removed with nothing ever
    run inside it. The branch is on the setting, before the lifecycle is even constructed, which is the
    same shape as `graph.py`'s and `build_roles`'s decisions from the same setting.

    **Creation failures are not caught.** A missing daemon, an unbuildable image, an unnamed container:
    those are operator errors, and this runs before `build_roles` and therefore before any model call,
    so they surface as `main`'s "error: ..." and exit 2 having spent nothing. It is teardown, and only
    teardown, that is allowed to fail quietly — see `_close_sandbox`.
    """
    if settings.contained_roles:
        # Contained roles: the Executer's shell runs
        # inside its own image, so the host creates no run container and the two sandbox settings are
        # ignored - said once, so a harness or an operator who set them can read why nothing attached.
        if settings.implement_code and (settings.sandbox_container or settings.sandbox_image):
            print(CONTAINED_SANDBOX_IGNORED, file=sys.stderr)
        yield None
        return
    if not settings.implement_code:
        yield None
        return
    lifecycle = _sandbox_lifecycle(settings, ledger, required=required)
    sandbox = lifecycle.__enter__()
    try:
        yield sandbox
    except BaseException as exc:
        _close_sandbox(lifecycle, exc, ledger)
        raise
    else:
        _close_sandbox(lifecycle, None, ledger)


def _kept_halt_clause(reason: str | None) -> str:
    """What can honestly be said about a `HALT.md` sitting beside this run's report. Never raises.

    The branch that calls this reads `terminal_artifact_written`, which answers only *which of the
    two names is on disk* — not what the file under the name `HALT.md` is: it may be a directory
    (`not_a_file`), a halt whose own `**Run:**` line names a different run (`unrecognised`),
    arbitrary text (`unrecognised`), or this run's own earlier `pipeline_error` halt that
    the rename could not move (`failed`: a completion supersedes that reason).

    So the clause is chosen from `terminal.halt_reason_written`, which is a **second fact about the same
    file** — all three of the provenance tests, applied to the document itself. Three clauses, from
    what that reader establishes and no further:

    * a reason in `KEPT_THROUGH_COMPLETION` — the document names a refusal a completion of this run keeps;
    * a reason in `SUPERSEDED_BY_COMPLETION` — it names one a completion *falsifies*, and it is still under
      that name rather than moved aside, which is what `status.md`'s `stale, and it could not be moved`
      section is for;
    * anything else, `None` included — nothing here established that the file is a halt of this run at all.

    The third clause carries the `None` case rather than a fourth branch: `halt_reason_written`
    cannot tell "foreign" from "unreadable" from "not a regular file". Which of them it was is in
    `status.md`'s earlier-halt section and in
    the `run_report`/`earlier_halt` trace event, both written by the run that computed the verdict.
    """
    if reason in KEPT_THROUGH_COMPLETION:
        return (
            f"it names `{reason}`, one of the refusals a completion of this run keeps rather than "
            f"supersedes"
        )
    if reason in SUPERSEDED_BY_COMPLETION:
        return f"it names `{reason}`, a reason a completed run falsifies, and it is still under that name"
    return (
        "nothing here established that it is a halt of this run at all — it may be another run's, "
        "unreadable, or not a regular file"
    )


def _earlier_halt_clause(verdict: Any) -> str:
    """Whether this attempt's report has an earlier-halt section to read, from what it recorded. Never raises.

    `run_report` records the `Supersession` it rendered from in `LEDGER_REPORT_EARLIER_HALT`, and
    `_earlier_halt_section` renders `""` for `SUPERSEDE_ABSENT` and a section for the other six — so that
    one value decides this clause, and it is the same fact the document was built from rather than a second
    reading of the directory.

    The clause says "what it found under that name" rather than "this file": on
    `SUPERSEDE_MOVED` the section describes a document that is no longer at that path, so a `HALT.md` there
    now is not the one it accounts for. Anything not one of `SUPERSEDE_OUTCOMES` — a hand-edited ledger,
    an unknown outcome, `None` for "did not say" — falls to the last clause,
    which claims nothing about a section. **Membership rather than
    `isinstance(verdict, str)`**: a garbage string is never printed to an operator as an outcome.
    """
    if verdict == SUPERSEDE_ABSENT:
        return (
            f"this attempt's report carries no earlier-halt section — nothing was under that name when it "
            f"looked — so {STATUS_DOCUMENT} does not account for this file"
        )
    if verdict in SUPERSEDE_OUTCOMES:
        return (
            f"this attempt's report accounts for what it found under that name in its earlier-halt "
            f"section, as `{verdict}`"
        )
    return f"what this attempt's report says about it, if anything, is in {STATUS_DOCUMENT} itself"


def _report_completion(ledger: RunLedger) -> int:
    """What the console says after the graph returned, and the exit code that goes with it. Never raises.

    **The rule, in one line: exit 0 means *this attempt* wrote `status.md`.** Nothing else does, and nothing
    weaker is claimed.

    The run directory alone cannot say that: `_run_id` is `sha1(prompt)[:8]`-deterministic and
    `new_run` mkdirs `exist_ok`, so two `run --prompt X` commands share a directory, and a second
    attempt refused at a gate would find the first attempt's `status.md` there. So the branch reads a
    second fact — `LEDGER_REPORT_WRITTEN`, which only `run_report` writes and which `new_run` cannot
    inherit — and the gate-refused attempt takes the halted branch, on stderr, with exit 1, like
    every other refusal. (`LEDGER_BUILD_STATE` cannot be that fact: a plan-only run renders no build
    line, so its absence is that mode's ordinary case.)

    **The build-state note** distinguishes a run whose build stage never finished from a run that
    built and tested: both print `run complete: <dir>` and return 0.

    **The exit code for a *completed* run is 0** — including for a caught
    Executer failure. The run *did* produce its documents, so a non-zero code would report a delivered spec
    as a failed invocation, and 130 already means "the caller stopped it".

    **A halted run exits 1.** A routed gate refusal — `escalate` writing `HALT.md` and no report —
    reaches here; it is not an *error* — it is the pipeline
    deciding correctly, and nothing here re-decides it — but "the run halted" is what the caller is told,
    on stderr, with the reason named from the halt's own header rather than from a payload nothing persists.
    The vocabulary is `0` completed / `1` halted / `2` operator error / `130` cancelled.

    **The shapes are read off the directory and off this attempt's own ledger, not inferred.** The directory
    is read through the same `terminal_artifact_written` the halt writers consult, so the console and the
    writers cannot disagree about what is there; the ledger supplies the one thing the directory cannot say,
    which is who wrote it. Five shapes, and the first two differ in that fact alone:

    * `status.md` present **and this attempt wrote it** — a completed run, whatever else is beside it. Exit
      0. A `HALT.md` beside it gets a line of its own rather than being silently outranked, and **every
      clause of that line is worded from a fact rather than from the filename** — see `_kept_halt_clause`
      for what the halt is and `_earlier_halt_clause` for whether the report accounts for it.
    * `status.md` present **and this attempt did not write it** — this attempt produced no report. If a
      `HALT.md` is there too it is reported as halted, exit 1, with the extra clause that the report in that
      directory is not this attempt's; if there is no halt either, this attempt left no terminal document of
      its own and that is what is said, exit 1. Both refuse to print `run complete` for an invocation whose
      own deliverable does not exist.
    * `HALT.md` and no report — halted. Exit 1. That this is *this* attempt's halt is a property of the
      graph rather than an assumption: an attempt that reached `run_report` would have written a report and
      set the ledger key this branch has just failed to find.
    * the run directory could not be read — **not established**, and it exits 1 for the reason
      `graph_outcome` treats an unreadable status as not-completed: a false failure is recoverable and a
      false success is not. `None` means "did not say" here as everywhere else in this product. Checked
      before the ledger key, deliberately: a directory nothing could read is a stronger fact than anything
      the ledger says about what landed in it.
    * neither document — arriving past all four
      of `_drive_or_halt`'s checks. No known route reaches it (a terminal node whose write failed
      raises, and the raise writes a halt), so this branch is a report and not a diagnosis: it says what is
      missing and exits 1 rather than printing success for an empty directory.

    Three facts are read from the ledger rather than from the document, and all three are there because
    `run_report` put them there as it wrote: which of the eight build states it rendered
    (`nodes/terminal.LEDGER_BUILD_STATE`), that it wrote the report at all (`LEDGER_REPORT_WRITTEN`), and
    what it recorded about a `HALT.md` in the directory (`LEDGER_REPORT_EARLIER_HALT`). Re-deriving any of
    them here would be a second opinion about a document this frame did not write. An absent build state
    means no build line was rendered at all — a plan-only run, or a graph that never reached the Executer —
    and prints nothing extra; an absent `LEDGER_REPORT_WRITTEN` means something stronger, that this attempt
    wrote no report, and it is the whole difference between the first two shapes above.
    """
    # One read, and it is the same function the three consulting halt writers use. Reading the directory
    # twice would let the console and the writer that just declined disagree about it.
    present = terminal_artifact_written(ledger)
    # The second fact, and the one no reading of the directory can supply: only `run_report` writes this
    # key, and `new_run` builds a fresh ledger per invocation, so it is true of **this attempt** and of no
    # earlier one that happened to share the run id. `resume_pipeline` drops it when it rehydrates
    # `ledger.json`, which is the one path an inherited copy could arrive by.
    mine = LEDGER_REPORT_WRITTEN in ledger
    if present is not None and STATUS_DOCUMENT in present and mine:
        print(f"run complete: {ledger['run_dir']}")
        state = ledger.get(LEDGER_BUILD_STATE)
        if isinstance(state, str) and state != BUILD_OK:
            print(f"note: build state: {state} — see status.md in the run directory")
        if HALT_DOCUMENT in present:
            # Three clauses, three facts, and none of them the filename: what the other document is
            # (`_kept_halt_clause`, from its own reason), whether this attempt's report accounts for it
            # (`_earlier_halt_clause`, from the verdict that report was rendered from), and that the report
            # is this attempt's — which is this branch's own condition rather than an inference from the
            # directory.
            print(
                f"note: {HALT_DOCUMENT} is here too — {_kept_halt_clause(halt_reason_written(ledger))}; "
                f"{_earlier_halt_clause(ledger.get(LEDGER_REPORT_EARLIER_HALT))}, and {STATUS_DOCUMENT} "
                f"is this attempt's own report"
            )
        return 0
    if present == TERMINAL_ARTIFACT_UNKNOWN:
        # Still **1**, and before the ledger fact is allowed to decide anything: a directory nothing
        # could read is the stronger fact, and `graph_outcome`'s rule applies — a false failure is
        # recoverable and a false success is not. The sentence has two forms, because
        # with `mine` true the unqualified one under-claims: `run_report`'s write **returned**, so that this
        # attempt ended with a report *is* established, and what is not established is whether it is still
        # there.
        unread = (
            f"this attempt's {STATUS_DOCUMENT} write returned, so it did produce a report — but whether "
            f"that document is still in {ledger.get('run_dir')} is not established, because the directory "
            f"could not be read"
            if mine
            else f"the graph finished, but {ledger.get('run_dir')} could not be read — whether this run "
            f"ended with a report or a halt is not established, and neither is being claimed"
        )
        print(f"error: {unread}", file=sys.stderr)
        return 1
    # Reached with a `status.md` on disk that this attempt did not write: it says one is there and
    # declines to say whose, which is as far as the two facts reach: an earlier attempt of this run id
    # and a hand-copied file reach the same state and nothing here can tell the two apart.
    unclaimed = present is not None and STATUS_DOCUMENT in present
    # `mine` and no report on disk. Established: the write returned. Not established: where the document
    # went, which is not this frame's to explain.
    vanished = mine and not unclaimed
    if present is not None and HALT_DOCUMENT in present:
        reason = halt_reason_written(ledger)
        # Worded from what was read: the reason is named only when the halt's own header and this run's
        # `**Run:**` line both check out, so a document this product cannot account for is reported as a
        # halt without a reason rather than having a reason read out of it.
        named = f" — {reason}" if reason else ""
        # Three tails, because each is false in the other two's shape. The unqualified one is a claim about
        # the *directory* — "no status.md was written" — and in the two-invocation shape there is one, written
        # by something that is not this attempt. It is kept verbatim for the shape it is true of.
        outcome = (
            f"this attempt wrote no {STATUS_DOCUMENT}, and the {STATUS_DOCUMENT} in that directory is not "
            f"this attempt's report"
            if unclaimed
            else (
                f"this attempt's {STATUS_DOCUMENT} write returned, but no {STATUS_DOCUMENT} is in that "
                f"directory now"
                if vanished
                else f"no {STATUS_DOCUMENT} was written, so this run produced no report"
            )
        )
        print(
            f"error: run halted{named}: see {HALT_DOCUMENT} in {ledger.get('run_dir')} — {outcome}",
            file=sys.stderr,
        )
        return 1
    if unclaimed:
        # A report this attempt did not write, and no halt either. Unreachable by any route known today —
        # a graph that finishes without reaching `run_report` either routes through `escalate`, whose
        # `HALT.md` the branch above would have found, or raises past this frame entirely — so this is a
        # report and not a diagnosis, exactly as the no-document branch below is: it says what the two facts
        # establish and exits 1 rather than reporting a document this attempt did not write as its outcome.
        print(
            f"error: this attempt wrote no {STATUS_DOCUMENT} and left no {HALT_DOCUMENT}: the "
            f"{STATUS_DOCUMENT} in {ledger.get('run_dir')} was not written by this attempt, so nothing in "
            f"that directory says how this one ended; `trace.jsonl` is how far it got",
            file=sys.stderr,
        )
        return 1
    if vanished:
        # The write returned and the document is not there. Said as the two facts, not as the sentence below,
        # which would deny the write — and not as a diagnosis either, since nothing here removes a report.
        print(
            f"error: this attempt's {STATUS_DOCUMENT} write returned, but {ledger.get('run_dir')} now holds "
            f"neither {STATUS_DOCUMENT} nor {HALT_DOCUMENT}; `trace.jsonl` is how far it got",
            file=sys.stderr,
        )
        return 1
    print(
        f"error: the graph finished and {ledger.get('run_dir')} holds neither {STATUS_DOCUMENT} nor "
        f"{HALT_DOCUMENT}, so nothing in it says how this run ended; `trace.jsonl` is how far it got",
        file=sys.stderr,
    )
    return 1


def _run_command(prompt: str, mode: str | None) -> int:
    from autonomous_agent.roles.factory import build_roles  # late: constructs Bedrock clients

    settings = _settings_for(mode)
    images_preflight(settings)
    seeds = asyncio.run(CliTrigger(prompt).poll())
    # One code per seed, aggregated by `max` below: a trigger can yield several, and a run that halted must
    # not be reported as a success because a later one completed. `max` rather than "the last one" for that
    # reason, and it composes with the vocabulary as long as the codes stay ordered by severity (0 < 1).
    codes: list[int] = []

    def go(tools: list[Any]) -> None:
        for seed in seeds:
            run_id = _run_id(seed)
            # The ledger exists before the roles do, so the roles can be built against this run.
            ledger = new_run(settings, run_id)
            # And the container exists before the roles too, and outlives the graph: it mounts
            # `ledger["workspace"]`, which `new_run` has just created, and the Executer is constructed
            # *with* it. Per seed rather than per invocation, because the workspace it mounts is.
            with _run_sandbox(settings, ledger) as sandbox:
                roles = build_roles(
                    settings, lorekeeper_tools=tools, ledger=ledger, sandbox=sandbox
                )
                try:
                    done = asyncio.run(
                        run_pipeline(seed, roles, settings, run_id, console_respond, ledger=ledger)
                    )
                finally:
                    sweep_containers(roles)
            codes.append(_report_completion(done))

    _grounded(settings, go)
    # `default=0` for a trigger that yielded no seed at all: nothing ran, nothing halted.
    return max(codes, default=0)


def _resume_command(run_id: str, mode: str | None) -> int:
    from autonomous_agent.roles.factory import build_roles

    settings = _settings_for(mode)
    ledger_path = settings.runs_dir / run_id / "ledger.json"
    if not ledger_path.exists():
        raise FileNotFoundError(f"no ledger for run {run_id!r} at {ledger_path}")
    ledger: RunLedger = json.loads(ledger_path.read_text(encoding="utf-8"))
    images_preflight(settings)

    # One resume, so one code — the list is for `_run_command`'s several seeds, not for this.
    codes: list[int] = []

    def go(tools: list[Any]) -> None:
        # A resume replays the graph, so it builds roles and needs a container of its own: the one the
        # original run created was removed when that run ended, by this same lifecycle.
        with _run_sandbox(settings, ledger) as sandbox:
            roles = build_roles(settings, lorekeeper_tools=tools, ledger=ledger, sandbox=sandbox)
            try:
                done = asyncio.run(resume_pipeline(run_id, roles, settings, console_respond))
            finally:
                sweep_containers(roles)
        codes.append(_report_completion(done))

    _grounded(settings, go)
    return max(codes, default=0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="autonomous-agent")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run the pipeline on a prompt")
    run.add_argument("--prompt", required=True)
    run.add_argument("--mode", choices=["autonomous", "interactive"], default=None)
    resume = sub.add_parser("resume", help="continue a run that paused for a human")
    resume.add_argument("--run-id", required=True)
    resume.add_argument("--mode", choices=["autonomous", "interactive"], default=None)
    # Corpus registration from the store: `list-corpus`, `add-corpus`, ...
    corpus_commands.register(sub)
    mcp_access.register(sub)
    args = parser.parse_args(argv)

    if args.command == "run" and not args.prompt.strip():
        print("error: --prompt must not be empty", file=sys.stderr)
        return 2

    # Everything below is an actionable message plus a non-zero exit, never a traceback: a
    # configuration problem, a missing corpus and a halted run are all things an operator fixes, and
    # a stack trace tells them less than the sentence the exception already carries.
    try:
        if args.command in corpus_commands.COMMANDS:
            return corpus_commands.dispatch(args)
        if args.command in mcp_access.COMMANDS:
            return mcp_access.dispatch(args)
        if args.command == "run":
            return _run_command(args.prompt, args.mode)
        if args.command == "resume":
            return _resume_command(args.run_id, args.mode)
    # Three classes, one handler, one exit code.
    #
    # **1, and not 0.** A *caught Executer failure* exits 0: that run **completed**, `status.md` is
    # on disk, it says which of the eight build states it was in, and `_report_completion` prints a
    # note naming it. This case is the opposite: nothing completed, there is no `status.md`, and the
    # deliverable does not exist. This handler is reached only by a raise, and the Executer frame
    # raises nothing.
    #
    # **These three are not the only halts that exit 1.** A routed gate refusal never
    # raises — `escalate` is a graph node and the graph completes — so it returns through `_report_completion`
    # instead, which reports it as halted and returns 1 from there: a run that ends in a `HALT.md`
    # and no report exits 1 whether its reason
    # came from a gate or from a run-level writer. What distinguishes them is the reason, not the code.
    # **One exception:** a cancellation ends in a `HALT.md` and no report and
    # exits **130**, because 130 says something 1 does not — that the caller stopped it rather than the
    # pipeline stopping itself.
    #
    # **1, and not 130 or 2.** 130 means "the caller stopped it" and nobody did — `_drive_or_halt` checks
    # `cancelling()` first precisely so a real cancellation keeps that code. 2 is for what an operator gets
    # told before any money is spent (bad arguments, no corpus, no container), and this is discovered after
    # a whole graph's worth of spend. So it is 1, the same as `PipelineHalted`, because for a caller the
    # three are one outcome: the run stopped itself and there is a record naming why. What distinguishes
    # them is the **reason** — `pipeline_error`, `graph_not_completed`, `node_never_ran` — which is in the
    # message here and in `HALT.md`, so a fourth exit code would narrow the contract without telling a
    # script anything new. `NodeNeverRan` carries one caveat the other two do not
    # and its message states it per run: on the shapes where a terminal document was already present the
    # halt **declines**, so the reason is in this message and in `trace.jsonl` rather than in a file.
    except (PipelineHalted, RunNotCompleted, NodeNeverRan) as halted:
        print(f"error: {halted}", file=sys.stderr)
        return 1
    # A cancelled run, at the one place a cancellation stops being an exception and becomes an exit
    # code. Both spellings arrive here: the first Ctrl-C reaches
    # `_drive_or_halt` as a `CancelledError`, is halted and re-raised, and `asyncio.run` converts it
    # back to `KeyboardInterrupt` for this frame; the absorbed-cancellation branch raises a
    # `CancelledError` that no signal handler will convert.
    #
    # This is the process boundary, so returning is not swallowing: the run's `HALT.md` is already on
    # disk, `_run_sandbox` has already removed the container on its way past, and there is nothing left
    # for the cancellation to propagate *to*. 130 is the shell's convention for SIGINT (128 + 2) and is
    # distinct from the 1 a halted run returns and the 2 an operator error returns, so a script can tell
    # "I stopped it" from "it stopped itself".
    except KeyboardInterrupt, asyncio.CancelledError:
        # Careful about what this claims. The halt is
        # *usually* on disk, but: a second Ctrl-C arrives as a `KeyboardInterrupt` that `_drive_or_halt`
        # never sees; a cancellation landing after a terminal document declines to write rather than
        # overwrite it; and a Ctrl-C at `console_respond`'s blocking
        # `input()` prompt never passes through `_drive_or_halt` **at all**, because the interrupt is
        # raised inside `drive`'s synchronous callback rather than into the awaiting frame, so no
        # cancellation path runs and no `HALT.md` is written. (That window has its own oddity: under
        # PEP 475 the *first* Ctrl-C during `input()` is retried away by CPython, so it does nothing
        # visible.) Hence a sentence that points at the run directory and lists why the file may not be
        # there, rather than one that asserts a file.
        print(
            f"error: cancelled — the run stopped where it was, and nothing after that point ran. Its "
            f"run directory has a HALT.md naming {RUN_CANCELLED}, unless it had already written a "
            f"status.md, was stopped while waiting for your answer at an interactive prompt, or was "
            f"killed a second time before it could write one.",
            file=sys.stderr,
        )
        return 130
    except (CorpusNotIngested, SandboxRequired, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    return 2
