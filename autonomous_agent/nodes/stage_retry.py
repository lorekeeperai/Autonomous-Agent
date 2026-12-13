"""A design stage that fails on a model-service error is tried once more from what the run holds.

A stage's failure is not a decision, and two things it worked from are still in the run when it
fails:

* **the requirements** - the stage's task, the gate-approved artifact the graph handed it;
* **the research digests** - every `dispatch_research` call of the role is a record in the run
  ledger (`ledger["research"]`: the in-process tool and the host broker of a role container or a
  hosted session both write it there), each done job with its whole digest.

`run_stage` is called by the two node shapes a design stage has - `nodes/segments.SegmentedAuthor`
(in process) and `nodes/contained.ContainedRole` (a role container, a hosted session) - around the
one call that does the stage's work. When that call raises a model-service error
(`roles.retry.CLASS_TRANSIENT`, or a session's failure text naming one) and the pipeline's time
budget is not spent, the stage runs **once** more: a fresh conversation (`reset`), the same task,
and after it one block holding the role's earlier dispatch results - the jobs that have a digest,
with the fields the tool's own result carried, and each dispatch's overlap. The role's research
budget is per run, so the jobs of the first attempt stay counted: the second attempt reads those
answers instead of paying for them again, and can still ask what they do not cover within what is
left of the cap. Nothing is taken from the role: the task is the first attempt's plus that block.

The first attempt's accepted sketch and each detail batch it finished are
artifacts of the stage as they complete (`nodes/stage_keep`: the ledger, and files under the run
directory - the agent directory of a role container or a hosted session, which the host reads
after the failure). The caller's `kept` says what the second attempt starts from, recorded as
`reused.sketch` and `reused.detail_batches` (`"<n> of <m>"`): a kept sketch skips the sketch call
and its scope rounds, a kept batch its detail call, and only the missing batches are authored. A
first attempt that failed before its sketch was accepted keeps nothing and authors it again.

The retry also covers the **bare in-process design agent**
(segment authoring off) and the **requirements stage**, in process (`RetriedRole`, the role's Agent
behind `run_stage` at `add_node`) and contained (`ContainedRole`). The same rule: once, only on a
model-service error, the same two events under the stage's node name, the role's own earlier
research digests after its task. Neither has a sketch to keep.

Never for another failure: a guard refusal, a validation error, an artifact that does not
validate, a timeout or a kill propagate at once. One retry at most; a second failure
propagates as the first would have. Two trace events under the stage's node name:
`stage_retry` (the decision: `taken`, `attempt`, `of`, `classification`, `reason`,
`first_attempt_s`, `remaining_s`, `reused`) and `stage_retry_result` (`ok`, `elapsed_s`, `error`).
"""

from __future__ import annotations

import contextlib
import json
import re
import time
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from strands import Agent
from strands.multiagent.base import MultiAgentBase, MultiAgentResult

from autonomous_agent import project_config
from autonomous_agent.activity import log_audit_event, truncate
from autonomous_agent.grounding.research import JOB_DONE, RESEARCH_KEY, RESULT_JOB_FIELDS
from autonomous_agent.ledger import RunLedger
from autonomous_agent.nodes import stage_keep
from autonomous_agent.nodes.base import as_multiagent_result

#: `roles.retry.CLASS_TRANSIENT`, by value: that package imports the graph, which imports the nodes,
#: so `classify` is bound at call time (`service_failure`).
CLASS_TRANSIENT = "transient"

#: The stages retried: the design and the requirements. A Developer's failure is its
#: story's attempt (`DevPool`) or the integration pass's own report.
RETRIED_STAGES: frozenset[str] = frozenset({"architect_design", "business"})
#: Attempts of the stage in all.
STAGE_ATTEMPTS: int = project_config.default("retry.stage_attempts")
PHASE_STAGE_RETRY = "stage_retry"
PHASE_STAGE_RETRY_RESULT = "stage_retry_result"
#: The ledger keys the pipeline's time budget is read from (`budget.Budget`).
STARTED_AT_KEY = "started_at"
EXECUTION_BUDGET_KEY = "execution_budget_s"

#: The head of the block the second attempt's task gains, and the block's text.
REUSE_HEADING = "## Research already done in this run"
REUSE_TEXT = (
    "An earlier attempt at this stage was stopped by a model-service error after it had dispatched "
    "the research below. These are the results of those dispatch_research calls: every question "
    "that was answered, with its whole digest, and each call's overlap. Read them as you would the "
    "tool's own results; dispatch research only for a question they do not answer."
)

#: A model-service error named in a failure's text: what a role container or a hosted session
#: leaves the host (its exception chain, in words). The names `roles.retry` classifies `transient`.
_SERVICE_ERROR_NAMED = re.compile(
    r"\b(ServiceUnavailable(Exception)?|ThrottlingException|TooManyRequestsException"
    r"|ModelThrottledException|ModelNotReadyException)\b",
    re.IGNORECASE,
)
#: The one failure type whose text is read: a session's. (By name: `dispatcher` imports nodes.)
_SESSION_FAILURE = "ContainerFailed"
#: A session failure that is the host's own verdict on the artifact, whatever its text quotes.
_NOT_A_SERVICE_FAILURE = "does not validate"


def _chain(exc: BaseException) -> list[BaseException]:
    seen: list[BaseException] = []
    todo: list[Any] = [exc]
    while todo and len(seen) < 12:
        current = todo.pop(0)
        if not isinstance(current, BaseException) or any(current is known for known in seen):
            continue
        seen.append(current)
        todo.extend(
            [
                getattr(current, "original_exception", None),
                current.__cause__,
                current.__context__,
            ]
        )
    return seen


def recognised(exc: BaseException) -> tuple[bool, str, dict[str, Any] | None]:
    """`(is a model-service failure, recognised by, the failure record)` for a stage's failure.

    `exception`: an exception of its chain is `CLASS_TRANSIENT`. `record`: a session's
    failure carrying the session's own record - its `class` decides, whatever the text quotes.
    `text`: a session's failure without one whose text names a
    model-service error. Never raises."""
    try:
        from autonomous_agent.roles.retry import classify  # see CLASS_TRANSIENT

        chain = _chain(exc)
        if any(classify(link) == CLASS_TRANSIENT for link in chain):
            return True, "exception", None
        for link in chain:
            if type(link).__name__ != _SESSION_FAILURE:
                continue
            record = getattr(link, "record", None)
            if isinstance(record, Mapping) and isinstance(record.get("class"), str):
                return record["class"] == CLASS_TRANSIENT, "record", dict(record)
            text = str(link)
            if _NOT_A_SERVICE_FAILURE not in text and _SERVICE_ERROR_NAMED.search(text):
                return True, "text", None
    except Exception:  # noqa: BLE001 - an unreadable failure is not retried
        return False, "", None
    return False, "", None


def service_failure(exc: BaseException) -> bool:
    """True when `exc` is a stage ended by a model-service error (`recognised`). Never raises."""
    return recognised(exc)[0]


def research_block(ledger: RunLedger | None, role: str) -> tuple[str, int, int]:
    """`(block, dispatches, digests)`: the role's dispatch records of this run that hold a digest,
    as the text a second attempt's task gains; `("", 0, 0)` when there is none. Never raises."""
    try:
        records = ledger.get(RESEARCH_KEY) if ledger is not None else None
        kept: list[dict[str, Any]] = []
        digests = 0
        for record in records if isinstance(records, list) else []:
            if not isinstance(record, Mapping) or record.get("role", role) != role:
                continue
            jobs = [
                {key: job[key] for key in RESULT_JOB_FIELDS if key in job}
                for job in record.get("jobs") or []
                if isinstance(job, Mapping)
                and job.get("status") == JOB_DONE
                and job.get("digest") is not None
            ]
            if not jobs:
                continue
            digests += len(jobs)
            kept.append(
                {"dispatch": record.get("dispatch"), "jobs": jobs, "overlap": record.get("overlap")}
            )
        if not kept:
            return "", 0, 0
        body = json.dumps(kept, indent=2, ensure_ascii=False, default=str)
        return f"\n\n{REUSE_HEADING}\n{REUSE_TEXT}\n\n```json\n{body}\n```\n", len(kept), digests
    except Exception:  # noqa: BLE001 - a block that cannot be built is no block
        return "", 0, 0


def task_with_research(task: Any, block: str) -> Any:
    """`task` with `block` after it: a string gains the text, a list of content blocks one text
    block; any other shape, or an empty block, is returned as it is. The input is not mutated."""
    if not block:
        return task
    if isinstance(task, str):
        return task + block
    if isinstance(task, list):
        return [*task, {"text": block}]
    return task


def _remaining_s(ledger: RunLedger | None, wall: Callable[[], float]) -> int | None:
    """Seconds left of the pipeline's time budget, or `None` when the ledger does not say."""
    try:
        if ledger is None:
            return None
        started, budget = ledger.get(STARTED_AT_KEY), ledger.get(EXECUTION_BUDGET_KEY)
        if started is None or budget is None:
            return None
        return int(float(budget) - (wall() - float(started)))
    except Exception:  # noqa: BLE001 - an unreadable budget is an unknown one
        return None


async def run_stage(
    stage: str,
    ledger: RunLedger | None,
    task: Any,
    attempt: Callable[[Any], Awaitable[Any]],
    *,
    reset: Callable[[], None] | None = None,
    wall: Callable[[], float] = time.time,
    kept: Callable[[], Mapping[str, Any]] | None = None,
) -> Any:
    """`await attempt(task)`; for a stage of `RETRIED_STAGES` that raised a model-service error,
    once more with the role's earlier research after the task. `kept` is asked at the
    retry what the second attempt starts from; its fields join `reused`. See the module docstring.
    """
    try:
        return await _run_stage(stage, ledger, task, attempt, reset=reset, wall=wall, kept=kept)
    finally:
        # The stage is over either way; what it kept is handed to no later launch.
        stage_keep.forget(ledger, stage)


async def _run_stage(
    stage: str,
    ledger: RunLedger | None,
    task: Any,
    attempt: Callable[[Any], Awaitable[Any]],
    *,
    reset: Callable[[], None] | None,
    wall: Callable[[], float],
    kept: Callable[[], Mapping[str, Any]] | None,
) -> Any:
    began = wall()
    try:
        return await attempt(task)
    except Exception as exc:
        is_service, by, record = recognised(exc)
        if stage not in RETRIED_STAGES or not is_service:
            raise
        first_s = round(wall() - began, 1)
        remaining = _remaining_s(ledger, wall)
        block, dispatches, digests = research_block(ledger, stage)
        again = task_with_research(task, block)
        reused_chars = len(block) if again is not task else 0
        event: dict[str, Any] = {
            "node": stage,
            "phase": PHASE_STAGE_RETRY,
            "taken": True,
            "attempt": STAGE_ATTEMPTS,
            "of": STAGE_ATTEMPTS,
            "classification": CLASS_TRANSIENT,
            "reason": truncate(f"{type(exc).__name__}: {exc}"),
            # What the failure was recognised by, and a session's own record of it.
            "recognised_by": by,
            **({"failure": record} if record is not None else {}),
            "first_attempt_s": first_s,
            "remaining_s": remaining,
            "reused": {
                "requirements": True,
                "research_dispatches": dispatches if reused_chars else 0,
                "research_digests": digests if reused_chars else 0,
                "research_chars": reused_chars,
            },
        }
        if kept is not None and (remaining is None or remaining > 0):
            with contextlib.suppress(Exception):  # an unreadable record is nothing kept
                event["reused"].update(dict(kept()))
        if remaining is not None and remaining <= 0:
            event["taken"] = False
            event["why"] = "the pipeline's time budget is spent"
            log_audit_event(ledger, event)
            raise
        log_audit_event(ledger, event)
    second = wall()
    try:
        if reset is not None:
            reset()
        result = await attempt(again)
    except Exception as exc:
        log_audit_event(
            ledger,
            {
                "node": stage,
                "phase": PHASE_STAGE_RETRY_RESULT,
                "ok": False,
                "elapsed_s": round(wall() - second, 1),
                "error": truncate(f"{type(exc).__name__}: {exc}"),
            },
        )
        raise
    log_audit_event(
        ledger,
        {
            "node": stage,
            "phase": PHASE_STAGE_RETRY_RESULT,
            "ok": True,
            "elapsed_s": round(wall() - second, 1),
        },
    )
    return result


class RetriedRole(MultiAgentBase):
    """A role's bare in-process Agent behind `run_stage` - the requirements stage, and the
    design stage when segment authoring is off. A wrapper at `add_node` under the role's own id,
    as `SegmentedAuthor` and `ContainedRole` are: the Agent is invoked with the node's task as the
    graph would have invoked it and its `AgentResult` is handed on (`as_multiagent_result`), so the
    gate after it parses the same result. The second attempt starts a fresh conversation."""

    def __init__(self, role: Any, name: str, ledger: RunLedger | None) -> None:
        super().__init__()
        self.role = role
        self.name = name
        self.ledger = ledger

    async def invoke_async(
        self, task: Any, invocation_state: dict[str, Any] | None = None, **kwargs: Any
    ) -> MultiAgentResult:
        async def attempt(handed: Any) -> Any:
            return await self.role.invoke_async(handed, invocation_state=invocation_state)

        def fresh() -> None:
            self.role.messages = []

        result = await run_stage(self.name, self.ledger, task, attempt, reset=fresh)
        return as_multiagent_result(result, self.name)


def retried_role(role: Any, name: str, ledger: RunLedger | None) -> Any:
    """`graph.py`'s constructor at the `add_node` line of a bare role: the role's Agent behind the
    retry; anything else (a deterministic stand-in, a node already) is returned as it is."""
    if name in RETRIED_STAGES and isinstance(role, Agent):
        return RetriedRole(role, name, ledger)
    return role
