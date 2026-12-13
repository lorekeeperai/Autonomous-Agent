"""`grounding/research_dispatch.py`: the engine that runs research jobs, and the `dispatch_research` tool.

The engine half of distributed research. Its sibling `test_research_digest.py`
drives the leaf - the contract, the overlap, the records - so nothing here re-asserts what an overlap is or
what a record renders as; what is driven here is the loop: the cap, the fresh researcher per attempt, the
retry, the stop, the timeout, the harvest of a failed attempt's tokens, the four trace events, the ledger
stash and the tool closure around it.

**Every researcher here is a stand-in, so what is tested is the dispatcher and never a model.** `Researcher`
records the prompt and the `invocation_state` it was handed and logs when it entered and left, so "never
more than the cap in flight" is a measurement replayed from the log rather than a reading of the source -
`tests/unit/test_dev_pool_node.py::Child`'s shape, copied rather than imported because the two dispatchers
must be allowed to drift apart without one's test fixture changing the other's meaning.

**The `BaseException` branch is driven with a private subclass and `asyncio.CancelledError`, not with a
`KeyboardInterrupt`**: `Task.__step` special-cases `KeyboardInterrupt` and `SystemExit`, setting them on the task *and*
re-raising out of the event loop, so one raised inside a job task escapes `pytest.raises` and aborts the
whole pytest session. The production code names no specific type - the branch is `BaseException` and not
`Exception` - so a private subclass exercises exactly the pair under test.

The last test drives the notes measure - the
engine reads the accepted digest's `notes` where it lands and carries `notes_chars`, `notes_tokens_est`
and `notes_over_budget` onto the record, the `research/job` event, the stash and the rendered result;
a job without a digest reads 0 / 0 / False; the digest reaches the caller whole.

**Bounds.** No real `Agent`, no provider, no Lorekeeper and no paid run. What a researcher does with a
question is unmeasured here and no test in this file can measure it.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.activity import ACTIVITY_KEY
from autonomous_agent.config import Settings
from autonomous_agent.grounding.research import (
    JOB_DONE,
    JOB_FAILED,
    JOB_NOT_STARTED,
    PHASE_ATTEMPT,
    PHASE_DISPATCH,
    PHASE_DONE,
    PHASE_JOB,
    RESEARCH_KEY,
    RESEARCH_NODE,
    RESEARCH_TOOL,
    JobRecord,
    ResearchDigest,
    render_result,
    research_label,
)
from autonomous_agent.grounding.research_dispatch import (
    NO_DIGEST,
    build_dispatch_research,
    dispatch,
    research_prompt,
    stopped_reason,
)
from autonomous_agent.ledger import RunLedger, new_run

pytestmark = pytest.mark.unit

ORDER = "ts-order-service@master::order.service.OrderServiceImpl.getOrderById#1:3f2a1c"
CANCEL = "ts-cancel-service@master::cancel.service.CancelServiceImpl.cancelOrder#1:9b1e00"


# --- the harness --------------------------------------------------------------------------------


class Metrics:
    """Just enough of `EventLoopMetrics` for the usage harvest to read."""

    def __init__(self, usage: dict[str, int] | None) -> None:
        self.accumulated_usage = usage


class Result:
    """Just enough of `AgentResult`: the forced structured output, or `None` when the model gave none."""

    def __init__(self, digest: ResearchDigest | None) -> None:
        self.structured_output = digest


class Researcher:
    """One researcher stand-in. Records everything the engine hands it and when it ran."""

    def __init__(
        self,
        job: int,
        attempt: int,
        *,
        digest: ResearchDigest | None = None,
        raises: BaseException | None = None,
        usage: dict[str, int] | None = None,
        result: Any = None,
        hangs: bool = False,
        steps: int = 3,
        log: list[tuple[str, int]] | None = None,
    ) -> None:
        self.job = job
        self.attempt = attempt
        self.name = research_label(job, attempt)
        self.digest = digest
        self.raises = raises
        self.result = result
        self.hangs = hangs
        self.steps = steps
        self.event_loop_metrics = Metrics(usage)
        self.log = log if log is not None else []
        self.calls = 0
        self.seen_prompt: Any = None
        self.seen_state: Any = None
        self.cancelled = False

    async def invoke_async(
        self, prompt: Any = None, *, invocation_state: dict[str, Any] | None = None, **kwargs: Any
    ) -> Any:
        self.calls += 1
        self.seen_prompt = prompt
        self.seen_state = invocation_state
        # The SDK's own write, reproduced: `Agent._run` does `invocation_state["agent"] = self`, so a
        # shared dict would hand a real tool call a peer's agent. See `test_dev_pool_node.py::Child`.
        if invocation_state is not None:
            invocation_state["agent"] = self
        self.log.append(("enter", self.job))
        try:
            if self.hangs:
                await asyncio.sleep(10)
            for _ in range(self.steps):
                await asyncio.sleep(0)
        except asyncio.CancelledError:
            self.cancelled = True
            self.log.append(("cancelled", self.job))
            raise
        if self.raises is not None:
            self.log.append(("raise", self.job))
            raise self.raises
        self.log.append(("exit", self.job))
        return self.result if self.result is not None else Result(self.digest)


class Lab:
    """A `build_researcher` callable that hands back scripted researchers and remembers them."""

    def __init__(
        self,
        *,
        digests: dict[int, ResearchDigest] | None = None,
        raises: dict[int, BaseException] | None = None,
        fails_first: dict[int, int] | None = None,
        usage: dict[int, dict[str, int]] | None = None,
        results: dict[int, Any] | None = None,
        hangs: set[int] | None = None,
        steps: dict[int, int] | None = None,
    ) -> None:
        self.digests = digests or {}
        self.raises = raises or {}
        #: `job -> k`: the first k researchers built for that job raise, the next behaves as scripted.
        self.fails_first = fails_first or {}
        self.usage = usage or {}
        self.results = results or {}
        self.hangs = hangs or set()
        self.steps = steps or {}
        self.built: list[tuple[int, int]] = []
        self.researchers: dict[tuple[int, int], Researcher] = {}
        self.log: list[tuple[str, int]] = []

    def __call__(self, job: int, attempt: int) -> Researcher:
        self.built.append((job, attempt))
        raises = self.raises.get(job)
        if attempt <= self.fails_first.get(job, 0):
            raises = RuntimeError(f"attempt {attempt} throttled")
        researcher = Researcher(
            job,
            attempt,
            digest=self.digests.get(job, digest_for(job)),
            raises=raises,
            usage=self.usage.get(job),
            result=self.results.get(job),
            hangs=job in self.hangs,
            steps=self.steps.get(job, 3),
            log=self.log,
        )
        self.researchers[(job, attempt)] = researcher
        return researcher

    def peak(self) -> int:
        """The most researchers in flight at once, replayed from the shared log - the cap, measured."""
        running = peak = 0
        for kind, _ in self.log:
            running += 1 if kind == "enter" else -1
            peak = max(peak, running)
        return peak


def digest_for(job: int, *components: str) -> ResearchDigest:
    return ResearchDigest(
        query=f"query {job}",
        components=list(components) or [f"svc-{job}@master::a.b.C{job}#1:00"],
        services=[f"svc-{job}"],
        notes="",
    )


def _settings(tmp_path: Path, **extra: str) -> Settings:
    """Both configuration sources pinned, so the checkout's own `autonomous_agent.toml` decides nothing."""
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_AUTHORITY_MODEL": "a",
            "AA_IMPLEMENTER_MODEL": "i",
            **extra,
        }
    )


def _ledger(tmp_path: Path, **extra: str) -> tuple[Settings, RunLedger]:
    settings = _settings(tmp_path, **extra)
    return settings, new_run(settings, "r1")


def trace_events(ledger: RunLedger) -> list[dict[str, Any]]:
    path = Path(ledger["run_dir"]) / "trace.jsonl"
    if not path.exists():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def research_events(ledger: RunLedger, phase: str | None = None) -> list[dict[str, Any]]:
    return [
        e
        for e in trace_events(ledger)
        if e.get("node") == RESEARCH_NODE and (phase is None or e.get("phase") == phase)
    ]


def queries_of(n: int) -> list[str]:
    return [f"What reaches component {i} upstream?" for i in range(1, n + 1)]


async def run(
    lab: Lab,
    ledger: RunLedger | None,
    queries: list[str],
    *,
    cap: int = 3,
    retries: int = 1,
    timeout: float = 5,
    dispatch_number: int = 1,
    role: str | None = None,
) -> Any:
    """`role=None` leaves the engine's own default in force, so a test can assert the default itself."""
    extra: dict[str, Any] = {} if role is None else {"role": role}
    return await dispatch(
        queries,
        lab,
        semaphore=asyncio.Semaphore(cap),
        retries=retries,
        timeout=timeout,
        ledger=ledger,
        dispatch_number=dispatch_number,
        cap=cap,
        **extra,
    )


# --- the tests -----------------------------------------------------------------------------------


async def test_never_more_than_the_cap_are_in_flight_and_every_job_gets_an_outcome(
    tmp_path: Path,
) -> None:
    """Seven jobs under a cap of three: the peak is exactly three, and seven jobs give seven outcomes."""
    _, ledger = _ledger(tmp_path)
    lab = Lab()
    queries = queries_of(7)

    record = await run(lab, ledger, queries, cap=3)

    assert lab.peak() == 3, lab.log
    assert [job.job for job in record.jobs] == [1, 2, 3, 4, 5, 6, 7]
    assert all(isinstance(job, JobRecord) for job in record.jobs)
    assert [job.status for job in record.jobs] == [JOB_DONE] * 7
    assert [job.attempts for job in record.jobs] == [1] * 7
    assert [job.query for job in record.jobs] == queries
    assert all(job.digest is not None and job.why is None for job in record.jobs)
    assert record.stopped is False and record.stopped_after is None
    assert record.cap == 3 and record.retries == 1 and record.dispatch == 1
    # One researcher per job, each handed the fixed frame around its own question and a dict of its own.
    assert lab.built == [(j, 1) for j in range(1, 8)]
    for j in range(1, 8):
        researcher = lab.researchers[(j, 1)]
        assert researcher.seen_prompt == research_prompt(j, 7, queries[j - 1])
        assert (
            f"Research question {j} of 7 from the Solutions-Architect:\n\n{queries[j - 1]}\n\n"
            "Answer with a ResearchDigest."
        ) == researcher.seen_prompt
        assert isinstance(researcher.seen_state, dict)
    states = [id(lab.researchers[(j, 1)].seen_state) for j in range(1, 8)]
    assert len(set(states)) == 7, "every attempt gets its own invocation_state"
    # Exactly one `research/job` event per job, in some order, and no other terminal event for a job.
    job_events = research_events(ledger, PHASE_JOB)
    assert sorted(e["job"] for e in job_events) == [1, 2, 3, 4, 5, 6, 7]
    assert all(e["status"] == JOB_DONE for e in job_events)


async def test_a_job_that_fails_once_is_retried_as_a_fresh_researcher_and_recorded_done(
    tmp_path: Path,
) -> None:
    """A retry is a *fresh* researcher under the next attempt's label; the failed attempt is traced."""
    _, ledger = _ledger(tmp_path)
    lab = Lab(fails_first={2: 1})

    record = await run(lab, ledger, queries_of(3), retries=1)

    second = record.jobs[1]
    assert second.status == JOB_DONE
    assert second.attempts == 2
    assert second.why is None and second.digest is not None
    assert [pair for pair in lab.built if pair[0] == 2] == [(2, 1), (2, 2)]
    first_try, second_try = lab.researchers[(2, 1)], lab.researchers[(2, 2)]
    assert first_try is not second_try
    assert first_try.name == "architect_design[research-2.1]"
    assert second_try.name == "architect_design[research-2.2]"
    assert first_try.calls == 1 and second_try.calls == 1
    attempts = research_events(ledger, PHASE_ATTEMPT)
    assert len(attempts) == 1, attempts
    (attempt,) = attempts
    assert attempt["job"] == 2 and attempt["of"] == 3
    assert attempt["attempt"] == 1 and attempt["of_attempts"] == 2
    assert "RuntimeError" in attempt["error"] and "attempt 1 throttled" in attempt["error"]
    assert attempt["dispatch"] == 1
    assert isinstance(attempt["elapsed_s"], int | float)
    # A retry that succeeded stops nothing.
    assert record.stopped is False
    assert [job.status for job in record.jobs] == [JOB_DONE] * 3


async def test_a_job_that_fails_every_attempt_is_failed_with_its_query_and_reason_and_stops_dispatch(
    tmp_path: Path,
) -> None:
    """The user's rule: after the last failure, mark the job failed, record query and reason, stop."""
    _, ledger = _ledger(tmp_path)
    lab = Lab(raises={2: RuntimeError("Lorekeeper stalled on trace_dependencies")})
    queries = queries_of(5)

    record = await run(lab, ledger, queries, cap=1, retries=1)

    first, second, *rest = record.jobs
    assert first.status == JOB_DONE and first.attempts == 1
    assert second.status == JOB_FAILED
    assert second.attempts == 2
    assert second.query == queries[1]
    assert second.why is not None
    assert "Lorekeeper stalled on trace_dependencies" in second.why
    assert "RuntimeError" in second.why
    assert second.digest is None
    for job, number in zip(rest, (3, 4, 5), strict=True):
        assert job.job == number
        assert job.status == JOB_NOT_STARTED
        assert job.why == "dispatch stopped after job 2 failed" == stopped_reason(2)
        assert job.attempts == 0 and job.digest is None and job.usage is None
        assert job.query == queries[number - 1]
    assert record.stopped is True
    assert record.stopped_after == 2
    assert record.counts() == {"done": 1, "failed": 1, "not_started": 3}
    # Nothing was built for the jobs the stop kept from starting.
    assert lab.built == [(1, 1), (2, 1), (2, 2)]
    # Every job still gets its one terminal event; the failed job's carries the reason and the query.
    job_events = {e["job"]: e for e in research_events(ledger, PHASE_JOB)}
    assert sorted(job_events) == [1, 2, 3, 4, 5]
    assert job_events[2]["status"] == JOB_FAILED
    assert job_events[2]["why"] == second.why
    assert job_events[2]["query"] == queries[1]
    assert job_events[3]["status"] == JOB_NOT_STARTED
    assert job_events[3]["why"] == stopped_reason(2)
    assert len(research_events(ledger, PHASE_ATTEMPT)) == 2
    (done,) = research_events(ledger, PHASE_DONE)
    assert done["stopped"] is True
    assert done["stopped_after"] == 2
    assert done["done"] == 1 and done["failed"] == 1 and done["not_started"] == 3


async def test_a_job_past_the_timeout_is_retried_once_then_failed_as_timed_out(
    tmp_path: Path,
) -> None:
    """The wall clock is a failed attempt like any other: retried once, then failed naming the bound."""
    _, ledger = _ledger(tmp_path)
    lab = Lab(hangs={1})

    record = await run(lab, ledger, queries_of(1), timeout=0.01, retries=1)

    (job,) = record.jobs
    assert job.status == JOB_FAILED
    assert job.attempts == 2
    assert job.why is not None and job.why.startswith("timed out after")
    assert "0.01" in job.why
    assert lab.built == [(1, 1), (1, 2)]
    attempts = research_events(ledger, PHASE_ATTEMPT)
    assert [e["attempt"] for e in attempts] == [1, 2]
    assert all(e["error"].startswith("timed out after") for e in attempts)
    assert record.stopped is True and record.stopped_after == 1


async def test_a_result_without_a_digest_is_a_failed_attempt(tmp_path: Path) -> None:
    """A researcher that returned but produced no `ResearchDigest` answered nothing: retried, then failed."""
    _, ledger = _ledger(tmp_path)
    lab = Lab(results={1: Result(None)})

    record = await run(lab, ledger, queries_of(1), retries=1)

    (job,) = record.jobs
    assert job.status == JOB_FAILED
    assert job.attempts == 2
    assert job.why == NO_DIGEST
    assert job.why is not None and "ResearchDigest" in job.why
    assert job.digest is None
    assert lab.built == [(1, 1), (1, 2)]
    assert [e["error"] for e in research_events(ledger, PHASE_ATTEMPT)] == [NO_DIGEST, NO_DIGEST]


async def test_failed_attempts_tokens_are_harvested_and_the_ledger_holds_the_record(
    tmp_path: Path,
) -> None:
    """A failed call is paid for, so its tokens count; the ledger and the four events carry the record."""
    _, ledger = _ledger(tmp_path)
    usage = {"inputTokens": 100, "outputTokens": 10, "totalTokens": 110, "cacheReadInputTokens": 5}
    shared = ORDER
    lab = Lab(
        fails_first={2: 1},
        usage={1: usage, 2: usage, 3: usage},
        digests={1: digest_for(1, shared, CANCEL), 3: digest_for(3, shared)},
    )
    # The activity recorder's counters land under each attempt's label; the engine reads them back.
    ledger[ACTIVITY_KEY] = {
        research_label(2, 1): {"model_calls": 3, "tool_calls": 7},
        research_label(2, 2): {"model_calls": 2, "tool_calls": 4},
    }
    queries = queries_of(3)

    record = await run(lab, ledger, queries)

    retried = record.jobs[1]
    assert retried.status == JOB_DONE and retried.attempts == 2
    assert retried.usage == {
        "inputTokens": 200,
        "outputTokens": 20,
        "totalTokens": 220,
        "cacheReadInputTokens": 10,
    }
    assert retried.model_calls == 5 and retried.tool_calls == 11
    assert record.jobs[0].usage == usage
    assert record.jobs[0].model_calls is None and record.jobs[0].tool_calls is None

    # The ledger holds the record as a list of dicts, the shape `status.md` reads.
    stash = ledger[RESEARCH_KEY]
    assert isinstance(stash, list) and len(stash) == 1
    (stored,) = stash
    assert {"jobs", "overlap", "stopped", "cap"} <= set(stored)
    assert stored["dispatch"] == 1 and stored["cap"] == 3 and stored["retries"] == 1
    assert stored["stopped"] is False
    assert [job["status"] for job in stored["jobs"]] == [JOB_DONE] * 3
    assert stored["jobs"][1]["usage"] == retried.usage
    assert stored["overlap"]["components"] == {shared: [1, 3]}
    assert stored == record.as_dict()
    json.dumps(stored)  # JSON-ready, because the ledger is the graph checkpoint

    # The four events, with the documented keys, and none of them a node exit.
    events = research_events(ledger)
    assert [e["phase"] for e in events if e["phase"] in (PHASE_DISPATCH, PHASE_DONE)] == [
        PHASE_DISPATCH,
        PHASE_DONE,
    ]
    assert all(e["node"] == RESEARCH_NODE for e in events)
    assert not any(e.get("phase") == "exit" for e in trace_events(ledger))
    (opened,) = research_events(ledger, PHASE_DISPATCH)
    assert {"dispatch", "jobs", "cap", "retries", "timeout_s", "queries"} <= set(opened)
    assert opened["dispatch"] == 1 and opened["jobs"] == 3 and opened["cap"] == 3
    assert opened["retries"] == 1 and opened["timeout_s"] == 5
    assert opened["queries"] == queries
    (closed,) = research_events(ledger, PHASE_DONE)
    assert {
        "dispatch",
        "jobs",
        "done",
        "failed",
        "not_started",
        "stopped",
        "overlap",
        "elapsed_s",
    } <= set(closed)
    assert closed["jobs"] == 3 and closed["done"] == 3 and closed["failed"] == 0
    assert closed["not_started"] == 0 and closed["stopped"] is False
    assert closed["overlap"] == {"components": 1, "services": 0, "files": 0, "shared_resources": 0}
    (attempt,) = research_events(ledger, PHASE_ATTEMPT)
    assert {"dispatch", "job", "of", "attempt", "of_attempts", "error", "elapsed_s"} <= set(attempt)
    job_events = sorted(research_events(ledger, PHASE_JOB), key=lambda e: e["job"])
    for event in job_events:
        assert {
            "status",
            "attempts",
            "elapsed_s",
            "query",
            "context_tokens",
            "output_tokens",
            "model_calls",
            "tool_calls",
        } <= set(event)
    assert job_events[1]["context_tokens"] == 210 and job_events[1]["output_tokens"] == 20
    assert job_events[1]["model_calls"] == 5 and job_events[1]["tool_calls"] == 11
    assert job_events[0]["model_calls"] is None
    assert "why" not in job_events[0] or job_events[0]["why"] is None

    # The dispatch event's `queries` is capped at 20 entries; a second dispatch appends to the stash.
    many = await run(lab, ledger, queries_of(25), cap=25, dispatch_number=2)
    assert many.dispatch == 2
    second_open = research_events(ledger, PHASE_DISPATCH)[1]
    assert second_open["jobs"] == 25 and len(second_open["queries"]) == 20
    assert [r["dispatch"] for r in ledger[RESEARCH_KEY]] == [1, 2]


async def test_a_cancellation_shaped_exception_propagates_and_cancels_the_rest(
    tmp_path: Path,
) -> None:
    """`BaseException and not Exception` unwinds the dispatch: the siblings are cancelled, nothing recorded.

    Driven with a private `BaseException` subclass and with `asyncio.CancelledError` rather than a
    `KeyboardInterrupt` - see the module docstring for why the latter would abort the pytest session.
    """

    class Killed(BaseException):
        pass

    _, ledger = _ledger(tmp_path)
    lab = Lab(raises={2: Killed("stop")}, steps={3: 50})

    with pytest.raises(Killed):
        await run(lab, ledger, queries_of(3), cap=3)
    # Let the cancellation reach the long-running sibling.
    for _ in range(3):
        await asyncio.sleep(0)
    assert lab.researchers[(3, 1)].cancelled is True
    # A killed dispatch is not a record: no stash. Its trace is closed all
    # the same - a `done` event that says `cancelled`, and the killed job's event saying why.
    (closing,) = research_events(ledger, PHASE_DONE)
    assert closing["cancelled"] is True
    assert [e["status"] for e in research_events(ledger, PHASE_JOB) if e["job"] == 2] == ["failed"]
    assert RESEARCH_KEY not in ledger

    lab = Lab(raises={2: asyncio.CancelledError()})
    with pytest.raises(asyncio.CancelledError):
        await run(lab, None, queries_of(3), cap=3)


async def test_the_tool_shares_one_semaphore_across_calls_and_refuses_bad_input(
    tmp_path: Path,
) -> None:
    """One semaphore per Architect: two calls in one turn cannot exceed the cap together."""
    settings, ledger = _ledger(
        tmp_path,
        AA_MAX_CONCURRENT_RESEARCHERS="2",
        AA_RESEARCH_RETRIES="1",
        AA_RESEARCH_TIMEOUT="5",
    )
    lab = Lab()

    tool = build_dispatch_research(lab, settings, ledger)

    assert tool.tool_name == RESEARCH_TOOL == "dispatch_research"
    spec = tool.tool_spec
    description = spec["description"]
    assert "independent" in description and "later call" in description
    assert "overlap" in description
    schema = spec["inputSchema"]["json"]
    assert schema["properties"]["queries"]["type"] == "array"
    assert schema["properties"]["queries"]["items"]["type"] == "string"
    assert schema["required"] == ["queries"]

    first, second = await asyncio.gather(
        tool(queries=["q1", "q2", "q3"]), tool(queries=["q4", "q5", "q6"])
    )
    assert lab.peak() == 2, lab.log
    assert len(lab.built) == 6
    for text in (first, second):
        body = json.loads(text)
        assert {"jobs", "overlap", "stopped", "instructions"} <= set(body)
        assert [job["status"] for job in body["jobs"]] == [JOB_DONE] * 3
        assert body["stopped"] is False
    assert sorted(json.loads(t)["dispatch"] for t in (first, second)) == [1, 2]
    assert sorted(r["dispatch"] for r in ledger[RESEARCH_KEY]) == [1, 2]
    assert len(research_events(ledger, PHASE_DISPATCH)) == 2

    # Bad input is refused as text, and dispatches nothing: no researcher, no event, no record.
    for bad in ([], ["", " "], ["ok", ""]):
        text = await tool(queries=bad)
        assert text.startswith("error:"), text
    assert len(lab.built) == 6
    assert len(research_events(ledger, PHASE_DISPATCH)) == 2
    assert len(ledger[RESEARCH_KEY]) == 2

    # A good call after a refusal takes the next dispatch number, not one the refusals used up.
    text = await tool(queries=["q7"])
    assert json.loads(text)["dispatch"] == 3


# --- the dispatching role ---------------------------------------------------------------------------


async def test_every_research_event_and_the_record_carry_the_dispatching_role(
    tmp_path: Path,
) -> None:
    """`role="business"` reaches every `research` event, the record, the ledger stash and the labels the
    activity counts are read under; without the argument everything reads `architect_design`, so the
    Architect's dispatch is unchanged by the parameter."""
    _, ledger = _ledger(tmp_path)
    ledger["activity_by_role"] = {"business[research-1.1]": {"model_calls": 3, "tool_calls": 2}}
    record = await run(Lab(), ledger, queries_of(2), retries=0, role="business")
    assert record.role == "business"
    events = research_events(ledger)
    assert events and all(event.get("role") == "business" for event in events), events
    assert {event["phase"] for event in events} == {PHASE_DISPATCH, PHASE_JOB, PHASE_DONE}
    assert ledger[RESEARCH_KEY][-1]["role"] == "business"
    assert (
        record.jobs[0].model_calls == 3 and record.jobs[0].tool_calls == 2
    ), "the activity counts are read under the dispatching role's labels"

    _, plain = _ledger(tmp_path / "default")
    default = await run(Lab(), plain, queries_of(1), retries=0)
    assert default.role == "architect_design"
    assert all(event.get("role") == "architect_design" for event in research_events(plain))
    assert plain[RESEARCH_KEY][-1]["role"] == "architect_design"


async def test_the_tool_passes_its_role_through(tmp_path: Path) -> None:
    """`build_dispatch_research(..., role="business")` dispatches under that role; the default tool under
    the Architect's."""
    settings, ledger = _ledger(tmp_path)
    business = build_dispatch_research(Lab(), settings, ledger, role="business")
    await business(queries=["q1"])
    opened = research_events(ledger, PHASE_DISPATCH)
    assert opened[-1]["role"] == "business" and ledger[RESEARCH_KEY][-1]["role"] == "business"

    architect = build_dispatch_research(Lab(), settings, ledger)
    await architect(queries=["q2"])
    assert research_events(ledger, PHASE_DISPATCH)[-1]["role"] == "architect_design"
    assert ledger[RESEARCH_KEY][-1]["role"] == "architect_design"


async def test_a_job_record_and_its_event_carry_the_notes_measure(tmp_path: Path) -> None:
    """The engine measures the accepted digest's
    notes where it lands - `notes_chars`, `notes_tokens_est` (an estimate, `ceil(chars / 4)`),
    `notes_over_budget` - onto the record, the `research/job` event, the ledger stash and the result the
    dispatching role reads; a job without a digest reads 0 / 0 / False; the digest reaches the caller
    whole. Nothing is refused, truncated or halted: an over-budget digest is a `done` job."""
    settings, ledger = _ledger(tmp_path)
    long_notes = "n" * 41_000
    over = ResearchDigest(query="query 1", components=[ORDER], notes=long_notes)
    within = ResearchDigest(query="query 2", components=[CANCEL], notes="x" * 3_000)
    lab = Lab(digests={1: over, 2: within}, raises={3: RuntimeError("boom")})

    record = await run(lab, ledger, queries_of(4), cap=1, retries=0)

    first, second, third, fourth = record.jobs
    assert first.status == JOB_DONE and first.digest is over
    assert (first.notes_chars, first.notes_tokens_est, first.notes_over_budget) == (
        41_000,
        10_250,
        True,
    )
    assert (second.notes_chars, second.notes_tokens_est, second.notes_over_budget) == (
        3_000,
        750,
        False,
    )
    assert third.status == JOB_FAILED and fourth.status == JOB_NOT_STARTED
    for without in (third, fourth):
        assert (without.notes_chars, without.notes_tokens_est, without.notes_over_budget) == (
            0,
            0,
            False,
        )
    assert first.digest.notes == long_notes  # whole, never truncated

    events = {e["job"]: e for e in research_events(ledger, PHASE_JOB)}
    assert set(events) == {1, 2, 3, 4}
    for event in events.values():
        assert {"notes_chars", "notes_tokens_est", "notes_over_budget"} <= set(event)
    assert events[1]["notes_chars"] == 41_000 and events[1]["notes_tokens_est"] == 10_250
    assert events[1]["notes_over_budget"] is True
    assert events[2]["notes_chars"] == 3_000 and events[2]["notes_tokens_est"] == 750
    assert events[2]["notes_over_budget"] is False
    for job in (3, 4):
        measure = (
            events[job]["notes_chars"],
            events[job]["notes_tokens_est"],
            events[job]["notes_over_budget"],
        )
        assert measure == (0, 0, False)
    # Still no halt and no exit: an over-budget digest is a done job, and the graph is untouched.
    assert events[1]["status"] == JOB_DONE
    assert not any(e.get("phase") == "exit" for e in trace_events(ledger))

    stored = ledger[RESEARCH_KEY][-1]["jobs"]
    assert stored[0]["notes_chars"] == 41_000 and stored[0]["notes_over_budget"] is True
    assert stored[1]["notes_tokens_est"] == 750 and stored[1]["notes_over_budget"] is False
    assert stored[0]["digest"]["notes"] == long_notes

    body = json.loads(render_result(record))
    assert (
        body["jobs"][0]["notes_chars"] == 41_000 and body["jobs"][0]["notes_tokens_est"] == 10_250
    )
    assert body["over_budget"] == [{"job": 1, "notes_chars": 41_000, "notes_tokens_est": 10_250}]
    assert body["jobs"][0]["digest"]["notes"] == long_notes

    # Through the tool: the text the dispatching role reads carries the digest whole and the figures.
    text = await build_dispatch_research(Lab(digests={1: over}), settings, ledger)(queries=["q1"])
    assert isinstance(text, str)
    via_tool = json.loads(text)
    assert via_tool["jobs"][0]["digest"]["notes"] == long_notes
    assert via_tool["over_budget"] == [
        {"job": 1, "notes_chars": 41_000, "notes_tokens_est": 10_250}
    ]
