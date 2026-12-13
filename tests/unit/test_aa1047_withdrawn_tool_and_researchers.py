"""Parallel researchers know a withdrawn or failing tool.

A role dispatches several researchers at once. What the run has recorded about a listed tool is
readable per tool, a researcher's prompt names a tool that is withdrawn or has already failed -
read when its job starts - and a failure recorded by one session counts toward the limit of
every other session's own call.
"""

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent.grounding.research import ResearchDigest
from autonomous_agent.grounding.research_dispatch import (
    dispatch,
    research_prompt,
    with_tool_state,
)
from autonomous_agent.guardrails import tool_breaker
from autonomous_agent.guardrails.tool_breaker import (
    ToolBreaker,
    ToolBreakerRecord,
    recorded,
    recorded_lines,
    signature_of,
)

pytestmark = pytest.mark.unit

TOOL = "blast_radius_of"
ERROR = "AccessDenied: request 4821 of session 9f3c2a1b7d4e was refused\nsecond line"
FIRST_LINE = "AccessDenied: request 4821 of session 9f3c2a1b7d4e was refused"
SIGNATURE = signature_of(ERROR)
LIMIT = 2
WITHDRAWN_LINE = f"{TOOL} is withdrawn for this run: do not call it"
FAILED_LINE = (
    f"{TOOL} failed 1 time(s) in this run with: {SIGNATURE}; call it at most once, and not at "
    "all if a sibling's failure of it is already recorded"
)
PREAMBLE = "Spaces of this run: orders@main, billing-service@main"
QUERIES = [f"What calls component {n} of orders?" for n in range(1, 6)]


def _session(tmp_path: Path, name: str, *, shared: bool = True) -> dict[str, Any]:
    """A session's ledger: a run directory of its own and the run's shared directory."""
    run_dir = tmp_path / "agents" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    ledger: dict[str, Any] = {"run_id": "r1", "run_dir": str(run_dir)}
    if shared:
        root = tmp_path / "shared"
        root.mkdir(exist_ok=True)
        ledger["shared"] = str(root)
    return ledger


def _fail(ledger: dict[str, Any], times: int = 1, tool: str = TOOL) -> None:
    record = ToolBreakerRecord(ledger)  # type: ignore[arg-type]
    for _ in range(times):
        record.fail(tool, SIGNATURE, FIRST_LINE, LIMIT)


def _before() -> Any:
    return SimpleNamespace(
        tool_use={"name": TOOL, "toolUseId": "t1", "input": {}}, cancel_tool=None
    )


def _after() -> Any:
    return SimpleNamespace(
        tool_use={"name": TOOL, "toolUseId": "t1", "input": {}},
        result={"toolUseId": "t1", "status": "error", "content": [{"text": ERROR}]},
        cancel_message=None,
    )


class Researcher:
    """A researcher stand-in: keeps the prompt it was sent, then runs what it was scripted to."""

    def __init__(self, job: int, script: Any = None) -> None:
        self.job = job
        self.script = script
        self.seen_prompt: Any = None

    async def invoke_async(self, prompt: Any = None, **kwargs: Any) -> Any:
        self.seen_prompt = prompt
        await asyncio.sleep(0)
        if self.script is not None:
            self.script(self.job)
        return SimpleNamespace(structured_output=ResearchDigest(query=f"q{self.job}", notes="read"))


class Lab:
    def __init__(self, script: Any = None) -> None:
        self.script = script
        self.researchers: dict[int, Researcher] = {}

    def __call__(self, job: int, attempt: int) -> Researcher:
        self.researchers[job] = Researcher(job, self.script)
        return self.researchers[job]

    def prompts(self) -> dict[int, str]:
        return {job: r.seen_prompt for job, r in sorted(self.researchers.items())}


def _dispatch(lab: Lab, ledger: Any, *, cap: int = 5, preamble: str = PREAMBLE) -> None:
    record = asyncio.run(
        dispatch(
            QUERIES,
            lab,
            semaphore=asyncio.Semaphore(cap),
            retries=0,
            timeout=5,
            ledger=ledger,
            dispatch_number=1,
            cap=cap,
            preamble=preamble,
        )
    )
    assert [job.status for job in record.jobs] == ["done"] * len(QUERIES)


# --- what is recorded so far -----------------------------------------------------------------


def test_nothing_recorded_reads_as_zero_failures_per_listed_tool(tmp_path: Path) -> None:
    ledger = _session(tmp_path, "architect")
    assert recorded(ledger, tools=[TOOL]) == {  # type: ignore[arg-type]
        TOOL: {"failures": 0, "withdrawn": False, "error": ""}
    }
    assert recorded_lines(ledger, tools=[TOOL]) == []  # type: ignore[arg-type]


def test_recorded_reads_the_merged_record_of_another_session(tmp_path: Path) -> None:
    _fail(_session(tmp_path, "architect"))
    sibling = _session(tmp_path, "research-1")
    assert recorded(sibling, tools=[TOOL]) == {  # type: ignore[arg-type]
        TOOL: {"failures": 1, "withdrawn": False, "error": SIGNATURE}
    }
    _fail(_session(tmp_path, "research-2"))
    state = recorded(sibling, tools=[TOOL])[TOOL]  # type: ignore[arg-type]
    assert (state["failures"], state["withdrawn"]) == (2, True)
    assert state["error"] == FIRST_LINE


def test_recorded_counts_the_most_failed_signature_and_only_listed_tools(tmp_path: Path) -> None:
    ledger = _session(tmp_path, "architect")
    record = ToolBreakerRecord(ledger)  # type: ignore[arg-type]
    record.fail(TOOL, "timeout", "timeout", 9)
    for _ in range(3):
        record.fail(TOOL, SIGNATURE, FIRST_LINE, 9)
    record.fail("unlisted_tool", SIGNATURE, FIRST_LINE, 9)
    assert recorded(ledger, tools=[TOOL]) == {  # type: ignore[arg-type]
        TOOL: {"failures": 3, "withdrawn": False, "error": SIGNATURE}
    }


def test_recorded_uses_the_configured_tools_by_default(tmp_path: Path) -> None:
    ledger = _session(tmp_path, "architect")
    assert set(recorded(ledger)) == set(tool_breaker.breaker_tools())  # type: ignore[arg-type]


def test_recorded_never_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert recorded(None, tools=[TOOL]) == {TOOL: {"failures": 0, "withdrawn": False, "error": ""}}
    assert recorded_lines(None) == []
    ledger = _session(tmp_path, "architect")
    (Path(ledger["shared"]) / tool_breaker.RECORD_FILE).write_text("{not json", encoding="utf-8")
    assert recorded_lines(ledger, tools=[TOOL]) == []  # type: ignore[arg-type]

    def boom(self: Any) -> Any:
        raise OSError("disk gone")

    monkeypatch.setattr(ToolBreakerRecord, "_read", boom)
    assert recorded(ledger, tools=[TOOL])[TOOL]["failures"] == 0  # type: ignore[arg-type]
    assert recorded_lines(ledger, tools=[TOOL]) == []  # type: ignore[arg-type]
    assert with_tool_state(PREAMBLE, ledger) == PREAMBLE  # type: ignore[arg-type]


def test_the_lines_a_prompt_gains(tmp_path: Path) -> None:
    ledger = _session(tmp_path, "architect")
    _fail(ledger)
    assert recorded_lines(ledger, tools=[TOOL]) == [FAILED_LINE]  # type: ignore[arg-type]
    _fail(ledger)
    assert recorded_lines(ledger, tools=[TOOL]) == [WITHDRAWN_LINE]  # type: ignore[arg-type]


# --- a researcher's prompt --------------------------------------------------------------------


def test_default_prompts_are_unchanged_when_nothing_is_recorded(tmp_path: Path) -> None:
    lab = Lab()
    _dispatch(lab, _session(tmp_path, "architect"))
    assert lab.prompts() == {
        job: research_prompt(job, 5, QUERIES[job - 1], PREAMBLE) for job in range(1, 6)
    }
    bare = Lab()
    _dispatch(bare, None, preamble="")
    assert bare.prompts()[1] == research_prompt(1, 5, QUERIES[0])


def test_every_researcher_reads_one_recorded_failure(tmp_path: Path) -> None:
    ledger = _session(tmp_path, "architect")
    _fail(ledger)
    lab = Lab()
    _dispatch(lab, ledger)
    for job, prompt in lab.prompts().items():
        assert prompt.count(FAILED_LINE) == 1
        assert WITHDRAWN_LINE not in prompt
        # The line stands between the preamble and the question.
        assert prompt.index(PREAMBLE) < prompt.index(FAILED_LINE)
        assert prompt.index(FAILED_LINE) < prompt.index(QUERIES[job - 1])
        assert prompt.endswith(research_prompt(job, 5, QUERIES[job - 1]))


def test_every_researcher_reads_a_withdrawal(tmp_path: Path) -> None:
    ledger = _session(tmp_path, "architect")
    _fail(ledger, times=2)
    lab = Lab()
    _dispatch(lab, ledger, preamble="")
    for job, prompt in lab.prompts().items():
        assert prompt == f"{WITHDRAWN_LINE}\n\n{research_prompt(job, 5, QUERIES[job - 1])}"


def test_the_record_is_read_when_each_job_starts(tmp_path: Path) -> None:
    """One researcher at a time: the failure of the first is in the prompt of the second, the
    withdrawal the second causes is in the prompt of the third."""
    ledger = _session(tmp_path, "architect")

    def script(job: int) -> None:
        if job <= 2:
            _fail(_session(tmp_path, f"research-{job}"))

    lab = Lab(script)
    _dispatch(lab, ledger, cap=1)
    prompts = lab.prompts()
    assert prompts[1] == research_prompt(1, 5, QUERIES[0], PREAMBLE)
    assert FAILED_LINE in prompts[2]
    for job in (3, 4, 5):
        assert WITHDRAWN_LINE in prompts[job]
        assert FAILED_LINE not in prompts[job]


def test_a_dispatch_without_a_shared_directory_reads_its_own_record(tmp_path: Path) -> None:
    ledger = _session(tmp_path, "architect", shared=False)
    _fail(ledger)
    lab = Lab()
    _dispatch(lab, ledger)
    assert FAILED_LINE in lab.prompts()[1]


# --- the count is the run's -------------------------------------------------------------------


def test_five_sessions_after_one_recorded_failure_make_one_more_call(tmp_path: Path) -> None:
    """The dispatching role failed once. Five researchers start together, each on a record
    object and a run directory of its own; each reads the record before its call."""
    dispatching = _session(tmp_path, "architect")
    ToolBreaker("architect", dispatching, limit=LIMIT, tools=[TOOL])._after_tool_call(_after())  # type: ignore[arg-type]

    breakers = []
    for n in range(1, 6):
        ledger = _session(tmp_path, f"research-{n}")
        breakers.append(
            ToolBreaker(
                f"research-{n}",
                ledger,  # type: ignore[arg-type]
                limit=LIMIT,
                record=ToolBreakerRecord(ledger),  # type: ignore[arg-type]
                tools=[TOOL],
            )
        )
    # Started together: every session has read the record once before any of them calls.
    for breaker in breakers:
        assert breaker.record.withdrawn() == {}

    real_calls = 0
    answers = []
    for breaker in breakers:
        before = _before()
        breaker._before_tool_call(before)
        if before.cancel_tool:
            answers.append(before.cancel_tool)
            continue
        real_calls += 1
        breaker._after_tool_call(_after())

    assert real_calls == 1
    assert len(answers) == 4
    assert all("withdrawn for this run" in answer for answer in answers)
    assert recorded(dispatching, tools=[TOOL])[TOOL]["withdrawn"] is True  # type: ignore[arg-type]
    assert recorded(dispatching, tools=[TOOL])[TOOL]["failures"] == LIMIT  # type: ignore[arg-type]
