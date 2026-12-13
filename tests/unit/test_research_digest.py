"""`grounding/research.py`: the digest contract, the overlap, the records and the rendered result.

The pure half of distributed research. The digest a researcher is forced to emit accepts the shape
the contract records and reads `null` as `[]` on every list (the `absent_list_is_empty` argument:
Strands advertises every field with a default as nullable); `overlap` names only what two
*distinct* jobs cite, with the job numbers, keys and numbers sorted, whitespace stripped; the two
records round-trip to JSON-ready dicts the ledger and `status.md` can hold; and `render_result` is
the one text the Architect reads, carrying the instruction it owes for every shared resource and,
when the dispatch stopped, the fact that the `not-started` queries were not answered. The constants
the trace consumers depend on are pinned too (no phase spelled `exit`), and the import purity the
module docstring claims - checked in a fresh interpreter, so it is about transitive imports and not
about what the source file spells.

The label and the guardrail role follow the dispatching family (`research_label(..., family=)`,
`research_role`); a `DispatchRecord` carries `role` and defaults to the Architect; and `gaps` names
the `done` jobs whose digest found nothing, rendered beside `overlap` with the sentence that a gap
is not evidence of absence.

`notes` carries a budget, not a cap: a `notes` of any length validates, `notes_measure` reports
characters, an estimated token count (`ceil(chars / 4)`) and whether the 10,000-token budget was
exceeded, the record and `render_result` carry the figures, and `over_budget` lists the jobs over
it. Measured and reported, never refused.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from autonomous_agent import processes
from autonomous_agent.config import role_family, role_slice
from autonomous_agent.grounding import research as research_module
from autonomous_agent.grounding.research import (
    BUSINESS_RESEARCH_ROLE,
    CHARS_PER_TOKEN,
    JOB_DONE,
    JOB_FAILED,
    JOB_NOT_STARTED,
    NOTES_BUDGET_CHARS,
    NOTES_BUDGET_TOKENS,
    OVERLAP_INSTRUCTION,
    PHASE_ATTEMPT,
    PHASE_DISPATCH,
    PHASE_DONE,
    PHASE_JOB,
    RESEARCH_FAMILY,
    RESEARCH_KEY,
    RESEARCH_NODE,
    RESEARCH_ROLE,
    RESEARCH_ROLES,
    RESEARCH_TOOL,
    Dependent,
    DispatchRecord,
    JobRecord,
    Overlap,
    ResearchDigest,
    gaps,
    instructions,
    notes_measure,
    over_budget,
    overlap,
    render_result,
    research_label,
    research_role,
)

# --- fixtures ------------------------------------------------------------------------------------

ORDER = "ts-order-service@master::order.service.OrderServiceImpl.getOrderById#1:3f2a1c"
CANCEL = "ts-cancel-service@master::cancel.service.CancelServiceImpl.cancelOrder#1:9b1e00"
REBOOK = "ts-rebook-service@master::rebook.service.RebookServiceImpl.rebook#2:77aa10"
ORDER_FILE = "ts-order-service/src/main/java/order/service/OrderServiceImpl.java"
CANCEL_FILE = "ts-cancel-service/src/main/java/cancel/service/CancelServiceImpl.java"


def _dependent(component: str = CANCEL, service: str = "ts-cancel-service") -> Dependent:
    return Dependent(
        component=component,
        service=service,
        file=CANCEL_FILE,
        via="CALLS_REMOTE",
        effect="Reads `orderStatus` from the response to decide whether the ticket is refundable.",
    )


def _digest(
    query: str = "What reaches getOrderById upstream?",
    *,
    components: list[str] | None = None,
    services: list[str] | None = None,
    files: list[str] | None = None,
    dependents: list[Dependent] | None = None,
    shared_resources: list[str] | None = None,
    notes: str = "Two callers, both tolerant of extra fields.",
) -> ResearchDigest:
    return ResearchDigest(
        query=query,
        components=[ORDER] if components is None else components,
        services=["ts-order-service"] if services is None else services,
        files=[ORDER_FILE] if files is None else files,
        dependents=[_dependent()] if dependents is None else dependents,
        shared_resources=["orders table"] if shared_resources is None else shared_resources,
        notes=notes,
    )


def _job(
    job: int,
    status: str,
    *,
    attempts: int = 1,
    why: str | None = None,
    digest: ResearchDigest | None = None,
    usage: dict[str, int] | None = None,
) -> JobRecord:
    return JobRecord(
        job=job,
        query=f"query {job}",
        status=status,
        attempts=attempts,
        elapsed_s=12.5 * job,
        why=why,
        digest=digest,
        usage=usage,
        model_calls=None if usage is None else 3,
        tool_calls=None if usage is None else 7,
    )


def _record(
    *jobs: JobRecord,
    stopped: bool = False,
    stopped_after: int | None = None,
    **extra: str,
) -> DispatchRecord:
    # `extra` carries `role=` only when a test names it, so the default is what most records see.
    return DispatchRecord(
        dispatch=1,
        cap=5,
        retries=1,
        timeout_s=900,
        jobs=list(jobs),
        overlap=overlap([(job.job, job.digest) for job in jobs if job.digest is not None]),
        stopped=stopped,
        stopped_after=stopped_after,
        elapsed_s=61.25,
        **extra,
    )


# --- the tests -----------------------------------------------------------------------------------


def test_a_digest_accepts_the_recorded_shape_and_nulls_read_as_empty() -> None:
    full = _digest()
    assert full.components == [ORDER]
    assert full.dependents[0].via == "CALLS_REMOTE"
    assert full.dependents[0].file == CANCEL_FILE
    # Every id is copied verbatim; the id format is deliberately not validated here (a format refusal
    # would cost a paid call - `docs/gotchas.md`), so an id no regex would accept still lands.
    loose = _digest(components=["not an id at all"])
    assert loose.components == ["not an id at all"]

    # Strands advertises every field with a default as nullable, so `null` must read as `[]` on every
    # list - the schema the model is handed has to be true.
    nulls = ResearchDigest.model_validate(
        {
            "query": "q",
            "components": None,
            "services": None,
            "files": None,
            "dependents": None,
            "shared_resources": None,
            "notes": "",
        }
    )
    assert nulls.components == []
    assert nulls.services == []
    assert nulls.files == []
    assert nulls.dependents == []
    assert nulls.shared_resources == []
    # Omission yields the same reading, so `null` changed the spelling and not the claim.
    omitted = ResearchDigest(query="q", notes="")
    assert omitted.model_dump() == nulls.model_dump()

    # `notes` carries a budget, not a cap: the
    # description the model reads states the budget and that a longer answer is never refused, and
    # names no cap figure. The lengths themselves are driven in
    # `test_notes_of_any_length_validate_and_are_measured`.
    description = str(ResearchDigest.model_json_schema()["properties"]["notes"]["description"])
    assert f"{NOTES_BUDGET_TOKENS:,} tokens" in description
    assert f"{NOTES_BUDGET_CHARS:,} characters" in description
    assert "never refused" in description
    for gone in ("3,500", "3500", "2,000", "2000", "600"):
        assert gone not in description, f"the superseded cap {gone} is still stated"
    # The one-line `effect` is owed: a dependent with nothing said about what breaks is refused.
    with pytest.raises(ValidationError, match="effect"):
        Dependent(component=CANCEL, service="ts-cancel-service", via="CALLS", effect="")


def test_notes_of_any_length_validate_and_are_measured() -> None:
    """A budget, not a bound.

    A model writes to a stated limit and misses high, so a fixed cap would refuse paid work and each
    refusal would be one more researcher call. A digest of any length validates;
    `notes_measure` reports characters, an estimated token count and whether the budget was exceeded; the
    record, its dict and the rendered result carry the figures; nothing is refused or truncated.
    """
    # The budget and the calibration that turns it into characters - an estimate, labelled as one.
    assert NOTES_BUDGET_TOKENS == 10_000
    assert CHARS_PER_TOKEN == 4
    assert NOTES_BUDGET_CHARS == 40_000 == NOTES_BUDGET_TOKENS * CHARS_PER_TOKEN
    # No bound name exists, not even as an alias: every reader uses the budget names.
    assert not hasattr(research_module, "NOTES_MAX_CHARS")

    # A digest of any length validates, whole: two lengths under the budget, the
    # budget itself and one over it.
    for length in (3_501, 4_453, NOTES_BUDGET_CHARS, 41_000):
        assert len(_digest(notes="n" * length).notes) == length
    assert "maxLength" not in ResearchDigest.model_json_schema()["properties"]["notes"]

    # `notes_measure`: characters, ceil(chars / CHARS_PER_TOKEN), chars > NOTES_BUDGET_CHARS.
    assert notes_measure("n" * 41_000) == (41_000, 10_250, True)
    assert notes_measure("n" * 3_000) == (3_000, 750, False)
    assert notes_measure("") == (0, 0, False)
    assert notes_measure("abc") == (3, 1, False)  # ceil, not floor
    at_budget = "n" * NOTES_BUDGET_CHARS
    assert notes_measure(at_budget) == (NOTES_BUDGET_CHARS, NOTES_BUDGET_TOKENS, False)
    assert notes_measure(at_budget + "n") == (NOTES_BUDGET_CHARS + 1, NOTES_BUDGET_TOKENS + 1, True)

    # The record: three fields with defaults, LAST, so keyword and positional constructions that
    # leave them out build the same record, and a record without the figures reads 0 / 0 / False.
    plain = _job(1, JOB_DONE, digest=_digest())
    assert (plain.notes_chars, plain.notes_tokens_est, plain.notes_over_budget) == (0, 0, False)
    assert [f.name for f in dataclasses.fields(JobRecord)][-3:] == [
        "notes_chars",
        "notes_tokens_est",
        "notes_over_budget",
    ]
    long_notes = "n" * 41_000
    measured = dataclasses.replace(
        _job(2, JOB_DONE, digest=_digest(notes=long_notes)),
        notes_chars=41_000,
        notes_tokens_est=10_250,
        notes_over_budget=True,
    )
    as_dict = measured.as_dict()
    assert as_dict["notes_chars"] == 41_000
    assert as_dict["notes_tokens_est"] == 10_250
    assert as_dict["notes_over_budget"] is True
    assert json.loads(json.dumps(as_dict)) == as_dict

    # The result the dispatching role reads: each job's length beside its status, the over-budget jobs
    # listed with their figures, and the digest whole - nothing truncated.
    failed = _job(3, JOB_FAILED, attempts=2, why="attempt 2: timed out after 900 s")
    record = _record(plain, measured, failed)
    body = json.loads(render_result(record))
    assert body["jobs"][0]["notes_chars"] == 0 and body["jobs"][0]["notes_tokens_est"] == 0
    assert body["jobs"][1]["notes_chars"] == 41_000
    assert body["jobs"][1]["notes_tokens_est"] == 10_250
    assert body["jobs"][1]["digest"]["notes"] == long_notes
    assert body["over_budget"] == [{"job": 2, "notes_chars": 41_000, "notes_tokens_est": 10_250}]
    assert over_budget(record) == body["over_budget"]
    # The flag itself stays in the ledger: the list says which jobs, the flag is accounting.
    assert "notes_over_budget" not in body["jobs"][1]
    # Nothing halts, nothing is refused: the instructions are unchanged by an over-budget digest.
    assert body["instructions"] == OVERLAP_INSTRUCTION
    # Empty when none is over budget.
    assert json.loads(render_result(_record(plain, failed)))["over_budget"] == []
    assert over_budget(_record()) == []


def test_overlap_names_only_what_two_jobs_share_with_their_job_numbers() -> None:
    shared_service = "ts-order-service"
    digests = [
        (
            1,
            _digest(
                components=[ORDER, "only-in-1@master::a.b.C#1"],
                services=[shared_service],
                files=["only/in/one.java"],
                dependents=[],
                shared_resources=["orders table"],
            ),
        ),
        (
            2,
            _digest(
                components=["only-in-2@master::d.e.F#1"],
                services=[shared_service],
                files=[CANCEL_FILE],
                dependents=[],
                shared_resources=["orders table", "only-in-2 topic"],
            ),
        ),
        (
            3,
            _digest(
                components=[f"  {ORDER}  "],  # whitespace around a name does not split it
                services=[shared_service],
                files=[CANCEL_FILE],
                dependents=[],
                shared_resources=["only-in-3 config"],
            ),
        ),
    ]
    # Arrival order is not job order: the job numbers still come back sorted.
    result = overlap([digests[2], digests[0], digests[1]])
    assert isinstance(result, Overlap)
    assert result.components == {ORDER: [1, 3]}
    assert result.services == {shared_service: [1, 2, 3]}
    assert result.files == {CANCEL_FILE: [2, 3]}
    assert result.shared_resources == {"orders table": [1, 2]}
    assert result.counts() == {"components": 1, "services": 1, "files": 1, "shared_resources": 1}
    assert result.as_dict() == {
        "components": {ORDER: [1, 3]},
        "services": {shared_service: [1, 2, 3]},
        "files": {CANCEL_FILE: [2, 3]},
        "shared_resources": {"orders table": [1, 2]},
    }
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.components = {}  # type: ignore[misc]

    # A name cited twice by the *same* job is not an overlap - two citations, one job.
    twice = overlap([(4, _digest(components=[ORDER, ORDER], services=["s", " s "], dependents=[]))])
    assert twice.components == {} and twice.services == {}
    # ...and the same job number handed in twice is still one job.
    same_job = _digest(dependents=[])
    assert overlap([(4, same_job), (4, same_job)]).components == {}

    # Keys are sorted, whatever order the digests named them in.
    many = overlap(
        [
            (1, _digest(components=["z@m::z.Z#1", "a@m::a.A#1"], dependents=[])),
            (2, _digest(components=["a@m::a.A#1", "z@m::z.Z#1"], dependents=[])),
        ]
    )
    assert list(many.components) == ["a@m::a.A#1", "z@m::z.Z#1"]

    # A dependent is a resource the job reached too: its component, service and file count as citations,
    # so a dependent job 1 traced that job 3 lists among its components is an overlap of the two.
    via_dependent = overlap(
        [
            (1, _digest(components=[ORDER], dependents=[_dependent()], files=[], services=[])),
            (
                3,
                _digest(
                    components=[CANCEL],
                    services=["ts-cancel-service"],
                    files=[CANCEL_FILE],
                    dependents=[],
                ),
            ),
        ]
    )
    assert via_dependent.components == {CANCEL: [1, 3]}
    assert via_dependent.services == {"ts-cancel-service": [1, 3]}
    assert via_dependent.files == {CANCEL_FILE: [1, 3]}

    # Nothing shared, nothing named; an empty dispatch is an empty overlap.
    assert overlap([]) == Overlap()
    assert overlap([(1, _digest())]) == Overlap()


def test_records_round_trip_to_json_ready_dicts() -> None:
    done = _job(1, JOB_DONE, digest=_digest(), usage={"inputTokens": 1200, "outputTokens": 300})
    failed = _job(
        2,
        JOB_FAILED,
        attempts=2,
        why="attempt 2: timed out after 900 s",
        usage={"inputTokens": 900, "outputTokens": 0},
    )
    not_started = _job(3, JOB_NOT_STARTED, attempts=0, why="dispatch stopped after job 2 failed")
    record = _record(done, failed, not_started, stopped=True, stopped_after=2)

    as_dict = record.as_dict()
    text = json.dumps(as_dict)  # JSON-ready: nothing in it needs a custom encoder
    assert json.loads(text) == as_dict

    assert as_dict["dispatch"] == 1
    assert as_dict["cap"] == 5 and as_dict["retries"] == 1 and as_dict["timeout_s"] == 900
    assert as_dict["stopped"] is True and as_dict["stopped_after"] == 2
    assert as_dict["elapsed_s"] == 61.25
    assert as_dict["overlap"] == record.overlap.as_dict()
    assert as_dict["counts"] == {"done": 1, "failed": 1, "not_started": 1}

    jobs = as_dict["jobs"]
    assert [j["job"] for j in jobs] == [1, 2, 3]
    assert [j["status"] for j in jobs] == [JOB_DONE, JOB_FAILED, JOB_NOT_STARTED]
    assert [j["attempts"] for j in jobs] == [1, 2, 0]
    assert [j["elapsed_s"] for j in jobs] == [12.5, 25.0, 37.5]
    assert [j["why"] for j in jobs] == [
        None,
        "attempt 2: timed out after 900 s",
        "dispatch stopped after job 2 failed",
    ]
    assert [j["query"] for j in jobs] == ["query 1", "query 2", "query 3"]
    # The digest is `model_dump(mode="json")` or `None` - never a pydantic object in the dict.
    assert jobs[0]["digest"] == done.digest.model_dump(mode="json")  # type: ignore[union-attr]
    assert jobs[1]["digest"] is None and jobs[2]["digest"] is None
    # The failed attempt's spend is harvested, so a failed job still carries its usage.
    assert jobs[1]["usage"] == {"inputTokens": 900, "outputTokens": 0}
    assert jobs[2]["usage"] is None and jobs[2]["model_calls"] is None
    assert jobs[0]["model_calls"] == 3 and jobs[0]["tool_calls"] == 7
    # Per-job digest counts ride beside the digest, so a report can size it without re-reading it.
    assert jobs[0]["digest_counts"] == {
        "components": 1,
        "services": 1,
        "files": 1,
        "dependents": 1,
        "shared_resources": 1,
    }
    assert jobs[1]["digest_counts"] is None

    assert record.counts() == {"done": 1, "failed": 1, "not_started": 1}
    assert _record(done).counts() == {"done": 1, "failed": 0, "not_started": 0}
    assert done.as_dict() == jobs[0]


def test_render_result_carries_jobs_overlap_stopped_and_instructions() -> None:
    done = _job(1, JOB_DONE, digest=_digest(), usage={"inputTokens": 1, "outputTokens": 1})
    also_done = _job(
        2,
        JOB_DONE,
        digest=_digest(components=[ORDER], shared_resources=["orders table"], dependents=[]),
    )
    clean = _record(done, also_done)
    text = render_result(clean)
    body = json.loads(text)
    # The keys of the rendered body: the dispatch's six, `gaps` and `over_budget`.
    assert set(body) == {
        "dispatch",
        "jobs",
        "overlap",
        "stopped",
        "stopped_after",
        "instructions",
        "gaps",
        "over_budget",
    }
    assert body["dispatch"] == 1
    assert body["stopped"] is False and body["stopped_after"] is None
    assert body["overlap"] == clean.overlap.as_dict()
    assert body["overlap"]["components"] == {ORDER: [1, 2]}
    assert [j["job"] for j in body["jobs"]] == [1, 2]
    assert body["jobs"][0]["digest"] == done.digest.model_dump(mode="json")  # type: ignore[union-attr]
    assert body["jobs"][0]["status"] == JOB_DONE
    # The Architect reads what it must act on; the accounting fields belong to the ledger.
    for key in ("usage", "model_calls", "tool_calls", "elapsed_s"):
        assert key not in body["jobs"][0]
    # The fixed sentence: an overlap entry is a resource two changes reach; one story repairs it or
    # `depends_on` orders them; `blast_radius.impacts` records it once.
    instructions = body["instructions"]
    assert "overlap" in instructions
    assert "depends_on" in instructions
    assert "blast_radius.impacts" in instructions
    assert "not-started" not in instructions

    failed = _job(2, JOB_FAILED, attempts=2, why="attempt 2: no ResearchDigest returned")
    skipped = _job(3, JOB_NOT_STARTED, attempts=0, why="dispatch stopped after job 2 failed")
    stopped = json.loads(
        render_result(_record(done, failed, skipped, stopped=True, stopped_after=2))
    )
    assert stopped["stopped"] is True and stopped["stopped_after"] == 2
    assert [j["status"] for j in stopped["jobs"]] == [JOB_DONE, JOB_FAILED, JOB_NOT_STARTED]
    assert stopped["jobs"][1]["why"] == "attempt 2: no ResearchDigest returned"
    assert stopped["jobs"][2]["query"] == "query 3"
    assert "not-started" in stopped["instructions"]
    assert "not answered" in stopped["instructions"]
    assert "after job 2 failed" in stopped["instructions"]
    # The base sentence is still there: the stopped clause is appended, not substituted.
    assert "blast_radius.impacts" in stopped["instructions"]

    # The constants the trace consumers and the tool registry read.
    assert RESEARCH_TOOL == "dispatch_research"
    assert RESEARCH_NODE == "research"
    assert RESEARCH_KEY == "research"
    assert RESEARCH_ROLE == "architect_research"
    phases = (PHASE_DISPATCH, PHASE_ATTEMPT, PHASE_JOB, PHASE_DONE)
    assert phases == ("dispatch", "attempt", "job", "done")
    assert (
        "exit" not in phases
    )  # the route check counts `exit` phases; a research event is not a node exit
    assert (JOB_DONE, JOB_FAILED, JOB_NOT_STARTED) == ("done", "failed", "not-started")

    # The label folds to the Architect's family, so every token a researcher spends reaches the
    # Architect's total, and a second attempt records under its own name rather than over the first's.
    assert research_label(2, 1) == "architect_design[research-2.1]"
    assert role_family(research_label(2, 1)) == "architect_design"
    assert role_slice(research_label(2, 1)) == "research-2.1"
    assert research_label(2, 1) != research_label(2, 2)

    # A leaf: importing the module in a fresh interpreter pulls in none of the engine's neighbours.
    probe = (
        "import sys; import autonomous_agent.grounding.research; "
        "print(sorted(m for m in sys.modules if m.startswith('autonomous_agent')))"
    )
    root = Path(__file__).resolve().parents[2]
    loaded = processes.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        cwd=root,
    ).stdout
    modules = json.loads(loaded.replace("'", '"'))
    assert "autonomous_agent.grounding.research" in modules
    for forbidden in (
        "autonomous_agent.roles",
        "autonomous_agent.nodes",
        "autonomous_agent.activity",
        "autonomous_agent.ledger",
        "autonomous_agent.grounding.research_dispatch",
    ):
        assert not any(m == forbidden or m.startswith(forbidden + ".") for m in modules), modules


def test_the_label_and_the_guardrail_role_follow_the_dispatching_family() -> None:
    # The two-argument call: an Architect researcher records under the Architect.
    assert research_label(2, 1) == "architect_design[research-2.1]"
    assert research_label(2, 1) == research_label(2, 1, family=RESEARCH_FAMILY)
    assert RESEARCH_FAMILY == "architect_design"
    # A Business researcher folds to the Business Agent, so its spend reaches that role's total.
    business = research_label(2, 1, family="business")
    assert business == "business[research-2.1]"
    assert role_family(business) == "business"
    assert role_slice(business) == "research-2.1"
    assert business != research_label(2, 2, family="business")

    # The guardrail role follows the family; the two the pipeline dispatches from are enumerated.
    assert RESEARCH_ROLES == {
        "architect_design": "architect_research",
        "business": "business_research",
    }
    assert research_role("architect_design") == "architect_research" == RESEARCH_ROLE
    assert research_role("business") == "business_research" == BUSINESS_RESEARCH_ROLE
    # KeyError-free: a family this file did not enumerate still names a role of the same shape, so a
    # refusal names what kind of role was refused rather than raising inside the factory.
    assert research_role("developer") == "developer_research"


def test_a_record_carries_its_role_and_defaults_to_the_architect() -> None:
    done = _job(1, JOB_DONE, digest=_digest(), usage={"inputTokens": 1, "outputTokens": 1})
    # Without `role` a record is the Architect's: a record that names no role reads as the
    # Architect's.
    architect = _record(done)
    assert architect.role == "architect_design" == RESEARCH_FAMILY
    assert architect.as_dict()["role"] == "architect_design"

    business = _record(done, role="business")
    assert business.role == "business"
    as_dict = business.as_dict()
    assert as_dict["role"] == "business"
    assert json.loads(json.dumps(as_dict)) == as_dict
    # The other keys are untouched: `role` is added beside them, not in place of one.
    assert set(architect.as_dict()) == set(as_dict)
    assert {k: v for k, v in as_dict.items() if k != "role"} == {
        k: v for k, v in architect.as_dict().items() if k != "role"
    }

    # `role` is the LAST field with a default, so the positional construction the earlier tests and
    # the engine use still builds the same record.
    positional = DispatchRecord(1, 5, 1, 900, [done], architect.overlap, False, None, 61.25)
    assert positional == architect
    assert [f.name for f in dataclasses.fields(DispatchRecord)][-1] == "role"
    with pytest.raises(dataclasses.FrozenInstanceError):
        business.role = "architect_design"  # type: ignore[misc]


def test_gaps_name_the_done_jobs_whose_digest_found_nothing() -> None:
    found = _job(1, JOB_DONE, digest=_digest(), usage={"inputTokens": 1, "outputTokens": 1})
    nothing = _job(
        2,
        JOB_DONE,
        digest=_digest(
            components=[],
            services=[],
            files=[],
            dependents=[],
            shared_resources=[],
            notes="Searched ts-contacts-service for a limit; no component matched.",
        ),
    )
    failed = _job(3, JOB_FAILED, attempts=2, why="attempt 2: timed out after 900 s")
    record = _record(found, nothing, failed)

    # A gap is a `done` job whose digest names no component: what Lorekeeper answered with nothing.
    # A failed job is not a gap - it was not answered at all, and the stopped/failed sentence owns it.
    assert gaps(record) == [{"job": 2, "query": "query 2"}]

    body = json.loads(render_result(record))
    assert body["gaps"] == [{"job": 2, "query": "query 2"}]
    assert body["jobs"][1]["status"] == JOB_DONE  # still a done job: a gap is not a failure
    assert body["instructions"] == instructions(record)
    assert "resolve_gap" in body["instructions"]
    assert "not evidence of absence" in body["instructions"]
    # The existing sentences stay: the gap sentence is appended, not substituted.
    assert body["instructions"].startswith(OVERLAP_INSTRUCTION)
    assert "blast_radius.impacts" in body["instructions"]

    # A dependent names a component too (the reading `overlap` uses), so a digest that lists none under
    # `components` but reached a dependent is not a gap; a blank id is not a name.
    via_dependent = _job(4, JOB_DONE, digest=_digest(components=[], dependents=[_dependent()]))
    blank = _job(5, JOB_DONE, digest=_digest(components=["  "], dependents=[]))
    assert gaps(_record(via_dependent, blank)) == [{"job": 5, "query": "query 5"}]

    # With no gap the key is an empty list and the sentence is absent.
    clean = json.loads(render_result(_record(found)))
    assert clean["gaps"] == []
    assert "resolve_gap" not in clean["instructions"]
    assert "not evidence of absence" not in clean["instructions"]
    assert clean["instructions"] == OVERLAP_INSTRUCTION

    # Stopped and gapped at once: overlap, then the stopped sentence, then the gap sentence.
    skipped = _job(6, JOB_NOT_STARTED, attempts=0, why="dispatch stopped after job 3 failed")
    both = instructions(_record(found, nothing, failed, skipped, stopped=True, stopped_after=3))
    assert both.index("not-started") < both.index("resolve_gap")
    assert "after job 3 failed" in both
    assert gaps(_record(skipped)) == []
