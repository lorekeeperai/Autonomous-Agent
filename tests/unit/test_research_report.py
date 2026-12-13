"""`status.md` carries `## Research`.

What is pinned: the section sits immediately after `## Blast radius` and before `## Traceability` on every
run; its body is read from `ledger["research"]` — the list of `DispatchRecord.as_dict()` dicts the engine
stores — and carries the dispatch and job counts, the cap / retries / timeout applied, every failed job with
its query and reason verbatim, every job the stop kept from starting, the overlap with the job numbers that
named each shared resource, and the standing sentence that a digest is recorded, never verified. Without the
key it reads **not recorded**; a record that cannot be read is **unreadable** and the report still lands —
`_design_backlog_section`'s three-body shape.

The records are built through the dataclasses so the test breaks if the shape the report reads moves; the
report itself imports only the constants.

The section is grouped by the record's `role` key — a record without one is the Architect's,
`architect_design` — one block per dispatching role in run order (`business` first, then
`architect_design`), each with its own headline, bounds, `**Failed:**`, `**Not started:**`,
`**Found nothing:**` (the `done` jobs whose digest names no component) and `**Overlap:**`, and the
unverified sentence once. The role is set on the dict, not the dataclass, so this file does not
depend on `DispatchRecord.role`.
"""

from __future__ import annotations

from pathlib import Path

from autonomous_agent.grounding.research import (
    JOB_DONE,
    JOB_FAILED,
    JOB_NOT_STARTED,
    NOTES_BUDGET_TOKENS,
    RESEARCH_KEY,
    DispatchRecord,
    JobRecord,
    Overlap,
    ResearchDigest,
    overlap,
)
from autonomous_agent.ledger import RunLedger
from autonomous_agent.nodes.terminal import BLAST_RADIUS_HEADING, RESEARCH_HEADING, build_run_report
from tests.unit.test_terminal_nodes import _ledger, _req_gate

# --- fixtures -----------------------------------------------------------------------------------

COMPONENT = "ts-order-service@master::order.service.OrderServiceImpl.getOrderById#1:3f2a1c"
SERVICE = "ts-cancel-service"
FAILED_QUERY = "What reaches ts-payment-service pay() upstream, and through which edges?"
FAILED_WHY = "TimeoutError: attempt 2 of 2 exceeded 900 s"
NOT_STARTED_QUERY = "Which services import the OrderStatus enum?"
STOP_WHY = "dispatch stopped after job 2 failed"


def _digest(
    query: str,
    *,
    components: list[str] | None = None,
    services: list[str] | None = None,
) -> ResearchDigest:
    return ResearchDigest(
        query=query, components=components or [], services=services or [], notes=""
    )


def _job(
    number: int,
    query: str,
    status: str,
    *,
    why: str | None = None,
    digest: ResearchDigest | None = None,
    attempts: int = 1,
    notes_chars: int = 0,
    notes_tokens_est: int = 0,
    notes_over_budget: bool = False,
) -> JobRecord:
    """A job record; the notes measure is stated, not measured - the dispatcher's
    `notes_measure` is pinned in `test_research_dispatch.py`, and this file reads the ledger's dicts.
    """
    return JobRecord(
        job=number,
        query=query,
        status=status,
        attempts=attempts,
        elapsed_s=1.5,
        why=why,
        digest=digest,
        usage=None,
        model_calls=None,
        tool_calls=None,
        notes_chars=notes_chars,
        notes_tokens_est=notes_tokens_est,
        notes_over_budget=notes_over_budget,
    )


def _record(
    *jobs: JobRecord,
    dispatch: int = 1,
    cap: int = 5,
    retries: int = 1,
    timeout_s: int = 900,
    stopped: bool = False,
    stopped_after: int | None = None,
) -> DispatchRecord:
    digests = [(job.job, job.digest) for job in jobs if job.digest is not None]
    return DispatchRecord(
        dispatch=dispatch,
        cap=cap,
        retries=retries,
        timeout_s=timeout_s,
        jobs=list(jobs),
        overlap=overlap(digests),
        stopped=stopped,
        stopped_after=stopped_after,
        elapsed_s=12.0,
    )


def _section(document: str, heading: str) -> str:
    assert heading in document, document
    return document.split(heading, 1)[1].split("\n## ", 1)[0]


async def _status(led: RunLedger) -> str:
    _req_gate(led, "R-1")
    await build_run_report(led).invoke_async("{}", led)
    return (Path(led["run_dir"]) / "status.md").read_text(encoding="utf-8")


# --- the tests ----------------------------------------------------------------------------------


async def test_status_md_carries_the_research_section_after_blast_radius(tmp_path: Path) -> None:
    """One dispatch, three jobs — done, failed with its query and reason, not started because the stop
    kept it back: the headline counts, the bounds applied, the failed and not-started jobs named with
    their query and reason verbatim, and the unverified sentence — between `## Blast radius` and
    `## Traceability`."""
    led = _ledger(tmp_path)
    led[RESEARCH_KEY] = [
        _record(
            _job(1, "What reaches getOrderById?", JOB_DONE, digest=_digest("q1")),
            _job(2, FAILED_QUERY, JOB_FAILED, why=FAILED_WHY, attempts=2),
            _job(3, NOT_STARTED_QUERY, JOB_NOT_STARTED, why=STOP_WHY, attempts=0),
            stopped=True,
            stopped_after=2,
        ).as_dict()
    ]

    status = await _status(led)

    headings = [line for line in status.splitlines() if line.startswith("## ")]
    assert headings.index(BLAST_RADIUS_HEADING) + 1 == headings.index(RESEARCH_HEADING)
    assert headings.index(RESEARCH_HEADING) + 1 == headings.index("## Traceability")
    section = _section(status, RESEARCH_HEADING)
    assert (
        "**Dispatches:** 1 · **jobs:** 3 · done 1 · failed 1 · not-started 1 · "
        "cap 5 · retries 1 · timeout 900 s" in section
    )
    assert f"**Failed:**\n\n- dispatch 1 job 2 — {FAILED_QUERY} — {FAILED_WHY}" in section
    assert f"**Not started:**\n\n- dispatch 1 job 3 — {NOT_STARTED_QUERY} — {STOP_WHY}" in section
    assert (
        "Nothing here is verified — a digest is the researcher's own report, and the dispatching "
        "role's artifact is where an overlap becomes a story or an ordering." in section
    )
    assert section.rstrip().endswith("becomes a story or an ordering.")


async def test_the_overlap_block_names_shared_resources_with_job_numbers(tmp_path: Path) -> None:
    """A component two jobs both reached and a service two jobs both named are each listed with the
    numbers of the jobs that named them; a dispatch whose jobs shared nothing reads `none`."""
    led = _ledger(tmp_path)
    led[RESEARCH_KEY] = [
        _record(
            _job(
                1, "q1", JOB_DONE, digest=_digest("q1", components=[COMPONENT], services=[SERVICE])
            ),
            _job(2, "q2", JOB_DONE, digest=_digest("q2", services=[SERVICE])),
            _job(3, "q3", JOB_DONE, digest=_digest("q3", components=[COMPONENT])),
        ).as_dict()
    ]

    section = _section(await _status(led), RESEARCH_HEADING)

    assert "**Overlap:**" in section
    assert f"`{COMPONENT}` — jobs 1, 3" in section
    assert f"`{SERVICE}` — jobs 1, 2" in section
    assert "**Failed:** none." in section
    assert "**Not started:**" not in section, "every job ran, so there is nothing to list"

    bare = _ledger(tmp_path / "bare")
    bare[RESEARCH_KEY] = [
        _record(_job(1, "q1", JOB_DONE, digest=_digest("q1", components=[COMPONENT]))).as_dict()
    ]
    bare_section = _section(await _status(bare), RESEARCH_HEADING)
    assert "**Overlap:** none — no resource was named by two jobs." in bare_section
    assert Overlap().as_dict() == {
        "components": {},
        "services": {},
        "files": {},
        "shared_resources": {},
    }, "the empty overlap the record carries is four empty maps, which is what `none` renders"


async def test_without_the_key_the_section_reads_not_recorded_and_a_bad_record_is_unreadable_not_fatal(
    tmp_path: Path,
) -> None:
    """No key: **not recorded**, saying the Architect dispatched nothing or the run predates the feature.
    A value that is not a list of records: **unreadable** naming the exception — and `status.md` is
    still written, because the section is a convenience at the end of a run that passed every gate.
    """
    led = _ledger(tmp_path)

    section = _section(await _status(led), RESEARCH_HEADING)

    assert section.startswith("\n\n**not recorded** — no role dispatched research")
    assert "predates the feature (23/09/2026)" in section

    bad = _ledger(tmp_path / "bad")
    bad[RESEARCH_KEY] = "garbage"

    status = await _status(bad)

    assert (Path(bad["run_dir"]) / "status.md").exists()
    assert "## Traceability" in status and "## Implementation" in status
    section = _section(status, RESEARCH_HEADING)
    assert "**unreadable**" in section
    assert "TypeError" in section
    assert "**Dispatches:**" not in section


# --- one block per dispatching role, and the found-nothing block ----------------------------------

BUSINESS_QUERY_1 = "Which services store a contact, and under which entity?"
BUSINESS_QUERY_2 = "Where is the per-account contacts limit read today?"
UNVERIFIED = (
    "Nothing here is verified — a digest is the researcher's own report, and the dispatching role's "
    "artifact is where an overlap becomes a story or an ordering."
)


def _role_block(section: str, role: str, next_role: str | None = None) -> str:
    """The text of one role's block: from its bold role line to the next role's, or to the end."""
    assert f"**{role}**" in section, section
    block = section.split(f"**{role}**", 1)[1]
    if next_role is not None:
        assert f"**{next_role}**" in block, block
        block = block.split(f"**{next_role}**", 1)[0]
    return block


def _business_record(*jobs: JobRecord, **bounds: int) -> dict:
    """A `business` record as the ledger holds it: the dict plus the `role` key, never the dataclass."""
    record = _record(*jobs, **bounds).as_dict()
    record["role"] = "business"
    return record


def _architect_record_without_a_role(*jobs: JobRecord, **kwargs: object) -> dict:
    """A record that carries no `role` key at all."""
    record = _record(*jobs, **kwargs).as_dict()  # type: ignore[arg-type]
    record.pop("role", None)
    assert "role" not in record
    return record


async def test_the_section_groups_records_by_role_business_first(tmp_path: Path) -> None:
    """One `business` record and one Architect record without a `role` key, stored in the reverse of run
    order: two bold role lines, `**business**` first, each followed by its own headline counts and its own
    bounds, `**Failed:**` and `**Not started:**` under the role whose jobs they were; the unverified sentence
    exactly once, at the end; the section still between `## Blast radius` and `## Traceability`; and no
    role line is a markdown heading, so the pinned heading list of `status.md` is unchanged."""
    led = _ledger(tmp_path)
    architect = _architect_record_without_a_role(
        _job(
            1, "What reaches getOrderById?", JOB_DONE, digest=_digest("q1", components=[COMPONENT])
        ),
        _job(2, FAILED_QUERY, JOB_FAILED, why=FAILED_WHY, attempts=2),
        _job(3, NOT_STARTED_QUERY, JOB_NOT_STARTED, why=STOP_WHY, attempts=0),
        stopped=True,
        stopped_after=2,
    )
    business = _business_record(
        _job(1, BUSINESS_QUERY_1, JOB_DONE, digest=_digest("b1", services=[SERVICE])),
        _job(2, BUSINESS_QUERY_2, JOB_DONE, digest=_digest("b2", services=[SERVICE])),
        cap=3,
        retries=0,
        timeout_s=600,
    )
    led[RESEARCH_KEY] = [architect, business]

    status = await _status(led)

    headings = [line for line in status.splitlines() if line.startswith("## ")]
    assert headings.index(BLAST_RADIUS_HEADING) + 1 == headings.index(RESEARCH_HEADING)
    assert headings.index(RESEARCH_HEADING) + 1 == headings.index("## Traceability")
    section = _section(status, RESEARCH_HEADING)
    assert section.count("**business**") == 1 and section.count("**architect_design**") == 1
    assert section.index("**business**") < section.index(
        "**architect_design**"
    ), "run order, not ledger order: the Business Agent runs first"
    assert not any(
        line.startswith("#") for line in section.splitlines()
    ), "a role line is bold text, never a heading"

    business_block = _role_block(section, "business", "architect_design")
    assert (
        "**Dispatches:** 1 · **jobs:** 2 · done 2 · failed 0 · not-started 0 · "
        "cap 3 · retries 0 · timeout 600 s" in business_block
    ), business_block
    assert "**Failed:** none." in business_block
    assert "**Not started:**" not in business_block
    assert f"`{SERVICE}` — jobs 1, 2" in business_block, "the overlap is the role's own"

    architect_block = _role_block(section, "architect_design")
    assert (
        "**Dispatches:** 1 · **jobs:** 3 · done 1 · failed 1 · not-started 1 · "
        "cap 5 · retries 1 · timeout 900 s" in architect_block
    ), architect_block
    assert f"**Failed:**\n\n- dispatch 1 job 2 — {FAILED_QUERY} — {FAILED_WHY}" in architect_block
    assert (
        f"**Not started:**\n\n- dispatch 1 job 3 — {NOT_STARTED_QUERY} — {STOP_WHY}"
        in architect_block
    )
    assert (
        f"`{SERVICE}`" not in architect_block
    ), "the Business Agent's overlap is not the Architect's"

    assert section.count(UNVERIFIED) == 1, "the unverified sentence once, for the whole section"
    assert section.rstrip().endswith("becomes a story or an ordering.")
    assert section.count("**Dispatches:**") == 2, "one headline per dispatching role"


async def test_a_done_job_that_found_nothing_is_listed_under_its_role(tmp_path: Path) -> None:
    """A `business` record whose job 2 is `done` with a digest naming no component: `**Found nothing:**`
    sits under `**business**` — after `**Failed:**`, before `**Overlap:**` — naming dispatch 1 job 2 and
    its query, and not job 1, which found a component. The Architect's block, whose every `done` job found
    a component, has no such block. A record whose jobs carry no `digest_counts` (an older shape) is read
    from the `digest` dict's `components` list instead; a failed job (no digest) is never "found nothing".
    """
    led = _ledger(tmp_path)
    business = _business_record(
        _job(1, BUSINESS_QUERY_1, JOB_DONE, digest=_digest("b1", components=[COMPONENT])),
        _job(2, BUSINESS_QUERY_2, JOB_DONE, digest=_digest("b2", services=[SERVICE])),
        _job(3, FAILED_QUERY, JOB_FAILED, why=FAILED_WHY, attempts=2),
    )
    assert (
        business["jobs"][1]["digest_counts"]["components"] == 0
    ), "the fixture is a found-nothing job"
    architect = _architect_record_without_a_role(
        _job(
            1, "What reaches getOrderById?", JOB_DONE, digest=_digest("q1", components=[COMPONENT])
        ),
    )
    led[RESEARCH_KEY] = [business, architect]

    section = _section(await _status(led), RESEARCH_HEADING)

    business_block = _role_block(section, "business", "architect_design")
    assert "**Found nothing:**\n\n- dispatch 1 job 2 — " + BUSINESS_QUERY_2 in business_block
    assert (
        f"job 1 — {BUSINESS_QUERY_1}"
        not in business_block.split("**Found nothing:**", 1)[1].split("**Overlap:**", 1)[0]
    ), "job 1 found a component"
    found_nothing = business_block.split("**Found nothing:**", 1)[1].split("**Overlap:**", 1)[0]
    assert (
        FAILED_QUERY not in found_nothing
    ), "a failed job has no digest and is listed under Failed"
    assert business_block.index("**Failed:**") < business_block.index("**Found nothing:**")
    assert business_block.index("**Found nothing:**") < business_block.index("**Overlap:**")
    architect_block = _role_block(section, "architect_design")
    assert "**Found nothing:**" not in architect_block, "every done job found a component"
    assert section.count("**Found nothing:**") == 1

    # The older shape: no `digest_counts` on the job, only the digest dict — the same verdict.
    older = _ledger(tmp_path / "older")
    record = _business_record(
        _job(1, BUSINESS_QUERY_1, JOB_DONE, digest=_digest("b1", components=[COMPONENT])),
        _job(2, BUSINESS_QUERY_2, JOB_DONE, digest=_digest("b2")),
    )
    for job in record["jobs"]:
        job.pop("digest_counts")
    older[RESEARCH_KEY] = [record]
    older_block = _role_block(_section(await _status(older), RESEARCH_HEADING), "business")
    assert "**Found nothing:**\n\n- dispatch 1 job 2 — " + BUSINESS_QUERY_2 in older_block
    assert older_block.count("- dispatch 1 job") == 1


# --- the over-budget block --------------------------------------------------------------------------

#: The sentence a role's block reads when no digest of its jobs exceeded the budget.
OVER_BUDGET_NONE = f"**Over budget:** none — every digest's notes were within the {NOTES_BUDGET_TOKENS:,}-token budget."


def _over_budget_block(block: str) -> str:
    """The text of a role's `**Over budget:**` block, up to its `**Overlap:**`."""
    assert "**Over budget:**" in block, block
    return block.split("**Over budget:**", 1)[1].split("**Overlap:**", 1)[0]


async def test_the_research_section_lists_over_budget_notes(tmp_path: Path) -> None:
    """A `business` record whose job 1 carries `notes_over_budget` (41,000 characters, ~10,250 tokens) and
    whose job 2 is within budget but found nothing: `**Over budget:**` sits under `**business**` after
    `**Found nothing:**` and before `**Overlap:**`, naming dispatch 1 · job 1 with its characters, its
    estimated tokens and the budget, and not job 2. The Architect's block, whose one job was within budget,
    reads the none sentence. One `**Over budget:**` line per role, none of it a heading; the figures are
    the record's own - nothing here re-measures the digest."""
    led = _ledger(tmp_path)
    business = _business_record(
        _job(
            1,
            BUSINESS_QUERY_1,
            JOB_DONE,
            digest=_digest("b1", components=[COMPONENT]),
            notes_chars=41_000,
            notes_tokens_est=10_250,
            notes_over_budget=True,
        ),
        _job(
            2,
            BUSINESS_QUERY_2,
            JOB_DONE,
            digest=_digest("b2", services=[SERVICE]),
            notes_chars=3_000,
            notes_tokens_est=750,
        ),
        _job(3, FAILED_QUERY, JOB_FAILED, why=FAILED_WHY, attempts=2),
    )
    assert business["jobs"][0]["notes_over_budget"] is True, "the fixture is an over-budget job"
    architect = _architect_record_without_a_role(
        _job(
            1,
            "What reaches getOrderById?",
            JOB_DONE,
            digest=_digest("q1", components=[COMPONENT]),
            notes_chars=2_800,
            notes_tokens_est=700,
        ),
    )
    led[RESEARCH_KEY] = [business, architect]

    section = _section(await _status(led), RESEARCH_HEADING)

    business_block = _role_block(section, "business", "architect_design")
    assert (
        "**Over budget:**\n\n- dispatch 1 · job 1 — 41,000 chars (~10,250 tokens; budget "
        f"{NOTES_BUDGET_TOKENS:,})" in business_block
    ), business_block
    listed = _over_budget_block(business_block)
    assert "job 2" not in listed and "job 3" not in listed, "only the flagged job is listed"
    assert listed.count("- dispatch") == 1
    assert business_block.index("**Found nothing:**") < business_block.index("**Over budget:**")
    assert business_block.index("**Over budget:**") < business_block.index("**Overlap:**")
    assert OVER_BUDGET_NONE not in business_block

    architect_block = _role_block(section, "architect_design")
    assert OVER_BUDGET_NONE in architect_block, architect_block
    assert "- dispatch 1 · job" not in architect_block
    assert architect_block.index("**Failed:**") < architect_block.index("**Over budget:**")
    assert architect_block.index("**Over budget:**") < architect_block.index("**Overlap:**")

    assert section.count("**Over budget:**") == 2, "one line per dispatching role"
    assert not any(line.startswith("#") for line in section.splitlines())
    assert section.count(UNVERIFIED) == 1 and section.rstrip().endswith(
        "becomes a story or an ordering."
    )


async def test_a_clean_ledger_and_an_older_record_both_read_no_over_budget(tmp_path: Path) -> None:
    """Every job within budget: the none sentence, verbatim, and no `- dispatch … · job` line under it. A
    record whose jobs carry none of the three fields - an older record's shape - reads
    the same none sentence, even where the digest's own `notes` is long: the report reads the record's
    flag and never re-measures. A field present but `False` is not a flag either."""
    clean = _ledger(tmp_path / "clean")
    clean[RESEARCH_KEY] = [
        _business_record(
            _job(1, BUSINESS_QUERY_1, JOB_DONE, digest=_digest("b1", components=[COMPONENT])),
            _job(2, BUSINESS_QUERY_2, JOB_DONE, digest=_digest("b2", components=[COMPONENT])),
        )
    ]
    block = _role_block(_section(await _status(clean), RESEARCH_HEADING), "business")
    assert OVER_BUDGET_NONE in block
    assert "- dispatch 1 · job" not in block

    older = _ledger(tmp_path / "older")
    long_digest = ResearchDigest(
        query="b1", components=[COMPONENT], services=[], notes="n" * 41_000
    )
    record = _business_record(
        _job(
            1,
            BUSINESS_QUERY_1,
            JOB_DONE,
            digest=long_digest,
            notes_chars=41_000,
            notes_tokens_est=10_250,
            notes_over_budget=True,
        ),
        _job(2, BUSINESS_QUERY_2, JOB_DONE, digest=_digest("b2", components=[COMPONENT])),
    )
    for job in record["jobs"]:
        for key in ("notes_chars", "notes_tokens_est", "notes_over_budget"):
            job.pop(key)
    assert (
        len(record["jobs"][0]["digest"]["notes"]) == 41_000
    ), "the digest is long; the record is mute"
    older[RESEARCH_KEY] = [record]
    older_block = _role_block(_section(await _status(older), RESEARCH_HEADING), "business")
    assert OVER_BUDGET_NONE in older_block, older_block
    assert "- dispatch 1 · job" not in older_block
    assert older_block.count("**Over budget:**") == 1

    unflagged = _ledger(tmp_path / "unflagged")
    record = _business_record(
        _job(
            1,
            BUSINESS_QUERY_1,
            JOB_DONE,
            digest=_digest("b1", components=[COMPONENT]),
            notes_chars=41_000,
            notes_tokens_est=10_250,
            notes_over_budget=False,
        )
    )
    unflagged[RESEARCH_KEY] = [record]
    unflagged_block = _role_block(_section(await _status(unflagged), RESEARCH_HEADING), "business")
    assert OVER_BUDGET_NONE in unflagged_block, "the flag decides, not the figure"
