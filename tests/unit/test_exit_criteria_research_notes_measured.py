"""End-to-end test of research notes measured, not refused.

One test, six claims: (1) a `ResearchDigest` with 41,000-character notes validates; (2) `notes_measure`
returns `(41000, 10250, True)` and `(3000, 750, False)`; (3) a dispatched job whose digest is over budget
records the three fields on the `JobRecord`, the trace event and `render_result` (`over_budget` names it),
and the digest text reaches the caller whole; (4) `status.md`'s `## Research` renders the `**Over budget:**`
block for that ledger and the none-sentence for a clean one; (5) no `NOTES_MAX_CHARS` exists and both
prompts state the budget and "never refused"; (6) the four documents carry the bracket. The mechanics live in
`test_research_digest.py`, `test_research_dispatch.py`, `test_research_report.py`, `test_research_role.py`
and `test_distributed_research_docs.py`; this file holds the summary claim and reuses their fixtures.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from autonomous_agent.grounding import research as research_module
from autonomous_agent.grounding.research import (
    CHARS_PER_TOKEN,
    JOB_DONE,
    JOB_FAILED,
    NOTES_BUDGET_CHARS,
    NOTES_BUDGET_TOKENS,
    PHASE_JOB,
    RESEARCH_KEY,
    ResearchDigest,
    notes_measure,
    over_budget,
    render_result,
)
from autonomous_agent.nodes.terminal import RESEARCH_HEADING
from autonomous_agent.roles.factory import load_prompt
from tests.unit.test_distributed_research_docs import OPERATOR_DOCS, _blocks, _read
from tests.unit.test_research_dispatch import Lab, queries_of, research_events, run
from tests.unit.test_research_dispatch import _ledger as _dispatch_ledger
from tests.unit.test_research_report import (
    OVER_BUDGET_NONE,
    _business_record,
    _digest,
    _section,
    _status,
)
from tests.unit.test_research_report import _job as _report_job
from tests.unit.test_terminal_nodes import _ledger as _report_ledger

ORDER = "ts-order-service@master::order.service.OrderServiceImpl.getOrderById#1:3f2a1c"
CANCEL = "ts-cancel-service@master::cancel.service.CancelServiceImpl.cancelOrder#1:9b1e00"

#: The superseded cap as prose quotes it (`3,500`) or code spelled it (`3500`), not inside a longer number.
#: The documents outside docs/ that carry no dated note.
UNDATED = ("README.md",)
SUPERSEDED_CAP = re.compile(r"(?<![\d,])(3,500|3500)(?![\d,])")
#: The budget as the bracket quotes it, not inside a longer number.
BUDGET = re.compile(rf"(?<![\d,])({NOTES_BUDGET_TOKENS:,}|{NOTES_BUDGET_TOKENS})(?![\d,])")
BRACKET_DATE = "24/09/2026"


async def test_exit_criteria_research_notes_measured(tmp_path: Path) -> None:
    # --- 1. a 41,000-character digest validates -----------------------------------------------------------
    long_notes = "n" * 41_000
    digest = ResearchDigest(query="q", components=[ORDER], notes=long_notes)
    assert digest.notes == long_notes, "criterion 1: accepted whole - no max_length on notes"
    assert len(digest.notes) > NOTES_BUDGET_CHARS, "criterion 1: over the budget and still accepted"
    assert "max_length" not in json.dumps(
        ResearchDigest.model_json_schema()["properties"]["notes"]
    ), "criterion 1: the schema carries no bound on notes"

    # --- 2. notes_measure -----------------------------------------------------------------------------------
    assert NOTES_BUDGET_TOKENS == 10_000 and CHARS_PER_TOKEN == 4 and NOTES_BUDGET_CHARS == 40_000
    assert notes_measure("n" * 41_000) == (41_000, 10_250, True), "criterion 2: over budget"
    assert notes_measure("n" * 3_000) == (3_000, 750, False), "criterion 2: within budget"

    # --- 3. a dispatched over-budget job: record, event, render_result, the digest whole ---------------------
    _, ledger = _dispatch_ledger(tmp_path / "dispatch")
    within = ResearchDigest(query="query 2", components=[CANCEL], notes="x" * 3_000)
    lab = Lab(digests={1: digest, 2: within}, raises={3: RuntimeError("boom")})
    record = await run(lab, ledger, queries_of(3), cap=1, retries=0)
    first, second, third = record.jobs
    assert first.status == JOB_DONE and first.digest is digest, "criterion 3: done, never refused"
    assert (first.notes_chars, first.notes_tokens_est, first.notes_over_budget) == (
        41_000,
        10_250,
        True,
    ), "criterion 3: the three fields on the JobRecord"
    assert (second.notes_chars, second.notes_tokens_est, second.notes_over_budget) == (
        3_000,
        750,
        False,
    )
    assert third.status == JOB_FAILED and (third.notes_chars, third.notes_over_budget) == (0, False)
    assert first.digest.notes == long_notes, "criterion 3: the digest text reaches the caller whole"
    events = {e["job"]: e for e in research_events(ledger, PHASE_JOB)}
    assert (
        events[1]["notes_chars"],
        events[1]["notes_tokens_est"],
        events[1]["notes_over_budget"],
    ) == (41_000, 10_250, True), "criterion 3: the three fields on the research/job event"
    assert events[2]["notes_over_budget"] is False and events[3]["notes_chars"] == 0
    assert not any(
        e.get("phase") == "exit" for e in research_events(ledger)
    ), "criterion 3: no exit - the graph is untouched"
    body = json.loads(render_result(record))
    assert body["over_budget"] == [
        {"job": 1, "notes_chars": 41_000, "notes_tokens_est": 10_250}
    ], "criterion 3: render_result's over_budget names the job"
    assert body["over_budget"] == over_budget(record)
    assert body["jobs"][0]["digest"]["notes"] == long_notes, "criterion 3: whole in the result too"
    assert (
        body["jobs"][0]["notes_chars"] == 41_000 and body["jobs"][1]["notes_tokens_est"] == 750
    ), "criterion 3: each job's length stated beside its status"
    assert (
        "notes_over_budget" not in body["jobs"][0]
    ), "the flag is the over_budget list, not per job"

    # --- 4. status.md: the block for that ledger, the none sentence for a clean one ------------------------
    stashed = ledger[RESEARCH_KEY][-1]
    assert (
        stashed["jobs"][0]["notes_over_budget"] is True
    ), "criterion 4: the same record the engine stashed"
    led = _report_ledger(tmp_path / "report")
    led[RESEARCH_KEY] = [stashed]
    section = _section(await _status(led), RESEARCH_HEADING)
    assert (
        "**Over budget:**\n\n- dispatch 1 · job 1 — 41,000 chars (~10,250 tokens; budget "
        f"{NOTES_BUDGET_TOKENS:,})" in section
    ), f"criterion 4: the block for that ledger\n{section}"
    assert section.index("**Over budget:**") < section.index("**Overlap:**")
    assert OVER_BUDGET_NONE not in section
    listed = section.split("**Over budget:**", 1)[1].split("**Overlap:**", 1)[0]
    assert "job 2" not in listed and "job 3" not in listed, "criterion 4: only the flagged job"

    clean = _report_ledger(tmp_path / "clean")
    clean[RESEARCH_KEY] = [
        _business_record(
            _report_job(
                1,
                "Where are contacts created?",
                JOB_DONE,
                digest=_digest("q1", components=[ORDER]),
                notes_chars=3_000,
                notes_tokens_est=750,
            )
        )
    ]
    clean_section = _section(await _status(clean), RESEARCH_HEADING)
    assert OVER_BUDGET_NONE in clean_section, "criterion 4: the none sentence for a clean ledger"
    assert "- dispatch 1 · job" not in clean_section
    assert clean_section.count("**Over budget:**") == 1

    # --- 5. no NOTES_MAX_CHARS exists; both prompts state the budget and "never refused" ----------------------
    assert not hasattr(research_module, "NOTES_MAX_CHARS"), "criterion 5: retired, no alias"
    for prompt in ("architect_research", "business_research"):
        text = load_prompt(prompt)
        collapsed = " ".join(text.split())
        assert (
            f"{NOTES_BUDGET_TOKENS:,} tokens" in collapsed
            and f"{NOTES_BUDGET_CHARS:,} characters" in collapsed
            and "never refused" in collapsed
        ), f"criterion 5: {prompt}.md states the budget and never refused"
        assert not SUPERSEDED_CAP.search(
            collapsed
        ), f"criterion 5: {prompt}.md no longer states 3,500"

    # --- 6. the four documents carry the bracket ------------------------------------------------------------
    for name in OPERATOR_DOCS:
        if name == "docs/operator-guide.md":
            continue
        blocks = _blocks(_read(name))
        if name.startswith("docs/") or name in UNDATED:
            # A document that carries no history states the budget in force.
            assert any(
                "`NOTES_BUDGET_TOKENS`" in b and BUDGET.search(b) and "never refused" in b
                for b in blocks
            ), f"criterion 6: {name} states the budget"
            continue
        with_cap = [b for b in blocks if SUPERSEDED_CAP.search(b)]
        assert with_cap, f"criterion 6: {name} keeps the 3,500 sentence - bracketed, never deleted"
        for block in with_cap:
            assert (
                BRACKET_DATE in block
                and "`NOTES_BUDGET_TOKENS`" in block
                and BUDGET.search(block)
                and "never refused" in block
            ), f"criterion 6: {name}: a 3,500 sentence without the 24/09/2026 budget bracket:\n{block}"
        bracketed = " ".join(with_cap)
        assert (
            "smoketest-multi-company-v1-24092026T0528" in bracketed
        ), f"criterion 6: {name} names the run the cap refused 16 digests on"
        assert (
            "3,022" in bracketed
            and "3,446" in bracketed
            and "3,566" in bracketed
            and "4,453" in bracketed
        ), f"criterion 6: {name} carries the accepted and refused ranges"
