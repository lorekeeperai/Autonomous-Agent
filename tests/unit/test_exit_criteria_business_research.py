"""End-to-end test of the Business research dispatch.

One test, six claims: (1) the `notes` budget - 10,000 tokens, measured and reported, never refused - and
the documents' statement of it, (2)
the role-aware label, record and `gaps`, (3) the role on
every event and record, (4) `build_roles` and the two researchers, (5) `status.md` per role, (6) the Business
Agent's section, its rule 1 and the docs. The mechanics live in `test_research_digest.py`,
`test_research_dispatch.py`, `test_research_report.py`, `test_research_role.py` and
`test_distributed_research_docs.py`; this file holds the summary claim and reuses their fixtures.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from autonomous_agent.config import role_family
from autonomous_agent.grounding.lorekeeper import IMPLEMENTER_TOOLS, LOREKEEPER_READ_TOOLS
from autonomous_agent.grounding.research import (
    BUSINESS_RESEARCH_ROLE,
    JOB_DONE,
    NOTES_BUDGET_CHARS,
    NOTES_BUDGET_TOKENS,
    PHASE_ATTEMPT,
    PHASE_DISPATCH,
    PHASE_DONE,
    PHASE_JOB,
    RESEARCH_KEY,
    RESEARCH_TOOL,
    DispatchRecord,
    ResearchDigest,
    gaps,
    overlap,
    render_result,
    research_label,
    research_role,
)
from autonomous_agent.guardrails.hooks import GuardrailViolation
from autonomous_agent.nodes.terminal import RESEARCH_HEADING
from autonomous_agent.roles import factory
from autonomous_agent.roles.factory import load_prompt, research_factory
from autonomous_agent.shared_workspace import SHARED_TOOLS
from tests.unit.test_distributed_research_docs import _blocks
from tests.unit.test_research_digest import _job as _digest_job
from tests.unit.test_research_dispatch import Lab, research_events, run
from tests.unit.test_research_dispatch import _ledger as _dispatch_ledger
from tests.unit.test_research_report import (
    _architect_record_without_a_role,
    _business_record,
    _digest,
    _section,
    _status,
)
from tests.unit.test_research_report import _job as _report_job
from tests.unit.test_research_role import BUSINESS_HEADING, _build, _eight, _five, _guardrail_of
from tests.unit.test_terminal_nodes import _ledger as _report_ledger

ROOT = Path(__file__).resolve().parents[2]
OPERATOR_DOCS = ("README.md", "docs/architecture.md", "docs/gotchas.md")


def _notes(length: int) -> ResearchDigest:
    return ResearchDigest(query="q", notes="n" * length)


async def test_exit_criteria_business_research(tmp_path: Path) -> None:
    # --- 1. the cap ------------------------------------------------------------------------------------
    # The notes have a budget, not a cap: no `max_length`, so a 3,501-character digest validates and is
    # measured. The documents state the budget in one block - the constant's name, the budget figure
    # and "never refused".
    assert (
        NOTES_BUDGET_TOKENS == 10_000 and NOTES_BUDGET_CHARS == 40_000
    ), "criterion 1: the cap is a 10,000-token budget (AA-189; 3,500 under AA-177 before it)"
    assert len(_notes(3499).notes) == 3499, "criterion 1: 3,499 characters validate"
    assert len(_notes(3501).notes) == 3501, "criterion 1: 3,501 characters validate too - measured"
    for prompt in ("architect_research", "business_research"):
        text = load_prompt(prompt)
        assert (
            "10,000 tokens" in text
            and "never refused" in text
            and "3,500" not in text
            and "3500" not in text
            and "2,000" not in text
            and "2000" not in text
            and "600" not in text
        ), f"criterion 1: {prompt}.md states the budget and no superseded cap"
    for name in OPERATOR_DOCS:
        blocks = _blocks((ROOT / name).read_text(encoding="utf-8"))
        # Every document states the budget in force.
        assert any(
            "`NOTES_BUDGET_TOKENS`" in b
            and f"{NOTES_BUDGET_TOKENS:,}" in b
            and "never refused" in b
            for b in blocks
        ), f"criterion 1: {name} states the budget"

    # --- 2. the role-aware label, record and gaps -------------------------------------------------------
    assert research_label(2, 1, family="business") == "business[research-2.1]", "criterion 2: label"
    assert role_family(research_label(2, 1, family="business")) == "business"
    assert research_role("business") == BUSINESS_RESEARCH_ROLE == "business_research"
    found_nothing = _digest_job(2, JOB_DONE, digest=ResearchDigest(query="q2", notes=""))
    found = _digest_job(
        1, JOB_DONE, digest=ResearchDigest(query="q1", components=["a@m::x.Y#1"], notes="")
    )
    record = DispatchRecord(
        dispatch=1,
        cap=5,
        retries=1,
        timeout_s=900,
        jobs=[found, found_nothing],
        overlap=overlap([(1, found.digest), (2, found_nothing.digest)]),  # type: ignore[list-item]
        stopped=False,
        stopped_after=None,
        elapsed_s=1.0,
    )
    assert record.role == "architect_design", "criterion 2: a record defaults to the Architect"
    assert record.as_dict()["role"] == "architect_design"
    assert DispatchRecord(**{**record.__dict__, "role": "business"}).as_dict()["role"] == "business"
    assert gaps(record) == [
        {"job": 2, "query": "query 2"}
    ], "criterion 2: the gap is the empty digest"
    rendered = json.loads(render_result(record))
    assert rendered["gaps"] == [{"job": 2, "query": "query 2"}], "criterion 2: render carries gaps"
    assert (
        "resolve_gap" in rendered["instructions"]
    ), "criterion 2: the instructions name resolve_gap"

    # --- 3. the role on every event and the ledger record --------------------------------------------------
    _, ledger = _dispatch_ledger(tmp_path / "dispatch")
    dispatched = await run(
        Lab(fails_first={1: 1}), ledger, ["q1", "q2"], retries=1, role="business"
    )
    assert dispatched.role == "business"
    events = research_events(ledger)
    assert {e["phase"] for e in events} == {
        PHASE_DISPATCH,
        PHASE_ATTEMPT,
        PHASE_JOB,
        PHASE_DONE,
    }, "criterion 3: all four phases were written"
    assert all(
        e.get("role") == "business" for e in events
    ), "criterion 3: every event names the role"
    assert ledger[RESEARCH_KEY][-1]["role"] == "business", "criterion 3: the ledger record names it"

    # --- 4. build_roles and the two researchers ------------------------------------------------------------
    on = _build(tmp_path / "on", switch="1", implement_code=True)
    business = on.roles.business
    assert (
        RESEARCH_TOOL in business.tool_registry.registry
    ), "criterion 4: the Business Agent holds it"
    guard = _guardrail_of(business)
    guard.check_tool_name(RESEARCH_TOOL)
    assert RESEARCH_TOOL in guard.read_only_tools, "criterion 4: path-exempt for an authority role"
    assert on.roles.integration is not None
    for other in (on.roles.developer, on.roles.integration):
        assert (
            RESEARCH_TOOL not in other.tool_registry.registry
        ), "criterion 4: the two never research"
        with pytest.raises(GuardrailViolation, match="not permitted"):
            _guardrail_of(other).check_tool_name(RESEARCH_TOOL)
    researcher = research_factory(
        on.settings,
        family="business",
        prompt="business_research",
        lorekeeper_tools=_five(),
        ledger=on.ledger,
    )(1, 1)
    assert set(researcher.tool_registry.registry) == set(
        IMPLEMENTER_TOOLS
    ), "criterion 4: a Business researcher holds exactly the five discovery tools"
    assert researcher._default_structured_output_model is ResearchDigest
    assert (
        role_family(researcher.name) == "business" and researcher.name == "business[research-1.1]"
    )
    assert _guardrail_of(researcher).role == BUSINESS_RESEARCH_ROLE
    with pytest.raises(GuardrailViolation, match="not permitted"):
        _guardrail_of(researcher).check_tool_name("trace_dependencies")
    architects = research_factory(
        on.settings,
        family="architect_design",
        prompt="architect_research",
        lorekeeper_tools=_eight(),
        ledger=on.ledger,
    )(1, 1)
    assert set(architects.tool_registry.registry) == set(
        LOREKEEPER_READ_TOOLS
    ), "criterion 4: the Architect's researcher still holds the eight"
    off = _build(tmp_path / "off", switch="0", implement_code=True)
    assert off.roles.business.system_prompt == factory._authoring_prompt("business")
    # Both off-shapes also hold the three shared tools, which every authoring role holds whichever way
    # this switch is set (`tests/unit/test_roles.py`).
    assert set(off.roles.business.tool_registry.registry) == (
        set(IMPLEMENTER_TOOLS) | {"resolve_gap"} | set(SHARED_TOOLS)
    )
    assert off.roles.architect_design.system_prompt == factory._authoring_prompt(
        "architect_design", toolchain=factory.MAVEN
    )
    assert set(off.roles.architect_design.tool_registry.registry) == (
        set(LOREKEEPER_READ_TOOLS) | set(SHARED_TOOLS)
    )

    # --- 5. status.md per role -----------------------------------------------------------------------------
    led = _report_ledger(tmp_path / "report")
    led[RESEARCH_KEY] = [
        _architect_record_without_a_role(
            _report_job(1, "trace create()", JOB_DONE, digest=_digest("q", components=["a@m::B#1"]))
        ),
        _business_record(
            _report_job(
                1,
                "Where are contacts created?",
                JOB_DONE,
                digest=_digest("q1", components=["x@m::A#1"]),
            ),
            _report_job(
                2, "Is there a contacts quota today?", JOB_DONE, digest=_digest("q2", components=[])
            ),
        ),
    ]
    status = await _status(led)
    section = _section(status, RESEARCH_HEADING)
    assert section.index("**business**") < section.index(
        "**architect_design**"
    ), "criterion 5: two headlines, the Business Agent's first"
    assert section.count("**Dispatches:**") == 2
    business_block = section.split("**business**", 1)[1].split("**architect_design**", 1)[0]
    assert (
        "**Found nothing:**" in business_block
        and "Is there a contacts quota today?" in business_block
    ), "criterion 5: the found-nothing block sits under the role whose job found nothing"
    assert "**Found nothing:**" not in section.split("**architect_design**", 1)[1]
    assert section.count("Nothing here is verified") == 1, "criterion 5: one unverified sentence"

    # --- 6. the Business Agent's section, its rule 1, the docs -----------------------------------------------
    prompt = business.system_prompt
    role_file = load_prompt("business")
    assert prompt.startswith(role_file)
    assert (
        len(role_file) < prompt.index(BUSINESS_HEADING) < prompt.index("# Authoring guidance for")
    ), "criterion 6: the section sits between the role file and the guidance"
    body = prompt[prompt.index(BUSINESS_HEADING) : prompt.index("# Authoring guidance for")]
    for needle in (
        "`dispatch_research`",
        "`overlap`",
        "`gaps`",
        "`resolve_gap`",
        "`existing_surfaces`",
    ):
        assert needle in body, f"criterion 6: the section names {needle}"
    assert "do not" in body.lower(), "criterion 6: a rule"
    rule_one = role_file.split("## Rules you may not break", 1)[1].split("\n2.", 1)[0]
    assert "`dispatch_research`" in rule_one, "criterion 6: rule 1 points at the tool"
    for name in OPERATOR_DOCS:
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "dispatch_research" in text and (
            BUSINESS_RESEARCH_ROLE in text or "Business Agent" in text
        ), f"criterion 6: {name} names the Business Agent as a dispatcher"
