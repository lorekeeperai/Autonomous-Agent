"""The gates check the shared conventions and record what they found - findings, never a refusal."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.config import Settings
from autonomous_agent.contracts import Design, IntegrationReport, SharedConvention
from autonomous_agent.conventions import (
    CONVENTION_CONFLICT,
    CONVENTION_IN_PROSE_ONLY,
    CONVENTION_OVERSIZE,
    CONVENTION_UNKNOWN_STORY,
    CONVENTION_UNPLANNED,
    CONVENTION_UNREFERENCED,
    CONVENTION_UNUSED,
    CONVENTION_WITHOUT_OWNER,
    CONVENTIONS,
    conventions_report,
    plan_conventions,
)
from autonomous_agent.ledger import RunLedger, new_run, read_trace
from autonomous_agent.nodes.design_gate import DESIGN_KEY, build_design_gate
from autonomous_agent.nodes.req_gate import REQUIREMENTS_KEY
from autonomous_agent.nodes.task_gate import build_task_gate
from autonomous_agent.nodes.terminal import CONVENTIONS_HEADING, build_run_report
from autonomous_agent.roles.factory import integration_brief
from tests.unit.test_consumers import _design, _story
from tests.unit.test_task_gate import plan as make_plan
from tests.unit.test_task_gate import task as make_task

CACHE_KEYS = SharedConvention(
    name="cacheKeys",
    kind="key_prefix",
    value="returns:req:<transferId>",
    owner="S-1",
    shared_with=["S-3"],
)


def _ledger(tmp_path: Path, req: str = "R1") -> tuple[RunLedger, Settings]:
    """`R1` is what `test_consumers._story` cites (the design gate traces it); the task fixtures of
    `test_task_gate` cite `R-1`, so the task-gate tests ask for that id."""
    settings = Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)})
    led = new_run(settings, "r1")
    led["requirement_ids"] = [req]
    led[REQUIREMENTS_KEY] = [{"id": req, "statement": "s", "acceptance_criteria": [f"{req}.1 so"]}]
    return led, settings


def _fixture_design() -> Design:
    """One conflict (`ReturnErrors` with two values), one orphan owner (`S-9`), one declared on the
    wrong story (`S-3` declares what `S-1` owns), one unknown consumer (`S-8`), one oversize value, one
    unreferenced hint, and a prose-only candidate (`returnRules` backticked in two descriptions)."""
    s1 = _story(
        "S-1",
        description="Build `returnRules` and `ReturnStore`; export `cacheKeys`.",
        shared_conventions=[
            CACHE_KEYS,
            SharedConvention(
                name="ReturnErrors", kind="error_code", value="ReturnErrors.<CODE>()", owner="S-1"
            ),
            SharedConvention(
                name="lonely", kind="other", value="LONELY", owner="S-1", shared_with=[]
            ),
            SharedConvention(
                name="big", kind="other", value="v" * 401, owner="S-1", shared_with=["S-3"]
            ),
        ],
    )
    s3 = _story(
        "S-3",
        description="Use `returnRules` from S-1 and the `ReturnErrors` family.",
        shared_conventions=[
            SharedConvention(
                name="ReturnErrors", kind="error_code", value="ReturnErrors[CODE]", owner="S-3"
            ),
            SharedConvention(
                name="declaredElsewhere", kind="other", value="X", owner="S-1", shared_with=["S-3"]
            ),
            SharedConvention(
                name="ghostOwner", kind="other", value="G", owner="S-9", shared_with=["S-8"]
            ),
        ],
    )
    return _design(s1, s3)


def test_report_names_conflict_orphan_owner_unreferenced_oversize_unknown_and_prose_only() -> None:
    report = conventions_report(_fixture_design())
    assert (report.conventions, report.owners, report.consumers) == (7, 3, 4)
    kinds = {
        f.kind: [x.convention for x in report.findings if x.kind == f.kind] for f in report.findings
    }
    assert kinds[CONVENTION_CONFLICT] == ["ReturnErrors"]
    assert sorted(kinds[CONVENTION_WITHOUT_OWNER]) == ["declaredElsewhere", "ghostOwner"]
    assert kinds[CONVENTION_UNKNOWN_STORY] == ["ghostOwner"]
    assert kinds[CONVENTION_OVERSIZE] == ["big"]
    # S-1's `ReturnErrors` is named by S-3's description; S-3's own (conflicting) one is named by no other.
    assert sorted(kinds[CONVENTION_UNREFERENCED]) == ["ReturnErrors", "lonely"]
    prose = kinds[CONVENTION_IN_PROSE_ONLY]
    assert (
        "returnRules" in prose and "ReturnStore" not in prose
    ), "ReturnStore is in one description only"
    assert (
        "cacheKeys" not in prose and "ReturnErrors" not in prose
    ), "a declared name is not a candidate"
    assert len(prose) <= 5
    as_dict = report.as_dict()
    assert as_dict["finding_kinds"][CONVENTION_CONFLICT] == 1
    assert all(set(f) >= {"kind", "convention", "story", "detail"} for f in as_dict["findings"])
    clean = conventions_report(
        _design(_story("S-1", shared_conventions=[CACHE_KEYS]), _story("S-3"))
    )
    assert clean.findings == () and clean.as_dict()["finding_kinds"] == {}


@pytest.mark.asyncio
async def test_design_gate_records_the_event_and_accepts(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    result = await build_design_gate(led).invoke_async(_fixture_design().model_dump_json(), led)
    assert "# Hand-off from design_gate" in str(result), "findings never refuse"
    events = [
        e for e in read_trace(led) if e["node"] == "design_gate" and e.get("phase") == CONVENTIONS
    ]
    assert len(events) == 1
    event = events[0]
    assert (event["conventions"], event["owners"], event["consumers"]) == (7, 3, 4)
    assert event["finding_kinds"][CONVENTION_CONFLICT] == 1
    assert led[CONVENTIONS]["design"]["conventions"] == 7
    exit_event = next(
        e for e in read_trace(led) if e["node"] == "design_gate" and e.get("phase") == "exit"
    )
    assert exit_event["conventions_findings"][0] == CONVENTION_CONFLICT


def test_plan_conventions_reports_unplanned_and_unused_per_story() -> None:
    design = _design(_story("S-1", shared_conventions=[CACHE_KEYS]), _story("S-3"), _story("S-4"))
    plan = make_plan(
        make_task("T-1", stories=["S-1"], steps=["add the wallet"]),  # silent on cacheKeys
        make_task("T-2", stories=["S-3"], steps=["read returns:req:<transferId> from the cache"]),
        make_task("T-3", stories=["S-4"], steps=["ui"]),
    )
    by_story = plan_conventions(design, plan)
    assert [f.kind for f in by_story["S-1"]] == [CONVENTION_UNPLANNED]
    assert by_story["S-1"][0].convention == "cacheKeys"
    assert by_story["S-3"] == [], "the consumer's task names the value"
    assert "S-4" not in by_story, "neither owner nor consumer"
    silent = make_plan(
        make_task("T-1", stories=["S-1"], steps=["cacheKeys as designed"]),
        make_task("T-2", stories=["S-3"], steps=["ui"]),
    )
    by_story = plan_conventions(design, silent)
    assert by_story["S-1"] == [], "the name counts as well as the value"
    assert [f.kind for f in by_story["S-3"]] == [CONVENTION_UNUSED]


@pytest.mark.asyncio
async def test_task_gate_records_the_event_and_status_renders_the_section(tmp_path: Path) -> None:
    led, settings = _ledger(tmp_path, "R-1")
    design = _design(_story("S-1", shared_conventions=[CACHE_KEYS]), _story("S-3"))
    led["story_ids"] = ["S-1", "S-3"]
    led[DESIGN_KEY] = design.model_dump(mode="json")
    led[CONVENTIONS] = {"design": conventions_report(design).as_dict()}
    subject = make_plan(
        make_task("T-1", stories=["S-1"], steps=["wallet"]),
        make_task("T-2", stories=["S-3"], steps=["ui"]),
    )
    await build_task_gate(led, settings).invoke_async(subject.model_dump_json(), led)
    events = [
        e for e in read_trace(led) if e["node"] == "task_gate" and e.get("phase") == CONVENTIONS
    ]
    assert len(events) == 1 and events[0]["role"] == "developer"
    assert events[0]["stories"] == {
        "S-1": {"unplanned": ["cacheKeys"], "unused": []},
        "S-3": {"unplanned": [], "unused": ["cacheKeys"]},
    }
    assert events[0]["finding_kinds"] == {CONVENTION_UNPLANNED: 1, CONVENTION_UNUSED: 1}
    assert led[CONVENTIONS]["plan"]["finding_kinds"][CONVENTION_UNPLANNED] == 1
    await build_run_report(led).invoke_async("{}", led)
    status = (Path(led["run_dir"]) / "status.md").read_text(encoding="utf-8")
    assert CONVENTIONS_HEADING == "## Conventions"
    section = status[status.index(CONVENTIONS_HEADING) : status.index("## Traceability")]
    assert "**Declared:** 1 convention · 1 owner · 1 consumer link" in section
    assert f"- {CONVENTION_UNPLANNED} ×1: cacheKeys (S-1)" in section
    assert f"- {CONVENTION_UNUSED} ×1: cacheKeys (S-3)" in section
    assert "Measured, never refused" in section
    assert (
        status.index("## Verbosity") < status.index(CONVENTIONS_HEADING)
        if "## Verbosity" in status
        else True
    )


@pytest.mark.asyncio
async def test_task_gate_without_a_design_says_skipped_and_status_has_no_section(
    tmp_path: Path,
) -> None:
    led, settings = _ledger(tmp_path, "R-1")
    led["story_ids"] = ["S-1"]
    subject = make_plan(make_task("T-1", stories=["S-1"]))
    await build_task_gate(led, settings).invoke_async(subject.model_dump_json(), led)
    event = next(
        e for e in read_trace(led) if e["node"] == "task_gate" and e.get("phase") == CONVENTIONS
    )
    assert "skipped" in event and CONVENTIONS not in led
    await build_run_report(led).invoke_async("{}", led)
    status = (Path(led["run_dir"]) / "status.md").read_text(encoding="utf-8")
    assert CONVENTIONS_HEADING not in status


def test_brief_names_the_page_and_the_report_takes_divergences() -> None:
    brief = integration_brief()
    assert "`design/conventions.md`" in brief and "`convention_divergences`" in brief
    assert len(brief.split()) < 640
    report = IntegrationReport.model_validate(
        {
            "build_ok": True,
            "tests_passed": 1,
            "tests_failed": 0,
            "status_markdown": "ok",
            "convention_divergences": ["S-3 spells the prefix returns:request:"],
        }
    )
    assert report.convention_divergences == ["S-3 spells the prefix returns:request:"]
    older: dict[str, Any] = {
        "build_ok": True,
        "tests_passed": 1,
        "tests_failed": 0,
        "status_markdown": "ok",
    }
    assert IntegrationReport.model_validate(older).convention_divergences == []
    assert (
        IntegrationReport.model_validate(
            {**older, "convention_divergences": None}
        ).convention_divergences
        == []
    )
