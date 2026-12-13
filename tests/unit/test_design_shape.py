"""The design's shape - depth, the P0's size, the tasks per story - measured by the gates and
recorded, never refused."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from autonomous_agent.config import Settings, ShapeThresholds
from autonomous_agent.ledger import RunLedger, new_run, read_trace
from autonomous_agent.nodes.design_gate import DESIGN_KEY, build_design_gate
from autonomous_agent.nodes.req_gate import REQUIREMENTS_KEY
from autonomous_agent.nodes.segments import StorySkeleton
from autonomous_agent.nodes.task_gate import build_task_gate
from autonomous_agent.nodes.terminal import (
    CONVENTIONS_HEADING,
    SHAPE_HEADING,
    build_run_report,
)
from autonomous_agent.shape import (
    SHAPE,
    SHAPE_RULE,
    plan_shape,
    reask_prompt,
    shape_report,
)
from tests.unit.test_consumers import _design, _story
from tests.unit.test_task_gate import plan as make_plan
from tests.unit.test_task_gate import task as make_task


def _s(sid: str, deps: list[str] | None = None, priority: str = "P1", files: int = 1) -> object:
    return SimpleNamespace(
        id=sid,
        depends_on=deps or [],
        priority=priority,
        writes_under=[f"svc/{sid}/{i}/" for i in range(files)],
    )


def _ledger(tmp_path: Path, req: str = "R1") -> tuple[RunLedger, Settings]:
    settings = Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)})
    led = new_run(settings, "r1")
    led["requirement_ids"] = [req]
    led[REQUIREMENTS_KEY] = [{"id": req, "statement": "s", "acceptance_criteria": [f"{req}.1 so"]}]
    return led, settings


def test_depth_counts_the_longest_chain_and_cuts_cycles() -> None:
    t = ShapeThresholds()
    assert shape_report([_s("S-1")], t).depth == 1, "a lone story is depth 1"
    assert shape_report([], t).depth == 0
    chain = [
        _s("S-1"),
        _s("S-2", ["S-1"]),
        _s("S-3", ["S-2", "S-9"]),  # S-9 unknown: ignored
        _s("S-4", ["S-3"]),
        _s("S-5", ["S-1"]),
    ]
    report = shape_report(chain, t)
    assert report.stories == 5 and report.depth == 4
    depth = [f for f in report.findings if f.startswith("depth: ")]
    assert len(depth) == 1 and "S-1 → S-2 → S-3 → S-4" in depth[0]
    assert shape_report(chain[:3], t).findings == [], "depth 3 is at the threshold"
    cyclic = [_s("S-1", ["S-3"]), _s("S-2", ["S-1"]), _s("S-3", ["S-2"]), _s("S-4", ["S-4"])]
    assert shape_report(cyclic, t).depth == 3, "the cycle is cut, never raises"
    # The segments' skeleton is read by the same getattr calls.
    skeletons = [
        StorySkeleton(id="S-1", title="a", intent="i", requirement_ids=["R1"]),
        StorySkeleton(id="S-2", title="b", intent="i", requirement_ids=["R1"], depends_on=["S-1"]),
    ]
    assert shape_report(skeletons, t).depth == 2


def test_p0_count_and_files_findings() -> None:
    t = ShapeThresholds()
    stories = [_s("S-1", priority="P0", files=6), _s("S-2", priority="P0", files=2), _s("S-3")]
    report = shape_report(stories, t)
    assert (report.p0_count, report.p0_ids, report.p0_files) == (2, ["S-1", "S-2"], 8)
    kinds = [f.split(":", 1)[0] for f in report.findings]
    assert kinds == ["p0_count", "p0_files"]
    assert "S-1, S-2" in report.findings[0]
    assert "S-1" in report.findings[1] and "6" in report.findings[1]
    as_dict = report.as_dict()
    assert as_dict["p0_ids"] == ["S-1", "S-2"] and as_dict["findings"] == report.findings
    loose = ShapeThresholds(max_p0=2, p0_max_files=6)
    assert shape_report(stories, loose).findings == []


def test_plan_shape_task_findings() -> None:
    t = ShapeThresholds()
    findings = plan_shape({"S-1": 7, "S-2": 13, "S-3": 12}, ["S-1"], t)
    assert [f.split(":", 1)[0] for f in findings] == ["p0_tasks", "story_tasks"]
    assert "S-1" in findings[0] and "7" in findings[0]
    assert "S-2" in findings[1] and "13" in findings[1]
    assert plan_shape({"S-1": 6, "S-2": 12}, ["S-1"], t) == []


def test_reask_prompt_names_findings_and_rule() -> None:
    t = ShapeThresholds()
    stories = [
        _s("S-1", priority="P0", files=7),
        _s("S-2", ["S-1"], priority="P0"),
        _s("S-3", ["S-2"]),
        _s("S-4", ["S-3"]),
    ]
    report = shape_report(stories, t)
    prompt = reask_prompt(report, t)
    assert all(f in prompt for f in report.findings)
    assert SHAPE_RULE in prompt
    assert "3" in prompt and "sketch" in prompt.lower()
    assert len(prompt.split()) <= 120
    assert SHAPE == "shape"


@pytest.mark.asyncio
async def test_design_gate_records_shape_and_never_refuses(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    design = _design(
        _story("S-1", priority="P0", writes_under=[f"a/{i}/" for i in range(6)]),
        _story("S-2", depends_on=["S-1"], priority="P0"),
        _story("S-3", depends_on=["S-2"]),
        _story("S-4", depends_on=["S-3"]),
    )
    result = await build_design_gate(led).invoke_async(design.model_dump_json(), led)
    assert "# Hand-off from design_gate" in str(result), "findings never refuse"
    events = [e for e in read_trace(led) if e["node"] == "design_gate" and e.get("phase") == SHAPE]
    assert len(events) == 1
    event = events[0]
    assert (event["depth"], event["p0_count"], event["p0_files"]) == (4, 2, 7)
    assert [f.split(":", 1)[0] for f in event["findings"]] == ["depth", "p0_count", "p0_files"]
    assert event["reasked"] is False
    assert led[SHAPE]["depth"] == 4 and led[SHAPE]["reasked"] is False
    # Settings carry the thresholds; a re-asked sketch is recorded as such.
    led2, settings = _ledger(tmp_path / "two")
    led2["shape_reasked"] = True
    loose = Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_RUNS_DIR": str(tmp_path),
            "AA_SHAPE_MAX_DEPTH": "4",
            "AA_SHAPE_MAX_P0": "2",
            "AA_SHAPE_P0_MAX_FILES": "6",
        }
    )
    await build_design_gate(led2, settings=loose).invoke_async(design.model_dump_json(), led2)
    event2 = next(
        e for e in read_trace(led2) if e["node"] == "design_gate" and e.get("phase") == SHAPE
    )
    assert event2["findings"] == [] and event2["reasked"] is True
    assert settings.shape_thresholds == ShapeThresholds()


@pytest.mark.asyncio
async def test_task_gate_records_task_findings(tmp_path: Path) -> None:
    led, settings = _ledger(tmp_path, "R-1")
    design = _design(_story("S-1", priority="P0"), _story("S-3"))
    led["story_ids"] = ["S-1", "S-3"]
    led[DESIGN_KEY] = design.model_dump(mode="json")
    led[SHAPE] = shape_report(design.stories, ShapeThresholds()).as_dict() | {"reasked": False}
    tasks = [make_task(f"T-{i}", stories=["S-1"]) for i in range(1, 8)]
    tasks.append(make_task("T-8", stories=["S-3", "S-1"]))
    await build_task_gate(led, settings).invoke_async(make_plan(*tasks).model_dump_json(), led)
    events = [e for e in read_trace(led) if e["node"] == "task_gate" and e.get("phase") == SHAPE]
    assert len(events) == 1
    findings = events[0]["task_findings"]
    assert len(findings) == 1 and findings[0].startswith("p0_tasks: ") and "S-1" in findings[0]
    assert led[SHAPE]["task_findings"] == findings and led[SHAPE]["depth"] == 1


@pytest.mark.asyncio
async def test_status_md_renders_the_shape_section(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    await build_run_report(led).invoke_async("{}", led)
    status = (Path(led["run_dir"]) / "status.md").read_text(encoding="utf-8")
    assert SHAPE_HEADING == "## Shape" and SHAPE_HEADING not in status, "absent without a stash"

    led2, _ = _ledger(tmp_path / "two")
    led2[SHAPE] = {
        "stories": 4,
        "depth": 4,
        "p0_count": 2,
        "p0_ids": ["S-1", "S-2"],
        "p0_files": 7,
        "findings": ["depth: S-1 → S-2 → S-3 → S-4", "p0_count: S-1, S-2"],
        "reasked": True,
        "task_findings": ["p0_tasks: S-1 has 7 tasks"],
    }
    led2["conventions"] = {
        "design": {"conventions": 0, "owners": 0, "consumers": 0, "findings": []}
    }
    await build_run_report(led2).invoke_async("{}", led2)
    status = (Path(led2["run_dir"]) / "status.md").read_text(encoding="utf-8")
    section = status[status.index(SHAPE_HEADING) : status.index("## Traceability")]
    assert "depth 4 · P0 2 · P0 files 7 · re-asked yes" in section
    bullets = [line for line in section.splitlines() if line.startswith("- ")]
    assert bullets == [
        "- depth: S-1 → S-2 → S-3 → S-4",
        "- p0_count: S-1, S-2",
        "- p0_tasks: S-1 has 7 tasks",
    ]
    assert status.index(CONVENTIONS_HEADING) < status.index(SHAPE_HEADING)
