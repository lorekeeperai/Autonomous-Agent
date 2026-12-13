"""Reports and FLOW documents per toolchain.

`abx_benchmark.gate_tool_label(toolchain)` (`Maven` / `Node`) and `gate_image_for(toolchain)`
(`MAVEN_IMAGE` / `NODE_IMAGE`) feed the configuration table's sandbox-image and `gate runtime` rows,
the `backend` row, the `cache snapshot` cell, the two surefire gate rows (Maven only) and the
reproduction sentence; `flow_facts`, `flow_gantt` and `abx_flow` read run-meta's `toolchain`
(`maven` when absent) and render their Maven words for a Maven run only. A Node run's report and FLOW
document carry no `mvn`, `Maven` or `surefire`; a Maven run recorded without the key re-renders
byte for byte with and without it - the renderer's own sentences change, never a recorded run's
data.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import abx_flow, flow_facts, flow_gantt
from autonomous_agent.harness.abx_flow import FLOW_NAME
from autonomous_agent.harness.abx_harness import ARM_NAMING, Metrics, Trial, Usage
from autonomous_agent.harness.arm_run import (
    EXIT_RERENDERED,
    _rerender,
    gate_image_for,
    gate_tool_label,
)
from autonomous_agent.harness.maven import MAVEN_IMAGE
from autonomous_agent.harness.node_gate import NODE_IMAGE
from autonomous_agent.harness.scoring import Score
from tests.harness.launch_support import (
    SAMPLE_CORPUS,
    SAMPLE_NODE_CORPUS,
    SAMPLE_NODE_TASK,
    SAMPLE_TASK,
    register_samples,
)
from tests.harness.test_flow_facts import synthetic_run

#: The words a Node run's rendered documents must not carry (matched
#: without regard to case so `maven:3.9.9-amazoncorretto-21` and `MAVEN_IMAGE` are caught too).
MAVEN_WORDS = re.compile(r"mvn|maven|surefire", re.IGNORECASE)

NODE_TASK = SAMPLE_NODE_TASK.id
MAVEN_TASK = SAMPLE_TASK.id


@pytest.fixture(autouse=True)
def _sample_tasks(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tasks and corpora the synthetic runs of this module name are registered."""
    register_samples(monkeypatch)


# --- builders ---------------------------------------------------------------------------------------


def _row(body: str, label: str) -> str:
    return next(ln for ln in body.splitlines() if ln.startswith(f"| {label} |"))


def _rows(body: str, label: str) -> list[str]:
    return [ln for ln in body.splitlines() if ln.startswith(f"| {label} |")]


def _node_gate(repo: str) -> dict[str, Any]:
    """`GateResult.as_dict()` as `run_node_gate` records it: `by_service` keyed by repository, ids
    `<repo>::<suite>::<name>`, `moved_aside` None, no stale modules."""
    newly = [f"{repo}::handlers::rejects a lapsed quote"]
    return {
        "ran": True,
        "compiled": True,
        "tests_total": 12,
        "baseline_failures": 1,
        "current_failures": 0,
        "regressions": [],
        "newly_passing": newly,
        "summary": "1 repositories; 12 tests; 0 failing; 0 regressions",
        "no_regressions": True,
        "by_service": {
            repo: {
                "built": "success",
                "compiled": True,
                "tests": 12,
                "failures": 0,
                "regressions": [],
                "newly_passing": newly,
            }
        },
        "stale_modules": [],
        "stale_reports_ignored": 0,
        "moved_aside": None,
        "findings": [],
    }


def _maven_gate(module: str) -> dict[str, Any]:
    newly = ["list.service.ListServiceImplTest#testCreate1"]
    return {
        "ran": True,
        "compiled": True,
        "tests_total": 36,
        "baseline_failures": 17,
        "current_failures": 4,
        "regressions": [],
        "newly_passing": newly,
        "summary": "36 tests; 4 failing (baseline 17); 0 regressions, 1 newly passing",
        "no_regressions": True,
        "by_service": {
            module: {
                "built": "failure",
                "compiled": True,
                "tests": 36,
                "failures": 4,
                "regressions": [],
                "newly_passing": newly,
            }
        },
        "stale_modules": [],
        "stale_reports_ignored": 0,
        "moved_aside": {"modules": 37, "reports": 77},
        "findings": [],
    }


def _trial(task: str, arm: str, gate: dict[str, Any], touched: str, expected: list[str]) -> Trial:
    score = Score(
        detail={"gate": gate},
        touched=[touched],
        expected=expected,
        gate_ran=True,
        compiled=True,
        regressions=[],
        gate_summary=str(gate["summary"]),
    )
    return Trial(
        task_id=task,
        arm=arm,
        trial=1,
        status="ok",
        metrics=Metrics(
            wall_clock_s=600.0,
            cost_usd=2.0 if arm != "x" else None,
            usage=Usage(input_tokens=1000, output_tokens=1000, cache_read_tokens=1000),
        ),
        score=score,
    )


def _write_run(root: Path, name: str, *, rows: list[Trial], meta: dict[str, Any]) -> Path:
    run_dir = root / name
    run_dir.mkdir(parents=True)
    (run_dir / "trials.jsonl").write_text(
        "".join(json.dumps(t.as_dict()) + "\n" for t in rows), encoding="utf-8"
    )
    (run_dir / "run-meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return run_dir


def _node_run(root: Path) -> Path:
    """A Node run: a many-repository task, `toolchain: "node"`, the Node gate's image, an npm
    snapshot."""
    expected = [member.name for member in SAMPLE_NODE_CORPUS.members]
    rows = [
        _trial(NODE_TASK, arm, _node_gate("quote-api"), "quote-api", expected) for arm in ("b", "x")
    ]
    meta = {
        "started_at": 1_793_000_000.0,
        "task": NODE_TASK,
        "corpus": SAMPLE_NODE_CORPUS.name,
        "toolchain": "node",
        "layout": "multirepo",
        "arms": ["b", "x"],
        "arm_naming": ARM_NAMING,
        "timeouts": {"b": 5400, "x": 9000},
        "deviations": [],
        "model": "us.anthropic.claude-fable-5-1",
        "gate_runtime": "/usr/bin/docker",
        "gate_enabled": True,
        "gate_baseline": {},
        "sandbox_image": NODE_IMAGE,
        "corpus_overlay": None,
        "arm_cache_baseline": {
            "digest": "0123456789abcdef0123456789abcdef",
            "kinds": {"npm": {"files": 1200, "bytes": 34_000_000, "newest_mtime": 1_792_000_000.0}},
            "newest_mtime": 1_792_000_000.0,
            "maven_offline": False,
        },
        "backend": "agentcore",
    }
    return _write_run(root, f"run-{NODE_TASK}-02112026T1400", rows=rows, meta=meta)


def _maven_run(root: Path, *, toolchain_key: bool) -> Path:
    """A Maven run recorded without the key: no `toolchain` key unless asked."""
    rows = [
        _trial(
            MAVEN_TASK,
            arm,
            _maven_gate("svc-list"),
            "svc-list",
            ["svc-list"],
        )
        for arm in ("b", "x")
    ]
    meta: dict[str, Any] = {
        "started_at": 1_790_000_000.0,
        "task": MAVEN_TASK,
        "corpus": SAMPLE_CORPUS.name,
        "layout": "mono",
        "arms": ["b", "x"],
        "arm_naming": ARM_NAMING,
        "timeouts": {"b": 5400, "x": 9000},
        "deviations": [],
        "model": "us.anthropic.claude-fable-5-1",
        "gate_runtime": "/usr/bin/docker",
        "gate_enabled": True,
        "gate_baseline": {"a.BTest#t1": "pass", "a.BTest#t2": "fail"},
        "sandbox_image": MAVEN_IMAGE,
        "corpus_overlay": "java21",
        "arm_cache_baseline": {
            "digest": "fedcba9876543210fedcba9876543210",
            "kinds": {"m2": {"files": 9000, "bytes": 512_000_000, "newest_mtime": 1_789_000_000.0}},
            "newest_mtime": 1_789_000_000.0,
            "maven_offline": True,
        },
        "backend": "agentcore",
    }
    if toolchain_key:
        meta["toolchain"] = "maven"
    return _write_run(root, f"run-{MAVEN_TASK}-01102026T0000", rows=rows, meta=meta)


def _add_meta_key(run_dir: Path, key: str, value: Any) -> None:
    """Rewrite `run-meta.json` with one more key, its mtime kept, so nothing else about the run moves."""
    path = run_dir / "run-meta.json"
    stat = path.stat()
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta[key] = value
    path.write_text(json.dumps(meta), encoding="utf-8")
    os.utime(path, (stat.st_atime, stat.st_mtime))


def _render(run_dir: Path, report: Path) -> tuple[bytes, bytes]:
    """`_rerender` into `report`: the report's bytes and the FLOW document's."""
    assert _rerender(run_dir, report) == EXIT_RERENDERED
    return report.read_bytes(), (run_dir / FLOW_NAME).read_bytes()


# --- the label and the image -------------------------------------------------------------------------


def test_gate_tool_label_and_gate_image_for() -> None:
    assert gate_tool_label("maven") == "Maven"
    assert gate_tool_label("node") == "Node"
    assert gate_image_for("maven") == MAVEN_IMAGE == "maven:3.9.9-amazoncorretto-21"
    assert gate_image_for("node") == NODE_IMAGE == "node:24-bookworm"
    with pytest.raises(ValueError, match="go"):
        gate_tool_label("go")
    with pytest.raises(ValueError, match="go"):
        gate_image_for("go")


# --- a Node run's report -----------------------------------------------------------------------------


def test_a_node_runs_report_has_no_maven_word(tmp_path: Path) -> None:
    run_dir = _node_run(tmp_path)
    report, flow = _render(run_dir, tmp_path / "report.md")
    text = report.decode("utf-8")

    found = sorted({m.group(0) for m in MAVEN_WORDS.finditer(text)})
    offending = [ln for ln in text.splitlines() if MAVEN_WORDS.search(ln)]
    assert not found, f"a Node report carries {found}:\n" + "\n".join(offending[:12])
    sandbox = _row(text, "arm X sandbox image")
    assert "the gate's own image" in sandbox and "`node:24-bookworm`" in sandbox
    assert "Node gate" in _row(text, "gate runtime")
    assert "npm" in _row(text, "cache snapshot")
    assert "image's Node" in _row(text, "backend")
    # The two surefire rows are the Maven gate's: a Node gate has neither.
    assert not _rows(text, "stale surefire reports ignored")
    assert not _rows(text, "surefire reports moved aside")
    # The gate table still judges the Node gate's own figures.
    assert "| gate state | **clean**" in text or "clean" in _row(text, "gate state")
    assert "12" in _row(text, "tests run (baseline per touched repository)")

    flow_text = flow.decode("utf-8")
    flow_found = sorted({m.group(0) for m in MAVEN_WORDS.finditer(flow_text)})
    assert not flow_found, f"a Node FLOW document carries {flow_found}"
    assert "| JUnit XML reports moved aside |" in flow_text


# --- a Maven run is what it was ----------------------------------------------------------------------


def test_a_maven_rerender_is_byte_identical_with_and_without_the_toolchain_key(
    tmp_path: Path,
) -> None:
    run_dir = _maven_run(tmp_path, toolchain_key=False)
    without, flow_without = _render(run_dir, tmp_path / "without.md")
    _add_meta_key(run_dir, "toolchain", "maven")
    with_key, flow_with = _render(run_dir, tmp_path / "with.md")
    assert with_key == without, "the `toolchain: maven` key changed a Maven render"
    assert flow_with == flow_without, "the `toolchain: maven` key changed a Maven FLOW document"

    text = without.decode("utf-8")
    assert _rows(text, "stale surefire reports ignored")
    assert "77 reports in 37 modules" in _row(text, "surefire reports moved aside")
    sandbox = _row(text, "arm X sandbox image")
    assert "`maven:3.9.9-amazoncorretto-21`" in sandbox and "default" in sandbox
    assert "JDK the gate scored under" in sandbox
    assert "baseline 2 tests, 1 already failing" in _row(text, "gate runtime")
    assert "Maven offline" in _row(text, "cache snapshot")
    assert "image's Maven" in _row(text, "backend")
    assert "| Surefire reports moved aside |" in flow_without.decode("utf-8")


# --- flow_facts --------------------------------------------------------------------------------------


def test_flow_facts_reads_the_toolchain_and_drops_surefire_spans_for_node(tmp_path: Path) -> None:
    run = synthetic_run(tmp_path)  # a run-meta without the key, two pre-gate reports in wt-x-1

    facts = flow_facts.collect(run)
    assert facts["meta"]["toolchain"] == "maven", "a meta without the key reads as maven"
    assert facts["x"]["surefire"]["pre_gate"]["reports"] == 2

    _add_meta_key(run, "toolchain", "maven")
    explicit = flow_facts.collect(run)
    assert explicit["meta"]["toolchain"] == "maven"
    assert explicit["x"]["surefire"] == facts["x"]["surefire"]

    _add_meta_key(run, "toolchain", "node")
    node = flow_facts.collect(run)
    assert node["meta"]["toolchain"] == "node"
    assert node["x"]["surefire"] is None, "a Node run has no surefire spans to report"


# --- flow_gantt and abx_flow -------------------------------------------------------------------------


def test_flow_gantt_and_abx_flow_carry_no_maven_word_for_a_node_run(tmp_path: Path) -> None:
    # The arm-X gantt from flow_facts over the synthetic run of `test_flow_facts.py`.
    run = synthetic_run(tmp_path / "facts")
    today = flow_gantt.render(flow_gantt.arm_x_gantt(flow_facts.collect(run)))
    assert "surefire reports moved aside by the gate - 2 reports in 1 modules" in today
    assert "Integration pass: the surefire reports the gate moved aside" in today
    _add_meta_key(run, "toolchain", "maven")
    assert flow_gantt.render(flow_gantt.arm_x_gantt(flow_facts.collect(run))) == today
    _add_meta_key(run, "toolchain", "node")
    node_gantt = flow_gantt.render(flow_gantt.arm_x_gantt(flow_facts.collect(run)))
    assert not MAVEN_WORDS.search(node_gantt), node_gantt
    assert "no report spans - the Node gate runs on copies of the clones" in node_gantt

    # The FLOW document over the synthetic runs of this module (abx_flow's own reads, no writes).
    node_run = _node_run(tmp_path / "node")
    node_flow = abx_flow.render(abx_flow.collect(node_run))
    assert not MAVEN_WORDS.search(node_flow), sorted(
        {m.group(0) for m in MAVEN_WORDS.finditer(node_flow)}
    )
    assert "| JUnit XML reports moved aside |" in node_flow
    maven_run = _maven_run(tmp_path / "maven", toolchain_key=False)
    maven_flow = abx_flow.render(abx_flow.collect(maven_run))
    assert "| Surefire reports moved aside | 77 reports in 37 modules |" in maven_flow
    _add_meta_key(maven_run, "toolchain", "maven")
    assert abx_flow.render(abx_flow.collect(maven_run)) == maven_flow
