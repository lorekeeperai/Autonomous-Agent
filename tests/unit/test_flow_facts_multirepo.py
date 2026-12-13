"""`flow_facts` on a multirepo docker run whose arm-X roles
run in-process — no `containers.jsonl`, no `agents/` — still carries the run-meta deviations and
start-repo override, and builds `x.children` / `x.integration` from the record the run does hold."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autonomous_agent.harness import flow_facts
from tests.unit.dump_keys import named

TASK = "demo-task"

BACKLOG = """# Design backlog

| ID | Task | Description | Priority | Dependencies | Effort | Status | Date | Comment |
|---:|------|-------------|:--------:|--------------|:------:|--------|------|---------|
| S-1 | [S-1](design_tasks/S-1.md) | Add a route to svc-a | P1 | — | ~1h | done | 09/11/2026 14:58 | ok |
| S-2 | [S-2](design_tasks/S-2.md) | Call it from svc-b | P1 | S-1 | ~2h | failed | 09/11/2026 15:06 | no |
"""


def _jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _run(tmp_path: Path, *, meta_extra: dict[str, Any] | None = None) -> Path:
    run = tmp_path / "benchmark-demo-task-multirepo-09112026T1200"
    x_dir = run / "aa-runs" / f"{TASK}-x-1"
    x_dir.mkdir(parents=True)
    meta: dict[str, Any] = {"started_at": 1794234619.0, "task": TASK, "layout": "multirepo"}
    meta.update(meta_extra or {})
    (run / "run-meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (x_dir / "DESIGN_BACKLOG.md").write_text(BACKLOG, encoding="utf-8")
    (x_dir / "implementation.json").write_text(
        json.dumps({"files_added": ["svc-a/x.java"], "files_modified": [], "tests_added": []}),
        encoding="utf-8",
    )
    (x_dir / "tasks.json").write_text(
        json.dumps(
            {
                "tasks": [
                    {"id": "S-1/1", "story_ids": ["S-1"], "done": True},
                    {"id": "S-1/2", "story_ids": ["S-1"], "done": True},
                    {"id": "S-2/1", "story_ids": ["S-2"], "done": False},
                ],
                "unfinished": [{"story_id": "S-2", "why": "ran out"}],
                "deviations": [],
            }
        ),
        encoding="utf-8",
    )
    verification = {"built": True, "tests_run": 3, "tests_failed": 0, "repaired": []}
    _jsonl(
        x_dir / "trace.jsonl",
        [
            {"node": "model", "phase": "call", "role": "developer[S-1]", "seq": 1},
            {"node": "model", "phase": "call", "role": "developer[S-2]", "seq": 2},
            {
                "node": "developer",
                "phase": "fanout",
                "role": "developer",
                "assigned": ["S-1", "S-2"],
                "produced": ["S-1"],
                "failed": ["S-2"],
                "attempts": {"S-1": 1, "S-2": 2},
                "verification": {"S-1": verification},
            },
            {
                "node": "tool",
                "phase": "attempt",
                "role": "developer[integration]",
                "seq": 9,
                "tool": "sandbox_shell",
                "args": {"command": "mvn -q test"},
            },
        ],
    )
    return run


def test_meta_carries_deviations_and_start_repo_override(tmp_path: Path) -> None:
    override = {"name": "svc-a", "source": "cli"}
    run = _run(tmp_path, meta_extra={"deviations": ["one", "two"], "start_repo_override": override})
    meta = flow_facts.collect(run)["meta"]
    assert meta["deviations"] == ["one", "two"]
    assert meta["start_repo_override"] == override


def test_meta_start_repo_override_none_when_absent(tmp_path: Path) -> None:
    meta = flow_facts.collect(_run(tmp_path))["meta"]
    assert meta["start_repo_override"] is None
    assert meta["deviations"] is None


def test_children_built_from_the_record_without_agents(tmp_path: Path) -> None:
    run = _run(tmp_path)
    x = flow_facts.collect(run)["x"]
    children = x["children"]
    assert list(children) == ["child-S-1-1", "child-S-2-2"]
    first, second = children["child-S-1-1"], children["child-S-2-2"]
    # The agents/-based path's field names are all present.
    agents_fields = {
        "story",
        "attempt",
        "ok",
        "failure",
        "verification",
        "repaired_tests",
        "files_modified",
        "files_added",
        "tests_added",
        "deviations",
        "tasks",
        "implemented",
        "unfinished",
    }
    assert agents_fields <= set(first)
    assert first["story"] == "S-1" and first["attempt"] == 1 and first["ok"] is True
    assert first["verification"]["tests_run"] == 3
    assert first["repaired_tests"] == []
    assert first["tasks"] == 2 and first["unfinished"] == 0
    # The merged implementation record is not attributed to one of two stories.
    assert first["files_added"] is None and first["deviations"] is None
    assert first["backlog_status"] == "done"
    assert second["ok"] is False and second["verification"] is None
    assert second["tasks"] == 1 and second["unfinished"] == 1
    assert "trace.jsonl" in first["source"] and "DESIGN_BACKLOG.md" in first["source"]


def test_single_story_gets_the_implementation_counts(tmp_path: Path) -> None:
    run = tmp_path / "r"
    x_dir = run / "aa-runs" / f"{TASK}-x-1"
    x_dir.mkdir(parents=True)
    (run / "run-meta.json").write_text(json.dumps({"task": TASK}), encoding="utf-8")
    (x_dir / "implementation.json").write_text(
        json.dumps({"files_added": ["a", "b"], "files_modified": ["c"], "tests_added": ["b"]}),
        encoding="utf-8",
    )
    _jsonl(x_dir / "trace.jsonl", [{"node": "model", "phase": "call", "role": "developer[S-1]"}])
    child = flow_facts.collect(run)["x"]["children"]["child-S-1-1"]
    assert (child["files_added"], child["files_modified"], child["tests_added"]) == (2, 1, 1)
    assert child["ok"] is None
    assert child["source"] == "trace.jsonl + implementation.json"


def test_integration_from_the_trace_without_agents(tmp_path: Path) -> None:
    integration = flow_facts.collect(_run(tmp_path))["x"]["integration"]
    assert integration["source"] == "trace.jsonl"
    assert integration["report_present"] is False and integration["dir"] is None
    assert integration["spelling"] == "integration"
    assert integration["commands"] == [{"seq": 9, "head": "mvn -q test", "mvn": True}]


def test_no_story_anywhere_keeps_children_none(tmp_path: Path) -> None:
    run = tmp_path / "r"
    x_dir = run / "aa-runs" / f"{TASK}-x-1"
    x_dir.mkdir(parents=True)
    (run / "run-meta.json").write_text(json.dumps({"task": TASK}), encoding="utf-8")
    x = flow_facts.collect(run)["x"]
    assert x["children"] is None and x["integration"] is None


def test_agents_path_unchanged(tmp_path: Path) -> None:
    run = _run(tmp_path)
    x_dir = run / "aa-runs" / f"{TASK}-x-1"
    child = x_dir / "agents" / "child-S-1-1"
    child.mkdir(parents=True)
    (child / "output.json").write_text(
        json.dumps({"ok": True, "artifact": {"implementation": {"files_added": ["a"]}}}),
        encoding="utf-8",
    )
    x = flow_facts.collect(run)["x"]
    want = {
        "child-S-1-1": {
            "story": "S-1",
            "attempt": 1,
            "ok": True,
            "failure": None,
            "verification": None,
            "repaired_tests": None,
            "files_modified": None,
            "files_added": 1,
            "tests_added": None,
            "deviations": None,
            "tasks": None,
            "implemented": None,
            "unfinished": None,
        }
    }
    assert list(x["children"]) == ["child-S-1-1"] and named(x["children"], want) == want
    # With agents/ present but no integration directory, the pass is None.
    assert x["integration"] is None
