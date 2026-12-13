"""The insights tool on a synthetic runs tree: `collect` after `mark` lists only the run added
since, with the run before it as its predecessor."""

from __future__ import annotations

import json
import os
from pathlib import Path

from tests.harness.insights_tool import insights


def _run(root: Path, name: str, stamp: float) -> None:
    run_dir = root / insights.RUNS_TREE / name
    run_dir.mkdir(parents=True)
    meta = {"task": "sample-task", "backend": "docker", "layout": "mono", "model": "model-one"}
    row = {"task_id": "sample-task", "arm": "x", "status": "ok", "metrics": {"wall_clock_s": 90.0}}
    for file_name, text in (
        ("run-meta.json", json.dumps({**meta, "started_at": stamp})),
        ("trials.jsonl", json.dumps({**row, "score": {"recall": 0.5}}) + "\n"),
    ):
        (run_dir / file_name).write_text(text, encoding="utf-8")
        os.utime(run_dir / file_name, (stamp, stamp))


def test_exit_criteria_insights(tmp_path: Path) -> None:
    # 1. On a synthetic runs tree, `collect` after `mark` lists only the run added since.
    tree = tmp_path / "tree"
    _run(tree, "run-one", 1_800_000_000.0)
    _run(tree, "run-two", 1_800_000_100.0)
    assert [run["run"] for run in insights.collect(tree)["runs"]] == ["run-one", "run-two"]
    insights.mark(tree, at=1_800_000_200.0)
    assert insights.collect(tree)["runs"] == []
    _run(tree, "run-three", 1_800_000_300.0)
    found = insights.collect(tree)
    assert [run["run"] for run in found["runs"]] == ["run-three"]
    assert found["runs"][0]["previous"]["run"] == "run-two"
