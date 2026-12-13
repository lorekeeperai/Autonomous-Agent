"""What a running arm X trial is doing, read from its run directory, and the wait line."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autonomous_agent.harness import run_progress
from autonomous_agent.harness.run_progress import (
    live_sessions,
    progress_lines,
    stage_of,
    story_counts,
)
from extensions.agentcore import client
from extensions.agentcore.orchestrator_server import progress_of


def _trial(run_dir: Path, *files: str, name: str = "adhoc-1-x-1") -> Path:
    directory = run_dir / "aa-runs" / name
    directory.mkdir(parents=True, exist_ok=True)
    for file in files:
        (directory / file).write_text("{}", encoding="utf-8")
    return directory


def _launch(label: str, status: str, *, kind: str = "role", story: str | None = None) -> str:
    return json.dumps(
        {"session_id": label, "label": label, "kind": kind, "story": story, "status": status}
    )


def _launches(directory: Path, *rows: str) -> None:
    (directory / "launches.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")


BACKLOG = (
    "# Design backlog\n\n" "- Status: not-started 1 · started 3 · done 2 · not-built 0 · error 0\n"
)


def test_the_stage_follows_the_files_the_gates_write(tmp_path: Path) -> None:
    order = [
        ((), "Harness preflight"),
        (("prompt.md",), "Business Agent"),
        (("prompt.md", "requirements.json"), "Solutions-Architect"),
        (("prompt.md", "requirements.json", "design.json"), "Developer fan-out"),
        (("prompt.md", "requirements.json", "design.json", "tasks.json"), "Integration pass"),
        (
            ("prompt.md", "requirements.json", "design.json", "tasks.json", "status.md"),
            "Harness: diff, gate, report",
        ),
        (("prompt.md", "requirements.json", "HALT.md"), "halted"),
    ]
    for index, (files, stage) in enumerate(order):
        assert stage_of(_trial(tmp_path / str(index), *files)) == stage


def test_live_sessions_are_the_launched_ones_that_have_not_ended(tmp_path: Path) -> None:
    directory = _trial(tmp_path)
    _launches(
        directory,
        _launch("business", "launched"),
        _launch("business[research-1.1]", "launched", kind="researcher"),
        _launch("business[research-1.1]", "exited", kind="researcher"),
        _launch("developer[S-2]", "launched", kind="child", story="S-2"),
        "not json",
    )
    assert [row["label"] for row in live_sessions(directory)] == ["business", "developer[S-2]"]
    assert live_sessions(tmp_path / "absent") == []


def test_the_fan_out_line_counts_stories_and_names_the_live_ones(tmp_path: Path) -> None:
    directory = _trial(tmp_path, "prompt.md", "requirements.json", "design.json")
    (directory / "DESIGN_BACKLOG.md").write_text(BACKLOG, encoding="utf-8")
    _launches(
        directory,
        _launch("developer[S-3]", "launched", kind="child", story="S-3"),
        _launch("developer[S-10]", "launched", kind="child", story="S-10"),
        _launch("developer[S-4]", "launched", kind="child", story="S-4"),
    )
    assert story_counts(directory) == {"not-started": 1, "started": 3, "done": 2}
    assert progress_lines(tmp_path) == [
        (
            "arm X: Developer fan-out · stories 2 done, 3 started, 1 not-started · "
            "live: S-3, S-4, S-10"
        )
    ]


def test_the_design_stage_counts_its_researchers(tmp_path: Path) -> None:
    directory = _trial(tmp_path, "prompt.md", "requirements.json")
    _launches(
        directory,
        _launch("architect_design", "launched"),
        _launch("architect_design[research-1.1]", "launched", kind="researcher"),
        _launch("architect_design[research-1.2]", "launched", kind="researcher"),
        _launch("developer[test_preflight]", "launched", kind="preflight"),
    )
    assert progress_lines(tmp_path) == [
        (
            "arm X: Solutions-Architect · live: architect_design, developer[test_preflight], "
            "2 researchers"
        )
    ]


def test_a_run_without_an_arm_x_trial_has_no_progress(tmp_path: Path) -> None:
    assert progress_lines(tmp_path) == []
    (tmp_path / "aa-runs").mkdir()
    assert progress_lines(tmp_path) == []
    _trial(tmp_path, name="task-x-1")
    _trial(tmp_path, "prompt.md", name="task-x-2")
    assert progress_lines(tmp_path) == [
        "arm X trial 1: Harness preflight",
        "arm X trial 2: Business Agent",
    ]


def test_progress_never_raises(tmp_path: Path, monkeypatch: Any) -> None:
    _trial(tmp_path, "prompt.md")

    def broken(directory: Path) -> str:
        raise OSError("gone")

    monkeypatch.setattr(run_progress, "stage_of", broken)
    assert progress_lines(tmp_path) == []


def test_the_status_answer_of_a_running_flow_carries_progress(tmp_path: Path) -> None:
    _trial(tmp_path / "runs" / "run-1", "prompt.md")
    running = {"state": "running", "kind": "abx", "run_id": "run-1"}
    assert progress_of(running, tmp_path / "runs") == ["arm X: Business Agent"]
    assert progress_of({**running, "state": "completed"}, tmp_path / "runs") == []
    assert progress_of({**running, "kind": "run"}, tmp_path / "runs") == []
    assert progress_of({"state": "running", "kind": "abx"}, tmp_path / "runs") == []


def _waited(answers: list[dict[str, Any]], times: list[float]) -> list[str]:
    printed: list[str] = []
    client._wait(
        lambda payload, session_id: answers.pop(0),
        "aa-1",
        0.0,
        printed.append,
        lambda s: None,
        clock=lambda: times.pop(0),
    )
    return printed


def test_each_wait_line_starts_with_the_time_and_the_elapsed_time() -> None:
    start = 1795411200.0  # 05:20:00 UTC
    printed = _waited(
        [
            {"state": "running", "stage": "task t"},
            {"state": "running", "stage": "task t"},
            {"state": "completed"},
        ],
        [start, start + 30, start + 754, start + 3725],
    )
    assert printed == [
        "05:20:30 +30 s running (task t)",
        "05:32:34 +12:34 running (task t)",
        "06:22:05 +1:02:05 completed",
    ]


def test_the_wait_line_ends_with_the_progress() -> None:
    start = 1795411200.0
    printed = _waited(
        [
            {"state": "running", "stage": "task t", "progress": ["arm X: Business Agent"]},
            {"state": "failed", "halt_reason": "harness_exit_1", "progress": []},
        ],
        [start, start + 60, start + 90],
    )
    assert printed == [
        "05:21:00 +01:00 running (task t) — arm X: Business Agent",
        "05:21:30 +01:30 failed",
        "halt_reason: harness_exit_1",
    ]
