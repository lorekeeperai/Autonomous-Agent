"""The documents an arm X run produced, listed at the end of the run."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from autonomous_agent.harness import run_closing
from autonomous_agent.harness.run_closing import (
    closing_lines,
    document_lines,
    pipeline_documents,
    summary_lines,
)
from extensions.agentcore import client
from extensions.agentcore.invocation_state import InvocationState


def _trial_dir(run_dir: Path, name: str = "adhoc-1-x-1", stories: tuple[str, ...] = ()) -> Path:
    directory = run_dir / "aa-runs" / name
    (directory / "design_tasks").mkdir(parents=True)
    for document in ("requirements.md", "design.md", "DESIGN_BACKLOG.md", "tasks.md", "status.md"):
        (directory / document).write_text("text", encoding="utf-8")
    for story in stories:
        (directory / "design_tasks" / f"{story}.md").write_text("text", encoding="utf-8")
    return directory


def test_the_documents_of_a_run_are_listed_by_role_in_reading_order(tmp_path: Path) -> None:
    directory = _trial_dir(tmp_path, stories=("S-1", "S-2"))
    assert pipeline_documents(directory) == [
        {"role": "Business", "path": str(directory / "requirements.md")},
        {"role": "Architect", "path": str(directory / "design.md")},
        {"role": "Architect", "path": str(directory / "DESIGN_BACKLOG.md")},
        {"role": "Architect", "path": str(directory / "design_tasks" / "S-1.md")},
        {"role": "Architect", "path": str(directory / "design_tasks" / "S-2.md")},
        {"role": "Developer", "path": str(directory / "tasks.md")},
    ]


def test_a_document_that_was_not_written_is_not_listed(tmp_path: Path) -> None:
    directory = _trial_dir(tmp_path)
    (directory / "tasks.md").unlink()
    (directory / "design.md").unlink()
    assert [Path(d["path"]).name for d in pipeline_documents(directory)] == [
        "requirements.md",
        "DESIGN_BACKLOG.md",
    ]
    assert pipeline_documents(tmp_path / "absent") == []


def test_stories_are_listed_in_numeric_order(tmp_path: Path) -> None:
    directory = _trial_dir(tmp_path, stories=("S-10", "S-2", "S-1"))
    stories = [
        Path(d["path"]).stem for d in pipeline_documents(directory) if "/design_tasks/" in d["path"]
    ]
    assert stories == ["S-1", "S-2", "S-10"]


def test_the_lines_name_role_and_full_path(tmp_path: Path) -> None:
    directory = _trial_dir(tmp_path, stories=("S-1",))
    lines = document_lines(pipeline_documents(directory))
    assert lines[0] == "arm X documents:"
    assert lines[1] == f"  Business   {directory / 'requirements.md'}"
    assert lines[-1] == f"  Developer  {directory / 'tasks.md'}"
    assert len(lines) == 6


def test_a_run_without_documents_prints_nothing() -> None:
    assert document_lines([]) == []
    assert document_lines(None) == []


def _stage(name: str, start: float | None, end: float | None) -> SimpleNamespace:
    return SimpleNamespace(name=name, start=start, end=end)


def _inventory(run_dir: Path) -> SimpleNamespace:
    recorded = "/elsewhere/aa-runs/adhoc-1-x-1"
    arm_a = SimpleNamespace(
        letter="A",
        status="ok",
        started_at=100.0,
        finished_at=130.0,
        x=None,
        bedrock_cost_usd=1.5,
        cost_usd=None,
        wall_clock_s=20.0,
    )
    arm_x = SimpleNamespace(
        letter="X",
        status="ok",
        started_at=100.0,
        finished_at=400.0,
        x=SimpleNamespace(aa_run_dir=recorded),
        bedrock_cost_usd=28.5662,
        cost_usd=None,
        wall_clock_s=250.0,
    )
    return SimpleNamespace(arms=(arm_a, arm_x), started_at=90.0, journal_end=400.0)


def _stages(x: Any, arm: Any, inventory: Any) -> list[SimpleNamespace]:
    return [
        _stage("Harness preflight", 90.0, 100.0),
        _stage("**Business Agent**", 100.0, 190.0),
        _stage("`req_gate`", 190.0, None),
        _stage("↳ `dispatch_research`", None, None),
        _stage("**Developer fan-out**", 190.0, 400.0),
    ]


def test_the_summary_gives_stage_durations_of_arm_x_and_each_arms_total_and_cost(
    tmp_path: Path,
) -> None:
    assert summary_lines(_inventory(tmp_path), _stages) == [
        "summary:",
        "  arm A: ok in 30 s, list cost $1.50",
        "  arm X stages:",
        "    Harness preflight  10 s",
        "    Business Agent     90 s",
        "    Developer fan-out  03:30 (210 s)",
        "  arm X: ok in 05:00 (300 s), list cost $28.57",
        "  total: 05:10 (310 s), list cost $30.07",
    ]


def test_a_run_without_arms_has_no_summary() -> None:
    assert summary_lines(SimpleNamespace(arms=()), _stages) == []


def test_an_arm_without_a_cost_says_so(tmp_path: Path) -> None:
    inventory = _inventory(tmp_path)
    for arm in inventory.arms:
        arm.bedrock_cost_usd = None
    lines = summary_lines(inventory, _stages)
    assert lines[1] == "  arm A: ok in 30 s, cost not recorded"
    assert lines[-1] == "  total: 05:10 (310 s), cost not recorded"


def test_the_closing_lines_are_the_summary_then_the_documents(
    tmp_path: Path, monkeypatch: Any
) -> None:
    from autonomous_agent.harness import abx_flow

    directory = _trial_dir(tmp_path)
    monkeypatch.setattr(abx_flow, "collect", lambda run_dir: _inventory(run_dir))
    monkeypatch.setattr(abx_flow, "stages", _stages)
    assert closing_lines(tmp_path) == [
        *summary_lines(_inventory(tmp_path), _stages),
        *document_lines(pipeline_documents(directory)),
    ]


def test_the_closing_lines_never_raise(tmp_path: Path, monkeypatch: Any) -> None:
    from autonomous_agent.harness import abx_flow

    def broken(run_dir: Path) -> Any:
        raise OSError("gone")

    monkeypatch.setattr(abx_flow, "collect", broken)
    assert closing_lines(tmp_path) == ["summary: not available (OSError: gone)"]
    assert run_closing.closing_lines(tmp_path / "absent") != []


def test_the_invocation_state_keeps_the_closing_lines(tmp_path: Path) -> None:
    state = InvocationState("aa-1", root=tmp_path)
    state.start("abx", {})
    state.record_closing(["summary:", "  total: 10 s, cost not recorded"])
    assert (state.read() or {})["closing"] == ["summary:", "  total: 10 s, cost not recorded"]


def test_the_client_prints_the_closing_lines_at_the_terminal_state() -> None:
    closing = ["summary:", "  arm X: ok in 10 s, list cost $1.00", "arm X documents:"]
    answers = [
        {"state": "running", "closing": closing},
        {"state": "completed", "closing": closing},
    ]
    printed: list[str] = []
    code = client._wait(
        lambda payload, session_id: answers.pop(0),
        "aa-1",
        0.0,
        printed.append,
        lambda s: None,
        clock=lambda: 0.0,
    )
    assert code == client.EXIT_OK
    assert printed == ["00:00:00 +0 s running", "00:00:00 +0 s completed", *closing]
