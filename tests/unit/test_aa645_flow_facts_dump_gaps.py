"""Dump fields for stories, not-applicable reasons, arm sessions and editor notes.

`x.stories[*]` carries wall, tasks and verification; `x.surefire` on a local-first run and the
per-repository baseline counts carry a `not_applicable` entry when null; the agent arms' sessions
are in `x.containers` on AgentCore; `arms.x.exploration` is filled; and the editor's rewritten
answers are countable in the trace.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent.activity import EDITOR_NOTE_KEY, RoleActivityRecorder
from autonomous_agent.harness.flow_facts import _not_applicable, _trace, _x, collect
from autonomous_agent.harness.flow_gantt import arm_x_gantt, render
from autonomous_agent.ledger import read_trace
from autonomous_agent.roles.editor import (
    NOTE_CLAMP,
    NOTE_CREATE_HINT,
    NOTE_DUPLICATE_LINES,
    NOTE_LINKED_DIRECTORY,
    make_editor,
)
from autonomous_agent.roles.sandbox import LocalSandbox


def _jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _design(x_dir: Path, ids: list[str]) -> None:
    x_dir.mkdir(parents=True, exist_ok=True)
    stories = [{"id": i, "title": f"story {i}", "depends_on": []} for i in ids]
    (x_dir / "design.json").write_text(json.dumps({"stories": stories}), encoding="utf-8")


def _tasks(x_dir: Path, done: dict[str, list[bool]]) -> None:
    tasks = [
        {"id": f"{story}/{n + 1}", "story_ids": [story], "done": flag}
        for story, flags in done.items()
        for n, flag in enumerate(flags)
    ]
    (x_dir / "tasks.json").write_text(json.dumps({"tasks": tasks}), encoding="utf-8")


def _launch(name: str, status: str, at: float, **extra: Any) -> dict[str, Any]:
    return {"name": name, "status": status, "at": at, "kind": "child", "attempt": 1, **extra}


# --- stories ------------------------------------------------------------------------------------------


def test_a_story_carries_its_wall_tasks_and_verification_from_the_sessions(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    x_dir = run_dir / "aa-runs" / "task-x-1"
    _design(x_dir, ["S-1", "S-2"])
    _tasks(x_dir, {"S-1": [True, True, False], "S-2": [True]})
    _jsonl(
        x_dir / "launches.jsonl",
        [
            _launch("child-S-1-1-aa", "launched", 100.0, story="S-1"),
            _launch("child-S-1-1-aa", "exited", 160.0, story="S-1", elapsed_s=60.0, exit_code=1),
            _launch("child-S-1-2-bb", "launched", 170.0, story="S-1", attempt=2),
            _launch("child-S-1-2-bb", "exited", 200.5, story="S-1", elapsed_s=30.5, exit_code=0),
        ],
    )
    verification = {"built": True, "tests_run": 17, "tests_failed": 1, "failing": ["a#b"]}
    for attempt, built in ((1, False), (2, True)):
        child = x_dir / "agents" / f"child-S-1-{attempt}"
        child.mkdir(parents=True)
        (child / "output.json").write_text(
            json.dumps(
                {"ok": built, "artifact": {"verification": {**verification, "built": built}}}
            )
        )
    x = _x(run_dir, x_dir)
    one, two = x["stories"]
    assert one["wall_s"] == 90.5 and one["wall_source"] == "containers"
    assert one["tasks"] == {"done": 2, "total": 3}
    assert one["verification"] == {"built": True, "tests_run": 17, "tests_failed": 1}
    # A story with no session, no timed event and no child record: null, with the reason.
    assert two["wall_s"] is None and two["wall_source"] is None
    assert two["tasks"] == {"done": 1, "total": 1} and two["verification"] is None
    assert "S-2" in x["not_applicable"]["stories[*].wall_s"]


def test_an_in_process_story_reads_its_roles_timed_events(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    x_dir = run_dir / "aa-runs" / "task-x-1"
    _design(x_dir, ["S-1"])

    def timed(node: str, phase: str, role: str, elapsed: float) -> dict[str, Any]:
        return {"node": node, "phase": phase, "role": role, "elapsed_s": elapsed}

    _jsonl(
        x_dir / "trace.jsonl",
        [
            timed("model", "call", "developer[S-1]", 10.0),
            timed("tool", "result", "developer[S-1]", 2.5),
            timed("tool", "result", "developer[S-10]", 99.0),
            timed("model", "call", "architect_design", 50.0),
        ],
    )
    (story,) = _x(run_dir, x_dir)["stories"]
    assert story["wall_s"] == 12.5 and story["wall_source"] == "trace"
    assert story["tasks"] is None and story["verification"] is None


# --- not applicable -----------------------------------------------------------------------------------


def test_a_local_first_surefire_and_the_baseline_counts_say_why_they_are_null(
    tmp_path: Path,
) -> None:
    x_dir = tmp_path / "task-x-1"
    x_dir.mkdir()
    reason = "no wt-x-1 under the run directory (local-first tree)"
    surefire = {"reason": reason, "pre_gate": None, "gate": None}
    notes = _not_applicable(x_dir, {"containers": {"c": {}}, "surefire": surefire}, "maven")
    assert notes["surefire"] == reason
    assert "arms[*].gate.baseline_tests_by_repository" not in notes
    # A baseline per touched repository is the Node gate's; only its progress lines count them.
    node = _not_applicable(x_dir, {"containers": {"c": {}}, "surefire": None}, "node")
    assert "harness.log" in node["arms[*].gate.baseline_tests_by_repository"]
    # A worktree whose spans were read: nothing to explain about surefire.
    read = {"reason": None, "pre_gate": None, "gate": {"files": 3}}
    assert "surefire" not in _not_applicable(x_dir, {"containers": {}, "surefire": read}, "maven")


# --- arm sessions and arm X's exploration -------------------------------------------------------------


def test_the_agent_arms_sessions_are_among_the_containers(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    x_dir = run_dir / "aa-runs" / "task-x-1"
    _jsonl(x_dir / "launches.jsonl", [_launch("role-business-1-cc", "launched", 100.0)])
    launch = run_dir / "launch-a-1"
    launch.mkdir(parents=True)
    (launch / "arm-exit.json").write_text(
        json.dumps(
            {
                "launch_id": "arm-a-1",
                "arm": "a",
                "trial": 1,
                "returncode": 0,
                "status": "exited",
                "started_at": 1000.0,
                "finished_at": 1600.5,
            }
        )
    )
    _jsonl(
        run_dir / "harness-activity.jsonl",
        [
            {
                "ts": "2026-11-10T11:50:49.495619+00:00",
                "actor": "harness",
                "step": "launch.a",
                "phase": "mark",
                "note": None,
                "data": {"session_id": "sess-a", "runtime_arn": "arn:synthetic:runtime/arm"},
            }
        ],
    )
    containers = _x(run_dir, x_dir)["containers"]
    arm = containers["arm-a-1"]
    assert arm["kind"] == "arm" and arm["label"] == "arm a" and arm["attempt"] == 1
    assert arm["elapsed_s"] == 600.5 and arm["exit_code"] == 0
    assert arm["launched_epoch"] == 1000.0 and arm["exited_epoch"] == 1600.5
    assert arm["session_id"] == "sess-a" and arm["runtime_arn"] == "arn:synthetic:runtime/arm"
    assert arm["source"] == "launch-a-1/arm-exit.json"
    assert "role-business-1-cc" in containers
    # The arm-X gantt stays arm X's: an arm session is neither a bar nor a named source.
    rendered = render(
        arm_x_gantt(
            {"run": {"id": "run"}, "x": {"dir": "aa-runs/task-x-1", "containers": containers}}
        )
    )
    assert "arm a" not in rendered and "arm-exit.json" not in rendered
    assert "launches.jsonl" in rendered
    # A docker run has no such record: the containers are the pipeline's alone.
    other = tmp_path / "other"
    _jsonl(other / "aa-runs" / "task-x-1" / "containers.jsonl", [_launch("c", "launched", 1.0)])
    assert list(_x(other, other / "aa-runs" / "task-x-1")["containers"]) == ["c"]


def test_arm_x_has_an_exploration_row_over_every_role(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    x_dir = run_dir / "aa-runs" / "task-x-1"
    _jsonl(run_dir / "trials.jsonl", [{"arm": "x", "trial": 1, "status": "ok", "task_id": "task"}])

    def attempt(role: str, tool: str, **args: Any) -> dict[str, Any]:
        return {"node": "tool", "phase": "attempt", "role": role, "tool": tool, "args": args}

    _jsonl(
        x_dir / "trace.jsonl",
        [
            attempt("business", "search_code", query="PayService", space_ids=["space-a"]),
            attempt("architect_design", "search_code", query="refund flow", space_ids=["space-b"]),
            attempt("developer[S-1]", "list_repositories"),
        ],
    )
    facts = collect(run_dir)
    row = facts["arms"]["x"]["exploration"]
    assert row["searches"] == 2 and row["spaces_searched"] == 2 and row["estate_listings"] == 1
    assert row["lorekeeper_calls_by_tool"] == {"search_code": 2, "list_repositories": 1}
    assert set(facts["x"]["exploration"]) == {"business", "architect_design", "developer[S-1]"}


# --- editor notes -------------------------------------------------------------------------------------


def _call(tool: Any, **arguments: Any) -> Any:
    return asyncio.run(tool(tool_context=None, **arguments))


def _text(answer: Any) -> str:
    return "".join(block["text"] for block in answer["content"])


@pytest.fixture
def editor(tmp_path: Path) -> Any:
    return make_editor(sandbox=LocalSandbox(str(tmp_path)), name="sandbox_file_editor")


def test_a_rewritten_answer_names_its_kind(editor: Any, tmp_path: Path) -> None:
    target = tmp_path / "notes.txt"
    target.write_text("\n".join(f"line {n}" for n in range(1, 11)))
    (tmp_path / "real").mkdir()
    (tmp_path / "linked").symlink_to(tmp_path / "real")

    clamped = _call(editor, command="view", path=str(target), view_range=[4, 90])
    assert clamped[EDITOR_NOTE_KEY] == NOTE_CLAMP and clamped["status"] == "success"
    assert "past the end of the file" in _text(clamped)
    listed = _call(editor, command="view", path=str(tmp_path / "linked"))
    assert listed[EDITOR_NOTE_KEY] == NOTE_LINKED_DIRECTORY and "is a directory" in _text(listed)
    with pytest.raises(ValueError) as exists:
        _call(editor, command="create", path=str(target), file_text="other")
    assert getattr(exists.value, EDITOR_NOTE_KEY) == NOTE_CREATE_HINT
    with pytest.raises(ValueError) as several:
        _call(editor, command="str_replace", path=str(target), old_str="line 1", new_str="x")
    assert getattr(several.value, EDITOR_NOTE_KEY) == NOTE_DUPLICATE_LINES
    # An answer the editor did not rewrite is the SDK's own string, and an SDK error has no note.
    plain = _call(editor, command="view", path=str(target), view_range=[4, 5])
    assert isinstance(plain, str)
    # A `view` of a missing path is a rewritten answer too (`missing_hint`); a `str_replace` there
    # is still the SDK's.
    with pytest.raises(ValueError) as absent:
        _call(
            editor,
            command="str_replace",
            path=str(tmp_path / "absent.txt"),
            old_str="a",
            new_str="b",
        )
    assert getattr(absent.value, EDITOR_NOTE_KEY, None) is None
    with pytest.raises(ValueError) as missing:
        _call(editor, command="view", path=str(tmp_path / "absent.txt"))
    assert getattr(missing.value, EDITOR_NOTE_KEY) == "missing_hint"


def test_the_recorder_copies_the_note_and_the_dump_counts_it(tmp_path: Path) -> None:
    (tmp_path / "run").mkdir()
    ledger: dict[str, Any] = {"run_dir": str(tmp_path / "run")}
    rec = RoleActivityRecorder("developer[S-1]", ledger)

    def event(result: Any, exception: Exception | None = None) -> Any:
        return SimpleNamespace(
            tool_use={"name": "sandbox_file_editor", "input": {}},
            result=result,
            exception=exception,
        )

    ok = {"status": "success", "content": [{"text": "shown"}], EDITOR_NOTE_KEY: NOTE_CLAMP}
    refused = ValueError("File already exists")
    setattr(refused, EDITOR_NOTE_KEY, NOTE_CREATE_HINT)
    rec._after_tool_call(event(ok))
    rec._after_tool_call(event({"status": "error", "content": [{"text": "Error: x"}]}, refused))
    rec._after_tool_call(event({"status": "success", "content": [{"text": "plain"}]}))
    results = [e for e in read_trace(ledger) if e.get("phase") == "result"]
    assert [e.get(EDITOR_NOTE_KEY) for e in results] == [NOTE_CLAMP, NOTE_CREATE_HINT, None]
    assert [e["ok"] for e in results] == [True, False, True]

    x_dir = tmp_path / "task-x-1"
    _jsonl(x_dir / "trace.jsonl", [*results, {**results[0]}])
    trace = _trace(x_dir)
    assert trace is not None
    assert trace["editor_notes"] == {NOTE_CLAMP: 2, NOTE_CREATE_HINT: 1}
    _jsonl(x_dir / "trace.jsonl", [results[2]])
    empty = _trace(x_dir)
    assert empty is not None and empty["editor_notes"] == {}
