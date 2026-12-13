"""`flow_facts` gaps - a field is filled from the record that holds it, or `x.not_applicable`
says why it cannot be.

In-process roles: `x.integration` reads the report the journal reads. AgentCore: `landed[*]`
carries agent, bytes and how; `materialised` / `published` the story; `artifacts` the
`launches.jsonl`; the arms `finished_at`; and there is a storage tally. Both: counters of refusals
by rule, `ln -s`, tree-mutating git and read timeouts, `tool_errors` by kind, and a null
`x.surefire` / `x.containers` says that it is not applicable.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autonomous_agent.harness.flow_facts import (
    ARTIFACTS,
    _arms,
    _artifacts,
    _integration,
    _not_applicable,
    _storage,
    _trace,
)

HEX = "0123456789abcdef0123456789abcdef"


def _jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _events(x_dir: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (x_dir / "trace.jsonl").read_text().splitlines()]


# --- in-process integration ---------------------------------------------------------------------------


def test_the_in_process_integration_reads_the_record_and_the_headline(tmp_path: Path) -> None:
    x_dir = tmp_path / "task-x-1"
    _jsonl(
        x_dir / "trace.jsonl",
        [
            {
                "node": "tool",
                "phase": "attempt",
                "role": "developer[integration]",
                "seq": 1,
                "tool": "sandbox_shell",
                "args": {"command": "npm test"},
            },
            {"node": "test_repairs", "phase": "done", "integration_report": "present"},
        ],
    )
    (x_dir / "status.md").write_text(
        "# Run status — `task-x-1`\n\n**Mode:** implemented · **Build:** failed (compiled) · "
        "**Tests passed:** 12 · **Tests failed:** 3 (3 at baseline, 0 new)\n",
        encoding="utf-8",
    )
    facts = _integration(x_dir, _events(x_dir))
    assert facts is not None
    assert facts["report_present"] is True
    assert facts["build_ok"] is False and facts["compiled"] is True
    assert facts["tests_passed"] == 12 and facts["tests_failed"] == 3
    assert facts["source"] == "trace.jsonl + status.md"
    assert len(facts["commands"]) == 1


def test_the_in_process_integration_without_a_record_claims_nothing(tmp_path: Path) -> None:
    x_dir = tmp_path / "task-x-1"
    _jsonl(
        x_dir / "trace.jsonl",
        [{"node": "model", "phase": "call", "role": "developer[integration]"}],
    )
    facts = _integration(x_dir, _events(x_dir))
    assert facts is not None and facts["report_present"] is False
    assert facts["build_ok"] is None and facts["tests_failed"] is None
    assert facts["source"] == "trace.jsonl"


# --- not applicable -----------------------------------------------------------------------------------


def test_not_applicable_names_the_fields_and_the_reasons(tmp_path: Path) -> None:
    x_dir = tmp_path / "task-x-1"
    x_dir.mkdir()
    notes = _not_applicable(x_dir, {"containers": None, "surefire": None}, "node")
    assert "in-process" in notes["containers"]
    assert "node" in notes["surefire"]
    # A docker Maven run with its record and its worktree spans: nothing to explain.
    _jsonl(x_dir / "containers.jsonl", [{"name": "c", "status": "launched", "at": 1.0}])
    assert (
        _not_applicable(x_dir, {"containers": {"c": {}}, "surefire": {"reason": None}}, "maven")
        == {}
    )


def test_launches_jsonl_is_an_artifact(tmp_path: Path) -> None:
    x_dir = tmp_path / "task-x-1"
    _jsonl(x_dir / "launches.jsonl", [{"name": "s", "status": "launched", "at": 1.0}])
    assert "launches.jsonl" in ARTIFACTS and "containers.jsonl" in ARTIFACTS
    artifacts = _artifacts(x_dir)
    assert artifacts["launches.jsonl"]["size"] > 0 and artifacts["containers.jsonl"] is None


# --- arms ---------------------------------------------------------------------------------------------


def test_an_arms_finished_at_is_read_from_the_orchestration_record(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    _jsonl(run_dir / "trials.jsonl", [{"arm": "a", "trial": 1, "status": "ok"}])
    (run_dir / "orchestration.json").write_text(
        json.dumps({"arms": {"a": {"started_at": 1794292487.0, "finished_at": 1794295679.5}}}),
        encoding="utf-8",
    )
    arms = _arms(run_dir)
    assert arms is not None and arms["a"]["finished_at"].startswith("2026-11-10T07:27:59")
    # A row's own value wins; no record, no value.
    _jsonl(run_dir / "trials.jsonl", [{"arm": "a", "finished_at": "kept"}, {"arm": "b"}])
    arms = _arms(run_dir)
    assert (
        arms is not None and arms["a"]["finished_at"] == "kept" and arms["b"]["finished_at"] is None
    )


# --- AgentCore storage --------------------------------------------------------------------------------


def test_storage_entries_name_their_agent_story_bytes_and_how(tmp_path: Path) -> None:
    x_dir = tmp_path / "task-x-1"
    session = f"syn-child-S-1-1-{HEX}"
    _jsonl(
        x_dir / "launches.jsonl",
        [{"name": session, "label": "developer[S-1]", "status": "launched", "at": 1.0}],
    )
    agent = x_dir / "agents" / "child-S-1-1"
    agent.mkdir(parents=True)
    (agent / "launch.json").write_text(json.dumps({"launch_id": session}), encoding="utf-8")
    own = [
        {
            "node": "efs",
            "phase": "materialised",
            "role": "developer[S-1]",
            "path": "/w/child-S-1-1",
            "files": 10,
            "bytes": 1000,
            "seconds": 1.5,
        },
        {
            "node": "efs",
            "phase": "published",
            "role": "developer[S-1]",
            "how": "patch",
            "destination": "/r/agents/child-S-1-1/story.patch",
            "files": 2,
            "bytes": 300,
            "seconds": 0.5,
        },
    ]
    _jsonl(agent / "trace.jsonl", own)
    _jsonl(
        x_dir / "trace.jsonl",
        [
            *[dict(e, container=session, run_seq=i) for i, e in enumerate(own)],
            {
                "node": "efs",
                "phase": "landed",
                "role": "developer[S-1]",
                "story": "S-1",
                "patch": "/r/agents/child-S-1-1/story.patch",
                "applied": True,
                "files": 2,
            },
        ],
    )
    storage = _storage(x_dir, {"storage_policy": "local-first"})
    assert storage is not None
    (materialised,), (published,), (landed,) = (
        storage["materialised"],
        storage["published"],
        storage["landed"],
    )
    assert materialised["agent"] == published["agent"] == landed["agent"] == "child-S-1-1"
    assert materialised["story"] == published["story"] == "S-1"
    assert landed["bytes"] == 300 and landed["how"] == "patch"
    assert storage["tally"] == {
        "materialised": {"count": 1, "files": 10, "bytes": 1000, "seconds": 1.5},
        "published": {"count": 1, "files": 2, "bytes": 300, "seconds": 0.5},
        "landed": {"count": 1, "files": 2, "bytes": 300, "seconds": None},
    }
    notes = _not_applicable(x_dir, {"containers": {}, "surefire": {}, "storage": storage}, "maven")
    assert "landed" in notes["storage.landed[*].seconds"]


# --- counters -----------------------------------------------------------------------------------------


def test_the_trace_counts_refusals_by_rule_and_tool_errors_by_kind(tmp_path: Path) -> None:
    x_dir = tmp_path / "task-x-1"

    def refused(rule: str | None, command: str) -> dict[str, Any]:
        return {
            "node": "guardrail",
            "phase": "refused",
            "role": "developer[S-1]",
            "tool": "sandbox_shell",
            "command": command,
            "rule": rule,
        }

    def result(tool: str, ok: bool) -> dict[str, Any]:
        return {"node": "tool", "phase": "result", "role": "developer[S-1]", "tool": tool, "ok": ok}

    def attempt(command: str) -> dict[str, Any]:
        return {
            "node": "tool",
            "phase": "attempt",
            "role": "developer[S-1]",
            "tool": "sandbox_shell",
            "args": {"command": command},
        }

    _jsonl(
        x_dir / "trace.jsonl",
        [
            refused("git", "git stash"),
            refused("git", "git checkout ."),
            refused("scope", "npm ci"),
            refused(None, "create"),
            attempt("ln -s /cache/node_modules node_modules"),
            attempt("ls && ln -sfn a b"),
            attempt("echo ln -sweet"),
            result("sandbox_shell", False),
            result("sandbox_shell", True),
            result("sandbox_file_editor", False),
            result("file_editor", False),
            result("search_code", False),
            result("StoryDetails", False),
            result("made_up_tool", False),
            {
                "node": "model",
                "phase": "retry",
                "role": "business",
                "error": "ReadTimeoutError: Read timeout on endpoint URL",
            },
            {"node": "model", "phase": "retry", "role": "business", "error": "ThrottlingException"},
        ],
    )
    trace = _trace(x_dir)
    assert trace is not None
    assert trace["refused_by_rule"] == {"git": 2, "scope": 1, "none": 1}
    assert trace["tree_mutating_git"] == 2
    assert trace["ln_s"] == 2
    assert trace["read_timeouts"] == 1
    assert trace["tool_errors"]["count"] == 6
    assert trace["tool_errors"]["by_kind"] == {
        "shell": 1,
        "file_editor": 2,
        "lorekeeper": 1,
        "output": 1,
        "other": 1,
    }
