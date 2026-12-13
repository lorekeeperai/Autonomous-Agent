"""`autonomous_agent.harness.flow_facts` — one JSON document of a run's facts.

`collect(run_dir)` reads a run's files once. Everything here runs on a
synthetic run directory under `tmp_path` built to the recorded shapes (trials.jsonl rows, Claude
Code stream-json records, `containers.jsonl`, `trace.jsonl`, `design.json`, `DESIGN_BACKLOG.md`,
agent `output.json`s, `status.md`); the one recorded-run test goes through
`recorded_runs.pinned_run` and skips when the run is absent.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import flow_facts
from tests.harness.recorded_runs import pinned_run
from tests.unit.dump_keys import named

TASK = "demo-task"
X_DIR = f"{TASK}-x-1"
PINNED = "smoketest-contacts-limit-v2-02102026T1305"

#: Epoch seconds the synthetic run is laid out on (October 2nd 2026, 13:05:39 UTC); every file time is
#: derived from it so the ISO conversions can be asserted exactly.
T0 = 1790946339.0


def _jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _trial(arm: str, **extra: Any) -> dict[str, Any]:
    gate = {
        "ran": True,
        "compiled": True,
        "tests_total": 28,
        "baseline_failures": 17,
        "current_failures": 15,
        "regressions": [],
        "newly_passing": ["contacts.service.ContactsServiceImplTest#testCreate1"],
        "summary": "28 tests; 15 failing (baseline 17); 0 regressions, 1 newly passing",
        "no_regressions": True,
        "by_service": {"ts-contacts-service": {"tests": 28, "failures": 15}},
        "stale_modules": [],
        "stale_reports_ignored": 0,
        "moved_aside": {"modules": 1, "reports": 3},
        "findings": [],
    }
    row: dict[str, Any] = {
        "task_id": TASK,
        "arm": arm,
        "trial": 1,
        "status": "ok",
        "scored": True,
        "read_boundary": "container" if arm != "x" else "",
        "metrics": {
            "wall_clock_s": 302.6,
            "usage": {"by_role": None},
            "tool_calls": 21,
            "denied_tool_calls": 0,
            "denial_causes": {"read_block": 0, "approval": 0, "tool_failure": 0, "other": 0},
            "mcp_calls_executed": 0,
            "mcp_calls_failed": 0,
            "turns": 22,
            "stories_built": None,
            "stories_partial": None,
            "tasks_done": None,
            "tasks_planned": None,
        },
        "score": {
            "recall": 1.0,
            "touched": ["ts-contacts-service", "ts-ui-dashboard"],
            "overreach": ["ts-ui-dashboard"],
            "detail": {"gate": gate},
        },
        "tool_usage": {
            "server_status": {"aws-mcp": "connected"},
            "lorekeeper_first": None,
            "hook_injections": 0,
        },
        "outside_reach": 0,
        "bedrock_cost_usd": 1.7366,
        "preflight_failed_tests": 17,
        "baseline_repairs": {
            "related": ["contacts.service.ContactsServiceImplTest#testCreate1"],
            "unrelated": [],
            "incidental": [],
            "declared": [{"test": "ContactsServiceImplTest#testCreate1"}],
            "build_files": ["pom.xml"],
            "source": "gate",
        },
        "complete": None,
    }
    row.update(extra)
    return row


def _stream_records() -> list[dict[str, Any]]:
    sid = "sess-1"
    return [
        {
            "type": "system",
            "subtype": "init",
            "cwd": "/workspace",
            "session_id": sid,
            "tools": ["Bash", "Edit", "Read"],
            "mcp_servers": [{"name": "aws-mcp", "status": "connected"}],
            "model": "us.anthropic.claude-fable-5-1",
            "claude_code_version": "2.1.282",
        },
        {
            "type": "assistant",
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "Bash",
                        "input": {
                            "command": "cd /workspace && mvn -pl ts-contacts-service test "
                            + "x" * 120,
                            "description": "run the module's tests",
                        },
                    }
                ],
            },
            "session_id": sid,
            "timestamp": "2026-10-02T13:06:17.671Z",
        },
        {
            "type": "user",
            "message": {
                "role": "user",
                "content": [
                    {
                        "tool_use_id": "toolu_1",
                        "type": "tool_result",
                        "content": "BUILD FAILURE",
                        "is_error": True,
                    }
                ],
            },
            "session_id": sid,
            "timestamp": "2026-10-02T13:07:02.100Z",
        },
        {
            "type": "assistant",
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": "PREFLIGHT_FAILED_TESTS: 17 — ContactsServiceImplTest#testCreate1, "
                        "ContactsServiceImplTest#testCreate2\nworking on it",
                    },
                    {
                        "type": "tool_use",
                        "id": "toolu_2",
                        "name": "Edit",
                        "input": {
                            "file_path": "ts-contacts-service/src/main/java/contacts/service/"
                            "ContactsServiceImpl.java",
                            "old_string": "a",
                            "new_string": "b",
                        },
                    },
                ],
            },
            "session_id": sid,
            "timestamp": "2026-10-02T13:08:00.000Z",
        },
        {
            "type": "user",
            "message": {
                "role": "user",
                "content": [
                    {
                        "tool_use_id": "toolu_2",
                        "type": "tool_result",
                        "content": "edited",
                        "is_error": False,
                    }
                ],
            },
            "session_id": sid,
            "timestamp": "2026-10-02T13:08:00.500Z",
        },
        {
            "type": "assistant",
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": "REPAIRED_TEST: ContactsServiceImplTest#testCreate1 — related to "
                        "ContactsServiceImpl.java: it stubs the duplicate finder\nDone.",
                    }
                ],
            },
            "session_id": sid,
            "timestamp": "2026-10-02T13:10:11.000Z",
        },
        {
            "type": "result",
            "subtype": "success",
            "duration_ms": 293409,
            "duration_api_ms": 264003,
            "is_error": False,
            "num_turns": 22,
            "stop_reason": "end_turn",
            "total_cost_usd": 1.578687,
            "result": "Done. REPAIRED_TEST: ContactsServiceImplTest#testCreate1 — related to "
            "ContactsServiceImpl.java: it stubs the duplicate finder",
            "session_id": sid,
        },
    ]


def _container_rows() -> list[dict[str, Any]]:
    prefix = f"aa-{X_DIR}-"

    def row(short: str, kind: str, role: str, label: str, **kw: Any) -> dict[str, Any]:
        base: dict[str, Any] = {
            "name": prefix + short,
            "kind": kind,
            "role": role,
            "label": label,
            "story": kw.pop("story", None),
            "job": kw.pop("job", None),
            "attempt": kw.pop("attempt", 1),
            "image": f"aa-{role}:2026-09",
        }
        base.update(kw)
        return base

    launched = {"status": "launched", "exit_code": None, "elapsed_s": 0.0}
    return [
        row("role-business-1", "role", "business", "business", at=T0 + 43, **launched),
        row(
            "researcher-business-1-1",
            "researcher",
            "business",
            "business[research-1.1]",
            job=1,
            at=T0 + 84,
            **launched,
        ),
        row(
            "researcher-business-1-1",
            "researcher",
            "business",
            "business[research-1.1]",
            job=1,
            at=T0 + 207,
            status="exited",
            exit_code=0,
            elapsed_s=123.2,
            stderr_tail="INFO lorekeeper.mcp_server.server: Transport closed, shutting down",
        ),
        row(
            "role-business-1",
            "role",
            "business",
            "business",
            at=T0 + 370,
            status="exited",
            exit_code=0,
            elapsed_s=327.4,
        ),
        row(
            "child-S-1-1",
            "child",
            "developer",
            "developer[S-1]",
            story="S-1",
            at=T0 + 633,
            **launched,
        ),
        row(
            "child-S-1-1",
            "child",
            "developer",
            "developer[S-1]",
            story="S-1",
            at=T0 + 1050,
            status="exited",
            exit_code=0,
            elapsed_s=416.9,
        ),
        row(
            "role-integration-1",
            "role",
            "developer",
            "developer[integration]",
            at=T0 + 1273,
            **launched,
        ),
        row(
            "role-integration-1",
            "role",
            "developer",
            "developer[integration]",
            at=T0 + 2029,
            status="exited",
            exit_code=0,
            elapsed_s=755.9,
        ),
    ]


def _trace_events(integration_role: str = "developer[integration]") -> list[dict[str, Any]]:
    child = "developer[S-1]"
    return [
        {
            "node": "agent",
            "phase": "mcp",
            "role": "business",
            "servers": {"lorekeeper": {"tools": 11}},
        },
        {"node": "model", "phase": "call", "role": "business", "stop_reason": "tool_use"},
        {"node": "model", "phase": "call", "role": "business", "stop_reason": "end_turn"},
        {
            "node": "model",
            "phase": "context",
            "role": "business",
            "call": 1,
            "context_tokens": 1971,
        },
        {"node": "research", "phase": "dispatch", "role": "business", "dispatch": 1, "jobs": 1},
        {
            "node": "research",
            "phase": "job",
            "role": "business",
            "dispatch": 1,
            "job": 1,
            "of": 1,
            "label": "business[research-1.1]",
            "status": "done",
            "attempts": 1,
            "elapsed_s": 80.1,
        },
        {
            "node": "research",
            "phase": "done",
            "role": "business",
            "jobs": 1,
            "done": 1,
            "failed": 0,
        },
        {
            "node": "test_preflight",
            "phase": "started",
            "role": "developer[test_preflight]",
            "timeout_s": 1800,
        },
        {
            "node": "test_preflight",
            "phase": "done",
            "role": "developer[test_preflight]",
            "failed": 212,
            "tests": ["a.ATest#t1", "a.ATest#t2"],
            "tests_total": 607,
            "source": "surefire",
            "elapsed_s": 508.7,
        },
        {
            "node": "segment_schedule",
            "phase": "schedule",
            "role": "architect_design",
            "batches": 1,
            "width": 10,
            "waves": [[1]],
        },
        {
            "node": "segment",
            "phase": "exit",
            "role": "architect_design",
            "segment": 1,
            "of": 1,
            "items": ["S-1"],
            "wave": 1,
            "context_tokens": 271074,
            "output_tokens": 4660,
        },
        {
            "node": "segment",
            "phase": "reconciled",
            "role": "architect_design",
            "ticks_from_sketch": ["3", "4"],
            "detail_disagreed": ["3", "4"],
            "supplied": [],
            "dropped": [],
        },
        {
            "node": "design_gate",
            "phase": "dependencies",
            "edges": 1,
            "backed": 1,
            "unbacked": [],
            "widest_without_unbacked": 1,
            "skipped": 0,
        },
        {
            "node": "tool",
            "phase": "attempt",
            "role": child,
            "seq": 1,
            "tool": "PlanSketch",
            "args": {},
        },
        {
            "node": "tool",
            "phase": "result",
            "role": child,
            "seq": 1,
            "tool": "PlanSketch",
            "ok": True,
        },
        {
            "node": "tool",
            "phase": "attempt",
            "role": child,
            "seq": 2,
            "tool": "sandbox_shell",
            "args": {"command": "cd /workspace && mvn -o -pl ts-contacts-service test"},
        },
        {
            "node": "tool",
            "phase": "result",
            "role": child,
            "seq": 2,
            "tool": "sandbox_shell",
            "ok": True,
        },
        {
            "node": "tool",
            "phase": "attempt",
            "role": child,
            "seq": 3,
            "tool": "sandbox_shell",
            "args": {"command": "ls /workspace/ts-contacts-service"},
        },
        {
            "node": "tool",
            "phase": "result",
            "role": child,
            "seq": 3,
            "tool": "sandbox_shell",
            "ok": False,
            "error": "no such directory",
        },
        {
            "node": "build_lock",
            "phase": "waited",
            "role": child,
            "waited_s": 12.5,
            "command": "mvn -o -pl ts-contacts-service test",
            "seq": 2,
        },
        {
            "node": "guardrail",
            "phase": "refused",
            "role": child,
            "seq": 4,
            "tool": "sandbox_shell",
            "command": "git stash",
            "sub": "stash",
            "path": None,
            "count": 1,
            "of": 3,
            "hard": False,
            "cause": "GuardrailViolation",
        },
        {
            "node": "agent",
            "phase": "reask",
            "role": child,
            "stop_reason": "end_turn",
            "had_text": True,
            "reask_round": 1,
            "rescued": True,
            "reask_stop_reason": "tool_use",
        },
        {
            "node": "model",
            "phase": "retry",
            "role": child,
            "attempt": 1,
            "of": 6,
            "classification": "unclear",
            "error": "ReadTimeoutError: Read timeout on endpoint URL",
        },
        {"node": "history", "phase": "malformed", "role": child, "count": 1},
        {"node": "model", "phase": "call", "role": child, "stop_reason": "tool_use"},
        {"node": "model", "phase": "call", "role": child, "stop_reason": "content_filtered"},
        {"node": "model", "phase": "context", "role": child, "call": 2, "context_tokens": 20267},
        {
            "node": "tool",
            "phase": "attempt",
            "role": integration_role,
            "seq": 1,
            "tool": "sandbox_shell",
            "args": {"command": "cd /workspace && mvn -o -fae test > /tmp/mvn.log 2>&1; echo $?"},
        },
        {
            "node": "tool",
            "phase": "result",
            "role": integration_role,
            "seq": 1,
            "tool": "sandbox_shell",
            "ok": True,
        },
        {"node": "model", "phase": "call", "role": integration_role, "stop_reason": "end_turn"},
        {
            "node": "integration",
            "phase": "unfinished",
            "role": integration_role,
            "error": "boom",
            "cause": "RuntimeError",
        },
    ]


def _design() -> dict[str, Any]:
    return {
        "markdown": "# Design",
        "stories": [
            {
                "id": "S-1",
                "title": "Enforce the five-contact limit",
                "priority": "P1",
                "depends_on": [],
                "effort": "~1h",
                "writes_under": ["ts-contacts-service/src/main/java/a.java"],
            },
            {
                "id": "S-2",
                "title": "Pin the admin path",
                "priority": "P2",
                "depends_on": ["S-1"],
                "effort": "~45m",
                "writes_under": ["ts-contacts-service/src/test/java/b.java"],
            },
        ],
    }


BACKLOG = f"""# Design backlog — run `{X_DIR}`

- Design: `design.md` · Scope: every story · Stories: 2 · Waves: 2 (widest 1)
- Dependencies: 1 declared · 0 unbacked
- Status: not-started 0 · started 1 · done 1 · not-built 0 · error 0

| ID | Task | Description | Priority | Dependencies | Effort | Status | Date | Comment |
|---:|------|-------------|:--------:|--------------|:------:|--------|------|---------|
| S-1 | [S-1](design_tasks/S-1.md) | Enforce the five-contact limit | P1 | — | ~1h | done | 02/10/2026 13:23 | 5/5 tasks ticked · 3 files · built ✓ · 13 repaired |
| S-2 | [S-2](design_tasks/S-2.md) | Pin the admin path | P2 | ~~S-1~~ | ~45m | started | 02/10/2026 13:24 | — |
"""

STATUS_MD = f"""# Run status — `{X_DIR}`

**Mode:** implemented · **Build:** failed (compiled) · **Tests passed:** 423 · **Tests failed:** 0

**Delivery:** complete — 2 of 2 stories, 11 of 11 tasks · 1 deviation

**Story verification:** 2 of 2 stories built and tested by their Developers · 13 repairs declared by children

PREFLIGHT_FAILED_TESTS: 212 — a.ATest#t1, a.ATest#t2

**Baseline repairs:** 13 related · 0 unrelated · 0 incidental — 199 of the 212 pre-existing failures still fail.

## Documents
"""


def _child_output() -> dict[str, Any]:
    return {
        "ok": True,
        "model": "us.anthropic.claude-fable-5-1",
        "failure": None,
        "artifact": {
            "markdown": "# Plan",
            "tasks": [{"id": "1", "done": True}, {"id": "2", "done": True}],
            "implemented": ["1", "2"],
            "implementation": {
                "files_modified": ["a.java"],
                "repaired_tests": [
                    {
                        "test": "contacts.service.ContactsServiceImplTest#testCreate1",
                        "related_file": "a.java",
                        "reason": "covers create",
                    }
                ],
            },
            "unfinished": [],
            "deviations": [{"design_said": "x", "built": "y"}],
            "verification": {
                "built": True,
                "tests_run": 20,
                "tests_failed": 0,
                "failing": [],
                "repaired": [{"test": "contacts.service.ContactsServiceImplTest#testCreate1"}],
            },
        },
    }


def _integration_output() -> dict[str, Any]:
    return {
        "ok": True,
        "model": "us.anthropic.claude-fable-5-1",
        "failure": None,
        "artifact": {
            "build_ok": False,
            "compiled": True,
            "workspace_present": True,
            "tests_passed": 423,
            "tests_failed": 1,
            "failures": [{"test": "a.ATest#t1", "attribution": "pre-existing"}],
            "baseline_failing": ["a.ATest#t1", "a.ATest#t2"],
            "repaired_tests": ["contacts.service.ContactsServiceImplTest#testCreate1"],
            "status_markdown": "## Integration pass",
            "did_not_finish": None,
        },
    }


def _activity_rows() -> list[dict[str, Any]]:
    return [
        {
            "ts": "2026-10-02T13:04:00.000000+00:00",
            "actor": "agent",
            "step": "credentials",
            "phase": "start",
        },
        {
            "ts": "2026-10-02T13:04:30.000000+00:00",
            "actor": "agent",
            "step": "credentials",
            "phase": "end",
        },
        {
            "ts": "2026-10-02T13:05:40.000000+00:00",
            "actor": "harness",
            "step": "arm.a",
            "phase": "start",
            "data": {"task": TASK},
        },
    ]


def _set_mtime(path: Path, when: float) -> None:
    os.utime(path, (when, when))


# The block `abx_benchmark` records in run-meta, read back as `meta.role_settings`.
ROLE_SETTINGS = {
    "business": {"effort": "", "max_tokens": 80000, "read_timeout": 1454},
    "architect_design": {"effort": "medium", "max_tokens": 80000, "read_timeout": 1454},
    "developer": {"effort": "", "max_tokens": 80000, "read_timeout": 1454},
    "child_context_clear_at": 100000,
    "child_context_keep_turns": 8,
}


def synthetic_run(root: Path, *, integration_dir: str = "role-integration-1") -> Path:
    """A run directory in the recorded shapes, laid out on `T0`."""
    run = root / "smoketest-demo-task-02102026T1305"
    x = run / "aa-runs" / X_DIR
    (x / "agents" / "child-S-1-1").mkdir(parents=True)
    (x / "agents" / integration_dir).mkdir(parents=True)
    (x / "shared" / "design").mkdir(parents=True)

    (run / "run-meta.json").write_text(
        json.dumps(
            {
                "started_at": T0,
                "task": TASK,
                "arms": ["a", "b", "x"],
                "pinned_sha": "313886e99befb94be6cd45f085c98e0019f59829",
                "store_probe_attempts": 1,
                "model": "us.anthropic.claude-fable-5-1",
                "timeouts": {"a": 5400, "b": 5400, "x": 9000},
                "read_boundary": "container",
                "store_probe": "ok",
                "role_settings": ROLE_SETTINGS,
            }
        ),
        encoding="utf-8",
    )
    _jsonl(
        run / "trials.jsonl",
        [
            _trial("a"),
            _trial("b", bedrock_cost_usd=3.2644),
            _trial(
                "x",
                sandbox="contained",
                bedrock_cost_usd=16.8503,
                complete=True,
                metrics={
                    "wall_clock_s": 2003.0,
                    "usage": {"by_role": {"business": {"output_tokens": 11353}}},
                    "tool_calls": 261,
                    "denied_tool_calls": 0,
                    "denial_causes": None,
                    "mcp_calls_executed": 137,
                    "mcp_calls_failed": 0,
                    "turns": 130,
                    "stories_built": 2,
                    "stories_partial": 0,
                    "tasks_done": 11,
                    "tasks_planned": 11,
                },
            ),
        ],
    )
    _jsonl(run / "stream-a-1.jsonl", _stream_records())
    (run / "diff-a-1.patch").write_text(
        "diff --git a/pom.xml b/pom.xml\n--- a/pom.xml\n+++ b/pom.xml\n@@ -1 +1 @@\n-a\n+b\n"
        "diff --git a/ts-contacts-service/src/main/java/A.java b/ts-contacts-service/src/main/java/A.java\n"
        "--- a/ts-contacts-service/src/main/java/A.java\n+++ b/ts-contacts-service/src/main/java/A.java\n",
        encoding="utf-8",
    )
    (run / "diff-x-1.patch").write_text(
        "diff --git a/pom.xml b/pom.xml\n--- a/pom.xml\n+++ b/pom.xml\n", encoding="utf-8"
    )
    _jsonl(run / "harness-activity.jsonl", _activity_rows())

    _jsonl(x / "containers.jsonl", _container_rows())
    _jsonl(x / "trace.jsonl", _trace_events())
    (x / "design.json").write_text(json.dumps(_design()), encoding="utf-8")
    (x / "DESIGN_BACKLOG.md").write_text(BACKLOG, encoding="utf-8")
    (x / "status.md").write_text(STATUS_MD, encoding="utf-8")
    (x / "prompt.md").write_text("# Prompt\n", encoding="utf-8")
    (x / "requirements.json").write_text("{}", encoding="utf-8")
    (x / "tasks.json").write_text("{}", encoding="utf-8")
    (x / "shared" / "design" / "S-1.md").write_text("# S-1\n", encoding="utf-8")
    (x / "agents" / "child-S-1-1" / "output.json").write_text(
        json.dumps(_child_output()), encoding="utf-8"
    )
    (x / "agents" / integration_dir / "output.json").write_text(
        json.dumps(_integration_output()), encoding="utf-8"
    )
    for name, offset in (
        ("prompt.md", 1),
        ("requirements.json", 371),
        ("design.json", 632),
        ("DESIGN_BACKLOG.md", 633),
        ("tasks.json", 1272),
        ("status.md", 2030),
    ):
        _set_mtime(x / name, T0 + offset)
    _set_mtime(x / "shared" / "design" / "S-1.md", T0 + 632)

    reports = run / "wt-x-1" / "ts-contacts-service" / "target" / "surefire-reports.pre-gate"
    reports.mkdir(parents=True)
    first = reports / "TEST-contacts.service.ContactsServiceImplTest.xml"
    second = reports / "TEST-contacts.controller.ContactsControllerTest.xml"
    first.write_text("<testsuite/>", encoding="utf-8")
    second.write_text("<testsuite/>", encoding="utf-8")
    _set_mtime(first, T0 + 1500)
    _set_mtime(second, T0 + 1900)
    return run


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    return synthetic_run(tmp_path)


def _iso(epoch: float) -> str:
    value = flow_facts.iso(epoch)
    assert value is not None
    return value


def test_collect_returns_every_key_of_the_spec_on_a_synthetic_run(run_dir: Path) -> None:
    facts = flow_facts.collect(run_dir)

    assert set(facts) == {"run", "meta", "arms", "x", "activity"}
    # The document is JSON under the CLI's own serialiser.
    json.loads(json.dumps(facts, indent=1, default=str))

    run = facts["run"]
    assert run["id"] == run_dir.name
    assert run["task"] == TASK
    assert run["x_dir"] == f"aa-runs/{X_DIR}"

    meta = facts["meta"]
    assert meta["started_at"] == "2026-10-02T13:05:39+00:00"
    assert meta["started_at_epoch"] == T0
    assert meta["store_probe_attempts"] == 1
    assert meta["task"] == TASK
    assert meta["arms"] == ["a", "b", "x"]
    assert meta["pinned_sha"].startswith("313886e")
    assert meta["model"] == "us.anthropic.claude-fable-5-1"
    assert meta["timeouts"] == {"a": 5400, "b": 5400, "x": 9000}
    # What the harness resolved before the first trial, verbatim from run-meta.
    assert meta["role_settings"] == ROLE_SETTINGS
    assert meta["role_settings"]["architect_design"]["effort"] == "medium"

    arms = facts["arms"]
    assert set(arms) == {"a", "b", "x"}
    a = arms["a"]
    for key in (
        "status",
        "wall_clock_s",
        "bedrock_cost_usd",
        "recall",
        "touched",
        "overreach",
        "gate",
        "baseline_repairs",
        "denied_tool_calls",
        "denial_causes",
        "read_boundary",
        "outside_reach",
        "turns",
        "tool_calls",
        "mcp_calls_executed",
        "mcp_calls_failed",
        "server_status",
        "lorekeeper_first",
        "usage_by_role",
        "finished_at",
        "diff_files",
        "stream",
    ):
        assert key in a, key
    assert a["status"] == "ok"
    assert a["wall_clock_s"] == 302.6
    assert a["bedrock_cost_usd"] == 1.7366
    assert a["recall"] == 1.0
    assert a["touched"] == ["ts-contacts-service", "ts-ui-dashboard"]
    assert a["overreach"] == ["ts-ui-dashboard"]
    gate = a["gate"]
    for key in (
        "summary",
        "by_service",
        "newly_passing",
        "regressions",
        "baseline_failures",
        "current_failures",
        "moved_aside",
        "stale_reports_ignored",
    ):
        assert key in gate, key
    assert gate["summary"].startswith("28 tests")
    assert gate["moved_aside"] == {"modules": 1, "reports": 3}
    assert a["baseline_repairs"]["source"] == "gate"
    assert a["baseline_repairs"]["counts"] == {
        "related": 1,
        "unrelated": 0,
        "incidental": 0,
        "declared": 1,
        "build_files": 1,
    }
    assert a["denial_causes"]["read_block"] == 0
    assert a["read_boundary"] == "container"
    assert a["turns"] == 22 and a["tool_calls"] == 21
    assert a["server_status"] == {"aws-mcp": "connected"}
    assert a["finished_at"] is None
    assert a["diff_files"] == ["pom.xml", "ts-contacts-service/src/main/java/A.java"]

    stream = a["stream"]
    assert stream["init"]["model"] == "us.anthropic.claude-fable-5-1"
    assert stream["init"]["mcp_servers"] == {"aws-mcp": "connected"}
    assert stream["first_ts"] == "2026-10-02T13:06:17.671Z"
    assert stream["last_ts"] == "2026-10-02T13:10:11.000Z"
    timeline = stream["timeline"]
    assert [t["tool"] for t in timeline] == ["Bash", "Edit"]
    assert timeline[0]["ts"] == "2026-10-02T13:06:17.671Z"
    assert timeline[0]["head"].startswith("cd /workspace && mvn -pl ts-contacts-service test")
    assert len(timeline[0]["head"]) == 90
    assert timeline[0]["result_ts"] == "2026-10-02T13:07:02.100Z"
    assert timeline[0]["is_error"] is True
    assert timeline[1]["head"].startswith("ts-contacts-service/src/main/java/contacts")
    assert timeline[1]["is_error"] is False
    assert stream["result"]["ts"] == "2026-10-02T13:10:11.000Z"
    assert stream["result"]["duration_ms"] == 293409
    assert stream["result"]["num_turns"] == 22
    assert stream["result"]["stop_reason"] == "end_turn"
    assert stream["preflight_lines"] == [
        (
            "PREFLIGHT_FAILED_TESTS: 17 — ContactsServiceImplTest#testCreate1, "
            "ContactsServiceImplTest#testCreate2"
        )
    ]
    assert stream["repaired_lines"] == [
        (
            "REPAIRED_TEST: ContactsServiceImplTest#testCreate1 — related to "
            "ContactsServiceImpl.java: it stubs the duplicate finder"
        )
    ]
    assert stream["is_error"] == 1
    assert stream["tool_uses"] == 2
    assert stream["hook_responses"] == 0
    # No stream for arm B in this fixture, no diff either: null, not an error.
    assert arms["b"]["stream"] is None
    assert arms["b"]["diff_files"] is None
    assert arms["x"]["usage_by_role"] == {"business": {"output_tokens": 11353}}
    assert arms["x"]["stories_built"] == 2 and arms["x"]["tasks_planned"] == 11
    assert arms["x"]["complete"] is True
    assert arms["x"]["diff_files"] == ["pom.xml"]

    x = facts["x"]
    assert x["dir"] == f"aa-runs/{X_DIR}"
    containers = x["containers"]
    assert set(containers) == {
        "role-business-1",
        "researcher-business-1-1",
        "child-S-1-1",
        "role-integration-1",
    }
    child = containers["child-S-1-1"]
    assert child["label"] == "developer[S-1]"
    assert child["launched"] == _iso(T0 + 633)
    assert child["exited"] == _iso(T0 + 1050)
    assert child["elapsed_s"] == 416.9
    assert child["attempt"] == 1
    assert child["exit_code"] == 0
    assert child["story"] == "S-1"
    assert containers["researcher-business-1-1"]["job"] == 1

    artifacts = x["artifacts"]
    assert artifacts["prompt.md"]["mtime"] == _iso(T0 + 1)
    assert artifacts["requirements.json"]["mtime"] == _iso(T0 + 371)
    assert artifacts["design.json"]["mtime"] == _iso(T0 + 632)
    assert artifacts["tasks.json"]["mtime"] == _iso(T0 + 1272)
    assert artifacts["status.md"]["mtime"] == _iso(T0 + 2030)
    assert artifacts["DESIGN_BACKLOG.md"]["mtime"] == _iso(T0 + 633)
    assert artifacts["HALT.md"] is None
    assert x["shared"] == {"design/S-1.md": _iso(T0 + 632)}

    trace = x["trace"]
    assert trace["events"] == len(_trace_events())
    assert trace["model_calls"] == 5
    assert trace["stop_reasons"] == {"tool_use": 2, "end_turn": 2, "content_filtered": 1}
    assert trace["model_calls_by_role"]["developer[S-1]"] == 2
    assert trace["context_peak_by_role"] == {"business": 1971, "developer[S-1]": 20267}
    assert trace["reask"]["count"] == 1
    assert trace["reask"]["events"][0] == {
        "role": "developer[S-1]",
        "had_text": True,
        "reask_round": 1,
        "rescued": True,
        "stop_reason": "end_turn",
        "reask_stop_reason": "tool_use",
    }
    assert trace["guardrail_violations"] == 1
    assert trace["refused"]["count"] == 1
    refused = trace["refused"]["events"][0]
    assert refused["role"] == "developer[S-1]"
    assert refused["command"] == "git stash"
    assert refused["sub"] == "stash"
    assert refused["count"] == 1 and refused["of"] == 3 and refused["hard"] is False
    assert trace["transcript_note"] == 0
    assert trace["body_elided"] == 0
    assert trace["content_filtered"] == 1
    assert trace["retries"]["count"] == 1
    assert trace["retries"]["events"][0]["classification"] == "unclear"
    assert trace["malformed"] == 1
    assert trace["tool_errors"]["count"] == 1
    assert trace["tool_errors"]["by_role"] == {"developer[S-1]": 1}
    assert trace["research"] == {
        "business": {"dispatches": 1, "jobs": 1, "done": 1, "failed": 0, "elapsed_s": [80.1]}
    }
    preflight = trace["test_preflight"]
    assert preflight["failed"] == 212
    assert preflight["tests_total"] == 607
    assert preflight["source"] == "surefire"
    assert preflight["elapsed_s"] == 508.7
    assert preflight["tests_listed"] == 2
    assert preflight["timeout_s"] == 1800
    assert trace["integration_unfinished"] == [
        {"role": "developer[integration]", "error": "boom", "cause": "RuntimeError", "tool": None}
    ]
    assert trace["integration_no_report"] == []
    lock = trace["build_lock"]
    assert lock["waits"] == 1
    assert lock["waited_s"] == 12.5
    assert lock["events"][0]["role"] == "developer[S-1]"
    assert lock["events"][0]["waited_s"] == 12.5
    shell = trace["shell"]
    assert shell["developer[S-1]"]["attempts"] == 2
    assert shell["developer[S-1]"]["mvn"] == [
        "cd /workspace && mvn -o -pl ts-contacts-service test"
    ]
    assert shell["developer[S-1]"]["heads"][1] == "ls /workspace/ts-contacts-service"
    assert trace["children_shell"] == {"developer[S-1]": shell["developer[S-1]"]}
    assert trace["agent_mcp"] == {"business": {"lorekeeper": {"tools": 11}}}
    assert trace["segment_schedule"] == [
        {
            "role": "architect_design",
            "batches": 1,
            "width": 10,
            "max_in_flight": None,
            "waves": [[1]],
        }
    ]
    assert trace["segment_exits"] == [
        {
            "role": "architect_design",
            "segment": 1,
            "of": 1,
            "wave": 1,
            "items": 1,
            "context_tokens": 271074,
            "output_tokens": 4660,
        }
    ]
    want = {
        "edges": 1,
        "backed": 1,
        "unbacked": [],
        "widest_without_unbacked": 1,
        "skipped": 0,
    }
    assert named(trace["dependencies"], want) == want
    assert trace["plan_sketch_ok"] == 1
    assert trace["output_tools"] == {"PlanSketch": {"ok": 1, "failed": 0}}
    assert trace["reconciled"] == [
        {
            "role": "architect_design",
            "ticks_from_sketch": 2,
            "detail_disagreed": 2,
            "supplied": 0,
            "dropped": 0,
        }
    ]

    stories = x["stories"]
    assert [s["id"] for s in stories] == ["S-1", "S-2"]
    assert stories[0]["title"] == "Enforce the five-contact limit"
    assert stories[0]["priority"] == "P1"
    assert stories[1]["depends_on"] == ["S-1"]
    assert stories[0]["backlog"] == {
        "status": "done",
        "date": "02/10/2026 13:23",
        "comment": "5/5 tasks ticked · 3 files · built ✓ · 13 repaired",
    }
    assert stories[1]["backlog"]["status"] == "started"
    backlog = x["backlog"]
    assert backlog["status_line"] == "not-started 0 · started 1 · done 1 · not-built 0 · error 0"
    assert backlog["dependencies_line"] == "1 declared · 0 unbacked"
    assert backlog["status_counts"] == {
        "not-started": 0,
        "started": 1,
        "done": 1,
        "not-built": 0,
        "error": 0,
    }

    children = x["children"]
    assert set(children) == {"child-S-1-1"}
    kid = children["child-S-1-1"]
    assert kid["story"] == "S-1" and kid["attempt"] == 1 and kid["ok"] is True
    assert kid["verification"]["built"] is True
    assert kid["verification"]["tests_run"] == 20
    assert kid["repaired_tests"] == [
        {
            "test": "contacts.service.ContactsServiceImplTest#testCreate1",
            "related_file": "a.java",
            "reason": "covers create",
        }
    ]
    assert kid["deviations"] == 1
    assert kid["tasks"] == 2 and kid["implemented"] == 2 and kid["unfinished"] == 0

    integration = x["integration"]
    assert integration["dir"] == "role-integration-1"
    assert integration["report_present"] is True
    assert integration["build_ok"] is False
    assert integration["compiled"] is True
    assert integration["tests_passed"] == 423
    assert integration["tests_failed"] == 1
    assert integration["failures"] == [{"test": "a.ATest#t1", "attribution": "pre-existing"}]
    assert integration["baseline_failing"] == 2
    assert integration["repaired_tests"] == ["contacts.service.ContactsServiceImplTest#testCreate1"]
    assert integration["did_not_finish"] is None
    assert integration["commands"] == [
        {
            "seq": 1,
            "head": "cd /workspace && mvn -o -fae test > /tmp/mvn.log 2>&1; echo $?",
            "mvn": True,
        }
    ]

    status = x["status_md"]
    assert status["mode"] == "implemented"
    assert status["build"] == "failed (compiled)"
    assert status["tests_passed"] == "423"
    assert status["tests_failed"] == "0"
    assert status["delivery"] == "complete — 2 of 2 stories, 11 of 11 tasks · 1 deviation"
    assert status["story_verification"] == (
        "2 of 2 stories built and tested by their Developers · 13 repairs declared by children"
    )
    assert status["baseline_repairs"] == (
        "13 related · 0 unrelated · 0 incidental — 199 of the 212 pre-existing failures still fail."
    )
    assert (
        status["preflight_failed_tests"] == "PREFLIGHT_FAILED_TESTS: 212 — a.ATest#t1, a.ATest#t2"
    )
    assert status["preflight_failed_count"] == 212
    assert x["trace"]["pipeline"] == []

    surefire = x["surefire"]
    assert surefire["pre_gate"] == {
        "modules": 1,
        "reports": 2,
        "first": _iso(T0 + 1500),
        "last": _iso(T0 + 1900),
    }
    assert surefire["gate"] is None

    # The activity log: a list whichever way it was read (with the activity module, or without it).
    assert isinstance(facts["activity"], list)
    for event in facts["activity"]:
        assert {"ts", "actor", "step", "phase"} <= set(event)


def test_meta_role_settings_is_none_for_a_run_recorded_before_the_key(tmp_path: Path) -> None:
    """A run-meta with no `role_settings`: the dump says `None`, never a KeyError."""
    run = synthetic_run(tmp_path)
    meta_path = run / "run-meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    del meta["role_settings"]
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    facts = flow_facts.collect(run)
    assert "role_settings" in facts["meta"]
    assert facts["meta"]["role_settings"] is None


def test_collect_tolerates_every_missing_file(tmp_path: Path) -> None:
    empty = tmp_path / "smoketest-empty-02102026T0000"
    empty.mkdir()
    facts = flow_facts.collect(empty)
    assert set(facts) == {"run", "meta", "arms", "x", "activity"}
    assert facts["meta"] is None
    assert facts["arms"] is None
    assert facts["x"] is None
    assert facts["activity"] == []
    assert facts["run"]["id"] == empty.name
    assert facts["run"]["task"] is None
    assert facts["run"]["x_dir"] is None
    json.dumps(facts, indent=1, default=str)

    # A broken file is a null, not an exception.
    (empty / "run-meta.json").write_text("{not json", encoding="utf-8")
    (empty / "trials.jsonl").write_text("{not json\n", encoding="utf-8")
    facts = flow_facts.collect(empty)
    assert facts["meta"] is None
    assert facts["arms"] is None

    # A live run: streams and an arm-X directory exist, trials.jsonl and most artifacts do not.
    partial = tmp_path / "smoketest-partial-02102026T0001"
    x = partial / "aa-runs" / X_DIR
    x.mkdir(parents=True)
    _jsonl(partial / "stream-b-1.jsonl", _stream_records())
    _jsonl(x / "containers.jsonl", _container_rows()[:2])
    facts = flow_facts.collect(partial)
    assert facts["meta"] is None
    assert set(facts["arms"]) == {"b"}
    b = facts["arms"]["b"]
    assert b["status"] is None and b["gate"] is None and b["diff_files"] is None
    assert b["stream"]["tool_uses"] == 2
    assert facts["run"]["task"] == TASK  # derived from the arm-X directory name
    xf = facts["x"]
    assert xf["dir"] == f"aa-runs/{X_DIR}"
    assert set(xf["containers"]) == {"role-business-1", "researcher-business-1-1"}
    assert xf["containers"]["role-business-1"]["exited"] is None
    assert xf["trace"] is None
    assert xf["stories"] is None
    assert xf["backlog"] is None
    assert xf["children"] is None
    assert xf["integration"] is None
    assert xf["status_md"] is None
    assert xf["surefire"] is None
    assert xf["shared"] is None
    for name in ("prompt.md", "requirements.json", "design.json", "tasks.json", "status.md"):
        assert xf["artifacts"][name] is None, name
    assert xf["artifacts"]["containers.jsonl"]["size"] > 0
    json.dumps(facts, indent=1, default=str)

    # Agents present but without an output.json each: the entries are null.
    (x / "agents" / "child-S-1-1").mkdir(parents=True)
    (x / "agents" / "role-integration-1").mkdir(parents=True)
    (x / "trace.jsonl").write_text("not json\n", encoding="utf-8")
    (x / "design.json").write_text("[]", encoding="utf-8")
    (x / "DESIGN_BACKLOG.md").write_text("# nothing\n", encoding="utf-8")
    (x / "status.md").write_text("# bare\n", encoding="utf-8")
    facts = flow_facts.collect(partial)
    xf = facts["x"]
    assert xf["children"] == {"child-S-1-1": None}
    assert xf["integration"]["report_present"] is False
    assert xf["integration"]["build_ok"] is None
    assert xf["integration"]["commands"] == []
    assert xf["trace"]["events"] == 0 and xf["trace"]["parse_errors"] == 1
    assert xf["stories"] is None  # design.json carries no stories
    assert xf["backlog"]["status_line"] is None
    assert xf["status_md"]["mode"] is None
    json.dumps(facts, indent=1, default=str)

    # A path that is not a directory at all.
    facts = flow_facts.collect(tmp_path / "no-such-run")
    assert facts["meta"] is None and facts["arms"] is None and facts["x"] is None


def test_executer_spellings_of_earlier_runs_are_accepted(tmp_path: Path) -> None:
    run = synthetic_run(tmp_path, integration_dir="role-executer-1")
    x = run / "aa-runs" / X_DIR
    _jsonl(x / "trace.jsonl", _trace_events(integration_role="executer"))
    facts = flow_facts.collect(run)
    integration = facts["x"]["integration"]
    assert integration["dir"] == "role-executer-1"
    assert integration["report_present"] is True
    assert integration["tests_passed"] == 423
    assert integration["commands"][0]["mvn"] is True
    assert facts["x"]["trace"]["integration_unfinished"][0]["role"] == "executer"
    assert facts["x"]["containers"]["role-integration-1"]["label"] == "developer[integration]"


def test_the_cli_prints_json(run_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert flow_facts.main([str(run_dir)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("{\n ")  # indent=1
    facts = json.loads(out)
    assert set(facts) == {"run", "meta", "arms", "x", "activity"}
    assert facts["x"]["containers"]["child-S-1-1"]["launched"] == _iso(T0 + 633)

    assert flow_facts.main([str(run_dir / "missing")]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "missing" in captured.err


def test_collect_reads_a_recorded_run() -> None:
    run = pinned_run(PINNED)
    run.artifact("trials.jsonl")
    facts = flow_facts.collect(run.path)
    json.dumps(facts, indent=1, default=str)

    assert facts["meta"]["task"] == "contacts-limit-v2"
    assert facts["meta"]["store_probe_attempts"] == 1
    assert facts["meta"]["started_at"].startswith("2026-10-02T13:05:39")
    assert set(facts["arms"]) == {"a", "b", "x"}
    for arm in ("a", "b"):
        stream = facts["arms"][arm]["stream"]
        assert stream is not None and stream["tool_uses"] > 0
        assert stream["result"]["num_turns"] > 0
        assert stream["preflight_lines"][0].startswith("PREFLIGHT_FAILED_TESTS: 17")
        assert facts["arms"][arm]["gate"]["summary"]
    assert facts["arms"]["x"]["bedrock_cost_usd"] == 16.8503
    assert facts["arms"]["x"]["baseline_repairs"]["integration_report"] == "present"

    x = facts["x"]
    assert x["dir"] == "aa-runs/contacts-limit-v2-x-1"
    assert {"child-S-1-1", "child-S-2-1", "role-integration-1", "role-business-1"} <= set(
        x["containers"]
    )
    assert x["containers"]["role-integration-1"]["elapsed_s"] == 755.9
    assert x["trace"]["test_preflight"]["failed"] == 212
    assert x["trace"]["test_preflight"]["source"] == "surefire"
    assert x["trace"]["model_calls"] == 130
    assert x["trace"]["stop_reasons"] == {"tool_use": 130}  # every turn ended on a tool call
    assert x["trace"]["research"]["business"]["jobs"] == 6
    assert x["trace"]["dependencies"]["edges"] == 1
    assert [s["id"] for s in x["stories"]] == ["S-1", "S-2"]
    assert x["stories"][0]["backlog"]["status"] == "done"
    assert x["children"]["child-S-1-1"]["verification"]["built"] is True
    assert x["integration"]["tests_passed"] == 423
    assert x["integration"]["report_present"] is True
    assert x["status_md"]["mode"] == "implemented"
    assert x["status_md"]["story_verification"].startswith("2 of 2 stories")
    assert x["surefire"]["pre_gate"]["reports"] > 0
    assert isinstance(facts["activity"], list)


def test_x_carries_the_priced_role_usage(tmp_path: Path) -> None:
    """`x.role_usage` is
    `plan_measures.role_usage(trials.jsonl, arm="x")` — one row per role, the four counters and
    `cost_usd` at the run's one configured model — so the FLOW's `Tokens per role` section is read from
    the dump; `None` when the journal has no `by_role`. Beside it `x.role_settings` (the `role`/`settings`
    events) and `x.context_cleared` (the `context`/`cleared` events) say what the children ran under.
    """
    from autonomous_agent.harness.plan_measures import role_usage

    run = synthetic_run(tmp_path)
    by_role = {
        "architect_design": {
            "input_tokens": 452,
            "output_tokens": 129_184,
            "cache_read_tokens": 22_748_228,
            "cache_creation_tokens": 518_855,
        },
        "developer[S-1]": {
            "input_tokens": 10,
            "output_tokens": 20,
            "cache_read_tokens": 30,
            "cache_creation_tokens": 40,
        },
    }
    _jsonl(
        run / "trials.jsonl",
        [
            _trial("a"),
            _trial(
                "x",
                metrics={
                    "wall_clock_s": 2003.0,
                    "usage": {
                        "by_role": by_role,
                        "models_configured": ["us.anthropic.claude-fable-5-1"],
                    },
                },
            ),
        ],
    )
    settings_event = {
        "node": "role",
        "phase": "settings",
        "role": "developer[S-1]",
        "model_id": "us.anthropic.claude-fable-5-1",
        "effort": "",
        "max_tokens": 32000,
        "read_timeout": 654,
        "thinking_display": "summarized",
        "context_clear_at": 100000,
        "context_keep_turns": 8,
    }
    cleared_event = {
        "node": "context",
        "phase": "cleared",
        "role": "developer[S-1]",
        "context_tokens": 101_112,
        "results": 9,
        "chars_before": 180_000,
        "chars_after": 42_000,
        "kept_latest_views": 3,
        "kept_protected": 2,
    }
    _jsonl(
        run / "aa-runs" / X_DIR / "trace.jsonl", [settings_event, *_trace_events(), cleared_event]
    )

    x = flow_facts.collect(run)["x"]
    expected = role_usage(run / "trials.jsonl", arm="x")
    assert x["role_usage"] == expected
    assert list(x["role_usage"]) == ["architect_design", "developer[S-1]"]
    row = x["role_usage"]["architect_design"]
    assert set(row) == {
        "input_tokens",
        "output_tokens",
        "cache_read_tokens",
        "cache_creation_tokens",
        "cost_usd",
    }
    assert row["cache_read_tokens"] == 22_748_228
    assert isinstance(row["cost_usd"], float) and row["cost_usd"] > 0, "priced at the one model"
    assert x["role_settings"] == [settings_event]
    assert x["context_cleared"] == [
        {
            "role": "developer[S-1]",
            "context_tokens": 101_112,
            "results": 9,
            "chars_before": 180_000,
            "chars_after": 42_000,
            "kept_latest_views": 3,
            # The event above carries no count.
            "reasoning_dropped": {
                "not_applicable": (
                    "recorded before AA-678: the event does not count the reasoning it dropped"
                )
            },
        }
    ]
    json.dumps(x, default=str)

    # No `by_role` on the arm-X row (the fixture's agent arms, an older journal): None, not an error.
    _jsonl(run / "trials.jsonl", [_trial("a"), _trial("x")])
    _jsonl(run / "aa-runs" / X_DIR / "trace.jsonl", _trace_events())
    x = flow_facts.collect(run)["x"]
    assert x["role_usage"] is None
    assert x["role_settings"] == [] and x["context_cleared"] == []
    (run / "trials.jsonl").unlink()
    assert flow_facts.collect(run)["x"]["role_usage"] is None
