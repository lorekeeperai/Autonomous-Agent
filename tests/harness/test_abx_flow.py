"""The smoke-test flow document: `autonomous_agent/harness/abx_flow.py`.

A synthetic run directory with an agent arm and an arm X - controlled mtimes, a trace with
`research`, `segment`, `developer/attempt` and one refused tool result, a backlog with three
stories - renders every section in order with the durations the record implies; `render` is pure;
`collect` and `write_flow` never raise; the CLI re-renders a run directory; the two pinned runs
render as recorded (skipped, not failed, when this checkout lacks them).
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

from autonomous_agent.harness import abx_flow
from autonomous_agent.harness.abx_flow import FLOW_NAME, collect, main, render, write_flow
from autonomous_agent.harness.abx_harness import Trial
from autonomous_agent.harness.accounting import Metrics, Usage
from autonomous_agent.harness.scoring import Score
from tests.harness.recorded_runs import pinned_run

#: The epoch every synthetic timestamp is offset from: 10:00:00 UTC of a fixed day.
T0 = 1790000000.0 - (1790000000.0 % 86400) + 10 * 3600
TASK = "demo-task"
DIGEST_REFUSAL = (
    "Validation failed for ResearchDigest. Please fix the following errors:\n"
    "- Field 'notes': String should have at most 2000 characters"
)


def _write(path: Path, text: str, *, mtime: float | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    if mtime is not None:
        os.utime(path, (mtime, mtime))


def _jsonl(rows: list[dict[str, object]]) -> str:
    return "".join(json.dumps(row) + "\n" for row in rows)


def _events(*, halted: bool) -> list[dict[str, object]]:
    ev: list[dict[str, object]] = []

    def model(role: str, n: int) -> None:
        for _ in range(n):
            ev.append({"node": "model", "phase": "call", "role": role})

    def tool(role: str, name: str, seq: int, *, ok: bool = True, error: str | None = None) -> None:
        ev.append({"node": "tool", "phase": "attempt", "role": role, "seq": seq, "tool": name})
        result: dict[str, object] = {
            "node": "tool",
            "phase": "result",
            "role": role,
            "seq": seq,
            "tool": name,
            "ok": ok,
        }
        if error is not None:
            result["error"] = error
        ev.append(result)

    def job(
        role: str,
        number: int,
        of: int,
        *,
        elapsed: float,
        calls: int,
        tools: int,
        notes: tuple[int, int, bool] | None = None,
    ) -> dict[str, object]:
        """A `research/job` event; `notes` is the measure the dispatcher writes
        (`notes_chars`, `notes_tokens_est`, `notes_over_budget`) - `None` leaves the three keys off,
        the shape of an event recorded without the measure."""
        event: dict[str, object] = {
            "node": "research",
            "phase": "job",
            "role": role,
            "dispatch": 1,
            "job": number,
            "of": of,
            "status": "done",
            "attempts": 1,
            "elapsed_s": elapsed,
            "query": f"question {number} for {role}",
            "why": None,
            "context_tokens": 100_000 + number,
            "output_tokens": 8_000 + number,
            "model_calls": calls,
            "tool_calls": tools,
        }
        if notes is not None:
            chars, tokens_est, over = notes
            event.update(notes_chars=chars, notes_tokens_est=tokens_est, notes_over_budget=over)
        return event

    # Business Agent: two own calls, a dispatch of two jobs, one refused digest.
    model("business", 2)
    tool("business", "list_repositories", 1)
    tool("business", "dispatch_research", 2)
    ev.append(
        {
            "node": "research",
            "phase": "dispatch",
            "role": "business",
            "dispatch": 1,
            "jobs": 2,
            "cap": 5,
            "retries": 1,
            "timeout_s": 900,
            "queries": ["question 1 for business", "question 2 for business"],
        }
    )
    model("business[research-1.1]", 3)
    tool("business[research-1.1]", "search_code", 1)
    tool("business[research-1.1]", "ResearchDigest", 2, ok=False, error=DIGEST_REFUSAL)
    tool("business[research-1.1]", "ResearchDigest", 3)
    model("business[research-2.1]", 2)
    tool("business[research-2.1]", "get_component", 1)
    tool("business[research-2.1]", "ResearchDigest", 2)
    # Job 1's digest is over the 10,000-token budget (measured, never refused); job 2's is within it.
    ev.append(job("business", 1, 2, elapsed=161.0, calls=3, tools=3, notes=(41_000, 10_250, True)))
    ev.append(job("business", 2, 2, elapsed=120.0, calls=2, tools=2, notes=(3_000, 750, False)))
    ev.append(
        {
            "node": "research",
            "phase": "done",
            "role": "business",
            "dispatch": 1,
            "jobs": 2,
            "done": 2,
            "failed": 0,
            "not_started": 0,
            "stopped": False,
            "stopped_after": None,
            "overlap": {"components": 5, "services": 1, "files": 3, "shared_resources": 0},
            "elapsed_s": 179.0,
        }
    )
    tool("business", "RequirementSet", 3)
    ev.append({"node": "req_gate", "phase": "verbosity", "findings": 2})
    ev.append(
        {
            "node": "req_gate",
            "phase": "exit",
            "status": "validated",
            "requirement_ids": ["R1", "R2"],
            "guidance_findings": [],
        }
    )
    # Solutions-Architect: three own calls, a dispatch of one job, one detail segment.
    model("architect_design", 3)
    tool("architect_design", "search_docs", 1)
    tool("architect_design", "dispatch_research", 2)
    ev.append(
        {
            "node": "research",
            "phase": "dispatch",
            "role": "architect_design",
            "dispatch": 1,
            "jobs": 1,
            "cap": 5,
            "retries": 1,
            "timeout_s": 900,
            "queries": ["question 1 for architect_design"],
        }
    )
    model("architect_design[research-1.1]", 2)
    tool("architect_design[research-1.1]", "trace_dependencies", 1)
    tool("architect_design[research-1.1]", "ResearchDigest", 2)
    # A `job` event with no notes measure at all.
    ev.append(job("architect_design", 1, 1, elapsed=130.0, calls=2, tools=2))
    ev.append(
        {
            "node": "research",
            "phase": "done",
            "role": "architect_design",
            "dispatch": 1,
            "jobs": 1,
            "done": 1,
            "failed": 0,
            "not_started": 0,
            "stopped": False,
            "stopped_after": None,
            "overlap": {"components": 4, "services": 1, "files": 2, "shared_resources": 0},
            "elapsed_s": 131.0,
        }
    )
    tool("architect_design", "DesignSketch", 3)
    ev.append(
        {
            "node": "segment",
            "phase": "exit",
            "role": "architect_design",
            "segment": 1,
            "of": 1,
            "items": ["S-1", "S-2", "S-3"],
            "context_tokens": 200_000,
            "output_tokens": 6_000,
        }
    )
    tool("architect_design", "StoryDetails", 4)
    ev.append(
        {
            "node": "blast_radius",
            "phase": "exit",
            "role": "architect_design",
            "artifact": "design.md",
            "changed": ["svc::A.create"],
            "traced": ["svc::A.create", "svc::route"],
            "impacts": [{"id": "svc::route"}],
            "findings": [],
            "summary": "traced",
        }
    )
    if halted:
        return ev
    ev.append(
        {
            "node": "design_gate",
            "phase": "exit",
            "stories": {"S-1": ["R1"], "S-2": ["R2"], "S-3": ["R1"]},
            "review_time_verifications": {},
            "guidance_findings": [],
            "blast_radius_findings": [],
            "evidence_findings": [],
        }
    )
    ev.append({"node": "design_gate", "phase": "delivery", "stories": 3, "waves": 2, "width": 2})
    ev.append({"node": "design_gate", "phase": "design_backlog", "tasks": 3, "ready": 1, "p0": 1})
    ev.append({"node": "design_gate", "phase": "evidence", "findings": 0})
    ev.append({"node": "design_gate", "phase": "verbosity", "findings": 3})
    # Developer fan-out: three children, S-1 needed a second attempt.
    model("developer[S-1]", 1)
    ev.append(
        {
            "node": "developer",
            "phase": "attempt",
            "story": "S-1",
            "attempt": 1,
            "of": 3,
            "error": "the child returned no task plan, so this story contributes nothing",
        }
    )
    model("developer[S-1]", 3)
    tool("developer[S-1]", "search_code", 1)
    tool("developer[S-1]", "file_editor", 2)
    tool("developer[S-1]", "PlanSketch", 3)
    ev.append(
        {
            "node": "segment",
            "phase": "exit",
            "role": "developer",
            "segment": 1,
            "of": 1,
            "items": ["1", "2"],
            "context_tokens": 60_000,
            "output_tokens": 1_500,
        }
    )
    model("developer[S-2]", 3)
    tool("developer[S-2]", "get_component", 1)
    tool("developer[S-2]", "PlanSketch", 2)
    model("developer[S-3]", 2)
    tool("developer[S-3]", "bash", 1)
    tool("developer[S-3]", "PlanSketch", 2)
    ev.append(
        {
            "node": "developer",
            "phase": "fanout",
            "role": "developer",
            "assigned": ["S-1", "S-2", "S-3"],
            "declared": 3,
            "wave": ["S-1"],
            "tail": ["S-2", "S-3"],
            "wave_limit": 5,
            "max_concurrent": 5,
            "failed": [],
            "attempts": {"S-1": 2, "S-2": 1, "S-3": 1},
            "stopped": False,
            "produced": ["S-1", "S-2", "S-3"],
            "findings": [],
            "complete": True,
        }
    )
    ev.append(
        {
            "node": "blast_radius",
            "phase": "exit",
            "role": "developer",
            "artifact": "tasks.md",
            "changed": ["svc::A.create"],
            "traced": ["svc::A.create", "svc::route"],
            "impacts": [{"id": "svc::route"}],
            "findings": [],
            "summary": "traced",
        }
    )
    ev.append({"node": "task_gate", "phase": "verbosity", "findings": 5})
    ev.append(
        {
            "node": "task_gate",
            "phase": "delivery",
            "built": 3,
            "partial": 0,
            "not_built": 0,
            "tasks_done": 5,
            "tasks_total": 5,
            "prefix": True,
            "stopped_at": "",
            "deviations": 1,
            "unattributed_tasks": 0,
        }
    )
    ev.append({"node": "task_gate", "phase": "exit", "tasks": []})
    # Executer and the report.
    model("executer", 2)
    tool("executer", "sandbox_shell", 1)
    tool("executer", "IntegrationReport", 2)
    ev.append({"node": "diff", "phase": "exit", "files": 3, "truncated": False})
    ev.append({"node": "run_report", "phase": "exit", "rows": 5})
    return ev


def _backlog() -> str:
    return (
        "# Design backlog — run `demo-task-x-1`\n\n"
        "- Design: `design.md` · Scope: every story · Stories: 3 · Waves: 2 (widest 2)\n\n"
        "| ID | Task | Description | Priority | Dependencies | Effort | Status | Date | Comment |\n"
        "|---:|------|-------------|:--------:|--------------|:------:|--------|------|---------|\n"
        "| S-1 | [S-1](design_tasks/S-1.md) | Add the guard | P0 | — | ~1h | done | "
        "21/09/2026 10:06 | 2/2 tasks ticked · 2 files |\n"
        "| S-2 | [S-2](design_tasks/S-2.md) | Service tests | P1 | ~~S-1~~ | ~1h | done | "
        "21/09/2026 10:15 | 2/2 tasks ticked · 1 file |\n"
        "| S-3 | [S-3](design_tasks/S-3.md) | Unaffected paths | P2 | ~~S-1~~ | ~1h | done | "
        "21/09/2026 10:10 | 1/1 tasks ticked · 1 file |\n"
    )


def _story_log(story: str, lines: list[str]) -> str:
    body = "\n".join(f"- {line}" for line in lines)
    return f"# {story}: a story\n\n## Log\n{body}\n"


def _synthetic_run(root: Path, *, halted: bool = False) -> Path:
    run = root / "smoketest-demo-task-21092026T1000"
    run.mkdir()
    aa_run = run / "aa-runs" / f"{TASK}-x-1"
    _write(
        run / "run-meta.json",
        json.dumps(
            {
                "started_at": T0,
                "task": TASK,
                "arms": ["a", "x"],
                "model": "us.anthropic.claude-fable-5-1",
            }
        ),
    )
    _write(
        run / "orchestration.json",
        json.dumps(
            {
                "scheduling": "concurrent",
                "arms": {
                    "a": {"started_at": T0 + 10, "finished_at": T0 + 470, "trials": 1},
                    "x": {"started_at": T0 + 10, "finished_at": T0 + 290, "trials": 1},
                },
            }
        ),
    )
    arm_a = Trial(
        task_id=TASK,
        arm="a",
        trial=1,
        status="ok",
        metrics=Metrics(
            wall_clock_s=447.5,
            usage=Usage(input_tokens=1000, output_tokens=500, cache_read_tokens=20000),
            cost_usd=3.1688,
            tool_calls=36,
            denied_tool_calls=0,
            turns=37,
        ),
        score=Score(
            touched=["ts-contacts-service"],
            expected=["ts-contacts-service"],
            gate_ran=True,
            compiled=True,
        ),
        artifacts={"stream": "stream-a-1.jsonl", "worktree": "wt-a-1", "tools": "tools-a-1.json"},
        tool_usage={"by_tool": {"Bash": 15, "Read": 13}, "hook_injections": 0},
    )
    arm_x = Trial(
        task_id=TASK,
        arm="x",
        trial=1,
        status="halted" if halted else "ok",
        reason="design_rejected" if halted else "",
        metrics=Metrics(
            wall_clock_s=240.0,
            usage=Usage(input_tokens=200, output_tokens=9000, cache_read_tokens=400000),
            tool_calls=24,
            denied_tool_calls=0,
            turns=25,
            implement_code=True,
            fan_out_developers=True,
        ),
        score=Score(
            touched=["ts-contacts-service"],
            expected=["ts-contacts-service"],
            gate_ran=True,
            compiled=True,
        ),
        artifacts={"aa_run_dir": str(aa_run), "worktree": "wt-x-1", "tools": "tools-x-1.json"},
        developer_fan_out={"attempts": {"S-1": 2, "S-2": 1, "S-3": 1}, "stopped": False},
        complete=None if halted else True,
    )
    _write(run / "trials.jsonl", _jsonl([arm_a.as_dict(), arm_x.as_dict()]), mtime=T0 + 480)
    # The agent arm.
    _write(
        run / "stream-a-1.jsonl",
        _jsonl(
            [
                {"type": "system", "subtype": "init", "tools": ["Bash", "Read"]},
                {"type": "assistant", "message": {"content": []}},
                {
                    "type": "result",
                    "duration_ms": 439_436,
                    "num_turns": 37,
                    "total_cost_usd": 3.1688,
                    "is_error": False,
                },
            ]
        ),
        mtime=T0 + 450,
    )
    _write(
        run / "tools-a-1.json",
        json.dumps(
            {
                "by_tool": {"Bash": 15, "Read": 13, "Edit": 7, "Write": 1},
                "by_server": {"aws-mcp": {}, "builtin": {"Bash": 15, "Read": 13, "Edit": 7}},
                "first_calls": ["Bash", "Bash", "Read"],
                "lorekeeper_first": None,
                "lorekeeper_denied": True,
                "hook_injections": 0,
            }
        ),
    )
    _write(
        run / "diff-a-1.patch",
        "diff --git a/svc/A.java b/svc/A.java\n--- a/svc/A.java\n+++ b/svc/A.java\n@@ -1 +1 @@\n-a\n+b\n"
        "diff --git a/svc/B.java b/svc/B.java\n--- a/svc/B.java\n+++ b/svc/B.java\n@@ -1 +1 @@\n-a\n+b\n",
    )
    # Arm X: the artifacts, 60 s apart.
    _write(aa_run / "prompt.md", "# Prompt\n\nthe ask\n", mtime=T0 + 20)
    _write(
        aa_run / "requirements.json",
        json.dumps(
            {
                "status": "validated",
                "requirements": [
                    {"id": "R1", "acceptance_criteria": ["a", "b"]},
                    {"id": "R2", "acceptance_criteria": ["c"]},
                ],
            }
        ),
        mtime=T0 + 80,
    )
    _write(
        aa_run / "design.json",
        json.dumps(
            {
                "stories": [
                    {"id": "S-1", "title": "Add the guard", "priority": "P0", "depends_on": []},
                    {
                        "id": "S-2",
                        "title": "Service tests",
                        "priority": "P1",
                        "depends_on": ["S-1"],
                    },
                    {
                        "id": "S-3",
                        "title": "Unaffected paths",
                        "priority": "P2",
                        "depends_on": ["S-1"],
                    },
                ],
                "integration_points": [{"service": "svc"}],
            }
        ),
        mtime=T0 + 140,
    )
    _write(aa_run / "trace.jsonl", _jsonl(_events(halted=halted)))
    if halted:
        _write(
            aa_run / "HALT.md",
            "# Run halted — design_rejected\n\n## Why\n\nstory S-2 covers no requirement\n",
            mtime=T0 + 200,
        )
        return run
    _write(
        aa_run / "tasks.json",
        json.dumps(
            {
                "tasks": [
                    {"id": "S-1/1", "story_ids": ["S-1"], "done": True},
                    {"id": "S-1/2", "story_ids": ["S-1"], "done": True},
                    {"id": "S-2/1", "story_ids": ["S-2"], "done": True},
                    {"id": "S-2/2", "story_ids": ["S-2"], "done": True},
                    {"id": "S-3/1", "story_ids": ["S-3"], "done": True},
                ],
                "unfinished": [],
                "deviations": [{"story_id": "S-1", "what": "x", "why": "y"}],
            }
        ),
        mtime=T0 + 200,
    )
    _write(
        aa_run / "status.md",
        "# Run report — demo-task-x-1 · ok\n\n"
        "**Mode:** implemented · **Build:** ok · **Tests passed:** 9 · **Tests failed:** 0\n",
        mtime=T0 + 260,
    )
    _write(aa_run / "DESIGN_BACKLOG.md", _backlog())
    _write(
        aa_run / "design_tasks" / "S-1.md",
        _story_log(
            "S-1",
            [
                "21/09/2026 10:00 — started — attempt 1 of 3",
                "21/09/2026 10:01 — started — attempt 2 of 3",
                "21/09/2026 10:06 — done — the child returned a plan",
            ],
        ),
    )
    _write(
        aa_run / "design_tasks" / "S-2.md",
        _story_log(
            "S-2",
            [
                "21/09/2026 10:06 — started — attempt 1 of 3",
                "21/09/2026 10:15 — done — the child returned a plan",
            ],
        ),
    )
    _write(
        aa_run / "design_tasks" / "S-3.md",
        _story_log(
            "S-3",
            [
                "21/09/2026 10:06 — started — attempt 1 of 3",
                "21/09/2026 10:10 — done — the child returned a plan",
            ],
        ),
    )
    _write(
        aa_run / "diff.patch",
        "diff --git a/svc/A.java b/svc/A.java\n--- a/svc/A.java\n+++ b/svc/A.java\n@@ -1 +1 @@\n-a\n+b\n"
        "diff --git a/svc/T.java b/svc/T.java\n--- /dev/null\n+++ b/svc/T.java\n@@ -0,0 +1 @@\n+t\n"
        "diff --git a/svc/U.java b/svc/U.java\n--- /dev/null\n+++ b/svc/U.java\n@@ -0,0 +1 @@\n+u\n",
    )
    return run


def _section(text: str, heading: str, *, level: str = "## ") -> str:
    """The body of `heading` up to the next heading of the same level."""
    start = text.index(heading)
    rest = text[start + len(heading) :]
    match = re.search(rf"^{re.escape(level)}", rest, flags=re.MULTILINE)
    return rest if match is None else rest[: match.start()]


def _fences(text: str) -> list[str]:
    return re.findall(r"```mermaid\n(.*?)```", text, flags=re.DOTALL)


def _rows(table_text: str) -> list[str]:
    return [ln for ln in table_text.splitlines() if re.match(r"^\| [^-|]", ln)][1:]


def test_a_synthetic_run_renders_every_section_in_order(tmp_path: Path) -> None:
    run = _synthetic_run(tmp_path)
    text = render(collect(run))

    header = text.split("## ", 1)[0]
    assert header.startswith(f"# Flow of `{run.name}`")
    assert header.count("**Arm A:**") == 1 and header.count("**Arm X:**") == 1
    assert "## How to read the durations" in text
    assert text.index("## Arm A") < text.index("## Arm X")
    assert "## Arm B" not in text

    arm_x = _section(text, "## Arm X")
    stages = _section(arm_x, "### Stages", level="### ")
    business = next(ln for ln in stages.splitlines() if "Business Agent" in ln)
    architect = next(ln for ln in stages.splitlines() if "Solutions-Architect" in ln)
    developer = next(ln for ln in stages.splitlines() if "Developer fan-out" in ln)
    executer = next(ln for ln in stages.splitlines() if "Executer" in ln)
    for row in (business, architect, developer, executer):
        assert "| 60 s |" in row, row
    # 2 own + 3 + 2 researcher calls fold to the Business family.
    assert "| 7 (2 own + 5 in researchers) |" in business
    assert "in-line" in next(ln for ln in stages.splitlines() if "`req_gate`" in ln)

    research = _section(arm_x, "### Research", level="### ")
    blocks = re.findall(r"^#### (\S+)", research, flags=re.MULTILINE)
    assert blocks == ["business", "architect_design"]
    assert "161 s" in research and "179 s" in research

    children = _section(arm_x, "### Children", level="### ")
    rows = [ln for ln in children.splitlines() if ln.startswith("| S-")]
    assert [ln.split("|")[1].strip() for ln in rows] == ["S-1", "S-2", "S-3"]
    assert "6 min" in rows[0] and "10:00" in rows[0] and "| 2 |" in rows[0]
    assert "9 min" in rows[1]
    assert "4 min" in rows[2]

    failures = _section(arm_x, "### Failures and stalls", level="### ")
    assert "ResearchDigest" in failures and "refused" in failures
    assert "S-1" in failures and "attempt 1 of 3" in failures
    assert "self-report" in failures

    arm_a = _section(text, "## Arm A")
    session = _section(arm_a, "### Session", level="### ")
    assert "07:19 (439 s)" in session and "| 37 |" in session and "Bash×15" in session
    assert "| 2 |" in session  # files changed

    headings = re.findall(r"^## .*$", text, flags=re.MULTILINE)
    assert headings[-1] == "## Flow charts"
    charts = _section(text, "## Flow charts")
    fences = _fences(charts)
    # One gantt after each arm's flowchart, so two fences per arm.
    assert len(fences) == 4 and len(_fences(text)) == 4
    assert "Claude Code session" in fences[0] and "Business Agent" not in fences[0]
    assert fences[1].startswith("%%{init:") and "\ngantt\n" in fences[1]
    assert "Business Agent" in fences[2]
    business_node = next(ln for ln in fences[2].splitlines() if "Business Agent" in ln)
    assert "60 s" in business_node
    for name in ("agent", "gate", "child", "io"):
        assert f"classDef {name} " in fences[2]  # arm X's flowchart is fence 2
    assert "S_1[" in fences[2] or 'S_1["' in fences[2]
    assert "dispatch" in fences[2]


def test_the_research_table_carries_the_notes_column(tmp_path: Path) -> None:
    """Every job row states its notes measure from the `job` event - `{chars} ch`, plus
    ` · over budget` when the dispatcher flagged it - and a job event without the field reads `—`.
    The column sits between `Output` and the query."""
    run = _synthetic_run(tmp_path)
    text = render(collect(run))
    research = _section(_section(text, "## Arm X"), "### Research", level="### ")
    business = _section(research, "#### business", level="#### ")
    architect = _section(research, "#### architect_design", level="#### ")

    header = next(ln for ln in business.splitlines() if ln.startswith("| Job |"))
    columns = [cell.strip() for cell in header.strip().strip("|").split("|")]
    assert "Notes" in columns, header
    notes_at = columns.index("Notes")
    assert columns[notes_at - 1] == "Output" and columns[notes_at + 1] == "Query (abridged)"
    separator = business.splitlines()[business.splitlines().index(header) + 1]
    assert separator.count("---") == len(columns), "the separator matches the header"

    rows = {
        int(ln.split("|")[1]): [cell.strip() for cell in ln.strip().strip("|").split("|")]
        for ln in business.splitlines()
        if re.match(r"^\| \d", ln)
    }
    assert rows[1][notes_at] == "41,000 ch · over budget", rows[1]
    assert rows[2][notes_at] == "3,000 ch", rows[2]
    assert len(rows[1]) == len(columns) == len(rows[2])

    architect_rows = [
        [cell.strip() for cell in ln.strip().strip("|").split("|")]
        for ln in architect.splitlines()
        if re.match(r"^\| \d", ln)
    ]
    assert len(architect_rows) == 1 and architect_rows[0][notes_at] == "—", architect_rows
    assert "over budget" not in architect


def test_render_is_pure_and_an_empty_run_dir_still_yields_a_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _synthetic_run(tmp_path)
    first = render(collect(run))
    second = render(collect(run))
    assert first == second

    empty = tmp_path / "empty"
    empty.mkdir()
    text = render(collect(empty))
    assert text.startswith("# Flow of `empty`")
    for name in ("run-meta.json", "orchestration.json", "trials.jsonl"):
        assert name in text
    assert "not recorded" in text
    written = write_flow(empty)
    assert written == empty / FLOW_NAME and written.is_file()
    assert written.read_text(encoding="utf-8") == text

    def boom(_: Path) -> object:
        raise RuntimeError("boom")

    monkeypatch.setattr(abx_flow, "collect", boom)
    out = tmp_path / "elsewhere" / "flow.md"
    assert write_flow(run, out=out) == out
    body = out.read_text(encoding="utf-8")
    assert "**not recorded** — RuntimeError: boom" in body


def test_a_halted_arm_x_ends_at_the_halt(tmp_path: Path) -> None:
    run = _synthetic_run(tmp_path, halted=True)
    text = render(collect(run))
    arm_x = _section(text, "## Arm X")
    assert "## Arm X — halted" in text
    stages = _section(arm_x, "### Stages", level="### ")
    rows = _rows(stages)
    names = [row.split("|")[2] for row in rows]
    assert any("Solutions-Architect" in n for n in names)
    assert not any("Developer" in n or "task_gate" in n or "Executer" in n for n in names)
    assert "HALT" in names[-1] and "design_rejected" in rows[-1]
    assert "| 60 s |" in rows[-1]  # design.json at +140, HALT.md at +200

    # Arm A's gantt sits at index 1; arm X's flowchart is the third fence.
    fence = _fences(_section(text, "## Flow charts"))[2]
    lines = [ln for ln in fence.splitlines() if "-->" in ln]
    assert lines and lines[-1].rstrip().endswith("HALT")
    assert "design_rejected" in fence
    assert "Developer" not in fence and "Executer" not in fence


def test_the_cli_renders_a_run_dir_and_refuses_a_missing_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = _synthetic_run(tmp_path)
    assert main(["--run-dir", str(run)]) == 0
    assert (run / FLOW_NAME).is_file()
    assert f"flow: {run / FLOW_NAME}" in capsys.readouterr().err
    out = tmp_path / "custom.md"
    assert main(["--run-dir", str(run), "--out", str(out)]) == 0
    assert out.is_file()
    assert main(["--run-dir", str(tmp_path / "missing")]) == 2
    assert not (tmp_path / "missing").exists()


def test_the_recorded_runs_render_as_recorded() -> None:
    # A pinned run: arm X only, both roles dispatched (5 and 4 jobs), three children.
    dispatching = pinned_run("smoketest-contacts-limit-v2-23092026T1734")
    text = render(collect(dispatching.path))
    assert text.count("## Arm ") == 1 and "## Arm X — ok" in text
    research = _section(_section(text, "## Arm X"), "### Research", level="### ")
    assert re.findall(r"^#### (\S+)", research, flags=re.MULTILINE) == [
        "business",
        "architect_design",
    ]
    business = _section(research, "#### business", level="#### ")
    architect = _section(research, "#### architect_design", level="#### ")
    assert len([ln for ln in business.splitlines() if re.match(r"^\| \d", ln)]) == 5
    assert len([ln for ln in architect.splitlines() if re.match(r"^\| \d", ln)]) == 4
    children = _section(_section(text, "## Arm X"), "### Children", level="### ")
    assert [ln.split("|")[1].strip() for ln in children.splitlines() if ln.startswith("| S-")] == [
        "S-1",
        "S-2",
        "S-3",
    ]
    assert len(_fences(text)) == 2  # the flowchart and its gantt

    # A pinned run: arms a, b and x, so three sections and three fences in that order.
    three = pinned_run("smoketest-contacts-limit-v1-19092026T1313")
    text = render(collect(three.path))
    assert re.findall(r"^## Arm (\w)", text, flags=re.MULTILINE) == ["A", "B", "X"]
    fences = _fences(_section(text, "## Flow charts"))
    assert len(fences) == 6  # a flowchart and a gantt per arm
    assert "Claude Code session" in fences[0] and "Claude Code session" in fences[2]
    assert "Business Agent" in fences[4]
    assert "### Research" not in text  # this run recorded no research events


# --- Cache baseline recorded --------------------------------------------------------------------------


def test_the_arm_header_line_carries_the_cache_snapshot(tmp_path: Path) -> None:
    """Every arm's header line says which snapshot seeded it - `cache <digest[:12]>` - or `cache
    unset` when the row carries none, so two flow documents on different snapshots read as such."""
    run = _synthetic_run(tmp_path)
    rows = [
        json.loads(line)
        for line in (run / "trials.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for row in rows:
        if row["arm"] == "x":
            row["cache_baseline_digest"] = "f" * 64
    _write(run / "trials.jsonl", _jsonl(rows), mtime=T0 + 480)

    header = render(collect(run)).split("## ", 1)[0]
    arm_a = next(line for line in header.splitlines() if line.startswith("**Arm A:**"))
    arm_x = next(line for line in header.splitlines() if line.startswith("**Arm X:**"))
    assert " · cache unset" in arm_a
    assert f" · cache {'f' * 12}" in arm_x
    assert "f" * 13 not in arm_x, "the header carries the short digest"


def test_the_run_header_names_the_inner_sandbox_decision(tmp_path: Path) -> None:
    """The `**Run:**` header carries the canary's measured reading and the operator's choice
    from run-meta - `inner sandbox unavailable (declined <date>)` - the measured reading alone
    on a run-meta without the choice key, and nothing on a run-meta with neither key."""
    run = _synthetic_run(tmp_path)
    meta_path = run / "run-meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    def run_line() -> str:
        header = render(collect(run)).split("## ", 1)[0]
        return next(line for line in header.splitlines() if line.startswith("**Run:**"))

    assert "inner sandbox" not in run_line(), "neither key: nothing is claimed"

    meta["inner_sandbox"] = "unavailable: bwrap: No permissions to creating new namespace"
    _write(meta_path, json.dumps(meta))
    line = run_line()
    assert " · inner sandbox unavailable" in line and "declined" not in line, line

    meta["inner_sandbox_decision"] = "declined 26/09/2026 - see .sdd/DESIGN.md Decisions"
    _write(meta_path, json.dumps(meta))
    assert " · inner sandbox unavailable (declined 26/09/2026)" in run_line()

    meta["inner_sandbox"] = "ok"
    meta["inner_sandbox_decision"] = "not applicable"
    _write(meta_path, json.dumps(meta))
    line = run_line()
    assert " · inner sandbox ok" in line and "declined" not in line, line


# --- The integration pass in the stage table and the gantt ---------------------------------------------


def test_the_stage_table_names_the_integration_pass_and_reads_a_recorded_executer_family(
    tmp_path: Path,
) -> None:
    """A run recorded under the Executer (`role: executer` in its trace) keeps that name; a run whose build
    stage ran as `developer[integration]` is the **Integration pass**, counted by its label - the family
    folds to `developer` and would merge it with the children."""
    from autonomous_agent.config import INTEGRATION_LABEL

    (tmp_path / "recorded").mkdir()
    (tmp_path / "new").mkdir()
    recorded = _synthetic_run(tmp_path / "recorded")
    text = render(collect(recorded))
    stages = _section(_section(text, "## Arm X"), "### Stages", level="### ")
    assert any("Executer" in ln for ln in stages.splitlines())
    assert "Integration pass" not in stages

    run = _synthetic_run(tmp_path / "new")
    trace = next((run / "aa-runs").glob("*-x-1")) / "trace.jsonl"
    rewritten = trace.read_text(encoding="utf-8").replace(
        '"role": "executer"', f'"role": "{INTEGRATION_LABEL}"'
    )
    assert rewritten != trace.read_text(encoding="utf-8")
    mtime = trace.stat().st_mtime
    trace.write_text(rewritten, encoding="utf-8")
    os.utime(trace, (mtime, mtime))
    text = render(collect(run))
    arm_x = _section(text, "## Arm X")
    stages = _section(arm_x, "### Stages", level="### ")
    row = next(ln for ln in stages.splitlines() if "Integration pass" in ln)
    assert "Executer" not in stages
    assert "| 60 s |" in row and "| 2 |" in row, row
    assert "build ok" in row or "build" in row
    gantt = next(f for f in _fences(text) if "section Roles" in f)
    roles = gantt.split("section Roles", 1)[1].split("section ", 1)[0]
    assert re.search(r"Integration pass :done, 2026-09-21 10:03, 1m", roles)
    # The Developer fan-out counts its children alone: the pass's two calls are its own row's.
    developer = next(ln for ln in stages.splitlines() if "Developer fan-out" in ln)
    assert "| 9 |" in developer, developer
    assert "Executer" not in roles
