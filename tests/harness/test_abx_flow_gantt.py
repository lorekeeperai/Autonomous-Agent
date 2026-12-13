"""A mermaid gantt per arm with a colour legend.

`abx_flow.render` emits, after each arm's `flowchart
TD`, one `gantt` per arm — the init directive with the four colours, `title arm <letter> — <run id>
(UTC)`, `dateFormat YYYY-MM-DD HH:mm` (a run may cross midnight), `axisFormat %H:%M` — followed by a
legend table `| Colour | Tag | Means |` and one sentence on where that arm's times come from.

Arm X's bars come from `stages()` (roles, gate milestones, the harness gate), the research dispatches
(`elapsed_s` at the role's start — the trace has no clock) and the backlog's story logs (a refused
attempt is its own `crit` bar). An agent arm's bars come from the stream's per-event `timestamp`:
`activity_runs` classifies consecutive `tool_use` blocks into seven classes, merges a run shorter than
60 s into its same-class neighbours and flags a run answered by an `is_error` result.

Everything here is synthetic: a run directory under `tmp_path`, never a recorded one.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path

from autonomous_agent.harness.abx_flow import (
    GANTT_INIT,
    ActivityRun,
    activity_runs,
    collect,
    render,
)
from autonomous_agent.harness.abx_harness import Trial
from autonomous_agent.harness.accounting import Metrics, Usage
from autonomous_agent.harness.scoring import Score
from tests.harness.test_abx_flow import T0, TASK, _events, _jsonl, _write

TASK_LINE = re.compile(
    r"^\s+[^:]+ :(?:(?:done|active|crit|milestone), )*\d{4}-\d\d-\d\d \d\d:\d\d, \d+m$"
)
SWATCHES = ("#4C78A8", "#59A14F", "#F2A93B", "#E15759")


def _iso(offset_s: float) -> str:
    return datetime.fromtimestamp(T0 + offset_s, UTC).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def _tool_use(offset_s: float, name: str, tool_id: str) -> dict[str, object]:
    return {
        "type": "assistant",
        "timestamp": _iso(offset_s),
        "message": {
            "content": [{"type": "tool_use", "id": tool_id, "name": name, "input": {}}],
        },
    }


def _tool_result(offset_s: float, tool_id: str, *, error: bool = False) -> dict[str, object]:
    block: dict[str, object] = {"type": "tool_result", "tool_use_id": tool_id, "content": "…"}
    if error:
        block["is_error"] = True
    return {"type": "user", "timestamp": _iso(offset_s), "message": {"content": [block]}}


def _agent_stream(*, errored: bool, timestamps: bool = True) -> list[dict[str, object]]:
    """Reads for 3 min, one Lorekeeper call, shell for 4 min (one error when asked), edits, result."""
    ev: list[dict[str, object]] = [{"type": "system", "subtype": "init", "tools": ["Bash", "Read"]}]
    ev += [
        _tool_use(10, "Read", "t1"),
        _tool_result(20, "t1"),
        _tool_use(70, "Grep", "t2"),
        _tool_result(80, "t2"),
        _tool_use(130, "Read", "t3"),
        _tool_result(140, "t3"),
        _tool_use(190, "mcp__lorekeeper__search_code", "t4"),
        _tool_result(200, "t4"),
        _tool_use(250, "Bash", "t5"),
        _tool_result(260, "t5", error=errored),
        _tool_use(400, "Bash", "t6"),
        _tool_result(410, "t6"),
        # a 20-second Read between two shell runs: merged into the shell run around it
        _tool_use(430, "Read", "t7"),
        _tool_result(440, "t7"),
        _tool_use(450, "Bash", "t8"),
        _tool_result(460, "t8"),
        _tool_use(490, "Edit", "t9"),
        _tool_result(500, "t9"),
        _tool_use(530, "Write", "t10"),
        _tool_result(540, "t10"),
        {
            "type": "result",
            "timestamp": _iso(600),
            "duration_ms": 590_000,
            "num_turns": 21,
            "total_cost_usd": 3.1688,
            "is_error": False,
        },
    ]
    if not timestamps:
        for e in ev:
            e.pop("timestamp", None)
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
        "21/09/2026 10:15 | 1/3 tasks ticked · 1 file |\n"
        "| S-3 | [S-3](design_tasks/S-3.md) | Unaffected paths | P2 | ~~S-1~~ | ~1h | error | "
        "21/09/2026 10:10 | failed after 3 attempts |\n"
    )


def _story_log(story: str, lines: list[str]) -> str:
    body = "\n".join(f"- {line}" for line in lines)
    return f"# {story}: a story\n\n## Log\n{body}\n"


def _synthetic_run(root: Path, *, timestamps: bool = True, bedrock: bool = True) -> Path:
    run = root / "smoketest-demo-task-21092026T1000"
    run.mkdir(parents=True)
    aa_run = run / "aa-runs" / f"{TASK}-x-1"
    _write(
        run / "run-meta.json",
        json.dumps(
            {
                "started_at": T0,
                "task": TASK,
                "arms": ["a", "b", "x"],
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
                    "a": {"started_at": T0 + 10, "finished_at": T0 + 700, "trials": 1},
                    "b": {"started_at": T0 + 10, "finished_at": T0 + 700, "trials": 1},
                    "x": {"started_at": T0 + 10, "finished_at": T0 + 1100, "trials": 1},
                },
            }
        ),
    )

    def agent(arm: str) -> Trial:
        t = Trial(
            task_id=TASK,
            arm=arm,
            trial=1,
            status="ok",
            metrics=Metrics(
                wall_clock_s=600.0,
                usage=Usage(input_tokens=1000, output_tokens=500, cache_read_tokens=20000),
                cost_usd=3.1688,
                tool_calls=10,
                denied_tool_calls=0,
                turns=21,
            ),
            score=Score(
                touched=["ts-contacts-service"],
                expected=["ts-contacts-service"],
                gate_ran=True,
                compiled=True,
            ),
            artifacts={
                "stream": f"stream-{arm}-1.jsonl",
                "worktree": f"wt-{arm}-1",
                "tools": f"tools-{arm}-1.json",
            },
            tool_usage={"by_tool": {"Bash": 4, "Read": 3}, "hook_injections": 0},
        )
        if bedrock:
            t.bedrock_cost_usd = 1.2345
            t.pricing_source = "price-list-api 2026-09-26"
        return t

    arm_x = Trial(
        task_id=TASK,
        arm="x",
        trial=1,
        status="ok",
        metrics=Metrics(
            wall_clock_s=1000.0,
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
        developer_fan_out={"attempts": {"S-1": 2, "S-2": 1, "S-3": 3}, "stopped": False},
        complete=False,
    )
    if bedrock:
        arm_x.bedrock_cost_usd = 42.5
        arm_x.pricing_source = "static table (price list of 2026-09-11)"
    _write(
        run / "trials.jsonl",
        _jsonl([agent("a").as_dict(), agent("b").as_dict(), arm_x.as_dict()]),
        mtime=T0 + 1110,
    )
    for arm, errored in (("a", True), ("b", False)):
        _write(
            run / f"stream-{arm}-1.jsonl",
            _jsonl(_agent_stream(errored=errored, timestamps=timestamps)),
            mtime=T0 + 610,
        )
        _write(
            run / f"tools-{arm}-1.json",
            json.dumps(
                {
                    "by_tool": {"Bash": 4, "Read": 3, "Grep": 1, "Edit": 1, "Write": 1},
                    "by_server": {"builtin": {"Bash": 4, "Read": 3}},
                    "first_calls": ["Read", "Grep", "Read"],
                    "lorekeeper_first": None,
                    "lorekeeper_denied": arm == "a",
                    "hook_injections": 0,
                }
            ),
        )
        _write(
            run / f"diff-{arm}-1.patch",
            "diff --git a/svc/A.java b/svc/A.java\n--- a/svc/A.java\n+++ b/svc/A.java\n@@ -1 +1 @@\n-a\n+b\n",
        )
    # Arm X: the artifacts, 60 s apart (stages), the backlog with three story shapes.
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
    _write(aa_run / "trace.jsonl", _jsonl(_events(halted=False)))
    _write(
        aa_run / "tasks.json",
        json.dumps(
            {
                "tasks": [
                    {"id": "S-1/1", "story_ids": ["S-1"], "done": True},
                    {"id": "S-1/2", "story_ids": ["S-1"], "done": True},
                    {"id": "S-2/1", "story_ids": ["S-2"], "done": True},
                    {"id": "S-2/2", "story_ids": ["S-2"], "done": False},
                    {"id": "S-2/3", "story_ids": ["S-2"], "done": False},
                ],
                "unfinished": [{"story_id": "S-2", "reason": "ran out of time"}],
                "deviations": [],
            }
        ),
        mtime=T0 + 1000,
    )
    _write(
        aa_run / "status.md",
        "# Run report — demo-task-x-1 · ok\n\n"
        "**Mode:** implemented · **Build:** ok · **Tests passed:** 9 · **Tests failed:** 0\n",
        mtime=T0 + 1060,
    )
    _write(aa_run / "DESIGN_BACKLOG.md", _backlog())
    _write(
        aa_run / "design_tasks" / "S-1.md",
        _story_log(
            "S-1",
            [
                "21/09/2026 10:02 — started — attempt 1 of 3",
                "21/09/2026 10:04 — started — attempt 1 of 3 failed: ValidationError: a plan-only run builds nothing",
                "21/09/2026 10:04 — started — attempt 2 of 3",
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
                "21/09/2026 10:10 — error — failed after 3 attempts",
            ],
        ),
    )
    _write(
        aa_run / "diff.patch",
        "diff --git a/svc/A.java b/svc/A.java\n--- a/svc/A.java\n+++ b/svc/A.java\n@@ -1 +1 @@\n-a\n+b\n",
    )
    return run


def _gantts(text: str) -> list[str]:
    return [
        f for f in re.findall(r"```mermaid\n(.*?)```", text, flags=re.DOTALL) if "\ngantt\n" in f
    ]


def _legends(text: str) -> list[str]:
    return re.findall(r"\| Colour \| Tag \| Means \|\n(?:\|.*\|\n)+", text)


def test_every_arm_gets_a_gantt_with_the_init_directive_title_and_formats(tmp_path: Path) -> None:
    run = _synthetic_run(tmp_path)
    text = render(collect(run))
    gantts = _gantts(text)
    assert len(gantts) == 3
    for letter, g in zip("ABX", gantts, strict=True):
        assert g.startswith(GANTT_INIT + "\ngantt\n"), g[:80]
        assert f"    title arm {letter} — smoketest-demo-task-21092026T1000 (UTC)" in g
        assert "    dateFormat YYYY-MM-DD HH:mm" in g and "    axisFormat %H:%M" in g
    # one gantt right after each arm's flowchart, inside "## Flow charts"
    charts = text.split("## Flow charts", 1)[1]
    kinds = re.findall(r"```mermaid\n(\S+)", charts)
    assert kinds == ["flowchart", "%%{init:", "flowchart", "%%{init:", "flowchart", "%%{init:"]


def test_arm_x_sections_roles_research_p0_chain_and_waves(tmp_path: Path) -> None:
    run = _synthetic_run(tmp_path)
    g = _gantts(render(collect(run)))[2]
    for section in ("Roles", "Research", "P0 chain", "P1/P2 waves"):
        assert f"    section {section}\n" in g, section
    roles = g.split("section Roles", 1)[1].split("section ", 1)[0]
    assert re.search(r"Business Agent :done, 2026-09-21 10:00, 1m", roles)
    assert re.search(r"Solutions-Architect :done, 2026-09-21 10:01, 1m", roles)
    assert re.search(r"Developer fan-out :done, 2026-09-21 10:02, 15m", roles)
    assert re.search(r"Executer :done, 2026-09-21 10:16, 1m", roles)
    assert re.search(r"req_gate :milestone, 2026-09-21 10:01, 0m", roles)
    assert re.search(r"Harness gate \+ scoring :2026-09-21 10:17, 1m", roles)
    research = g.split("section Research", 1)[1].split("section ", 1)[0]
    assert re.search(r"business dispatch \(2 jobs, cap 5\) :2026-09-21 10:00, \d+m", research)
    assert re.search(
        r"architect_design dispatch \(1 jobs, cap 5\) :2026-09-21 10:01, \d+m", research
    )
    p0 = g.split("section P0 chain", 1)[1].split("section ", 1)[0]
    assert "S-1 (retried) :done, 2026-09-21 10:04, 2m" in p0
    waves = g.split("section P1/P2 waves", 1)[1]
    assert "S-2 (partial) :active, 2026-09-21 10:06, 9m" in waves
    assert "S-3 :crit, 2026-09-21 10:06, 4m" in waves


def test_a_refused_attempt_is_its_own_crit_bar(tmp_path: Path) -> None:
    run = _synthetic_run(tmp_path)
    g = _gantts(render(collect(run)))[2]
    p0 = g.split("section P0 chain", 1)[1].split("section ", 1)[0]
    lines = [ln.strip() for ln in p0.splitlines() if ln.strip()]
    assert lines[0] == "S-1 attempt 1 (refused) :crit, 2026-09-21 10:02, 2m"
    assert lines[1] == "S-1 (retried) :done, 2026-09-21 10:04, 2m"


def test_agent_activity_runs_classify_merge_and_flag_errors() -> None:
    runs = activity_runs(_agent_stream(errored=True))
    kinds = [(r.kind, r.calls, r.errored) for r in runs]
    # read×3 (Read, Grep, Read), lorekeeper×1, shell×4 (Bash, Bash, the 20 s Read folded in, Bash), edit×2
    assert kinds == [
        ("read", 3, False),
        ("lorekeeper", 1, False),
        ("shell", 4, True),
        ("edit", 2, False),
    ]
    assert isinstance(runs[0], ActivityRun)
    assert runs[0].start_ts == T0 + 10 and runs[0].end_ts == T0 + 190
    assert runs[-1].end_ts == T0 + 600, "the last run ends at the result event"
    assert activity_runs([]) == ()
    assert activity_runs(_agent_stream(errored=False, timestamps=False)) == ()


def test_agent_gantt_sections_session_activity_gate(tmp_path: Path) -> None:
    run = _synthetic_run(tmp_path)
    gantts = _gantts(render(collect(run)))
    a, b = gantts[0], gantts[1]
    for g in (a, b):
        assert (
            "    section Session\n" in g
            and "    section Activity\n" in g
            and "    section Gate\n" in g
        )
        assert re.search(r"Claude Code session :2026-09-21 10:00, 10m", g)
        assert re.search(r"read ×3 :2026-09-21 10:00, 3m", g)
        assert re.search(r"lorekeeper ×1 :2026-09-21 10:03, 1m", g)
        assert re.search(r"edit ×2 :2026-09-21 10:08, 2m", g)
        assert re.search(r"Harness gate \+ scoring :2026-09-21 10:10, 2m", g)
        assert re.search(r"Verdict ok :milestone, 2026-09-21 10:11, 0m", g)
    assert re.search(
        r"shell ×4 :crit, 2026-09-21 10:04, 4m", a
    ), "arm A's shell run answered by is_error"
    assert re.search(r"shell ×4 :2026-09-21 10:04, 4m", b)


def test_a_stream_without_timestamps_omits_activity_and_says_so(tmp_path: Path) -> None:
    run = _synthetic_run(tmp_path, timestamps=False)
    text = render(collect(run))
    a = _gantts(text)[0]
    assert "    section Session\n" in a and "    section Gate\n" in a
    assert "section Activity" not in a
    assert "records no per-event timestamp" in text


def test_every_task_line_is_valid_mermaid_and_every_gantt_has_a_legend(tmp_path: Path) -> None:
    run = _synthetic_run(tmp_path)
    text = render(collect(run))
    for g in _gantts(text):
        body = g.split("\ngantt\n", 1)[1]
        for ln in body.splitlines():
            if not ln.strip() or ln.strip().startswith(
                ("title", "dateFormat", "axisFormat", "section")
            ):
                continue
            assert TASK_LINE.match(ln), ln
    legends = _legends(text)
    assert len(legends) == 3
    for legend in legends:
        for swatch in SWATCHES:
            assert swatch in legend
        assert (
            "`done`" in legend
            and "`active`" in legend
            and "`crit`" in legend
            and "`milestone`" in legend
        )
        assert "self-report" in legend
    assert text.count("Where the times come from:") == 3
    assert "artifact mtimes" in text and "per-event `timestamp`" in text


def test_the_result_line_shows_the_bedrock_figure_and_its_source(tmp_path: Path) -> None:
    run = _synthetic_run(tmp_path)
    text = render(collect(run))
    assert "**Arm A:** ok in" in text
    assert "Bedrock $1.2345 (price-list-api 2026-09-26)" in text
    assert "Bedrock $42.5000 (static table (price list of 2026-09-11))" in text
    plain = render(collect(_synthetic_run(tmp_path / "plain", bedrock=False)))
    assert "Bedrock $" not in plain, "an old journal without the fields shows no Bedrock figure"
