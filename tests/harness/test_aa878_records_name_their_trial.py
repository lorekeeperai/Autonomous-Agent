"""A record of a run with several trials reads, and names, the files of its own trial.

The report's patch census opens the patch of its row's trial and its sources line names that
trial's files; the harness chart's arm, gate and score bars say which trial they belong to; the
generated stage table takes the arm's last journalled trial, as the facts dump does; and a trial's
`x.containers` lists the agent arms' hosted sessions of that trial.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import (
    abx_flow,
    flow_facts,
    flow_gantt,
    run_record,
)
from autonomous_agent.harness import (
    arm_run as abx_benchmark,
)
from autonomous_agent.harness.abx_harness import Gate, Metrics, Trial
from autonomous_agent.harness.activity_log import Event, read_events
from tests.harness import test_harness_activity_events as activity_events
from tests.harness.launch_support import SAMPLE_CORPUS, SAMPLE_TASK
from tests.harness.recorded_runs import run_dirs
from tests.harness.test_aa863_facts_dump_per_trial import TASK, _diff, _multi_trial, run_of

REGISTERED = SAMPLE_TASK
NOTE = abx_benchmark.GATE_SPAN_NOTE


def _trial(arm: str, trial: int) -> Trial:
    return Trial(task_id=REGISTERED.id, arm=arm, trial=trial, status="ok", metrics=Metrics())


def _render(run_dir: Path, trials: dict[str, list[Trial]]) -> str:
    return abx_benchmark.render_report(
        task=REGISTERED,
        corpus=SAMPLE_CORPUS,
        trials=trials,
        gate=Gate(enabled=False),
        model="us.anthropic.claude-fable-5-2",
        layout="mono",
        run_id="one",
        run_dir=run_dir,
        artifacts_dir=run_dir / "artifacts",
        timeouts={"a": 5400, "b": 5400, "x": 9000},
        deviations=[],
        started_at=0.0,
        arms=("b", "x"),
    )


def _sources(report: str) -> str:
    return next(line for line in report.splitlines() if line.startswith("*Sources: "))


# --- the report -----------------------------------------------------------------------------------


def test_a_trial_two_row_is_counted_against_its_own_patch(tmp_path: Path) -> None:
    (tmp_path / "diff-b-1.patch").write_text(_diff("part/one.txt"), encoding="utf-8")
    (tmp_path / "diff-b-2.patch").write_text(
        _diff("part/a.txt", "part/target/b.txt", "part/target/c.txt"), encoding="utf-8"
    )
    assert abx_benchmark.patch_census(tmp_path, _trial("b", 1)) == (1, 0)
    assert abx_benchmark.patch_census(tmp_path, _trial("b", 2)) == (3, 2)
    # A trial without a patch, and no row at all: nothing counted, never another trial's file.
    assert abx_benchmark.patch_census(tmp_path, _trial("b", 3)) == (0, 0)
    assert abx_benchmark.patch_census(tmp_path, None) == (0, 0)


def test_the_sources_line_names_the_files_of_the_trials_it_rendered(tmp_path: Path) -> None:
    one = _render(tmp_path, {"b": [_trial("b", 1)], "x": [_trial("x", 1)]})
    assert f"`{tmp_path}/diff-*-1.patch`, `{tmp_path}/stream-b-1.jsonl` (pre-rename" in _sources(
        one
    )
    assert "it is not missing from the evidence, only from the counters: `stream-b-1.jsonl`" in one
    both = _render(
        tmp_path,
        {"b": [_trial("b", 1), _trial("b", 2)], "x": [_trial("x", 1), _trial("x", 2)]},
    )
    assert f"`{tmp_path}/diff-*-2.patch`, `{tmp_path}/stream-b-2.jsonl` (pre-rename" in _sources(
        both
    )
    assert "-1.patch" not in _sources(both) and "stream-b-1.jsonl" not in _sources(both)
    assert "only from the counters: `stream-b-2.jsonl`" in both
    # The arms' last rows are of different trials: each patch is named, none by a pattern.
    mixed = _sources(
        _render(tmp_path, {"b": [_trial("b", 1), _trial("b", 2)], "x": [_trial("x", 1)]})
    )
    assert f"`{tmp_path}/diff-b-2.patch`, `{tmp_path}/diff-x-1.patch`" in mixed
    assert f"`{tmp_path}/stream-b-2.jsonl`" in mixed and "diff-*" not in mixed


def test_the_recorded_multi_trial_reports_count_each_row_against_its_own_patch() -> None:
    multi = [r for r in run_dirs() if _multi_trial(r.path) and (r.path / "trials.jsonl").is_file()]
    if not multi:
        pytest.skip("no recorded multi-trial run in this checkout")
    for recorded in multi:
        for row in abx_benchmark.load_journal(recorded.path):
            patch = recorded.path / f"diff-{row.disk_arm}-{row.trial}.patch"
            if not patch.is_file():
                continue
            headers = [
                line
                for line in patch.read_text(errors="replace").splitlines()
                if line.startswith("+++ ")
            ]
            files, generated = abx_benchmark.patch_census(recorded.path, row)
            assert files == len(headers), (recorded.id, row.arm, row.trial)
            assert generated <= files


# --- the activity log -----------------------------------------------------------------------------


def _trial_marks(root: Path) -> list[tuple[str, str, str | None]]:
    events = read_events(root / "runs" / activity_events.RUN_ID)
    return [
        (e.step, e.phase, (e.data or {}).get("trial"))
        for e in events
        if e.step in ("arm.a", "gate.a", "score.a")
    ]


def test_a_run_of_several_trials_writes_the_trial_on_its_arm_gate_and_score_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code = activity_events._drive(tmp_path, monkeypatch, "--trials", "2", arms="a", maven=True)
    assert code == abx_benchmark.EXIT_OK
    per_trial = [
        ("arm.a", "start"),
        ("gate.a", "start"),
        ("gate.a", "end"),
        ("score.a", "mark"),
        ("arm.a", "end"),
    ]
    marks = _trial_marks(tmp_path)
    assert [(step, phase) for step, phase, _ in marks] == per_trial * 2
    # The gate's start is the derived mark; its end - the span's data - names the trial.
    named = [trial for step, phase, trial in marks if (step, phase) != ("gate.a", "start")]
    assert named == ["1"] * 4 + ["2"] * 4


def test_a_run_of_one_trial_per_arm_writes_no_trial_on_any_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code = activity_events._drive(tmp_path, monkeypatch, arms="a", maven=True)
    assert code == abx_benchmark.EXIT_OK
    marks = _trial_marks(tmp_path)
    assert len(marks) == 5 and all(trial is None for _step, _phase, trial in marks), marks
    events = read_events(tmp_path / "runs" / activity_events.RUN_ID)
    assert all("trial" not in (e.data or {}) for e in events)


# --- the harness chart ----------------------------------------------------------------------------


def _ts(second: int) -> str:
    return f"2026-11-12T10:{second // 60:02d}:{second % 60:02d}.000000+00:00"


def _trial_events(arm: str, start: int, trial: str | None, *, status: str = "ok") -> list[Event]:
    """One trial's events as the harness writes them: the arm span around its gate and score."""
    named = {"trial": trial} if trial is not None else {}
    return [
        Event(_ts(start), "harness", f"arm.{arm}", "start", None, dict(named) or None),
        Event(_ts(start + 20), "harness", f"gate.{arm}", "start", NOTE, None),
        Event(
            _ts(start + 50),
            "harness",
            f"gate.{arm}",
            "end",
            None,
            {"summary": "34 tests; 0 failing; 0 regressions", **named},
        ),
        Event(
            _ts(start + 50),
            "harness",
            f"score.{arm}",
            "mark",
            None,
            {"recall": "1.0", "gate": "34 tests; 0 failing", **named},
        ),
        Event(
            _ts(start + 51),
            "harness",
            f"arm.{arm}",
            "end",
            None,
            {"status": status, "wall_clock_s": "20.0", **named},
        ),
    ]


def _harness(facts: dict[str, Any], events: list[Event]) -> tuple[str, list[str], str]:
    block = flow_gantt.render_key("harness", facts, events)
    assert flow_gantt.lint_block(block) == [], flow_gantt.lint_block(block)
    bars = [line.strip() for line in block.splitlines() if line.startswith("    ")]
    times = next(line for line in block.splitlines() if line.startswith("Times: "))
    return block, bars, times


def test_bars_of_a_log_without_trials_are_labelled_by_the_order_of_an_arms_spans() -> None:
    events = [*_trial_events("x", 0, None), *_trial_events("b", 5, None)]
    events += [*_trial_events("x", 60, None), *_trial_events("b", 70, None)]
    events.sort(key=lambda e: e.ts)
    _block, bars, times = _harness({"run": {"id": "demo", "trials": {"b": 2, "x": 2}}}, events)
    for arm in ("X", "B"):
        for n in (1, 2):
            assert sum(bar.startswith(f"arm {arm} trial {n} (status ok") for bar in bars) == 1
            assert sum(bar.startswith(f"gate {arm} trial {n} (summary") for bar in bars) == 1
            assert sum(bar.startswith(f"score {arm} trial {n} (recall") for bar in bars) == 1
            assert sum(bar.startswith(f"arm {arm} trial {n} started") for bar in bars) == 1
    assert "inferred" in times and "the n-th `arm.<arm>` span" in times


def test_bars_of_a_log_that_names_trials_take_the_trial_from_the_event() -> None:
    # Deferred gates: trial 2's session ends before trial 1's gate does, so order says nothing.
    one, two = _trial_events("x", 0, "1"), _trial_events("x", 30, "2")
    events = [one[0], one[4], two[0], two[4], *two[1:4], *one[1:4]]
    _block, bars, times = _harness({"run": {"id": "demo", "trials": {"x": 2}}}, events)
    gates = {bar[: len("gate X trial 1")]: bar for bar in bars if bar.startswith("gate X trial")}
    assert sorted(gates) == ["gate X trial 1", "gate X trial 2"]
    assert "10:00:20" in gates["gate X trial 1"] and "10:00:50" in gates["gate X trial 2"]
    assert sum(bar.startswith("score X trial 2 (recall") for bar in bars) == 1
    assert sum(bar.startswith("arm X trial 1 (status ok") for bar in bars) == 1
    # The trial is in the bar's name once, not again among its data.
    assert not any(", trial " in bar or "(trial " in bar for bar in bars), bars
    assert "inferred" not in times


def test_a_one_trial_harness_chart_names_no_trial() -> None:
    events = [*_trial_events("x", 0, None), *_trial_events("b", 60, None)]
    block, bars, times = _harness({"run": {"id": "demo"}}, events)
    assert " trial " not in block and "inferred" not in times
    assert any(bar.startswith("arm X (status ok") for bar in bars)
    assert any(bar.startswith("gate X (summary") for bar in bars)


def test_the_fallback_of_a_run_without_a_log_names_the_stream_of_the_trial_it_draws(
    tmp_path: Path,
) -> None:
    two = run_of(tmp_path / "two", 2)
    block, bars, times = _harness(flow_facts.collect(two), [])
    assert any(bar.startswith("arm A trial 2 session (stream-a-2.jsonl") for bar in bars), bars
    assert "stream-a-1.jsonl" not in block
    assert "`stream-<arm>-<trial>.jsonl`" in times
    one = run_of(tmp_path / "one", 1)
    block, bars, times = _harness(flow_facts.collect(one), [])
    assert any(bar.startswith("arm A session (stream-a-1.jsonl") for bar in bars), bars
    assert "(`stream-<arm>-1.jsonl`)" in times and " trial " not in block


def test_the_recorded_multi_trial_harness_charts_name_every_trial() -> None:
    multi = [r for r in run_dirs() if _multi_trial(r.path) and (r.path / "trials.jsonl").is_file()]
    multi = [r for r in multi if (r.path / "harness-activity.jsonl").is_file()]
    if not multi:
        pytest.skip("no recorded multi-trial run with an activity log in this checkout")
    for recorded in multi:
        facts = flow_facts.collect(recorded.path)
        _block, bars, _times = _harness(facts, read_events(recorded.path))
        for arm, found in run_record.trial_numbers(recorded.path).items():
            spans = [bar for bar in bars if bar.startswith(f"arm {arm.upper()} trial ")]
            spans = [bar for bar in spans if " started " not in bar]
            if not spans:
                continue
            numbers = [int(bar.split()[3]) for bar in spans]
            assert numbers == sorted(numbers) and set(numbers) <= set(found), (recorded.id, arm)
            assert not any(bar.startswith(f"arm {arm.upper()} (") for bar in bars), recorded.id


# --- the stage table ------------------------------------------------------------------------------


def _reordered(run_dir: Path) -> None:
    """The journal with arm X's trial 1 journalled after its trial 2 (a trial run again last)."""
    path = run_dir / "trials.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    first = [row for row in rows if (row["arm"], row["trial"]) == ("x", 1)]
    rest = [row for row in rows if (row["arm"], row["trial"]) != ("x", 1)]
    path.write_text("".join(json.dumps(row) + "\n" for row in rest + first), encoding="utf-8")


def test_the_stage_table_is_of_the_trial_the_dump_reads_and_says_which(tmp_path: Path) -> None:
    run_dir = run_of(tmp_path, 2)
    _reordered(run_dir)
    facts = flow_facts.collect(run_dir)
    assert facts["x"]["trial"] == 1 and facts["arms"]["x"]["trial"] == 1
    inventory = abx_flow.collect(run_dir)
    by_arm = {arm.arm: arm for arm in inventory.arms}
    assert by_arm["x"].trial == facts["x"]["trial"]
    assert by_arm["x"].x is not None and str(by_arm["x"].x.aa_run_dir).endswith(f"{TASK}-x-1")
    assert by_arm["x"].trials == 2
    text = abx_flow.render(inventory)
    stages = text.split("### Stages\n", 1)[1].split("\n|", 1)[0]
    assert "Trial 1 of 2" in stages and "last journalled" in stages and "`x.trial`" in stages


def test_a_one_trial_stage_table_has_no_caption(tmp_path: Path) -> None:
    run_dir = run_of(tmp_path, 1)
    text = abx_flow.render(abx_flow.collect(run_dir))
    assert "### Stages\n\n| # | Stage (node)" in text
    assert "last journalled" not in text


# --- the hosted sessions of the agent arms --------------------------------------------------------


def _arm_exit(run_dir: Path, arm: str, trial: int) -> str:
    launch = f"launch-{arm}-{trial}"
    (run_dir / launch).mkdir()
    (run_dir / launch / "arm-exit.json").write_text(
        json.dumps(
            {
                "arm": arm,
                "trial": trial,
                "launch_id": launch,
                "started_at": 1794477600.0 + 600 * trial,
                "finished_at": 1794477660.0 + 600 * trial,
                "returncode": 0,
            }
        ),
        encoding="utf-8",
    )
    return launch


def test_each_trials_block_lists_the_hosted_sessions_of_its_own_trial(tmp_path: Path) -> None:
    run_dir = run_of(tmp_path, 2)
    names = {(arm, n): _arm_exit(run_dir, arm, n) for arm in ("a", "b") for n in (1, 2)}
    facts = flow_facts.collect(run_dir)
    for n in (1, 2):
        containers = facts["trials"]["x"][str(n)]["x"]["containers"]
        arm_sessions = sorted(k for k, c in containers.items() if c.get("kind") == "arm")
        assert arm_sessions == sorted([names[("a", n)], names[("b", n)]]), n
        assert {containers[k]["attempt"] for k in arm_sessions} == {n}
    assert facts["x"]["trial"] == 2
    assert facts["x"]["containers"] == facts["trials"]["x"]["2"]["x"]["containers"]


def test_a_one_trial_block_lists_every_hosted_session_it_always_did(tmp_path: Path) -> None:
    run_dir = run_of(tmp_path, 1)
    names = sorted(_arm_exit(run_dir, arm, 1) for arm in ("a", "b"))
    facts = flow_facts.collect(run_dir)
    assert "trials" not in facts
    assert sorted(k for k, c in facts["x"]["containers"].items() if c["kind"] == "arm") == names
