"""`--trials N` per arm, resume by `--run-id`, the arm-X cost ceiling between trials, and the
per-arm mapping as lists.

`autonomous_agent/harness/arm_run.py` runs a trial loop per arm - the resume skip through
`already_recorded`, the `cost_ceiling_stop` check before each trial (a `budget_stopped` row for the
prevented trial, that arm's loop ends, the other arms continue), one `_one_trial` per trial
journalled as it finishes. `render_report` reads each arm's **last** row in every section outside
the multi-trial block, so a one-trial-per-arm render carries no trace of the list shape.

Every driver of `_run_task` here goes through `preflight_fakes.py` and a
stubbed `_one_trial`: no container, no network, no model, no box credentials.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import processes
from autonomous_agent.grounding.lorekeeper import LOREKEEPER_READ_TOOLS
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.abx_harness import (
    BUDGET_STOPPED_STATUS,
    KNOWN_ARMS,
    Gate,
    Metrics,
    Trial,
    Usage,
    load_journal,
)
from autonomous_agent.harness.abx_orchestrator import ArmOutcome, Journal
from autonomous_agent.harness.arm_run import (
    EXIT_HARNESS_ERROR,
    EXIT_OK,
    EXIT_TRIAL_FAILED,
    RUN_META_NAME,
    build_parser,
    exit_code_for,
    render_report,
    trials_from_outcomes,
)
from tests.harness.launch_support import SAMPLE_CORPUS, SAMPLE_TASK, register_sample_task
from tests.harness.preflight_fakes import (
    STORE_INITIALIZE_RESULT_LINE,
    stub_pre_spend_probes,
)

# The fixture's id travels through `--tasks`, so the task and its corpus are registered for each test.
TASK = SAMPLE_TASK
CORPUS = SAMPLE_CORPUS


@pytest.fixture(autouse=True)
def _sample_task_registered(monkeypatch: pytest.MonkeyPatch) -> None:
    register_sample_task(monkeypatch)


#: What a healthy store probe prints: the `initialize` result, then the `tools/list` result naming
#: every read tool (the probe requires them) - so a grounded selection passes the probe.
_TOOLS_LINE = json.dumps(
    {
        "jsonrpc": "2.0",
        "id": 2,
        "result": {"tools": [{"name": name} for name in sorted(LOREKEEPER_READ_TOOLS)]},
    },
    separators=(",", ":"),
)


def _store_with_tools(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return processes.completed(
        list(argv),
        0,
        stdout=STORE_INITIALIZE_RESULT_LINE + "\n" + _TOOLS_LINE + "\n",
        stderr="INFO serving MCP\n",
    )


#: The `## ` headings of a one-trial `--arm b+x` render: the list shape adds none of its own, and
#: the multi-trial block is absent at n=1.
HEADINGS_AT_N_1 = [
    "## Executive summary",
    "## Infrastructure cost of the knowledge base",
    "## Runs at a glance",
    "## Run 1 - `one`",
    "## Cross-run conclusions",
    "## What this does not establish",
    "## What has to change before another run is worth its cost",
    "## Artifacts of this execution",
]
#: Two million tokens each way price at roughly $66 on the static table - above a $50 ceiling.
HEAVY_USAGE = Usage(input_tokens=2_000_000, output_tokens=2_000_000)
WARNING_PREFIX = "> warning: {n} trial(s) per arm. Agent runs vary enough that fewer than 5"


def _row(arm: str, trial: int, status: str = "ok", **metrics: Any) -> Trial:
    return Trial(task_id=TASK.id, arm=arm, trial=trial, status=status, metrics=Metrics(**metrics))


def _outcome(arm: str, rows: Sequence[Trial], error: str = "") -> ArmOutcome:
    return ArmOutcome(arm=arm, started_at=0.0, finished_at=1.0, trials=list(rows), error=error)


def _drive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *argv: str,
    usage: Usage | None = None,
) -> tuple[int, list[tuple[str, int]], Path]:
    """`abx_benchmark.main` with every pre-spend probe faked and `_one_trial` stubbed: the stub
    journals an `ok` row carrying `usage` through the `append` it is handed, as the real one does,
    and records `(arm, trial)` in call order. Returns the exit code, those calls and the runs root.
    """
    corpus_dir = tmp_path / "corpus"
    (corpus_dir / ".git").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(abx_benchmark, "corpus_root", lambda corpus: corpus_dir)
    monkeypatch.setattr(abx_benchmark, "other_mcp_servers", lambda project=None: {})
    stub_pre_spend_probes(monkeypatch)
    # The shared fake answers `initialize` alone; a grounded selection's probe needs the tool list too.
    monkeypatch.setattr(abx_benchmark, "store_probe_runner", _store_with_tools)
    monkeypatch.delenv("AA_ARM_CACHE_BASELINE", raising=False)
    for key, value in (
        ("LOREKEEPER_S3_KB_BUCKET", "fixture-bucket"),
        ("LOREKEEPER_AWS_REGION", "eu-west-1"),
        ("AWS_REGION", "eu-west-1"),
        ("AA_ARM_IMAGE", "aa-arm:test"),
    ):
        monkeypatch.setenv(key, value)
    for key in ("LOREKEEPER_S3_VECTOR_BUCKET", "LOREKEEPER_LOCAL_KB_DIR"):
        monkeypatch.delenv(key, raising=False)
    seen: list[tuple[str, int]] = []

    def fake_one_trial(
        arm: str,
        task: Any,
        corpus: Any,
        root: Path,
        run_dir: Path,
        gate: Gate,
        model: str | None,
        artifacts_dir: Path,
        *,
        append: Any,
        trial: int = 1,
        **kwargs: Any,
    ) -> Trial:
        seen.append((arm, trial))
        row = Trial(
            task_id=task.id,
            arm=arm,
            trial=trial,
            status="ok",
            metrics=Metrics(usage=usage if usage is not None else Usage()),
        )
        append(row)
        return row

    monkeypatch.setattr(abx_benchmark, "_one_trial", fake_one_trial)
    monkeypatch.setattr(abx_benchmark, "run_trial", lambda *a, **k: pytest.fail("run_trial ran"))
    runs = tmp_path / "runs"
    code = abx_benchmark.main(
        [
            "--tasks",
            TASK.id,
            "--corpus",
            CORPUS.name,
            "--layout",
            "mono",
            "--skip-maven",
            "--no-sandbox",
            "--sequential",
            "--runs-dir",
            str(runs),
            "--report",
            str(tmp_path / "r.md"),
            *argv,
        ]
    )
    return code, seen, runs


def test_trials_defaults_to_one_and_the_three_flags_parse() -> None:
    """`--trials` defaults to 1 (a plain run stays one execution per arm) and no ceiling is set;
    the three flags parse; `--run-id`'s help names it the resume key."""
    parser = build_parser()
    default = parser.parse_args([])
    assert default.trials == 1
    assert default.arm_x_budget_usd is None and default.arm_x_trial_budget_usd is None
    five = parser.parse_args(
        ["--trials", "5", "--arm-x-budget-usd", "100", "--arm-x-trial-budget-usd", "30"]
    )
    assert (five.trials, five.arm_x_budget_usd, five.arm_x_trial_budget_usd) == (5, 100.0, 30.0)
    help_text = " ".join(parser.format_help().split())
    assert "resume key" in help_text
    assert "NOT a resume key" not in help_text


def test_the_arm_job_runs_n_trials_and_journals_each(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--trials 3 --arm a`: `_one_trial` runs three times for arm A, trials 1, 2, 3 in order; the
    journal holds the three rows in that order; `trials_from_outcomes` lists them under `a` and
    pre-seeds every other known arm with an empty list."""
    code, seen, runs = _drive(
        tmp_path, monkeypatch, "--arm", "a", "--trials", "3", "--run-id", "n3"
    )
    assert code == EXIT_OK
    assert seen == [("a", 1), ("a", 2), ("a", 3)]
    rows = load_journal(runs / "n3")
    assert [(t.arm, t.trial) for t in rows] == [("a", 1), ("a", 2), ("a", 3)]
    results = json.loads((runs / "n3" / "trials.json").read_text(encoding="utf-8"))
    assert len(results["trials"]) == 3
    trials = trials_from_outcomes({"a": _outcome("a", rows)})
    assert set(trials) == set(KNOWN_ARMS), "pre-seeded over every known arm"
    assert trials["a"] == rows
    assert trials["b"] == [] and trials["x"] == []


def test_a_recorded_trial_is_skipped_on_resume_and_said_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run directory whose journal holds arm A trial 1, resumed with `--run-id <that> --trials 2`:
    only trial 2 runs, stderr says the first was already recorded and skipped, the journal holds both
    rows in trial order, and run-meta is written once - merged over the first invocation's file."""
    runs = tmp_path / "runs"
    run_dir = runs / "resume"
    run_dir.mkdir(parents=True)
    Journal(run_dir, TASK).append(_row("a", 1))
    (run_dir / RUN_META_NAME).write_text(
        json.dumps({"first_invocation": "kept", "arms": ["a", "b"]}), encoding="utf-8"
    )
    writes: list[Path] = []
    real_write = abx_benchmark._write_run_meta

    def counting(where: Path, **kwargs: Any) -> None:
        writes.append(where)
        real_write(where, **kwargs)

    monkeypatch.setattr(abx_benchmark, "_write_run_meta", counting)

    code, seen, _ = _drive(
        tmp_path, monkeypatch, "--arm", "a", "--run-id", "resume", "--trials", "2"
    )
    assert code == EXIT_OK
    assert seen == [("a", 2)], "trial 1 was recorded, so only trial 2 ran"
    err = capsys.readouterr().err
    assert "resuming resume: 1 trial(s) already recorded" in err, err
    assert f"[{TASK.id}] arm a trial 1 - already recorded, skipping" in err, err
    rows = load_journal(run_dir)
    assert [(t.arm, t.trial) for t in rows] == [("a", 1), ("a", 2)]
    assert writes == [run_dir], "run-meta is written once per invocation"
    meta = json.loads((run_dir / RUN_META_NAME).read_text(encoding="utf-8"))
    assert meta["first_invocation"] == "kept", "merged over the existing file, not replaced"
    assert meta["task"] == TASK.id and meta["arms"] == ["a"], "this invocation's facts win"


def test_the_ceiling_prevents_the_next_trial_and_ends_only_that_arm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A `CostCeiling` the first arm-X row exceeds (`--arm-x-budget-usd 50 --arm-x-trial-budget-usd 10`
    against a row pricing ~$66): arm X's second trial is a `budget_stopped` row carrying the stop's
    reason, `_one_trial` never ran it, arm B still ran both of its trials, the run passes (a stop spends
    nothing and is disclosed), and `summarise` received the ceiling - the printed summary's
    `cost_ceiling` block names it."""
    code, seen, runs = _drive(
        tmp_path,
        monkeypatch,
        "--arm",
        "b+x",
        "--trials",
        "2",
        "--run-id",
        "ceiling",
        "--arm-x-budget-usd",
        "50",
        "--arm-x-trial-budget-usd",
        "10",
        usage=HEAVY_USAGE,
    )
    rows = load_journal(runs / "ceiling")
    by_arm = {arm: [t for t in rows if t.arm == arm] for arm in ("b", "x")}
    assert [(t.trial, t.status) for t in by_arm["b"]] == [(1, "ok"), (2, "ok")], "arm B unaffected"
    assert [(t.trial, t.status) for t in by_arm["x"]] == [(1, "ok"), (2, BUDGET_STOPPED_STATUS)]
    assert by_arm["x"][1].reason.startswith("arm-X cost ceiling reached"), by_arm["x"][1].reason
    assert ("x", 1) in seen and ("x", 2) not in seen, "the prevented trial never started"
    assert seen.count(("b", 1)) == 1 and seen.count(("b", 2)) == 1
    assert code == EXIT_OK, "a budget_stopped row alone is not a failure"
    captured = capsys.readouterr()
    assert f"[{TASK.id}] arm x trial 2 - arm-X cost ceiling reached" in captured.err, captured.err
    summary = json.loads(captured.out)
    block = summary["x"]["cost_ceiling"]
    assert block["stopped"] is True and block["at_trial"] == 2 and block["trials_prevented"] == 1
    assert block["ceiling_usd"] == 50.0, "summarise was handed the ceiling"


def test_the_exit_code_walks_every_row_and_tolerates_a_budget_stop() -> None:
    """Two `ok` rows and one `budget_stopped` are `EXIT_OK`; one `error` among three is
    `EXIT_TRIAL_FAILED`; an arm whose job raised is `EXIT_HARNESS_ERROR` whatever the rows; an arm
    asked for with no row at all is still a failure, and a `budget_stopped` row alone is not."""
    stopped = {
        "x": _outcome("x", [_row("x", 1), _row("x", 2), _row("x", 3, BUDGET_STOPPED_STATUS)])
    }
    assert exit_code_for(("x",), trials_from_outcomes(stopped), stopped) == EXIT_OK
    failed = {"x": _outcome("x", [_row("x", 1), _row("x", 2, "error"), _row("x", 3)])}
    assert exit_code_for(("x",), trials_from_outcomes(failed), failed) == EXIT_TRIAL_FAILED
    late = {"x": _outcome("x", [_row("x", 1), _row("x", 2), _row("x", 3, "timeout")])}
    assert exit_code_for(("x",), trials_from_outcomes(late), late) == EXIT_TRIAL_FAILED
    raised = {
        "a": _outcome("a", [], error="RuntimeError: boom"),
        "x": _outcome("x", [_row("x", 1), _row("x", 2)]),
    }
    assert exit_code_for(("a", "x"), trials_from_outcomes(raised), raised) == EXIT_HARNESS_ERROR
    both = {
        "a": _outcome("a", [_row("a", 1, "error")], error="RuntimeError: boom"),
        "x": _outcome("x", [_row("x", 1)]),
    }
    assert exit_code_for(("a", "x"), trials_from_outcomes(both), both) == EXIT_HARNESS_ERROR
    one = {"x": _outcome("x", [_row("x", 1)])}
    assert exit_code_for(("x",), trials_from_outcomes(one), one) == EXIT_OK
    assert exit_code_for(("b", "x"), trials_from_outcomes(one), one) == EXIT_TRIAL_FAILED
    alone = {"x": _outcome("x", [_row("x", 1, BUDGET_STOPPED_STATUS)])}
    assert exit_code_for(("x",), trials_from_outcomes(alone), alone) == EXIT_OK


def test_the_warning_is_printed_only_between_two_and_four_trials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The fewer-than-five warning prints for `--trials 2`, not for `1` (one execution by definition,
    and the report already says so) and not for `5`."""
    for n, expected in ((1, False), (2, True), (5, False)):
        code, seen, _ = _drive(
            tmp_path / str(n), monkeypatch, "--arm", "a", "--trials", str(n), "--run-id", f"w{n}"
        )
        assert code == EXIT_OK and len(seen) == n, (n, code, seen)
        err = capsys.readouterr().err
        assert (WARNING_PREFIX.format(n=n) in err) is expected, (n, err)


def _render(tmp_path: Path, trials: dict[str, list[Trial]]) -> str:
    return render_report(
        task=TASK,
        corpus=CORPUS,
        trials=trials,
        gate=Gate(enabled=False),
        model="us.anthropic.claude-fable-5-1",
        layout="mono",
        run_id="one",
        run_dir=tmp_path,
        artifacts_dir=tmp_path / "artifacts",
        timeouts={"a": 5400, "b": 5400, "x": 9000},
        deviations=[],
        started_at=0.0,
        arms=("b", "x"),
    )


def test_a_one_trial_render_is_unchanged_by_the_list_shape(tmp_path: Path) -> None:
    """`render_report(trials={b: [t], x: [x]})` equals the same call with `[t0, t]` for arm B where
    `t0` differs in every figure, outside the one block the second row adds (`## Trials and
    statistics`, cut out before comparing): every other section reads the arm's **last** row. The
    one-trial render's section headings are `HEADINGS_AT_N_1`, no other, and every cell rendered
    (no `_unavailable_` from a list handed to a per-trial function)."""
    t0 = _row("b", 1, "timeout", wall_clock_s=99.0, cost_usd=9.0)
    t = _row(
        "b",
        2,
        wall_clock_s=10.0,
        cost_usd=1.0,
        usage=Usage(input_tokens=1000, output_tokens=1000),
    )
    x = _row(
        "x",
        1,
        wall_clock_s=20.0,
        cost_usd=2.0,
        usage=Usage(input_tokens=2000, output_tokens=2000),
    )
    one = _render(tmp_path, {"b": [t], "x": [x]})
    two = _render(tmp_path, {"b": [t0, t], "x": [x]})
    # Two rows for arm B render the statistics block, and nothing else differs: outside it, byte for byte.
    assert "## Trials and statistics" in two
    cut, rest = two.index("## Trials and statistics"), two.index("## Artifacts of this execution")
    assert one == two[:cut] + two[rest:]
    assert "_unavailable" not in one
    assert "| wall clock | **10 s** | **20 s** | 2× |" in one, "arm B's cell is `t`'s, never `t0`'s"
    assert "99 s" not in one
    headings = [ln for ln in one.splitlines() if ln.startswith("## ")]
    assert headings == HEADINGS_AT_N_1
    assert "## Trials and statistics" not in one
