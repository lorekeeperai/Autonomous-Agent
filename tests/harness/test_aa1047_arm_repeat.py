"""`--repeat N` on the ad hoc arm command, local and hosted: the same launch N times one after
another, each its own run, and a spread summary after the last one.

The claims: the spread is minimum, median, maximum; the summary has one line per run and one per
arm; the loop is sequential and a launch refused before anything started ends it; a count under 1
or a non-integer is refused by both parsers; `--repeat 1` prints what a launch without the option
prints; the hosted command repeats only with `--wait`."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import adhoc_arm, arm_repeat
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.arm_repeat import ArmFigures, RunRecord
from extensions.agentcore import client
from tests.harness.launch_support import SAMPLE_CORPUS, register_samples
from tests.unit.test_agentcore_client import FakeInvoker, _main

PROMPT = "Add a health endpoint that answers 200 with the build stamp."
MONO = SAMPLE_CORPUS.name
STAMP = re.compile(r"^\d\d:\d\d:\d\d ")
LOCAL = ["-B", "--corpus", MONO, "--prompt", PROMPT]
HOSTED = ["arm", "-B", "--corpus", MONO, "--prompt", PROMPT]
CLOSING = [
    "summary:",
    "  arm B: ok in 02:05 (125 s), list cost $1.50 - gate verified 1 of 2 changed repositories",
    "  total: 02:10 (130 s), list cost $1.50",
]


@pytest.fixture(autouse=True)
def _samples_registered(monkeypatch: pytest.MonkeyPatch) -> None:
    register_samples(monkeypatch)


def figures(
    arm: str = "B",
    status: str = "ok",
    duration: float | None = 100.0,
    cost: float | None = 1.0,
    gate: bool | None = True,
    coverage: str = "",
    reason: str = "",
) -> ArmFigures:
    return ArmFigures(
        arm=arm,
        status=status,
        duration_s=duration,
        cost_usd=cost,
        gate_passed=gate,
        coverage=coverage,
        reason=reason,
    )


def test_spread_is_minimum_median_maximum() -> None:
    assert arm_repeat.spread([3.0, 1.0, 2.0]) == (1.0, 2.0, 3.0)
    assert arm_repeat.spread([4.0, 1.0, 3.0, 2.0]) == (1.0, 2.5, 4.0)
    assert arm_repeat.spread([7.0]) == (7.0, 7.0, 7.0)
    with pytest.raises(ValueError):
        arm_repeat.spread([])


def test_durations_read_as_seconds_then_minutes_then_hours() -> None:
    assert arm_repeat.duration_text(59.4) == "59 s"
    assert arm_repeat.duration_text(60) == "01:00"
    assert arm_repeat.duration_text(3599) == "59:59"
    assert arm_repeat.duration_text(3600) == "01:00:00"
    assert arm_repeat.duration_text(None) == "not recorded"


def test_summary_lines_for_three_runs_one_failed() -> None:
    records = [
        RunRecord(run_id="arm-B-1", exit_code=0, arms=(figures(duration=50.0, cost=1.0),)),
        RunRecord(
            run_id="arm-B-2",
            exit_code=1,
            arms=(figures(status="timeout", duration=5400.0, cost=9.0, gate=None, reason="cap"),),
            reason="exit code 1",
        ),
        RunRecord(
            run_id="arm-B-3",
            exit_code=0,
            arms=(
                figures(
                    duration=4000.0,
                    cost=2.5,
                    gate=False,
                    coverage="gate verified 1 of 2 changed repositories",
                ),
            ),
        ),
    ]
    assert arm_repeat.summary_lines(records) == [
        "repeat: 3 runs, 2 with exit code 0",
        "  run arm-B-1: arm B: ok in 50 s, list cost $1.00, gate passed",
        (
            "  run arm-B-2: exit code 1 - arm B: timeout (cap) in 01:30:00, list cost $9.00, "
            "gate not recorded"
        ),
        (
            "  run arm-B-3: arm B: ok in 01:06:40, list cost $2.50, gate not passed - "
            "gate verified 1 of 2 changed repositories"
        ),
        (
            "  arm B: completed 2 of 3 runs; duration min 50 s / median 33:45 / max 01:06:40; "
            "list cost min $1.00 / median $1.75 / max $2.50; gate passed in 1 of 3 runs"
        ),
    ]
    # A run that was never launched is listed with its reason and counts for no arm.
    refused = [RunRecord(run_id="", exit_code=2, launched=False, reason="refused before launch")]
    assert arm_repeat.summary_lines(refused) == [
        "repeat: 1 run, 0 with exit code 0",
        "  run 1: refused before launch",
    ]


def test_the_loop_is_sequential_and_a_refusal_before_launch_ends_it() -> None:
    live = 0
    order: list[int] = []

    def once(index: int) -> RunRecord:
        nonlocal live
        live += 1
        assert live == 1, "one run at a time"
        order.append(index)
        live -= 1
        return RunRecord(run_id=f"r{index}", exit_code=1 if index == 2 else 0)

    records, code = arm_repeat.run_repeated(3, once)
    assert order == [1, 2, 3], "a failed run does not stop the others"
    assert [r.run_id for r in records] == ["r1", "r2", "r3"] and code == 1
    assert arm_repeat.run_repeated(2, lambda i: RunRecord(run_id=f"r{i}", exit_code=0))[1] == 0

    def refused(index: int) -> RunRecord:
        order.append(index)
        return RunRecord(run_id="", exit_code=2, launched=False, reason="refused")

    order.clear()
    records, code = arm_repeat.run_repeated(3, refused)
    assert order == [1] and len(records) == 1 and code == 2


def test_figures_are_read_from_the_closing_lines() -> None:
    (only,) = arm_repeat.figures_from_closing(CLOSING)
    assert only == figures(
        duration=125.0,
        cost=1.5,
        gate=None,
        coverage="gate verified 1 of 2 changed repositories",
    )
    short = arm_repeat.figures_from_closing(["  arm X: error in 42 s, cost not recorded"])
    assert short == (figures(arm="X", status="error", duration=42.0, cost=None, gate=None),)
    assert arm_repeat.figures_from_closing(["summary: not available (OSError: gone)"]) == ()


@pytest.mark.parametrize("value", ["0", "-1", "two", "1.5"])
def test_both_parsers_refuse_a_count_that_is_not_a_positive_integer(
    value: str, capsys: pytest.CaptureFixture[str]
) -> None:
    for parser, argv in (
        (adhoc_arm.build_parser(), LOCAL),
        (client.build_parser(), HOSTED),
    ):
        with pytest.raises(SystemExit) as refused:
            parser.parse_args([*argv, "--repeat", value])
        assert refused.value.code == 2
        assert "--repeat" in capsys.readouterr().err
    assert adhoc_arm.build_parser().parse_args(LOCAL).repeat == 1
    assert client.build_parser().parse_args(HOSTED).repeat == 1
    assert "--repeat" in adhoc_arm.build_parser().format_help()


class ScriptedRun:
    """`arm_run._run_task`, replaced: prints a single run's console and answers its exit code."""

    def __init__(self, *codes: int) -> None:
        self.codes = list(codes)
        self.run_ids: list[str] = []

    def __call__(self, args: argparse.Namespace, task: Any, report_path: Path) -> int:
        self.run_ids.append(str(args.run_id))
        print('{"arms": 1}')
        code = self.codes.pop(0) if self.codes else 0
        print(f"benchmark: exit {code}", file=sys.stderr)
        return code


def test_local_repeat_one_prints_what_a_launch_without_the_option_prints(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(abx_benchmark, "_run_task", ScriptedRun())
    plain_code = adhoc_arm.main([*LOCAL, "--run-id", "arm-B-fixed"])
    plain = capsys.readouterr()
    once_code = adhoc_arm.main([*LOCAL, "--run-id", "arm-B-fixed", "--repeat", "1"])
    once = capsys.readouterr()
    assert (once_code, once.out, once.err) == (plain_code, plain.out, plain.err)
    assert "repeat:" not in once.err + once.out


def test_local_repeat_runs_each_launch_under_its_own_run_id_and_prints_the_spread(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    scripted = ScriptedRun(0, 1, 0)
    monkeypatch.setattr(abx_benchmark, "_run_task", scripted)
    costs = iter([1.0, 2.0, 3.0])
    monkeypatch.setattr(adhoc_arm, "figures_of", lambda run_dir: (figures(cost=next(costs)),))
    code = adhoc_arm.main([*LOCAL, "--run-id", "arm-B-fixed", "--repeat", "3"])
    assert code == 1, "0 only when every run's exit code was 0"
    assert scripted.run_ids == ["arm-B-fixed-1", "arm-B-fixed-2", "arm-B-fixed-3"]
    err = capsys.readouterr().err
    assert "repeat: 3 runs, 2 with exit code 0" in err
    assert "  run arm-B-fixed-2: exit code 1 - arm B: ok in 01:40, list cost $2.00" in err
    assert "list cost min $1.00 / median $2.00 / max $3.00" in err
    # A launch refused before anything started is not repeated.
    scripted = ScriptedRun(abx_benchmark.EXIT_PREFLIGHT)
    monkeypatch.setattr(abx_benchmark, "_run_task", scripted)
    assert adhoc_arm.main([*LOCAL, "--repeat", "3"]) == abx_benchmark.EXIT_PREFLIGHT
    assert len(scripted.run_ids) == 1
    assert "  run 1: refused before launch (exit code 2)" in capsys.readouterr().err


def test_hosted_repeat_one_prints_what_a_launch_without_the_option_prints(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(client, "new_invocation_id", lambda: "aa-20260101T000000-" + "1" * 32)
    answers = ({"status": "accepted"}, {"state": "completed", "closing": CLOSING})

    def launch(argv: list[str]) -> tuple[int, list[str], str]:
        code, lines = _main(argv, FakeInvoker(*answers))
        # The poll line starts with the wall-clock time of the poll.
        return code, [STAMP.sub("", line) for line in lines], capsys.readouterr().err

    plain = launch([*HOSTED, "--wait"])
    once = launch([*HOSTED, "--wait", "--repeat", "1"])
    assert once == plain
    assert not any(line.startswith("repeat:") for line in once[1])


def test_hosted_repeat_needs_wait_and_runs_one_invocation_after_another(
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake = FakeInvoker()
    code, lines = _main([*HOSTED, "--repeat", "2"], fake)
    assert code == client.EXIT_CONFIGURATION and fake.calls == [] and lines == []
    assert capsys.readouterr().err.strip().count("\n") == 0, "one line"

    fake = FakeInvoker(
        {"status": "accepted"},
        {"state": "completed", "closing": CLOSING, "arms": {"b": {"gate": "gate: clean"}}},
        {"status": "accepted"},
        {"state": "failed", "halt_reason": "harness_exit_1", "closing": CLOSING},
    )
    code, lines = _main([*HOSTED, "--wait", "--repeat", "2"], fake)
    assert code == client.EXIT_REFUSED
    first, second = (session for payload, session in fake.calls if payload["action"] == "arm")
    assert first != second, "each run is its own invocation"
    assert [session for _, session in fake.calls] == [first, first, second, second], "in sequence"
    tail = lines[lines.index("repeat: 2 runs, 1 with exit code 0") :]
    assert tail[1] == (
        f"  run {first}: arm B: ok in 02:05, list cost $1.50, gate passed - "
        "gate verified 1 of 2 changed repositories"
    )
    assert tail[2].startswith(f"  run {second}: harness_exit_1 - arm B: ok in 02:05")
    assert tail[3].startswith("  arm B: completed 2 of 2 runs; duration min 02:05 / median 02:05")

    # A start the orchestrator refuses is not sent again.
    fake = FakeInvoker({"error": "arm request refused"})
    code, lines = _main([*HOSTED, "--wait", "--repeat", "3"], fake)
    assert code == client.EXIT_REFUSED and len(fake.calls) == 1
    assert lines[-1].endswith("refused before launch (exit code 1)")
