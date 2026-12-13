"""The arm image's CLI is checked against the default model before any spend, and an agent arm that
ends with an API error before its first turn stops the run.

A CLI older than the default model needs ends both agent arms at $0 in seconds (`API Error: 400 ...
does not support this model`) while arm X runs on: the launch reads the arm image's CLI version
first, and an arm ending at $0 on an API error is a stop condition.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import arm_provider, processes
from autonomous_agent.harness import abx_harness
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.abx_harness import Trial
from autonomous_agent.harness.arm_canary import (
    BWRAP,
    CLI,
    UNREADABLE,
    canary_command,
    parse_verdict,
)
from autonomous_agent.harness.arm_run import EXIT_PREFLIGHT, arm_cli_check, build_parser
from autonomous_agent.harness.run_stop import (
    ARM_API_ERROR_PREFIX,
    RUN_STOP,
    STOPPED_PREFIX,
    RunStop,
    RunStopped,
    api_error_stop_reason,
    arm_api_error,
    drive_unless_stopped,
    stopped_reason,
)
from autonomous_agent.harness.task import Task
from extensions.agentcore import arm_server
from extensions.agentcore.arm_launch import STATUS_KILLED, ArmLauncher
from tests.harness.test_arm_canary import _completed, _drive, _lines, _probes_of, _Reached

MINIMUM = arm_provider.MIN_CLI_FOR_DEFAULT_MODEL
OLD = "2.1.1 (Claude Code)"
NEW = "99.0.0 (Claude Code)"
ARN = "arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/aa_arm-abcdefghij"
API_MESSAGE = (
    "API Error: 400 The CLI 2.1.1 does not support this model; version 9.9.9 or newer is required."
)


@pytest.fixture(autouse=True)
def _clear_stop() -> Any:
    RUN_STOP.clear()
    yield
    RUN_STOP.clear()


# --- (a) the version check ----------------------------------------------------------------------------


def test_a_cli_below_the_minimum_is_refused_in_three_lines() -> None:
    assert arm_provider.parse_cli_version(NEW) == (99, 0, 0)
    assert arm_provider.parse_cli_version("  2.1.322 (Claude Code)\n") == (2, 1, 322)
    assert arm_provider.parse_cli_version("sh: claude: not found") is None
    refusal = arm_provider.cli_refusal(OLD, where="the arm image `img`")
    assert refusal is not None
    lines = refusal.splitlines()
    assert len(lines) == 3
    assert "2.1.1" in lines[0] and MINIMUM in lines[0] and "the arm image `img`" in lines[0]
    assert arm_provider.DEFAULT_MODEL_ID in lines[1]
    assert "rebuild" in lines[2]
    # At or above the minimum, or unreadable: no refusal, and the line says which.
    assert arm_provider.cli_refusal(f"{MINIMUM} (Claude Code)", where="x") is None
    assert arm_provider.cli_refusal("", where="x") is None
    assert "ok" in arm_provider.cli_line(NEW, where="x")
    assert "not judged" in arm_provider.cli_line("", where="x")


def test_the_canary_reads_the_arm_images_cli_version() -> None:
    script = canary_command(["/a"])
    assert "claude --version" in script and f'echo "{CLI} ' in script
    verdict = parse_verdict(f"{UNREADABLE} /a\n{BWRAP} ok\n{CLI} {OLD}\n", ["/a"])
    assert verdict.ok and verdict.cli_version == OLD
    # No line (an older script, a container without the CLI): empty, and the verdict is unmoved.
    assert parse_verdict(f"{UNREADABLE} /a\n{CLI} \n", ["/a"]).cli_version == ""
    assert parse_verdict(f"{UNREADABLE} /a\n", ["/a"]).ok


def test_the_check_runs_only_when_an_agent_arm_is_requested() -> None:
    assert arm_cli_check(["x"], OLD, where="w") == ("", None)
    line, refusal = arm_cli_check(["a", "x"], OLD, where="w")
    assert "REFUSED" in line and refusal is not None and len(refusal.splitlines()) == 3
    line, refusal = arm_cli_check(["b"], NEW, where="w")
    assert "ok" in line and refusal is None
    line, refusal = arm_cli_check(["b"], "", where="w")
    assert "not judged" in line and refusal is None


def test_a_run_whose_arm_image_cli_is_too_old_is_refused_before_any_spend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def runner_for(version: str) -> Any:
        def runner(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
            probes = _probes_of(argv[-1])
            return _completed(
                argv, _lines(UNREADABLE=probes) + f"{BWRAP} failed: no userns\n{CLI} {version}\n"
            )

        return runner

    monkeypatch.setattr(abx_benchmark, "canary_runner", runner_for(OLD))
    assert _drive(tmp_path, monkeypatch) == EXIT_PREFLIGHT
    err = capsys.readouterr().err
    assert "arm cli: REFUSED" in err and "2.1.1" in err and MINIMUM in err
    assert not (tmp_path / "runs" / "t" / abx_benchmark.RUN_META_NAME).exists()

    def reached(*args: object, **kwargs: object) -> None:
        raise _Reached

    monkeypatch.setattr(abx_benchmark, "canary_runner", runner_for(NEW))
    monkeypatch.setattr(abx_benchmark, "run_arms", reached)
    with pytest.raises(_Reached):
        _drive(tmp_path, monkeypatch)
    assert "arm cli: ok" in capsys.readouterr().err


# --- (a) AgentCore --------------------------------------------------------------------------------------


def test_the_arm_server_answers_the_preflight_with_its_cli_version() -> None:
    state = arm_server.ServerState(app=None)  # type: ignore[arg-type]
    answer = arm_server.handle_invocation(
        {"action": "preflight"}, None, state=state, cli_version=lambda: NEW
    )
    assert answer == {"cli_version": NEW}
    # The real reader never raises: a CLI that is not there is an empty version.
    assert arm_server.read_cli_version(["definitely-not-a-command-aa646", "--version"]) == ""
    assert arm_server.read_cli_version(["sh", "-c", "echo '1.2.3 (X)'; echo more"]) == "1.2.3 (X)"


class _PreflightClient:
    def __init__(self, answer: Mapping[str, Any] | Exception) -> None:
        self.answer = answer
        self.invokes: list[tuple[str, dict[str, Any]]] = []
        self.stops: list[str] = []

    def invoke(
        self, runtime_arn: str, session_id: str, payload: Mapping[str, Any], qualifier: str = "live"
    ) -> Mapping[str, Any]:
        self.invokes.append((session_id, dict(payload)))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer

    def stop(self, runtime_arn: str, session_id: str, qualifier: str = "live") -> None:
        self.stops.append(session_id)


def test_the_launcher_asks_the_arm_runtime_and_stops_the_session() -> None:
    client = _PreflightClient({"cli_version": OLD})
    launcher = ArmLauncher(client, ARN)
    assert launcher.cli_version("benchmark-t-01012027T0000") == OLD
    ((session_id, payload),) = client.invokes
    assert payload == {"action": "preflight"} and client.stops == [session_id]
    # An arm server without the action, or a call that fails: nothing read, never raised.
    assert ArmLauncher(_PreflightClient({"error": "unknown action"}), ARN).cli_version("r") == ""
    assert ArmLauncher(_PreflightClient(RuntimeError("throttled")), ARN).cli_version("r") == ""


# --- (b) the API error before the first turn ------------------------------------------------------------


def _stream(*records: Mapping[str, Any]) -> list[str]:
    return [json.dumps(r) for r in records]


def _synthetic(text: str) -> dict[str, Any]:
    return {
        "type": "assistant",
        "message": {"model": "<synthetic>", "content": [{"type": "text", "text": text}]},
    }


def _result(**fields: Any) -> dict[str, Any]:
    return {"type": "result", "subtype": "success", "num_turns": 1, **fields}


INIT = {"type": "system", "subtype": "init", "mcp_servers": []}
FAILED = _result(is_error=True, terminal_reason="api_error", result=API_MESSAGE, total_cost_usd=0)


def test_a_stream_that_ends_with_an_api_error_before_any_turn_names_the_message() -> None:
    assert arm_api_error(_stream(INIT, _synthetic(API_MESSAGE), FAILED)) == API_MESSAGE
    # A model turn came first: the arm ran, whatever it ended on.
    real = {"type": "assistant", "message": {"model": "a-model", "content": []}}
    assert arm_api_error(_stream(INIT, real, _synthetic(API_MESSAGE), FAILED)) is None
    # An ordinary end, an error that is not the API's, an empty stream.
    assert arm_api_error(_stream(INIT, real, _result(is_error=False, result="done"))) is None
    other = _result(is_error=True, terminal_reason="max_turns", result="stopped")
    assert arm_api_error(_stream(INIT, other)) is None
    assert arm_api_error([]) is None and arm_api_error(["not json"]) is None


def test_the_arm_is_journalled_error_with_the_api_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stdout = "\n".join(_stream(INIT, _synthetic(API_MESSAGE), FAILED)) + "\n"

    def fake_run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        return processes.completed(argv, 1, stdout=stdout, stderr="[cli] unrecognized\n")

    monkeypatch.setattr(abx_harness.subprocess, "run", fake_run)
    task = Task(id="t", title="t", prompt="p", hypothesis="h")
    _, status, reason = abx_harness.run_agent_arm(
        task,
        tmp_path,
        tmp_path / "a.jsonl",
        None,
        "m",
        5,
        runtime="docker",
        credentials={"AWS_ACCESS_KEY_ID": "AKIAEXAMPLE", "AWS_SECRET_ACCESS_KEY": "secret"},
        env={},
    )
    assert status == "error"
    assert reason.startswith(ARM_API_ERROR_PREFIX) and API_MESSAGE in reason


def test_the_stop_reason_of_a_row_follows_the_option() -> None:
    failed = Trial(task_id="t", arm="a", trial=1, status="error")
    failed.reason = f"{ARM_API_ERROR_PREFIX}{API_MESSAGE}"
    reason = api_error_stop_reason(failed, enabled=True)
    assert reason is not None and "arm a" in reason and API_MESSAGE in reason
    assert "\n" not in reason
    assert api_error_stop_reason(failed, enabled=False) is None
    # Arm X, an ok row, another error: no stop.
    x = Trial(task_id="t", arm="x", trial=1, status="error")
    x.reason = failed.reason
    assert api_error_stop_reason(x, enabled=True) is None
    ok = Trial(task_id="t", arm="a", trial=1, status="ok")
    assert api_error_stop_reason(ok, enabled=True) is None
    timeout = Trial(task_id="t", arm="a", trial=1, status="timeout")
    timeout.reason = "exceeded 5s"
    assert api_error_stop_reason(timeout, enabled=True) is None


def test_the_option_is_on_by_default_and_can_be_switched_off() -> None:
    parser = build_parser()
    assert parser.parse_args([]).stop_on_arm_api_error is True
    assert parser.parse_args(["--no-stop-on-arm-api-error"]).stop_on_arm_api_error is False
    assert parser.parse_args(["--stop-on-arm-api-error"]).stop_on_arm_api_error is True


# --- (b) the stop ---------------------------------------------------------------------------------------


def test_a_stop_request_runs_every_live_stopper_once_and_keeps_the_first_reason() -> None:
    stop = RunStop()
    calls: list[str] = []
    with stop.stopper(lambda: calls.append("a")):
        with stop.stopper(lambda: calls.append("b")):
            assert stop.request("first") is True
            assert stop.request("second") is False
        assert sorted(calls) == ["a", "b"]
    assert stop.requested and stop.reason == "first"
    # A stopper registered after the request runs at once; one that raises costs nothing.
    late: list[str] = []
    with stop.stopper(lambda: late.append("late")):
        pass
    assert late == ["late"]

    def broken() -> None:
        raise RuntimeError("gone")

    other = RunStop()
    with other.stopper(broken):
        assert other.request("r") is True
    stop.clear()
    assert not stop.requested and stop.reason == ""


def test_a_running_pipeline_is_cancelled_by_a_stop_request_from_another_thread() -> None:
    stop = RunStop()
    cancelled: list[bool] = []

    async def forever() -> str:
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled.append(True)
            raise
        return "finished"

    threading.Timer(0.05, lambda: stop.request("arm a ended with an API error")).start()
    began = time.monotonic()
    with pytest.raises(RunStopped, match="arm a ended with an API error"):
        asyncio.run(asyncio.wait_for(drive_unless_stopped(forever(), stop, poll_s=0.01), 30))
    assert cancelled == [True] and time.monotonic() - began < 10

    async def quick() -> str:
        return "finished"

    # No request: the result is the coroutine's, and the cap still fires as a `TimeoutError`.
    idle = RunStop()
    assert asyncio.run(asyncio.wait_for(drive_unless_stopped(quick(), idle), 30)) == "finished"
    with pytest.raises(TimeoutError):
        asyncio.run(asyncio.wait_for(drive_unless_stopped(forever(), idle, poll_s=0.01), 0.05))


class _Running:
    """An arm runtime whose session never writes its exit file."""

    def __init__(self) -> None:
        self.stops: list[str] = []

    def invoke(
        self, runtime_arn: str, session_id: str, payload: Mapping[str, Any], qualifier: str = "live"
    ) -> Mapping[str, Any]:
        if payload.get("action") == "status":
            return {"state": "running"}
        return {"accepted": True, "launch": payload.get("launch_id")}

    def stop(self, runtime_arn: str, session_id: str, qualifier: str = "live") -> None:
        self.stops.append(session_id)


def test_an_arm_session_is_stopped_when_the_run_is(tmp_path: Path) -> None:
    run_dir = tmp_path / "benchmark-t-01012027T0000"
    worktree = run_dir / "wt-b-1"
    worktree.mkdir(parents=True)
    client = _Running()
    polls = [0]

    def should_stop() -> bool:
        polls[0] += 1
        return polls[0] > 3

    launcher = ArmLauncher(client, ARN, poll_s=0.0, sleep=lambda s: None, should_stop=should_stop)
    result = launcher.launch(
        run_dir=run_dir,
        arm="b",
        trial=1,
        argv=["claude", "-p", "do"],
        cwd=worktree,
        env={},
        stream_path=run_dir / "stream-b-1.jsonl",
        timeout_s=3600,
        invocation_id="aa-inv-00000000000000000000000000000000",
    )
    assert result.status == STATUS_KILLED and "stopped" in result.stderr_tail
    assert client.stops == [result.session_id]


def test_a_stopped_row_says_so() -> None:
    assert stopped_reason("arm a ended with an API error").startswith(STOPPED_PREFIX)
