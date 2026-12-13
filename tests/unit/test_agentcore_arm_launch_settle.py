"""The arm exit-file settle window. On the shared mount an arm's `arm-exit.json` can become visible
to the orchestrator tens of seconds after the server wrote it, so the launcher waits `SETTLE_S` =
120 s past the status probe's `finished`,
lists the launch directory before every re-read (an NFS negative dentry does not outlive a `readdir`)
and records the observed lag on `ArmResult.exit_lag_s` and the `session.<arm>` end mark.

Every test runs on a fake clock advancing 5 s per tick and a fake client whose `status` answers
`finished` from the first probe; the exit file is written by a hook on the clock, never by a thread.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from extensions.agentcore import arm_launch
from extensions.agentcore.arm_launch import DEAD_TAIL, ArmLauncher, ArmResult, launch_dir_for
from extensions.agentcore.constants import ARM_EXIT_FILE
from tests.unit.test_agentcore_benchmark_backend import ARN, _FakeSessionClient

TICK_S = 5.0
INVOCATION = "aa-inv-00000000000000000000000000000000"


class _Finished(_FakeSessionClient):
    """Answers `finished` to every status probe and never writes the exit file itself; remembers the
    clock value of the first `finished` answer (the launcher's `finished_at`) for the hooks."""

    def __init__(self, clock: list[float]) -> None:
        super().__init__(exit=False)
        self._clock = clock
        self.finished_seen_at: float | None = None
        self.status_probes = 0

    def invoke(
        self, runtime_arn: str, session_id: str, payload: Mapping[str, Any], qualifier: str = "live"
    ) -> Mapping[str, Any]:
        if payload.get("action") == "status":
            self.status_probes += 1
            if self.finished_seen_at is None:
                self.finished_seen_at = self._clock[0]
            return {"state": "finished"}
        return super().invoke(runtime_arn, session_id, payload, qualifier)


class _Prompt(_FakeSessionClient):
    """Writes the exit file synchronously inside `run`, before the launcher's first read, and says
    `finished` from the first probe - the file came first, so there is no lag to observe. The base
    class's writer thread stays off: a second writer truncating the same file would race the
    launcher's first read and turn the zero lag into one tick."""

    def __init__(self) -> None:
        super().__init__(exit=False)

    def invoke(
        self, runtime_arn: str, session_id: str, payload: Mapping[str, Any], qualifier: str = "live"
    ) -> Mapping[str, Any]:
        if payload.get("action") == "status":
            return {"state": "finished"}
        answer = super().invoke(runtime_arn, session_id, payload, qualifier)
        _write_exit(Path(payload["launch_file"]).with_name(ARM_EXIT_FILE))
        return answer


def _write_exit(exit_file: Path, returncode: int = 0) -> None:
    exit_file.write_text(
        json.dumps(
            {
                "returncode": returncode,
                "status": "exited",
                "stderr_tail": "",
                "started_at": 1.0,
                "finished_at": 2.0,
            }
        ),
        encoding="utf-8",
    )


def _launch(
    launcher: ArmLauncher, run_dir: Path, arm: str, trial: int, timeout_s: float = 3600
) -> ArmResult:
    worktree = run_dir / f"wt-{arm}-{trial}"
    worktree.mkdir(parents=True, exist_ok=True)
    return launcher.launch(
        run_dir=run_dir,
        arm=arm,
        trial=trial,
        argv=["claude", "-p", "do"],
        cwd=worktree,
        env={"HOME": "/home/agent"},
        stream_path=run_dir / f"stream-{arm}-{trial}.jsonl",
        timeout_s=timeout_s,
        invocation_id=INVOCATION,
    )


def test_late_exit_file_inside_the_window_is_read_with_its_lag(tmp_path: Path) -> None:
    """A file appearing 70 s after `finished` - inside the settle window - is
    read: `exited` rc 0, no stop, the lag on the result and on the end mark."""
    run_dir = tmp_path / "benchmark-t-04112026T1100"
    exit_file = launch_dir_for(run_dir, "b", 1) / ARM_EXIT_FILE
    clock = [0.0]
    client = _Finished(clock)

    def tick() -> float:
        clock[0] += TICK_S
        t0 = client.finished_seen_at
        if t0 is not None and clock[0] >= t0 + 70.0 and not exit_file.exists():
            _write_exit(exit_file)
        return clock[0]

    marks: list[tuple[str, str, str, dict[str, str]]] = []
    launcher = ArmLauncher(
        client,
        ARN.format(name="arm"),
        clock=tick,
        sleep=lambda s: None,
        poll_s=1,
        status_probe_s=1,
        observer=lambda arm, step, phase, data: marks.append((arm, step, phase, dict(data))),
    )
    result = _launch(launcher, run_dir, "b", 1)

    assert result.status == "exited" and result.returncode == 0
    assert result.stderr_tail == "" and DEAD_TAIL not in result.stderr_tail
    assert client.stops == [], "a finished arm whose file came late must not be stopped"
    assert result.exit_lag_s is not None and 65.0 <= result.exit_lag_s <= 80.0
    assert result.exit == json.loads(exit_file.read_text(encoding="utf-8"))
    end = [m for m in marks if m[1:3] == ("session", "end")]
    assert len(end) == 1 and end[0][0] == "b"
    assert end[0][3]["status"] == "exited" and end[0][3]["returncode"] == "0"
    assert float(end[0][3]["exit_lag_s"]) == result.exit_lag_s


def test_exit_criteria_arm_exit_file_settle_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The settle window: the constant, a file that never appears is dead only once the window has
    passed, the directory is listed before every re-read once `finished` was seen, a file present
    before `finished` has a zero lag."""
    assert arm_launch.SETTLE_S == 120.0
    run_dir = tmp_path / "benchmark-t-04112026T1100"

    # (1) the window: no exit file ever; the launcher gives up at t0 + 120 s, not at t0 + 30 s.
    clock = [0.0]
    client = _Finished(clock)

    def tick() -> float:
        clock[0] += TICK_S
        return clock[0]

    refreshed: list[tuple[Path, float]] = []
    real_refresh = arm_launch._refresh_directory

    def recording_refresh(path: Path) -> None:
        refreshed.append((Path(path), clock[0]))
        real_refresh(path)

    monkeypatch.setattr(arm_launch, "_refresh_directory", recording_refresh)
    marks: list[tuple[str, str, str, dict[str, str]]] = []
    launcher = ArmLauncher(
        client,
        ARN.format(name="arm"),
        clock=tick,
        sleep=lambda s: None,
        poll_s=1,
        status_probe_s=1,
        observer=lambda arm, step, phase, data: marks.append((arm, step, phase, dict(data))),
    )
    dead = _launch(launcher, run_dir, "a", 1)
    t0 = client.finished_seen_at
    assert t0 is not None
    waited = clock[0] - t0
    assert dead.status == "exited" and dead.returncode == -1 and dead.stderr_tail == DEAD_TAIL
    assert waited > 30.0, f"gave up after {waited} s - the old window"
    assert arm_launch.SETTLE_S <= waited <= arm_launch.SETTLE_S + 3 * TICK_S
    assert client.status_probes >= 20  # the probe kept saying `finished` for the whole window
    assert dead.exit_lag_s is None  # nothing was read, so there is no lag to record
    end = [m for m in marks if m[1:3] == ("session", "end")]
    assert len(end) == 1 and "exit_lag_s" not in end[0][3]

    # (2) the refresh: the launch directory was listed before every re-read after `finished`, and
    # never before the probe said so.
    launch_dir = launch_dir_for(run_dir, "a", 1)
    assert refreshed, "no directory listing after `finished`"
    assert all(path == launch_dir for path, _ in refreshed)
    assert all(at >= t0 for _, at in refreshed)
    assert len(refreshed) >= 20  # one per poll over the 120 s window at 5 s a tick

    # (3) `_refresh_directory` is `os.listdir` with errors suppressed.
    listed: list[str] = []
    monkeypatch.setattr(os, "listdir", lambda p: listed.append(str(p)) or [])
    real_refresh(launch_dir)
    assert listed == [str(launch_dir)]
    monkeypatch.undo()
    real_refresh(tmp_path / "missing-directory")  # no raise

    # (4) the zero lag: the exit file came before any `finished`.
    marks.clear()
    prompt = ArmLauncher(
        _Prompt(),
        ARN.format(name="arm"),
        clock=tick,
        sleep=lambda s: None,
        poll_s=1,
        status_probe_s=1,
        observer=lambda arm, step, phase, data: marks.append((arm, step, phase, dict(data))),
    )
    first = _launch(prompt, run_dir, "b", 1)
    assert first.status == "exited" and first.returncode == 0
    assert first.exit_lag_s == 0.0
    end = [m for m in marks if m[1:3] == ("session", "end")]
    assert len(end) == 1 and end[0][3]["exit_lag_s"] == "0.0"
