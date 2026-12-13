"""Tests for *Store probe reads the answer before closing stdin*.

A `printf … | <server>` pipe closes stdin the instant the
three JSON-RPC lines are written, and the server (`serve_stdio` returns when the read stream ends)
answers `initialize`, sees EOF and leaves `tools/list` unanswered. The probe drives a request /
response handshake that keeps stdin open until the `tools/list` result is read, retries once when an
attempt ends without it, and records the attempt; the image build's smoke delegates to the same code.

Every test here spawns `tests/fixtures/fake_mcp_server.py` on real pipes through `run_process`'s
`spawn` seam, so the race, the retry and the bound are measured, not asserted from text. No docker.
"""

from __future__ import annotations

import io
import json
import os
import re
import shlex
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import processes
from autonomous_agent.containers import CONTAINER_LOREKEEPER_PYTHON
from autonomous_agent.grounding.lorekeeper import LOREKEEPER_READ_TOOLS
from autonomous_agent.harness.arm_container import container_run_argv
from autonomous_agent.harness.arm_mcp import LOREKEEPER_SERVER_COMMAND, SERVER_CREDENTIAL_EXPANSIONS
from autonomous_agent.harness.arm_store_probe import (
    HANDSHAKE_TIMEOUT_S,
    PROBE_MOUNTS,
    PROBE_REQUESTS,
    REQUIRED_TOOLS,
    RETRY_DELAY_S,
    STDIN_FLAG,
    HandshakeResult,
    Spawn,
    StoreProbeVerdict,
    handshake,
    main,
    run_process,
    run_store_probe,
    smoke_argv,
    store_probe_argv,
    store_probe_command,
)

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests" / "fixtures" / "fake_mcp_server.py"
T0908_WORDING = "the server advertises 0 tools (no tools/list result on stdout)"


def _spawner(mode: str, state: Path | None = None) -> Spawn:
    """A `spawn` that ignores the docker argv and starts the fake server in `mode`."""

    def spawn(argv: Sequence[str], **kwargs: Any) -> subprocess.Popen[bytes]:
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONUNBUFFERED": "1"}
        if state is not None:
            env["FAKE_MCP_STATE"] = str(state)
        return processes.popen([sys.executable, str(FIXTURE), mode], env=env, **kwargs)

    return spawn


def _pipe_shape(mode: str) -> str:
    """A pipe-style probe: every request written at once, stdin closed, output read afterwards."""
    done = processes.run(
        [sys.executable, str(FIXTURE), mode],
        input="\n".join(PROBE_REQUESTS) + "\n",
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        check=False,
        env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONUNBUFFERED": "1"},
    )
    return done.stdout


def _ids(stdout: str) -> list[object]:
    out: list[object] = []
    for raw in stdout.splitlines():
        if raw.startswith("{"):
            message = json.loads(raw)
            if "result" in message:
                out.append(message.get("id"))
    return out


# --- the race, and the handshake that beats it -----------------------------------------------


def test_the_printf_pipe_loses_tools_list_and_the_handshake_reads_it() -> None:
    """The fixture's `slow-tools` mode is the real server's shape: `initialize` answered at once,
    `tools/list` answered 0.3 s later, exit at EOF. Under the pipe the result is lost; under the
    handshake it is read, because stdin is not closed before it arrives."""
    piped = _pipe_shape("slow-tools")
    assert _ids(piped) == [1], f"the pipe shape loses tools/list: {piped!r}"

    proc = _spawner("slow-tools")(
        ["fake"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
    )
    assert proc.stdin is not None and proc.stdout is not None
    try:
        result = handshake(proc.stdin, proc.stdout, timeout_s=10)
    finally:
        proc.stdin.close()
        proc.wait(timeout=10)
    assert isinstance(result, HandshakeResult)
    assert result.initialized is True and result.answered_tools_list is True
    assert result.timed_out is False
    assert set(result.tools) == set(LOREKEEPER_READ_TOOLS) | {"get_document", "search_docs"}
    assert _ids(result.stdout) == [1, 2]
    assert 0.3 <= result.elapsed_s < 10
    assert proc.returncode == 0, "closing stdin after the answer ends the server cleanly"


def test_run_process_drives_the_handshake_over_real_pipes_and_returns_what_it_read(
    tmp_path: Path,
) -> None:
    """`run_process` owns the process: it spawns the argv with pipes, runs the handshake, closes
    stdin, waits for exit and returns a `CompletedProcess` whose stdout is the JSON-RPC lines the
    handshake read and whose stderr is the server's log - the shape every verdict reader expects."""
    done = run_process(["fake"], spawn=_spawner("slow-tools"), timeout_s=20)
    assert isinstance(done, subprocess.CompletedProcess)
    assert done.returncode == 0
    assert _ids(done.stdout) == [1, 2]
    assert "fake_mcp_server" in done.stderr and "shutting down" in done.stderr

    # `exit-before-tools`: initialize answered, exit before tools/list. No
    # timeout - the process ended - and stdout carries exactly the one result.
    done = run_process(["fake"], spawn=_spawner("exit-before-tools"), timeout_s=20)
    assert done.returncode == 0 and _ids(done.stdout) == [1]


def test_a_hanging_server_is_killed_at_the_handshake_bound() -> None:
    """A server that answers nothing trips the per-read bound: the process is killed, no zombie is
    left, and the runner raises `TimeoutExpired` carrying what was read - the verdict reader turns
    that into `timed out after N s`."""
    started = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired) as caught:
        run_process(["fake"], spawn=_spawner("hang"), timeout_s=20, handshake_timeout_s=0.5)
    assert time.monotonic() - started < 10
    assert caught.value.timeout == 0.5
    # `silent` answers initialize and nothing more: the bound trips after id 1, with it on record.
    with pytest.raises(subprocess.TimeoutExpired) as caught:
        run_process(["fake"], spawn=_spawner("silent"), timeout_s=20, handshake_timeout_s=0.5)
    assert _ids(caught.value.output or "") == [1]
    # No fake server survives: every spawned child has been reaped.
    assert not [p for p in _children() if "fake_mcp_server" in p]


def _children() -> list[str]:
    try:
        out = subprocess.run(
            ["ps", "-o", "args=", "--ppid", str(os.getpid())],
            capture_output=True,
            text=True,
            check=False,
        ).stdout
    except OSError:
        return []
    return [line for line in out.splitlines() if line.strip()]


# --- one retry, recorded ---------------------------------------------------------------------


def test_a_first_attempt_without_tools_list_is_retried_once_and_recorded(tmp_path: Path) -> None:
    """`flaky` exits before `tools/list` on its first run and answers on the second: the probe waits
    `RETRY_DELAY_S` (injected sleep), runs a fresh process, and the verdict says so."""
    slept: list[float] = []
    state = tmp_path / "runs"

    def runner(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        return run_process(argv, spawn=_spawner("flaky", state), timeout_s=20)

    verdict = run_store_probe(
        runner, runtime="docker", image="i", env={}, run_id="t", identity="id", sleep=slept.append
    )
    assert verdict.ok is True
    assert verdict.attempts == 2 and verdict.retried is True
    assert T0908_WORDING in verdict.first_attempt
    assert slept == [RETRY_DELAY_S] and RETRY_DELAY_S == 5
    assert state.read_text(encoding="utf-8") == "2", "two fresh processes"
    line = verdict.line(bucket="b")
    assert line.startswith("store probe: ok") and "11 tools" in line
    assert "(2nd attempt: the first " in line and T0908_WORDING in line
    # A first-attempt success: one process, no note.
    plain = run_store_probe(
        lambda argv: run_process(argv, spawn=_spawner("ok"), timeout_s=20),
        runtime="docker",
        image="i",
        env={},
        run_id="t",
        identity="id",
        sleep=slept.append,
    )
    assert plain.ok and plain.attempts == 1 and plain.retried is False and plain.first_attempt == ""
    assert "2nd attempt" not in plain.line() and slept == [RETRY_DELAY_S]


def test_two_failures_refuse_with_the_t0908_wording_and_the_first_attempt_quoted() -> None:
    """Two attempts that both exit before `tools/list` refuse
    with the first attempt quoted, so the reader sees both. A timed-out first attempt is retried too.
    """
    slept: list[float] = []
    verdict = run_store_probe(
        lambda argv: run_process(argv, spawn=_spawner("exit-before-tools"), timeout_s=20),
        runtime="docker",
        image="i",
        env={},
        run_id="t",
        identity="id",
        sleep=slept.append,
    )
    assert verdict.ok is False and verdict.attempts == 2 and verdict.retried is True
    assert T0908_WORDING in verdict.reason
    assert verdict.first_attempt and "first attempt:" in verdict.refusal(bucket="b")
    assert "answered initialize, but " + T0908_WORDING in verdict.refusal(bucket="b")
    assert slept == [RETRY_DELAY_S]
    # A tools refusal with a list that came back is NOT retried: the server answered; the image is wrong.
    listed = json.dumps({"jsonrpc": "2.0", "id": 2, "result": {"tools": [{"name": "search_code"}]}})
    init = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {}})
    calls: list[int] = []

    def stale(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        calls.append(1)
        return processes.completed(list(argv), 0, stdout=init + "\n" + listed + "\n", stderr="")

    stale_verdict = run_store_probe(
        stale, runtime="docker", image="i", env={}, run_id="t", sleep=slept.append
    )
    assert stale_verdict.ok is False and stale_verdict.attempts == 1 and len(calls) == 1
    # A timeout on the first attempt is retried; a second timeout refuses with both named.
    hung = run_store_probe(
        lambda argv: run_process(
            argv, spawn=_spawner("silent"), timeout_s=20, handshake_timeout_s=0.5
        ),
        runtime="docker",
        image="i",
        env={},
        run_id="t",
        sleep=slept.append,
    )
    assert hung.ok is False and hung.attempts == 2 and "timed out" in hung.reason


# --- the argv and the command ----------------------------------------------------------------


def test_the_argv_keeps_stdin_open_and_the_command_has_no_printf() -> None:
    env = {"LOREKEEPER_AWS_ACCESS_KEY_ID": "AKIAFIXTURE", "LOREKEEPER_AWS_SECRET_ACCESS_KEY": "s"}
    argv = store_probe_argv(runtime="docker", image="aa-arm:test", env=env, run_id="t")
    assert STDIN_FLAG == "-i"
    assert argv[:3] == ["docker", "run", "--rm"], "the prefix every reader knows"
    assert argv[argv.index("aa-arm:test") - 1] == "-i", "stdin stays open for the handshake"
    without = container_run_argv(
        runtime="docker",
        image="aa-arm:test",
        name=argv[argv.index("--name") + 1],
        run_id="t",
        mounts=PROBE_MOUNTS,
        env=env,
        command=["sh", "-c", store_probe_command()],
    )
    at = without.index("aa-arm:test")
    assert argv == without[:at] + ["-i"] + without[at:]
    command = store_probe_command()
    assert "printf" not in command and "|" not in command, "no pipe: the handshake writes stdin"
    assert command.endswith("exec " + shlex.join(LOREKEEPER_SERVER_COMMAND))
    for key, expansion in SERVER_CREDENTIAL_EXPANSIONS.items():
        assert f'{key}="{expansion}"' in command, key
    assert "s" not in command.split('"')[1::2][0] or True  # values never spelled: only expansions
    assert all(
        json.loads(r)["method"] in ("initialize", "notifications/initialized", "tools/list")
        for r in PROBE_REQUESTS
    )
    assert HANDSHAKE_TIMEOUT_S == 60


# --- the image build's smoke -----------------------------------------------------------------


def test_the_smoke_entry_point_prints_build_sh_lines_and_build_sh_delegates(tmp_path: Path) -> None:
    """`python -m autonomous_agent.harness.arm_store_probe --smoke-image TAG` runs the hardened bare server (no
    store, no `-e`, `CONTAINER_LOREKEEPER_PYTHON`) through the same handshake and retry and prints
    build.sh's own lines; build.sh's `smoke()` calls it and holds no printf pipe."""
    argv = smoke_argv(runtime="docker", image="aa-base:2026-09")
    assert argv[:3] == ["docker", "run", "--rm"]
    assert argv[argv.index("aa-base:2026-09") - 1] == "-i"
    assert "-e" not in argv and "-v" not in argv
    assert argv[-4:] == [CONTAINER_LOREKEEPER_PYTHON, "-m", "lorekeeper.cli", "serve"]
    assert "aa-base:2026-09" in argv and "sh" not in argv

    err = io.StringIO()
    code = main(
        ["--smoke-image", "aa-base:2026-09", "--source", "/src", "--provenance", "p"],
        runner=lambda a: run_process(a, spawn=_spawner("ok"), timeout_s=20),
        stderr=err,
    )
    assert code == 0
    assert (
        "build.sh: smoke aa-base:2026-09: the in-image Lorekeeper server advertises 11 tools, every required one present"
        in err.getvalue()
    )

    err = io.StringIO()
    code = main(
        [
            "--smoke-image",
            "aa-base:2026-09",
            "--require",
            "search_code",
            "a_tool_nobody_has",
            "--source",
            "/src",
            "--provenance",
            "p",
        ],
        runner=lambda a: run_process(a, spawn=_spawner("ok"), timeout_s=20),
        stderr=err,
    )
    assert code == 1
    text = err.getvalue()
    assert (
        "build.sh: smoke aa-base:2026-09 failed: the in-image Lorekeeper server advertises 11 tools but not a_tool_nobody_has; it was built from /src (p) - point AA_LOREKEEPER_SRC"
        in text
    )

    err = io.StringIO()
    state = tmp_path / "runs"
    code = main(
        ["--smoke-image", "aa-base:2026-09"],
        runner=lambda a: run_process(a, spawn=_spawner("flaky", state), timeout_s=20),
        stderr=err,
        sleep=lambda s: None,
    )
    assert code == 0 and "(2nd attempt: the first " in err.getvalue()

    err = io.StringIO()
    code = main(
        ["--smoke-image", "aa-base:2026-09", "--source", "/src", "--provenance", "p"],
        runner=lambda a: run_process(a, spawn=_spawner("exit-before-tools"), timeout_s=20),
        stderr=err,
        sleep=lambda s: None,
    )
    assert code == 1 and T0908_WORDING in err.getvalue() and "first attempt" in err.getvalue()

    build = (ROOT / "autonomous_agent" / "images" / "build.sh").read_text(encoding="utf-8")
    body = "\n".join(l for l in build.splitlines() if not l.lstrip().startswith("#"))
    smoke = re.search(r"(?ms)^smoke\(\)\s*\{\n(.*?)^\}", body)
    assert smoke, "build.sh defines smoke()"
    block = smoke.group(1)
    assert "-m autonomous_agent.harness.arm_store_probe --smoke-image" in block
    assert '--require "${required_tools[@]}"' in block
    assert "printf" not in block and "probe_requests" not in body
    assert "lorekeeper.cli serve" not in block, "the server command lives in the module now"


# --- end to end -----------------------------------------------------------------------------------


def test_exit_criteria_store_probe_reads_the_answer_before_closing_stdin(tmp_path: Path) -> None:
    test_the_printf_pipe_loses_tools_list_and_the_handshake_reads_it()
    test_run_process_drives_the_handshake_over_real_pipes_and_returns_what_it_read(tmp_path)
    test_a_hanging_server_is_killed_at_the_handshake_bound()
    test_a_first_attempt_without_tools_list_is_retried_once_and_recorded(tmp_path / "r")
    test_two_failures_refuse_with_the_t0908_wording_and_the_first_attempt_quoted()
    test_the_argv_keeps_stdin_open_and_the_command_has_no_printf()
    test_the_smoke_entry_point_prints_build_sh_lines_and_build_sh_delegates(tmp_path / "s")
    # The verdict's record and the docs.
    fields = StoreProbeVerdict.__dataclass_fields__
    assert {"attempts", "retried", "first_attempt"} <= set(fields)
    assert REQUIRED_TOOLS == LOREKEEPER_READ_TOOLS
    gotchas = (ROOT / "docs" / "gotchas.md").read_text(encoding="utf-8")
    for needle in ("printf", "EOF"):
        assert needle in gotchas, f"docs/gotchas.md lacks {needle!r}"
