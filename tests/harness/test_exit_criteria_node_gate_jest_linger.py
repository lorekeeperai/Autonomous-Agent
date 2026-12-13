"""The Node gate ends a jest that finished but did not exit.

A jest run can finish, print *Jest did not exit one second after the test run has completed* and
hold its shell until a timeout. The gate runs the test script for the baseline and for every arm's
copy under a cap, so it ends a run whose summary is printed and decides the exit code from that
summary; a container run is killed by its name, because `subprocess.run(timeout=)` kills only the
`docker run` client.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import processes
from autonomous_agent.harness import node_gate
from autonomous_agent.harness.maven import LOCAL_RUNTIME
from autonomous_agent.harness.node_gate import (
    JEST_DID_NOT_EXIT,
    LINGER_GRACE_S,
    RepoRun,
    RunPlan,
    run_repo,
)

LINGERING = (
    "echo 'Tests:       {failed}2 passed, 3 total'; " f"echo '{JEST_DID_NOT_EXIT}.'; sleep 600"
)


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "account-lookup-service"
    repo.mkdir(parents=True)
    (repo / "package.json").write_text('{"name": "als"}\n', encoding="utf-8")
    return repo


def test_exit_criteria_node_gate_jest_linger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert JEST_DID_NOT_EXIT == "Jest did not exit one second after the test run has completed"
    assert LINGER_GRACE_S == 3
    repo = _repo(tmp_path)
    cache = tmp_path / "cache" / ".npm"

    # --- 1. a real lingering run ends within seconds, its summary decides the exit code --------------
    for failed, code in (("1 failed, ", 1), ("", 0)):
        plan = RunPlan(install=None, test=LINGERING.format(failed=failed), manager="npm")
        started = time.monotonic()
        run = run_repo(repo, plan, LOCAL_RUNTIME, cache, timeout_s=120)
        assert time.monotonic() - started < 30, "ended after the grace, not at the cap"
        assert run.timed_out is False and run.lingered is True
        assert run.exit_code == code, (failed, run.exit_code)
        assert "passed, 3 total" in run.stdout and JEST_DID_NOT_EXIT in run.stdout

    # --- 2. an ordinary run is untouched -------------------------------------------------------------
    plain = run_repo(
        repo, RunPlan(None, "echo ok; exit 3", "npm"), LOCAL_RUNTIME, cache, timeout_s=60
    )
    assert plain == RepoRun(
        exit_code=3,
        stdout="ok\n",
        elapsed_s=plain.elapsed_s,
        installed=True,
        timed_out=False,
        node_used=24,  # the run records the Node it had (no .nvmrc here: the default)
    )
    assert plain.lingered is False

    # --- 3. a container run is named, and a lingering or timed-out one is killed by that name --------
    calls: list[list[str]] = []
    real_run = processes.run

    def recording_run(argv: Any, *a: Any, **k: Any) -> Any:
        calls.append(list(argv))
        if list(argv)[1:2] == ["kill"]:
            return processes.completed(argv, 0, "", "")
        return real_run(argv, *a, **k)

    monkeypatch.setattr(node_gate.processes, "run", recording_run)
    argv = node_gate._container_argv("/usr/bin/docker", repo, cache, "x")
    assert argv[2:4] == ["--rm", "--name"] and argv[4].startswith(
        "aa-node-gate-account-lookup-service-"
    )

    def fake_popen_argv(
        runtime: str, repo_dir: Path, npm_cache: Path, command: str, name: str | None = None
    ) -> list[str]:
        # The container stand-in: the command runs locally, the name is what the kill must use.
        return ["sh", "-c", command]

    monkeypatch.setattr(node_gate, "_container_argv", fake_popen_argv)
    monkeypatch.setattr(node_gate, "_container_name", lambda repo_dir: "aa-node-gate-x-deadbeef")
    lingering = RunPlan(None, LINGERING.format(failed="1 failed, "), "npm")
    run = run_repo(repo, lingering, "/usr/bin/docker", cache, timeout_s=120)
    assert run.lingered and ["/usr/bin/docker", "kill", "aa-node-gate-x-deadbeef"] in calls
    calls.clear()
    slow = RunPlan(None, "sleep 600", "npm")
    run = run_repo(repo, slow, "/usr/bin/docker", cache, timeout_s=2)
    assert run.timed_out is True and ["/usr/bin/docker", "kill", "aa-node-gate-x-deadbeef"] in calls
