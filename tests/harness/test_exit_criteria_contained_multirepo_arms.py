"""Contained agent arms on the multirepo layout, checked as a whole.

A contained agent arm needs its start clone, the scratch beside it and the estate inside declared
mounts, and a preamble that names no loopback `git daemon` (a bridged container cannot reach one).

This test drives `run_multirepo_trial` for arm A through the **real** `run_agent_arm` with a stub
`subprocess` runner (docker) and a stub launcher (AgentCore), and checks: the container works in
`/workspace/<start>` with the trial root at `/workspace`, the estate's bare mirrors bound read-only at
`/home/agent/estate`, both `--add-dir` values under the workspace, the contained preamble in the prompt
(container paths under docker, real paths under the launcher); the mono launch keeps the worktree
as its workspace; arm X's `environment_preamble` is the uncontained one; the gotchas passage present.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import abx_harness
from autonomous_agent.harness.accounting import Metrics
from autonomous_agent.harness.arm_container import CONTAINER_ESTATE, CONTAINER_WORKSPACE
from autonomous_agent.harness.task import Task
from tests.harness.contained_arms_support import CREDS, IMAGE, RUNTIME, _Daemon, _run, _Runner
from tests.harness.launch_support import SAMPLE_NODE_CORPUS
from tests.harness.test_contained_arms import SHELL_ONLY, STORE, _launch, _Launcher

ROOT = Path(__file__).resolve().parents[2]
TASK = Task(
    id="t",
    title="t",
    prompt="do the thing",
    hypothesis="h",
    start_repo="quote-api",
    expect_touched=("quote-api",),
    corpus=SAMPLE_NODE_CORPUS.name,
)


def _drive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, launcher: Any | None
) -> tuple[Path, Path, _Runner]:
    run_dir = _run(tmp_path)
    bare = tmp_path / "bare"
    bare.mkdir()
    estate = abx_harness.Estate(
        bare=bare, services=["quote-api", "ledger-api"], daemon=_Daemon(bare)
    )
    runner = _Runner("")
    real = abx_harness.run_agent_arm
    seams: dict[str, Any] = {
        "runner": runner,
        "credentials": CREDS,
        "env": {**SHELL_ONLY, **STORE, "AWS_REGION": "eu-west-1"},
    }
    if launcher is None:
        seams.update(runtime=RUNTIME, image=IMAGE)
    monkeypatch.setattr(abx_harness, "run_agent_arm", functools.partial(real, **seams))
    monkeypatch.setattr(abx_harness, "other_mcp_servers", lambda project=None: {})
    monkeypatch.setattr(abx_harness, "write_other_mcp_config", lambda path, project=None: None)
    monkeypatch.setattr(abx_harness, "record_test_repairs", lambda *a, **k: None)
    monkeypatch.setattr(abx_harness, "_record_overreach_notes", lambda *a, **k: None)
    monkeypatch.setattr(abx_harness, "restore_ownership", lambda *a, **k: "n/a")
    monkeypatch.setattr(abx_harness, "_parse_stream", lambda *a, **k: Metrics(), raising=False)
    trial = abx_harness.run_multirepo_trial(
        TASK,
        "a",
        1,
        run_dir,
        SAMPLE_NODE_CORPUS,
        tmp_path / "root",
        estate,
        abx_harness.Gate(enabled=False, toolchain="node"),
        None,
        5,
        artifacts_dir=tmp_path / "artifacts",
        require_sandbox=False,
        launcher=launcher,
    )
    assert "no declared mount covers" not in (trial.reason or ""), trial.reason
    return run_dir, bare, runner


def test_exit_criteria_contained_multirepo_arms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # --- docker: the container argv -----------------------------------------------------------------
    run_dir, bare, runner = _drive(tmp_path / "docker", monkeypatch, launcher=None)
    ((argv, _),) = runner.calls
    assert argv[argv.index("-w") + 1] == f"{CONTAINER_WORKSPACE}/quote-api"
    binds = [argv[i + 1] for i, tok in enumerate(argv) if tok == "-v"]
    assert binds[0] == f"{run_dir / 'wt-a-1'}:{CONTAINER_WORKSPACE}"
    assert f"{bare}:{CONTAINER_ESTATE}:ro" in binds
    assert f"{run_dir / 'claude-config-a-1'}:" in " ".join(binds), "the trial's own derived names"
    inside = argv[argv.index(IMAGE) + 1 :]
    add_dirs = [inside[i + 1] for i, tok in enumerate(inside) if tok == "--add-dir"]
    assert CONTAINER_WORKSPACE in add_dirs and f"{CONTAINER_WORKSPACE}/scratch" in add_dirs
    prompt = inside[inside.index("-p") + 1]
    assert f"`git clone {CONTAINER_ESTATE}/<name>.git`" in prompt
    assert "127.0.0.1" not in prompt and str(run_dir) not in prompt
    x_text = (run_dir / "environment-preamble.txt").read_text(encoding="utf-8")
    assert "git://127.0.0.1:9418/<name>.git" in x_text, "arm X's text is unchanged"

    # --- launcher: the session's cwd and the real paths ------------------------------------------------
    launcher = _Launcher()
    run_dir2, bare2, _ = _drive(tmp_path / "launcher", monkeypatch, launcher=launcher)
    (call,) = launcher.calls
    assert call["cwd"] == run_dir2 / "wt-a-1" / "quote-api"
    session_prompt = call["argv"][call["argv"].index("-p") + 1]
    assert f"`git clone {bare2}/<name>.git`" in session_prompt
    assert f"`{run_dir2 / 'wt-a-1' / 'scratch'}`" in session_prompt

    # --- mono: the worktree is the workspace -------------------------------------------------------------
    mono_dir = _run(tmp_path / "mono")
    mono_runner = _Runner("")
    _launch(mono_dir, "a", mono_runner)
    ((mono_argv, _),) = mono_runner.calls
    assert mono_argv[mono_argv.index("-w") + 1] == CONTAINER_WORKSPACE
    assert not any(CONTAINER_ESTATE in t for t in mono_argv)

    # --- docs ----------------------------------------------------------------------------------------------
    gotchas = (ROOT / "docs" / "gotchas.md").read_text(encoding="utf-8")
    for needle in ("no declared mount covers", CONTAINER_ESTATE):
        assert needle in gotchas, needle
