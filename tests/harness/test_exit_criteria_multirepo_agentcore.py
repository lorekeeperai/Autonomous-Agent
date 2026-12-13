"""The multirepo layout on AgentCore, end to end.

The images carry no `git-daemon`, and a daemon on the orchestrator's loopback would reach no other
session. Every runtime mounts the shared EFS access point at `/mnt/aa`, so the estate is served by the
file protocol from the bare mirrors (`multirepo.BareRemote`), and every arm reads the contained
preamble with the real paths there.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.config import BACKEND_AGENTCORE
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness import multirepo
from tests.harness.test_abx_benchmark_bare_remote import _dry_run
from tests.harness.test_contained_arms import _arm_x_kwargs

ROOT = Path(__file__).resolve().parents[2]


def _git(*args: str, cwd: Path) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def test_exit_criteria_multirepo_agentcore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # --- 1. the backend word, the remote, a real clone without a daemon ------------------------------
    assert multirepo.AGENTCORE_BACKEND == BACKEND_AGENTCORE
    origin = tmp_path / "origin"
    origin.mkdir()
    _git("init", "-q", "-b", "main", ".", cwd=origin)
    (origin / "package.json").write_text("{}\n", encoding="utf-8")
    _git("add", "-A", ".", cwd=origin)
    _git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "one", cwd=origin)
    bare = tmp_path / "bare"
    bare.mkdir()
    _git("clone", "-q", "--bare", str(origin), str(bare / "central-ledger.git"), cwd=tmp_path)
    started: list[list[str]] = []
    real_popen = subprocess.Popen

    def recording(args: Any, *a: Any, **k: Any) -> Any:
        started.append([str(x) for x in args])
        return real_popen(args, *a, **k)

    with monkeypatch.context() as mp:
        mp.setattr(subprocess, "Popen", recording)
        remote = multirepo.estate_remote(bare, backend=BACKEND_AGENTCORE)
        assert isinstance(remote, multirepo.BareRemote)
        with remote:
            cwd, _ = multirepo.prepare_workspace(remote, "central-ledger", tmp_path / "wt-x-1")
    assert (cwd / "package.json").exists()
    assert not [argv for argv in started if "daemon" in argv], "no git daemon process"
    assert isinstance(multirepo.estate_remote(bare, backend="docker"), multirepo.RepoDaemon)

    # --- 2. the entry point: the file-protocol layout line and `estate_transport` --------------------
    code, _runs = _dry_run(tmp_path / "file", monkeypatch, transport="file")
    assert code == 4
    err = capsys.readouterr().err
    assert "(file protocol, no daemon); ['quote-api'] reachable from the start repo" in err

    # --- 3. arm X on AgentCore: the contained real-path preamble, no clone tool -----------------------
    _run_dir, kwargs = _arm_x_kwargs(tmp_path / "x", monkeypatch, backend=BACKEND_AGENTCORE)
    assert "git://" not in kwargs["prompt_suffix"]
    assert f"`git clone {tmp_path / 'x' / 'bare'}/<name>.git`" in kwargs["prompt_suffix"]
    assert list(kwargs["extra_developer_tools"]) == []

    # --- 4. the deviation sentence ---------------------------------------------------------------------
    deviations = abx_benchmark._deviations_for(
        arms=["a", "b", "x"],
        scheduling="concurrent",
        layout="multirepo",
        no_sandbox=False,
        skip_maven=False,
        dry_run=False,
        backend=BACKEND_AGENTCORE,
        toolchain="node",
    )
    assert abx_benchmark.MULTIREPO_AGENTCORE_DEVIATION in deviations

    # --- 5. the docs -------------------------------------------------------------------------------------
    gotchas = (ROOT / "docs" / "gotchas.md").read_text(encoding="utf-8")
    for needle in ("git: 'daemon' is not a git command", "BareRemote"):
        assert needle in gotchas, needle
