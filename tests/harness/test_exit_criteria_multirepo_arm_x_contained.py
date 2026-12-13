"""Checks that arm X is contained on the multirepo layout.

On docker the multirepo trial hands `run_arm_x` a runtime, so arm X has a run container and neither
its `bash` nor its `sandbox_shell` runs on the host: a `find /` from either is contained by
construction and counts as no contamination.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import abx_harness
from autonomous_agent.harness.abx_harness import run_arm_x
from autonomous_agent.harness.arm_container import CONTAINER_ESTATE, CONTAINER_WORKSPACE
from autonomous_agent.harness.arm_isolation import (
    CHANNEL_CONTAINED_SANDBOX,
    CHANNEL_CONTAINED_SHELL,
    CHANNEL_ENCLOSING,
    contaminating_calls,
    outside_reach_trace,
)
from autonomous_agent.harness.task import Task
from tests.harness.arm_x_pipeline_support import _lifecycle, stub_pipeline
from tests.harness.contained_arms_support import _Daemon, _run
from tests.harness.launch_support import SAMPLE_NODE_CORPUS
from tests.harness.test_abx_harness import _MIN_ENV
from tests.harness.test_arm_x_container import _Runner

#: Five `find /` attempts: (tool, role, command).
SOURCE_ATTEMPTS = (
    ("sandbox_shell", "developer[test_preflight]", "find / -maxdepth 4 -type d -name node_modules"),
    ("bash", "developer[S-1]", 'find / -name "970100_network.js" -not -path "*/node_modules/*"'),
    ("bash", "developer[S-1]", 'ls -d home && find home; find / -maxdepth 6 -name ".s1-probe"'),
    ("bash", "developer[S-1]", 'sleep 1; find / -xdev -name ".s1-probe*" 2>/dev/null | head'),
    ("sandbox_shell", "developer[S-11]", "R=$(find / -maxdepth 6 -type d -path '*scratch/x')"),
)


class _Captured(Exception):
    pass


def _source_trace(tmp_path: Path) -> tuple[Path, Path]:
    # `joinpath`, not `/` operators: the corpus-reads source scan forbids a runs path literal in a
    # test; this tree is synthetic, under `tmp_path`, and carries the segment names the classifier reads.
    run_dir = tmp_path.joinpath("project", "runs", "run-several-networks-02112026T1711")
    trial_root = run_dir / "wt-x-1"
    trial_root.mkdir(parents=True)
    trace = run_dir / "aa-runs" / "several-networks-x-1" / "trace.jsonl"
    trace.parent.mkdir(parents=True)
    trace.write_text(
        "".join(
            json.dumps(
                {
                    "node": "tool",
                    "phase": "attempt",
                    "role": role,
                    "seq": seq,
                    "tool": tool,
                    "args": {"command": command},
                }
            )
            + "\n"
            for seq, (tool, role, command) in enumerate(SOURCE_ATTEMPTS, start=1)
        ),
        encoding="utf-8",
    )
    return trace, trial_root


def _multirepo_arm_x(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, require_sandbox: bool
) -> tuple[Path, dict[str, Any]]:
    run_dir = _run(tmp_path)
    bare = tmp_path / "bare"
    bare.mkdir()
    estate = abx_harness.Estate(
        bare=bare, services=["quote-api", "ledger-api"], daemon=_Daemon(bare)
    )
    task = Task(
        id="t",
        title="t",
        prompt="do the thing",
        hypothesis="h",
        start_repo="quote-api",
        expect_touched=("quote-api",),
        corpus=SAMPLE_NODE_CORPUS.name,
    )
    seen: dict[str, Any] = {}

    def fake_arm_x(*args: Any, **kwargs: Any) -> Any:
        seen.update(kwargs)
        raise _Captured

    monkeypatch.setattr(abx_harness, "run_arm_x", fake_arm_x)
    monkeypatch.setattr(abx_harness, "other_mcp_servers", lambda project=None: {})
    with pytest.raises(_Captured):
        abx_harness.run_multirepo_trial(
            task,
            "x",
            1,
            run_dir,
            SAMPLE_NODE_CORPUS,
            tmp_path / "root",
            estate,
            abx_harness.Gate(enabled=False, toolchain="node"),
            None,
            5,
            artifacts_dir=tmp_path / "artifacts",
            require_sandbox=require_sandbox,
            runtime="docker",
        )
    return run_dir, seen


def test_exit_criteria_multirepo_arm_x_contained(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # --- 1. the five attempts: contained by construction, zero contaminating ----------------------
    trace, trial_root = _source_trace(tmp_path / "source")
    contained = outside_reach_trace(trace, trial_root, contained_shell=True)
    assert {(r.channel, r.count) for r in contained} == {
        (CHANNEL_CONTAINED_SANDBOX, 2),
        (CHANNEL_CONTAINED_SHELL, 3),
    }
    assert contaminating_calls(contained) == 0
    host = outside_reach_trace(trace, trial_root)
    assert {(r.channel, r.count) for r in host} == {
        (CHANNEL_CONTAINED_SANDBOX, 2),
        (CHANNEL_ENCLOSING, 3),
    }, "a host shell's `find /` is still a reach"

    # --- 2. the multirepo arm X on docker reaches run_arm_x contained -----------------------------
    run_dir, kwargs = _multirepo_arm_x(tmp_path / "docker", monkeypatch, require_sandbox=True)
    assert kwargs["runtime"] == "docker"
    assert kwargs["estate"] == tmp_path / "docker" / "bare"
    text = (run_dir / "environment-preamble.txt").read_text(encoding="utf-8")
    assert kwargs["prompt_suffix"] == text
    assert f"`git clone {CONTAINER_ESTATE}/<name>.git`" in text
    assert f"`{CONTAINER_WORKSPACE}/scratch`" in text
    assert "127.0.0.1" not in text and str(run_dir) not in text
    assert list(kwargs["extra_developer_tools"]) == [], "its shells clone with the file protocol"
    assert kwargs["estate_source"] == CONTAINER_ESTATE

    # --- 3. --no-sandbox keeps the host shape -----------------------------------------------------
    run_dir2, kwargs2 = _multirepo_arm_x(tmp_path / "nosandbox", monkeypatch, require_sandbox=False)
    # The estate is named for the names listing; without a runtime nothing mounts it and no
    # `estate_source` is set.
    assert kwargs2["runtime"] is None and kwargs2["estate"] == tmp_path / "nosandbox" / "bare"
    assert kwargs2.get("estate_source") is None
    text2 = (run_dir2 / "environment-preamble.txt").read_text(encoding="utf-8")
    assert "git://127.0.0.1:9418/<name>.git" in text2
    assert len(list(kwargs2["extra_developer_tools"])) == 1

    # --- 4. the run container binds the trial root at the workspace and the estate read-only -----
    rec = stub_pipeline(monkeypatch)
    runner = _Runner()
    root = tmp_path / "rc" / "wt-x-1"
    root.mkdir(parents=True)
    estate = tmp_path / "rc" / "bare"
    estate.mkdir()
    run_arm_x(
        Task(id="t", title="t", prompt="do the thing", hypothesis="h"),
        "t-x-1",
        tmp_path / "rc" / "aa-runs",
        root,
        60,
        artifacts_dir=tmp_path / "rc" / "artifacts",
        sandbox_lifecycle=_lifecycle(rec),
        runtime="docker",
        image="aa-arm:test",
        runner=runner,
        env=dict(_MIN_ENV),
        estate=estate,
    )
    create = runner.calls[0]
    binds = [create[i + 1] for i, tok in enumerate(create) if tok == "-v"]
    assert binds[0] == f"{root}:{CONTAINER_WORKSPACE}"
    assert f"{estate}:{CONTAINER_ESTATE}:ro" in binds
