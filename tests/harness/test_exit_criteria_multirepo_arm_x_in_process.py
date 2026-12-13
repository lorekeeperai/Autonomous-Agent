"""Checks that the multirepo arm X runs in-process with its run container.

With a runtime, the multirepo arm X runs its roles in-process (`contained_roles=False`) so that it
creates the run container that mounts the estate: role containers mount no estate, and
`git clone /home/agent/estate/<name>.git` - the text arm X is handed - would fail in every one of them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.config import CONTAINED_ROLES_ENV
from autonomous_agent.harness.abx_harness import SANDBOX_ATTACHED, run_arm_x
from autonomous_agent.harness.arm_container import CONTAINER_ESTATE, CONTAINER_WORKSPACE
from autonomous_agent.harness.arm_run import MULTIREPO_DOCKER_DEVIATION, _deviations_for
from autonomous_agent.harness.task import Task
from tests.harness.arm_x_pipeline_support import _lifecycle, stub_pipeline
from tests.harness.test_abx_harness import _MIN_ENV
from tests.harness.test_arm_x_container import _Runner
from tests.harness.test_exit_criteria_multirepo_arm_x_contained import _multirepo_arm_x

CLONE_TOOL = (
    "multirepo: arm X's developers hold a `clone_repository` tool the product does not ship"
)


def test_exit_criteria_multirepo_arm_x_in_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # --- 1. contained_roles=False keeps the run container under an environment asking for role containers
    rec = stub_pipeline(monkeypatch)
    runner = _Runner()
    root = tmp_path / "rc" / "wt-x-1"
    root.mkdir(parents=True)
    estate = tmp_path / "rc" / "bare"
    estate.mkdir()
    result = run_arm_x(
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
        env={**_MIN_ENV, CONTAINED_ROLES_ENV: "true"},
        estate=estate,
        contained_roles=False,
    )
    create = runner.calls[0]
    assert create[:3] == ["docker", "run", "--rm"], "the run container, not a role container"
    binds = [create[i + 1] for i, tok in enumerate(create) if tok == "-v"]
    assert binds[0] == f"{root}:{CONTAINER_WORKSPACE}"
    assert f"{estate}:{CONTAINER_ESTATE}:ro" in binds
    name = create[create.index("--name") + 1]
    settings = rec.lifecycles[0][0]
    assert settings.sandbox_container == name and settings.contained_roles is False
    assert result[4] == SANDBOX_ATTACHED

    # --- 2. the multirepo trial asks for exactly that on docker -----------------------------------
    _, kwargs = _multirepo_arm_x(tmp_path / "docker", monkeypatch, require_sandbox=True)
    assert kwargs["contained_roles"] is False
    assert kwargs["runtime"] == "docker" and kwargs["estate"] == tmp_path / "docker" / "bare"

    # --- 3. the deviation names the shape; --no-sandbox keeps the clone-tool sentence -------------
    common: dict[str, Any] = {
        "arms": ["a", "b", "x"],
        "scheduling": "concurrent",
        "layout": "multirepo",
        "skip_maven": False,
        "dry_run": False,
        "toolchain": "node",
    }
    docker = _deviations_for(no_sandbox=False, **common)
    assert MULTIREPO_DOCKER_DEVIATION in docker and CLONE_TOOL not in docker
    assert (
        "run container" in MULTIREPO_DOCKER_DEVIATION
        and "file protocol" in MULTIREPO_DOCKER_DEVIATION
    )
    assert CLONE_TOOL in _deviations_for(no_sandbox=True, **common)
    assert MULTIREPO_DOCKER_DEVIATION not in _deviations_for(
        no_sandbox=False, **{**common, "layout": "mono"}
    )
