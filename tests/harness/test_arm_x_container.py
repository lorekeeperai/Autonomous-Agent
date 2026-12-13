"""Tests for arm X's run container: arm X's shell runs in a run
container the harness creates at trial start, the pipeline attaches its Executer to that container
(`AA_SANDBOX_CONTAINER`), and the container is removed on every exit path.

Hermetic: the pipeline is the `stubbed_pipeline` stand-in from `test_abx_harness.py`, the Executer's
lifecycle is the recorded `_lifecycle`, and every container command goes through an injected runner.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import processes
from autonomous_agent.config import SANDBOX_CONTAINER_ENV, SANDBOX_IMAGE_ENV
from autonomous_agent.containers import launch_env_of
from autonomous_agent.harness.abx_harness import (
    SANDBOX_ATTACHED,
    SANDBOX_NONE,
    ContainerRuntimeUnavailable,
    arm_x_runtime,
    arm_x_settings,
    run_arm_x,
)
from autonomous_agent.harness.arm_container import (
    CONTAINER_PATH,
    CONTAINER_WORKSPACE,
    KEEP_ALIVE_COMMAND,
)
from autonomous_agent.harness.arm_x_tools import BASH_TIMEOUT_S, BASH_TOOL_NAME
from tests.harness.arm_x_pipeline_support import _lifecycle, _Recorder, stub_pipeline
from tests.harness.test_abx_harness import _MIN_ENV


@pytest.fixture
def stubbed_pipeline(monkeypatch: pytest.MonkeyPatch) -> _Recorder:
    """`test_abx_harness.py`'s stand-in pipeline, as this module's own fixture."""
    return stub_pipeline(monkeypatch)


class _Runner:
    """Records every container command and answers each as a success."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append(argv)
        return processes.completed(argv, 0, "ok\n", "")

    def kind(self) -> list[str]:
        return [c[1] for c in self.calls]


def _one_arm_x(tmp_path: Path, rec: _Recorder, runner: _Runner, **kwargs: Any) -> tuple[Any, ...]:
    from autonomous_agent.harness.task import Task

    worktree = tmp_path / "wt-x-1"
    worktree.mkdir(parents=True, exist_ok=True)
    return run_arm_x(
        Task(id="t", title="t", prompt="do the thing", hypothesis="h"),
        "t-x-1",
        tmp_path / "aa-runs",
        worktree,
        60,
        artifacts_dir=tmp_path / "artifacts",
        sandbox_lifecycle=kwargs.pop("lifecycle", None) or _lifecycle(rec),
        runtime=kwargs.pop("runtime", "docker"),
        image=kwargs.pop("image", "aa-arm:test"),
        runner=runner,
        env=kwargs.pop("env", dict(_MIN_ENV)),
        **kwargs,
    )


def _bash_tool(rec: _Recorder) -> Any:
    from autonomous_agent.roles.factory import tool_name_of

    tools = rec.build_roles[0]["extra_role_tools"]
    return next(t for t in tools if tool_name_of(t) == BASH_TOOL_NAME)


def test_the_run_container_is_created_at_trial_start_and_named_to_the_pipeline(
    tmp_path: Path, stubbed_pipeline: _Recorder
) -> None:
    runner = _Runner()
    result = _one_arm_x(tmp_path, stubbed_pipeline, runner)
    sandbox_kind = result[4]
    create = runner.calls[0]
    assert create[:3] == ["docker", "run", "--rm"] and "--detach" in create
    assert create[-len(KEEP_ALIVE_COMMAND) :] == list(KEEP_ALIVE_COMMAND)
    binds = [create[i + 1] for i, tok in enumerate(create) if tok == "-v"]
    assert binds[0] == f"{tmp_path / 'wt-x-1'}:{CONTAINER_WORKSPACE}"
    assert all(b.split(":")[0].startswith(str(tmp_path / "cache-x-1")) for b in binds[1:])
    assert not any("claude-config" in b for b in binds), "the run container has no config dir"
    # The PATH handed in is the toolchain's - the maven default.
    env = launch_env_of(create)
    assert env["PATH"] == CONTAINER_PATH, "the run container's PATH is container_path('maven')"
    assert "aa-arm:test" in create
    name = create[create.index("--name") + 1]
    assert name.startswith("aa-x-1-"), "trial slug plus a digest of the harness run directory"
    settings = stubbed_pipeline.lifecycles[0][0]
    assert (
        settings.sandbox_container == name
    ), "the pipeline attaches its Executer to the run container"
    assert sandbox_kind == SANDBOX_ATTACHED
    # settings builder alone
    s = arm_x_settings(
        tmp_path / "runs", tmp_path / "art", dict(_MIN_ENV), sandbox_container="aa-x"
    )
    assert s.sandbox_container == "aa-x"
    s2 = arm_x_settings(
        tmp_path / "runs",
        tmp_path / "art",
        {**_MIN_ENV, SANDBOX_IMAGE_ENV: "x"},
        sandbox_container="aa-x",
    )
    assert s2.sandbox_container == "aa-x"
    assert SANDBOX_CONTAINER_ENV  # the variable the override writes


def test_the_bash_tool_execs_into_the_container_under_an_in_container_timeout(
    tmp_path: Path, stubbed_pipeline: _Recorder
) -> None:
    runner = _Runner()
    _one_arm_x(tmp_path, stubbed_pipeline, runner)
    name = runner.calls[0][runner.calls[0].index("--name") + 1]
    before = len(runner.calls)
    bash = _bash_tool(stubbed_pipeline)
    out = str(bash("mvn -o -pl ts-common test | tail -3"))
    assert "ok" in out
    call = runner.calls[before]
    assert call[:5] == ["docker", "exec", "-w", CONTAINER_WORKSPACE, name]
    assert call[5:7] == ["sh", "-c"]
    assert call[7].startswith(f"timeout -k 5 {BASH_TIMEOUT_S} sh -c ")
    assert "mvn -o -pl ts-common test | tail -3" in call[7]


def test_the_container_is_removed_on_every_exit_path(
    tmp_path: Path, stubbed_pipeline: _Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    # success
    runner = _Runner()
    _one_arm_x(tmp_path, stubbed_pipeline, runner)
    name = runner.calls[0][runner.calls[0].index("--name") + 1]
    assert runner.calls[-1] == ["docker", "kill", name]
    assert runner.kind().count("run") == 1 and runner.kind().count("kill") == 1
    # the Executer's own session failing at exit is reported, not raised (`_close_sandbox`), and the
    # run container still goes
    rec2 = _Recorder()
    runner2 = _Runner()
    _one_arm_x(
        tmp_path / "second",
        rec2,
        runner2,
        lifecycle=_lifecycle(rec2, exit_error=RuntimeError("boom")),
    )
    assert runner2.calls[-1][:2] == ["docker", "kill"]
    # the graph itself failing: the trial is journalled `error` and the container still goes
    import autonomous_agent.cli as cli_mod

    async def _boom(graph: Any, prompt: str, ledger: Any, respond: Any) -> None:
        raise RuntimeError("graph died")

    monkeypatch.setattr(cli_mod, "drive", _boom)
    rec3 = _Recorder()
    runner3 = _Runner()
    result = _one_arm_x(tmp_path / "third", rec3, runner3)
    assert result[2] == "error" and "graph died" in result[3]
    assert runner3.calls[-1][:2] == ["docker", "kill"]
    assert runner3.kind() == ["run", "kill"], "one create, one kill, nothing else"


def test_no_sandbox_waives_the_run_container_and_a_missing_runtime_refuses(
    tmp_path: Path, stubbed_pipeline: _Recorder
) -> None:
    # --no-sandbox: the documented waiver - no container of any kind, the host shell
    runner = _Runner()
    result = _one_arm_x(tmp_path, stubbed_pipeline, runner, require_sandbox=False)
    assert runner.calls == []
    assert result[4] == SANDBOX_NONE
    assert stubbed_pipeline.lifecycles == [], "no Executer session either: the waiver is total"
    # `runtime=None` is the uncontained shape the hermetic tests drive: no container command at all
    rec2 = _Recorder()
    runner2 = _Runner()
    _one_arm_x(tmp_path / "second", rec2, runner2, runtime=None)
    assert runner2.calls == []
    assert rec2.lifecycles[0][0].sandbox_container is None
    # the dispatcher's rule: a containerised trial with no runtime anywhere is refused before it starts
    assert arm_x_runtime("docker", None, require_sandbox=True) == "docker"
    assert arm_x_runtime(None, "finch", require_sandbox=True) == "finch"
    assert arm_x_runtime(None, None, require_sandbox=False) is None
    with pytest.raises(ContainerRuntimeUnavailable):
        arm_x_runtime(None, None, require_sandbox=True)
