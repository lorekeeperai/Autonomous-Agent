"""Arm X under contained roles in the harness: no run container and no Executer sandbox are
created, the role images are checked before any
spend, the settings resolve contained, the provenance reads `contained`, `--no-sandbox` and the off
switch resolve uncontained, and the deviation is spelled. Driven on the stubbed pipeline of
`test_abx_harness.py`; no docker.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import processes
from autonomous_agent.harness import abx_harness
from autonomous_agent.harness.abx_harness import (
    CONTAINED_ROLES_DEVIATION,
    SANDBOX_CONTAINED,
    SANDBOX_NONE,
    arm_x_settings,
    contained_roles_requested,
    run_arm_x,
    sandbox_provenance,
)
from tests.harness.arm_x_pipeline_support import _lifecycle, _Recorder, stub_pipeline
from tests.harness.test_abx_harness import _MIN_ENV


@pytest.fixture
def stubbed_pipeline(monkeypatch: pytest.MonkeyPatch) -> _Recorder:
    return stub_pipeline(monkeypatch)


@pytest.fixture
def resolved(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Every `Settings` `run_arm_x` resolved, in order - `build_roles` receives it positionally."""
    seen: list[Any] = []
    real = abx_harness.arm_x_settings

    def record(*args: Any, **kwargs: Any) -> Any:
        settings = real(*args, **kwargs)
        seen.append(settings)
        return settings

    monkeypatch.setattr(abx_harness, "arm_x_settings", record)
    return seen


class _Runner:
    def __init__(self, *, missing: bool = False) -> None:
        self.calls: list[list[str]] = []
        self.missing = missing

    def __call__(self, argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append(list(argv))
        code = 1 if self.missing and argv[1:3] == ["image", "inspect"] else 0
        return processes.completed(argv, code, "ok\n", "")


def _run(
    tmp_path: Path, rec: _Recorder, runner: _Runner, env: dict[str, str], **kwargs: Any
) -> Any:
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
        sandbox_lifecycle=_lifecycle(rec),
        runtime=kwargs.pop("runtime", "docker"),
        image="aa-arm:test",
        runner=runner,
        env=env,
        **kwargs,
    )


def test_a_contained_trial_creates_no_container_and_checks_the_images(
    tmp_path: Path, stubbed_pipeline: _Recorder, resolved: list[Any]
) -> None:
    runner = _Runner()
    result = _run(tmp_path, stubbed_pipeline, runner, {**_MIN_ENV, "AA_CONTAINED_ROLES": "true"})
    kinds = [c[1] for c in runner.calls]
    assert "run" not in kinds, "no harness run container under contained roles"
    inspected = [c[-1] for c in runner.calls if c[1:3] == ["image", "inspect"]]
    assert inspected == [
        "aa-business:2026-09",
        "aa-architect:2026-09",
        "aa-developer:2026-09",
    ]
    settings = resolved[-1]
    assert settings.contained_roles is True and settings.sandbox_container is None
    assert stubbed_pipeline.lifecycles == [], "no Executer sandbox on the host either"
    assert result[4] == SANDBOX_CONTAINED, "the journal's provenance names the generation"


def test_a_missing_image_refuses_the_trial_before_the_pipeline(
    tmp_path: Path, stubbed_pipeline: _Recorder
) -> None:
    from autonomous_agent.containers import ImagesMissing

    runner = _Runner(missing=True)
    with pytest.raises(ImagesMissing):
        _run(tmp_path, stubbed_pipeline, runner, {**_MIN_ENV, "AA_CONTAINED_ROLES": "true"})
    assert stubbed_pipeline.build_roles == [], "nothing built, nothing spent"


def test_no_sandbox_and_the_off_switch_resolve_uncontained(
    tmp_path: Path, stubbed_pipeline: _Recorder, resolved: list[Any]
) -> None:
    runner = _Runner()
    _run(
        tmp_path,
        stubbed_pipeline,
        runner,
        {**_MIN_ENV, "AA_CONTAINED_ROLES": "true"},
        runtime=None,
        require_sandbox=False,
    )
    assert (
        resolved[-1].contained_roles is False
    ), "--no-sandbox waives containment with every container"
    assert not any(c[1:3] == ["image", "inspect"] for c in runner.calls)
    runner = _Runner()
    _run(tmp_path, stubbed_pipeline, runner, dict(_MIN_ENV))
    assert resolved[-1].contained_roles is False
    assert "run" in [c[1] for c in runner.calls], "off: the run container as before"
    assert stubbed_pipeline.lifecycles, "off: the Executer sandbox as before"


def test_the_switch_is_read_from_the_environment_and_the_deviation_is_spelled() -> None:
    assert contained_roles_requested({}) is True, "the product's default"
    assert contained_roles_requested({"AA_CONTAINED_ROLES": "false"}) is False
    with pytest.raises(ValueError, match="AA_CONTAINED_ROLES"):
        contained_roles_requested({"AA_CONTAINED_ROLES": "flase"})
    on = arm_x_settings(Path("/tmp/r"), Path("/tmp/a"), dict(_MIN_ENV), contained=True)
    assert on.contained_roles is True
    # The interpreter is named in the environment, so the `autonomous_agent.toml` of the working
    # directory is not consulted for it.
    off = arm_x_settings(Path("/tmp/r"), Path("/tmp/a"), dict(_MIN_ENV), contained=False)
    assert off.contained_roles is False
    assert sandbox_provenance(on, None) == SANDBOX_CONTAINED
    assert sandbox_provenance(off, None) == SANDBOX_NONE
    assert "27/09/2026" in CONTAINED_ROLES_DEVIATION and "X ÷ B" in CONTAINED_ROLES_DEVIATION


def test_a_contained_arm_x_seeds_its_cache_and_names_it_to_the_product(
    tmp_path: Path, stubbed_pipeline: _Recorder, resolved: list[Any]
) -> None:
    """A contained arm X seeds `cache-x-1/` exactly as the run-container shape does and hands the
    product `AA_MAVEN_CACHE_DIR=<cache>/m2`, so the preflight's and the Executer's containers build
    offline from the trial's copy. Uncontained, the run container mounts the copy itself and the
    setting stays unset.
    """
    from autonomous_agent.config import MAVEN_CACHE_DIR_ENV

    runner = _Runner()
    _run(tmp_path, stubbed_pipeline, runner, {**_MIN_ENV, "AA_CONTAINED_ROLES": "true"})
    m2 = tmp_path / "cache-x-1" / "m2"
    assert m2.is_dir() and (tmp_path / "cache-x-1" / "npm").is_dir(), "seeded (empty: no baseline)"
    assert resolved[-1].maven_cache_dir == m2
    assert "run" not in [c[1] for c in runner.calls], "still no harness run container"
    # The settings builder alone: the sixth override, and its absence.
    s = arm_x_settings(tmp_path / "runs", tmp_path / "art", dict(_MIN_ENV), maven_cache_dir=m2)
    assert s.maven_cache_dir == m2
    assert (
        arm_x_settings(tmp_path / "runs", tmp_path / "art", dict(_MIN_ENV)).maven_cache_dir is None
    )
    assert MAVEN_CACHE_DIR_ENV  # the variable the override writes
    # Uncontained: the run container mounts the copy; the product is told nothing.
    runner = _Runner()
    _run(tmp_path / "rc", stubbed_pipeline, runner, dict(_MIN_ENV))
    assert resolved[-1].maven_cache_dir is None
