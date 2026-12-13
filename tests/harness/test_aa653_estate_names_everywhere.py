"""The estate names file is written wherever the harness knows an estate.

`aa-runs/estate-names.txt` is not only for the docker trial that mounts the estate: the
multi-repository trial names the estate whenever it has one, also on the `--no-sandbox` path, so
the design gate knows the run's corpus there - the mount stays the runtime's - and the listing
follows.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import abx_harness
from autonomous_agent.harness.accounting import Metrics
from autonomous_agent.harness.task import Task
from tests.harness.test_multirepo_local_first import (
    SERVICES,
    TASK,
    _estate,
    _run_dir,
    _stub_common,
    _trial,
)


class _Captured(Exception):
    """Raised by the `arm_x_settings` stand-in once it has the call."""


def test_the_no_sandbox_multirepo_trial_names_its_estate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    estate, _pins = _estate(tmp_path)
    run_dir = _run_dir(tmp_path)
    seen: dict[str, Any] = {}

    def fake_arm_x(
        task: Task, run_id: str, runs_root: Path, worktree: Path, timeout_s: int, **kw: Any
    ) -> Any:
        seen.update(kw)
        aa_run = runs_root / run_id
        aa_run.mkdir(parents=True)
        (aa_run / "trace.jsonl").write_text("", encoding="utf-8")
        return Metrics(), {"workspace": str(worktree)}, "ok", "", "none", {}

    _stub_common(monkeypatch)
    monkeypatch.setattr(abx_harness, "run_arm_x", fake_arm_x)
    # `_trial` is the `--no-sandbox` shape: `require_sandbox=False`, no runtime.
    _trial("x", run_dir, estate, tmp_path)
    assert seen["runtime"] is None
    assert seen["estate"] == estate.bare


def test_arm_x_without_a_runtime_writes_the_listing_and_names_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    estate, _pins = _estate(tmp_path)
    runs = tmp_path / "run" / "aa-runs"
    seen: dict[str, Any] = {}

    def fake_settings(*args: Any, **kwargs: Any) -> Any:
        seen.update(kwargs)
        raise _Captured

    monkeypatch.setattr(abx_harness, "arm_x_settings", fake_settings)
    with pytest.raises(_Captured):
        abx_harness.run_arm_x(
            TASK,
            "r1",
            runs,
            tmp_path / "wt-x-1",
            5,
            artifacts_dir=tmp_path / "artifacts",
            require_sandbox=False,
            estate=estate.bare,
            contained_roles=False,
            env={},
        )
    listing = runs / abx_harness.ESTATE_NAMES_FILE
    assert seen["estate_names_file"] == str(listing)
    assert listing.read_text(encoding="utf-8") == "".join(f"{n}\n" for n in sorted(SERVICES))
    # No runtime: nothing was mounted, no run container was named.
    assert seen["sandbox_container"] is None


def test_a_trial_without_an_estate_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = tmp_path / "run" / "aa-runs"
    seen: dict[str, Any] = {}

    def fake_settings(*args: Any, **kwargs: Any) -> Any:
        seen.update(kwargs)
        raise _Captured

    monkeypatch.setattr(abx_harness, "arm_x_settings", fake_settings)
    with pytest.raises(_Captured):
        abx_harness.run_arm_x(
            TASK,
            "r1",
            runs,
            tmp_path / "wt-x-1",
            5,
            artifacts_dir=tmp_path / "artifacts",
            require_sandbox=False,
            contained_roles=False,
            env={},
        )
    assert "estate_names_file" not in seen
    assert not (runs / abx_harness.ESTATE_NAMES_FILE).exists()
