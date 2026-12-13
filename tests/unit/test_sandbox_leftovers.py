"""Leftover-container detection: a killed run leaves a *running* container.

`--rm` fires when PID 1 exits, and PID 1 is `sleep infinity`, so a SIGKILLed harness leaves the
container up. These tests pin the warn-only detector: the `ps` argv it would execute, the
tightness of the trial-name filter, and that a broken probe or a real leftover never stops a run.

Hermetic like `test_sandbox_lifecycle`: injected runner, literal runtime, no daemon anywhere. The
`Runner` and `_settings` fixtures are imported from there rather than copied:
the two suites must not drift on what a staged lifecycle looks like.
"""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest

from autonomous_agent import processes
from autonomous_agent.roles.sandbox import (
    is_trial_container_name,
    leftover_trial_containers,
    sandbox_session,
)
from tests.unit.test_sandbox_lifecycle import RUNTIME, Runner, _settings

#: A name shaped exactly as `container_name` shapes one: `aa-<sanitised run id>-<8 hex>`.
TRIAL = "aa-per-category-allocation-v1-x-1-ab12cd34"


class PsRunner(Runner):
    """`Runner`, plus staged `ps` output — the fixture it has no reason to carry for the lifecycle."""

    def __init__(self, ps_stdout: str = "", *, ps_raises: bool = False) -> None:
        super().__init__()
        self.ps_stdout = ps_stdout
        self.ps_raises = ps_raises

    def __call__(self, cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
        if len(cmd) > 1 and cmd[1] == "ps":
            self.calls.append(list(cmd))
            if self.ps_raises:
                raise OSError("no daemon answered")
            return processes.completed(list(cmd), 0, stdout=self.ps_stdout, stderr="")
        return super().__call__(cmd)


def test_the_ps_argv_asks_for_running_aa_containers_by_name() -> None:
    """One `ps`, filtered to the prefix, names only — the exact command an operator could re-run."""
    runner = PsRunner()
    leftover_trial_containers(runner=runner, runtime=RUNTIME)
    assert runner.argv_for("ps") == [
        RUNTIME,
        "ps",
        "--filter",
        "name=aa-",
        "--format",
        "{{.Names}}",
    ]


def test_trial_shaped_names_are_listed() -> None:
    runner = PsRunner(ps_stdout=f"{TRIAL}\naa-smoke-x-2-00ff00aa\n")
    assert leftover_trial_containers(runner=runner, runtime=RUNTIME) == [
        TRIAL,
        "aa-smoke-x-2-00ff00aa",
    ]


def test_the_operators_long_lived_containers_are_not_leftovers() -> None:
    """The filter is tight: `aa-sandbox` and `aa-executer` share the prefix, not the pattern.

    Both are long-lived containers, so a filter loose enough to name them would tell the operator
    to remove real infrastructure on every run.
    """
    runner = PsRunner(ps_stdout=f"aa-sandbox\naa-executer\n{TRIAL}\n")
    assert leftover_trial_containers(runner=runner, runtime=RUNTIME) == [TRIAL]


@pytest.mark.parametrize(
    "name",
    [
        "postgres",
        "aa-sandbox",
        "aa-executer",
        "aa-thing-x-1-zzzzzzzz",  # suffix is not hex
        "aa-thing-x-1-ab12cd3",  # suffix too short
        "aa-thing-x-1-AB12CD34",  # uuid4().hex is lowercase
        "aa-",
    ],
)
def test_names_outside_the_trial_pattern_are_rejected(name: str) -> None:
    assert not is_trial_container_name(name)


def test_a_trial_shaped_name_is_recognised() -> None:
    assert is_trial_container_name(TRIAL)


def test_a_broken_probe_lists_nothing_rather_than_raising() -> None:
    """Warn-only means the warning may fail; the run it decorates may not."""
    assert leftover_trial_containers(runner=PsRunner(ps_raises=True), runtime=RUNTIME) == []


def test_a_failed_ps_lists_nothing_rather_than_guessing() -> None:
    runner = Runner(fail_on="ps", stderr="daemon down")
    assert leftover_trial_containers(runner=runner, runtime=RUNTIME) == []


def test_sandbox_session_warns_about_a_leftover_and_still_creates(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The startup warning: printed before creation, naming the container and its removal command —
    and then the run proceeds, because detection is warn-only."""
    runner = PsRunner(ps_stdout=f"{TRIAL}\naa-sandbox\n")
    with sandbox_session(
        _settings(tmp_path, image="python:3.14-slim"),
        workspace=tmp_path / "workspace",
        run_id="r1",
        runner=runner,
        runtime=RUNTIME,
    ) as sandbox:
        assert sandbox is not None
    err = capsys.readouterr().err
    assert TRIAL in err
    assert f"rm --force {TRIAL}" in err
    assert "aa-sandbox" not in err
    assert runner.verbs.index("ps") < runner.verbs.index("run")


def test_a_created_container_carries_its_run_id_as_a_label(tmp_path: Path) -> None:
    """`--label aa.run_id=<id>`: a leaked container is attributable to its run without parsing the
    name (which truncates the id at 40 characters and appends noise)."""
    runner = PsRunner()
    with sandbox_session(
        _settings(tmp_path, image="python:3.14-slim"),
        workspace=tmp_path / "workspace",
        run_id="per-category-allocation-v1-x-1",
        runner=runner,
        runtime=RUNTIME,
    ):
        pass
    argv = runner.argv_for("run")
    assert argv[argv.index("--label") + 1] == "aa.run_id=per-category-allocation-v1-x-1"


def test_sandbox_session_is_silent_when_nothing_is_left_over(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runner = PsRunner(ps_stdout="aa-sandbox\n")
    with sandbox_session(
        _settings(tmp_path, image="python:3.14-slim"),
        workspace=tmp_path / "workspace",
        run_id="r1",
        runner=runner,
        runtime=RUNTIME,
    ):
        pass
    assert capsys.readouterr().err == ""
