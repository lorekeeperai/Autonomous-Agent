"""The Executer's container, created and removed by the product rather than by an operator.

Every test here is **hermetic**: `sandbox_session` takes an injected command runner and an explicit
runtime literal, so no container is ever created, no image is ever pulled and no docker daemon is
required. What is asserted is the **argv** the lifecycle would execute — which is the whole subject:
an argv without the bind mount builds a tree that is not the run's.
"""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest

from autonomous_agent import processes
from autonomous_agent.config import Settings
from autonomous_agent.roles.sandbox import (
    SANDBOX_WORKING_DIR,
    SandboxRequired,
    SandboxUnavailable,
    build_sandbox,
    sandbox_session,
)

#: Never executed — the runner is injected in every test — so this is a literal, not a probe result.
RUNTIME = "docker"


class Runner:
    """Records argv and reports success. `fail_on` fails every verb that matches.

    The verb is `cmd[1]` (`run`, `inspect`, `rm`, `images`), which separates the four calls the
    lifecycle can make without matching on the whole command line. `running` is what `inspect`
    reports, because "created and immediately exited" is a case worth being able to stage.
    """

    def __init__(self, *, fail_on: str = "", stderr: str = "", running: bool = True) -> None:
        self.calls: list[list[str]] = []
        self.fail_on = fail_on
        self.stderr = stderr
        self.running = running

    def __call__(self, cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
        self.calls.append(list(cmd))
        verb = cmd[1] if len(cmd) > 1 else ""
        failed = bool(self.fail_on) and verb == self.fail_on
        stdout = "true\n" if self.running else "false\n"
        if verb != "inspect":
            stdout = "c0ffee1234567890\n"
        return processes.completed(
            list(cmd),
            1 if failed else 0,
            stdout="" if failed else stdout,
            stderr=self.stderr if failed else "",
        )

    @property
    def verbs(self) -> list[str]:
        return [c[1] for c in self.calls if len(c) > 1]

    def argv_for(self, verb: str) -> list[str]:
        for call in self.calls:
            if len(call) > 1 and call[1] == verb:
                return call
        raise AssertionError(f"no {verb!r} command was run; ran {self.verbs}")


def _settings(
    tmp_path: Path,
    *,
    container: str | None = None,
    image: str | None = None,
    cache_mount: str | None = None,
) -> Settings:
    env = {
        "LOREKEEPER_PYTHON": "/x",
        "AA_RUNS_DIR": str(tmp_path),
        "AA_AUTHORITY_MODEL": "a",
        "AA_IMPLEMENTER_MODEL": "i",
        # A config file that does not exist, so "nothing configured" means nothing configured
        # rather than whatever the checkout's own `autonomous_agent.toml` happens to say. These
        # settings have a file source as well as an environment one, so the working
        # directory would otherwise be an input to every test here.
        "AA_CONFIG": str(tmp_path / "absent.toml"),
    }
    if container:
        env["AA_SANDBOX_CONTAINER"] = container
    if image:
        env["AA_SANDBOX_IMAGE"] = image
    if cache_mount:
        env["AA_SANDBOX_CACHE_MOUNT"] = cache_mount
    return Settings.from_env(env)


def test_the_run_workspace_is_bind_mounted_and_is_the_working_directory(tmp_path: Path) -> None:
    """The workspace the Developer wrote to is *in* the container.

    A sandbox attached to a container it did not create would have the Executer build whatever
    that container already held, and `IntegrationReport.build_ok` would describe someone else's tree.
    """
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    runner = Runner()
    with sandbox_session(
        _settings(tmp_path, image="python:3.14-slim"),
        workspace=workspace,
        run_id="r1",
        runner=runner,
        runtime=RUNTIME,
    ) as sandbox:
        assert sandbox is not None
        assert sandbox.working_dir == SANDBOX_WORKING_DIR

    argv = runner.argv_for("run")
    assert argv[0] == RUNTIME
    assert "-v" in argv
    assert f"{workspace}:{SANDBOX_WORKING_DIR}" in argv
    assert argv[argv.index("-w") + 1] == SANDBOX_WORKING_DIR
    assert argv[-3:] == ["python:3.14-slim", "sleep", "infinity"]


def test_the_container_is_created_detached_and_the_sandbox_is_bound_to_it(tmp_path: Path) -> None:
    """Detached, because `docker exec` needs something still running to exec into."""
    runner = Runner()
    with sandbox_session(
        _settings(tmp_path, image="img"),
        workspace=tmp_path / "workspace",
        run_id="r1",
        runner=runner,
        runtime=RUNTIME,
    ) as sandbox:
        assert sandbox is not None
        name = sandbox.container

    argv = runner.argv_for("run")
    assert "--detach" in argv
    assert argv[argv.index("--name") + 1] == name
    assert "r1" in name


def test_exactly_one_mount_by_default(tmp_path: Path) -> None:
    """The module's own rule: no host mounts beyond the run workspace."""
    runner = Runner()
    with sandbox_session(
        _settings(tmp_path, image="img"),
        workspace=tmp_path / "workspace",
        run_id="r1",
        runner=runner,
        runtime=RUNTIME,
    ):
        pass
    assert runner.argv_for("run").count("-v") == 1


def test_a_dependency_cache_mount_is_added_only_when_it_is_configured(tmp_path: Path) -> None:
    """Opt-in, absent by default, and it widens the blast radius — hence a second setting."""
    runner = Runner()
    with sandbox_session(
        _settings(tmp_path, image="img", cache_mount=f"{tmp_path / 'm2'}:/root/.m2"),
        workspace=tmp_path / "workspace",
        run_id="r1",
        runner=runner,
        runtime=RUNTIME,
    ):
        pass
    argv = runner.argv_for("run")
    assert argv.count("-v") == 2
    assert f"{tmp_path / 'm2'}:/root/.m2" in argv


def test_the_container_is_removed_on_the_happy_path(tmp_path: Path) -> None:
    runner = Runner()
    with sandbox_session(
        _settings(tmp_path, image="img"),
        workspace=tmp_path / "workspace",
        run_id="r1",
        runner=runner,
        runtime=RUNTIME,
    ) as sandbox:
        assert sandbox is not None
        assert "rm" not in runner.verbs
        name = sandbox.container

    assert runner.verbs[-1] == "rm"
    assert runner.argv_for("rm")[-1] == name


def test_the_container_is_removed_when_the_body_raises(tmp_path: Path) -> None:
    """The reason this is a context manager: teardown cannot be forgotten, and a paid run that dies
    mid-graph must not leave a container running with the workspace mounted into it."""
    runner = Runner()
    with (
        pytest.raises(ZeroDivisionError),
        sandbox_session(
            _settings(tmp_path, image="img"),
            workspace=tmp_path / "workspace",
            run_id="r1",
            runner=runner,
            runtime=RUNTIME,
        ),
    ):
        raise ZeroDivisionError("the graph died")

        # `ps` precedes `run` (the leftover warning); the subject here:
        # a body that raises still ends at `rm`.
    assert runner.verbs[0:2] == ["ps", "run"]
    assert runner.verbs[-1] == "rm"


def test_a_failing_teardown_does_not_mask_the_bodys_exception(tmp_path: Path) -> None:
    """Teardown never raises. A container already gone is the normal case for `--rm`, and an error
    raised while unwinding would replace the exception that actually ended the run."""
    runner = Runner(fail_on="rm", stderr="No such container")
    with (
        pytest.raises(ZeroDivisionError),
        sandbox_session(
            _settings(tmp_path, image="img"),
            workspace=tmp_path / "workspace",
            run_id="r1",
            runner=runner,
            runtime=RUNTIME,
        ),
    ):
        raise ZeroDivisionError("the graph died")

    assert runner.verbs[-1] == "rm"


def test_a_container_that_exits_immediately_is_an_actionable_error(tmp_path: Path) -> None:
    """`run --detach` exits 0 as soon as the container is *started*, so an image that rejects the
    keep-alive command leaves nothing to exec into — a mid-run `docker exec` failure unless it is
    caught here, at role-construction time, before any role has been paid for."""
    runner = Runner(running=False)
    with (
        pytest.raises(SandboxUnavailable, match="exited immediately"),
        sandbox_session(
            _settings(tmp_path, image="img"),
            workspace=tmp_path / "workspace",
            run_id="r1",
            runner=runner,
            runtime=RUNTIME,
        ),
    ):
        pytest.fail("the body must not run when the container is already gone")
    assert runner.verbs[-1] == "rm"


def test_a_named_container_is_attached_to_and_nothing_is_created_or_removed(tmp_path: Path) -> None:
    """The attach deployment shape: `AA_SANDBOX_CONTAINER` names a running
    container the operator owns, so the product neither creates it nor removes it."""
    runner = Runner()
    with sandbox_session(
        _settings(tmp_path, container="agent-workspace", image="img"),
        workspace=tmp_path / "workspace",
        run_id="r1",
        runner=runner,
        runtime=RUNTIME,
    ) as sandbox:
        assert sandbox is not None
        assert sandbox.container == "agent-workspace"
        assert sandbox.working_dir == SANDBOX_WORKING_DIR

    assert runner.calls == []


def test_nothing_configured_still_raises_sandbox_required(tmp_path: Path) -> None:
    runner = Runner()
    with (
        pytest.raises(SandboxRequired, match="AA_SANDBOX_IMAGE"),
        sandbox_session(
            _settings(tmp_path),
            workspace=tmp_path / "workspace",
            run_id="r1",
            runner=runner,
            runtime=RUNTIME,
        ),
    ):
        pass
    assert runner.calls == []


def test_nothing_configured_may_still_be_waived_explicitly(tmp_path: Path) -> None:
    runner = Runner()
    with sandbox_session(
        _settings(tmp_path),
        workspace=tmp_path / "workspace",
        run_id="r1",
        required=False,
        runner=runner,
        runtime=RUNTIME,
    ) as sandbox:
        assert sandbox is None
    assert runner.calls == []


def test_a_docker_failure_is_an_actionable_error_naming_what_to_fix(tmp_path: Path) -> None:
    """No daemon, no image, a bad mount: all one class of failure, and all raised where the caller
    builds roles rather than mid-run after the authoring roles have been paid for."""
    runner = Runner(fail_on="run", stderr="Unable to find image 'img:latest' locally")
    with (
        pytest.raises(SandboxUnavailable) as caught,
        sandbox_session(
            _settings(tmp_path, image="img"),
            workspace=tmp_path / "workspace",
            run_id="r1",
            runner=runner,
            runtime=RUNTIME,
        ),
    ):
        pass
    message = str(caught.value)
    assert "img" in message
    assert RUNTIME in message
    assert "Unable to find image" in message
    # Caught by `cli.main`'s handler, so an operator gets the sentence and exit code 2
    # rather than a traceback.
    assert isinstance(caught.value, SandboxRequired)
    assert runner.verbs == ["ps", "run", "rm"]


def test_no_container_runtime_is_an_actionable_error(tmp_path: Path) -> None:
    """The runtime is probed by running it, so "not found" is a configuration message, not a crash."""
    runner = Runner(fail_on="images")
    with (
        pytest.raises(SandboxUnavailable, match="no container runtime"),
        sandbox_session(
            _settings(tmp_path, image="img"),
            workspace=tmp_path / "workspace",
            run_id="r1",
            runner=runner,
        ),
    ):
        pass


def test_an_image_with_no_workspace_is_refused_rather_than_mounted_blind(tmp_path: Path) -> None:
    """`workspace=None` is the dry-run shape (`build_roles` with no ledger). There is nothing to
    mount, and a container without the mount is what this module exists to prevent."""
    runner = Runner()
    with (
        pytest.raises(SandboxRequired, match="workspace"),
        sandbox_session(
            _settings(tmp_path, image="img"),
            workspace=None,
            run_id="r1",
            runner=runner,
            runtime=RUNTIME,
        ),
    ):
        pass
    assert runner.calls == []


def test_build_sandbox_attaches_but_will_not_create_and_says_so(tmp_path: Path) -> None:
    """`build_sandbox` cannot own a container's lifetime — it returns a value rather than yielding
    one, so there is no point at which it could remove what it made. An image configured with no
    container therefore names the API that can, instead of quietly running unmounted."""
    assert build_sandbox(_settings(tmp_path, container="agent-workspace")) is not None
    with pytest.raises(SandboxUnavailable, match="sandbox_session"):
        build_sandbox(_settings(tmp_path, image="img"))


def test_the_image_and_cache_mount_settings_prefer_the_environment_over_the_file(
    tmp_path: Path,
) -> None:
    """Same precedence as everything else in `config.py`: env, then the TOML file, then absent."""
    config = tmp_path / "autonomous_agent.toml"
    config.write_text(
        'lorekeeper_python = "/x"\n'
        'sandbox_image = "from-file"\n'
        'sandbox_container = "container-from-file"\n'
        'sandbox_cache_mount = "/a:/b"\n'
    )
    base = {"AA_CONFIG": str(config), "AA_AUTHORITY_MODEL": "a", "AA_IMPLEMENTER_MODEL": "i"}
    from_file = Settings.from_env(base)
    assert from_file.sandbox_image == "from-file"
    assert from_file.sandbox_container == "container-from-file"
    assert from_file.sandbox_cache_mount == "/a:/b"

    from_env = Settings.from_env(
        {
            **base,
            "AA_SANDBOX_IMAGE": "from-env",
            "AA_SANDBOX_CONTAINER": "container-from-env",
            "AA_SANDBOX_CACHE_MOUNT": "/c:/d",
        }
    )
    assert from_env.sandbox_image == "from-env"
    assert from_env.sandbox_container == "container-from-env"
    assert from_env.sandbox_cache_mount == "/c:/d"

    absent = {"LOREKEEPER_PYTHON": "/x", "AA_CONFIG": str(tmp_path / "absent.toml")}
    assert Settings.from_env(absent).sandbox_image is None
    assert Settings.from_env(absent).sandbox_cache_mount is None
    assert Settings.from_env(absent).sandbox_container is None


def test_a_malformed_cache_mount_is_refused_at_configuration_time(tmp_path: Path) -> None:
    """A value that looks configured and mounts nothing is worse than an error — the same rule
    `_flag` follows for the boolean settings."""
    with pytest.raises(ValueError, match="AA_SANDBOX_CACHE_MOUNT"):
        _settings(tmp_path, cache_mount="/just-a-host-path")
    with pytest.raises(ValueError, match="AA_SANDBOX_CACHE_MOUNT"):
        _settings(tmp_path, cache_mount="relative:/root/.m2")


def test_a_waived_sandbox_is_none_even_when_an_image_is_configured() -> None:
    """`required=False` is an explicit waiver and must never raise.

    The `required` check comes before the image check: `--no-sandbox` is a caller that wants no
    sandbox, so an `AA_SANDBOX_IMAGE` left in the environment must not kill the run at role
    construction, before a model is ever called. A waiver has to win over a setting nobody asked
    to be enforced.
    """
    settings = Settings(
        lorekeeper_python="/usr/bin/python3", sandbox_image="maven:3.9.9-amazoncorretto-21"
    )
    assert build_sandbox(settings, required=False) is None

    # ...and the same configuration still refuses when the caller *does* require one, naming
    # `sandbox_session` as the shape that mounts the workspace.
    with pytest.raises(SandboxUnavailable, match="sandbox_session"):
        build_sandbox(settings, required=True)
