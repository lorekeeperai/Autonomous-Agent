"""No secret in an argument vector.

A `docker run` command line is visible to any process listing on the host, so a launch **names**
its variables (`-e NAME`) and the launcher starts the runtime with an environment that is its own
plus exactly those values (`containers.process_environment`); an argv that names a variable and
carries no value for it is refused (`LaunchEnvironmentMissing`) instead of starting a container
without credentials.

Every value below is a sentinel; nothing here reads a real credential.
"""

from __future__ import annotations

import asyncio
import re
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import containers, processes
from autonomous_agent import dispatcher as dispatcher_module
from autonomous_agent.containers import (
    CLIENT_OWN_VARIABLES,
    CREDENTIAL_KEYS,
    AgentMounts,
    LaunchArgv,
    LaunchEnvironmentMissing,
    agent_env,
    agent_run_argv,
    container_run_argv,
    exec_argv,
    foreign_host_paths,
    launch_env_of,
    process_environment,
)
from autonomous_agent.harness import (
    abx_harness,
    arm_canary,
    arm_container,
    arm_store_probe,
)
from autonomous_agent.harness import (
    arm_run as abx_benchmark,
)
from autonomous_agent.harness.arm_container import ArmMounts, container_env, run_launch


def _joined(separator: str, *parts: str) -> str:
    """A fixture value assembled from parts, so that no literal has a credential's shape."""
    return separator.join(parts)


REPO = Path(__file__).resolve().parents[2]

KEY_ID = _joined("", "AKIA", "SENTINEL950KEYID")
SECRET = _joined("", "sentinel-950-", "secret-Zq1/x+Y=")
TOKEN = _joined("", "sentinel-950-", "session-token-IQoJb3JpZ2luX2Vj==")
STORE_KEY_ID = _joined("", "ASIA", "SENTINEL950STORE")
STORE_SECRET = _joined("", "sentinel-950-", "store-secret-9f8e/7d+=")
STORE_TOKEN = _joined("", "sentinel-950-", "store-token-AbCdEf==")
SENTINELS = (KEY_ID, SECRET, TOKEN, STORE_KEY_ID, STORE_SECRET, STORE_TOKEN)

CREDENTIALS = {
    "AWS_ACCESS_KEY_ID": KEY_ID,
    "AWS_SECRET_ACCESS_KEY": SECRET,
    "AWS_SESSION_TOKEN": TOKEN,
}
LOREKEEPER = {
    "LOREKEEPER_AWS_ACCESS_KEY_ID": STORE_KEY_ID,
    "LOREKEEPER_AWS_SECRET_ACCESS_KEY": STORE_SECRET,
    "LOREKEEPER_AWS_SESSION_TOKEN": STORE_TOKEN,
    "LOREKEEPER_S3_KB_BUCKET": "kb-under-test",
}


def _arm_env() -> dict[str, str]:
    return container_env(
        credentials=CREDENTIALS, region="us-east-1", model_id="a-model", lorekeeper=LOREKEEPER
    )


def _role_env() -> dict[str, str]:
    return agent_env(region="us-east-1", credentials=CREDENTIALS, lorekeeper=LOREKEEPER)


def _arm_mounts(tmp_path: Path) -> ArmMounts:
    return ArmMounts(worktree=tmp_path / "wt", config_dir=tmp_path / "cfg", caches=())


def _launches(tmp_path: Path) -> dict[str, list[str]]:
    """Every `docker run` the product and the harness can build, with sentinel credentials."""
    seen: list[list[str]] = []

    def canary_runner(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        seen.append(argv)  # type: ignore[arg-type]
        return processes.completed(list(argv), 1, stdout="", stderr="")

    marker = tmp_path / "marker"
    marker.write_text("x", encoding="utf-8")
    arm_canary.run_canary(
        canary_runner,
        runtime="docker",
        image="aa-arm:test",
        mounts=_arm_mounts(tmp_path),
        marker=marker,
        probes=[str(marker)],
    )
    return {
        "agent arm": container_run_argv(
            runtime="docker",
            image="aa-arm:test",
            name="aa-a-1",
            run_id="run-950",
            mounts=_arm_mounts(tmp_path),
            env=_arm_env(),
            command=["claude", "-p", "the task"],
        ),
        "arm X run container": container_run_argv(
            runtime="docker",
            image="aa-arm:test",
            name="aa-x-1",
            run_id="run-950",
            mounts=_arm_mounts(tmp_path),
            env=_arm_env(),
            keep_alive=True,
        ),
        "role container": agent_run_argv(
            runtime="docker",
            image="aa-role:test",
            name="aa-run-role-business-1",
            run_id="run-950",
            mounts=AgentMounts(agent_dir=tmp_path / "agent"),
            env=_role_env(),
        ),
        "store probe": arm_store_probe.store_probe_argv(
            runtime="docker", image="aa-arm:test", env=_arm_env(), run_id="run-950"
        ),
        "imds probe": abx_benchmark.imds_probe_argv(
            runtime="docker", image="aa-arm:test", run_id="run-950"
        ),
        "canary": seen[0],
        "sandbox exec": exec_argv("docker", "aa-x-1", "echo hi", 30),
    }


def _named(argv: Sequence[str]) -> list[str]:
    return [argv[i + 1] for i, arg in enumerate(argv) if arg == "-e" and i + 1 < len(argv)]


# --------------------------------------------------------------------------- the argument vector


def test_no_launch_argv_holds_a_variable_value(tmp_path: Path) -> None:
    launches = _launches(tmp_path)
    for what, argv in launches.items():
        joined = "\x00".join(argv)
        for sentinel in SENTINELS:
            assert sentinel not in joined, f"{what}: a credential value is in the argv"
        for token in _named(argv):
            name, _, value = token.partition("=")
            assert re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name), f"{what}: not a name: {name!r}"
            # A value rides only for the two fixed container paths the runtime's client reads
            # for itself; every other variable - each credential among them - is a bare name.
            assert "=" not in token or name in CLIENT_OWN_VARIABLES, f"{what}: `-e {name}=…`"
            if value:
                assert value == launch_env_of(argv)[name] and value.startswith("/")
        if what != "sandbox exec":
            # The parser that decides what reaches the runtime's client sees every bare name.
            bare = [token for token in _named(argv) if "=" not in token]
            assert containers.named_variables(argv) == bare, what
    # The names are all there: the allow-list is whole, only the values are elsewhere.
    names = lambda argv: sorted(token.partition("=")[0] for token in _named(argv))
    assert names(launches["agent arm"]) == sorted(_arm_env())
    assert names(launches["role container"]) == sorted(_role_env())
    # No value of any other variable - a region, a model id, a bucket - rides after `-e` either.
    for what in ("agent arm", "role container", "store probe"):
        env = launch_env_of(launches[what])
        riding = {t.partition("=")[2] for t in _named(launches[what])} - {""}
        assert riding == {env[k] for k in CLIENT_OWN_VARIABLES if k in env}, what


def test_the_variables_that_keep_a_value_can_never_be_a_credential() -> None:
    assert frozenset({"HOME", "PATH"}) == CLIENT_OWN_VARIABLES
    assert not CLIENT_OWN_VARIABLES & CREDENTIAL_KEYS
    assert not any("AWS" in name or name.startswith("LOREKEEPER_") for name in CLIENT_OWN_VARIABLES)


def test_the_launch_environment_carries_exactly_the_forwarded_values(tmp_path: Path) -> None:
    env = _arm_env()
    argv = _launches(tmp_path)["agent arm"]
    assert isinstance(argv, LaunchArgv)
    assert launch_env_of(argv) == env
    host = {"PATH": "/usr/bin", "HOME": "/home/operator", "AWS_SECRET_ACCESS_KEY": "the-hosts-own"}
    process = process_environment(argv, host)
    assert process is not None
    # The launcher's own environment plus exactly the named values - the container's value wins
    # where the host has a variable of the same name (`docker run -e NAME` copies the client's) -
    # and the client keeps its own HOME and PATH: those two ride in the argv as fixed paths.
    named = {k: v for k, v in env.items() if k not in CLIENT_OWN_VARIABLES}
    assert process == {**host, **named}
    assert process["AWS_SECRET_ACCESS_KEY"] == SECRET
    assert process["HOME"] == "/home/operator" and process["PATH"] == "/usr/bin"
    assert f"HOME={env['HOME']}" in argv and f"PATH={env['PATH']}" in argv
    # An argv that names no variable needs no environment of its own: the client inherits.
    assert process_environment(containers.kill_argv("docker", "aa-a-1"), host) is None
    assert process_environment(exec_argv("docker", "aa-x-1", "true", 5), host) is None


def test_an_e_flag_of_the_containers_command_is_not_a_variable(tmp_path: Path) -> None:
    argv = container_run_argv(
        runtime="docker",
        image="aa-arm:test",
        name="aa-a-1",
        run_id="run-950",
        mounts=_arm_mounts(tmp_path),
        env=_arm_env(),
        command=["grep", "-e", "PATTERN", "-e", "OTHER", "file"],
    )
    assert "PATTERN" not in containers.named_variables(argv)
    process = process_environment(argv, {"PATH": "/usr/bin"})
    assert process is not None and "PATTERN" not in process
    # Any other command of the runtime names nothing, whatever its tokens are.
    assert process_environment(["docker", "exec", "c", "grep", "-e", "X", "f"], {}) is None
    assert process_environment(["mvn", "-e", "verify"], {}) is None


def test_a_derived_argv_keeps_its_launch_environment(tmp_path: Path) -> None:
    argv = _launches(tmp_path)["store probe"]  # built by slicing and concatenating (`-i`)
    assert isinstance(argv, LaunchArgv) and launch_env_of(argv) == _arm_env()
    base = _launches(tmp_path)["agent arm"]
    assert launch_env_of(base[:3] + ["--init"] + base[3:]) == _arm_env()
    assert launch_env_of(["timeout", "5", *[]] + base) == _arm_env()
    assert launch_env_of(base.copy()) == _arm_env()


def test_an_argv_that_lost_its_values_is_refused_by_name(tmp_path: Path) -> None:
    lost = list(_launches(tmp_path)["agent arm"])  # a plain list: it carries no values
    with pytest.raises(LaunchEnvironmentMissing) as raised:
        process_environment(lost, {"PATH": "/usr/bin"})
    message = str(raised.value)
    assert "AWS_SECRET_ACCESS_KEY" in message, "the refusal names the variables"
    for sentinel in SENTINELS:
        assert sentinel not in message


def test_the_gate_and_sandbox_containers_take_nothing_from_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Node gate's `-e` values are the design's literals (its home, its cache paths) and the
    Developer's sandbox container has no `-e` at all: neither can carry a credential, whatever the
    launching process holds."""
    from autonomous_agent.harness import node_gate
    from autonomous_agent.roles import sandbox

    for name, value in {**CREDENTIALS, **LOREKEEPER}.items():
        monkeypatch.setenv(name, value)
    gate = node_gate._container_argv("docker", tmp_path / "repo", tmp_path / "npm", "npm test")
    created = sandbox._create_argv(
        runtime="docker",
        image="img",
        name="aa-sbx",
        run_id="run-950",
        workspace=tmp_path / "ws",
        cache_mount=None,
    )
    for argv in (gate, created):
        for sentinel in SENTINELS:
            assert sentinel not in "\x00".join(argv)
    assert "-e" not in created
    for token in _named(gate):
        name = token.partition("=")[0]
        assert not ("AWS" in name or name.startswith("LOREKEEPER_")), name


# --------------------------------------------------------------------------- every call site


def test_every_runner_call_site_passes_the_launch_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launches = _launches(tmp_path)
    monkeypatch.setenv("AA950_HOST_ONLY", "host")

    def expect(env: Any, argv: Sequence[str], what: str) -> None:
        assert isinstance(env, dict), f"{what}: the runtime was started without `env=`"
        for name, value in launch_env_of(argv).items():
            if name not in CLIENT_OWN_VARIABLES:
                assert env.get(name) == value, f"{what}: {name} did not reach the runtime's client"
        assert env.get("AA950_HOST_ONLY") == "host", f"{what}: the launcher's own environment"

    # 1. The benchmark's arm and arm-X run container: `run_launch`, `subprocess.run`'s shape.
    calls: list[dict[str, Any]] = []

    def fake_run(argv: Sequence[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append({"argv": argv, **kwargs})
        return processes.completed(list(argv), 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    run_launch(launches["agent arm"], capture_output=True, text=True, check=False)
    expect(calls[-1]["env"], launches["agent arm"], "run_launch")
    assert calls[-1]["capture_output"] is True, "every other argument passes through"
    run_launch(containers.kill_argv("docker", "aa-a-1"), check=False)
    assert calls[-1].get("env") is None, "a command that names no variable inherits"
    with pytest.raises(LaunchEnvironmentMissing):
        run_launch(list(launches["agent arm"]))

    # 2. The canary's and the IMDS probe's real runner.
    arm_canary.run_process(launches["canary"])
    expect(calls[-1]["env"], launches["canary"], "arm_canary.run_process")

    # 3. The store probe's real runner (`Popen`'s shape, the handshake).
    spawned: list[dict[str, Any]] = []

    class _Dead:
        stdin = stdout = stderr = None

    def spawn(argv: Sequence[str], **kwargs: Any) -> Any:
        spawned.append({"argv": argv, **kwargs})
        raise _Spawned

    class _Spawned(Exception):
        pass

    with pytest.raises(_Spawned):
        arm_store_probe.run_process(launches["store probe"], spawn=spawn)
    expect(spawned[-1]["env"], launches["store probe"], "arm_store_probe.run_process")

    # 4. The dispatcher's real runner (`asyncio.create_subprocess_exec`).
    started: list[dict[str, Any]] = []

    async def fake_exec(*argv: str, **kwargs: Any) -> Any:
        started.append({"argv": argv, **kwargs})
        raise _Spawned

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    with pytest.raises(_Spawned):
        asyncio.run(dispatcher_module.SubprocessRunner().start(launches["role container"]))
    expect(started[-1]["env"], launches["role container"], "SubprocessRunner.start")
    with pytest.raises(LaunchEnvironmentMissing):
        asyncio.run(dispatcher_module.SubprocessRunner().start(list(launches["role container"])))


#: Modules that build a launch and may not fall back to a bare `subprocess.run` as its runner.
LAUNCHING_MODULES = (
    "autonomous_agent/harness/abx_harness.py",
    "autonomous_agent/harness/arm_run.py",
    "autonomous_agent/harness/arm_canary.py",
    "autonomous_agent/harness/arm_store_probe.py",
    "autonomous_agent/dispatcher.py",
)
BARE_DEFAULT = re.compile(
    r"subprocess\.run\s+if\s+runner\s+is\s+None|if\s+runner\s+is\s+not\s+None\s+else\s+subprocess\.run"
)


def test_no_launching_module_defaults_to_a_bare_subprocess_run() -> None:
    for relative in LAUNCHING_MODULES:
        source = (REPO / relative).read_text(encoding="utf-8")
        assert not BARE_DEFAULT.search(source), (
            f"{relative}: a default runner of `subprocess.run` starts the runtime without the "
            "launch environment - use `arm_container.run_launch`"
        )
        if "container_run_argv(" in source or "agent_run_argv(" in source:
            # `run_process` is the canary's / the store probe's real runner, checked above.
            assert any(
                name in source for name in ("process_environment", "run_launch", "run_process")
            ), f"{relative} builds a launch and never passes its environment on"
    # The one builder writes names; no caller can ask it for a `NAME=value` form.
    builder = (REPO / "autonomous_agent/containers.py").read_text(encoding="utf-8")
    assert builder.count('f"{key}={env[key]}"') == 1, "one place writes a value"
    assert 'f"{key}={env[key]}" if key in CLIENT_OWN_VARIABLES else key' in builder


def test_the_harness_runs_its_containers_through_run_launch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert abx_harness.run_launch is arm_container.run_launch
    source = (REPO / "autonomous_agent/harness/abx_harness.py").read_text(encoding="utf-8")
    assert (
        source.count("run_launch if runner is None else runner")
        + source.count("runner if runner is not None else run_launch")
        >= 2
    ), "the arm's launch and the arm-X run container"


# --------------------------------------------------------------------------- records and logs


def test_launch_records_and_log_lines_hold_no_value(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from tests.unit.test_dispatcher import FakeProcess, FakeRunner, _dispatcher

    creds = {**CREDENTIALS, "AWS_REGION": "us-east-1"}
    runner = FakeRunner(lambda r, a: FakeProcess(r, a, rc=3, output=None))
    d, ledger = _dispatcher(
        tmp_path,
        runner,
        credentials=lambda label, remaining: dict(creds),
        lorekeeper_env=lambda: dict(LOREKEEPER),
    )
    with pytest.raises(dispatcher_module.ContainerFailed) as raised:
        asyncio.run(d.role_agent("business").invoke_async("x"))
    run_dir = Path(ledger["run_dir"])
    recorded = str(raised.value)
    for path in run_dir.rglob("*"):
        if path.is_file():
            recorded += path.read_text(encoding="utf-8", errors="replace")
    captured = capsys.readouterr()
    recorded += captured.out + captured.err
    # A message that quotes the command quotes the names-only argv.
    argv = runner.started[0]
    recorded += " ".join(argv) + repr(argv) + str(processes.completed(argv, 1))
    recorded += str(processes.timed_out(argv, 5)) + str(subprocess.CalledProcessError(1, argv))
    for sentinel in SENTINELS:
        assert sentinel not in recorded
    assert launch_env_of(argv)["AWS_SECRET_ACCESS_KEY"] == SECRET, "and the container still gets it"

    # The store probe's verdict and a timeout it raises carry no value either.
    probe = arm_store_probe.store_probe_argv(
        runtime="docker", image="aa-arm:test", env=_arm_env(), run_id="run-950"
    )

    def timing_out(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        raise processes.timed_out(list(argv), 1, output="", stderr=f"boom {SECRET}")

    verdict = arm_store_probe.run_store_probe(
        timing_out,
        runtime="docker",
        image="aa-arm:test",
        env=_arm_env(),
        run_id="run-950",
        argv=probe,
        sleep=lambda s: None,
    )
    assert SECRET not in repr(verdict)


# --------------------------------------------------------------------------- the leak audit


def test_the_leak_audit_reads_the_launch_environment(tmp_path: Path) -> None:
    mounts = _arm_mounts(tmp_path)
    clean = container_run_argv(
        runtime="docker",
        image="aa-arm:test",
        name="aa-a-1",
        run_id="run-950",
        mounts=mounts,
        env=_arm_env(),
        command=["true"],
    )
    assert foreign_host_paths(clean, mounts) == []
    leaking = container_run_argv(
        runtime="docker",
        image="aa-arm:test",
        name="aa-a-1",
        run_id="run-950",
        mounts=mounts,
        env={**_arm_env(), "SOME_PATH": "/home/operator/secret-dir"},
        command=["true"],
    )
    assert "/home/operator/secret-dir" not in "\x00".join(leaking)
    assert foreign_host_paths(leaking, mounts) == ["/home/operator/secret-dir"]
    # The `NAME=value` form, where a caller hands one over, is read too.
    assert foreign_host_paths(["-e", "X=/home/operator/other"], mounts) == ["/home/operator/other"]


# --------------------------------------------------------------------------- a real container


def test_a_real_container_receives_the_values(tmp_path: Path) -> None:
    runtime = shutil.which("docker") or shutil.which("podman")
    if runtime is None:
        pytest.skip("no container runtime on this box")
    image = "busybox:latest"
    present = processes.run(
        [runtime, "image", "inspect", image], capture_output=True, text=True, check=False
    )
    if present.returncode != 0:
        pytest.skip(f"{image} is not present locally (no pull in a test)")
    argv = LaunchArgv(
        [runtime, "run", "--rm", "-e", "AA950_SECRET", "-e", "AA950_PLAIN", image]
        + ["sh", "-c", 'printf "%s|%s" "$AA950_SECRET" "$AA950_PLAIN"'],
        {"AA950_SECRET": SECRET, "AA950_PLAIN": "plain value with spaces"},
    )
    done = run_launch(argv, capture_output=True, text=True, check=False, timeout=120)
    if done.returncode != 0:
        pytest.skip(f"the runtime could not run {image}: {done.stderr.strip()[-200:]}")
    assert done.stdout == f"{SECRET}|plain value with spaces"
    assert SECRET not in " ".join(argv)


# --------------------------------------------------------------------------- the runbook
