"""The pure builders behind every agent container: container-side paths, the mount set a kind may
see, the allow-listed environment, the hardened `docker run`/`kill`/`exec` argv, the image check and
the sweep argv.

Each container is a throwaway with exactly the declared mounts and an environment built from an
allow-list, so that the paths a kind may not see are *absent* rather than refused by a hook. The
product's own roles - the Business Agent, the Solutions-Architect, the Developer and its fan-out
children, the researchers, the Executer - and the benchmark's contained arms
(`autonomous_agent/harness/arm_container.py` imports this module) share the same shape.

Nothing here runs a process, reads `os.environ`, or touches a path other than to spell it.
"""

from __future__ import annotations

import re
import shlex
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from autonomous_agent import project_config

#: Container-side paths. The workspace is mounted at the path the Executer's sandbox uses
#: (`roles/sandbox.SANDBOX_WORKING_DIR`), so a Developer child and the Executer see the same tree at
#: the same place; `/agent` is the launch's own directory (`<run>/agents/<agent-id>/`, the protocol's
#: input and output files); `/shared` is the run's `shared/` (`shared_workspace.py`'s jail).
CONTAINER_WORKSPACE: str = project_config.default("containers.workspace")
CONTAINER_AGENT_DIR: str = project_config.default("containers.agent_dir")
CONTAINER_SHARED: str = project_config.default("containers.shared")
CONTAINER_HOME: str = project_config.default("containers.home")
#: Where a building container's Maven local repository sits - the Executer image's `MAVEN_CONFIG`:
#: `Settings.maven_cache_dir` is bind-mounted here for the Executer role and the preflight kind by
#: `ContainerDispatcher.mounts_for`.
CONTAINER_M2: str = project_config.default("containers.m2")
#: Where a building container's npm cache sits under `toolchain = "node"`: `Settings.npm_cache_dir`
#: is bind-mounted here as the Maven repository is at `CONTAINER_M2` - the second mountable cache,
#: for the building kinds only. The same path as the arm image's
#: `autonomous_agent.harness.arm_cache.CONTAINER_NPM`.
CONTAINER_NPM: str = project_config.default("containers.npm")
CONTAINER_CONFIG_DIR: str = project_config.default("containers.config_dir")
CONTAINER_ETC: str = project_config.default("containers.etc")
#: `/tmp`'s mount options: Docker mounts a tmpfs `noexec` by default, and under it Maven's jansi
#: native library fails to load from `/tmp` - surefire and jacoco forks that extract natives fail
#: outright. `exec` allows every native-extraction path at once; `nosuid` keeps the one thing
#: `noexec` was buying; the size is a ceiling on RAM-backed scratch, not an allocation.
TMP_TMPFS_OPTIONS: str = project_config.default("containers.tmp_tmpfs_options")
#: `/home/agent/.cache`'s mount options: Docker mounts a tmpfs root-owned `755`, and under
#: `--user 1000:1000` on a read-only root nothing can `chown` it afterwards. `uid`/`gid` hand the
#: mount to the user `CONTAINER_USER` names at mount time; no `exec` - only `/tmp`'s native
#: extraction needs it.
CACHE_TMPFS_OPTIONS: str = project_config.default("containers.cache_tmpfs_options")
#: Every tmpfs target with its options, in argv order; `CONTAINER_TMPFS` is the targets alone.
#: The container's scratch tmpfs - the one place an arm may read outside `/workspace`: per
#: container, destroyed with it, shared with nothing.
CONTAINER_TMP: str = project_config.default("containers.tmp")
TMPFS_OPTIONS: Mapping[str, str] = {
    CONTAINER_TMP: TMP_TMPFS_OPTIONS,
    f"{CONTAINER_HOME}/.cache": CACHE_TMPFS_OPTIONS,
}
CONTAINER_TMPFS: tuple[str, ...] = tuple(TMPFS_OPTIONS)
#: Where `uv` keeps its cache and the tool environments `uvx` builds: under `/tmp`, the one tmpfs
#: mounted with `exec`. Docker mounts a tmpfs `noexec` unless told otherwise, so under `~/.cache`
#: (`CACHE_TMPFS_OPTIONS`, no `exec`) a freshly installed entry script cannot run (`Failed to spawn …
#: Permission denied (os error 13)`). Per container, destroyed with it - nothing is shared between
#: two arms or with the host.
CONTAINER_UV_CACHE_DIR: str = project_config.default("containers.uv_cache_dir")
#: The tool-cache environment every container this repository starts receives: `agent_env` adds it to
#: the role containers; `autonomous_agent.harness.arm_mcp.with_tool_cache_env` gives it to each stdio server of the
#: agent arms (their container environment stays the pinned allow-list).
TOOL_CACHE_ENV: Mapping[str, str] = {"UV_CACHE_DIR": CONTAINER_UV_CACHE_DIR}
CONTAINER_USER: str = project_config.default("containers.user")
PIDS_LIMIT: int = project_config.default("containers.pids_limit")
#: The hardening every container this package starts carries (`[containers]` of the project file):
#: a read-only root, the capabilities dropped, the security options.
READ_ONLY_ROOT: bool = project_config.default("containers.read_only")
CAP_DROP: tuple[str, ...] = tuple(project_config.default("containers.cap_drop"))
SECURITY_OPT: tuple[str, ...] = tuple(project_config.default("containers.security_opt"))
KEEP_ALIVE_COMMAND: tuple[str, ...] = tuple(project_config.default("containers.keep_alive_command"))
#: What the images provide; spelled here because the environment is built, not inherited.
CONTAINER_JAVA_HOME: str = project_config.default("containers.java_home")
CONTAINER_PATH: str = project_config.default("containers.path")
CONTAINER_LANG: str = project_config.default("containers.lang")
#: The interpreter the in-image Lorekeeper server runs under (the images install the package with
#: python3.12, as the arm image does) and the one this package runs under (a uv-made 3.14 venv).
CONTAINER_LOREKEEPER_PYTHON: str = project_config.default("containers.lorekeeper_python")
AGENT_PYTHON: str = project_config.default("containers.agent_python")
#: The one command every agent container runs: the entry point reads `/agent/input/` and writes
#: `/agent/output.json`, `/agent/trace.jsonl` and `/agent/usage.json`.
AGENT_COMMAND: tuple[str, ...] = (
    AGENT_PYTHON,
    "-m",
    "autonomous_agent.agent_main",
    "--agent-dir",
    CONTAINER_AGENT_DIR,
)
#: The image the four role images are layered on (`autonomous_agent/images/base.Dockerfile`).
BASE_IMAGE: str = project_config.default("containers.base_image")
#: The label every container of a run carries, and the sweep selects by.
RUN_LABEL: str = project_config.default("containers.run_label")

#: The credential keys a container may carry, and the one that is optional (long-lived keys have none).
CREDENTIAL_KEYS: frozenset[str] = frozenset(
    {"AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"}
)
REQUIRED_CREDENTIAL_KEYS: frozenset[str] = frozenset({"AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"})
LOREKEEPER_PREFIX = "LOREKEEPER_"
#: `LOREKEEPER_*` keys that are the host's own and never enter a container: the store profile - a
#: name only the host's `~/.aws` resolves; the in-image server would open
#: `boto3.Session(profile_name=...)` and die with `ProfileNotFound` - and the interpreter path, which
#: `agent_env` sets to the image's own. The identity a profile names travels as the frozen
#: `LOREKEEPER_AWS_*` triple (`credentials.store_credentials`).
HOST_ONLY_LOREKEEPER_KEYS: frozenset[str] = frozenset(
    project_config.default("mcp_servers.lorekeeper.host_only_env")
)
#: The only prefix `agent_env`'s `extra` may carry: this repository's own settings.
EXTRA_PREFIX = "AA_"
#: The harness's invocation id travels to a role container as an `AA_*` key so a
#: launch span's `aa.invocation_id` and `session.id` match the AgentCore record of the same run; absent,
#: the run id stands in (one process is one run).
INVOCATION_ID_ENV = "AA_INVOCATION_ID"
#: The observability variables a container may receive from the operator's environment: the on/off
#: word, the OTLP endpoints and protocol, the service name and the resource attributes. Never `OTEL_EXPORTER_OTLP_HEADERS` - a header is where a bearer
#: token lives, and the allow-list is the point.
OBSERVABILITY_ENV_KEYS: frozenset[str] = frozenset(
    {
        "AGENT_OBSERVABILITY_ENABLED",
        "OTEL_EXPORTER_OTLP_ENDPOINT",
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
        "OTEL_EXPORTER_OTLP_LOGS_ENDPOINT",
        "OTEL_EXPORTER_OTLP_PROTOCOL",
        "OTEL_SERVICE_NAME",
        "OTEL_RESOURCE_ATTRIBUTES",
    }
)

_ABSOLUTE = re.compile(r"(^|[=:])(/[^\s:]*)")
_NAME_UNSAFE = re.compile(r"[^A-Za-z0-9_.-]+")


class Mounts(Protocol):
    """What `container_run_argv` and `foreign_host_paths` need of a mount set: the benchmark's
    `ArmMounts` and this module's `AgentMounts` both satisfy it."""

    def bind_args(self) -> list[str]: ...

    def host_paths(self) -> tuple[str, ...]: ...


@dataclass(frozen=True)
class AgentMounts:
    """The directories one agent container may see, and nothing else.

    `agent_dir` (`<run>/agents/<agent-id>/`) read-write at `/agent`, always; `shared` (the run's
    `shared/`) read-write at `/shared` for every kind - the authoring roles, the Developer's children
    and the researchers, whose only use of it is the `blast_radius_of` pages; `workspace` read-write at `/workspace` for the Developer,
    its children and the Executer only - so the Business Agent and the Solutions-Architect, which
    "may touch no path", have no path to touch by construction rather than by a hook's refusal.

    The images carry empty `/shared` and `/workspace` directories as mount points, so inside a
    container `Path(...).is_dir()` is true whether or not the kind was given the mount;
    `agent_main.container_mounts` tells them apart by `os.path.ismount`.
    """

    agent_dir: Path
    shared: Path | None = None
    workspace: Path | None = None
    #: `(host, container)` pairs of dependency caches, read-write, after the workspace: the Maven
    #: repository the Executer role and the preflight kind mount at `CONTAINER_M2`, and the npm
    #: cache at `CONTAINER_NPM` for the building kinds under `toolchain = "node"`.
    #: Empty for every other kind - a cache is a second host path a model-authored command can reach.
    caches: tuple[tuple[Path, str], ...] = ()

    def pairs(self) -> list[tuple[Path, str, bool]]:
        """`(host, container, read_only)` in the fixed order the argv uses."""
        out: list[tuple[Path, str, bool]] = [(self.agent_dir, CONTAINER_AGENT_DIR, False)]
        if self.shared is not None:
            out.append((self.shared, CONTAINER_SHARED, False))
        if self.workspace is not None:
            out.append((self.workspace, CONTAINER_WORKSPACE, False))
        out.extend((Path(host), target, False) for host, target in self.caches)
        return out

    def bind_args(self) -> list[str]:
        args: list[str] = []
        for host, target, read_only in self.pairs():
            args += ["-v", f"{host}:{target}" + (":ro" if read_only else "")]
        return args

    def host_paths(self) -> tuple[str, ...]:
        return tuple(str(host) for host, _, _ in self.pairs())


def _check_credentials(credentials: Mapping[str, str] | None) -> None:
    if credentials is None:
        return
    extra = set(credentials) - CREDENTIAL_KEYS
    if extra:
        raise ValueError(
            f"credentials may hold only {sorted(CREDENTIAL_KEYS)}; got {sorted(extra)}"
        )
    missing = REQUIRED_CREDENTIAL_KEYS - set(credentials)
    if missing:
        raise ValueError(f"credentials lack {sorted(missing)}")


def observability_env(environ: Mapping[str, str]) -> dict[str, str]:
    """The allow-listed observability variables (`OBSERVABILITY_ENV_KEYS`) set and non-empty in
    `environ` - what `agent_env(observability=...)` accepts, read from the harness's environment."""
    return {
        key: str(environ[key])
        for key in sorted(OBSERVABILITY_ENV_KEYS)
        if str(environ.get(key) or "").strip()
    }


def _check_observability(observability: Mapping[str, str] | None) -> None:
    if not observability:
        return
    foreign = sorted(set(observability) - OBSERVABILITY_ENV_KEYS)
    if foreign:
        raise ValueError(
            f"observability environment may hold only {sorted(OBSERVABILITY_ENV_KEYS)}; got {foreign}"
        )


def _check_lorekeeper(lorekeeper: Mapping[str, str] | None) -> None:
    if not lorekeeper:
        return
    foreign = [k for k in lorekeeper if not k.startswith(LOREKEEPER_PREFIX)]
    if foreign:
        raise ValueError(
            f"lorekeeper environment may hold only {LOREKEEPER_PREFIX}* keys; got {sorted(foreign)}"
        )
    host_only = sorted(k for k in lorekeeper if k in HOST_ONLY_LOREKEEPER_KEYS)
    if host_only:
        raise ValueError(
            f"lorekeeper environment may not carry {host_only}: a profile name resolves only against "
            "the host's ~/.aws (the store identity travels as the frozen LOREKEEPER_AWS_* triple), and "
            "the interpreter is the image's own"
        )


def agent_env(
    *,
    region: str,
    credentials: Mapping[str, str] | None = None,
    lorekeeper: Mapping[str, str] | None = None,
    extra: Mapping[str, str] | None = None,
    observability: Mapping[str, str] | None = None,
    java_home: str = CONTAINER_JAVA_HOME,
    path: str = CONTAINER_PATH,
) -> dict[str, str]:
    """The whole environment an agent container receives - built, never inherited.

    Exactly: `HOME`, `PATH`, `LANG`, `JAVA_HOME`, `AWS_REGION`, `LOREKEEPER_PYTHON` (the in-image
    server's interpreter), `UV_CACHE_DIR` (`TOOL_CACHE_ENV`: `uv`'s cache on the `exec` tmpfs
    `/tmp`, not the `noexec` `~/.cache`), the credential keys present in `credentials` (the two static ones required,
    the session token optional; `None` for a container that calls no AWS API itself), the
    `LOREKEEPER_*` variables the in-image server needs, `extra` - this repository's own `AA_*`
    keys only; `AA_TOOLCHAIN` and `AA_NPM_CACHE_DIR` are the two the dispatcher may add for a Node
    run, beside `AA_AGENT_KIND` and `AA_INVOCATION_ID` - and `observability`:
    the `OBSERVABILITY_ENV_KEYS` the operator set, so a
    role container exports to the same collector as the harness. Any other key in any mapping is a
    `ValueError`: the allow-list is the point, and a caller passing `os.environ` here would defeat it
    (`observability_env(os.environ)` is the filter). The models, the flags and the ledger stash
    travel in `/agent/input/`, not here.
    """
    _check_credentials(credentials)
    _check_lorekeeper(lorekeeper)
    _check_observability(observability)
    if extra:
        foreign = [k for k in extra if not k.startswith(EXTRA_PREFIX)]
        if foreign:
            raise ValueError(
                f"extra environment may hold only {EXTRA_PREFIX}* keys; got {sorted(foreign)}"
            )
    env: dict[str, str] = {
        "HOME": CONTAINER_HOME,
        "PATH": path,
        "LANG": CONTAINER_LANG,
        "JAVA_HOME": java_home,
        "AWS_REGION": region,
        "LOREKEEPER_PYTHON": CONTAINER_LOREKEEPER_PYTHON,
        **TOOL_CACHE_ENV,
    }
    if credentials is not None:
        env.update({k: credentials[k] for k in sorted(credentials)})
    if lorekeeper:
        env.update({k: lorekeeper[k] for k in sorted(lorekeeper)})
    if extra:
        env.update({k: extra[k] for k in sorted(extra)})
    if observability:
        env.update({k: observability[k] for k in sorted(observability)})
    return env


def agent_container_name(run_id: str, kind: str, ident: str, attempt: int) -> str:
    """`aa-<run>-<kind>-<id>-<attempt>`: a docker name (`[A-Za-z0-9_.-]`), unique per run because a
    kind's id and attempt are - a story and its attempt, a role and its job and attempt, a role node.
    """
    safe = lambda s: _NAME_UNSAFE.sub("-", s).strip("-") or "x"
    return f"aa-{safe(run_id)}-{safe(kind)}-{safe(ident)}-{int(attempt)}"


#: `docker run`'s environment flag. Followed by a bare name the runtime copies the value from its
#: client's own environment - the form every launch uses.
ENV_FLAG = "-e"

#: The variables that stay `NAME=value` in the argv: the ones the runtime's **client**
#: reads for itself. `-e NAME` copies the value from the client's own environment, so naming these
#: would start `docker` / `podman` under the *container's* `HOME` (its configuration, contexts and,
#: rootless, its image store live under the operator's) and search it on the container's `PATH`.
#: Both are fixed container-side paths from the project file - never a secret, never the host's
#: value - and `_check_client_own` refuses a credential or store key here by construction.
CLIENT_OWN_VARIABLES: frozenset[str] = frozenset({"HOME", "PATH"})


def _check_client_own() -> None:
    secret = [
        name
        for name in CLIENT_OWN_VARIABLES
        if name in CREDENTIAL_KEYS or name.startswith(LOREKEEPER_PREFIX) or "AWS" in name
    ]
    if secret:
        raise ValueError(f"a credential variable may not ride in the argv: {sorted(secret)}")


_check_client_own()


class LaunchEnvironmentMissing(RuntimeError):
    """An argv names container variables (`-e NAME`) and carries no value for them.

    Started as it is, the runtime would create the container **without** those variables - an arm
    with no credentials, found after the first model call. Refused instead, by name, before any
    process starts. The message holds names only.
    """

    def __init__(self, names: Sequence[str]) -> None:
        self.names = tuple(names)
        super().__init__(
            "the launch names "
            + ", ".join(self.names)
            + " and carries no value for them: the argument vector was copied into a plain list "
            "on its way to the runner (keep the `LaunchArgv`, or pass its `launch_env` on)"
        )


class LaunchArgv(list[str]):
    """A `docker run` argument vector and, beside it, the values of the variables it names.

    A command line of `-e NAME=value` would show the model-service and store session keys to any
    process listing on the host (`ps`, `pgrep -a`). The argv therefore holds `-e NAME` only (but
    for the two fixed paths of `CLIENT_OWN_VARIABLES`); `launch_env` is
    the whole container environment, and the launcher adds the named part of it to the runtime
    client's process environment (`process_environment`), from where `docker run -e NAME` copies
    each value.

    A list in every respect - equality, indexing, `" ".join(...)` - so everything that quotes or
    records a command quotes the names-only form. Slices, concatenations and copies keep the values
    (`store_probe_argv` inserts `-i` that way); `list(argv)` drops them, and `process_environment`
    then refuses the launch rather than start a container without its variables.
    """

    launch_env: dict[str, str]

    def __init__(self, argv: Sequence[str] = (), launch_env: Mapping[str, str] | None = None):
        super().__init__(argv)
        self.launch_env = dict(launch_env or {})

    def _like(self, tokens: Sequence[str], other: object = None) -> LaunchArgv:
        merged = dict(self.launch_env)
        merged.update(getattr(other, "launch_env", None) or {})
        return LaunchArgv(tokens, merged)

    def __getitem__(self, index):  # type: ignore[no-untyped-def,override]
        got = super().__getitem__(index)
        return self._like(got) if isinstance(index, slice) else got

    def __add__(self, other):  # type: ignore[no-untyped-def,override]
        return self._like(list(self) + list(other), other)

    def __radd__(self, other):  # type: ignore[no-untyped-def]
        return self._like(list(other) + list(self), other)

    def copy(self) -> LaunchArgv:
        return self._like(self)

    def __reduce__(self):  # type: ignore[no-untyped-def]
        # Pickled (a process pool, a cache) it is the names-only list: values never leave memory.
        return (list, (list(self),))


#: `docker run` options of this module's argv that take a value as the next token. Everything else
#: that starts with `-` is a flag; the first token that is neither is the image, and what follows
#: it is the container's command - where a `-e` is the command's own (`grep -e`, `mvn -e`).
RUN_VALUE_OPTIONS: frozenset[str] = frozenset(
    {
        "--name",
        "--label",
        "--tmpfs",
        "--user",
        "--cap-drop",
        "--security-opt",
        "--pids-limit",
        "--network",
        "--cpus",
        "--memory",
        "-v",
        "-w",
        ENV_FLAG,
    }
)
RUN_SUBCOMMAND = "run"


def run_options(argv: Sequence[str]) -> list[tuple[str, str]]:
    """`(option, value)` for each option of a `<runtime> run …` argv, up to the image; `[]` for any
    other command (`kill`, `exec`, `ps`). A flag's value is `""`."""
    tokens = list(argv)
    if len(tokens) < 2 or tokens[1] != RUN_SUBCOMMAND:
        return []
    options: list[tuple[str, str]] = []
    index = 2
    while index < len(tokens) and tokens[index].startswith("-"):
        option = tokens[index]
        if option in RUN_VALUE_OPTIONS and index + 1 < len(tokens):
            options.append((option, tokens[index + 1]))
            index += 2
        else:
            options.append((option, ""))
            index += 1
    return options


def named_variables(argv: Sequence[str]) -> list[str]:
    """The variables a `docker run` argv names with a bare `-e NAME` (no `=`), in order. Only the
    runtime's own options are read: a `-e` after the image belongs to the container's command."""
    names: list[str] = []
    for option, value in run_options(argv):
        if option == ENV_FLAG and value and "=" not in value and value not in names:
            names.append(value)
    return names


def launch_env_of(argv: Sequence[str]) -> dict[str, str]:
    """The values that travel beside `argv` (`LaunchArgv.launch_env`); empty for a plain list."""
    return dict(getattr(argv, "launch_env", None) or {})


def process_environment(argv: Sequence[str], environ: Mapping[str, str]) -> dict[str, str] | None:
    """The environment to start the runtime's client with: `environ` (the launcher's own)
    plus exactly the values of the variables `argv` names - or `None` (inherit) when it names none.

    `docker run -e NAME` copies `NAME` from the client's environment, so a named variable must be in
    it with the *launch's* value, which wins over a host variable of the same name. A named variable
    with no value beside the argv raises `LaunchEnvironmentMissing`: the host's own value is never
    taken in its place (the allow-list builds the container's environment, it does not inherit it),
    and a container silently missing a credential is the costlier failure.
    """
    names = named_variables(argv)
    if not names:
        return None
    values = launch_env_of(argv)
    missing = [name for name in names if name not in values]
    if missing:
        raise LaunchEnvironmentMissing(missing)
    process = dict(environ)
    process.update({name: values[name] for name in names})
    return process


def container_run_argv(
    *,
    runtime: str,
    image: str,
    name: str,
    run_id: str,
    mounts: Mounts,
    env: Mapping[str, str],
    command: Sequence[str] | None = None,
    keep_alive: bool = False,
    pids_limit: int = PIDS_LIMIT,
    user: str = CONTAINER_USER,
    network: str | None = None,
    workdir: str = CONTAINER_WORKSPACE,
) -> list[str]:
    """`docker run` for one container: throwaway, read-only, unprivileged, exactly the declared mounts.
    `workdir` is the `-w` value: the workspace by default; a multirepo agent arm runs
    in `/workspace/<start repository>` with the trial root mounted at the workspace.

    `keep_alive` is a detached `sleep infinity` container `exec`'d into (the benchmark's arm-X run
    container); otherwise `command` is the container's own process. One of the two, never both, never
    neither.

    The result is a `LaunchArgv` - a list with `-e NAME` in place of `-e NAME=value` and the
    values beside it (`launch_env`). Whoever runs it starts the runtime with
    `process_environment(argv, os.environ)`; `autonomous_agent.harness.arm_container.run_launch` and the real
    runners do.
    """
    if keep_alive and command:
        raise ValueError("a keep-alive container takes no command")
    if not keep_alive and not command:
        raise ValueError("a one-shot container needs a command")
    argv: list[str] = [runtime, "run", "--rm"]
    if keep_alive:
        argv.append("--detach")
    argv += ["--name", name, "--label", f"{RUN_LABEL}={run_id}"]
    if READ_ONLY_ROOT:
        argv.append("--read-only")
    for target, options in TMPFS_OPTIONS.items():
        argv += ["--tmpfs", f"{target}:{options}"]
    argv += ["--user", user]
    for capability in CAP_DROP:
        argv += ["--cap-drop", capability]
    for option in SECURITY_OPT:
        argv += ["--security-opt", option]
    argv += ["--pids-limit", str(pids_limit)]
    if network:
        argv += ["--network", network]
    argv += mounts.bind_args()
    argv += ["-w", workdir]
    # The variable is **named**; its value travels in the launcher's process
    # environment (`process_environment`), never in the argument vector a process listing shows.
    # Two variables keep `NAME=value` (`CLIENT_OWN_VARIABLES`): the runtime's client reads them itself.
    for key in sorted(env):
        argv += [ENV_FLAG, f"{key}={env[key]}" if key in CLIENT_OWN_VARIABLES else key]
    argv.append(image)
    argv += list(KEEP_ALIVE_COMMAND if keep_alive else command or ())
    return LaunchArgv(argv, env)


def agent_run_argv(
    *,
    runtime: str,
    image: str,
    name: str,
    run_id: str,
    mounts: AgentMounts,
    env: Mapping[str, str],
) -> list[str]:
    """The dispatcher's `docker run` for one agent: `container_run_argv` with `AGENT_COMMAND`."""
    return container_run_argv(
        runtime=runtime,
        image=image,
        name=name,
        run_id=run_id,
        mounts=mounts,
        env=env,
        command=AGENT_COMMAND,
    )


def kill_argv(runtime: str, name: str) -> list[str]:
    """Ends the container and with it every process inside - the whole tree, orphans included."""
    return [runtime, "kill", name]


def exec_argv(
    runtime: str, name: str, command: str, timeout_s: int, *, workdir: str = CONTAINER_WORKSPACE
) -> list[str]:
    """One shell command inside a running container, bounded by an **in-container** `timeout`.

    `subprocess.run(timeout=)` on the host kills only the `docker exec` client; the command would
    live on inside. `timeout -k 5 N sh -c '<command>'` runs where the process is and kills its group
    five seconds after the deadline, so no orphan outlives it.
    """
    if timeout_s <= 0:
        raise ValueError("timeout_s must be positive")
    inner = f"timeout -k 5 {int(timeout_s)} sh -c {shlex.quote(command)}"
    return [runtime, "exec", "-w", workdir, name, "sh", "-c", inner]


def list_labelled_argv(runtime: str, run_id: str) -> list[str]:
    """Every container id (running or not) carrying this run's label - the sweep's selection,
    by label only, so a sibling run's containers are never touched."""
    return [runtime, "ps", "-aq", "--filter", f"label={RUN_LABEL}={run_id}"]


def remove_argv(runtime: str, container_ids: Sequence[str]) -> list[str]:
    """`rm -f` the given containers; refuses an empty list rather than issuing a no-op command."""
    if not container_ids:
        raise ValueError("nothing to remove")
    return [runtime, "rm", "-f", *container_ids]


def image_inspect_argv(runtime: str, image: str) -> list[str]:
    return [runtime, "image", "inspect", image]


class ImagesMissing(ValueError):
    """A needed role image is not on this box - refused before any spend, exit code 2 through
    `cli.main`'s `ValueError` row, naming every missing image and the two remedies."""

    def __init__(self, missing: Sequence[str]) -> None:
        self.missing = tuple(missing)
        names = ", ".join(self.missing)
        super().__init__(
            f"role image(s) not found: {names} - build them with autonomous_agent/images/build.sh, "
            "or point AA_ROLE_IMAGE_<ROLE> at an image that exists, or set AA_CONTAINED_ROLES=false"
        )


def missing_images(
    runtime: str, images: Sequence[str], runner: Callable[[list[str]], int]
) -> list[str]:
    """The images of `images` that `image inspect` cannot find, each asked once, in first-seen order.

    `runner(argv) -> returncode` is the seam: the CLI passes a subprocess, a test passes a table. A
    non-zero return is "missing" - `image inspect` exits 1 for an unknown image and prints its reason
    to stderr, which the caller does not need to parse.
    """
    seen: list[str] = []
    for image in images:
        if image not in seen:
            seen.append(image)
    return [image for image in seen if runner(image_inspect_argv(runtime, image)) != 0]


#: Absolute prefixes that are the container's own filesystem when they appear in a command or an
#: environment value. `/tmp` is deliberately absent: a host `/tmp/...` path in a command is a leak.
_CONTAINER_PREFIXES: tuple[str, ...] = (
    CONTAINER_WORKSPACE,
    CONTAINER_AGENT_DIR,
    CONTAINER_SHARED,
    CONTAINER_HOME,
    CONTAINER_ETC,
    "/opt/",
    "/usr/",
)


def _container_side(path: str) -> bool:
    # `CONTAINER_UV_CACHE_DIR` is this module's own container path; every other `/tmp/...`
    # stays a leak, as the comment on `_CONTAINER_PREFIXES` says.
    if path == CONTAINER_UV_CACHE_DIR or path.startswith(CONTAINER_UV_CACHE_DIR + "/"):
        return True
    return path in ("/bin", CONTAINER_TMP) or any(
        path == prefix.rstrip("/") or path.startswith(prefix.rstrip("/") + "/")
        for prefix in _CONTAINER_PREFIXES
    )


def foreign_host_paths(argv: Sequence[str], mounts: Mounts) -> list[str]:
    """Every absolute host path in `argv` that is not one of the declared mount sources.

    The audit a test runs over a built argv, position-aware: a `-v` value is `host:target[:ro]` and
    its host must be a declared mount; a `--tmpfs` value is a container path; an `-e` value and every
    other token may name container-side paths only. Anything else absolute is a leak.
    """
    allowed = set(mounts.host_paths())
    found: list[str] = []
    previous = ""
    for token in argv:
        if previous == "-v":
            host = token.split(":", 1)[0]
            if host not in allowed:
                found.append(host)
        elif previous == "--tmpfs":
            pass
        elif previous == ENV_FLAG and "=" not in token:
            pass  # a bare name; its value is read from the launch environment below
        elif not token.startswith("-"):
            value = token.split("=", 1)[1] if previous == ENV_FLAG and "=" in token else token
            for _, candidate in _ABSOLUTE.findall(value):
                if not _container_side(candidate):
                    found.append(candidate)
        previous = token
    # The values do not ride in the argv; the audit reads them where they travel, in the order
    # the builder names them.
    values = launch_env_of(argv)
    for name in named_variables(argv):
        for _, candidate in _ABSOLUTE.findall(values.get(name, "")):
            if not _container_side(candidate):
                found.append(candidate)
    return found
