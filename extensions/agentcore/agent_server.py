"""The role runtimes' server: what `aa_business`, `aa_architect` and `aa_developer` run under
`opentelemetry-instrument`.

One session is one launch. `{"action": "run", ...}` validates every path the dispatcher hands it
under `/mnt/aa/runs/` (`efs.under`), refuses a second launch, applies the settings precedence where the
type's configuration is visible - image (`input/settings.json` as the dispatcher wrote it) ->
`/mnt/aa-config/<type>/settings.json` -> `input/overrides.json` -
rewriting `input/settings.json` and writing `input/settings_sources.json`, wires AgentCore Memory
when `AA_AGENTCORE_MEMORY_ID` is set (the recall tool and the recorders through
`memory.roles_builder_with_memory`, the bounder's sink through `context_hook.set_memory_sink`, a
cross-invocation scope recorded as a deviation), then starts `agent_main.run_agent` on a worker thread
under the app's async task and inside a launch span, answering `{"accepted": true, ...}` at
once. `launch.json` beside `output.json` carries the launch id and the start, then the exit code and
the end; `{"action": "status"}` reads it back; `/ping` is `HealthyBusy` for the whole launch.
`output.json`, `usage.json`, `trace.jsonl` and `stderr.txt` land in the agent directory exactly as
under docker, so `read_agent_output` and the trace tail read them the same way. For a building kind the
process's soft open-files limit is raised to the hard one right after the workspace link and before
`run_agent`, so every `sh -c` the sandbox spawns inherits it, and recorded as `container`/`limits`.
The raise itself is `nofile.raise_nofile_limit`,
shared with the arm server and re-exported here as `raise_nofile_limit`.
A building launch whose
payload carries `origin` works on a tree materialised on the local disk (`local_tree`, under the work
root `work_root_chooser` picks; none → refusal `disk`), `/workspace` re-pointed at that tree, and after
`run_agent` publishes `story.patch` to the agent directory (the test preflight: `discarded`) and
removes the tree - `efs/materialised` and `efs/published` on the trace, `materialised`/`published` in
`launch.json`. Without `origin` the launch works in the payload's workspace.

Threads, not asyncio, for the worker: `run_agent` calls `asyncio.run` itself. Every fake the suite
drives enters through keyword arguments (`run_agent`, `root`, `config_root`, `env`,
`memory_client_factory`, `clock`); the module never touches AWS on its own.
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from autonomous_agent import agent_main, context_hook, project_config
from autonomous_agent.activity import log_audit_event
from autonomous_agent.agent_protocol import (
    INPUT_DIR,
    KIND_PREFLIGHT,
    OPERATOR_FILE,
    SETTINGS_FILE,
    SPEC_FILE,
    settings_from_json,
    settings_to_json,
)
from autonomous_agent.config import role_family
from autonomous_agent.containers import CONTAINER_WORKSPACE
from autonomous_agent.roles.factory import build_roles
from extensions.agentcore import efs, local_tree, memory, observability
from extensions.agentcore import overrides as overrides_module
from extensions.agentcore.constants import (
    EFS_NODE,
    LAUNCH_FILE,
    MEMORY_ID_ENV,
    OVERRIDES_FILE,
    PHASE_MATERIALISED,
    PHASE_PUBLISHED,
    REASON_DISK,
    REGION_ENV,
    RUNTIME_FOR_ROLE,
    SETTINGS_SOURCES_FILE,
    STORY_PATCH,
)
from extensions.agentcore.constants import tunable as constants_tunable
from extensions.agentcore.nofile import raise_nofile_limit
from extensions.agentcore.runtime_app import (
    PING_HEALTHY,
    PING_HEALTHY_BUSY,
    AppLike,
    build_app,
    ping_result,
)

#: The two actions a role session answers; anything else is `{"error": "unknown action"}`.
ACTION_RUN = "run"
ACTION_STATUS = "status"
#: `status`'s `state`.
STATE_RUNNING = "running"
STATE_FINISHED = "finished"
STATE_NONE = "none"
#: Why a `run` was not accepted.
REASON_BUSY = "busy"
REASON_FINISHED = "finished"
REASON_PATH = "path"
REASON_SETTINGS = "settings"
REASON_PAYLOAD = "payload"
#: The span and the async task a launch opens.
SPAN_NAME = "aa.launch"
TASK_NAME = "aa.run_agent"
#: The trace event a cross-invocation memory scope writes before `run_agent`.
DEVIATION_PHASE = "deviation"
#: The trace event `link_workspace` writes before `run_agent`:
#: `{"node": "container", "phase": "workspace_linked", "how": …}`.
WORKSPACE_NODE = "container"
WORKSPACE_PHASE = "workspace_linked"
#: `how` the session's `/workspace` came to be the launch's workspace: it already was (a bind mount or
#: a correct link), or the image's link target was re-pointed - or nothing was done because the launch
#: is not a Developer-family one and never builds there.
HOW_MOUNTED = "mounted"
HOW_LINKED = "linked"
HOW_NOT_NEEDED = "not_needed"
#: The trace event `raise_nofile_limit`'s record is written under for a building launch:
#: `{"node": "container", "phase":
#: "limits", "role": …, "before": …, "after": …, "hard": …}` - plus `error` when `setrlimit` refused.
#: The raise itself is `nofile.raise_nofile_limit`, one implementation for
#: both servers, imported above so `agent_server.raise_nofile_limit` resolves.
LIMITS_NODE = WORKSPACE_NODE
LIMITS_PHASE = "limits"
#: The
#: hard open-files limit at or below which the in-process Maven compiler runs out of descriptors on a
#: multi-module reactor (`Too many open files` under 1024/1024), so `write_maven_config` forks it;
#: docker's 65,536 never reaches this. `.mvn/maven.config` is session environment
#: (`local_tree.SESSION_FILES`), never part of the published patch.
FORK_COMPILER_FD_LIMIT: int = constants_tunable("fork_compiler_fd_limit")
#: The line `write_maven_config` writes.
FORK_COMPILER_LINE = "-Dmaven.compiler.fork=true"

#: Why the test preflight publishes no patch:
#: its one artifact is `baseline_tests.md`, written to the agent directory by the role.
#: Before the tree is removed `run_agent` has parsed its test report files and
#: left the cases in the agent directory (`baseline_cases.json`, `test_preflight.publish_cases`), so
#: the orchestrating side's baseline is the files' and not the agent's transcription.
PREFLIGHT_DISCARD_REASON = "test preflight publishes baseline_tests.md only"

RunAgent = Callable[..., Any]
Clock = Callable[[], float]
MemoryClientFactory = Callable[[str | None], memory.MemoryClientLike]
#: `local_tree.choose_work_root`'s shape: the environment in, a `WorkRoot` or `None` out.
WorkRootChooser = Callable[[Mapping[str, str]], local_tree.WorkRoot | None]


@dataclass
class LaunchState:
    """The one launch of this session, from acceptance to its end."""

    launch_id: str
    agent_dir: Path
    started_at: float
    finished_at: float | None = None
    exit_code: int | None = None
    thread: threading.Thread | None = None
    invocation_id: str = ""
    task_id: int | None = None
    #: What the worker caught if `run_agent` itself raised (it is built never to).
    failure: str = ""
    #: The memory scope's record (`None` without a memory id), `deviation` inside when widened.
    memory: dict[str, Any] | None = None
    #: The three layers the settings merge read (`None` where a layer was absent).
    settings_layers: dict[str, str | None] = field(default_factory=dict)
    #: The local tree's record: `None` without an `origin`; the `efs/materialised`
    #: event's fields at the start, the `efs/published` event's fields at the end.
    materialised: dict[str, Any] | None = None
    published: dict[str, Any] | None = None

    @property
    def running(self) -> bool:
        return self.finished_at is None

    def to_json(self) -> dict[str, Any]:
        """`launch.json`: the start at once; `exit_code` and `finished_at` appear only at the end, so a
        reader may test either the keys' presence or their value."""
        document: dict[str, Any] = {
            "launch_id": self.launch_id,
            "invocation_id": self.invocation_id,
            "agent_dir": str(self.agent_dir),
            "started_at": self.started_at,
            "memory": self.memory,
            "settings_layers": dict(self.settings_layers),
            "materialised": self.materialised,
            "published": self.published,
        }
        if self.finished_at is not None:
            document["exit_code"] = self.exit_code
            document["finished_at"] = self.finished_at
            document["failure"] = self.failure
        return document


@dataclass
class ServerState:
    """What one server process holds: its app, its one launch, the trace bridge it installed."""

    app: AppLike
    launch: LaunchState | None = None
    bridge: observability.TraceLogBridge | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


# -- the answers --------------------------------------------------------------------------------------


def ping_status(state: ServerState) -> str:
    """`HealthyBusy` while the launch runs, `Healthy` before it and after it."""
    launch = state.launch
    return PING_HEALTHY_BUSY if launch is not None and launch.running else PING_HEALTHY


def status_of(state: ServerState) -> dict[str, Any]:
    """`{"state": running|finished|none, "exit_code", "launch"}`."""
    with state.lock:
        launch = state.launch
        if launch is None:
            return {"state": STATE_NONE, "exit_code": None, "launch": None}
        if launch.running:
            return {"state": STATE_RUNNING, "exit_code": None, "launch": launch.launch_id}
        return {"state": STATE_FINISHED, "exit_code": launch.exit_code, "launch": launch.launch_id}


def _refusal(reason: str, **fields: Any) -> dict[str, Any]:
    return {"accepted": False, "reason": reason, **fields}


def handle_invocation(
    payload: Any,
    context: Any,
    *,
    state: ServerState,
    run_agent: RunAgent = agent_main.run_agent,
    root: str | Path = efs.EFS_ROOT,
    config_root: str | Path = efs.CONFIG_ROOT,
    env: Mapping[str, str] | None = None,
    memory_client_factory: MemoryClientFactory = memory.Boto3MemoryClient,
    clock: Clock = time.time,
    container_workspace: str | Path = CONTAINER_WORKSPACE,
    work_root_chooser: WorkRootChooser = local_tree.choose_work_root,
) -> dict[str, Any]:
    """The `POST /invocations` handler: `run`, `status`, or `{"error": "unknown action"}`.

    `context` is the SDK's request context (unused: the session id the platform assigns is the
    launch id the dispatcher already sent, and nothing else in it is needed). `env` defaults to the
    process environment; `root`/`config_root` are the two mounts; `clock` stamps `started_at` and
    `finished_at`; `container_workspace` is the session's `/workspace`, the link `link_workspace`
    re-points at the payload's workspace - or at the local tree materialised from the
    payload's `origin`, under the work root `work_root_chooser` picks from the environment.
    """
    action = payload.get("action") if isinstance(payload, Mapping) else None
    if action == ACTION_STATUS:
        return status_of(state)
    if action == ACTION_RUN:
        return _start(
            payload,
            state=state,
            run_agent=run_agent,
            root=root,
            config_root=config_root,
            environ=dict(os.environ if env is None else env),
            memory_client_factory=memory_client_factory,
            clock=clock,
            container_workspace=container_workspace,
            work_root_chooser=work_root_chooser,
        )
    return {"error": "unknown action"}


# -- the launch ---------------------------------------------------------------------------------------


def _path_under(
    root: str | Path, payload: Mapping[str, Any], key: str, *, required: bool
) -> Path | None:
    value = payload.get(key)
    if value is None or value == "":
        if required:
            raise ValueError(f"the payload names no {key}")
        return None
    if not isinstance(value, str):
        raise ValueError(  # noqa: TRY004 - a malformed payload, not a wrong argument type
            f"{key} must be a path string, got {type(value).__name__}"
        )
    return efs.under(root, value)


class WorkspaceLinkError(ValueError):
    """The session's `/workspace` cannot be made the launch's workspace: refused before the launch
    exists (`REASON_PATH`), never run in an empty directory."""


def _same_directory(a: Path, b: Path) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def _current_directory() -> str | None:
    """The process's working directory, or `None` when it no longer exists (a previous launch of a
    reused instance removed it)."""
    try:
        return os.getcwd()
    except OSError:
        return None


def _enter(directory: Path, *, workspace: Path) -> str:
    """`os.chdir` into `directory` (the session's `/workspace`, through its fresh link) and return
    the physical path - the process's working directory is the launch's workspace from here on, as it
    is under docker where the bind mount is the cwd."""
    try:
        os.chdir(directory)
        return os.getcwd()
    except OSError as exc:
        raise WorkspaceLinkError(
            f"cannot enter {directory} after making it the workspace {workspace}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc


def _restore(directory: str | None) -> None:
    """Back to where the process was before a refused re-point, when that directory still exists."""
    if directory is None:
        return
    try:
        os.chdir(directory)
    except OSError:
        pass


def workspace_not_needed(
    container_workspace: str | Path, workspace: Path | None
) -> dict[str, Any] | None:
    """The record for a launch that never builds in `/workspace`: nothing is touched,
    nothing is refused; `None` when no workspace was requested (no event, as for every kind)."""
    if workspace is None:
        return None
    return {
        "how": HOW_NOT_NEEDED,
        "container_workspace": str(Path(container_workspace)),
        "link_target": None,
        "workspace": str(Path(workspace)),
    }


def link_workspace(
    container_workspace: str | Path, workspace: Path | None
) -> dict[str, Any] | None:
    """Make the session's `/workspace` (`container_workspace`) *be* the launch's `workspace`.

    The prompts, the guardrail anchor and the build lock of every Developer-family agent name
    `/workspace`; under docker it is the bind mount of the worktree, in a session it is the image's
    directory - empty, and in the root-owned `/` where uid 1000 can replace nothing. The developer
    image therefore ships `/workspace` as a link to a directory the agent user owns
    (`constants.WORKSPACE_LINK_TARGET`) and this function re-points that target.

    Returns the record for the trace event, or `None` when no workspace was requested (nothing is
    touched): `how` is `mounted` when `/workspace` already is the workspace by inode (a bind mount or a
    correct link - `os.path.samefile`, which `Path.resolve` could not decide for a bind mount), `linked`
    when the link's target was re-pointed - an empty directory is removed and replaced by a link, an
    existing or dangling link is replaced atomically through a temporary name. Anything else raises
    `WorkspaceLinkError` naming what `/workspace` is and what was asked: a real directory that is not
    the workspace, a missing `/workspace`, a target holding files (never deleted), a target the
    process may not replace (a read-only root, a foreign owner), or a re-point that did not take.

    The process's working directory: the image's `WORKDIR /workspace` resolves to the
    very directory this function removes or whose link it replaces, and a process whose cwd was
    removed fails every later `os.getcwd()`, `Path.cwd()`, relative `resolve()` and inherited-cwd
    `subprocess` with `FileNotFoundError: [Errno 2] No such file or directory` - without a filename.
    So the process leaves that directory before the re-point (its parent, `/` in the image; a cwd
    that is already gone is tolerated), enters `/workspace` through the fresh link afterwards - also
    on `how: mounted` - and the record carries `cwd` (`os.getcwd()`, the physical path); a refusal
    puts the process back where it was when that directory still exists.
    """
    if workspace is None:
        return None
    link = Path(container_workspace)
    target_workspace = Path(workspace)
    if not target_workspace.is_dir():
        raise WorkspaceLinkError(f"the workspace {target_workspace} is not a directory")
    if _same_directory(link, target_workspace):
        return {
            "how": HOW_MOUNTED,
            "container_workspace": str(link),
            "link_target": None,
            "workspace": str(target_workspace),
            "cwd": _enter(link, workspace=target_workspace),
        }
    if not link.is_symlink():
        what = "a real directory" if link.is_dir() else ("a file" if link.exists() else "absent")
        raise WorkspaceLinkError(
            f"{link} is {what}, not the workspace {target_workspace} and not a link this session may "
            f"re-point: the image must ship {link} as a link to a directory uid 1000 owns (AA-342)"
        )
    raw = Path(os.readlink(link))
    link_target = raw if raw.is_absolute() else link.parent / raw
    previous = _current_directory()
    try:
        os.chdir(link.parent)  # out of the directory the re-point removes or replaces
    except OSError as exc:
        raise WorkspaceLinkError(
            f"cannot leave the working directory for {link.parent} before re-pointing {link}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    try:
        if link_target.is_symlink():
            temporary = link_target.with_name(f"{link_target.name}.{os.getpid()}.tmp")
            os.symlink(target_workspace, temporary)
            os.replace(temporary, link_target)
        elif link_target.is_dir():
            if any(link_target.iterdir()):
                raise WorkspaceLinkError(
                    f"{link} -> {link_target} holds files, which this session will not delete; "
                    f"the workspace {target_workspace} was asked for"
                )
            os.rmdir(link_target)
            os.symlink(target_workspace, link_target)
        elif link_target.exists():
            raise WorkspaceLinkError(
                f"{link} -> {link_target} is a file, not a directory or a link; the workspace "
                f"{target_workspace} was asked for"
            )
        else:
            os.symlink(target_workspace, link_target)
    except OSError as exc:
        _restore(previous)
        raise WorkspaceLinkError(
            f"cannot point {link} -> {link_target} at the workspace {target_workspace}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    except WorkspaceLinkError:
        _restore(previous)
        raise
    if not _same_directory(link, target_workspace):
        _restore(previous)
        raise WorkspaceLinkError(
            f"{link} is still not the workspace {target_workspace} after re-pointing {link_target}"
        )
    return {
        "how": HOW_LINKED,
        "container_workspace": str(link),
        "link_target": str(link_target),
        "workspace": str(target_workspace),
        "cwd": _enter(link, workspace=target_workspace),
    }


def _spec_of(agent_dir: Path) -> dict[str, Any]:
    """`input/agent.json` as written by the dispatcher, or `{}` when absent or unreadable - the
    payload's identity fields win over it either way."""
    path = agent_dir / INPUT_DIR / SPEC_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return {}
    return dict(data) if isinstance(data, Mapping) else {}


def _run_id_of(agent_dir: Path, root: str | Path) -> str:
    """`<run>` of `<root>/runs/<run>/agents/<id>` (the resolved paths; `efs.under` ran first)."""
    runs_root = (Path(root) / efs.RUNS_DIR).resolve()
    return agent_dir.relative_to(runs_root).parts[0]


def _optional(payload: Mapping[str, Any], spec: Mapping[str, Any], key: str) -> Any:
    value = payload.get(key)
    return value if value is not None else spec.get(key)


def merge_input_settings(
    agent_dir: Path, *, role: str, config_root: str | Path
) -> tuple[overrides_module.Overrides, dict[str, str | None]]:
    """Apply the settings precedence to `input/settings.json` and return the parsed overrides and the layers.

    The base is the file as the dispatcher wrote it (the image's settings, `container_settings`
    applied); the config layer is `<config_root>/<type>/settings.json` for the role's runtime type
    when the file exists; the overrides are `input/overrides.json` when present. The merged settings
    replace the file and `input/settings_sources.json` records `key -> image|config|overrides`. A
    `harness` section in the overrides is the orchestrator's and is not checked here (its parser is
    the harness's, which a role image does not carry). Without an `input/settings.json` nothing is
    merged: `run_agent` reports the missing input as its own failure. Raises `ValueError` on a
    document any layer refuses - the launch is then not accepted.
    """
    input_dir = agent_dir / INPUT_DIR
    overrides_path = input_dir / OVERRIDES_FILE
    settings_path = input_dir / SETTINGS_FILE
    document: Any = None
    if overrides_path.is_file():
        document = json.loads(overrides_path.read_text(encoding="utf-8"))
        if isinstance(document, Mapping):
            document = {k: v for k, v in document.items() if k != overrides_module.SECTION_HARNESS}
    parsed = overrides_module.parse_overrides(document)
    layers: dict[str, str | None] = {
        "image": str(settings_path) if settings_path.is_file() else None,
        "config": None,
        "overrides": str(overrides_path) if document is not None else None,
    }
    if not settings_path.is_file():
        return parsed, layers
    base = settings_from_json(json.loads(settings_path.read_text(encoding="utf-8")))
    runtime = RUNTIME_FOR_ROLE.get(role_family(role))
    config: Any = None
    if runtime is not None:
        config_path = Path(config_root) / runtime / SETTINGS_FILE
        if config_path.is_file():
            config = json.loads(config_path.read_text(encoding="utf-8"))
            layers["config"] = str(config_path)
    merged = overrides_module.merge_settings(base, config, parsed)
    settings_path.write_text(
        json.dumps(settings_to_json(merged.settings), indent=2), encoding="utf-8"
    )
    (input_dir / SETTINGS_SOURCES_FILE).write_text(
        json.dumps(merged.sources, indent=2, sort_keys=True), encoding="utf-8"
    )
    return parsed, layers


# -- the operator's overlay ---------------------------------------------------------------------------


def operator_overlay_path(agent_dir: Path) -> Path | None:
    """`input/operator.json` when the dispatcher wrote one (the operator's overlay for `agentcore`,
    `project_config.forwardable`), else `None`: a launch without it runs on the image's project file.
    """
    path = agent_dir / INPUT_DIR / OPERATOR_FILE
    return path if path.is_file() else None


@contextlib.contextmanager
def operator_overlay_held(path: Path | None) -> Iterator[None]:
    """`AA_CONFIG` on the launch's overlay in this process's environment for the length of the role's
    run, and the allowed operations re-read under it; both put back afterwards. The role runs in this
    process, not in a child, so the tables an import bound from the image's project file are bound
    again here (`guardrails.hooks.configure`); what is read per call - `Settings`, the agents' tables,
    the harness values - follows the variable by itself. `None` does nothing."""
    if path is None:
        yield
        return
    from autonomous_agent.guardrails import hooks

    before = os.environ.get(project_config.CONFIG_PATH_ENV)
    os.environ[project_config.CONFIG_PATH_ENV] = str(path)
    try:
        hooks.configure()
        yield
    finally:
        if before is None:
            os.environ.pop(project_config.CONFIG_PATH_ENV, None)
        else:
            os.environ[project_config.CONFIG_PATH_ENV] = before
        hooks.configure()


# -- the local tree -----------------------------------------------------------------------------------


def _origin_of(payload: Mapping[str, Any]) -> local_tree.TreeOrigin | None:
    """The payload's `origin`, or `None` when absent; `ValueError` names `origin` on a bad shape."""
    value = payload.get("origin")
    if value is None:
        return None
    try:
        return local_tree.TreeOrigin.from_json(value)
    except ValueError as exc:
        raise ValueError(f"origin: {exc}") from exc


@dataclass
class LocalTree:
    """What a building launch with an `origin` works on: the tree under `<work root>/<run>/<agent>`,
    the materialisation report (its `base` is what the published patch is measured against) and the
    work root's record."""

    path: Path
    report: local_tree.MaterialiseReport
    work_root: local_tree.WorkRoot
    #: The origin's members when the tree is a multirepo root - `path` is
    #: then the root (the start clone at `<root>/<start>`, `scratch/` beside it) and the published
    #: patch is `multi_patch`; empty for a single tree.
    members: tuple[local_tree.Member, ...] = ()
    #: `write_maven_config`'s sentence when the compiler was forked for
    #: this tree, else `None` - recorded on the event either way.
    maven_config: str | None = None

    def maven_tree(self) -> Path:
        """The tree a root `pom.xml` is looked for in: the start member's clone under a members
        origin, else the tree itself."""
        start = local_tree.start_of(self.members)
        return self.path / start.dest if start is not None else self.path

    def record(self, *, origin: local_tree.TreeOrigin) -> dict[str, Any]:
        """`launch.json`'s `materialised` record (with `bytes` and `maven_config`
        - `bytes` is `tree_bytes` of the tree as the session gets it, `.git` skipped): the
        full report, `members` and `bases` as lists/maps."""
        return {
            "origin": {"source": origin.source, "pin": origin.pin},
            **self.report.as_dict(),
            "work_root": self.work_root.as_dict(),
            "bytes": local_tree.tree_bytes(self.path),
            "maven_config": self.maven_config,
        }

    def event(
        self,
        *,
        label: str,
        origin: local_tree.TreeOrigin,
        record: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """The `efs/materialised` event: `record`'s fields (computed when not given), compact.
        `members` and `bases` are counts and `cloned` names the members this
        session cloned - the full corpus lists (10-12 KB per event for a hundred members)
        stay in `launch.json` only."""
        fields = dict(record if record is not None else self.record(origin=origin))
        members = self.report.members
        fields["members"] = len(members)
        fields["bases"] = len(self.report.bases)
        fields["cloned"] = [str(m.get("repo")) for m in members if m.get("cloned")]
        return {"node": EFS_NODE, "phase": PHASE_MATERIALISED, "role": label, **fields}


def write_maven_config(tree: Path, hard_limit: int) -> str | None:
    """When `hard_limit <= FORK_COMPILER_FD_LIMIT` and `tree/pom.xml` is a file, make sure
    `tree/.mvn/maven.config` holds `-Dmaven.compiler.fork=true` (the file created, the line appended
    when the repository ships its own config without it, left alone when present) and answer the
    sentence the `efs/materialised` event records; `None` otherwise (nothing written). Maven reads
    `.mvn/maven.config` from the project root on every invocation, so the model's command text needs
    no rewrite; the file is in `SESSION_FILES`, so no patch carries it."""
    if hard_limit > FORK_COMPILER_FD_LIMIT or not (tree / "pom.xml").is_file():
        return None
    config = tree / local_tree.MAVEN_CONFIG_FILE
    config.parent.mkdir(parents=True, exist_ok=True)
    existing = config.read_text(encoding="utf-8") if config.is_file() else ""
    if FORK_COMPILER_LINE not in existing.split():
        if existing and not existing.endswith("\n"):
            existing += "\n"
        config.write_text(existing + FORK_COMPILER_LINE + "\n", encoding="utf-8")
    return f"forked compiler, fd limit {hard_limit}"


def materialise_tree(
    origin: local_tree.TreeOrigin,
    *,
    environ: Mapping[str, str],
    run_id: str,
    agent_dir: Path,
    work_root_chooser: WorkRootChooser,
) -> LocalTree | dict[str, Any]:
    """Choose the work root and materialise `origin` at `<work root>/<run_id>/<agent_dir.name>/`;
    the `LocalTree`, or the refusal: `REASON_DISK` when no candidate fits (the detail names them),
    `REASON_PATH` when the clone fails (the half-built tree removed, nothing launched)."""
    work_root = work_root_chooser(environ)
    if work_root is None:
        candidates = ", ".join(str(c) for c in local_tree.default_candidates(environ))
        return _refusal(
            REASON_DISK,
            detail=f"no local work root with {local_tree.WORK_MIN_FREE_BYTES // 1024**3} GiB free "
            f"among {candidates}",
        )
    dest = work_root.path / run_id / agent_dir.name
    try:
        report = local_tree.materialise(origin, dest)
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        local_tree.remove_tree(dest)
        return _refusal(
            REASON_PATH,
            detail=f"cannot materialise {origin.source}@{origin.pin} at {dest}: "
            f"{type(exc).__name__}: {exc}",
        )
    return LocalTree(path=dest, report=report, work_root=work_root, members=origin.members)


def _publish_multi(tree: LocalTree, destination: Path) -> local_tree.PublishReport:
    """`publish_patch`'s shape for a members root: `multi_patch(root, members, bases)` - an empty one
    too - written to `destination` (parent created)."""
    started = time.monotonic()
    text = local_tree.multi_patch(tree.path, tree.members, tree.report.bases)
    destination.parent.mkdir(parents=True, exist_ok=True)
    data = text.encode("utf-8")
    destination.write_bytes(data)
    return local_tree.PublishReport(
        how=local_tree.PUBLISH_PATCH,
        destination=str(destination),
        files=1,
        bytes=len(data),
        seconds=round(time.monotonic() - started, 3),
    )


def publish_tree(tree: LocalTree, *, kind: str, agent_dir: Path) -> dict[str, Any]:
    """After `run_agent`: publish `agents/<id>/story.patch` from the tree against its base -
    the test preflight publishes nothing (`how: discarded`) - then remove the tree. Under members
    the patch is `multi_patch` over the root. The record for the `efs/published` event and
    `launch.json`: `local_tree.PublishReport`'s fields, `removed` (False when something is still at
    the path), and `error` when the publish raised (`how` is then `discarded`). Never raises: a
    failure here is recorded, never the launch's exit code."""
    record: dict[str, Any]
    try:
        if kind == KIND_PREFLIGHT:
            publish = local_tree.discarded(PREFLIGHT_DISCARD_REASON)
        elif tree.members:
            publish = _publish_multi(tree, agent_dir / STORY_PATCH)
        else:
            publish = local_tree.publish_patch(tree.path, tree.report.base, agent_dir / STORY_PATCH)
        record = publish.as_dict()
    except Exception as exc:  # noqa: BLE001 - recorded on the event, never raised past the worker
        record = {
            **local_tree.discarded("publish failed").as_dict(),
            "destination": str(agent_dir / STORY_PATCH),
            "error": f"{type(exc).__name__}: {exc}",
        }
    # `rmtree(ignore_errors=True)` never raises; False means something is still at the path.
    record["removed"] = local_tree.remove_tree(tree.path)
    return record


def write_launch_file(launch: LaunchState) -> Path:
    """`launch.json` in the agent directory, written beside and renamed, so a poller never reads half."""
    target = launch.agent_dir / LAUNCH_FILE
    tmp = launch.agent_dir / (LAUNCH_FILE + ".tmp")
    tmp.write_text(json.dumps(launch.to_json(), indent=2), encoding="utf-8")
    tmp.replace(target)
    return target


def _start(
    payload: Mapping[str, Any],
    *,
    state: ServerState,
    run_agent: RunAgent,
    root: str | Path,
    config_root: str | Path,
    environ: dict[str, str],
    memory_client_factory: MemoryClientFactory,
    clock: Clock,
    container_workspace: str | Path = CONTAINER_WORKSPACE,
    work_root_chooser: WorkRootChooser = local_tree.choose_work_root,
) -> dict[str, Any]:
    with state.lock:
        held = state.launch
    if held is not None:
        reason = REASON_BUSY if held.running else REASON_FINISHED
        return _refusal(reason, launch=held.launch_id)

    try:
        agent_dir = _path_under(root, payload, "agent_dir", required=True)
        workspace = _path_under(root, payload, "workspace", required=False)
        shared = _path_under(root, payload, "shared", required=False)
        assert agent_dir is not None
        if not agent_dir.is_dir():
            raise ValueError(f"agent_dir {agent_dir} is not a directory")
    except ValueError as exc:
        return _refusal(REASON_PATH, detail=str(exc))

    spec = _spec_of(agent_dir)
    run_id = str(payload.get("run_id") or _run_id_of(agent_dir, root))
    label = str(_optional(payload, spec, "label") or "unknown")
    role = str(_optional(payload, spec, "role") or role_family(label))
    kind = str(_optional(payload, spec, "kind") or "role")
    invocation_id = str(payload.get("invocation_id") or run_id)
    launch_id = str(payload.get("launch_id") or f"{invocation_id}-{agent_dir.name}")
    try:
        attributes = observability.launch_attributes(
            invocation_id=invocation_id,
            run_id=run_id,
            role=role,
            kind=kind,
            story=_optional(payload, spec, "story"),
            job=_optional(payload, spec, "job"),
            attempt=_optional(payload, spec, "attempt"),
        )
    except ValueError as exc:
        return _refusal(REASON_PAYLOAD, detail=str(exc))
    try:
        origin = _origin_of(payload)
    except ValueError as exc:
        return _refusal(REASON_PAYLOAD, detail=str(exc))

    # The session's `/workspace` becomes the launch's workspace before anything else is
    # written - a refusal here leaves no launch, no `launch.json` and no event behind -
    # only for a launch that builds there; the Business, the Architect and the researchers are handed
    # a workspace too, but their image's real `/workspace` is nobody's working directory.
    # With an `origin` the workspace the launch builds in is the tree
    # materialised on the local disk, not the EFS path the payload still carries (validated above).
    limits: dict[str, Any] | None = None
    tree: LocalTree | None = None
    if agent_main.builds_in_workspace(kind, role, label):
        if origin is not None:
            outcome = materialise_tree(
                origin,
                environ=environ,
                run_id=run_id,
                agent_dir=agent_dir,
                work_root_chooser=work_root_chooser,
            )
            if isinstance(outcome, dict):
                return outcome
            tree = outcome
            workspace = tree.path
        try:
            linked = link_workspace(container_workspace, workspace)
        except WorkspaceLinkError as exc:
            if tree is not None:
                local_tree.remove_tree(tree.path)
            return _refusal(REASON_PATH, detail=str(exc))
        # The soft open-files limit becomes the hard one before `run_agent`, so every
        # `sh -c` the sandbox spawns inherits it; recorded below, beside the link, never a refusal.
        limits = raise_nofile_limit()
        if tree is not None:
            limits["local_disk"] = local_tree.local_disk(tree.work_root.path)
            # Under a hard limit the in-process compiler cannot live with, fork it -
            # in the start clone under members, the tree otherwise; recorded on `efs/materialised`.
            tree.maven_config = write_maven_config(tree.maven_tree(), int(limits["hard"]))
    else:
        linked = workspace_not_needed(container_workspace, workspace)

    try:
        parsed, layers = merge_input_settings(agent_dir, role=role, config_root=config_root)
    except (ValueError, OSError) as exc:
        if tree is not None:
            local_tree.remove_tree(tree.path)
        detail = str(exc) if isinstance(exc, ValueError) else f"{type(exc).__name__}: {exc}"
        return _refusal(REASON_SETTINGS, detail=detail)

    # The memory: wired only with the id; the trace it writes is the agent directory's, the same
    # file `run_agent`'s own ledger appends to.
    trace_ledger: dict[str, Any] = {"run_dir": str(agent_dir)}
    if linked is not None:
        log_audit_event(
            trace_ledger,
            {"node": WORKSPACE_NODE, "phase": WORKSPACE_PHASE, "role": label, **linked},
        )
    if limits is not None:
        log_audit_event(
            trace_ledger, {"node": LIMITS_NODE, "phase": LIMITS_PHASE, "role": label, **limits}
        )
    materialised: dict[str, Any] | None = None
    if tree is not None and origin is not None:
        # launch.json keeps the full report; the trace event is compact.
        materialised = tree.record(origin=origin)
        log_audit_event(trace_ledger, tree.event(label=label, origin=origin, record=materialised))
    roles_builder: Callable[..., Any] = build_roles
    sink: context_hook.MemorySink | None = None
    memory_record: dict[str, Any] | None = None
    memory_id = environ.get(MEMORY_ID_ENV, "").strip()
    if memory_id:
        scope = memory.MemoryScope(
            memory_id=memory_id,
            invocation_id=invocation_id,
            label=label,
            launch_id=launch_id,
            cross_invocation=parsed.cross_invocation,
        )
        client = memory_client_factory(environ.get(REGION_ENV) or None)
        roles_builder = memory.roles_builder_with_memory(scope, client, trace_ledger)
        sink = memory.memory_sink(scope, client, trace_ledger)
        deviation = memory.deviation_record(scope)
        memory_record = {
            "memory_id": memory_id,
            "actor_id": scope.actor_id,
            "session_id": scope.session_id,
            "namespace": scope.namespace,
            "cross_invocation": scope.cross_invocation,
            "deviation": deviation,
        }
        if deviation is not None:
            log_audit_event(
                trace_ledger,
                {
                    "node": memory.TRACE_NODE,
                    "phase": DEVIATION_PHASE,
                    "role": label,
                    "invocation_id": invocation_id,
                    **deviation,
                },
            )

    launch = LaunchState(
        launch_id=launch_id,
        agent_dir=agent_dir,
        started_at=clock(),
        invocation_id=invocation_id,
        memory=memory_record,
        settings_layers=layers,
        materialised=materialised,
    )
    with state.lock:
        if state.launch is not None:  # a concurrent `run` won the slot between the check and here
            held = state.launch
            if tree is not None:
                local_tree.remove_tree(tree.path)
            return _refusal(REASON_BUSY if held.running else REASON_FINISHED, launch=held.launch_id)
        state.launch = launch
    if state.bridge is not None:
        state.bridge.attributes = dict(attributes)
    try:
        write_launch_file(launch)
    except OSError as exc:
        with state.lock:
            state.launch = None
        if tree is not None:
            local_tree.remove_tree(tree.path)
        return _refusal(REASON_PATH, detail=f"cannot write {LAUNCH_FILE}: {exc}")

    run_env = {**environ, **parsed.env}
    # The operator's overlay the dispatcher put in the input, named for the role's run.
    overlay = operator_overlay_path(agent_dir)
    if overlay is not None:
        run_env[project_config.CONFIG_PATH_ENV] = str(overlay)
    previous_sink = context_hook.set_memory_sink(sink)
    launch.task_id = state.app.add_async_task(
        TASK_NAME, {"launch": launch_id, "invocation_id": invocation_id}
    )

    def worker() -> None:
        exit_code = 1
        failure = ""
        try:
            with (
                operator_overlay_held(overlay),
                observability.with_launch_span(SPAN_NAME, attributes, session_id=invocation_id),
            ):
                output = run_agent(
                    agent_dir,
                    env=run_env,
                    workspace=workspace,
                    shared=shared,
                    roles_builder=roles_builder,
                )
            exit_code = 0 if getattr(output, "ok", False) else 1
        except Exception as exc:  # noqa: BLE001 - run_agent never raises; this is the server's own
            failure = f"{type(exc).__name__}: {exc}"
        finally:
            context_hook.set_memory_sink(previous_sink)
            if tree is not None:
                # Whatever `run_agent`'s outcome, the tree's change is published to the
                # agent directory and the tree removed; a failure here is on the event, never the code.
                published = publish_tree(tree, kind=kind, agent_dir=agent_dir)
                launch.published = published
                log_audit_event(
                    trace_ledger,
                    {"node": EFS_NODE, "phase": PHASE_PUBLISHED, "role": label, **published},
                )
            _finish(state, launch, exit_code=exit_code, failure=failure, clock=clock)

    launch.thread = threading.Thread(target=worker, name="aa-run-agent", daemon=True)
    launch.thread.start()
    return {"accepted": True, "launch": launch_id, "invocation_id": invocation_id}


def _finish(
    state: ServerState, launch: LaunchState, *, exit_code: int, failure: str, clock: Clock
) -> None:
    """Record the end: `launch.json` complete first, the async task closed after, so a poller that
    sees the task gone finds the exit code already on disk."""
    with state.lock:
        launch.exit_code = exit_code
        launch.failure = failure
        launch.finished_at = clock()
    try:
        write_launch_file(launch)
    except OSError as exc:
        print(f"agent_server: cannot write {LAUNCH_FILE}: {exc}", file=sys.stderr)
    if launch.task_id is not None:
        state.app.complete_async_task(launch.task_id)


# -- the process --------------------------------------------------------------------------------------


def main() -> int:
    """Build the app, register the handlers, serve.

    No trace bridge of its own: `agent_main.run_agent` installs the sinks
    for every launch, at the settings' detail and with that launch's attributes - one owner per
    process. The launch span this server opens around `run_agent` stays the parent, which
    `run_agent`'s `with_launch_span(reuse_current=True)` honours.
    """
    app = build_app()
    state = ServerState(app=app)

    @app.entrypoint
    def invoke(payload: Any, context: Any = None) -> dict[str, Any]:
        return handle_invocation(payload, context, state=state)

    @app.ping
    def ping() -> Any:
        return ping_result(ping_status(state))

    app.run()
    return 0


if __name__ == "__main__":  # pragma: no cover - the image's CMD
    sys.exit(main())
