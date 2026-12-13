"""The arm runtime's server: what `aa_arm` runs under `opentelemetry-instrument` on the image's
`/usr/bin/python3.12`.

The harness computes the Claude Code CLI's exact argv on the orchestrator (`abx_harness.agent_arm_argv`)
and writes it, with the allow-listed environment, the worktree cwd, the stream path and the timeout,
to `arm-launch.json` in the trial's run directory. `{"action": "run", "launch_file": ...}`
reads that file, checks the file, the cwd and the stream path under `/mnt/aa/runs/` (`efs.under`),
builds the child's environment - the file's `env` plus the platform's credential-provider variables
from this process's environment (`CREDENTIAL_PASS_THROUGH`), never a static key from either side -
and runs the argv with stdout captured into the stream file where the harness expects
`stream-<arm>-<n>.jsonl`; a run past `timeout_s` is terminated and recorded `timeout`. `arm-exit.json`
beside the launch file carries `returncode`, `status` (`exited` | `timeout` | `killed`), the stderr
tail, the two timestamps and `nofile`: the process's open-files limit, raised soft-to-hard through
`nofile.raise_nofile_limit`
right before `Popen` so the CLI and every process under it inherit it (`{before, after, hard}`, plus
`error` when refused; `1024/1024` on AgentCore is the platform's ceiling). `status` and `/ping`
answer as the agent server's do. One session = one launch.

A launch file carrying
`origin` (`local_tree.TreeOrigin`'s JSON) runs *local-first*: `run_arm_launch` chooses a work root
(`local_tree.choose_work_root`; none → an exit record `exited` / `RETURNCODE_NOT_STARTED` whose
`stderr_tail` names the disk, nothing run), materialises the tree under `<work root>/<launch id>/
<tree>`, replaces `tree_placeholder` (the EFS path the harness built the argv, the environment and
the settings document against) with the local path in every argv element and env value, runs the CLI
with the local tree as cwd and, once the child has ended, publishes `tree_patch(tree, base)` to
`diff_path` and removes the tree; the exit record gains `materialised` (the report), `published`
(the report, or `discarded(...)`) and `removed`. `cwd` need not exist then. Without `origin` the
launch is byte-identical to the one above.

A local-first launch
file carrying `cache` (`{placeholder, snapshot}`) has its arm caches seeded on the local disk too:
`_seed_cache` makes `<work root>/<launch id>/cache/{m2,npm,go}`, `cache.placeholder` (the EFS
`cache-<arm>-<trial>` path the harness built `MAVEN_ARGS` / `NPM_CONFIG_CACHE` / `GOMODCACHE`
against) is replaced by the local cache path in every argv element and env value after the tree
substitution, and when `snapshot` is a directory holding `m2/repository` the snapshot is chained, not
copied: `MAVEN_ARGS` gains `-Dmaven.repo.local.tail=<snapshot>/m2/repository` (the key created when
absent) and the snapshot's `m2/settings.xml` - one file - is copied into the local `m2/`, where the
harness's `-s` already points once substituted. The exit record gains `cache` (`path`, `how:
chained|empty`, `snapshot`) and `cache_seeded_s`; the local cache is removed with the tree. Without
`cache` the launch is the one above.

`cache` may carry `m2_overrides`
(`{relpath under m2/: text}`, the harness's `multirepo_m2_overrides`); `_seed_cache` writes each as a fresh
file under the local `m2/` - never into the snapshot - and `cache.overrides_written` names them on the
exit record. Absent, nothing changes.

Standard library, `bedrock_agentcore` and
`extensions.agentcore.{constants,efs,runtime_app,arm_observability,nofile,local_tree}` only,
Python 3.12 syntax only - the arm image has no Python 3.14 venv and no `autonomous_agent` wheel
(pinned by `tests/unit/test_agentcore_agent_server.py`). No multi-exception `except` clause here:
black's py314 target may unparenthesise it into syntax 3.12 cannot parse.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from autonomous_agent import processes
from extensions.agentcore import arm_observability as observability
from extensions.agentcore import constants, local_tree
from extensions.agentcore.constants import ARM_EXIT_FILE, REASON_DISK
from extensions.agentcore.efs import EFS_ROOT, SNAPSHOT_REPOSITORY, placeholder_path, under
from extensions.agentcore.nofile import raise_nofile_limit
from extensions.agentcore.runtime_app import (
    PING_HEALTHY,
    PING_HEALTHY_BUSY,
    AppLike,
    build_app,
    ping_result,
)

#: The platform's credential-provider variables: what the execution role's credentials reach a child
#: through (the container credential provider or web identity). Passed through from this process's
#: environment when present; a static key never is (`STATIC_CREDENTIAL_KEYS`).
CREDENTIAL_PASS_THROUGH: tuple[str, ...] = (
    "AWS_CONTAINER_CREDENTIALS_FULL_URI",
    "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI",
    "AWS_CONTAINER_AUTHORIZATION_TOKEN",
    "AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE",
    "AWS_WEB_IDENTITY_TOKEN_FILE",
    "AWS_ROLE_ARN",
    "AWS_ROLE_SESSION_NAME",
    "AWS_DEFAULT_REGION",
)
STATIC_CREDENTIAL_KEYS: frozenset[str] = frozenset(
    {"AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"}
)

ACTION_RUN = "run"
ACTION_STATUS = "status"
#: The cost-free probe the orchestrator sends before an agent arm is launched; the
#: answer is `{"cli_version": <first line of `claude --version`>}`.
ACTION_PREFLIGHT = "preflight"
CLI_VERSION_ARGV: tuple[str, ...] = ("claude", "--version")
CLI_VERSION_TIMEOUT_S = constants.ARM_CLI_VERSION_TIMEOUT_S
#: A `preflight` payload may carry `flags` - the launch flags that exist only from
#: some CLI build on; the answer then also holds `cli_flags`, those of them the image's `claude --help`
#: names. Absent when no flag was asked or the help could not be read (the orchestrator: not judged).
CLI_HELP_ARGV: tuple[str, ...] = ("claude", "--help")
STATE_RUNNING = "running"
STATE_FINISHED = "finished"
STATE_NONE = "none"
REASON_BUSY = "busy"
REASON_FINISHED = "finished"
REASON_PATH = "path"
REASON_LAUNCH_FILE = "launch_file"
#: `arm-exit.json`'s `status`.
STATUS_EXITED = "exited"
STATUS_TIMEOUT = "timeout"
STATUS_KILLED = "killed"
#: How much of the child's stderr the exit record keeps.
STDERR_TAIL_CHARS = 4000
#: After `timeout_s`: SIGTERM, this long, then SIGKILL.
TERM_GRACE_S = constants.ARM_TERM_GRACE_S
#: The return code recorded when the argv could not be started at all.
RETURNCODE_NOT_STARTED = 127
TASK_NAME = "aa.arm"
#: How often the stream tailer looks for new lines while the child runs.
STREAM_POLL_S = constants.ARM_STREAM_POLL_S
#: The local cache directory under `<work root>/<launch id>/` and its three tool caches.
CACHE_DIR = "cache"
CACHE_TOOLS: tuple[str, ...] = ("m2", "npm", "go")
#: `cache.how` on the exit record: a Maven snapshot chained as the tail, or three empty directories.
CACHE_CHAINED = "chained"
CACHE_EMPTY = "empty"
MAVEN_ARGS_ENV = "MAVEN_ARGS"
MAVEN_TAIL_FLAG = "-Dmaven.repo.local.tail"
SETTINGS_XML = "settings.xml"

Clock = Callable[[], float]


class LaunchFileError(ValueError):
    """`arm-launch.json` is not what the harness writes (a path problem is a plain `ValueError`)."""


@dataclass(frozen=True)
class ArmLaunch:
    """`arm-launch.json`, read and checked."""

    launch_file: Path
    argv: tuple[str, ...]
    cwd: Path
    env: dict[str, str]
    stream_path: Path
    timeout_s: float | None
    invocation_id: str
    arm: str
    trial: Any
    #: The run's detail word; a document without the key reads as the default.
    observability_detail: str = observability.DEFAULT_DETAIL
    #: The local-first keys. `origin` is `TreeOrigin`'s JSON (checked, kept as written);
    #: `tree` the directory name under the work root (`wt-<arm>-<trial>`); `tree_placeholder` the
    #: path string to replace in argv and env (`""` without an origin); `diff_path` where the diff is
    #: published. A document without `origin` reads `None`, `cwd.name`, `""`, `None`.
    origin: dict[str, Any] | None = None
    tree: str = ""
    tree_placeholder: str = ""
    diff_path: Path | None = None
    #: `{"placeholder": str, "snapshot": str | None}` when a local-first document names
    #: the arm caches; `None` otherwise (and always without an origin).
    cache: dict[str, Any] | None = None

    @property
    def launch_id(self) -> str:
        return f"arm-{self.arm}-{self.trial}"

    @property
    def local_first(self) -> bool:
        return self.origin is not None

    @property
    def exit_file(self) -> Path:
        return self.launch_file.with_name(ARM_EXIT_FILE)


@dataclass
class ArmState:
    """The one launch of this session."""

    launch_id: str
    launch: ArmLaunch
    started_at: float | None = None
    finished_at: float | None = None
    returncode: int | None = None
    status: str | None = None
    thread: threading.Thread | None = None
    task_id: int | None = None
    #: The stream tailer of a `detailed` launch while the child runs, and how many stream
    #: lines became records (also in the exit record as `stream_records`).
    tailer: observability.StreamTailer | None = None
    stream_records: int = 0

    @property
    def running(self) -> bool:
        return self.finished_at is None


@dataclass
class ServerState:
    app: AppLike
    launch: ArmState | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


# -- the launch file ----------------------------------------------------------------------------------


def _string(document: Mapping[str, Any], key: str) -> str:
    value = document.get(key)
    if not isinstance(value, str) or not value:
        raise LaunchFileError(f"{key} must be a non-empty string")
    return value


def read_launch_file(path: str | Path, *, root: str | Path = EFS_ROOT) -> ArmLaunch:
    """Read and check `arm-launch.json`: the file, the stream path (and `diff_path`) under
    `<root>/runs/` (`ValueError` from `under`), the shape as the harness writes it (`LaunchFileError`).
    `cwd` is under `<root>/runs/` and a directory without an origin; with one it is the placeholder
    as written (`placeholder_path`)."""
    launch_file = under(root, path)
    if not launch_file.is_file():
        raise ValueError(f"{launch_file} is not a file")
    try:
        document = json.loads(launch_file.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise LaunchFileError(f"{launch_file} is not JSON: {exc}") from exc
    if not isinstance(document, Mapping):
        raise LaunchFileError(f"{launch_file} must hold a JSON object")
    argv = document.get("argv")
    if (
        not isinstance(argv, list)
        or not argv
        or not all(isinstance(part, str) and part for part in argv)
    ):
        raise LaunchFileError("argv must be a non-empty list of non-empty strings")
    env = document.get("env", {})
    if not isinstance(env, Mapping) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in env.items()
    ):
        raise LaunchFileError("env must be a mapping of strings to strings")
    timeout_raw = document.get("timeout_s")
    timeout_s: float | None
    if timeout_raw is None:
        timeout_s = None
    elif isinstance(timeout_raw, bool) or not isinstance(timeout_raw, int | float):
        raise LaunchFileError("timeout_s must be a number of seconds or null")
    elif timeout_raw <= 0:
        raise LaunchFileError("timeout_s must be positive")
    else:
        timeout_s = float(timeout_raw)
    origin_raw = document.get("origin")
    origin: dict[str, Any] | None = None
    if origin_raw is not None:
        # Checked here so a malformed origin is a refusal, never a dead session.
        try:
            origin = local_tree.TreeOrigin.from_json(origin_raw).to_json()
        except ValueError as exc:
            raise LaunchFileError(f"origin: {exc}") from exc
    if origin is None:
        cwd = under(root, _string(document, "cwd"))
        if not cwd.is_dir():
            raise ValueError(f"cwd {cwd} is not a directory")
    else:
        # Under an origin `cwd` is the harness's placeholder - never opened here,
        # re-based by `_child_cwd` and substituted in argv/env - so it is taken as written (absolute,
        # no `..`) wherever it lies; on the multirepo layout it is the work root's.
        cwd = placeholder_path(_string(document, "cwd"))
    tree_raw = document.get("tree")
    tree = tree_raw if isinstance(tree_raw, str) and tree_raw else cwd.name
    if "/" in tree or tree in (".", ".."):
        raise LaunchFileError("tree must be a plain directory name")
    placeholder_raw = document.get("tree_placeholder")
    tree_placeholder = placeholder_raw if isinstance(placeholder_raw, str) else ""
    diff_path: Path | None = None
    cache: dict[str, Any] | None = None
    if origin is not None:
        diff_path = under(root, _string(document, "diff_path"))
        if not tree_placeholder:
            tree_placeholder = str(cwd)
        cache = _cache_of(document.get("cache"))
    stream_path = under(root, _string(document, "stream_path"))
    if not stream_path.parent.is_dir():
        raise ValueError(f"stream_path's directory {stream_path.parent} does not exist")
    arm = _string(document, "arm")
    trial = document.get("trial")
    if trial is None or isinstance(trial, bool) or not isinstance(trial, int | str):
        raise LaunchFileError("trial must be an integer or a string")
    try:
        detail = observability.checked_detail(
            document.get("observability_detail"), "observability_detail"
        )
    except ValueError as exc:
        raise LaunchFileError(str(exc)) from exc
    return ArmLaunch(
        launch_file=launch_file,
        argv=tuple(argv),
        cwd=cwd,
        env=dict(env),
        stream_path=stream_path,
        timeout_s=timeout_s,
        invocation_id=str(document.get("invocation_id") or ""),
        arm=arm,
        trial=trial,
        observability_detail=detail,
        origin=origin,
        tree=tree,
        tree_placeholder=tree_placeholder,
        diff_path=diff_path,
        cache=cache,
    )


def _cache_of(raw: Any) -> dict[str, Any] | None:
    """The document's `cache` checked - `placeholder` a non-empty string, `snapshot` a
    string or null; absent or null → `None`."""
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise LaunchFileError("cache must be an object with placeholder and snapshot")
    placeholder = raw.get("placeholder")
    if not isinstance(placeholder, str) or not placeholder:
        raise LaunchFileError("cache.placeholder must be a non-empty string")
    snapshot = raw.get("snapshot")
    if snapshot is not None and not isinstance(snapshot, str):
        raise LaunchFileError("cache.snapshot must be a string or null")
    checked: dict[str, Any] = {"placeholder": placeholder, "snapshot": snapshot or None}
    overrides = _m2_overrides_of(raw.get("m2_overrides"))
    if overrides:
        checked["m2_overrides"] = overrides
    return checked


def _m2_overrides_of(raw: Any) -> dict[str, str]:
    """`cache.m2_overrides` checked - an object of relative paths
    under the local `m2/` (no absolute path, no `..`, none empty) to file texts; absent or null → `{}`.
    """
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise LaunchFileError("cache.m2_overrides must be an object of relative path to text")
    out: dict[str, str] = {}
    for rel, text in raw.items():
        parts = Path(rel).parts if isinstance(rel, str) else ()
        if not parts or Path(rel).is_absolute() or ".." in parts:
            raise LaunchFileError(f"cache.m2_overrides key must be a relative path, got {rel!r}")
        if not isinstance(text, str):
            raise LaunchFileError(f"cache.m2_overrides[{rel!r}] must be a string")
        out[rel] = text
    return out


def child_environment(launch_env: Mapping[str, str], environ: Mapping[str, str]) -> dict[str, str]:
    """The file's allow-listed `env` minus any static key, plus the platform's credential-provider
    variables present in `environ`. Nothing else of this process's environment reaches the child."""
    env = {key: value for key, value in launch_env.items() if key not in STATIC_CREDENTIAL_KEYS}
    for key in CREDENTIAL_PASS_THROUGH:
        if key in environ:
            env[key] = environ[key]
    return env


# -- running it ---------------------------------------------------------------------------------------


def _tail(data: bytes | None) -> str:
    if not data:
        return ""
    return data.decode("utf-8", errors="replace")[-STDERR_TAIL_CHARS:]


def _write_exit_file(launch: ArmLaunch, record: Mapping[str, Any]) -> Path:
    tmp = launch.exit_file.with_name(ARM_EXIT_FILE + ".tmp")
    tmp.write_text(json.dumps(dict(record), indent=2), encoding="utf-8")
    tmp.replace(launch.exit_file)
    return launch.exit_file


def run_arm_launch(
    launch: ArmLaunch,
    *,
    environ: Mapping[str, str] | None = None,
    clock: Clock = time.time,
    started_at: float | None = None,
    observe: Callable[[], Mapping[str, Any]] | None = None,
    work_root_chooser: Callable[[Mapping[str, str]], local_tree.WorkRoot | None] | None = None,
) -> dict[str, Any]:
    """Run the argv to its end (or `timeout_s`), write `arm-exit.json`, return its content.

    A `local_first` launch materialises its tree first (see the module docstring) and
    publishes the diff after the child ends; `work_root_chooser` is `local_tree.choose_work_root`
    unless injected. No work root → nothing runs and the record says so.

    `observe` is called once the child has ended and before the exit record is written; what
    it returns is merged into the record (`_start` stops the stream tailer there and adds
    `stream_records`). Its failure costs those fields only, never the record.

    Before `Popen` the process's soft open-files limit is raised to the hard one and the
    answer recorded as `nofile` - the CLI inherits the limit, the record states it; a refusal is
    `error` in that record, never a reason not to run.

    stdout goes to the stream file as bytes - the CLI's `stream-json` lines, unchanged; stderr is
    read concurrently and its tail recorded. On the timeout the child gets SIGTERM, `TERM_GRACE_S`,
    then SIGKILL, and the status is `timeout`; a child that died of a signal on its own is `killed`;
    an argv that could not start is `exited` with `RETURNCODE_NOT_STARTED` and the error as the tail.
    """
    started = clock() if started_at is None else started_at
    process_env = os.environ if environ is None else environ
    env = child_environment(launch.env, process_env)
    argv = list(launch.argv)
    cwd = launch.cwd
    # Soft -> hard before the CLI starts, so it and every process under it inherit the
    # limit; recorded below as `nofile`, never a refusal. On AgentCore the session's 1024/1024 reads
    # as before == after == hard - the platform's ceiling.
    nofile = raise_nofile_limit()
    status = STATUS_EXITED
    stderr: bytes | None = b""
    returncode = RETURNCODE_NOT_STARTED
    # The local tree, when the launch carries an origin.
    local: _LocalTree | None = None
    cache: dict[str, Any] | None = None
    skip = False
    if launch.local_first:
        local = _materialise(launch, process_env, work_root_chooser)
        if local.tree is None or local.root is None:
            stderr = local.error.encode()
            skip = True
        else:
            argv = [part.replace(launch.tree_placeholder, str(local.tree)) for part in argv]
            env = {k: v.replace(launch.tree_placeholder, str(local.tree)) for k, v in env.items()}
            cwd = _child_cwd(launch, local)
            if launch.cache is not None:
                # The arm caches on the local disk, the snapshot chained as the tail.
                cache = _seed_cache(launch, local.root)
                argv, env = _substitute_cache(launch, cache, argv, env)
    with launch.stream_path.open("wb") as out:
        try:
            if skip:
                raise _NotStarted()
            # An argument vector, no shell. The vector and the environment come from the launch
            # file, which is read only from under the runs root of the shared file system and
            # shape-checked (`read_launch_file`); static credential keys are dropped
            # (`child_environment`); the invocation itself is authenticated by the platform.
            proc = processes.popen(
                argv,
                cwd=str(cwd),
                env=env,
                stdout=out,
                stderr=subprocess.PIPE,
            )
        except _NotStarted:
            proc = None
        except OSError as exc:
            stderr = f"{type(exc).__name__}: {exc}".encode()
            proc = None
        if proc is not None:
            try:
                _, stderr = proc.communicate(timeout=launch.timeout_s)
            except subprocess.TimeoutExpired:
                status = STATUS_TIMEOUT
                proc.terminate()
                try:
                    _, stderr = proc.communicate(timeout=TERM_GRACE_S)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    _, stderr = proc.communicate()
            returncode = proc.returncode
            if status == STATUS_EXITED and returncode < 0:
                status = STATUS_KILLED
    record: dict[str, Any] = {
        "launch_id": launch.launch_id,
        "invocation_id": launch.invocation_id,
        "arm": launch.arm,
        "trial": launch.trial,
        "returncode": returncode,
        "status": status,
        "stderr_tail": _tail(stderr),
        "stream_path": str(launch.stream_path),
        "nofile": nofile,
        "started_at": started,
        "finished_at": clock(),
    }
    if local is not None:
        # The publish and the removal, whatever the child's outcome; the three facts
        # on the record.
        record.update(_publish(launch, local))
    if cache is not None:
        # Where the caches were, how they were seeded, how long it took; the local
        # cache goes with the tree.
        record["cache"] = {
            "path": cache["path"],
            "how": cache["how"],
            "snapshot": cache["snapshot"],
            **(
                {"overrides_written": cache["overrides_written"]}
                if "overrides_written" in cache
                else {}
            ),
        }
        record["cache_seeded_s"] = cache["seconds"]
        local_tree.remove_tree(cache["path"])
    if observe is not None:
        try:
            record.update(observe())
        except Exception as exc:  # noqa: BLE001 - the observer's failure, never the record's
            print(f"arm_server: observe failed: {type(exc).__name__}: {exc}", file=sys.stderr)
    _write_exit_file(launch, record)
    return record


class _NotStarted(Exception):
    """The argv is not run: there is no tree to run it in."""


@dataclass
class _LocalTree:
    """What `_materialise` came back with: the tree and its report, or why there is none."""

    tree: Path | None = None
    report: dict[str, Any] | None = None
    error: str = ""
    #: The chosen work root, so the caches sit beside the tree under `<root>/<launch id>/`.
    root: Path | None = None
    #: The origin's members when `tree` is a multirepo root; empty for a single tree.
    members: tuple[local_tree.Member, ...] = ()


def _materialise(
    launch: ArmLaunch,
    environ: Mapping[str, str],
    chooser: Callable[[Mapping[str, str]], local_tree.WorkRoot | None] | None,
) -> _LocalTree:
    """Choose the work root and materialise the launch's origin under `<root>/<launch id>/<tree>`.
    No root → `error` names the disk (`REASON_DISK`); a clone that fails → `error` says what."""
    assert launch.origin is not None
    root = (chooser or local_tree.choose_work_root)(environ)
    if root is None:
        tried = ", ".join(str(c) for c in local_tree.default_candidates(environ))
        return _LocalTree(
            error=(
                f"{REASON_DISK}: no local work root with "
                f"{local_tree.WORK_MIN_FREE_BYTES / 1024**3:.1f} GiB free or writable among "
                f"{tried}; the arm was not started"
            )
        )
    dest = root.path / launch.launch_id / launch.tree
    origin = local_tree.TreeOrigin.from_json(launch.origin)
    try:
        report = local_tree.materialise(origin, dest)
    except Exception as exc:  # noqa: BLE001 - the clone's failure is the record's fact
        local_tree.remove_tree(dest)
        return _LocalTree(
            error=f"materialise {dest}: {type(exc).__name__}: {exc}"[-STDERR_TAIL_CHARS:]
        )
    return _LocalTree(tree=dest, report=report.as_dict(), root=root.path, members=origin.members)


def _child_cwd(launch: ArmLaunch, local: _LocalTree) -> Path:
    """Where the CLI runs: the tree itself for a single tree; under members the
    launch's `cwd` re-based from `tree_placeholder` onto the root (`<placeholder>/<start>` →
    `<root>/<start>`), the root itself when `cwd` is not under the placeholder."""
    assert local.tree is not None
    if not local.members or not launch.tree_placeholder:
        return local.tree
    try:
        rel = launch.cwd.relative_to(Path(launch.tree_placeholder))
    except ValueError:
        return local.tree
    return local.tree / rel


def _snapshot_repository(cache: Mapping[str, Any]) -> Path | None:
    """`<snapshot>/m2/repository` when the launch names a snapshot that is a directory holding one."""
    snapshot = cache.get("snapshot")
    if not snapshot:
        return None
    repository = Path(str(snapshot)).joinpath(*SNAPSHOT_REPOSITORY)
    return repository if repository.is_dir() else None


def _seed_cache(launch: ArmLaunch, work_root: Path) -> dict[str, Any]:
    """Make `<work root>/<launch id>/cache/{m2,npm,go}` and, when the launch's snapshot
    holds `m2/repository`, copy its `m2/settings.xml` (one file) beside the local `m2/`. Returns
    `{path, how, snapshot, seconds}`: `how` is `chained` with a snapshot repository, `empty` without;
    `snapshot` the chained snapshot's path or `None`; nothing of the repository is copied."""
    assert launch.cache is not None
    begun = time.monotonic()
    path = work_root / launch.launch_id / CACHE_DIR
    for tool in CACHE_TOOLS:
        (path / tool).mkdir(parents=True, exist_ok=True)
    repository = _snapshot_repository(launch.cache)
    how = CACHE_EMPTY
    snapshot: str | None = None
    if repository is not None:
        how = CACHE_CHAINED
        snapshot = str(repository.parent.parent)
        settings = repository.with_name(SETTINGS_XML)
        if settings.is_file():
            shutil.copyfile(settings, path / "m2" / SETTINGS_XML)
    # The multirepo overrides - each a fresh file under the local
    # `m2/`, the head Maven reads before the chained tail; the snapshot is never written.
    written: list[str] = []
    for rel, text in (launch.cache.get("m2_overrides") or {}).items():
        target = path / "m2" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.is_symlink():
            target.unlink()
        target.write_text(text, encoding="utf-8")
        written.append(rel)
    seeded: dict[str, Any] = {
        "path": str(path),
        "how": how,
        "snapshot": snapshot,
        "seconds": round(time.monotonic() - begun, 3),
    }
    if written:
        seeded["overrides_written"] = written
    return seeded


def _substitute_cache(
    launch: ArmLaunch, cache: Mapping[str, Any], argv: list[str], env: dict[str, str]
) -> tuple[list[str], dict[str, str]]:
    """`cache.placeholder` → the local cache path in every argv element and env value, then the
    snapshot's repository appended to `MAVEN_ARGS` as `-Dmaven.repo.local.tail` when chained."""
    assert launch.cache is not None
    placeholder = str(launch.cache["placeholder"])
    local = str(cache["path"])
    argv = [part.replace(placeholder, local) for part in argv]
    env = {k: v.replace(placeholder, local) for k, v in env.items()}
    if cache["how"] == CACHE_CHAINED:
        tail = f"{MAVEN_TAIL_FLAG}={Path(str(cache['snapshot'])).joinpath(*SNAPSHOT_REPOSITORY)}"
        current = env.get(MAVEN_ARGS_ENV, "")
        env[MAVEN_ARGS_ENV] = f"{current} {tail}" if current else tail
    return argv, env


def _publish_multi(local: _LocalTree, destination: Path) -> local_tree.PublishReport:
    """`publish_patch`'s shape for a members root: `multi_patch(root, members, bases)` - an
    empty one too - written to `destination` (parent created)."""
    assert local.tree is not None and local.report is not None
    started = time.monotonic()
    bases = local.report.get("bases") or {}
    text = local_tree.multi_patch(local.tree, local.members, bases)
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


def _publish(launch: ArmLaunch, local: _LocalTree) -> dict[str, Any]:
    """`materialised`, `published`, `removed` for the exit record: the diff to `diff_path` when a
    tree was materialised (`discarded` with the reason otherwise), then the tree removed."""
    if local.tree is None or local.report is None or launch.diff_path is None:
        return {
            "materialised": local.report,
            "published": local_tree.discarded(local.error or "no tree").as_dict(),
            "removed": local.tree is None or local_tree.remove_tree(local.tree),
        }
    materialised = local.report
    try:
        if local.members:
            # The repository-prefixed diff over every clone under the
            # root; `repos` = the repositories the same walk found at publish time, sorted.
            materialised = {
                **local.report,
                "repos": sorted(local_tree.root_repos(local.tree, local.members)),
            }
            published = _publish_multi(local, launch.diff_path).as_dict()
        else:
            published = local_tree.publish_patch(
                local.tree, str(local.report["base"]), launch.diff_path
            ).as_dict()
    except Exception as exc:  # noqa: BLE001 - a failed publish is recorded, never raised
        published = local_tree.discarded(f"publish failed: {type(exc).__name__}: {exc}").as_dict()
    return {
        "materialised": materialised,
        "published": published,
        "removed": local_tree.remove_tree(local.tree),
    }


# -- the answers --------------------------------------------------------------------------------------


def ping_status(state: ServerState) -> str:
    launch = state.launch
    return PING_HEALTHY_BUSY if launch is not None and launch.running else PING_HEALTHY


def status_of(state: ServerState) -> dict[str, Any]:
    with state.lock:
        launch = state.launch
        if launch is None:
            return {"state": STATE_NONE, "exit_code": None, "launch": None}
        if launch.running:
            return {"state": STATE_RUNNING, "exit_code": None, "launch": launch.launch_id}
        return {"state": STATE_FINISHED, "exit_code": launch.returncode, "launch": launch.launch_id}


def read_cli_version(argv: tuple[str, ...] | list[str] = CLI_VERSION_ARGV) -> str:
    """The first line `argv` prints (the image's `claude --version`), `""` when it cannot be run or
    prints nothing. Never raises: the orchestrator reads an empty answer as not judged."""
    try:
        # An argument vector, no shell: the image's CLI with one fixed option by default.
        proc = processes.run(
            list(argv),
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=CLI_VERSION_TIMEOUT_S,
            check=False,
        )
    except Exception:  # noqa: BLE001 - see the docstring
        return ""
    lines = (proc.stdout or "").strip().splitlines()
    return lines[0].strip() if lines else ""


def read_cli_help(argv: tuple[str, ...] | list[str] = CLI_HELP_ARGV) -> str:
    """Everything `argv` prints (the image's `claude --help`), `""` when it cannot be run.
    Never raises."""
    try:
        # An argument vector, no shell: the image's CLI with one fixed option by default.
        proc = processes.run(
            list(argv),
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=CLI_VERSION_TIMEOUT_S,
            check=False,
        )
    except Exception:  # noqa: BLE001 - see the docstring
        return ""
    return proc.stdout or ""


def flags_in_help(help_text: str, flags: list[str]) -> list[str]:
    """Those of `flags` the help text names as a whole option - the rule of the harness's
    `arm_container.flags_in_help`, kept here because the arm image carries no harness code."""
    return [
        flag
        for flag in flags
        if re.search(rf"(?<![\w-]){re.escape(flag)}(?![\w-])", help_text or "")
    ]


def preflight_answer(
    payload: Mapping[str, Any], *, cli_version: Callable[[], str], cli_help: Callable[[], str]
) -> dict[str, Any]:
    """The `preflight` action's answer: the CLI version and, when the payload asks for flags
    and the help was read, `cli_flags`."""
    answer: dict[str, Any] = {"cli_version": cli_version()}
    asked = payload.get("flags")
    flags = [flag for flag in asked if isinstance(flag, str)] if isinstance(asked, list) else []
    if flags:
        help_text = cli_help()
        if help_text.strip():
            answer["cli_flags"] = flags_in_help(help_text, flags)
    return answer


def _refusal(reason: str, **fields: Any) -> dict[str, Any]:
    return {"accepted": False, "reason": reason, **fields}


def handle_invocation(
    payload: Any,
    context: Any,
    *,
    state: ServerState,
    root: str | Path = EFS_ROOT,
    environ: Mapping[str, str] | None = None,
    clock: Clock = time.time,
    cli_version: Callable[[], str] = read_cli_version,
    cli_help: Callable[[], str] = read_cli_help,
) -> dict[str, Any]:
    """`run` (with `launch_file`), `status`, `preflight` (the image's CLI version and the asked flags its help names), or
    `{"error": "unknown action"}`; `context` unused."""
    action = payload.get("action") if isinstance(payload, Mapping) else None
    if action == ACTION_STATUS:
        return status_of(state)
    if action == ACTION_PREFLIGHT:
        return preflight_answer(payload, cli_version=cli_version, cli_help=cli_help)
    if action == ACTION_RUN:
        return _start(payload, state=state, root=root, environ=environ, clock=clock)
    return {"error": "unknown action"}


def _start(
    payload: Mapping[str, Any],
    *,
    state: ServerState,
    root: str | Path,
    environ: Mapping[str, str] | None,
    clock: Clock,
) -> dict[str, Any]:
    with state.lock:
        held = state.launch
    if held is not None:
        return _refusal(REASON_BUSY if held.running else REASON_FINISHED, launch=held.launch_id)
    path = payload.get("launch_file")
    if not isinstance(path, str) or not path:
        return _refusal(REASON_LAUNCH_FILE, detail="the payload names no launch_file")
    try:
        launch = read_launch_file(path, root=root)
    except LaunchFileError as exc:
        return _refusal(REASON_LAUNCH_FILE, detail=str(exc))
    except ValueError as exc:
        return _refusal(REASON_PATH, detail=str(exc))

    launch_id = str(payload.get("launch_id") or launch.launch_id)
    arm_state = ArmState(launch_id=launch_id, launch=launch, started_at=clock())
    with state.lock:
        if state.launch is not None:
            held = state.launch
            return _refusal(REASON_BUSY if held.running else REASON_FINISHED, launch=held.launch_id)
        state.launch = arm_state
    arm_state.task_id = state.app.add_async_task(
        TASK_NAME, {"launch": launch_id, "invocation_id": launch.invocation_id}
    )
    env_snapshot = dict(os.environ if environ is None else environ)
    # Observed unless the document says `off` or nothing enabled observability. The
    # launch span carries the arm's attributes; at `detailed` a tailer follows the stream file while the
    # child runs and writes one record per line. A failure here is the observer's: one stderr line, the
    # arm runs unobserved.
    attributes: dict[str, str] | None = None
    observed = launch.observability_detail != observability.DETAIL_OFF and (
        observability.observability_enabled(env_snapshot)
    )
    if observed:
        try:
            observability.configure_exporters(env_snapshot)
            attributes = observability.launch_attributes(
                invocation_id=launch.invocation_id or launch_id,
                run_id=launch.invocation_id or launch_id,
                role="arm",
                kind="arm",
                arm=launch.arm,
                attempt=launch.trial,
            )
        except Exception as exc:  # noqa: BLE001 - the observer's failure, never the arm's
            print(f"arm_server: observability not installed: {exc}", file=sys.stderr)
            attributes = None
    if attributes is not None and launch.observability_detail == observability.DETAIL_DETAILED:
        launch_attributes = attributes
        arm_state.tailer = observability.StreamTailer(
            launch.stream_path,
            lambda line: observability.emit_stream_line(line, launch_attributes),
            interval_s=STREAM_POLL_S,
        )

    def observe() -> dict[str, Any]:
        tailer = arm_state.tailer
        if tailer is not None:
            tailer.stop()
            arm_state.stream_records = tailer.emitted
        return {"stream_records": arm_state.stream_records}

    def run() -> dict[str, Any]:
        return run_arm_launch(
            launch,
            environ=env_snapshot,
            clock=clock,
            started_at=arm_state.started_at,
            observe=observe,
        )

    def worker() -> None:
        returncode = RETURNCODE_NOT_STARTED
        status = STATUS_EXITED
        try:
            if arm_state.tailer is not None:
                arm_state.tailer.start()
            if attributes is not None:
                with observability.with_launch_span(
                    observability.LAUNCH_SPAN_NAME,
                    attributes,
                    session_id=launch.invocation_id or launch_id,
                ):
                    record = run()
            else:
                record = run()
            returncode = int(record["returncode"])
            status = str(record["status"])
            # The exit file's facts as one otel record, so a turn-0 death is
            # readable from CloudWatch; the emitter never raises.
            if attributes is not None:
                observability.emit_exit_record(record, attributes)
        except Exception as exc:  # noqa: BLE001 - the server's own failure, recorded, never raised
            print(f"arm_server: {type(exc).__name__}: {exc}", file=sys.stderr)
        finally:
            if arm_state.tailer is not None and arm_state.tailer.is_alive():
                arm_state.tailer.stop()  # a failure before `observe` ran: flush and finish anyway
            with state.lock:
                arm_state.returncode = returncode
                arm_state.status = status
                arm_state.finished_at = clock()
            if arm_state.task_id is not None:
                state.app.complete_async_task(arm_state.task_id)

    arm_state.thread = threading.Thread(target=worker, name="aa-arm", daemon=True)
    arm_state.thread.start()
    return {"accepted": True, "launch": launch_id, "invocation_id": launch.invocation_id}


# -- the process --------------------------------------------------------------------------------------


def main() -> int:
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
