"""The agent container's entry point:
`python -m autonomous_agent.agent_main --agent-dir /agent` (`--workspace`/`--shared` when the caller
spells the mounts: an AgentCore session on one shared file system).

Reads `/agent/input/` (`agent_protocol`), rebuilds the `Settings` and a container-local ledger
(`run_dir=/agent`, the workspace and shared mounts), opens the in-image Lorekeeper server, builds
**exactly the host's Agent** for the kind through `roles/factory.py` - the same prompts, tools,
`Guardrail`, `ContextBounder`, `RoleActivityRecorder` and `NodeInputRecorder`; `author_in_segments`
for the Architect and a Developer when `segment_authoring` is on - runs it once, and writes
`output.json`, `usage.json` and (through the recorder) `trace.jsonl` back into `/agent`. Exit 0 when
an artifact came out, 1 otherwise; the failure is in `output.json` either way, so the host never has
to read a container's stderr to know what happened.

This module holds no authoring behaviour of its own: it chooses which builder to call and which
engine to run it through. Every seam is injectable (the roles builder, the researcher
builder, the MCP client factory, the sandbox factory), so the tests run it on fakes with no docker,
no Bedrock and no Lorekeeper.

Parallel Architect detail segments: `build_agent_and_factory` also returns the roles'
`architect_segment_factory` for the Architect role kind, and `author` hands it with
`Settings.segment_width` to `author_in_segments`, so the contained Architect fans its detail
segments out in-process inside `aa-architect`; `usage_report` sums the segment instances' counters.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import functools
import json
import os
import re
import sys
import time
from collections.abc import Callable, Iterator, Mapping, MutableMapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from autonomous_agent import estate_libraries, observability, project_config
from autonomous_agent.activity import ACTIVITY_KEY, CONTEXT_KEY, USAGE_KEY, log_audit_event
from autonomous_agent.agent_protocol import (
    AGENT_ARTIFACTS_SUBDIR,
    KIND_CHILD,
    KIND_PREFLIGHT,
    KIND_RESEARCHER,
    KIND_ROLE,
    RESEARCH_DIR,
    USAGE_FILE,
    AgentInput,
    AgentOutput,
    AgentSpec,
    read_agent_input,
    write_agent_output,
)
from autonomous_agent.config import INTEGRATION_LABEL, Settings
from autonomous_agent.containers import CONTAINER_SHARED, CONTAINER_WORKSPACE, INVOCATION_ID_ENV
from autonomous_agent.contracts import TaskPlan
from autonomous_agent.credentials import STORE_PROFILE_ENV
from autonomous_agent.grounding.lorekeeper import lorekeeper_client
from autonomous_agent.grounding.research import ResearchDigest
from autonomous_agent.ledger import RunLedger
from autonomous_agent.nodes.base import extract_json_object, usage_counts
from autonomous_agent.nodes.req_gate import stashed_requirements
from autonomous_agent.nodes.segments import DESIGN_SEGMENTS, PLAN_SEGMENTS, author_in_segments
from autonomous_agent.nodes.shared_pages import SHARED_PATHS
from autonomous_agent.nodes.test_preflight import (
    PHASE_CASES_PUBLISHED,
    TEST_PREFLIGHT_NODE,
    PreflightReport,
    publish_cases,
)
from autonomous_agent.roles.factory import (
    INTEGRATION_OUTPUT_MODEL,
    ROLE_OUTPUT_MODELS,
    SANDBOX_TOOLS,
    build_roles,
    researcher_factory_for,
)
from autonomous_agent.roles.retry import CLASS_VALIDATION, failure_record
from autonomous_agent.roles.sandbox import SANDBOX_WORKING_DIR, LocalSandbox
from autonomous_agent.toolchain import MAVEN, Toolchain, toolchain_for

#: The store identity's prefix (`credentials.store_credentials` re-keys the frozen triple under it,
#: `containers.agent_env` admits it): the in-image server is spawned with those three re-keyed back
#: to the names botocore reads, in the server's environment only - the agent's own stays the Bedrock
#: session. The same expansion the benchmark's `arm_mcp` server document performs.
STORE_PREFIX = "LOREKEEPER_AWS_"
#: The one `LOREKEEPER_AWS_*` key that is a store setting, not an identity key.
STORE_REGION_KEY = "LOREKEEPER_AWS_REGION"
#: The `error_name` of a session that ended without the artifact it was asked for.
NO_ARTIFACT = "NoArtifact"
#: `describe_failure` stops after this many exceptions.
FAILURE_CHAIN_LIMIT = 8
#: The role every building kind belongs to: the Developer - the whole-run node, a story
#: child, the integration pass (`INTEGRATION_LABEL`) and the test preflight all build in the workspace.
DEVELOPER_ROLE = "developer"
#: The trace event a contained role writes once per launch about its MCP servers:
#: `{"node": "agent", "phase": "mcp", "role": <label>, "servers": {<name>: {"status": "connected"|"failed",
#: "tools": <n>, "error": <text|None>}}}`. A contained role holds the Lorekeeper client only
#: (`client_factory`); the harness reads these into arm X's `tools-x-<n>.json` (`server_status`).
MCP_PHASE = "mcp"
LOREKEEPER_SERVER = "lorekeeper"


def record_mcp_status(
    ledger: RunLedger, role: str, servers: Mapping[str, Mapping[str, Any]]
) -> None:
    """One `agent`/`mcp` event naming what every MCP server did at this launch. Never raises:
    `log_audit_event` writes nothing without a run directory and swallows its own errors."""
    log_audit_event(
        ledger,
        {
            "node": "agent",
            "phase": MCP_PHASE,
            "role": role,
            "servers": {str(name): dict(state) for name, state in servers.items()},
        },
    )


def _server_state(status: str, tools: int, error: str | None) -> dict[str, Any]:
    return {"status": status, "tools": tools, "error": error}


def server_environment_for(env: Mapping[str, str]) -> dict[str, str]:
    """The environment the in-image Lorekeeper server is spawned with: `env` plus every
    `LOREKEEPER_AWS_*` key re-keyed without the prefix (`LOREKEEPER_AWS_REGION` stays a store key) -
    except the store profile: `LOREKEEPER_AWS_PROFILE` is dropped and never becomes
    `AWS_PROFILE`, because a profile name resolves only against the host's `~/.aws` and the server
    reads it as its own setting; the identity it names is the frozen triple already in `env`.
    """
    out = {k: v for k, v in env.items() if k != STORE_PROFILE_ENV}
    for key, value in env.items():
        if key.startswith(STORE_PREFIX) and key not in (STORE_REGION_KEY, STORE_PROFILE_ENV):
            out[key[len("LOREKEEPER_") :]] = value
    return out


def describe_failure(exc: BaseException, *, limit: int = FAILURE_CHAIN_LIMIT) -> str:
    """`Type: message`, then every exception the wrapper hides - a `BaseExceptionGroup`'s members,
    then `__cause__` and `__context__`, recursively, each once, at most `limit` - joined with ` <- `.

    What `output.json`'s `failure` carries. A wrapper such as strands'
    `MCPClientInitializationError` says only "the client initialization failed: unhandled errors in
    a TaskGroup (1 sub-exception)" while the leaf - e.g. botocore's `ProfileNotFound` from the
    in-image Lorekeeper server - is the cause; a plain exception reads as `Type: message` alone.
    """
    parts: list[str] = []
    seen: set[int] = set()

    def walk(e: BaseException) -> None:
        if id(e) in seen or len(parts) >= limit:
            return
        seen.add(id(e))
        parts.append(f"{type(e).__name__}: {e}")
        if isinstance(e, BaseExceptionGroup):
            for member in e.exceptions:
                walk(member)
        for link in (e.__cause__, e.__context__):
            if link is not None:
                walk(link)

    walk(exc)
    return " <- ".join(parts)


#: `ledger["shared_scope"]`: whether `shared/` is
#: the kind's mount of the run's directory or the container's private fallback under the agent
#: directory. `blast_radius_of` puts it on the wire as `cache: shared | private`, so a private cache
#: is a stated fact rather than a silent duplicate fetch.
SHARED_SCOPE_MOUNTED = "mounted"
SHARED_SCOPE_PRIVATE = "private"


def container_mounts(
    is_mounted: Callable[[Path], bool] = os.path.ismount,
) -> tuple[Path | None, Path | None]:
    """`(workspace, shared)` as the kind's `AgentMounts` gave them, `None` where the container has no
    such mount.

    The images bake empty `/workspace` and `/shared` directories as mount points (`base.Dockerfile`),
    so `is_dir()` is true in every container and says nothing about the mounts; a bind mount is a mount
    point, the baked directory is not. Without this check a researcher without the `/shared` mount
    would take the image's read-only `/shared` for the run's, and every page it fetched would fail
    to store.
    """
    workspace = Path(CONTAINER_WORKSPACE)
    shared = Path(CONTAINER_SHARED)
    return (
        workspace if is_mounted(workspace) else None,
        shared if is_mounted(shared) else None,
    )


def local_ledger(
    agent_dir: Path,
    stash: Mapping[str, Any],
    *,
    workspace: Path | None = None,
    shared: Path | None = None,
    now: Callable[[], float] = time.time,
) -> RunLedger:
    """The container's own run ledger: `new_run`'s shape rooted at `agent_dir`, plus the host's stash.

    `run_dir` is the agent directory, so the recorder's `trace.jsonl` and the hand-off files land where
    the host mounts them; `workspace`/`shared` are the mounts when given (the kind's `AgentMounts`), a
    directory under the agent directory otherwise (an authority role has nothing to put there and the
    factory only needs a path to spell). The stash keys (`agent_protocol.LEDGER_STASH_KEYS`) overlay the
    identity, so `stashed_requirements` and the design stash read exactly what the host's roles read.
    """
    artifacts = agent_dir / AGENT_ARTIFACTS_SUBDIR
    for path in (artifacts, agent_dir / "handoffs"):
        path.mkdir(parents=True, exist_ok=True)
    workspace_dir = workspace if workspace is not None else agent_dir / "workspace"
    shared_dir = shared if shared is not None else agent_dir / "shared"
    for path in (workspace_dir, shared_dir):
        path.mkdir(parents=True, exist_ok=True)
    ledger: RunLedger = {
        "run_id": str(stash.get("run_id") or agent_dir.name),
        "mode": stash.get("mode", "autonomous"),
        "implement_code": bool(stash.get("implement_code", False)),
        "run_dir": str(agent_dir),
        "workspace": str(workspace_dir),
        "shared": str(shared_dir),
        "shared_scope": SHARED_SCOPE_MOUNTED if shared is not None else SHARED_SCOPE_PRIVATE,
        "artifacts_dir": str(artifacts),
        "started_at": float(stash.get("started_at") or now()),
        "requirement_ids": list(stash.get("requirement_ids") or []),
        "story_ids": list(stash.get("story_ids") or []),
        "task_ids": list(stash.get("task_ids") or []),
        "models_by_role": dict(stash.get("models_by_role") or {}),
    }
    # `run_spaces`: the run's space ids the host resolved.
    # `build_roots`: the workspace's build roots, for the `threads` rule.
    # `scope`: the requirements gate's scope record, for the sketch's rounds.
    # `reach_affected`: the pre-fetched pages' affected names.
    # `selection_durations`: the preflight's durations per selection.
    # `stage_kept`: the sketch and the detail batches a failed launch of
    # this stage finished (`nodes/stage_keep`), handed to the launch that tries it once more.
    for key in (
        "requirements",
        "design",
        "delivery",
        "run_spaces",
        "build_roots",
        "scope",
        "reach_affected",
        "selection_durations",
        "stage_kept",
    ):
        if key in stash:
            ledger[key] = stash[key]
    return ledger


class DeveloperWithoutShell(RuntimeError):
    """A building agent of any Developer-family kind was built without `SANDBOX_TOOLS`: refused
    before any model call, as `output.json`'s named failure."""


class WorkspaceNotMapped(RuntimeError):
    """A building kind was launched with a workspace that is not the sandbox's working directory:
    the prompts, the
    guardrail anchor and the build lock name `/workspace`, so a shell anywhere else builds in the
    wrong - on AgentCore, an empty - directory. Refused before the Lorekeeper client opens and before
    any model call, as `output.json`'s named failure (the shape of `DeveloperWithoutShell`)."""


def check_workspace_mapping(
    spec: AgentSpec,
    workspace: Path | None,
    container_workspace: str | Path = SANDBOX_WORKING_DIR,
) -> None:
    """The invariant of a building kind: `container_workspace` (the sandbox's `/workspace`) *is*
    `workspace` - the same directory by device and inode (`os.path.samefile`, which a bind mount and
    a link both satisfy; a missing `/workspace` counts as different). Nothing is checked without a
    `workspace` (a plain run, docker with nothing mounted) or for a kind that never builds."""
    if workspace is None or not _builds(spec):
        return
    try:
        same = os.path.samefile(container_workspace, workspace)
    except OSError:
        same = False
    if not same:
        raise WorkspaceNotMapped(
            f"{spec.label}: the sandbox's working directory {container_workspace} is not the launch's "
            f"workspace {workspace}; the session must make them one directory before the agent starts "
            f"(AA-342: the agentcore developer image links /workspace to a directory the server "
            f"re-points) - refused before any model call"
        )


#: The environment variable
#: Maven 3.3+'s `mvn` script prepends to every command line, and the Maven 3.9 property that chains a
#: read-only *tail* repository behind the writable local one (`~/.m2/repository`, the *head*). Set once
#: in the agent process by `prepare_maven_snapshot`; the sandbox's `sh -c` inherits the process
#: environment, so every `mvn` the model runs reads the run's snapshot in place without its command
#: being rewritten. A build offline from a read-only tail leaves the head empty.
MAVEN_ARGS_ENV = "MAVEN_ARGS"
MAVEN_TAIL_PROPERTY = "maven.repo.local.tail"
#: The developer images name the session's `.m2` here (`ENV MAVEN_CONFIG=/home/agent/.m2`); when set
#: it is the session's own Maven directory, else `<home>/.m2`.
MAVEN_CONFIG_ENV = "MAVEN_CONFIG"
#: The trace event `prepare_maven_snapshot` writes once per building launch that reads a snapshot:
#: `{"node": "container", "phase": "maven_snapshot", "role", "tail", "head", "offline",
#: "settings_written", "maven_args"}`.
CONTAINER_NODE = "container"
MAVEN_SNAPSHOT_PHASE = "maven_snapshot"
#: The offline `settings.xml` written into an empty session `.m2`, so a `mvn` without `-o` is offline
#: too (the arm cache's rule). The same `<settings>` document as `autonomous_agent.harness.arm_cache.
#: MAVEN_OFFLINE_SETTINGS` - a second copy: an agent process does not import the harness,
#: and the XML comment names which writer left the file.
MAVEN_OFFLINE_SETTINGS_XML = """\
<?xml version="1.0" encoding="UTF-8"?>
<!-- Written by autonomous_agent/agent_main.py (prepare_maven_snapshot): this session's Maven reads
     the run's snapshot through -Dmaven.repo.local.tail and never reaches the network. -->
<settings xmlns="http://maven.apache.org/SETTINGS/1.2.0"
          xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
          xsi:schemaLocation="http://maven.apache.org/SETTINGS/1.2.0
                              https://maven.apache.org/xsd/settings-1.2.0.xsd">
  <offline>true</offline>
</settings>
"""
_OFFLINE_SETTING = re.compile(r"<offline>\s*true\s*</offline>")


def _same_directory(a: Path, b: Path) -> bool:
    """`os.path.samefile` when both exist (a bind mount and a link both satisfy it); else different."""
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def prepare_maven_snapshot(
    settings: Settings,
    environ: Mapping[str, str],
    home: Path,
    *,
    ledger: RunLedger | None = None,
    role: str = DEVELOPER_ROLE,
) -> dict[str, Any] | None:
    """Make this session's Maven read the run's snapshot in place.

    When `settings.maven_cache_dir` names a directory holding `repository/` that is **not** the
    session's own `.m2` (`MAVEN_CONFIG` in `environ`, else `<home>/.m2`; `_same_directory`), set
    `MAVEN_ARGS` in `os.environ` to `-Dmaven.repo.local.tail=<maven_cache_dir>/repository` - appended
    after the `MAVEN_ARGS` `environ` already carries - write `<.m2>/settings.xml` offline when none
    exists there, record one `container`/`maven_snapshot` event and return its record (`role`, `tail`,
    `head`, `offline`, `settings_written`, `maven_args`; `error` when the settings file could not be
    written - the tail still applies and `mvn -o` is offline regardless). Otherwise - the cache *is*
    the session's `.m2` (docker's per-trial copy bind-mounted at `CONTAINER_M2`), no cache, or no
    `repository/` under it - nothing is set, nothing written, no event: `None`.

    `maven_cache_dir` arrives as text through `input/settings.json` (`settings_from_json` keeps it a
    string), so it is read through `Path()` here. Nothing is restored: the agent process is one launch.

    Each of `settings.maven_overrides` (`{relpath under .m2/: text}`) is written as a fresh file
    under `<.m2>/` on the chaining path only, and the record gains `overrides_written` (the paths)
    when any was; the docker shape returns `None` above, untouched.
    """
    raw = settings.maven_cache_dir
    if not raw:
        return None
    cache = Path(raw)
    tail = cache / "repository"
    if not tail.is_dir():
        return None
    configured = str(environ.get(MAVEN_CONFIG_ENV) or "").strip()
    m2 = Path(configured) if configured else home / ".m2"
    if _same_directory(cache, m2):
        return None
    tail_arg = f"-D{MAVEN_TAIL_PROPERTY}={tail}"
    existing = str(environ.get(MAVEN_ARGS_ENV) or "").strip()
    maven_args = f"{existing} {tail_arg}" if existing else tail_arg
    os.environ[MAVEN_ARGS_ENV] = maven_args
    settings_xml = m2 / "settings.xml"
    settings_written = False
    offline = False
    error: str | None = None
    if settings_xml.exists():
        try:
            offline = _OFFLINE_SETTING.search(settings_xml.read_text(encoding="utf-8")) is not None
        except OSError as exc:
            error = f"{type(exc).__name__}: {exc}"
    else:
        try:
            m2.mkdir(parents=True, exist_ok=True)
            settings_xml.write_text(MAVEN_OFFLINE_SETTINGS_XML, encoding="utf-8")
            settings_written = True
            offline = True
        except OSError as exc:
            error = f"{type(exc).__name__}: {exc}"
    # The multirepo overrides, each a fresh file in the
    # session's own `.m2` - the head Maven reads before the tail - so the snapshot's copy is shadowed.
    overrides_written: list[str] = []
    for rel, text in (getattr(settings, "maven_overrides", None) or {}).items():
        parts = Path(rel).parts
        if not parts or Path(rel).is_absolute() or ".." in parts:
            error = error or f"ValueError: maven override path must be relative: {rel!r}"
            continue
        target = m2 / rel
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() or target.is_symlink():
                target.unlink()
            target.write_text(text, encoding="utf-8")
            overrides_written.append(str(target))
        except OSError as exc:
            error = error or f"{type(exc).__name__}: {exc}"
    record: dict[str, Any] = {
        "role": role,
        "tail": str(tail),
        "head": str(m2 / "repository"),
        "offline": offline,
        "settings_written": settings_written,
        "maven_args": maven_args,
    }
    if overrides_written:
        record["overrides_written"] = overrides_written
    if error is not None:
        record["error"] = error
    log_audit_event(ledger, {"node": CONTAINER_NODE, "phase": MAVEN_SNAPSHOT_PHASE, **record})
    return record


def prepend_path(prefix: str, current: str | None) -> str:
    """`prefix` first on a `PATH`: the PATH unchanged when `prefix` is empty (`MAVEN.path_prefix`) or already
    its first entry, the prefix alone when the PATH was empty - never a trailing `:`, which names the
    current directory."""
    rest = current or ""
    if not prefix or rest.split(os.pathsep, 1)[0] == prefix:
        return rest
    return f"{prefix}{os.pathsep}{rest}" if rest else prefix


def prepare_node_session(
    toolchain: Toolchain,
    environ: MutableMapping[str, str],
    *,
    ledger: RunLedger | None = None,
    role: str = DEVELOPER_ROLE,
) -> dict[str, Any]:
    """The Node counterpart of `prepare_maven_snapshot`.

    Nothing to snapshot - a Node session installs online against the npm cache the dispatcher or the
    session mounted at `CONTAINER_NPM` - so the one `container`/`maven_snapshot` event says so in the Maven
    record's place (`{"role", "skipped": "toolchain node"}`), and the toolchain's `path_prefix`
    (`/opt/node24/bin`, Node 24 installed beside the image's Node 20) goes
    first on the `PATH` of this process - the environment the sandbox's `sh -c` inherits (`LocalSandbox`
    spawns `sh` without an `env` of its own) - and of `environ`. Idempotent: a prefix already first stays
    once, so a long-lived agent server does not stack it. Returns the record.
    """
    for mapping in (os.environ, environ):
        mapping["PATH"] = prepend_path(toolchain.path_prefix, mapping.get("PATH"))
    record: dict[str, Any] = {"role": role, "skipped": f"toolchain {toolchain.name}"}
    log_audit_event(ledger, {"node": CONTAINER_NODE, "phase": MAVEN_SNAPSHOT_PHASE, **record})
    return record


def _local_sandbox(settings: Settings) -> LocalSandbox:
    """A Developer's shell inside its own container: the product's
    `LocalSandbox` in the mounted `/workspace`, bounded by the run's execution timeout, **vending**
    `sandbox_shell` and `sandbox_file_editor` (the SDK's `NotASandboxLocalEnvironment` vends no
    tools)."""
    return LocalSandbox(
        SANDBOX_WORKING_DIR, default_timeout_s=float(settings.execution_timeout_seconds)
    )


def agent_tool_names(agent: Any) -> list[str]:
    """The sorted tool names an agent holds (`Agent.tool_names`; a stand-in may carry the list)."""
    return sorted(str(n) for n in (getattr(agent, "tool_names", None) or ()))


def _check_shell_tools(agent: Any, ledger: RunLedger, *, role: str) -> None:
    """One trace event naming a building agent's tools, then the refusal when the two sandbox tools are
    not among them. `log_audit_event` never raises and writes nothing without a run
    directory. `role` is the label the event carries - the integration pass's, a child's, the whole-run
    Developer's or the preflight instance's.
    """
    names = agent_tool_names(agent)
    log_audit_event(ledger, {"node": "agent", "phase": "tools", "role": role, "tools": names})
    missing = sorted(SANDBOX_TOOLS - set(names))
    if missing:
        raise DeveloperWithoutShell(
            f"{role} built without a shell: sandbox tools missing: {missing}"
        )


def prepare_estate_libraries(
    settings: Settings,
    workspace: Path | None,
    shared: Path | None,
    *,
    ledger: RunLedger | None = None,
    run: Callable[..., Any] | None = None,
    only: Sequence[str] | None = None,
    at: str = estate_libraries.AT_START,
    outcome: dict[str, str] | None = None,
) -> dict[str, Any] | None:
    """Install the estate's libraries this session's Maven repositories build against.

    For each Maven repository of a many-repository `workspace`, the repositories of the estate
    it depends on are installed from the source the session can read - the workspace, the
    estate's directory (`settings.estate_source`) - into this process's local Maven repository,
    under the properties the build recipe page of `shared` records (`estate_libraries.prepare`).
    One `build`/`estate_libraries` event per repository is recorded. Returns the block the
    session's task gains when an install failed, else `None`. A workspace that is one reactor
    runs nothing. Never raises.

    `only` names the repositories to prepare (a clone that landed during the session), `at` is
    what the events say of when, and `outcome` carries the session's installs from call to call
    so a library is installed once."""
    try:
        if workspace is None:
            return None
        properties: dict[str, str] = {}
        if shared is not None:
            with contextlib.suppress(OSError):
                page = (shared / SHARED_PATHS.build_recipe).read_text(encoding="utf-8")
                properties = estate_libraries.page_properties(page)
        source = str(getattr(settings, "estate_source", None) or "")
        records = estate_libraries.prepare(
            workspace,
            estate_source=Path(source) if source else None,
            names=estate_libraries.listed_names(getattr(settings, "estate_names_file", None)),
            properties=properties,
            run=run,
            only=only,
            outcome=outcome,
        )
        for event in estate_libraries.events(records, at):
            log_audit_event(ledger, event)
        return estate_libraries.failure_block(records)
    except Exception as exc:  # noqa: BLE001 - the preparation never costs the session
        print(f"agent_main: estate libraries not prepared - {exc}", file=sys.stderr)
        return None


def watch_clones(
    sandbox: Any,
    settings: Settings,
    workspace: Path | None,
    shared: Path | None,
    *,
    ledger: RunLedger | None = None,
    run: Callable[..., Any] | None = None,
    outcome: dict[str, str] | None = None,
) -> Any:
    """`sandbox`, preparing the estate's libraries of each Maven repository the session clones
    into `workspace` when the clone lands (`prepare_estate_libraries` for that repository, its
    event `at` the clone). A sandbox that takes no `after_command`, or no workspace, is returned
    untouched. Never raises."""
    try:
        if workspace is None or not isinstance(sandbox, LocalSandbox):
            return sandbox

        def prepare_one(name: str) -> None:
            prepare_estate_libraries(
                settings,
                workspace,
                shared,
                ledger=ledger,
                run=run,
                only=[name],
                at=estate_libraries.AT_CLONE,
                outcome=outcome,
            )

        sandbox.after_command = estate_libraries.CloneWatch(workspace, prepare_one)
    except Exception as exc:  # noqa: BLE001 - the watch never costs the session
        print(f"agent_main: clones not watched - {exc}", file=sys.stderr)
    return sandbox


def _watched_sandbox(
    sandbox_factory: Callable[[Settings], Any], settings: Settings, **watch: Any
) -> Any:
    """What `sandbox_factory` builds for `settings`, watched for clones (`watch_clones`)."""
    return watch_clones(sandbox_factory(settings), settings, **watch)


def is_integration(spec: AgentSpec) -> bool:
    """The integration pass: a role kind launched under `INTEGRATION_LABEL`."""
    return spec.kind == KIND_ROLE and spec.label == INTEGRATION_LABEL


def builds_in_workspace(kind: str, role: str, label: str) -> bool:
    """Whether a launch with this identity builds in the workspace and so needs the local sandbox:
    every Developer-family kind - a story child, the test preflight, the integration pass (a `role`
    kind under `INTEGRATION_LABEL`) and the whole-run Developer (a `role` kind whose role is
    `developer`). The one predicate shared with the AgentCore agent server: the server links or
    refuses `/workspace`
    exactly for the launches `check_workspace_mapping` would check, so a Business, Architect or
    researcher session - which is handed a `workspace` too - is never refused on its account."""
    return (
        kind in (KIND_CHILD, KIND_PREFLIGHT)
        or (kind == KIND_ROLE and label == INTEGRATION_LABEL)
        or (kind == KIND_ROLE and role == DEVELOPER_ROLE)
    )


def _builds(spec: AgentSpec) -> bool:
    """`builds_in_workspace` for a spec."""
    return builds_in_workspace(spec.kind, spec.role, spec.label)


def build_agent_and_factory(
    spec: AgentSpec,
    settings: Settings,
    tools: list[Any],
    ledger: RunLedger,
    *,
    roles_builder: Callable[..., Any] = build_roles,
    researcher_builder: Callable[..., Callable[[int, int], Any]] = researcher_factory_for,
    sandbox_factory: Callable[[Settings], Any] = _local_sandbox,
    broker_dir: Path | None = None,
) -> tuple[Any, Callable[[int], Any] | None]:
    """The Agent for the kind: a role's own, `developer_factory(story)` for a child, the family's
    researcher for `(job, attempt)`, the roles' `integration` for the integration pass. Every
    Developer-family kind is built with a sandbox - the local one - and on an implementing run it must
    hold `SANDBOX_TOOLS` afterwards (`_check_shell_tools`). A
    role kind's `dispatch_research` goes through the host's file broker at `broker_dir`.
    """
    if spec.kind == KIND_RESEARCHER:
        build = researcher_builder(spec.role, settings, tools, ledger=ledger)
        return build(int(spec.job or 0), int(spec.attempt)), None
    integration = is_integration(spec)
    is_preflight = spec.kind == KIND_PREFLIGHT
    sandbox = sandbox_factory(settings) if _builds(spec) else None
    roles = roles_builder(
        settings,
        lorekeeper_tools=tools,
        ledger=ledger,
        require_sandbox=False,
        sandbox=sandbox,
        research_broker_dir=broker_dir if spec.kind == KIND_ROLE else None,
    )
    if spec.kind == KIND_CHILD:
        factory = getattr(roles, "developer_factory", None)
        if factory is None:
            raise RuntimeError("the roles carry no developer_factory; a child cannot be built")
        child = factory(str(spec.story), writes_under=spec.scope)
        if settings.implement_code:
            _check_shell_tools(child, ledger, role=spec.label)
        return child, None
    if is_preflight:
        runner = getattr(roles, "test_preflight", None)
        agent = getattr(runner, "agent", None)
        if agent is None:
            raise RuntimeError(
                "the roles carry no test_preflight agent: the preflight kind needs an implementing "
                "run with AA_TEST_PREFLIGHT on"
            )
        _check_shell_tools(agent, ledger, role=spec.label)
        return agent, None
    # The integration pass is the roles' `integration` field: the Developer
    # construction under `INTEGRATION_LABEL`; every other role kind is the field named after its role.
    agent = getattr(roles, "integration" if integration else spec.role, None)
    if agent is None:
        raise RuntimeError(
            f"no agent was built for {'the integration pass' if integration else 'role ' + repr(spec.role)}"
        )
    if (integration or spec.role == DEVELOPER_ROLE) and settings.implement_code:
        _check_shell_tools(agent, ledger, role=spec.label)
    # The Architect's detail segments fan out on the roles' per-segment factory, in-process inside
    # this container; every other kind has none.
    segment_factory = None
    if spec.kind == KIND_ROLE and spec.role == "architect_design":
        segment_factory = getattr(roles, "architect_segment_factory", None)
    return agent, segment_factory


def build_agent(
    spec: AgentSpec,
    settings: Settings,
    tools: list[Any],
    ledger: RunLedger,
    *,
    roles_builder: Callable[..., Any] = build_roles,
    researcher_builder: Callable[..., Callable[[int, int], Any]] = researcher_factory_for,
    sandbox_factory: Callable[[Settings], Any] = _local_sandbox,
    broker_dir: Path | None = None,
) -> Any:
    """`build_agent_and_factory`'s agent alone, for a caller that needs no segment factory."""
    agent, _ = build_agent_and_factory(
        spec,
        settings,
        tools,
        ledger,
        roles_builder=roles_builder,
        researcher_builder=researcher_builder,
        sandbox_factory=sandbox_factory,
        broker_dir=broker_dir,
    )
    return agent


#: The one sentence a role hears when its final turn came back with neither its output model nor
#: text. Sent on the same conversation.
EMPTY_TURN_REASK = "Your last turn was empty. Call the `{model}` tool now with your findings."
#: The sentence for a turn that spoke but did not call the output tool. A turn without the model is
#: a turn that stopped early, never a finished stage.
TEXT_TURN_REASK = (
    "Your last turn ended without calling the `{model}` tool. If work remains, continue it now and "
    "call `{model}` when finished; otherwise call `{model}` now with your findings."
)
#: How many re-asks one invocation may spend. Two: the first is the sentence above, the second
#: catches a role that spent its re-ask on more work and still forgot the tool. The loop stops early
#: after a re-ask that came back `content_filtered` on top of a `content_filtered` turn - a further
#: ask is filtered too.
MAX_REASKS: int = project_config.default("retry.max_reasks")
#: The trace event (`node: agent`) that records one re-ask, so the trace and `usage.json`'s
#: model-call count explain each other. It is written *after* the second
#: call and carries its outcome: `stop_reason` (the re-asked turn's), `rescued`, `reask_stop_reason`,
#: `reask_output_tokens` and, when the re-ask raised, `error`; also `had_text` (the
#: re-asked turn carried text), `reask_round` (1-based) and `reask_had_text` (the answer carried text
#: and no model) - and `rescued` means the model came. `agent.messages` is left exactly as the SDK
#: keeps it.
REASK_PHASE = "reask"
#: The trace event written when a turn's text carried the model's JSON and no re-ask was needed
#: the gate's second chance, taken inside the container.
TEXT_PARSED_PHASE = "text_parsed"
#: How much of a text-only turn the failure quotes.
TEXT_ONLY_CHARS = 120
CONTENT_FILTERED = "content_filtered"


def _stop_reason(result: Any) -> str | None:
    """`AgentResult.stop_reason` when it is a string (`end_turn`, `tool_use`, `content_filtered`, ...)."""
    value = getattr(result, "stop_reason", None)
    return value if isinstance(value, str) else None


def _output_tokens(agent: Any) -> int | None:
    """The agent's accumulated `outputTokens`, or None when the SDK shape is not there."""
    try:
        value = agent.event_loop_metrics.accumulated_usage.get("outputTokens")
    except Exception:  # noqa: BLE001 - a record, not a result; the shape may differ
        return None
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _stop_suffix(stop_reason: str | None, reask_stop_reasons: Sequence[str | None]) -> str:
    """` (stop reason a; re-ask b)` after one round, ` (stop reason a; re-asks b, c)` after two, when
    any of them is known - so the failure explains itself; else empty."""
    if stop_reason is None and all(r is None for r in reask_stop_reasons):
        return ""
    named = ", ".join(r or "unknown" for r in reask_stop_reasons)
    label = "re-ask" if len(reask_stop_reasons) == 1 else "re-asks"
    return f" (stop reason {stop_reason or 'unknown'}; {label} {named})"


def _text_only_suffix(text: str) -> str:
    """` — text only: "<the first TEXT_ONLY_CHARS characters>"` when the last turn spoke; else empty."""
    if not text:
        return ""
    head = text if len(text) <= TEXT_ONLY_CHARS else text[:TEXT_ONLY_CHARS] + "…"
    return f' — text only: "{head}"'


def _parse_text(expected: type[BaseModel], text: str) -> BaseModel | None:
    """The model when `text` carries its JSON (the first object `extract_json_object` finds that
    validates), else None. The gate's second chance (`nodes.base.payload_of` + the gate's parser),
    taken here so a role that wrote its report as text is done without another paid call.
    """
    if not text:
        return None

    def validates(data: dict[str, Any]) -> bool:
        try:
            expected.model_validate(data)
        except Exception:  # noqa: BLE001 - not this object; the next brace may be
            return False
        return True

    found = extract_json_object(text, validates)
    return expected.model_validate(found) if found is not None else None


async def _reask_until(
    agent: Any, spec: AgentSpec, expected: type[BaseModel], ledger: RunLedger, first: Any
) -> tuple[Any, str, str]:
    """Re-ask on the same conversation until the model comes, `MAX_REASKS` rounds at most, every
    round on the record whatever happens.

    Returns `(artifact, text, failure suffix)`: `artifact` the model (or None), `text` the last turn's
    text, and the suffix the failure carries - the stop reasons, then the text-only quote. Each round's
    `agent`/`reask` event is written in a `finally`, so a re-ask that raises still leaves
    `{"rescued": false, "error": ...}` behind before the exception becomes the role's failure.
    `reask_output_tokens` is the growth of the agent's accumulated output tokens over that call - 0 on
    a filtered re-ask - or None when the agent has no usage to read. The loop stops early after a
    `content_filtered` re-ask of a `content_filtered` turn (see `MAX_REASKS`).
    """
    result = first
    text = _message_text(first)
    artifact: Any = None
    reask_stop_reasons: list[str | None] = []
    first_stop = _stop_reason(first)
    for round_number in range(1, MAX_REASKS + 1):
        turn_stop = _stop_reason(result)
        had_text = bool(text)
        prompt = (TEXT_TURN_REASK if had_text else EMPTY_TURN_REASK).format(model=expected.__name__)
        tokens_before = _output_tokens(agent)
        event: dict[str, Any] = {
            "node": "agent",
            "phase": REASK_PHASE,
            "role": spec.label,
            "model": expected.__name__,
            "stop_reason": turn_stop,
            "had_text": had_text,
            "reask_round": round_number,
            "rescued": False,
            "reask_had_text": False,
            "reask_stop_reason": None,
            "reask_output_tokens": None,
        }
        try:
            result = await agent.invoke_async(prompt, invocation_state={})
            artifact = getattr(result, "structured_output", None)
            text = _message_text(result)
            if not isinstance(artifact, expected):
                artifact = _parse_text(expected, text)
                if artifact is not None:
                    log_audit_event(
                        ledger,
                        {
                            "node": "agent",
                            "phase": TEXT_PARSED_PHASE,
                            "role": spec.label,
                            "model": expected.__name__,
                            "stop_reason": _stop_reason(result),
                            "reask_round": round_number,
                        },
                    )
            event["rescued"] = isinstance(artifact, expected)
            event["reask_had_text"] = bool(text) and not event["rescued"]
            event["reask_stop_reason"] = _stop_reason(result)
        except Exception as exc:
            event["error"] = describe_failure(exc)
            raise
        finally:
            tokens_after = _output_tokens(agent)
            if tokens_before is not None and tokens_after is not None:
                event["reask_output_tokens"] = max(tokens_after - tokens_before, 0)
            log_audit_event(ledger, event)
        reask_stop_reasons.append(event["reask_stop_reason"])
        if event["rescued"]:
            return artifact, text, ""
        if turn_stop == CONTENT_FILTERED and event["reask_stop_reason"] == CONTENT_FILTERED:
            break
    return None, text, _stop_suffix(first_stop, reask_stop_reasons) + _text_only_suffix(text)


def _expected_model(spec: AgentSpec) -> type[BaseModel]:
    if spec.kind == KIND_RESEARCHER:
        return ResearchDigest
    if spec.kind == KIND_PREFLIGHT:
        return PreflightReport
    if spec.kind == KIND_CHILD:
        return TaskPlan
    if is_integration(spec):
        return INTEGRATION_OUTPUT_MODEL
    try:
        return ROLE_OUTPUT_MODELS[spec.role]
    except KeyError:
        raise RuntimeError(f"no output model for role {spec.role!r}") from None


def _message_text(result: Any) -> str:
    message = getattr(result, "message", None)
    content = message.get("content", []) if isinstance(message, dict) else []
    return "".join(
        str(block["text"]) for block in content if isinstance(block, dict) and "text" in block
    )


async def author(
    agent: Any,
    spec: AgentSpec,
    task: Sequence[Mapping[str, Any]],
    settings: Settings,
    ledger: RunLedger,
    *,
    agent_factory: Callable[[int], Any] | None = None,
) -> AgentOutput:
    """Run the agent once, the way its node runs it on the host, and shape the result.

    The Architect and a Developer (single or child) author in segments when `segment_authoring` is on -
    `author_in_segments` with `DESIGN_SEGMENTS`/`PLAN_SEGMENTS` and the requirement briefs from the
    stash, exactly `SegmentedAuthor`'s and `DevPool._authored`'s call; every other kind is one
    `invoke_async`. A single-invoke turn that ends without the expected model is not done, whether or
    not it spoke: text carrying the model's JSON is the artifact (`_parse_text`,
    one `agent`/`text_parsed` event); anything else is re-asked on the same conversation
    (`_reask_until`: `EMPTY_TURN_REASK` or `TEXT_TURN_REASK`, `MAX_REASKS` rounds, one `agent`/`reask`
    event each) before it is the failure `the agent returned no <Model>` with the stop reasons in
    parentheses when the agent reports them and the text quoted when the last turn spoke. `ok` is
    never returned without an artifact; `text` travels beside the failure for the host's diagnosis.
    """
    expected = _expected_model(spec)
    suffix = ""
    text = ""
    segments = None
    if settings.segment_authoring:
        # The integration pass authors a report, not a plan: one `invoke_async`, never segments.
        if spec.kind == KIND_CHILD or (
            spec.kind == KIND_ROLE and spec.role == DEVELOPER_ROLE and not is_integration(spec)
        ):
            segments = PLAN_SEGMENTS
        elif spec.kind == KIND_ROLE and spec.role == "architect_design":
            segments = DESIGN_SEGMENTS
    if segments is not None:
        # The design fans its detail batches out (width `Settings.segment_width`, one Architect per
        # in-flight segment from `agent_factory`); the plan side runs at width 1 with no factory — the
        # same two choices `SegmentedAuthor` makes on the host.
        design = segments is DESIGN_SEGMENTS
        artifact: Any = await author_in_segments(
            agent,
            segments,
            list(task),
            briefs=stashed_requirements(ledger),
            ledger=ledger,
            settings=settings,
            width=settings.segment_width if design else 1,
            agent_factory=agent_factory if design else None,
        )
    else:
        result = await agent.invoke_async(list(task), invocation_state={})
        artifact = getattr(result, "structured_output", None)
        text = _message_text(result)
        if not isinstance(artifact, expected):
            parsed = _parse_text(expected, text)
            if parsed is not None:
                artifact = parsed
                log_audit_event(
                    ledger,
                    {
                        "node": "agent",
                        "phase": TEXT_PARSED_PHASE,
                        "role": spec.label,
                        "model": expected.__name__,
                        "stop_reason": _stop_reason(result),
                    },
                )
            else:
                # Neither the output tool nor its JSON. Re-asked on the same conversation
                # (Strands keeps the messages; nothing here edits them), on the record with the stop
                # reasons; never a forced `tool_choice` (the model rejects it).
                artifact, text, suffix = await _reask_until(agent, spec, expected, ledger, result)
    if isinstance(artifact, expected):
        return AgentOutput(
            ok=True, model=expected.__name__, artifact=artifact.model_dump(mode="json")
        )
    return AgentOutput(
        ok=False,
        model=expected.__name__,
        failure=f"the agent returned no {expected.__name__}{suffix}",
        text=text,
        failure_record={"class": CLASS_VALIDATION, "error_name": NO_ARTIFACT, "status_code": None},
    )


def usage_report(ledger: RunLedger, agent: Any, instances: Sequence[Any] = ()) -> dict[str, Any]:
    """What the container spent, for the host to fold: the local ledger's three per-role tables and the
    agent's own accumulated usage (the figure `dev_pool._child_usage` and
    `research_dispatch._researcher_usage` read off an in-process agent)."""
    agent_usage: dict[str, int] = {}
    for one in (agent, *instances):
        accumulated = getattr(getattr(one, "event_loop_metrics", None), "accumulated_usage", None)
        try:
            counts = usage_counts(accumulated) or {}
        except Exception:  # noqa: BLE001 - a missing figure is an empty one, never a lost artifact
            counts = {}
        for key, value in counts.items():
            agent_usage[key] = agent_usage.get(key, 0) + value
    return {
        "usage_by_role": dict(ledger.get(USAGE_KEY) or {}),
        "activity_by_role": dict(ledger.get(ACTIVITY_KEY) or {}),
        "context_by_role": dict(ledger.get(CONTEXT_KEY) or {}),
        "agent_usage": agent_usage,
    }


@contextlib.contextmanager
def observed_launch(
    environ: Mapping[str, str], spec: AgentSpec, settings: Settings, run_id: str
) -> Iterator[None]:
    """Run one launch observed. Never raises.

    When the settings' `observability_detail` is not `off` and `observability_enabled(environ)`:
    configure the exporters for this process (a no-op under ADOT or without an endpoint), install the
    sinks at that detail with this launch's attributes (role, kind, story, job, attempt, the run id and
    the invocation id - `AA_INVOCATION_ID`, else the run id), and run the body under one `aa.launch`
    span - or under the span already current (the AgentCore agent server's), never a second one.
    Otherwise the sinks of a previous launch in this process are removed and the body runs unobserved.
    A failure anywhere in that setup is one stderr line; the launch itself is never the observer's to
    fail.
    """
    detail = str(getattr(settings, "observability_detail", observability.DETAIL_DETAILED))
    invocation_id = str(environ.get(INVOCATION_ID_ENV) or "").strip() or run_id
    with contextlib.ExitStack() as stack:
        try:
            if detail != observability.DETAIL_OFF and observability.observability_enabled(environ):
                observability.configure_exporters(environ, service_name=f"aa.{spec.role}")
                attributes = observability.launch_attributes(
                    invocation_id=invocation_id,
                    run_id=run_id,
                    role=spec.role,
                    kind=spec.kind,
                    story=spec.story,
                    job=spec.job,
                    attempt=spec.attempt,
                )
                observability.install_sinks(environ, detail=detail, attributes=attributes)
                stack.enter_context(
                    observability.with_launch_span(
                        observability.LAUNCH_SPAN_NAME,
                        attributes,
                        session_id=invocation_id,
                        reuse_current=True,
                    )
                )
            else:
                observability.uninstall_sinks()
        except Exception as exc:  # noqa: BLE001 - an observer's failure, never the run's
            print(
                f"agent_main: observability not installed - {describe_failure(exc)}; "
                "the launch runs unobserved",
                file=sys.stderr,
            )
        yield


def _publish_preflight_cases(
    agent_dir: Path, inp: AgentInput, workspace: Path, ledger: RunLedger, started: float
) -> None:
    """Publish the report files this preflight session's build wrote, parsed here with
    the product's parser - the tree may be the session's own and gone before the orchestrating side
    reads anything - and left beside `output.json` (`baseline_cases.json`), with one
    `test_preflight`/`cases_published` event. After a failed agent too: the files are the
    measurement. Never raises."""
    try:
        published = publish_cases(
            agent_dir,
            workspace,
            toolchain_for(inp.settings.toolchain),
            newer_than=started - 1.0,
        )
        log_audit_event(
            ledger,
            {
                "node": TEST_PREFLIGHT_NODE,
                "phase": PHASE_CASES_PUBLISHED,
                "role": inp.spec.label,
                **published,
            },
        )
    except Exception as exc:  # noqa: BLE001 - the launch's output is not this step's to lose
        print(f"agent_main: preflight cases not published - {exc}", file=sys.stderr)


def run_agent(
    agent_dir: Path,
    *,
    env: Mapping[str, str] | None = None,
    workspace: Path | None = None,
    shared: Path | None = None,
    roles_builder: Callable[..., Any] = build_roles,
    researcher_builder: Callable[..., Callable[[int, int], Any]] = researcher_factory_for,
    client_factory: Callable[[Settings, Mapping[str, str]], Any] = lorekeeper_client,
    sandbox_factory: Callable[[Settings], Any] = _local_sandbox,
    container_workspace: str | Path = SANDBOX_WORKING_DIR,
    home: Path | None = None,
    estate_run: Callable[..., Any] | None = None,
) -> AgentOutput:
    """One launch, start to finish; never raises - every failure is an `output.json` with `ok: false`.

    `container_workspace` is the sandbox's working directory a building kind is checked against
    (`check_workspace_mapping`); the default is the product's `/workspace`. `home` is the
    session's home directory a building kind's Maven snapshot is prepared against
    (`prepare_maven_snapshot`); the default is `environ`'s `HOME`, else the process's. `estate_run`
    starts the installs of the estate's libraries (`prepare_estate_libraries`); the default is
    the process launcher."""
    environ = dict(os.environ if env is None else env)
    session_home = home if home is not None else Path(environ.get("HOME") or Path.home())
    agent: Any = None
    instances: list[Any] = []  # the per-segment Architects this launch built, for `usage_report`
    ledger: RunLedger = {}
    role_label = "unknown"
    listed = False  # did the Lorekeeper client advertise its tools before anything failed?
    started = time.time()
    inp: AgentInput | None = None
    session_sandbox = sandbox_factory
    try:
        inp = read_agent_input(agent_dir)
        role_label = inp.spec.label
        task: Any = inp.task
        ledger = local_ledger(agent_dir, inp.ledger_stash, workspace=workspace, shared=shared)
        # Everything from here on is observed - the sinks, the launch span.
        stack = contextlib.ExitStack()
        stack.enter_context(observed_launch(environ, inp.spec, inp.settings, str(ledger["run_id"])))
        with stack:
            check_workspace_mapping(inp.spec, workspace, container_workspace)
            if _builds(inp.spec):
                toolchain = toolchain_for(inp.settings.toolchain)
                if toolchain.name == MAVEN.name:
                    # A building kind's Maven reads the run's snapshot as its tail, set in this
                    # process before the client opens; a no-op when the cache is the session's own `.m2`.
                    prepare_maven_snapshot(
                        inp.settings, environ, session_home, ledger=ledger, role=role_label
                    )
                    # Then the estate's libraries, from source, before the session's first build.
                    # The preflight session finds the build's overrides, so it installs nothing:
                    # the libraries build under the recipe it is about to publish. A failed
                    # install is recorded and the session builds against the snapshot.
                    if inp.spec.kind != KIND_PREFLIGHT:
                        installed: dict[str, str] = {}
                        prepare_estate_libraries(
                            inp.settings,
                            workspace,
                            shared,
                            ledger=ledger,
                            run=estate_run,
                            outcome=installed,
                        )
                        # A repository cloned later is prepared when its clone lands.
                        session_sandbox = functools.partial(
                            _watched_sandbox,
                            sandbox_factory,
                            workspace=workspace,
                            shared=shared,
                            ledger=ledger,
                            run=estate_run,
                            outcome=installed,
                        )
                else:
                    # No snapshot under Node - said in the event's place - and Node 24 first on
                    # the PATH every `sh -c` of the session inherits, before the sandbox is built.
                    prepare_node_session(toolchain, environ, ledger=ledger, role=role_label)
            client = client_factory(inp.settings, server_environment_for(environ))
            with client:
                tools = list(client.list_tools_sync())
                listed = True
                record_mcp_status(
                    ledger,
                    role_label,
                    {LOREKEEPER_SERVER: _server_state("connected", len(tools), None)},
                )
                agent, segment_factory = build_agent_and_factory(
                    inp.spec,
                    inp.settings,
                    tools,
                    ledger,
                    roles_builder=roles_builder,
                    researcher_builder=researcher_builder,
                    sandbox_factory=session_sandbox,
                    broker_dir=agent_dir / RESEARCH_DIR,
                )
                remembering: Callable[[int], Any] | None = None
                if segment_factory is not None:
                    outer = segment_factory

                    def remembering(number: int) -> Any:
                        built = outer(number)
                        instances.append(built)
                        return built

                output = asyncio.run(
                    author(agent, inp.spec, task, inp.settings, ledger, agent_factory=remembering)
                )
    except WorkspaceNotMapped as exc:
        # Refused before the server was asked for anything - its status is not the cause.
        output = AgentOutput(
            ok=False, failure=describe_failure(exc), failure_record=failure_record(exc)
        )
    except Exception as exc:  # noqa: BLE001 - the failure travels in output.json, not a traceback
        failure = describe_failure(exc)
        if not listed:
            # The server never advertised: the failure is the server's, on the record.
            record_mcp_status(
                ledger, role_label, {LOREKEEPER_SERVER: _server_state("failed", 0, failure)}
            )
        # The failure's class beside its words, so the host need not read names in text.
        output = AgentOutput(ok=False, failure=failure, failure_record=failure_record(exc))
    if inp is not None and inp.spec.kind == KIND_PREFLIGHT and workspace is not None:
        _publish_preflight_cases(agent_dir, inp, workspace, ledger, started)
    try:
        (agent_dir / USAGE_FILE).write_text(
            json.dumps(usage_report(ledger, agent, instances), indent=2, default=str),
            encoding="utf-8",
        )
    except OSError:
        pass
    try:
        write_agent_output(agent_dir, output)
    except OSError as exc:
        print(f"agent_main: cannot write output: {exc}", file=sys.stderr)
    return output


def _absolute_path(text: str) -> Path:
    """An argparse `type` for a mount argument: absolute, or a usage error (exit 2)."""
    path = Path(text)
    if not path.is_absolute():
        raise argparse.ArgumentTypeError(f"{text!r} is not an absolute path")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="autonomous_agent.agent_main")
    parser.add_argument("--agent-dir", required=True, type=Path)
    # On one shared file system every
    # path is a directory under `/mnt/aa/runs/<run>/`, so `container_mounts`' `os.path.ismount` probe
    # says nothing; the agent server spells the mounts instead. Either argument given means the
    # caller is spelling them, and the one it leaves out is "no such mount" rather than a probe.
    parser.add_argument(
        "--workspace",
        type=_absolute_path,
        default=None,
        help="the workspace directory (absolute; replaces the /workspace mount probe)",
    )
    parser.add_argument(
        "--shared",
        type=_absolute_path,
        default=None,
        help="the run's shared directory (absolute; replaces the /shared mount probe)",
    )
    args = parser.parse_args(argv)
    if args.workspace is None and args.shared is None:
        workspace, shared = container_mounts()
    else:
        workspace, shared = args.workspace, args.shared
    output = run_agent(args.agent_dir, workspace=workspace, shared=shared)
    return 0 if output.ok else 1


if __name__ == "__main__":  # pragma: no cover - the container's entry
    sys.exit(main())
