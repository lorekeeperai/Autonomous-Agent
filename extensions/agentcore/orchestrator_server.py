"""The orchestrator runtime's server: what `aa_orchestrator` runs under `opentelemetry-instrument`.

**The invocation id is the session id.** The platform assigns every request a `runtimeSessionId`
(`context.session_id`; the client mints it) and that id names the flow, its `invocations/<id>/`
directory and every answer this module gives; a payload `invocation_id` must match it or is refused.
`run` and `abx` start a flow and answer at once - `{"invocation_id", "run_id", "status": "accepted"}` -
while the work continues on a worker thread under the app's async task (the 15-minute synchronous cap
never binds); `status`, `report` and `list` read
`invocations/<id>/state.json` through `invocation_state.InvocationState`, so any orchestrator session
answers, the one that started the flow included; `cancel` cancels the live asyncio task when this
session holds it and sweeps the dispatcher's sessions; `publish_config` writes a type's configuration
directory under the admin mount atomically and answers its digest; `list_runs` names the run
directories; `publish_m2_chunk` / `publish_m2_finish` receive the operator's Maven snapshot in chunks
and install it under `m2/` with `current` re-pointed (`m2_snapshot`); `/ping` is `HealthyBusy` while
a flow runs.

**A `run` flow**, on its thread: `preflight` (the settings merged - image `Settings.from_env` ->
`/mnt/aa-config/orchestrator/settings.json` -> the overrides, then the orchestrator's own values
forced: `agent_backend=agentcore`, `runs_dir`, `artifacts_dir` under the run, `maven_cache_dir`,
`contained_roles` - the declared budget against `AA_AGENTCORE_MAX_LIFETIME_S - LIFETIME_MARGIN_S`
(`failed`/`budget_over_lifetime` when over), then the injected `preflight` callable), `running`
(`ledger.new_run`, the Lorekeeper client as `cli._grounded` opens it, `build_roles` with an explicit
`AgentCoreDispatcher` carrying the invocation id and the overrides, `cli.run_pipeline` on its own event
loop so `cancel` can reach the task), then `completed` with `status.md` as the report, `failed` with
`HALT.md`'s reason, or `cancelled`. The stage follows the trace (`STAGE_ORDER`, through a trace sink)
and the dispatcher's `container` events are mirrored into `launches`. **An `abx` flow** builds the
harness namespace (`overrides.harness_args`, `arm`, `tasks`, `backend=agentcore`, `runs_dir`) and calls
`run_task(args, task, report_path)` per task - `autonomous_agent.harness.arm_run.run_task_for_agentcore`
by default, imported lazily - with `args.arm_observer` (`progress.ArmProgress`)
so the arms' `state.json` cells move as the trials start and finish, and `report` answers
a partial table while an `abx` flow is `running`. Stage transitions are also memory events under one
actor per invocation when `AA_AGENTCORE_MEMORY_ID` is set, and what `status` summarises when
`state.json` is missing.

Threads, not asyncio, for the worker: the pipeline owns its loop. Every fake the suite drives enters
through keyword arguments of `register_handlers`/`handle_invocation`; the module never touches AWS on
its own.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import dataclasses
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, MutableMapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from autonomous_agent import cli, project_config
from autonomous_agent.activity import register_trace_sink, unregister_trace_sink, usage_by_role
from autonomous_agent.agent_protocol import OPERATOR_FILE, SETTINGS_FILE
from autonomous_agent.arm_provider import provider_region
from autonomous_agent.config import TOOLCHAIN_ENV, Settings
from autonomous_agent.corpus_registry import registry as corpus_registry
from autonomous_agent.harness import harness_config
from autonomous_agent.harness.arm_cache import ARM_CACHE_BASELINE_ENV
from autonomous_agent.harness.corpus import CORPUS_CACHE_ENV, ensure_corpus, get_corpus
from autonomous_agent.harness.run_stopped import verdict_text
from autonomous_agent.ledger import new_run
from autonomous_agent.model_probe import (
    probe_requests_with_factory,
    probe_with_factory,
    requests_refusal,
)
from autonomous_agent.model_probe import refusal as model_probe_refusal
from autonomous_agent.nodes.contained import CONTAINER_NODE
from autonomous_agent.nodes.integration import INTEGRATION_NODE
from autonomous_agent.nodes.terminal import (
    HALT_DOCUMENT,
    PIPELINE_ERROR,
    RUN_CANCELLED,
    STATUS_DOCUMENT,
    halt_reason_written,
)
from autonomous_agent.roles.factory import build_roles
from autonomous_agent.triggers.base import Seed
from extensions.agentcore import efs, m2_snapshot, memory, observability
from extensions.agentcore import overrides as overrides_module
from extensions.agentcore.constants import (
    ACTION_ABX,
    ACTION_ARM,
    ACTION_CANCEL,
    ACTION_LIST,
    ACTION_PUBLISH_CONFIG,
    ACTION_PUBLISH_CORPUS_CHUNK,
    ACTION_PUBLISH_CORPUS_FINISH,
    ACTION_PUBLISH_M2_CHUNK,
    ACTION_PUBLISH_M2_FINISH,
    ACTION_REPORT,
    ACTION_RUN,
    ACTION_STATUS,
    ACTION_UNPUBLISH_CORPUS,
    ACTIONS,
    BACKEND_AGENTCORE,
    CORPUS_REGISTRATION_KEY,
    CORPUS_REGISTRY_DIRNAME,
    LIFETIME_MARGIN_S,
    MAX_LIFETIME_ENV,
    MAX_LIFETIME_S,
    MEMORY_ID_ENV,
    REGION_ENV,
    RUNTIMES,
    STATE_ACCEPTED,
    STATE_CANCELLED,
    STATE_COMPLETED,
    STATE_FAILED,
    STATE_PREFLIGHT,
    STATE_RUNNING,
    runtime_arn_env,
)
from extensions.agentcore.constants import tunable as constants_tunable
from extensions.agentcore.dispatcher import AgentCoreDispatcher
from extensions.agentcore.invocation_state import (
    LAUNCH_LIVE,
    LAUNCH_TERMINAL,
    InvocationState,
)
from extensions.agentcore.progress import (
    ArmProgress,
    journalled_trials,
    partial_report_text,
    terminal_arm_cells,
)
from extensions.agentcore.runtime_app import (
    PING_HEALTHY,
    PING_HEALTHY_BUSY,
    AppLike,
    build_app,
    ping_result,
)

#: The actions beside `constants.ACTIONS` (the orchestrator's own, no client subcommand): the run
#: directories on the shared file system, and the two the Maven snapshot arrives through.
ACTION_LIST_RUNS = "list_runs"
ALL_ACTIONS: tuple[str, ...] = (
    *ACTIONS,
    ACTION_LIST_RUNS,
    ACTION_PUBLISH_M2_CHUNK,
    ACTION_PUBLISH_M2_FINISH,
    ACTION_PUBLISH_CORPUS_CHUNK,
    ACTION_PUBLISH_CORPUS_FINISH,
    ACTION_UNPUBLISH_CORPUS,
)
#: `status`'s `state` when no `state.json` exists for the id.
STATE_UNKNOWN = "unknown"
#: A `run`/`abx` answer that did not start a flow (the client reads `error` first, then this).
STATUS_ACCEPTED = "accepted"
STATUS_REFUSED = "refused"
#: The role label the orchestrator records under (its memory actor, its span attributes) and the
#: runtime type whose configuration directory it reads.
ORCHESTRATOR_LABEL = "orchestrator"
ORCHESTRATOR_RUNTIME = "orchestrator"
#: The fourth source word in `settings_sources`, beside `overrides.SOURCE_*`: a value the orchestrator
#: fixes for every flow because the shared file system, not the operator, decides it.
SOURCE_ORCHESTRATOR = "orchestrator"
#: The `Settings` fields the orchestrator forces.
FORCED_SETTINGS: tuple[str, ...] = (
    "agent_backend",
    "runs_dir",
    "artifacts_dir",
    "maven_cache_dir",
    "contained_roles",
)
#: Directories under `efs.EFS_ROOT` this module writes to, by `efs.LAYOUT`'s names.
MAVEN_CACHE_DIR = "m2"
REPORTS_DIR = "reports"
ARTIFACTS_DIR = "artifacts"
#: The report name of a run of registered tasks (`autonomous_agent.harness.arm_run.REPORT_NAME`),
#: read from the same key so the heavy module is imported only by an `abx` request.
ABX_REPORT_NAME: str = harness_config.default("report_name")
#: The report name of an arm run from a typed prompt (`autonomous_agent.harness.adhoc_arm.REPORT_NAME`).
ADHOC_REPORT_NAME = "ARM_REPORT.md"
#: The halt reasons this module writes itself (the pipeline's own come from `HALT.md`).
HALT_BUDGET = "budget_over_lifetime"
HALT_PREFLIGHT = "preflight_refused"
HALT_SETTINGS = "settings_refused"
HALT_HARNESS_UNAVAILABLE = "harness_unavailable"
HALT_CORPUS = "corpus_unavailable"
HALT_HARNESS_EXIT = "harness_exit_{code}"
HALT_HARNESS_ERROR = "harness_error"
HALT_ORCHESTRATOR_ERROR = "orchestrator_error"
#: The graph's nodes in run order (`graph.build_graph`'s `add_node` lines): `stage` is the furthest
#: one the trace has named.
STAGE_ORDER: tuple[str, ...] = (
    "business",
    "req_gate",
    "architect_design",
    "design_gate",
    "developer",
    "task_gate",
    INTEGRATION_NODE,
    "run_report",
    "escalate",
)
#: The span and the app task a flow opens; the memory blob kind of a stage event.
SPAN_NAME = "aa.flow"
TASK_NAME = "aa.flow"
STAGE_EVENT_KIND = "stage"
#: How long `cancel` waits for the worker to unwind before answering with whatever state it reached.
CANCEL_JOIN_S: float = constants_tunable("cancel_join_s")
#: `Seed.source` of a flow started here.
SEED_SOURCE = "agentcore"

Clock = Callable[[], float]
RunPipeline = Callable[..., Any]
RunTask = Callable[[argparse.Namespace, Any, Path], int]
DispatcherFactory = Callable[..., Any]
Preflight = Callable[..., Any]
EnsureCorpus = Callable[[Any, Mapping[str, str]], Path]
RolesBuilder = Callable[..., Any]
Grounded = Callable[[Settings, Callable[[list[Any]], None]], None]
MemoryClientFactory = Callable[[str | None], memory.MemoryClientLike]
#: Region -> a Bedrock control-plane client (`list_inference_profiles`).
BedrockClientFactory = Callable[[str], Any]


def default_bedrock_client(region: str) -> Any:
    """boto3's `bedrock` client in `region` - the model-id probe's production default."""
    import boto3

    return boto3.client("bedrock", region_name=region)


def default_bedrock_runtime_client(region: str) -> Any:
    """boto3's `bedrock-runtime` client in `region` - the request probe's default."""
    import boto3

    return boto3.client("bedrock-runtime", region_name=region)


class HarnessUnavailable(RuntimeError):
    """`autonomous_agent.harness.arm_run.run_task_for_agentcore` is not importable."""


# -- the process's state -----------------------------------------------------------------------------


@dataclass
class Flow:
    """One flow this process started: its thread, the loop and task `cancel` reaches, its dispatcher."""

    invocation_id: str
    kind: str
    run_id: str
    state: InvocationState
    stage_memory: StageMemory | None = None
    thread: threading.Thread | None = None
    loop: asyncio.AbstractEventLoop | None = None
    task: asyncio.Task[Any] | None = None
    dispatcher: Any | None = None
    app_task_id: int | None = None
    cancel_requested: bool = False
    finished: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)
    #: The invocation's validated `env` overrides, held in the process environment
    #: while the flow runs (`invocation_environment`).
    env: Mapping[str, str] = field(default_factory=dict)

    @property
    def running(self) -> bool:
        return not self.finished

    def request_cancel(self) -> bool:
        """Ask the pipeline's task to cancel; `True` when a live task was reached. A request before
        the loop exists is kept and honoured the moment the task is created."""
        with self.lock:
            self.cancel_requested = True
            loop, task = self.loop, self.task
        if loop is None or task is None or task.done():
            return False
        try:
            loop.call_soon_threadsafe(task.cancel)
        except RuntimeError:  # the loop closed between the check and the call
            return False
        return True


def process_environment_defaults(
    root: str | Path = efs.EFS_ROOT, *, toolchain: str = "maven"
) -> dict[str, str]:
    """What the orchestrator adds to its environment where nothing names it:
    `AA_CORPUS_CACHE` = `<root>/corpora`, so the in-process harness (`corpus.cache_dir` reads it
    before `LOREKEEPER_CORPUS_DIR`) clones and reads the corpus on the shared file system, not under
    the session's home. `main()` applies it to `os.environ` at process start and both workers again per
    flow (`apply_process_defaults`); `ServerState.environ()` to its copy.

    Also `AA_ARM_CACHE_BASELINE`
    = `<root>/m2/current` when that link resolves to a snapshot holding `m2/repository`
    (`efs.current_snapshot`), so the harness's `describe_baseline` prints `cache baseline:
    snapshot <digest> - ... Maven offline` and records `arm_cache_baseline` unchanged; without a
    snapshot the variable stays unset and the line stays `cache baseline: unset - Maven online`.

    `toolchain` is the corpus's: `maven`, the
    default, is the shape above byte for byte; anything else (`node`) names no snapshot - nothing
    reads a Maven snapshot for it - and sets `AA_TOOLCHAIN` to the word instead, so the `Settings`
    the in-process harness and the sessions build from this environment carry the toolchain."""
    defaults = {CORPUS_CACHE_ENV: str(efs.corpus_cache(root))}
    if toolchain != "maven":
        defaults[TOOLCHAIN_ENV] = toolchain
    elif efs.current_snapshot(root) is not None:
        defaults[ARM_CACHE_BASELINE_ENV] = str(Path(root) / efs.M2_DIR / efs.CURRENT_SNAPSHOT)
    return defaults


def apply_process_defaults(
    root: str | Path = efs.EFS_ROOT, *, toolchain: str = "maven"
) -> dict[str, str]:
    """Write `process_environment_defaults(root, toolchain=toolchain)` into `os.environ` where nothing
    names the key (`setdefault`) and return what was set - `{}` when every key was present.

    `main()` applies the defaults once at process start and `_run_worker`/`_abx_worker` apply them
    again first thing, per flow: the platform starts the instance at deploy time (the `/ping` of
    `READY`), the operator may publish the snapshot later, and the in-process harness reads
    `os.environ` (`describe_baseline` for the `cache baseline:` line, `run_arm_x`'s
    `baseline_dir(os.environ)`), which a value computed only at process start would miss. The
    orchestrator process runs one flow at a time, so the key is per invocation in effect; an operator's
    explicit value is never overwritten. `setdefault` also means a key an earlier flow of this process
    set stays (a snapshot variable `main()` set under the Maven default is inert for a Node flow, which
    reads the snapshot through no path; `AA_TOOLCHAIN` written by a Node flow is superseded for the
    next Maven flow by the harness, which sets the corpus's toolchain itself)."""
    applied: dict[str, str] = {}
    for key, value in process_environment_defaults(root, toolchain=toolchain).items():
        if key not in os.environ:
            os.environ[key] = value
            applied[key] = value
    return applied


@dataclass
class ServerState:
    """What one server process holds: its app, the mounts, the environment, its flows by invocation."""

    app: AppLike
    root: str | Path = efs.EFS_ROOT
    env: Mapping[str, str] | None = None
    clock: Clock = time.time
    flows: dict[str, Flow] = field(default_factory=dict)
    # The orchestrator mounts `aa-shared` and `aa-config-admin` only (the
    # platform allows two EFS access points per runtime), so its own `orchestrator/settings.json` is
    # read through the admin mount - both roots are the admin root.
    config_root: str | Path = efs.CONFIG_ADMIN_ROOT
    config_admin_root: str | Path = efs.CONFIG_ADMIN_ROOT
    # The read-only configuration root the preflight checks for *absence* -
    # `/mnt/aa-config`, never `config_root` (the orchestrator's own, the admin mount).
    readonly_config_root: str | Path = efs.CONFIG_ROOT
    bridge: observability.TraceLogBridge | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def environ(self, *, toolchain: str = "maven") -> dict[str, str]:
        """The process environment (or the injected one) with the orchestrator's defaults - the corpus
        cache under this root, the snapshot or the toolchain word per `toolchain`
        (`process_environment_defaults`) - where the environment names nothing."""
        out = dict(os.environ if self.env is None else self.env)
        for key, value in process_environment_defaults(self.root, toolchain=toolchain).items():
            out.setdefault(key, value)
        return out

    def live_flows(self) -> list[Flow]:
        with self.lock:
            return [flow for flow in self.flows.values() if flow.running]


@dataclass(frozen=True)
class Dependencies:
    """The seams a flow runs through; every one has a production default and a fake in the suite."""

    run_pipeline: RunPipeline = cli.run_pipeline
    run_task: RunTask | None = None
    dispatcher_factory: DispatcherFactory = AgentCoreDispatcher
    preflight: Preflight | None = None
    # `None` is `autonomous_agent.harness.corpus.ensure_corpus` (clone + pin into the shared file system).
    ensure_corpus: EnsureCorpus | None = None
    roles_builder: RolesBuilder = build_roles
    grounded: Grounded = cli._grounded
    memory_client_factory: MemoryClientFactory = memory.Boto3MemoryClient
    # The model-id probe's client, by the orchestrator's region.
    bedrock_client_factory: BedrockClientFactory = default_bedrock_client
    # The request probe's client, asked only under `harness.probe_requests`.
    bedrock_runtime_client_factory: BedrockClientFactory = default_bedrock_runtime_client


# -- the answers --------------------------------------------------------------------------------------


def ping_status(state: ServerState) -> str:
    """`HealthyBusy` while any flow of this process runs, `Healthy` otherwise."""
    return PING_HEALTHY_BUSY if state.live_flows() else PING_HEALTHY


def _error(invocation_id: str | None, message: str, **fields: Any) -> dict[str, Any]:
    return {"invocation_id": invocation_id, "error": message, **fields}


def _refused(invocation_id: str | None, message: str) -> dict[str, Any]:
    """A `run`/`abx` refusal: `error` for the message, `status` so a client reading only that sees it."""
    return _error(invocation_id, message, status=STATUS_REFUSED)


def invocation_id_of(payload: Any, context: Any) -> tuple[str | None, str | None]:
    """`(invocation_id, problem)`: the context's `session_id`, which a payload `invocation_id` must
    equal; the payload's alone when the context carries none; a problem text when neither names one
    or the id could not be a directory name."""
    session = getattr(context, "session_id", None)
    session_id = str(session).strip() if session else ""
    given = payload.get("invocation_id") if isinstance(payload, Mapping) else None
    given_id = str(given).strip() if given else ""
    if session_id and given_id and given_id != session_id:
        return session_id, (
            f"the payload's invocation_id {given_id!r} is not this session's {session_id!r}; address "
            "the session whose id is the invocation id"
        )
    chosen = session_id or given_id
    if not chosen:
        return None, (
            "no invocation id: the request context carries no session id and the payload names none"
        )
    try:
        efs.invocation_dir(chosen)
    except ValueError as exc:
        return chosen, f"invocation id refused: {exc}"
    return chosen, None


def handle_invocation(
    payload: Any,
    context: Any,
    *,
    state: ServerState,
    run_pipeline: RunPipeline = cli.run_pipeline,
    run_task: RunTask | None = None,
    dispatcher_factory: DispatcherFactory = AgentCoreDispatcher,
    preflight: Preflight | None = None,
    ensure_corpus: EnsureCorpus | None = None,
    roles_builder: RolesBuilder = build_roles,
    grounded: Grounded = cli._grounded,
    memory_client_factory: MemoryClientFactory = memory.Boto3MemoryClient,
    bedrock_client_factory: BedrockClientFactory = default_bedrock_client,
    bedrock_runtime_client_factory: BedrockClientFactory = default_bedrock_runtime_client,
) -> dict[str, Any]:
    """The `POST /invocations` handler: one of `ALL_ACTIONS`, every answer carrying `invocation_id`.

    `context` is the SDK's request context; its `session_id` is the invocation id. The keyword
    arguments are the seams (`Dependencies`): `run_pipeline` is the product's, `run_task` the
    harness's (`None` = the lazy default), `dispatcher_factory` builds the backend dispatcher,
    `preflight` is the extra check after the budget one (`None` = none), `ensure_corpus` makes the
    corpus present on the shared file system before the harness (`None` = `corpus.ensure_corpus`),
    `roles_builder`/`grounded`
    are `build_roles`/`cli._grounded`, `memory_client_factory` the memory client by region,
    `bedrock_client_factory` the model-id probe's client by region,
    `bedrock_runtime_client_factory` the request probe's.
    """
    deps = Dependencies(
        run_pipeline=run_pipeline,
        run_task=run_task,
        dispatcher_factory=dispatcher_factory,
        preflight=preflight,
        ensure_corpus=ensure_corpus,
        roles_builder=roles_builder,
        grounded=grounded,
        memory_client_factory=memory_client_factory,
        bedrock_client_factory=bedrock_client_factory,
        bedrock_runtime_client_factory=bedrock_runtime_client_factory,
    )
    invocation_id, problem = invocation_id_of(payload, context)
    if problem is not None:
        return _error(invocation_id, problem)
    assert invocation_id is not None
    action = payload.get("action") if isinstance(payload, Mapping) else None
    if action == ACTION_RUN:
        return start_run(payload, invocation_id, state, deps)
    if action == ACTION_ABX:
        return start_abx(payload, invocation_id, state, deps)
    if action == ACTION_ARM:
        return start_arm(payload, invocation_id, state, deps)
    if action == ACTION_STATUS:
        return status_of(state, invocation_id, deps)
    if action == ACTION_REPORT:
        return report_of(state, invocation_id)
    if action == ACTION_CANCEL:
        return cancel_flow(state, invocation_id)
    if action == ACTION_LIST:
        return list_invocations(state, invocation_id)
    if action == ACTION_PUBLISH_CONFIG:
        return publish_config(payload, invocation_id, state)
    if action == ACTION_LIST_RUNS:
        return list_runs(state, invocation_id)
    if action == ACTION_PUBLISH_M2_CHUNK:
        return publish_m2_chunk(payload, invocation_id, state)
    if action == ACTION_PUBLISH_M2_FINISH:
        return publish_m2_finish(payload, invocation_id, state)
    if action in (ACTION_PUBLISH_CORPUS_CHUNK, ACTION_PUBLISH_CORPUS_FINISH):
        return publish_corpus(action, payload, invocation_id, state)
    if action == ACTION_UNPUBLISH_CORPUS:
        return unpublish_corpus(payload, invocation_id, state)
    return _error(
        invocation_id, f"unknown action {action!r}; the actions are {', '.join(ALL_ACTIONS)}"
    )


def register_handlers(state: ServerState, **deps: Any) -> None:
    """Register the entrypoint and the ping handler on `state.app`; `deps` are
    `handle_invocation`'s keyword seams."""

    @state.app.entrypoint
    def invoke(payload: Any, context: Any = None) -> dict[str, Any]:
        return handle_invocation(payload, context, state=state, **deps)

    @state.app.ping
    def ping() -> Any:
        return ping_result(ping_status(state))


# -- starting a flow ----------------------------------------------------------------------------------


@contextlib.contextmanager
def invocation_environment(
    env: Mapping[str, str], target: MutableMapping[str, str] | None = None
) -> Iterator[None]:
    """An invocation's validated `env` overrides held in `target` (the process environment: what the
    in-process harness and pipeline read) for the length of the block, and what was there before put
    back afterwards, whatever the block did. One environment per
    process: `_open_flow` never starts a flow that carries `env` beside another live flow."""
    held = os.environ if target is None else target
    before = {key: held.get(key) for key in env}
    held.update(env)
    try:
        yield
    finally:
        for key, value in before.items():
            if value is None:
                held.pop(key, None)
            else:
                held[key] = value


# -- the operator's overlay ---------------------------------------------------------------------------


def overlay_path(root: str | Path, invocation_id: str) -> Path:
    """`<root>/invocations/<id>/operator.json`: where an invocation's `overrides.project` is kept."""
    return efs.invocation_dir(invocation_id, root) / OPERATOR_FILE


def flow_environment(
    overrides: overrides_module.Overrides, root: str | Path, invocation_id: str
) -> dict[str, str]:
    """What a flow holds in the process environment: its `env` overrides and, when the launch carried
    the operator's overlay, `AA_CONFIG` on the invocation's copy of it - the one loader then reads it
    for the in-process harness and pipeline (`Settings`, the parser's defaults, the agents' tables)
    and the dispatcher copies it into every session's input. An `env` override of `AA_CONFIG` is the
    operator's explicit word and wins."""
    env = dict(overrides.env)
    if overrides.project:
        env.setdefault(project_config.CONFIG_PATH_ENV, str(overlay_path(root, invocation_id)))
    return env


def _write_overlay(
    flow: Flow, state: ServerState, overrides: overrides_module.Overrides
) -> dict[str, Any] | None:
    """Write the invocation's `operator.json` before its worker starts; a refusal when it cannot be
    written (the flow is then marked failed: it would run on other settings than the launch named).
    """
    if not overrides.project:
        return None
    path = overlay_path(state.root, flow.invocation_id)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(overrides.project, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)
    except OSError as exc:
        reason = f"cannot write the operator's overlay {path}: {type(exc).__name__}: {exc}"
        _fail(flow, HALT_SETTINGS, reason)
        _close(flow, state)
        return _refused(flow.invocation_id, reason)
    return None


@contextlib.contextmanager
def project_overlay_held(project: Mapping[str, Any]) -> Iterator[None]:
    """`AA_CONFIG` on a throwaway copy of `project` for the length of the block: the harness parser
    is built before the flow exists, and its defaults are read under the operator's overlay. An
    empty `project` changes nothing."""
    if not project:
        yield
        return
    with tempfile.TemporaryDirectory(prefix="aa-operator-") as directory:
        path = Path(directory) / OPERATOR_FILE
        path.write_text(json.dumps(project), encoding="utf-8")
        with invocation_environment({project_config.CONFIG_PATH_ENV: str(path)}):
            yield


def env_conflict(
    flows: Mapping[str, Flow], invocation_id: str, env: Mapping[str, str]
) -> str | None:
    """Why a flow cannot start beside the live ones because of `env` overrides, else `None`:
    the process environment is one, so a flow that carries `env` waits for every live flow to end, and
    no flow starts beside a live one that carries `env`. On AgentCore one session is one process and
    one flow, so this refuses nothing there; it keeps a shared process from mixing two flows' values.
    """
    live = [flow for key, flow in flows.items() if key != invocation_id and flow.running]
    if env and live:
        named = ", ".join(f"{overrides_module.SECTION_ENV}.{key}" for key in sorted(env))
        return (
            f"env overrides refused: {named} would be written into the one process environment "
            f"that invocation {live[0].invocation_id} is reading; send them once it has ended, or "
            "in a session of their own"
        )
    holder = next((flow for flow in live if flow.env), None)
    if holder is not None:
        return (
            f"invocation {holder.invocation_id} runs with env overrides "
            f"({', '.join(sorted(holder.env))}) in this process's environment until it ends; a flow "
            "started now would read them - start it once that one has ended, or in a session of its own"
        )
    return None


def _open_flow(
    state: ServerState,
    invocation_id: str,
    kind: str,
    *,
    run_id: str,
    request: Mapping[str, Any],
    deps: Dependencies,
    env: Mapping[str, str] | None = None,
) -> tuple[Flow | None, dict[str, Any] | None]:
    """Reserve the invocation in this process and write `accepted`; a refusal when the session already
    holds a flow (live or ended) or the id was started before (a `state.json` exists), or when `env`
    overrides would be shared with another live flow (`env_conflict`)."""
    environ = state.environ()
    root = Path(state.root)
    stage_memory = _stage_memory(environ, invocation_id, deps)
    invocation = InvocationState(invocation_id, root=root, clock=state.clock, on_write=stage_memory)
    with state.lock:
        held = state.flows.get(invocation_id)
        if held is not None:
            word = "runs" if held.running else "ended"
            return None, _refused(
                invocation_id,
                f"session {invocation_id} already holds a {held.kind} flow that {word}; one session "
                "is one flow - start another under a fresh invocation id",
            )
        if invocation.read() is not None:
            return None, _refused(
                invocation_id,
                f"invocation {invocation_id} was started before ({invocation.path} exists); use a "
                "fresh invocation id",
            )
        conflict = env_conflict(state.flows, invocation_id, env or {})
        if conflict is not None:
            return None, _refused(invocation_id, conflict)
        try:
            efs.ensure_layout(root)
            invocation.start(kind, request)
        except (OSError, ValueError) as exc:
            return None, _refused(invocation_id, f"cannot start the invocation: {exc}")
        flow = Flow(
            invocation_id=invocation_id,
            kind=kind,
            run_id=run_id,
            state=invocation,
            stage_memory=stage_memory,
            env=dict(env or {}),
        )
        state.flows[invocation_id] = flow
    invocation.record_observability(log_groups_from_env(environ), 1)
    if stage_memory is not None:
        invocation.record_memory(stage_memory.record())
    if state.bridge is not None:
        state.bridge.attributes = dict(_flow_attributes(flow))
    flow.app_task_id = state.app.add_async_task(
        TASK_NAME, {"invocation_id": invocation_id, "kind": kind, "run_id": run_id}
    )
    return flow, None


def _start_thread(flow: Flow, target: Callable[[], None]) -> None:
    flow.thread = threading.Thread(target=target, name=f"aa-flow-{flow.kind}", daemon=True)
    flow.thread.start()


def start_run(
    payload: Mapping[str, Any], invocation_id: str, state: ServerState, deps: Dependencies
) -> dict[str, Any]:
    """`{"action": "run", "requirements", "overrides"?}`: parse, write `accepted`, start the worker,
    answer before the pipeline begins. The run id is the invocation id (one directory each side)."""
    requirements = payload.get("requirements")
    if not isinstance(requirements, str) or not requirements.strip():
        return _refused(invocation_id, "run needs requirements: a non-empty prompt")
    try:
        overrides = overrides_module.parse_overrides(payload.get("overrides") or None)
    except ValueError as exc:
        return _refused(invocation_id, f"overrides refused: {exc}")
    flow, refusal = _open_flow(
        state,
        invocation_id,
        ACTION_RUN,
        run_id=invocation_id,
        request={"requirements": requirements, "overrides": overrides.to_json()},
        deps=deps,
        env=flow_environment(overrides, state.root, invocation_id),
    )
    if flow is None:
        assert refusal is not None
        return refusal
    refusal = _write_overlay(flow, state, overrides)
    if refusal is not None:
        return refusal
    _start_thread(flow, lambda: _run_worker(flow, state, deps, requirements, overrides))
    return {"invocation_id": invocation_id, "run_id": flow.run_id, "status": STATUS_ACCEPTED}


def corpus_registry_dir(root: str | Path) -> Path:
    """`<root>/corpora/_registry`: where this orchestrator keeps the registration documents the
    launches carry - `[agentcore.harness] corpus_registry_dir` on the shared mount."""
    return efs.corpus_cache(root) / CORPUS_REGISTRY_DIRNAME


def install_corpus_registration(
    payload: Mapping[str, Any], root: str | Path, corpus_name: Any
) -> str | None:
    """Install the payload's `corpus_registration` in the orchestrator's registry and point this
    process at it (`AA_CORPUS_REGISTRY_DIR`), or return the refusal: a document that does not
    validate (its key named) or one whose name is not the launch's corpus. Written atomically under
    its derived file name; a different document under the same name replaces it and both digests
    are logged. `None` when the payload carries none (a built-in corpus) or it was installed."""
    document = payload.get(CORPUS_REGISTRATION_KEY)
    if document is None:
        return None
    findings = corpus_registry.validate(document)
    if findings:
        return f"{CORPUS_REGISTRATION_KEY} does not validate - {findings[0]}"
    if isinstance(corpus_name, str) and corpus_name.strip() != document["name"]:
        return (
            f"{CORPUS_REGISTRATION_KEY} is the registration of {document['name']!r}, "
            f"not of the corpus {corpus_name.strip()!r}"
        )
    directory = corpus_registry_dir(root)
    env = {corpus_registry.REGISTRY_DIR_ENV: str(directory)}
    try:
        previous = corpus_registry.digest(corpus_registry.load(document["name"], env))
    except KeyError, ValueError:
        previous = None
    digest = corpus_registry.digest(document)
    corpus_registry.write(document, env)
    os.environ[corpus_registry.REGISTRY_DIR_ENV] = str(directory)
    if previous is None:
        print(f"corpus registration {document['name']} installed, digest {digest}", file=sys.stderr)
    elif previous != digest:
        print(
            f"corpus registration {document['name']} replaced: digest {previous} -> {digest}",
            file=sys.stderr,
        )
    return None


def start_arm(
    payload: Mapping[str, Any], invocation_id: str, state: ServerState, deps: Dependencies
) -> dict[str, Any]:
    """`{"action": "arm", "arm", "prompt", "corpus"?, "start_repo"?, "no_gate"?, "overrides"?}`:
    an arm run from a typed prompt. The request is checked here; the flow is
    `start_abx`'s - the same namespace, preflight, worker and `run_task` - over the ad hoc task
    `autonomous_agent.harness.adhoc_arm.prepare` builds, the entry `local_arm_run.py` uses. `start_repo: "auto"`
    is resolved by the harness inside the worker, as on the operator's box."""
    prompt = payload.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        return _refused(invocation_id, "arm needs prompt: the text handed to the arm, not empty")
    start_repo = payload.get("start_repo")
    if start_repo is not None and (not isinstance(start_repo, str) or not start_repo.strip()):
        return _refused(
            invocation_id, "arm: start_repo must be a repository name or 'auto' when given"
        )
    no_gate = payload.get("no_gate", False)
    if not isinstance(no_gate, bool):
        return _refused(invocation_id, "arm: no_gate must be true or false when given")
    return start_abx(
        payload,
        invocation_id,
        state,
        deps,
        adhoc={"prompt": prompt, "start_repo": start_repo, "no_gate": no_gate},
    )


def start_abx(
    payload: Mapping[str, Any],
    invocation_id: str,
    state: ServerState,
    deps: Dependencies,
    *,
    adhoc: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """`{"action": "abx", "arm", "tasks", "corpus"?, "overrides"?, "expected_m2_digest"?}`: the
    harness namespace from the parser's defaults, the `harness` overrides, the arms and the tasks, with
    `backend=agentcore` and the EFS `runs_dir` forced; then the worker calls `run_task` per task.
    `expected_m2_digest` is the client's local snapshot digest: the preflight's
    `maven_snapshot` check refuses a `current` snapshot whose digest differs, and the harness's own
    preflight inside this process is handed the same value (`args.expected_m2_digest`). `corpus`
    is the registered corpus the tasks are written
    against: the payload's wins, else `harness.corpus`, else the configured default; the worker resolves the
    name (an unknown one fails the flow `corpus_unavailable`) and its toolchain decides the preflight's
    `maven_snapshot` check and the process defaults."""
    # `adhoc` is `start_arm`'s request - the task is built from its prompt, `tasks` is not read.
    name = ACTION_ABX if adhoc is None else ACTION_ARM
    arm = payload.get("arm")
    tasks: Any = payload.get("tasks") if adhoc is None else []
    if not isinstance(arm, str) or not arm.strip():
        return _refused(invocation_id, f"{name} needs arm: a '+'-joined selection such as A+B+X")
    if adhoc is None and (
        not isinstance(tasks, list)
        or not tasks
        or not all(isinstance(t, str) and t.strip() for t in tasks)
    ):
        return _refused(invocation_id, "abx needs tasks: a non-empty list of registered task ids")
    expected_m2_digest = payload.get("expected_m2_digest")
    if expected_m2_digest is not None and not isinstance(expected_m2_digest, str):
        return _refused(
            invocation_id,
            "abx: expected_m2_digest must be a string (arm_cache.describe_baseline's digest of the "
            f"local snapshot) when given, got {type(expected_m2_digest).__name__}",
        )
    corpus_name = payload.get("corpus")
    if corpus_name is not None and (not isinstance(corpus_name, str) or not corpus_name.strip()):
        return _refused(
            invocation_id, f"{name}: corpus must be a registered corpus name when given"
        )
    # A corpus the operator registered from the store travels as its
    # document; installed in this orchestrator's registry before anything resolves the name.
    registration_refusal = install_corpus_registration(payload, state.root, corpus_name)
    if registration_refusal:
        return _refused(invocation_id, f"{name}: {registration_refusal}")
    try:
        from autonomous_agent.harness.arm_run import build_parser, parse_arms, parse_tasks

        # The parser's defaults are read under the operator's overlay the launch carries
        # (`overrides.project`), so the harness namespace is the one the operator's box would build;
        # a `harness` override still wins.
        document = payload.get("overrides") or None
        section = (
            document.get(overrides_module.SECTION_PROJECT)
            if isinstance(document, Mapping)
            else None
        )
        with project_overlay_held(overrides_module.parse_project_section(section or {})):
            parser = build_parser()
            overrides = overrides_module.parse_overrides(document, parser=parser)
            args = overrides_module.harness_args(overrides, parser)
        try:
            args.arm = parse_arms(arm)
        except argparse.ArgumentTypeError as exc:
            raise ValueError(f"arm: {exc}") from exc
        # The payload's corpus wins over a `harness.corpus` override, which wins over the default.
        args.corpus = (corpus_name or "").strip() or getattr(args, "corpus", None) or ""
        if adhoc is None:
            args.tasks = parse_tasks(",".join(t.strip() for t in tasks))
        else:
            from autonomous_agent.harness import adhoc_arm

            adhoc_arm.prepare(
                args,
                prompt=adhoc["prompt"],
                start_repo=adhoc["start_repo"],
                no_gate=adhoc["no_gate"],
            )
            tasks = [task.id for task in args.tasks]
    except (ValueError, argparse.ArgumentTypeError) as exc:
        return _refused(invocation_id, f"{name} request refused: {exc}")
    root = Path(state.root)
    args.backend = BACKEND_AGENTCORE
    args.runs_dir = root / efs.RUNS_DIR
    args.run_id = getattr(args, "run_id", None) or invocation_id
    args.price_list_client = None
    # The payload's digest wins over a `harness.expected_m2_digest` override; an empty string is none.
    expected = (expected_m2_digest or getattr(args, "expected_m2_digest", None) or "").strip()
    args.expected_m2_digest = expected or None
    flow, refusal = _open_flow(
        state,
        invocation_id,
        ACTION_ABX,
        run_id=str(args.run_id),
        request={
            "arm": arm,
            "tasks": list(tasks),
            "corpus": args.corpus,
            "overrides": overrides.to_json(),
            "expected_m2_digest": args.expected_m2_digest,
            # An arm run from a typed prompt says so, and keeps the prompt it was handed.
            **(
                {
                    "action": ACTION_ARM,
                    "prompt": adhoc["prompt"],
                    "start_repo": adhoc["start_repo"],
                    "no_gate": adhoc["no_gate"],
                }
                if adhoc is not None
                else {}
            ),
        },
        deps=deps,
        env=flow_environment(overrides, state.root, invocation_id),
    )
    if flow is None:
        assert refusal is not None
        return refusal
    refusal = _write_overlay(flow, state, overrides)
    if refusal is not None:
        return refusal
    # The harness's
    # per-arm job reports `running` before each trial and the trial's status, number and gate summary
    # after it through this callable, so `status` moves while the flow runs.
    # The docker CLI's namespace never carries it.
    args.arm_observer = ArmProgress(flow.state)
    for selected in args.arm:
        flow.state.record_arm(selected, state=STATE_ACCEPTED)
    report_name = ABX_REPORT_NAME if adhoc is None else ADHOC_REPORT_NAME
    report_base = root / REPORTS_DIR / invocation_id / report_name
    _start_thread(
        flow,
        lambda: _abx_worker(
            flow, state, deps, args, report_base, expected_m2_digest=args.expected_m2_digest
        ),
    )
    return {
        "invocation_id": invocation_id,
        "run_id": flow.run_id,
        "status": STATUS_ACCEPTED,
        "arms": list(args.arm),
        "tasks": [task.id for task in args.tasks],
    }


# -- the run worker -----------------------------------------------------------------------------------


def _run_worker(
    flow: Flow,
    state: ServerState,
    deps: Dependencies,
    requirements: str,
    overrides: overrides_module.Overrides,
) -> None:
    apply_process_defaults(state.root)  # a snapshot published after the process started
    # The invocation's `env` overrides, in the process environment for this flow
    # and in the copy the settings are read from; put back before the flow is marked finished.
    held = contextlib.ExitStack()
    held.enter_context(invocation_environment(flow.env))
    environ = {**state.environ(), **flow.env}
    root = Path(state.root)
    try:
        flow.state.record_env_applied(sorted(flow.env))
        flow.state.transition(STATE_PREFLIGHT)
        try:
            merged, layers = orchestrator_settings(
                environ, overrides, root, flow.run_id, config_root=state.config_root
            )
            limit = lifetime_budget_s(environ)
        except (ValueError, TypeError, OSError) as exc:
            _fail(flow, HALT_SETTINGS, f"{type(exc).__name__}: {exc}")
            return
        settings = merged.settings
        budget = int(settings.execution_timeout_seconds)
        # The extension stays inside the session lifetime.
        settings, sources = ceiling_within_lifetime(settings, merged.sources, limit)
        flow.state.record_settings_sources(sources, layers)
        if budget > limit:
            _fail(
                flow,
                HALT_BUDGET,
                f"the declared budget AA_EXECUTION_TIMEOUT={budget} s is over the session lifetime "
                f"minus the margin ({limit} s = {limit + LIFETIME_MARGIN_S} - {LIFETIME_MARGIN_S})",
            )
            return
        refusal = run_preflight(
            deps.preflight,
            settings=settings,
            env=environ,
            budget_s=budget,
            max_lifetime_s=limit + LIFETIME_MARGIN_S,
            root=root,
            config_root=Path(state.readonly_config_root),
            admin_root=Path(state.config_admin_root),
            invocation_id=flow.invocation_id,
        )
        if refusal is not None:
            _fail(flow, HALT_PREFLIGHT, refusal)
            return
        # Every role's resolved id an ACTIVE profile in the region, at no cost;
        # an unreachable API is recorded in the ledger, never refused.
        region = settings.aws_region
        probe = probe_with_factory(
            settings.models, region, lambda: deps.bedrock_client_factory(region)
        )
        probe_refusal = model_probe_refusal(probe)
        if probe_refusal is not None:
            _fail(flow, HALT_PREFLIGHT, probe_refusal)
            return
        probe_record = probe.as_record()
        # Opt-in, `harness.probe_requests` - one Converse per distinct role
        # request; a ValidationException halts at preflight, for cents.
        if overrides.harness.get("probe_requests"):
            requests = probe_requests_with_factory(
                settings.models, region, lambda: deps.bedrock_runtime_client_factory(region)
            )
            probe_record["requests"] = requests.as_record()
            if (requests_text := requests_refusal(requests)) is not None:
                _fail(flow, HALT_PREFLIGHT, requests_text)
                return
        ledger = new_run(settings, flow.run_id)
        ledger["model_probe"] = probe_record
        ledger["invocation_id"] = flow.invocation_id
        ledger["settings_sources"] = dict(sources)
        ledger["backend"] = BACKEND_AGENTCORE
        dispatcher = deps.dispatcher_factory(
            settings, ledger, invocation_id=flow.invocation_id, overrides=overrides.to_json()
        )
        flow.dispatcher = dispatcher
        flow.state.transition(STATE_RUNNING, stage=STAGE_ORDER[0], run_id=flow.run_id)
        seed = Seed(prompt=requirements, source=SEED_SOURCE, reference=flow.invocation_id)
        _drive_pipeline(flow, deps, settings, ledger, seed, dispatcher)
    except Exception as exc:  # noqa: BLE001 - the worker's own failure lands in state.json
        _fail(flow, HALT_ORCHESTRATOR_ERROR, f"{type(exc).__name__}: {exc}")
    finally:
        held.close()
        _close(flow, state)


def _drive_pipeline(
    flow: Flow,
    deps: Dependencies,
    settings: Settings,
    ledger: dict[str, Any],
    seed: Seed,
    dispatcher: Any,
) -> None:
    """Open the Lorekeeper client, build the roles, run the pipeline on this thread's loop; then the
    terminal transition from what the run directory holds."""
    mirror = TraceMirror(flow.state)
    register_trace_sink(mirror)
    final = STATE_FAILED
    halt_reason: str | None = None
    detail: str | None = None

    def go(tools: list[Any]) -> None:
        roles = deps.roles_builder(
            settings, lorekeeper_tools=tools, ledger=ledger, dispatcher=dispatcher
        )
        _run_on_own_loop(
            flow,
            deps.run_pipeline(seed, roles, settings, flow.run_id, _no_console, ledger=ledger),
        )

    try:
        with observability.with_launch_span(
            SPAN_NAME, _flow_attributes(flow), session_id=flow.invocation_id
        ):
            deps.grounded(settings, go)
        final = STATE_COMPLETED
    except asyncio.CancelledError:
        final = STATE_CANCELLED
        halt_reason = RUN_CANCELLED
    except Exception as exc:  # noqa: BLE001 - every pipeline failure is a failed flow, named
        final = STATE_FAILED
        halt_reason = str(getattr(exc, "reason", "") or PIPELINE_ERROR)
        detail = f"{type(exc).__name__}: {exc}"
    finally:
        unregister_trace_sink(mirror)
        _sweep(dispatcher)
    run_dir = Path(str(ledger.get("run_dir", "")))
    written = halt_reason_written(ledger)
    if final != STATE_COMPLETED and written:
        halt_reason = written
    report_path: str | None = None
    for name in (STATUS_DOCUMENT, HALT_DOCUMENT) if final == STATE_COMPLETED else (HALT_DOCUMENT,):
        if (run_dir / name).is_file():
            report_path = str(run_dir / name)
            break
    flow.state.record_arm("x", state=final, usage=usage_by_role(ledger))
    flow.state.transition(final, halt_reason=halt_reason, report_path=report_path, detail=detail)


def _run_on_own_loop(flow: Flow, coroutine: Any) -> Any:
    """`asyncio.run` with the loop and the task exposed on `flow`, so `cancel` can reach them from the
    handler thread; a cancel requested before the task existed is applied at once."""
    loop = asyncio.new_event_loop()
    try:
        asyncio.set_event_loop(loop)
        task = loop.create_task(coroutine)
        with flow.lock:
            flow.loop, flow.task = loop, task
            if flow.cancel_requested:
                task.cancel()
        return loop.run_until_complete(task)
    finally:
        with flow.lock:
            flow.loop, flow.task = None, None
        try:
            loop.run_until_complete(loop.shutdown_asyncgens())
        finally:
            asyncio.set_event_loop(None)
            loop.close()


def _no_console(interrupt: Any) -> str:
    """The pipeline's `respond`: an AgentCore orchestrator has no operator console, so an interrupt
    is answered with that fact (the autonomous mode never raises one)."""
    return "no operator console: the flow runs autonomously under AgentCore"


# -- the abx worker -----------------------------------------------------------------------------------


def _default_run_task() -> RunTask:
    """`autonomous_agent.harness.arm_run.run_task_for_agentcore`, imported at call time."""
    name = "run_task_for_agentcore"
    try:
        from autonomous_agent.harness import arm_run as abx_benchmark
    except ImportError as exc:
        raise HarnessUnavailable(
            f"autonomous_agent.harness.arm_run.{name} is not available ({type(exc).__name__}: {exc}); "
            "the benchmark's AgentCore backend (AA-329) is needed"
        ) from exc
    run_task: RunTask | None = getattr(abx_benchmark, name, None)
    if run_task is None:
        raise HarnessUnavailable(
            f"autonomous_agent.harness.arm_run.{name} is not available (AttributeError: the module has no "
            f"{name}); the benchmark's AgentCore backend (AA-329) is needed"
        )
    return run_task


def _abx_worker(
    flow: Flow,
    state: ServerState,
    deps: Dependencies,
    args: argparse.Namespace,
    report_base: Path,
    *,
    expected_m2_digest: str | None = None,
) -> None:
    # The invocation's `env` overrides, in the process environment the harness
    # reads, for this flow only; put back before the flow is marked finished.
    held = contextlib.ExitStack()
    held.enter_context(invocation_environment(flow.env))
    try:
        flow.state.record_env_applied(sorted(flow.env))
        flow.state.transition(STATE_PREFLIGHT)
        # The corpus first - its toolchain decides
        # the process defaults, the preflight's `maven_snapshot` check and the `Settings` the
        # in-process harness builds for the sessions. An unknown name is this flow's failure, named,
        # before the preflight and before any arm is launched.
        try:
            corpus = get_corpus(str(getattr(args, "corpus", None) or ""))
        except (KeyError, ValueError) as exc:
            for selected in args.arm:
                flow.state.record_arm(selected, state=STATE_FAILED)
            _fail(flow, HALT_CORPUS, f"{type(exc).__name__}: {exc.args[0] if exc.args else exc}")
            return
        # The defaults into `os.environ` per flow, before the harness reads it -
        # the `cache baseline:` line and `run_arm_x`'s `baseline_dir(os.environ)` see a snapshot
        # published after this process started (`main()` applies them once, at process start);
        # for a Node corpus `AA_TOOLCHAIN=node` and no snapshot variable.
        apply_process_defaults(state.root, toolchain=corpus.toolchain)
        environ = {**state.environ(toolchain=corpus.toolchain), **flow.env}
        try:
            limit = lifetime_budget_s(environ)
        except ValueError as exc:
            _fail(flow, HALT_SETTINGS, f"{type(exc).__name__}: {exc}")
            return
        budget = int(getattr(args, "agent_timeout", None) or 0)
        if budget > limit:
            _fail(
                flow,
                HALT_BUDGET,
                f"the declared --agent-timeout {budget} s is over the session lifetime minus the "
                f"margin ({limit} s)",
            )
            return
        refusal = run_preflight(
            deps.preflight,
            settings=None,
            env=environ,
            budget_s=budget,
            max_lifetime_s=limit + LIFETIME_MARGIN_S,
            root=Path(state.root),
            config_root=Path(state.readonly_config_root),
            admin_root=Path(state.config_admin_root),
            invocation_id=flow.invocation_id,
            expected_m2_digest=expected_m2_digest,
            toolchain=corpus.toolchain,
        )
        if refusal is not None:
            _fail(flow, HALT_PREFLIGHT, refusal)
            return
        # The probes' region is the runtime's `AWS_REGION` (the deploy sets it on
        # every runtime) or the forwarded operator file's - a must-have, never a literal: an
        # invocation without one is refused here instead of probing an invented region.
        try:
            probe_region = provider_region(environ)
        except ValueError as exc:
            _fail(flow, HALT_PREFLIGHT, str(exc))
            return
        # The harness probes arm X's ids through this factory (`args.bedrock_client`).
        if getattr(args, "bedrock_client", None) is None:
            region = probe_region
            args.bedrock_client = lambda: deps.bedrock_client_factory(region)
        # The request probe's client, read by the harness only under `--probe-requests`.
        if getattr(args, "bedrock_runtime_client", None) is None:
            runtime_region = probe_region
            args.bedrock_runtime_client = lambda: deps.bedrock_runtime_client_factory(
                runtime_region
            )
        try:
            run_task = deps.run_task if deps.run_task is not None else _default_run_task()
        except HarnessUnavailable as exc:
            _fail(flow, HALT_HARNESS_UNAVAILABLE, str(exc))
            return
        from autonomous_agent.harness.arm_run import (
            EXIT_REGRESSION,
            exit_code_for_tasks,
            per_task,
            report_paths_for,
        )
        from autonomous_agent.harness.run_closing import closing_lines

        tasks = list(args.tasks)
        paths = list(report_paths_for(report_base, tasks))
        # The corpus on the shared file system, before the harness looks for it -
        # `ensure_corpus` clones and pins `<AA_CORPUS_CACHE>/<name>` (one shallow clone per repository
        # for a polyrepo corpus) when `corpus_present` says it is absent or stale, and is cheap
        # when present; a failure is this flow's, named, before any arm is launched.
        ensure = deps.ensure_corpus if deps.ensure_corpus is not None else ensure_corpus
        flow.state.transition(STATE_RUNNING, stage=f"corpus {corpus.name}", run_id=flow.run_id)
        try:
            ensure(corpus, environ)
        except Exception as exc:  # noqa: BLE001 - the clone's failure is a failed flow, named
            for selected in args.arm:
                flow.state.record_arm(selected, state=STATE_FAILED)
            _fail(flow, HALT_CORPUS, f"{type(exc).__name__}: {exc}")
            return
        flow.state.set_stage(f"task {tasks[0].id}")
        codes: list[int] = []
        try:
            with observability.with_launch_span(
                SPAN_NAME, _flow_attributes(flow), session_id=flow.invocation_id
            ):
                for task, path in zip(tasks, paths, strict=True):
                    flow.state.set_stage(f"task {task.id}")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    codes.append(int(run_task(args, task, path)))
        except Exception as exc:  # noqa: BLE001 - the harness's failure is a failed flow, named
            for selected in args.arm:
                flow.state.record_arm(selected, state=STATE_FAILED)
            flow.state.transition(
                STATE_FAILED,
                halt_reason=HALT_HARNESS_ERROR,
                detail=f"{type(exc).__name__}: {exc}",
                report_path=_first_existing(paths),
            )
            return
        code = exit_code_for_tasks(codes)
        final = STATE_COMPLETED if code == 0 else STATE_FAILED
        # Each arm's cell is its own last trial row's status (+ `error`), read
        # from the journal(s) of this flow's run(s); the harness's exit code is the flow's, written
        # once at the top level.
        rows: list[dict[str, Any]] = []
        closing: list[str] = []
        for task in tasks:
            run_id = per_task(str(args.run_id), task, many=len(tasks) > 1)
            rows += journalled_trials(Path(args.runs_dir) / run_id)
            closing += closing_lines(Path(args.runs_dir) / run_id)
        for selected in args.arm:
            flow.state.record_arm(selected, **terminal_arm_cells(rows, selected, final))
        # Before the terminal transition: a client stops polling at the terminal state.
        flow.state.record_closing(closing)
        flow.state.transition(
            final,
            halt_reason=None if code == 0 else HALT_HARNESS_EXIT.format(code=code),
            # Exit 7 is a completed run whose gated change regressed.
            detail=(
                None
                if code == 0
                else f"the harness exited {code} over tasks {codes}"
                + (
                    " - a gated row regressed (the run completed; "
                    f"`{verdict_text('FAIL - regression')}`)"
                    if code == EXIT_REGRESSION
                    else ""
                )
            ),
            report_path=_first_existing(paths),
            harness_exit_code=code,
        )
    except Exception as exc:  # noqa: BLE001 - the worker's own failure lands in state.json
        _fail(flow, HALT_ORCHESTRATOR_ERROR, f"{type(exc).__name__}: {exc}")
    finally:
        held.close()
        _close(flow, state)


def _first_existing(paths: list[Path]) -> str | None:
    for path in paths:
        if path.is_file():
            return str(path)
    return str(paths[0]) if paths else None


# -- shared by both workers ----------------------------------------------------------------------------


def _fail(flow: Flow, reason: str, detail: str) -> None:
    """`failed` with `reason`, along the legal edges: from `preflight` or `running` directly, from
    `accepted` through `preflight` first. A write that still fails is reported on stderr, never
    raised: the worker is unwinding."""
    try:
        flow.state.transition(STATE_FAILED, halt_reason=reason, detail=detail)
        return
    except ValueError:
        pass
    try:
        flow.state.transition(STATE_PREFLIGHT)
        flow.state.transition(STATE_FAILED, halt_reason=reason, detail=detail)
    except ValueError as exc:
        print(
            f"orchestrator_server: cannot record {reason} for {flow.invocation_id}: {exc}",
            file=sys.stderr,
        )


def _close(flow: Flow, state: ServerState) -> None:
    """The flow's last act: the memory record, the app task closed, the flow marked finished - in that
    order, so a poller that sees `Healthy` finds the state already on disk."""
    if flow.stage_memory is not None:
        try:
            flow.state.record_memory(flow.stage_memory.record())
        except ValueError:  # the state was never started; nothing to record on
            pass
    with flow.lock:
        flow.finished = True
    if flow.app_task_id is not None:
        state.app.complete_async_task(flow.app_task_id)


def _sweep(dispatcher: Any) -> list[str]:
    """`dispatcher.sweep()` the way `cli.sweep_containers` calls it: never raises, `[]` without one."""
    if dispatcher is None:
        return []
    try:
        return list(dispatcher.sweep())
    except Exception:  # noqa: BLE001 - a sweep that fails must not change the flow's outcome
        return []


def _flow_attributes(flow: Flow) -> dict[str, str]:
    request = (flow.state.read() or {}).get("request") or {}
    return observability.launch_attributes(
        invocation_id=flow.invocation_id,
        run_id=flow.run_id,
        role=ORCHESTRATOR_LABEL,
        kind=flow.kind,
        arm=str(request["arm"]) if flow.kind == ACTION_ABX and request.get("arm") else None,
        task=(
            ",".join(request["tasks"]) if flow.kind == ACTION_ABX and request.get("tasks") else None
        ),
    )


def ceiling_within_lifetime(
    settings: Settings, sources: Mapping[str, str], limit: int
) -> tuple[Settings, dict[str, str]]:
    """`execution_ceiling_seconds` clamped to the session lifetime `limit`, never
    below the budget; a clamp is recorded as `execution_ceiling_seconds: orchestrator` in the sources.
    """
    budget = int(settings.execution_timeout_seconds)
    ceiling = int(settings.execution_ceiling_seconds or budget)
    clamped = max(min(ceiling, limit), budget)
    recorded = dict(sources)
    if clamped == ceiling:
        return settings, recorded
    recorded["execution_ceiling_seconds"] = "orchestrator"
    return dataclasses.replace(settings, execution_ceiling_seconds=clamped), recorded


def lifetime_budget_s(environ: Mapping[str, str]) -> int:
    """`AA_AGENTCORE_MAX_LIFETIME_S` (default `MAX_LIFETIME_S`) minus `LIFETIME_MARGIN_S`: the most a
    declared budget may be. A malformed value is a `ValueError` naming the variable."""
    raw = environ.get(MAX_LIFETIME_ENV, "").strip()
    try:
        max_lifetime = int(raw) if raw else MAX_LIFETIME_S
    except ValueError:
        raise ValueError(
            f"{MAX_LIFETIME_ENV} must be an integer number of seconds, got {raw!r}"
        ) from None
    return max_lifetime - LIFETIME_MARGIN_S


def run_preflight(preflight: Preflight | None, **facts: Any) -> str | None:
    """Call the injected preflight with the facts; `None` when it passes, else the refusal text.

    The callable may answer `None`/`True` (pass), a non-empty `str` (the refusal), an object with
    `ok` and `refusal` (the harness's `PreflightVerdict`), or a mapping with those keys.
    """
    if preflight is None:
        return None
    verdict = preflight(**facts)
    if verdict is None or verdict is True:
        return None
    if isinstance(verdict, str):
        return verdict or None
    if isinstance(verdict, Mapping):
        ok, refusal = verdict.get("ok"), verdict.get("refusal")
    else:
        ok, refusal = getattr(verdict, "ok", None), getattr(verdict, "refusal", None)
    if ok:
        return None
    return str(refusal or "the preflight refused without naming a check")


def orchestrator_settings(
    environ: Mapping[str, str],
    overrides: overrides_module.Overrides,
    root: Path,
    run_id: str,
    *,
    config_root: str | Path,
) -> tuple[overrides_module.MergedSettings, dict[str, str | None]]:
    """The precedence for the orchestrator's own settings - image (`Settings.from_env`) ->
    `<config_root>/orchestrator/settings.json` -> the overrides - then `FORCED_SETTINGS` fixed to the
    shared file system, each recorded as source `orchestrator`; a field the invocation's `env` section
    set is recorded as `overrides.env`. Returns the merged settings with their
    sources and the layers read (`image` is the environment, `overrides` the payload)."""
    base = Settings.from_env(environ)
    config_path = Path(config_root) / ORCHESTRATOR_RUNTIME / SETTINGS_FILE
    config: Any = None
    if config_path.is_file():
        config = json.loads(config_path.read_text(encoding="utf-8"))
    merged = overrides_module.merge_settings(base, config, overrides)
    runs = root / efs.RUNS_DIR
    # With a published snapshot the
    # sessions build against `<root>/m2/current/m2` - the snapshot in place, the same path the harness
    # hands arm X (`<AA_ARM_CACHE_BASELINE>/m2`); without one, `<root>/m2`.
    maven_cache = (
        root / efs.M2_DIR / efs.CURRENT_SNAPSHOT / MAVEN_CACHE_DIR
        if efs.current_snapshot(root) is not None
        else root / MAVEN_CACHE_DIR
    )
    forced: dict[str, Any] = {
        "agent_backend": BACKEND_AGENTCORE,
        "runs_dir": runs,
        "artifacts_dir": runs / run_id / ARTIFACTS_DIR,
        "maven_cache_dir": maven_cache,
        "contained_roles": True,
    }
    assert tuple(forced) == FORCED_SETTINGS
    settings = dataclasses.replace(merged.settings, **forced)
    labelled = merged.sources
    if overrides.env:
        # `environ` carries the invocation's `env` section, so a field
        # it set reads as the image's. Read once more without the section's names: what differs
        # is the invocation's. A base that cannot be built without them leaves the labels as they are.
        try:
            plain = Settings.from_env({k: v for k, v in environ.items() if k not in overrides.env})
        except ValueError, TypeError, OSError:
            plain = None
        if plain is not None:
            labelled = overrides_module.env_sources(merged.sources, base, plain)
    sources = {**labelled, **dict.fromkeys(forced, SOURCE_ORCHESTRATOR)}
    has_overrides = any(
        (overrides.settings, overrides.models, overrides.env, overrides.harness, overrides.memory)
    )
    layers: dict[str, str | None] = {
        "image": "environment",
        "config": str(config_path) if config is not None else None,
        "overrides": "payload" if has_overrides else None,
    }
    return overrides_module.MergedSettings(settings, dict(sorted(sources.items()))), layers


def log_groups_from_env(environ: Mapping[str, str]) -> list[str]:
    """`observability.log_group_for` over the runtime ids in `AA_AGENTCORE_RUNTIME_ARN_*` (the id is
    the ARN's last path segment), in `RUNTIMES` order."""
    groups: list[str] = []
    for runtime in RUNTIMES:
        arn = environ.get(runtime_arn_env(runtime), "").strip()
        if not arn:
            continue
        runtime_id = arn.rsplit("/", 1)[-1]
        if runtime_id:
            group = observability.log_group_for(runtime_id)
            if group not in groups:
                groups.append(group)
    return groups


class TraceMirror:
    """A trace sink for one flow: the stage from the furthest `STAGE_ORDER` node the events name, and
    the dispatcher's `container` events (the `launches.jsonl` rows) mirrored into `launches`."""

    def __init__(self, state: InvocationState) -> None:
        self.state = state
        self.rank = -1

    def __call__(self, event: Mapping[str, Any]) -> None:
        node = event.get("node")
        phase = event.get("phase")
        if node == CONTAINER_NODE and event.get("backend") == BACKEND_AGENTCORE:
            if phase == LAUNCH_LIVE or phase in LAUNCH_TERMINAL:
                row = {k: v for k, v in event.items() if k not in ("node", "phase")}
                row["status"] = phase
                row.setdefault("session_id", event.get("name"))
                self.state.record_launch(row)
            return
        stage = stage_of(node)
        if stage is None:
            return
        rank = STAGE_ORDER.index(stage)
        if rank > self.rank:
            self.rank = rank
            self.state.set_stage(stage)


def stage_of(node: Any) -> str | None:
    """The `STAGE_ORDER` node an event's `node` names (`developer[S-3]` is the developer's), or None."""
    if not isinstance(node, str) or not node:
        return None
    base = node.split("[", 1)[0]
    return base if base in STAGE_ORDER else None


# -- memory -------------------------------------------------------------------------------------------


class StageMemory:
    """The orchestrator's memory actor: one `create_event` per stage transition, as the
    `InvocationState.on_write` listener. Never raises; failures are counted."""

    def __init__(self, client: memory.MemoryClientLike, memory_id: str, invocation_id: str) -> None:
        self.client = client
        self.memory_id = memory_id
        self.invocation_id = invocation_id
        self.actor_id = memory.actor_id(invocation_id, ORCHESTRATOR_LABEL)
        self.session_id = memory.memory_session_id(invocation_id)
        self.events = 0
        self.failures = 0

    def __call__(self, document: Mapping[str, Any]) -> None:
        blob = {
            "kind": STAGE_EVENT_KIND,
            "invocation_id": self.invocation_id,
            "state": document.get("state"),
            "stage": document.get("stage"),
            "run_id": document.get("run_id"),
            "halt_reason": document.get("halt_reason"),
            "at": document.get("updated_at"),
        }
        try:
            self.client.create_event(
                memoryId=self.memory_id,
                actorId=self.actor_id,
                sessionId=self.session_id,
                eventTimestamp=datetime.now(UTC),
                payload=[{"blob": blob}],
            )
        except Exception:  # noqa: BLE001 - a memory failure must cost at most the memory
            self.failures += 1
            return
        self.events += 1

    def record(self) -> dict[str, Any]:
        return {
            "memory_id": self.memory_id,
            "actor_id": self.actor_id,
            "session_id": self.session_id,
            "events": self.events,
            "failures": self.failures,
        }


def _stage_memory(
    environ: Mapping[str, str], invocation_id: str, deps: Dependencies
) -> StageMemory | None:
    memory_id = environ.get(MEMORY_ID_ENV, "").strip()
    if not memory_id:
        return None
    client = deps.memory_client_factory(environ.get(REGION_ENV) or None)
    return StageMemory(client, memory_id, invocation_id)


def memory_summary(
    environ: Mapping[str, str], invocation_id: str, deps: Dependencies
) -> dict[str, Any] | None:
    """What the memory holds for an invocation whose `state.json` is missing: the event count and the
    last stage state recorded; `None` without a memory id; the error named when the read fails."""
    memory_id = environ.get(MEMORY_ID_ENV, "").strip()
    if not memory_id:
        return None
    actor = memory.actor_id(invocation_id, ORCHESTRATOR_LABEL)
    session = memory.memory_session_id(invocation_id)
    try:
        client = deps.memory_client_factory(environ.get(REGION_ENV) or None)
        response = client.list_events(memoryId=memory_id, actorId=actor, sessionId=session)
    except Exception as exc:  # noqa: BLE001 - a summary that fails is reported, not raised
        return {"memory_id": memory_id, "actor_id": actor, "error": f"{type(exc).__name__}: {exc}"}
    events = response.get("events") if isinstance(response, Mapping) else None
    listed = list(events) if isinstance(events, list) else []
    states: list[str] = []
    for event in listed:
        payload = event.get("payload") if isinstance(event, Mapping) else None
        for item in payload if isinstance(payload, list) else []:
            blob = item.get("blob") if isinstance(item, Mapping) else None
            if isinstance(blob, Mapping) and blob.get("kind") == STAGE_EVENT_KIND:
                states.append(str(blob.get("state")))
    return {
        "memory_id": memory_id,
        "actor_id": actor,
        "events": len(listed),
        "last_state": states[-1] if states else None,
    }


# -- status, report, cancel, list, publish_config, list_runs -------------------------------------------


def status_of(state: ServerState, invocation_id: str, deps: Dependencies) -> dict[str, Any]:
    """`state.json` with `log_groups` from the environment; `{"state": "unknown"}` (and the memory
    summary when configured) without one."""
    environ = state.environ()
    document = InvocationState(invocation_id, root=state.root).read()
    if document is None:
        answer: dict[str, Any] = {"invocation_id": invocation_id, "state": STATE_UNKNOWN}
        summary = memory_summary(environ, invocation_id, deps)
        if summary is not None:
            answer["memory"] = summary
        return answer
    answer = dict(document)
    answer["invocation_id"] = invocation_id
    answer["log_groups"] = log_groups_from_env(environ) or list(document.get("log_groups") or [])
    answer["span_count"] = int(document.get("span_count") or 0)
    progress = progress_of(document, Path(state.root) / efs.RUNS_DIR)
    if progress:
        answer["progress"] = progress
    return answer


def progress_of(document: Mapping[str, Any], runs_root: Path) -> list[str]:
    """What the arm X trials of a running `abx` or `arm` flow are doing, one line per trial, read
    from the run directory; `[]` for any other flow, state or a flow without a run yet."""
    if document.get("state") != STATE_RUNNING or document.get("kind") not in (
        ACTION_ABX,
        ACTION_ARM,
    ):
        return []
    run_id = document.get("run_id")
    if not run_id:
        return []
    try:
        from autonomous_agent.harness.run_progress import progress_lines
    except ImportError:
        return []
    return progress_lines(Path(runs_root) / str(run_id))


def report_of(state: ServerState, invocation_id: str) -> dict[str, Any]:
    """The text of the flow's `report_path` (`status.md`, `HALT.md` or the benchmark report)."""
    document = InvocationState(invocation_id, root=state.root).read()
    if document is None:
        return _error(
            invocation_id, f"unknown invocation {invocation_id}: no state.json", state=STATE_UNKNOWN
        )
    report_path = document.get("report_path")
    current = str(document.get("state"))
    if not report_path:
        # An `abx` flow
        # that is `running` with a run id answers the partial table over `state.json`'s arms and the
        # run's `trials.jsonl` so far, marked `partial`; `client report` prints `report` unchanged. A
        # `run` flow keeps the refusal: it has no arms and `status.md` is written at the end.
        if (
            current == STATE_RUNNING
            and document.get("kind") == ACTION_ABX
            and document.get("run_id")
        ):
            return {
                "invocation_id": invocation_id,
                "state": current,
                "partial": True,
                "run_id": str(document["run_id"]),
                "report": partial_report_text(document, Path(state.root) / efs.RUNS_DIR),
            }
        return _error(invocation_id, f"no report yet: the flow is {current}", state=current)
    try:
        text = Path(str(report_path)).read_text(encoding="utf-8")
    except OSError as exc:
        return _error(invocation_id, f"cannot read {report_path}: {exc}", state=current)
    return {
        "invocation_id": invocation_id,
        "state": current,
        "report_path": str(report_path),
        "report": text,
    }


def cancel_flow(state: ServerState, invocation_id: str) -> dict[str, Any]:
    """Cancel the live pipeline task of this session's flow and sweep its sessions; a flow this process
    does not hold, one that ended, or an `abx` flow (the harness runs synchronously) is refused with
    the state read back."""
    document = InvocationState(invocation_id, root=state.root).read()
    current = str(document.get("state")) if document else STATE_UNKNOWN
    with state.lock:
        flow = state.flows.get(invocation_id)
    if flow is None or flow.finished:
        why = "ended" if flow is not None else "is not held by this session"
        return _error(
            invocation_id,
            f"no live flow to cancel: invocation {invocation_id} {why} (state {current}); cancel "
            "reaches only the session that started the flow",
            state=current,
        )
    if flow.kind == ACTION_ABX:
        return _error(
            invocation_id,
            "an abx flow runs the benchmark synchronously and cannot be cancelled from here; its "
            "own --agent-timeout and the session lifetime bound it",
            state=current,
        )
    reached = flow.request_cancel()
    swept = _sweep(flow.dispatcher)
    if flow.thread is not None:
        flow.thread.join(timeout=CANCEL_JOIN_S)
    after = flow.state.read() or {}
    return {
        "invocation_id": invocation_id,
        "state": str(after.get("state", current)),
        "cancel_requested": True,
        "task_cancelled": reached,
        "swept": swept,
        "halt_reason": after.get("halt_reason"),
        "report_path": after.get("report_path"),
    }


_SUMMARY_KEYS: tuple[str, ...] = (
    "invocation_id",
    "kind",
    "state",
    "stage",
    "run_id",
    "started_at",
    "updated_at",
    "finished_at",
    "halt_reason",
    "report_path",
)


def list_invocations(state: ServerState, invocation_id: str) -> dict[str, Any]:
    """Every invocation on the shared file system, oldest first, summarised (`_SUMMARY_KEYS`)."""
    documents = InvocationState.list_all(state.root)
    return {
        "invocation_id": invocation_id,
        "invocations": [{key: d.get(key) for key in _SUMMARY_KEYS} for d in documents],
    }


def list_runs(state: ServerState, invocation_id: str) -> dict[str, Any]:
    """The names of the run directories under `<root>/runs/`."""
    runs_root = Path(state.root) / efs.RUNS_DIR
    names = sorted(p.name for p in runs_root.iterdir() if p.is_dir()) if runs_root.is_dir() else []
    return {"invocation_id": invocation_id, "runs": names}


def _relative_file(name: Any) -> PurePosixPath:
    """`name` as the relative POSIX path of one configuration file, or `ValueError`."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{name!r}: a file name must be a non-empty relative path")
    path = PurePosixPath(name)
    if path.is_absolute():
        raise ValueError(f"{name!r}: an absolute path; files are relative to the type's directory")
    if not path.parts or any(part in ("", ".", "..") for part in path.parts) or "\0" in name:
        raise ValueError(f"{name!r}: spells a '.', '..' or empty segment")
    return path


def publish_config(
    payload: Mapping[str, Any], invocation_id: str, state: ServerState
) -> dict[str, Any]:
    """Write `files` (`{relative posix path: UTF-8 text}`) under `<admin root>/<type>/` atomically - a
    staging directory beside it, then renamed over the previous one - and answer `efs.config_digest`
    of the result."""
    kind = payload.get("type")
    if not isinstance(kind, str) or kind not in RUNTIMES:
        return _error(invocation_id, f"type must be one of {', '.join(RUNTIMES)}, got {kind!r}")
    files = payload.get("files")
    if not isinstance(files, Mapping):
        return _error(
            invocation_id, "publish_config needs files: an object of relative path -> UTF-8 text"
        )
    if not files:
        return _error(invocation_id, f"no files to publish for {kind}")
    checked: dict[PurePosixPath, str] = {}
    for name, text in files.items():
        try:
            relative = _relative_file(name)
        except ValueError as exc:
            return _error(invocation_id, f"file refused: {exc}")
        if not isinstance(text, str):
            return _error(
                invocation_id,
                f"{name!r}: the content must be UTF-8 text, got {type(text).__name__}; a "
                "configuration directory carries text files only",
            )
        checked[relative] = text
    admin = Path(state.config_admin_root)
    target = admin / kind
    staging = admin / f".{kind}.staging-{uuid.uuid4().hex}"
    replaced = admin / f".{kind}.replaced-{uuid.uuid4().hex}"
    try:
        admin.mkdir(parents=True, exist_ok=True)
        for relative, text in checked.items():
            destination = staging / Path(*relative.parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(text, encoding="utf-8")
        if target.exists():
            os.replace(target, replaced)
        os.replace(staging, target)
    except OSError as exc:
        shutil.rmtree(staging, ignore_errors=True)
        if replaced.exists() and not target.exists():
            try:
                os.replace(replaced, target)
            except OSError:
                pass
        return _error(invocation_id, f"cannot publish {kind}: {type(exc).__name__}: {exc}")
    shutil.rmtree(replaced, ignore_errors=True)
    return {
        "invocation_id": invocation_id,
        "type": kind,
        "path": str(target),
        "files": len(checked),
        "digest": efs.config_digest(target),
    }


def publish_m2_chunk(
    payload: Mapping[str, Any], invocation_id: str, state: ServerState
) -> dict[str, Any]:
    """One part of the operator's Maven snapshot (`{digest, index, total, data}`) written under
    `<root>/m2/incoming-<digest>/` - `m2_snapshot.receive_chunk`; a malformed or out-of-order
    part is refused by name."""
    answer = m2_snapshot.receive_chunk(state.root, payload)
    if answer.get("error"):
        return _error(invocation_id, f"{ACTION_PUBLISH_M2_CHUNK} refused: {answer['error']}")
    return {"invocation_id": invocation_id, **answer}


def publish_m2_finish(
    payload: Mapping[str, Any], invocation_id: str, state: ServerState
) -> dict[str, Any]:
    """The parts of `{digest, total}` assembled, extracted, verified against `describe_baseline`,
    installed as `snapshot-<digest>` with `current` re-pointed - `m2_snapshot.finish`; a gap,
    an escaping member or a digest that does not reproduce is refused by name."""
    answer = m2_snapshot.finish(state.root, payload)
    if answer.get("error"):
        return _error(invocation_id, f"{ACTION_PUBLISH_M2_FINISH} refused: {answer['error']}")
    return {"invocation_id": invocation_id, **answer}


def publish_corpus(
    action: str, payload: Mapping[str, Any], invocation_id: str, state: ServerState
) -> dict[str, Any]:
    """`publish_corpus_chunk` / `publish_corpus_finish`: one part of a
    registered corpus's pinned clones written under the corpus cache, then the parts assembled,
    extracted beside the corpus directory, every repository checked at its pin and the corpus and
    its registration renamed into place - `corpus_publish.receive_chunk` / `finish`. A malformed or
    out-of-order part, a digest that does not reproduce and a tree off its pins are refused by name
    and install nothing."""
    from extensions.agentcore import corpus_publish

    if action == ACTION_PUBLISH_CORPUS_CHUNK:
        answer = corpus_publish.receive_chunk(state.root, payload)
    else:
        answer = corpus_publish.finish(state.root, payload)
        if not answer.get("error"):
            os.environ[corpus_registry.REGISTRY_DIR_ENV] = str(corpus_registry_dir(state.root))
    if answer.get("error"):
        return _error(invocation_id, f"{action} refused: {answer['error']}")
    return {"invocation_id": invocation_id, **answer}


def unpublish_corpus(
    payload: Mapping[str, Any], invocation_id: str, state: ServerState
) -> dict[str, Any]:
    """Remove a published corpus from the shared mount: its clones, its derived layout
    directories and its registration. A built-in corpus and a name that is not published are
    refused by name and nothing is removed."""
    from extensions.agentcore import corpus_publish

    answer = corpus_publish.remove_published(state.root, payload)
    if answer.get("error"):
        return _error(invocation_id, f"{ACTION_UNPUBLISH_CORPUS} refused: {answer['error']}")
    return {"invocation_id": invocation_id, **answer}


# -- the process --------------------------------------------------------------------------------------


def main() -> int:
    """Build the app, install the trace bridge, register the handlers, serve."""
    # The one AgentCore preflight (endpoints, EFS, the read-only config mount, the
    # memory, the in-image store probe, the budget) runs before every flow; imported here, where the
    # image's process starts, so the module itself stays free of the harness's store-probe imports.
    from extensions.agentcore.preflight import agentcore_preflight

    # The in-process harness reads `os.environ`; applied again per flow by the workers.
    apply_process_defaults()
    app = build_app()
    state = ServerState(app=app, bridge=observability.install_bridge(os.environ))
    register_handlers(state, preflight=agentcore_preflight)
    app.run()
    return 0


if __name__ == "__main__":  # pragma: no cover - the image's CMD
    sys.exit(main())
