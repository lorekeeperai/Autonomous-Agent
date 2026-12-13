"""The one host-side launcher for every agent container: one dispatcher on the host, never
docker-in-docker.

`ContainerDispatcher.run_agent(spec, task)` is one launch, start to finish: write `agents/<id>/input/`
(`agent_protocol`), freeze this launch's credentials against the remaining run budget
(`credentials.launch_credentials`), build the hardened `docker run` (`containers.agent_run_argv`),
start it under the kind's gate (`role` one at a time, `child` under `max_concurrent_developers`,
`researcher` under `max_concurrent_researchers`; under the `agentcore` backend the child gate is
`Unbounded` - `concurrency_gate(settings.developer_concurrency)` admits every ready child at once and
the records read `"unbounded"` - and the researcher gate is 8 wide), tail the container's
`trace.jsonl` into the run's
as it grows, wait under the launch timeout, read `output.json`, fold `usage.json` into the ledger,
and record every transition twice - a row in `<run>/containers.jsonl` (the file on disk is the
progress report) and a `container` trace event (`launched`, `exited`,
`killed`, `timeout`). `sweep()` removes whatever still carries the run's label, so no container
outlives `autonomous-agent run`; `cancel_all()` kills the live ones on SIGINT before the exit code 130.

`ContainedAgent` is the stand-in the in-process readers consume: `invoke_async(task)` returns an
`AgentResult` whose `structured_output` is the validated artifact (so `nodes/base.payload_of`,
`dev_pool._plan_of` and the Executer frame read it as they read an in-process Agent's) and
`event_loop_metrics.accumulated_usage` is what the container spent (so `dev_pool._child_usage` and
`research_dispatch._researcher_usage` read it the same way). `ResearchBroker` answers the
`research/request-<n>.json` files a contained role's `dispatch_research` writes, by running the real
`dispatch()` over contained researchers and writing the rendered result back.

Every process boundary is a seam (`Runner`), so the tests drive all of this with a fake that writes
`output.json` and never starts docker.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import os
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace, TracebackType
from typing import Any, Protocol

from pydantic import BaseModel
from strands.agent.agent_result import AgentResult
from strands.telemetry.metrics import EventLoopMetrics
from strands.types.content import ContentBlock, Message

from autonomous_agent import processes, project_config
from autonomous_agent.activity import ACTIVITY_KEY, CONTEXT_KEY, USAGE_KEY, log_audit_event
from autonomous_agent.agent_main import _expected_model
from autonomous_agent.agent_protocol import (
    INPUT_DIR,
    KIND_CHILD,
    KIND_PREFLIGHT,
    KIND_RESEARCHER,
    KIND_ROLE,
    OPERATOR_FILE,
    OUTPUT_FILE,
    RESEARCH_DIR,
    STDERR_FILE,
    TRACE_FILE,
    USAGE_FILE,
    AgentOutput,
    AgentSpec,
    read_agent_output,
    write_agent_input,
)
from autonomous_agent.budget import REMAINING_ENV, budget_for
from autonomous_agent.config import INTEGRATION_LABEL, Settings, role_label
from autonomous_agent.containers import (
    CONTAINER_AGENT_DIR,
    CREDENTIAL_KEYS,
    INVOCATION_ID_ENV,
    AgentMounts,
    agent_container_name,
    agent_env,
    agent_run_argv,
    kill_argv,
    list_labelled_argv,
    observability_env,
    process_environment,
    remove_argv,
)
from autonomous_agent.credentials import launch_credentials, store_credentials, store_environment
from autonomous_agent.grounding import names_index
from autonomous_agent.grounding.research import render_result
from autonomous_agent.grounding.research_dispatch import (
    Gate,
    ResearchBudget,
    dispatch,
    done_elapsed,
    log_refused,
    research_budget,
    with_dropped,
)
from autonomous_agent.grounding.run_spaces import research_preamble
from autonomous_agent.ledger import RunLedger
from autonomous_agent.nodes.base import _agent_result
from autonomous_agent.nodes.contained import (
    CONTAINER_NODE,
    PHASE_EXITED,
    PHASE_IN_PROCESS,
    PHASE_KILLED,
    PHASE_LAUNCHED,
    PHASE_SWEPT,
    PHASE_TIMEOUT,
)
from autonomous_agent.nodes.test_preflight import (
    TEST_PREFLIGHT_LABEL,
    TEST_PREFLIGHT_TIMEOUT_S,
)
from autonomous_agent.roles.factory import RESEARCH_FAMILIES
from autonomous_agent.toolchain import NODE, toolchain_for

#: A launch refused before any process started - the agent directory already
#: held a previous launch's `output.json`, `usage.json` or `trace.jsonl` (`AgentDirCollision`). Host-side
#: only, so it lives here and not beside the other phases in `nodes/contained.py`.
PHASE_REFUSED = "refused"

__all__ = [
    "AGENTS_DIR",
    "CONTAINERS_FILE",
    "CONTAINER_NODE",
    "PHASE_EXITED",
    "PHASE_IN_PROCESS",
    "PHASE_KILLED",
    "PHASE_LAUNCHED",
    "PHASE_REFUSED",
    "PHASE_SWEPT",
    "PHASE_TIMEOUT",
    "AgentDirCollision",
    "AgentOutcome",
    "BudgetExhausted",
    "ContainedAgent",
    "ContainerDispatcher",
    "ContainerFailed",
    "ResearchBroker",
    "Runner",
    "SubprocessRunner",
    "default_launch_credentials",
    "default_lorekeeper_environment",
    "result_of",
]

#: How much of a container's stderr the host keeps and writes to `STDERR_FILE`.
STDERR_TAIL_CHARS: int = project_config.default("dispatcher.stderr_tail_chars")
#: The `stderr_tail` recorded on an `exited`/`timeout` row and event: the last line, bounded.
STDERR_LINE_CHARS = 300

CONTAINERS_FILE = "containers.jsonl"
AGENTS_DIR = "agents"
#: How often the host re-reads a live container's `trace.jsonl` and a role container's `research/`.
DEFAULT_POLL_S: float = project_config.default("dispatcher.poll_s")
#: Seconds an exited agent's process is waited for before its files are read.
EXIT_SETTLE_S: float = project_config.default("dispatcher.exit_settle_s")
#: The request/answer file names of the research broker.
REQUEST_PATTERN = re.compile(r"^request-(\d+)\.json$")
DIGEST_TEMPLATE = "digest-{n}.txt"
#: The roles that mount the run's workspace: the one that writes code - the Developer, under every
#: assignment (the whole-run node, the integration pass `developer[integration]`).
WORKSPACE_ROLES: frozenset[str] = frozenset({"developer"})
#: The key the launch is named under in the container's environment (an `AA_*` key, `agent_env`'s
#: `extra` allow-list).
LABEL_ENV = "AA_AGENT_LABEL"
_DIR_UNSAFE = re.compile(r"[^A-Za-z0-9_.-]+")


class ContainerFailed(RuntimeError):
    """A container ended without a usable `output.json`: the node's existing failure path
    (`pipeline_error` for an authoring role, the attempt's failure for a child or a researcher).

    `record` is the session's own `failure_record` - `{class, error_name,
    status_code}` - when its output carried one; `None` for an output without one and for a
    failure the host words itself."""

    def __init__(self, *args: Any, record: Mapping[str, Any] | None = None) -> None:
        super().__init__(*args)
        self.record: dict[str, Any] | None = dict(record) if record is not None else None


class BudgetExhausted(RuntimeError):
    """The run's own budget has no room for another launch."""


class AgentDirCollision(RuntimeError):
    """The agent directory a launch was about to use already holds a previous launch's files
    (`output.json`, `usage.json` or `trace.jsonl`), so its name is not unique for this run.
    Raised before any process starts, after a `refused` row and event; it travels the
    kind's failure path - a researcher or child attempt fails and its retry takes the next
    attempt's directory, a role node halts `pipeline_error`.
    """


class Process(Protocol):
    async def wait(self) -> tuple[int, str]:
        """Exit code and the stderr tail."""
        ...

    def kill(self) -> None: ...


class Runner(Protocol):
    """The process boundary: `start` a container, `output` a short command's exit code and stdout."""

    async def start(self, argv: Sequence[str]) -> Process: ...

    def output(self, argv: Sequence[str]) -> tuple[int, str]: ...


class _SubprocessProcess:
    def __init__(self, process: asyncio.subprocess.Process) -> None:
        self._process = process

    async def wait(self) -> tuple[int, str]:
        _, err = await self._process.communicate()
        code = self._process.returncode
        tail = err.decode("utf-8", errors="replace")[-STDERR_TAIL_CHARS:]
        return (code if code is not None else -1), tail

    def kill(self) -> None:
        try:
            self._process.kill()
        except ProcessLookupError:
            pass


class SubprocessRunner:
    """The real runner: `asyncio.create_subprocess_exec` for the container, `subprocess.run` for the
    short commands. Never imported by a test's path."""

    async def start(self, argv: Sequence[str]) -> Process:
        # The argv names the container's variables; their values reach the
        # runtime through its client's environment, never through the argument vector.
        # An argument vector, no shell: the container runtime's command built by
        # `containers.container_run_argv` from settings; the environment is this process's own plus
        # the allow-listed variables the argv names.
        process = await processes.spawn(
            argv,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
            env=process_environment(argv, os.environ),
        )
        return _SubprocessProcess(process)

    def output(self, argv: Sequence[str]) -> tuple[int, str]:
        # An argument vector, no shell: a short container-runtime command (`inspect`, `kill`, `ps`)
        # the dispatcher builds from constants and its own container names.
        done = processes.run(list(argv), capture_output=True, text=True, check=False, timeout=120)
        return done.returncode, done.stdout


@dataclass(frozen=True)
class AgentOutcome:
    """One launch's end: what the container wrote, how it ended, what it spent."""

    spec: AgentSpec
    name: str
    status: str
    exit_code: int
    output: AgentOutput | None
    agent_dir: Path
    elapsed_s: float
    usage: dict[str, int] = field(default_factory=dict)
    stderr_tail: str = ""

    @property
    def failure(self) -> str:
        if self.output is not None and self.output.failure:
            return self.output.failure
        if self.status == PHASE_TIMEOUT:
            return "the container was killed at its timeout"
        if self.status == PHASE_KILLED:
            return "the container was killed"
        tail = _last_line(self.stderr_tail)
        return f"the container exited {self.exit_code} without an output" + (
            f": {tail}" if tail else ""
        )

    @property
    def stderr_path(self) -> Path:
        """Where the dispatcher left the container's stderr tail (`STDERR_FILE`)."""
        return self.agent_dir / STDERR_FILE

    @property
    def diagnosis(self) -> str:
        """`failure`, then ` - stderr tail: <path>` when the container wrote anything to stderr - what
        `ContainerFailed` carries, so a halt names the file that holds the rest of the story."""
        note = f" - stderr tail: {self.stderr_path}" if self.stderr_tail.strip() else ""
        return self.failure + note


def _last_line(tail: str, limit: int = STDERR_LINE_CHARS) -> str:
    lines = tail.strip().splitlines()
    return lines[-1][-limit:] if lines else ""


def write_operator_overlay(
    agent_dir: Path, environment: str, env: Mapping[str, str] | None = None
) -> Path | None:
    """Write the operator's overlay into an agent's input and return its path,
    or `None` - and no file - when the operator's file holds nothing that travels.

    What is written is `project_config.forwardable` of the file this process reads (`AA_CONFIG`,
    else the working directory's) for `environment`: the operator's keys resolved for where the
    role runs, host-only keys left out. The agent's process is started with `AA_CONFIG` on it, so
    its `Settings`, its agents' tables and its allowed operations come through the one loader.
    """
    overlay = project_config.forwardable(project_config.load_operator(env), environment)
    if not overlay:
        return None
    path = agent_dir / INPUT_DIR / OPERATOR_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(overlay, indent=2, sort_keys=True), encoding="utf-8")
    return path


def _write_stderr(agent_dir: Path, tail: str) -> None:
    """The container's stderr tail beside `output.json`, after every exit, so a failure the agent
    wrote itself keeps the tail where the host can read it."""
    try:
        agent_dir.mkdir(parents=True, exist_ok=True)
        (agent_dir / STDERR_FILE).write_text(tail, encoding="utf-8")
    except OSError:
        pass


def default_lorekeeper_environment(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """What the in-image Lorekeeper server needs, and nothing the host keeps for itself: the
    store keys `credentials.store_environment` selects (`STORE_KEYS`, else the local store directory)
    plus the store identity `credentials.store_credentials` freezes, re-keyed under the same prefix.
    Never `LOREKEEPER_AWS_PROFILE` (a name only the host's `~/.aws` resolves), never
    `LOREKEEPER_PYTHON` (the image's
    own), never a host path such as `LOREKEEPER_CORPUS_DIR`. `agent_env`'s `lorekeeper` allow-list
    refuses the first two by construction.
    """
    source = os.environ if env is None else env
    out = store_environment(source)
    out.update(store_credentials(source))
    return out


def default_launch_credentials(label: str, remaining_s: int) -> dict[str, str]:
    return launch_credentials(os.environ, remaining_s=remaining_s, label=label)


class Unbounded:
    """A gate that admits every entrant.

    The `KIND_CHILD` gate under `agent_backend = "agentcore"`, where `Settings.developer_concurrency`
    reads `None`: every ready story starts at once, and the AgentCore runtime's concurrent-session quota
    is the remaining bound. `researcher_concurrency` reads 8 under `agentcore`, so the researcher
    gate is a semaphore there. An `asyncio.Semaphore`'s stand-in wherever `_semaphores[kind]` is
    entered - it
    satisfies `research_dispatch.Gate` - and nothing more: it holds no count, so `research_dispatch._width`
    records `config.UNBOUNDED` for it rather than a number.
    """

    async def __aenter__(self) -> None:
        return None

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        return None


def concurrency_gate(cap: int | None) -> Gate:
    """The gate for a width: `asyncio.Semaphore(cap)` (at least 1), or `Unbounded()` for `None` - the
    value `Settings.developer_concurrency` reads under `agentcore`
    (`researcher_concurrency` reads 8 there). `docker` hands in its validated
    cap and gets a semaphore."""
    if cap is None:
        return Unbounded()
    return asyncio.Semaphore(max(1, int(cap)))


class ContainerDispatcher:
    """See the module docstring. Constructing one touches no process; the runtime is probed at the
    first launch when none was given."""

    #: The environment the operator's overlay is resolved for before it is handed to an agent
    #: `local` for a container, `agentcore` in the AgentCore dispatcher.
    overlay_environment = "local"

    def __init__(
        self,
        settings: Settings,
        ledger: RunLedger,
        *,
        runtime: str | None = None,
        runner: Runner | None = None,
        credentials: Callable[[str, int], Mapping[str, str]] = default_launch_credentials,
        lorekeeper_env: Callable[[], Mapping[str, str]] = default_lorekeeper_environment,
        clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
        poll_s: float = DEFAULT_POLL_S,
    ) -> None:
        self.settings = settings
        self.ledger = ledger
        self.run_id = str(ledger["run_id"])
        self.run_dir = Path(ledger["run_dir"])
        self._runtime = runtime
        self._runner: Runner = runner if runner is not None else SubprocessRunner()
        self._credentials = credentials
        self._lorekeeper_env = lorekeeper_env
        self._clock = clock
        self._wall = wall
        self.poll_s = poll_s
        # The child gate is `Unbounded` under `agentcore`: `developer_concurrency`
        # reads `None` there; `researcher_concurrency` reads 8, elsewhere the caps.
        self._semaphores: dict[str, Gate] = {
            KIND_ROLE: asyncio.Semaphore(1),
            KIND_CHILD: concurrency_gate(settings.developer_concurrency),
            KIND_RESEARCHER: concurrency_gate(settings.researcher_concurrency),
            # The test preflight runs beside the Business Agent: its own lock, so it
            # never queues behind the `KIND_ROLE` one and never holds a role up.
            KIND_PREFLIGHT: asyncio.Semaphore(1),
        }
        self._live: dict[str, Process] = {}
        self._attempts: dict[tuple[str, str], int] = {}
        self._run_seq = 0
        self.launches: list[str] = []
        #: `role -> research jobs numbered so far`: `reserve_research_jobs`.
        self._research_jobs: dict[str, int] = {}
        self.broker = ResearchBroker(self, settings, ledger, poll_s=poll_s)

    # ---- the public surface -----------------------------------------------------------------

    @property
    def runtime(self) -> str:
        if self._runtime is None:
            from autonomous_agent.roles.sandbox import find_container_runtime

            found = find_container_runtime()
            if not found:
                raise ContainerFailed(
                    "no container runtime answers `images`; contained roles need one "
                    "(set AA_SANDBOX_RUNTIME, or AA_CONTAINED_ROLES=false)"
                )
            self._runtime = found
        return self._runtime

    def role_agent(self, role: str) -> ContainedAgent:
        """The stand-in for a role node's Agent: one launch per `invoke_async`."""
        return ContainedAgent(self, lambda: self._spec(KIND_ROLE, role, role))

    def preflight_agent(self) -> ContainedAgent:
        """The stand-in for the test preflight: a
        Developer instance - `KIND_PREFLIGHT`, role `developer`, label `developer[test_preflight]`
        - in the developer image with the workspace mounted,
        under its own cap (`TEST_PREFLIGHT_TIMEOUT_S`).
        """
        return ContainedAgent(
            self,
            lambda: dataclasses.replace(
                self._spec(KIND_PREFLIGHT, "developer", TEST_PREFLIGHT_LABEL),
                timeout_s=TEST_PREFLIGHT_TIMEOUT_S,
            ),
        )

    def integration_agent(self) -> ContainedAgent:
        """The stand-in for the integration pass: the Developer role under
        `INTEGRATION_LABEL` - `KIND_ROLE`, role `developer`, agent directory `role-integration-<n>` - in
        the developer image with the workspace and the Maven cache mounted."""
        return ContainedAgent(self, lambda: self._spec(KIND_ROLE, "developer", INTEGRATION_LABEL))

    def build_child(self, story: str, writes_under: Sequence[str] | None = None) -> ContainedAgent:
        """`DevPool`'s `build_child`: a fresh container per attempt, the attempt counted here;
        `writes_under` - the story's declared write set, its build scope - travels on the spec.
        """
        scope = tuple(writes_under) if writes_under is not None else None
        return ContainedAgent(
            self,
            lambda: dataclasses.replace(
                self._spec(KIND_CHILD, "developer", role_label("developer", story), story=story),
                scope=scope,
            ),
        )

    def build_researcher(self, role: str) -> Callable[[int, int], ContainedAgent]:
        """`dispatch()`'s `build_researcher` for one dispatching role."""

        def build(job: int, attempt: int) -> ContainedAgent:
            label = role_label(role, f"research-{job}.{attempt}")
            return ContainedAgent(
                self,
                lambda: AgentSpec(
                    kind=KIND_RESEARCHER,
                    role=role,
                    label=label,
                    attempt=attempt,
                    job=job,
                    image=self.settings.role_image(role),
                ),
            )

        return build

    def reserve_research_jobs(self, role: str, count: int) -> int:
        """Number `count` research jobs for `role` and return the offset they start after.

        A researcher's label, container name and agent directory all derive from `(role, job, attempt)`,
        and `dispatch_research` numbers jobs from 1 inside each call; the broker reserves a range here
        before every contained wave and hands it to `dispatch(job_offset=...)`, so the second wave of a
        role continues where the first stopped instead of re-using its names. Per role, per run,
        monotonic; `count <= 0` reserves nothing and returns the current offset.
        """
        offset = self._research_jobs.get(role, 0)
        self._research_jobs[role] = offset + max(0, int(count))
        return offset

    async def run_agent(self, spec: AgentSpec, task: Any) -> AgentOutcome:
        """One launch under the kind's gate. Raises only `BudgetExhausted`,
        `CredentialsUnavailable` (before any container starts) or `CancelledError`."""
        async with self._semaphores[spec.kind]:
            return await self._launch(spec, task)

    async def cancel_all(self) -> list[str]:
        """Kill every live container (SIGINT's path); returns their names."""
        names = list(self._live)
        for name in names:
            process = self._live.get(name)
            if process is not None:
                process.kill()
        return names

    def sweep(self) -> list[str]:
        """Remove whatever still carries this run's label - by label only, never by name pattern -
        and record it. Safe to call with nothing running; never raises."""
        try:
            code, out = self._runner.output(list_labelled_argv(self.runtime, self.run_id))
        except Exception:  # noqa: BLE001 - a sweep that cannot ask leaves nothing worse behind
            return []
        ids = [line.strip() for line in out.splitlines() if line.strip()] if code == 0 else []
        if ids:
            with contextlib.suppress(Exception):
                self._runner.output(remove_argv(self.runtime, ids))
        self._event({"phase": PHASE_SWEPT, "removed": len(ids), "ids": ids})
        return ids

    # ---- one launch --------------------------------------------------------------------------

    def _spec(self, kind: str, role: str, label: str, *, story: str | None = None) -> AgentSpec:
        # Attempts are counted per launch *identity* - the story, else the label (the integration
        # pass and the whole-run Developer share a role and must not share a counter).
        key = (kind, story or label)
        self._attempts[key] = self._attempts.get(key, 0) + 1
        return AgentSpec(
            kind=kind,
            role=role,
            label=label,
            attempt=self._attempts[key],
            story=story,
            image=self.settings.role_image(role),
        )

    def remaining_budget_s(self) -> int:
        # The run's limit as `budget_for` holds it (extended at the fan-out), on
        # this dispatcher's own wall clock.
        started = float(self.ledger.get("started_at") or self._wall())
        limit = budget_for(self.ledger, self.settings).limit_s
        return int(limit - (self._wall() - started))

    def timeout_for(self, spec: AgentSpec) -> int:
        remaining = self.remaining_budget_s()
        bounds = [remaining]
        if spec.timeout_s:
            bounds.append(int(spec.timeout_s))
        if self.settings.agent_timeout_s:
            bounds.append(int(self.settings.agent_timeout_s))
        timeout = min(bounds)
        if timeout <= 0:
            raise BudgetExhausted(
                f"cannot launch {spec.label}: the run's budget "
                f"({budget_for(self.ledger, self.settings).limit_s} s) is spent"
            )
        return timeout

    def mounts_for(self, spec: AgentSpec, agent_dir: Path) -> AgentMounts:
        # Every kind mounts the run's `shared/`:
        # a researcher holds no shared tool, but its `blast_radius_of` pages must be the run's, not a
        # private copy that re-fetches a page another agent already wrote.
        # The workspace stays with the code-writing kinds.
        shared = Path(self.ledger["shared"])
        if spec.kind == KIND_RESEARCHER:
            return AgentMounts(agent_dir, shared=shared)
        if spec.kind in (KIND_CHILD, KIND_PREFLIGHT) or spec.role in WORKSPACE_ROLES:
            # The seeded Maven repository reaches every kind that builds - every
            # Developer-family launch: the preflight, each story child, the
            # whole-run Developer and the integration pass. The run's build lock serialises every `mvn`
            # across its containers, and an offline `mvn -o` without the seeded repository resolves
            # nothing.
            return AgentMounts(
                agent_dir,
                shared=shared,
                workspace=Path(self.ledger["workspace"]),
                caches=self._cache_mounts(),
            )
        return AgentMounts(agent_dir, shared=shared)

    def _cache_mounts(self) -> tuple[tuple[Path, str], ...]:
        """The toolchain's dependency cache for a building kind, created if absent (docker would otherwise
        create it as root and the container's uid 1000 could not write it): `settings.maven_cache_dir` at
        `CONTAINER_M2` under Maven and `settings.npm_cache_dir` at
        `CONTAINER_NPM` under Node; `()` when the
        toolchain's cache is unset. One cache per run: the other toolchain's directory is neither mounted
        nor created. Both settings may arrive as text (`settings.json`), hence `Path()`."""
        toolchain = toolchain_for(self.settings.toolchain)
        raw = (
            self.settings.npm_cache_dir
            if toolchain.name == NODE.name
            else self.settings.maven_cache_dir
        )
        if raw is None:
            return ()
        cache = Path(raw)
        cache.mkdir(parents=True, exist_ok=True)
        return ((cache, toolchain.cache_container_dir),)

    def agent_dir_for(self, spec: AgentSpec) -> Path:
        safe = _DIR_UNSAFE.sub("-", spec.ident).strip("-") or "x"
        return self.run_dir / AGENTS_DIR / f"{spec.kind}-{safe}-{spec.attempt}"

    async def _launch(self, spec: AgentSpec, task: Any) -> AgentOutcome:
        agent_dir = self.agent_dir_for(spec)
        name = agent_container_name(self.run_id, spec.kind, spec.ident, spec.attempt)
        image = spec.image or self.settings.role_image(spec.role)
        # A directory that already holds a launch is a name reused inside this run. Refuse
        # before `docker run` - a stale `output.json` read as this launch's result would be a wrong
        # answer, and the tail would replay a previous launch's trace - and let the kind's failure
        # path carry it (a researcher or child retries under the next attempt's directory).
        prior = [
            fname for fname in (OUTPUT_FILE, USAGE_FILE, TRACE_FILE) if (agent_dir / fname).exists()
        ]
        if prior:
            self._record(spec, name, image, PHASE_REFUSED, exit_code=None, elapsed_s=0.0)
            raise AgentDirCollision(
                f"{spec.label}: agent directory {agent_dir} already holds {', '.join(prior)} from a "
                "previous launch of this run - a researcher or child must be numbered once per run"
            )
        write_agent_input(
            agent_dir, spec=spec, task=task, settings=self.settings, ledger=self.ledger
        )
        # The design role's input holds a names index of the workspace it cannot read,
        # recorded (one `names_index` event) and reused for an unchanged workspace.
        names_index.hand_over(agent_dir, spec, self.ledger, run_dir=self.run_dir)
        timeout_s = self.timeout_for(spec)
        frozen = dict(self._credentials(spec.label, timeout_s))
        region = frozen.pop("AWS_REGION", None) or self.settings.aws_region
        if not region:
            # A must-have. `Settings.from_env` refuses an empty region; settings built
            # another way reach this, and a container is never started with none.
            raise ValueError(project_config.must_have_refusal("aws_region"))
        # The operator's observability variables and the invocation id reach the container
        # (allow-listed; a header never does), so every local agent exports where the harness does.
        extra = {LABEL_ENV: spec.label}
        # What is left of the run's budget at this launch.
        extra[REMAINING_ENV] = str(max(0, self.remaining_budget_s()))
        invocation_id = str(os.environ.get(INVOCATION_ID_ENV) or "").strip()
        if invocation_id:
            extra[INVOCATION_ID_ENV] = invocation_id
        # The operator's overlay, where the container's loader reads it.
        overlay = write_operator_overlay(agent_dir, self.overlay_environment)
        if overlay is not None:
            extra[project_config.CONFIG_PATH_ENV] = (
                f"{CONTAINER_AGENT_DIR}/{INPUT_DIR}/{OPERATOR_FILE}"
            )
        env = agent_env(
            region=region,
            credentials={k: v for k, v in frozen.items() if k in CREDENTIAL_KEYS} or None,
            lorekeeper=dict(self._lorekeeper_env()),
            extra=extra,
            observability=observability_env(os.environ),
        )
        argv = agent_run_argv(
            runtime=self.runtime,
            image=image,
            name=name,
            run_id=self.run_id,
            mounts=self.mounts_for(spec, agent_dir),
            env=env,
        )
        began = self._clock()
        self._record(spec, name, image, PHASE_LAUNCHED, exit_code=None, elapsed_s=0.0)
        self.launches.append(name)
        process = await self._runner.start(argv)
        self._live[name] = process
        tail = _TraceTail(agent_dir / TRACE_FILE)
        tailer = asyncio.create_task(self._tail(tail, name))
        watcher: asyncio.Task[None] | None = None
        stop = asyncio.Event()
        if (
            spec.kind == KIND_ROLE
            and spec.role in RESEARCH_FAMILIES
            and self.settings.distributed_research
        ):
            watcher = asyncio.create_task(self.broker.watch(agent_dir, spec.role, stop))
        status = PHASE_EXITED
        code, err = -1, ""
        try:
            try:
                code, err = await asyncio.wait_for(process.wait(), timeout=timeout_s)
            except TimeoutError:
                status = PHASE_TIMEOUT
                process.kill()
                self._runner.output(kill_argv(self.runtime, name))
                code, err = await self._settle(process)
        except asyncio.CancelledError:
            status = PHASE_KILLED
            process.kill()
            with contextlib.suppress(Exception):  # the cancellation must still propagate
                self._runner.output(kill_argv(self.runtime, name))
            self._live.pop(name, None)
            self._record(spec, name, image, status, exit_code=None, elapsed_s=self._clock() - began)
            raise
        finally:
            self._live.pop(name, None)
            stop.set()
            tailer.cancel()
            if watcher is not None:
                await asyncio.gather(watcher, return_exceptions=True)
            await asyncio.gather(tailer, return_exceptions=True)
            self._merge(tail, name)
        elapsed = self._clock() - began
        _write_stderr(agent_dir, err)
        output = read_agent_output(agent_dir)
        usage = self._fold_usage(agent_dir)
        self._record(
            spec,
            name,
            image,
            status,
            exit_code=code,
            elapsed_s=elapsed,
            stderr_tail=_last_line(err),
        )
        return AgentOutcome(
            spec=spec,
            name=name,
            status=status,
            exit_code=code,
            output=output,
            agent_dir=agent_dir,
            elapsed_s=elapsed,
            usage=usage,
            stderr_tail=err,
        )

    async def _settle(self, process: Process) -> tuple[int, str]:
        try:
            return await asyncio.wait_for(process.wait(), timeout=EXIT_SETTLE_S)
        except TimeoutError:
            return -1, ""

    # ---- trace, usage, records ---------------------------------------------------------------

    async def _tail(self, tail: _TraceTail, name: str) -> None:
        while True:
            self._merge(tail, name)
            await asyncio.sleep(self.poll_s)

    def _merge(self, tail: _TraceTail, name: str) -> None:
        for event in tail.read_new():
            self._run_seq += 1
            log_audit_event(self.ledger, {**event, "container": name, "run_seq": self._run_seq})

    def _fold_usage(self, agent_dir: Path) -> dict[str, int]:
        try:
            data = json.loads((agent_dir / USAGE_FILE).read_text(encoding="utf-8"))
        except OSError, ValueError:
            return {}
        if not isinstance(data, dict):
            return {}
        for source, key in (
            ("usage_by_role", USAGE_KEY),
            ("activity_by_role", ACTIVITY_KEY),
            ("context_by_role", CONTEXT_KEY),
        ):
            table = data.get(source)
            if not isinstance(table, dict):
                continue
            target: dict[str, Any] = self.ledger.setdefault(key, {})
            for role, counts in table.items():
                if isinstance(counts, dict):
                    target[role] = _merge_counts(target.get(role), counts)
        agent_usage = data.get("agent_usage")
        return (
            {k: int(v) for k, v in agent_usage.items() if isinstance(v, int)}
            if isinstance(agent_usage, dict)
            else {}
        )

    def _record(
        self,
        spec: AgentSpec,
        name: str,
        image: str,
        status: str,
        *,
        exit_code: int | None,
        elapsed_s: float,
        stderr_tail: str | None = None,
    ) -> None:
        extra = {} if stderr_tail is None else {"stderr_tail": stderr_tail}
        row = {
            "name": name,
            "kind": spec.kind,
            "role": spec.role,
            "label": spec.label,
            "story": spec.story,
            "job": spec.job,
            "attempt": spec.attempt,
            "image": image,
            "status": status,
            "exit_code": exit_code,
            "elapsed_s": round(elapsed_s, 1),
            "at": self._wall(),
            **extra,
        }
        try:
            with (self.run_dir / CONTAINERS_FILE).open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
        except OSError:
            pass
        self._event(
            {
                "phase": status,
                "kind": spec.kind,
                "role": spec.role,
                "label": spec.label,
                "name": name,
                "image": image,
                "attempt": spec.attempt,
                "exit_code": exit_code,
                "elapsed_s": round(elapsed_s, 1),
                **extra,
            }
        )

    def _event(self, fields: dict[str, Any]) -> None:
        log_audit_event(self.ledger, {"node": CONTAINER_NODE, **fields})


def _merge_counts(existing: Any, more: Mapping[str, Any]) -> dict[str, Any]:
    """Sum the integer counters of two per-role tables; anything else is the newer value."""
    out: dict[str, Any] = dict(existing) if isinstance(existing, dict) else {}
    for key, value in more.items():
        if isinstance(value, int) and not isinstance(value, bool) and isinstance(out.get(key), int):
            out[key] = out[key] + value
        else:
            out[key] = value
    return out


class _TraceTail:
    """Reads the new complete lines of a growing `trace.jsonl` on each call."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.offset = 0
        self.carry = ""

    def read_new(self) -> list[dict[str, Any]]:
        try:
            with self.path.open("rb") as fh:
                fh.seek(self.offset)
                chunk = fh.read()
        except OSError:
            return []
        if not chunk:
            return []
        self.offset += len(chunk)
        text = self.carry + chunk.decode("utf-8", errors="replace")
        lines = text.split("\n")
        self.carry = lines.pop()
        events: list[dict[str, Any]] = []
        for line in lines:
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict):
                events.append(event)
        return events


class ContainedAgent:
    """The stand-in for an Agent whose model calls happen in a container (see the module docstring).

    `contained` is the attribute `DevPool._authored` reads to invoke directly rather than segment on the
    host; `event_loop_metrics.accumulated_usage` is what the last launch spent; `name` is the label.
    """

    contained = True

    def __init__(
        self, dispatcher: ContainerDispatcher, spec_factory: Callable[[], AgentSpec]
    ) -> None:
        self._dispatcher = dispatcher
        self._spec_factory = spec_factory
        self.event_loop_metrics = SimpleNamespace(accumulated_usage={})
        self.last_outcome: AgentOutcome | None = None
        self.spec: AgentSpec | None = None

    @property
    def name(self) -> str:
        return self.spec.label if self.spec is not None else "contained"

    async def invoke_async(
        self, task: Any, invocation_state: dict[str, Any] | None = None, **kwargs: Any
    ) -> AgentResult:
        self.spec = spec = self._spec_factory()
        outcome = await self._dispatcher.run_agent(spec, task)
        self.last_outcome = outcome
        self.event_loop_metrics.accumulated_usage = dict(outcome.usage)
        return result_of(outcome)


def result_of(outcome: AgentOutcome) -> AgentResult:
    """The `AgentResult` an in-process Agent would have returned for what the container wrote.

    A validated artifact rides in `structured_output` with its JSON as the message text (what
    `payload_of` renders either way); a prose answer is the message text alone (the gate's parser gets
    its second chance, as it does for an in-process role); anything else is `ContainerFailed`.
    """
    output = outcome.output
    if output is not None and output.ok:
        expected = _expected_model(outcome.spec)
        if output.artifact is not None:
            try:
                model = expected.model_validate(output.artifact)
            except Exception as exc:  # noqa: BLE001 - a bad artifact is a failed launch, in words
                raise ContainerFailed(
                    f"{outcome.spec.label}: the container's {output.model} does not validate as "
                    f"{expected.__name__}: {exc}"
                ) from None
            return _result_with(model)
        if output.text:
            return _agent_result(output.text)
    raise ContainerFailed(
        f"{outcome.spec.label} ({outcome.name}): {outcome.diagnosis}",
        record=output.failure_record if output is not None else None,
    )


def _result_with(model: BaseModel) -> AgentResult:
    return AgentResult(
        stop_reason="end_turn",
        message=Message(role="assistant", content=[ContentBlock(text=model.model_dump_json())]),
        metrics=EventLoopMetrics(),
        state={},
        structured_output=model,
    )


class ResearchBroker:
    """Answers a contained role's research requests on the host.

    A role container cannot start containers, so its `dispatch_research` writes
    `/agent/research/request-<n>.json` (`{"queries": [...], "dispatch": n}`) and waits for
    `digest-<n>.txt`. `watch` polls the directory while the container lives, runs the real `dispatch()`
    over the dispatcher's contained researchers - the same cap, retries and timeout, the same
    `research` events on the run ledger - and writes `render_result(record)` back atomically, so the
    tool returns exactly what it returns in process.
    """

    def __init__(
        self,
        dispatcher: ContainerDispatcher,
        settings: Settings,
        ledger: RunLedger,
        *,
        poll_s: float = DEFAULT_POLL_S,
    ) -> None:
        self._dispatcher = dispatcher
        self._settings = settings
        self._ledger = ledger
        self.poll_s = poll_s
        self.answered: list[Path] = []
        #: One research budget per dispatching role, the in-process tool's rule.
        self._budgets: dict[str, ResearchBudget] = {}

    def budget(self, role: str) -> ResearchBudget:
        if role not in self._budgets:
            self._budgets[role] = research_budget(self._settings, self._ledger)
        return self._budgets[role]

    async def watch(self, agent_dir: Path, role: str, stop: asyncio.Event) -> None:
        seen: set[str] = set()
        directory = agent_dir / RESEARCH_DIR
        while True:
            for request in sorted(directory.glob("request-*.json")) if directory.is_dir() else []:
                match = REQUEST_PATTERN.match(request.name)
                if request.name in seen or match is None:
                    continue
                seen.add(request.name)
                if (directory / DIGEST_TEMPLATE.format(n=int(match.group(1)))).exists():
                    continue  # answered before this watcher started (a resumed run, a second wrapper)
                await self.answer(request, role)
            if stop.is_set():
                return
            await asyncio.sleep(self.poll_s)

    async def answer(self, request: Path, role: str) -> Path:
        match = REQUEST_PATTERN.match(request.name)
        number = int(match.group(1)) if match else 0
        try:
            data = json.loads(request.read_text(encoding="utf-8"))
        except OSError, ValueError:
            data = {}
        queries = data.get("queries") if isinstance(data, dict) else None
        if not isinstance(queries, list):
            queries = []
        queries = [str(q) for q in queries]
        dispatch_number = int(data.get("dispatch", number)) if isinstance(data, dict) else number
        # The role's budget before `dispatch()`; a refusal is the digest file.
        budget = self.budget(role)
        admission = budget.admit(queries)
        log_refused(
            self._ledger,
            role=role,
            dispatch_number=dispatch_number,
            requested=len(queries),
            admission=admission,
            budget=budget,
        )
        if admission.refusal is not None:
            return self._write(request, number, f"error: {admission.refusal}")
        admitted, dropped, reasons = admission.split(queries)
        # The researchers of this wave are numbered after every earlier wave of the role, so
        # their labels, containers and agent directories are unique for the run (the prompt and the
        # digest the container reads keep the per-call numbering).
        offset = self._dispatcher.reserve_research_jobs(role, len(admitted))
        # `researcher_concurrency` is the cap the dispatcher applies on every backend - 8 under
        # `agentcore`, so the record's `cap` is a number there too.
        record = await dispatch(
            admitted,
            self._dispatcher.build_researcher(role),
            semaphore=concurrency_gate(self._settings.researcher_concurrency),
            retries=self._settings.research_retries,
            timeout=self._settings.research_timeout,
            ledger=self._ledger,
            dispatch_number=dispatch_number,
            cap=self._settings.researcher_concurrency,
            jobs_cap=budget.max_jobs,
            role=role,
            job_offset=offset,
            # The run's spaces stand before every question, as they do for an
            # in-process researcher; the contained researcher's own ledger holds the same record.
            preamble=research_preamble("", self._ledger),
        )
        budget.record_jobs(done_elapsed(record))
        # The questions a rule dropped are unanswered entries on this ledger and its trace.
        text = render_result(
            with_dropped(record, dropped, budget.max_jobs, ledger=self._ledger, reasons=reasons)
        )
        return self._write(request, number, text)

    def _write(self, request: Path, number: int, text: str) -> Path:
        target = request.parent / DIGEST_TEMPLATE.format(n=number)
        tmp = target.with_suffix(".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(target)
        self.answered.append(target)
        return target
