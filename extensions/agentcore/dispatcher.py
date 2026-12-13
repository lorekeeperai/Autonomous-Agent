"""The AgentCore dispatcher backend.

`AgentCoreDispatcher` is `autonomous_agent.dispatcher.ContainerDispatcher` with the process boundary
moved: `docker run` becomes `invoke_agent_runtime` on the kind's runtime
(`AA_AGENTCORE_RUNTIME_ARN_<RUNTIME>` through `constants.RUNTIME_FOR_ROLE`), a container name becomes
a `runtimeSessionId` (`session_id_for`), and a bind mount becomes a path under the shared file system
that both sides see at the same place - the ledger's `run_dir` is the EFS run directory, so the
agent directory is `agent_dir_for(spec)` exactly as the parent computes it. The scheduler (the
semaphores by kind), `ContainedAgent`, `result_of`, the trace tail and its merge, the usage fold and
`ResearchBroker` are the parent's, unchanged; what is overridden is the launch (`_launch`), the
record (`_record`, into `launches.jsonl` with `backend`, `session_id` and `runtime_arn` beside
`containers.jsonl`'s columns), the kill (`stop_runtime_session` for cancel and timeout), `cancel_all`
and `sweep`.

A launch: write the input (`write_agent_input`, then `input/settings.json` rewritten with the EFS
variant of `container_settings` and `input/overrides.json` from the invocation's overrides), record
`launched`, `invoke` the runtime with `{"action": "run", ...}` - the server accepts at once and runs
the agent on its own thread - then wait on EFS: `launch.json` carries the server's `exit_code` when
the agent is done (`output.json` precedes it, `usage.json` precedes that); every `status_probe_s` the
session is asked `{"action": "status"}`, and `none` twice in a row is a microVM that died - a fresh
one under the same id answers `none` - recorded `exited` with exit -1, the kind's failure.
`credentials.launch_credentials` is never called: the execution role refreshes itself inside the
session, which one `container`/`credentials_skipped` event per run records.

Local-first sessions:
when the ledger carries `LEDGER_ORIGIN_KEY` (`workspace_origin`: `source`, `pin`, `patches`), the
payload of a launch that `builds_in_workspace` gains `origin` - the origin's patches followed by the
story patches **landed** so far, in landing order - and after a building, non-preflight launch returns
the dispatcher lands `agents/<id>/story.patch` onto `ledger["workspace"]` (`git apply
--whitespace=nowarn`, on a thread, one landing at a time), appends it to `landed` on success and
records `efs/landed` on the trace - a missing or non-applying patch is that event with
`applied: false`, never a silent skip. Without the ledger key the payload carries no origin and
nothing is landed: the server is not asked to publish.

Overlapping stories: the landing is `local_tree.apply_patch`, so an added file the tree already holds is taken
out of the patch (`skipped_identical` / `kept_existing` on the event; `kept_existing` makes the story
partial) instead of refusing it whole; after every successful landing each story still under
`partial.landing` whose `story.patch` reverse-applies on the tree is moved to `partial.recovered`
with one `efs/recovered` event, and the ledger's `complete` comes back when nothing partial is left.

`boto3` is imported inside `Boto3SessionClient` only; a `FakeSessionClient` in the tests plays the
server. Nothing here starts a process or probes a container runtime.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from autonomous_agent.activity import log_audit_event
from autonomous_agent.agent_main import builds_in_workspace
from autonomous_agent.agent_protocol import (
    INPUT_DIR,
    KIND_PREFLIGHT,
    KIND_ROLE,
    OUTPUT_FILE,
    SETTINGS_FILE,
    TRACE_FILE,
    USAGE_FILE,
    AgentSpec,
    container_settings,
    read_agent_output,
    settings_to_json,
    write_agent_input,
)
from autonomous_agent.config import Settings, role_family
from autonomous_agent.dispatcher import (
    DEFAULT_POLL_S,
    PHASE_EXITED,
    PHASE_KILLED,
    PHASE_LAUNCHED,
    PHASE_REFUSED,
    PHASE_SWEPT,
    PHASE_TIMEOUT,
    AgentDirCollision,
    AgentOutcome,
    ContainerDispatcher,
    ContainerFailed,
    Process,
    _last_line,
    _TraceTail,
    _write_stderr,
    write_operator_overlay,
)
from autonomous_agent.grounding import names_index
from autonomous_agent.ledger import RunLedger
from autonomous_agent.nodes.dev_pool import (
    latest_landing_entries,
    note_partial,
    note_recovered,
    partial_landing_paths,
)
from autonomous_agent.roles.factory import RESEARCH_FAMILIES
from extensions.agentcore.constants import (
    BACKEND_AGENTCORE,
    EFS_NODE,
    IMAGE_NAMES,
    LAUNCH_FILE,
    LAUNCHES_FILE,
    OVERRIDES_FILE,
    PHASE_LANDED,
    PHASE_RECOVERED,
    REGION_ENV,
    RUNTIME_FOR_ROLE,
    SESSION_ID_MAX,
    SESSION_ID_MIN,
    STATUS_PROBE_S,
    STORY_PATCH,
    runtime_arn_env,
)
from extensions.agentcore.constants import tunable as constants_tunable
from extensions.agentcore.local_tree import (
    SCRATCH_DIRNAME,
    Member,
    TreeOrigin,
    apply_patch,
    land_multi,
    landing_lists,
    reverse_applies,
    run_git,
    sections_of,
    split_patch,
    touched_paths,
)

__all__ = [
    "LAUNCHES_FILE",
    "LEDGER_ORIGIN_KEY",
    "PHASE_CREDENTIALS_SKIPPED",
    "QUALIFIER_LIVE",
    "AgentCoreDispatcher",
    "Boto3SessionClient",
    "SessionClient",
    "runtime_arns_from_env",
    "session_id_for",
]

#: The one `container` event this backend adds: why no credentials were frozen for the launch.
PHASE_CREDENTIALS_SKIPPED = "credentials_skipped"
CREDENTIALS_SKIPPED_REASON = (
    "the AgentCore execution role refreshes itself inside the session, so no credentials are frozen "
    "for the launch and credentials.launch_credentials is not called; the credential horizon is the "
    "benchmark's preflight"
)
#: The endpoint qualifier every data-plane call names (the deploy publishes `live`).
QUALIFIER_LIVE: str = constants_tunable("endpoint_name")
#: The server's `status` answers (`agent_server.handle_invocation`).
STATE_RUNNING = "running"
STATE_FINISHED = "finished"
STATE_NONE = "none"
#: How many consecutive `none` answers make a dead session.
DEAD_AFTER_NONE: int = constants_tunable("dead_after_none")
#: How long after `output.json` appears the dispatcher waits for the server's exit record in
#: `launch.json` before taking the answer as it stands (the server writes it right after `run_agent`
#: returns; the parent's `_settle` gives a killed container the same grace).
SETTLE_S: float = constants_tunable("dispatcher.exit_settle_s")
_SESSION_UNSAFE = re.compile(r"[^A-Za-z0-9_-]+")
_RUN_PREFIX_CHARS = 8


class SessionClient(Protocol):
    """The data plane behind the dispatcher: `invoke` a session with a JSON payload and get the decoded
    JSON answer; `stop` a session. `Boto3SessionClient` is the real one; a fake drives the tests."""

    def invoke(
        self,
        runtime_arn: str,
        session_id: str,
        payload: Mapping[str, Any],
        qualifier: str = QUALIFIER_LIVE,
    ) -> Mapping[str, Any]: ...

    def stop(self, runtime_arn: str, session_id: str, qualifier: str = QUALIFIER_LIVE) -> None: ...


class Boto3SessionClient:
    """`SessionClient` over `boto3.client("bedrock-agentcore")`, built on first use.

    `region` is the runtimes' region (`AA_AGENTCORE_REGION` on the orchestrator); `None` leaves the
    choice to boto3's own resolution. Credentials are the execution role's - never read here. `boto3`
    is imported inside `client` and nowhere else in the module (pinned by a test), so the host suite
    and every other path run without it.
    """

    def __init__(self, region: str | None = None) -> None:
        self.region = region
        self._client: Any = None

    @property
    def client(self) -> Any:
        if self._client is None:
            import boto3  # lazy on purpose - see the class docstring

            kwargs = {"region_name": self.region} if self.region else {}
            self._client = boto3.client("bedrock-agentcore", **kwargs)
        return self._client

    def invoke(
        self,
        runtime_arn: str,
        session_id: str,
        payload: Mapping[str, Any],
        qualifier: str = QUALIFIER_LIVE,
    ) -> Mapping[str, Any]:
        response = self.client.invoke_agent_runtime(
            agentRuntimeArn=runtime_arn,
            runtimeSessionId=session_id,
            qualifier=qualifier,
            contentType="application/json",
            accept="application/json",
            payload=json.dumps(dict(payload)).encode("utf-8"),
        )
        body = response["response"].read()
        text = body.decode("utf-8") if isinstance(body, bytes) else str(body)
        decoded = json.loads(text) if text.strip() else {}
        if not isinstance(decoded, Mapping):
            return {"error": f"the session answered a {type(decoded).__name__}, not an object"}
        return decoded

    def stop(self, runtime_arn: str, session_id: str, qualifier: str = QUALIFIER_LIVE) -> None:
        self.client.stop_runtime_session(
            agentRuntimeArn=runtime_arn, runtimeSessionId=session_id, qualifier=qualifier
        )


def _segment(text: str) -> str:
    return _SESSION_UNSAFE.sub("-", str(text)).strip("-") or "x"


def session_id_for(
    run_id: str,
    kind: str,
    ident: str,
    attempt: int,
    token: Callable[[], uuid.UUID] = uuid.uuid4,
) -> str:
    """`<run8>-<kind>-<ident>-<attempt>-<uuid4 hex>`, sanitised to `[A-Za-z0-9_-]`, within
    `SESSION_ID_MIN`..`SESSION_ID_MAX`.

    The first four parts are the container name's (`containers.agent_container_name`), so a session is
    readable in a record the way a container is; the token makes the id unique across retries of a
    name, which `InvokeAgentRuntime` needs - a session id names one microVM for its lifetime, and a
    retried attempt must not land on the previous one's. `runtimeSessionId` has no charset in the
    botocore model (min 33, max 256), but the memory `sessionId` and the audit prefix derived from it
    do, so the charset is kept anyway. A long identifier is cut, never the attempt or the token.
    """
    run8 = _segment(run_id)[:_RUN_PREFIX_CHARS]
    suffix = f"-{int(attempt)}-{token().hex}"
    head = f"{run8}-{_segment(kind)}-"
    room = SESSION_ID_MAX - len(head) - len(suffix)
    body = _segment(ident)[: max(1, room)]
    session_id = f"{head}{body}{suffix}"
    if len(session_id) < SESSION_ID_MIN:  # unreachable with a 32-hex token; kept as the contract
        session_id = session_id.ljust(SESSION_ID_MIN, "0")
    return session_id


def runtime_arns_from_env(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """`runtime -> ARN` for every role runtime whose `AA_AGENTCORE_RUNTIME_ARN_<RUNTIME>` is set in
    `env` (`os.environ` by default; the deploy sets them on the orchestrator runtime). A missing
    runtime is simply absent: the launch that needs it is refused by name (`ContainerFailed`)."""
    source = os.environ if env is None else env
    out: dict[str, str] = {}
    for runtime in dict.fromkeys(RUNTIME_FOR_ROLE.values()):
        value = source.get(runtime_arn_env(runtime), "").strip()
        if value:
            out[runtime] = value
    return out


class _SessionDead(RuntimeError):
    """Raised inside the wait when the session answered `none` `DEAD_AFTER_NONE` times in a row."""


class _NoContainers:
    """The parent's `Runner` seam, refusing: this backend starts no container and runs no `docker`
    command, so any inherited path that reaches the seam is a defect named here."""

    async def start(self, argv: Sequence[str]) -> Process:
        raise ContainerFailed("the AgentCore backend starts no container: " + " ".join(argv))

    def output(self, argv: Sequence[str]) -> tuple[int, str]:
        raise ContainerFailed("the AgentCore backend runs no container command: " + " ".join(argv))


def _no_credentials(label: str, remaining_s: int) -> Mapping[str, str]:
    raise ContainerFailed(
        f"{label}: the AgentCore backend freezes no credentials ({CREDENTIALS_SKIPPED_REASON})"
    )


#: The ledger key `run_arm_x` sets for a local-first run: a mapping with `source`, `pin` and
#: optional `patches`, the shape of `local_tree.TreeOrigin.to_json()`.
LEDGER_ORIGIN_KEY = "workspace_origin"
#: How many lines of `git apply`'s stderr a failed landing records.
LAND_ERROR_LINES = 5


def _unlanded_paths(result: Mapping[str, Any], text: str, members: Sequence[Member]) -> list[str]:
    """The paths of a patch that are not in the tree as the patch wrote them, when the rest of it
    landed, relative to the workspace root: the added files kept
    as the tree had them and, under members, every path of a section that did not apply
    (`<dest>/<path>`; `scratch/<repo>/<path>` for a repository no member names). `[]` when the patch
    landed whole and when nothing of it landed - the landing fact is then the story's."""
    repos = result.get("repos")
    if not isinstance(repos, list):
        return _kept_existing(result) if result.get("applied") else []
    if not any(r.get("applied") for r in repos):
        return []
    dest = {member.repo: member.dest for member in members}
    sections = split_patch(text)
    paths: list[str] = []
    for one in repos:
        repo = str(one.get("repo"))
        root = dest.get(repo, f"{SCRATCH_DIRNAME}/{repo}" if repo else "")
        if one.get("applied"):
            inner = [str(p) for p in one.get("kept_existing") or ()]
        else:
            cut = len(repo) + 1 if repo else 0
            inner = [p[cut:] for p in touched_paths(sections.get(repo, ""))]
        paths.extend(f"{root}/{p}" if root else p for p in inner)
    return list(dict.fromkeys(paths))


def _kept_existing(result: Mapping[str, Any]) -> list[str]:
    """The `kept_existing` paths of a landing result, `[]` without them."""
    return [str(p) for p in result.get("kept_existing") or ()]


class AgentCoreDispatcher(ContainerDispatcher):
    """See the module docstring. Constructing one touches nothing: the boto3 client is built at the
    first data-plane call, the runtime ARNs are read from the environment once, and `runtime` is the
    backend's name - never a probe for docker."""

    overlay_environment = "agentcore"

    def __init__(
        self,
        settings: Settings,
        ledger: RunLedger,
        *,
        client: SessionClient | None = None,
        runtime_arns: Mapping[str, str] | None = None,
        invocation_id: str | None = None,
        overrides: Mapping[str, Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
        poll_s: float = DEFAULT_POLL_S,
        status_probe_s: float = STATUS_PROBE_S,
    ) -> None:
        super().__init__(
            settings,
            ledger,
            runtime=BACKEND_AGENTCORE,
            runner=_NoContainers(),
            credentials=_no_credentials,
            lorekeeper_env=dict,
            clock=clock,
            wall=wall,
            poll_s=poll_s,
        )
        self._client: SessionClient = (
            client
            if client is not None
            else Boto3SessionClient(os.environ.get(REGION_ENV) or settings.aws_region)
        )
        self.runtime_arns: dict[str, str] = (
            dict(runtime_arns) if runtime_arns is not None else runtime_arns_from_env()
        )
        self.invocation_id = str(invocation_id or ledger.get("invocation_id") or self.run_id)
        self.overrides: dict[str, Any] = dict(overrides) if overrides else {}
        self.status_probe_s = float(status_probe_s)
        #: `session_id -> runtime ARN` of every session this dispatcher has invoked and not yet
        #: recorded terminal (the parent's `_live`, which stays empty here).
        self._sessions: dict[str, str] = {}
        #: Sessions `stop` was called for, so a wait on one ends at its next poll.
        self._stopped: set[str] = set()
        #: The story patches landed on `ledger["workspace"]`, in landing order; every later
        #: building payload carries them after the origin's own patches.
        self.landed: list[str] = []
        #: Two landings never overlap: each is a `git apply` on the one orchestrator tree.
        self._land_lock = asyncio.Lock()
        self._credentials_noted = False

    # ---- the public surface -----------------------------------------------------------------

    async def cancel_all(self) -> list[str]:
        """Stop every live session (SIGINT's path); returns their ids. The waits end at their next
        poll as the kind's failure, as a killed container's `wait` returns to the parent."""
        ids = list(self._sessions)
        for session_id in ids:
            self._stop(self._sessions[session_id], session_id)
        return ids

    def sweep(self) -> list[str]:
        """Stop every session this run recorded `launched` without a terminal row in `launches.jsonl`
        - the file is the record, no listing by label exists on the data plane - plus any this instance
        still holds live, write each a `swept` row and the one `swept` event. Idempotent (a swept row is
        terminal); safe with nothing launched; never raises."""
        live: dict[str, tuple[str | None, dict[str, Any]]] = {}
        for row in self._read_rows():
            session_id = row.get("session_id") or row.get("name")
            if not isinstance(session_id, str):
                continue
            if row.get("status") == PHASE_LAUNCHED:
                arn = row.get("runtime_arn")
                live[session_id] = (arn if isinstance(arn, str) else None, row)
            elif row.get("status") in (PHASE_EXITED, PHASE_KILLED, PHASE_TIMEOUT, PHASE_SWEPT):
                live.pop(session_id, None)
        for session_id, arn in self._sessions.items():
            live.setdefault(session_id, (arn, {"name": session_id, "session_id": session_id}))
        swept: list[str] = []
        failed: list[str] = []
        for session_id, (arn, row) in live.items():
            if not self._stop(arn or "", session_id):
                failed.append(session_id)
            swept.append(session_id)
            self._append_row(
                {
                    **row,
                    "status": PHASE_SWEPT,
                    "exit_code": None,
                    "elapsed_s": 0.0,
                    "at": self._wall(),
                    "backend": BACKEND_AGENTCORE,
                    "session_id": session_id,
                    "runtime_arn": arn,
                }
            )
        self._sessions.clear()
        event: dict[str, Any] = {
            "phase": PHASE_SWEPT,
            "removed": len(swept),
            "ids": swept,
            "backend": BACKEND_AGENTCORE,
        }
        if failed:
            event["stop_failed"] = failed
        self._event(event)
        return swept

    # ---- one launch --------------------------------------------------------------------------

    def _runtime_of(self, spec: AgentSpec) -> str | None:
        return RUNTIME_FOR_ROLE.get(role_family(spec.role))

    def _arn_of(self, spec: AgentSpec) -> str | None:
        runtime = self._runtime_of(spec)
        return self.runtime_arns.get(runtime) if runtime else None

    def _arn_for(self, spec: AgentSpec) -> tuple[str, str]:
        """`(runtime, ARN)` for the launch, or `ContainerFailed` naming what is missing."""
        runtime = self._runtime_of(spec)
        if runtime is None:
            known = ", ".join(sorted(RUNTIME_FOR_ROLE))
            raise ContainerFailed(
                f"cannot launch {spec.label}: no AgentCore runtime is mapped for role "
                f"{spec.role!r} (RUNTIME_FOR_ROLE knows {known})"
            )
        arn = self.runtime_arns.get(runtime)
        if not arn:
            raise ContainerFailed(
                f"cannot launch {spec.label}: no runtime ARN for the {runtime} runtime - set "
                f"{runtime_arn_env(runtime)} (the deploy sets it on the orchestrator runtime)"
            )
        return runtime, arn

    def _image_of(self, spec: AgentSpec) -> str:
        runtime = self._runtime_of(spec)
        return IMAGE_NAMES[runtime] if runtime else (spec.image or "")

    def _note_credentials_skipped(self) -> None:
        if self._credentials_noted:
            return
        self._credentials_noted = True
        self._event(
            {
                "phase": PHASE_CREDENTIALS_SKIPPED,
                "backend": BACKEND_AGENTCORE,
                "reason": CREDENTIALS_SKIPPED_REASON,
            }
        )

    def _write_input(self, agent_dir: Path, spec: AgentSpec, task: Any) -> None:
        """`write_agent_input`, then `settings.json` rewritten with the EFS variant (the agent's own
        directory on the shared mount; `maven_cache_dir` as the host has it, a path both sides see)
        and `overrides.json` from the invocation (the server merges image -> type config -> overrides).
        """
        write_agent_input(
            agent_dir, spec=spec, task=task, settings=self.settings, ledger=self.ledger
        )
        # The design role's input holds a names index of the workspace it cannot read,
        # recorded (one `names_index` event) and reused for an unchanged workspace.
        names_index.hand_over(agent_dir, spec, self.ledger, run_dir=self.run_dir)
        inp = agent_dir / INPUT_DIR
        efs_settings = container_settings(
            self.settings, agent_dir=agent_dir, maven_cache_dir=self.settings.maven_cache_dir
        )
        (inp / SETTINGS_FILE).write_text(
            json.dumps(settings_to_json(efs_settings), indent=2, default=str), encoding="utf-8"
        )
        (inp / OVERRIDES_FILE).write_text(
            json.dumps(self.overrides, indent=2, default=str), encoding="utf-8"
        )
        # The operator's overlay this flow reads (`AA_CONFIG`: the invocation's
        # `operator.json` the orchestrator wrote from `overrides.project`) goes into the session's
        # input; the session's server names it for the role. Nothing to send: no file.
        write_operator_overlay(agent_dir, self.overlay_environment)

    def _origin(self) -> Mapping[str, Any] | None:
        """The ledger's `workspace_origin`, or `None` for a run that is not local-first."""
        origin = self.ledger.get(LEDGER_ORIGIN_KEY)
        return origin if isinstance(origin, Mapping) else None

    def _lands(self, spec: AgentSpec) -> bool:
        """Whether this launch's patch is landed afterwards: a local-first run, a building kind that
        is not the test preflight (which publishes nothing)."""
        return (
            self._origin() is not None
            and spec.kind != KIND_PREFLIGHT
            and builds_in_workspace(spec.kind, spec.role, spec.label)
        )

    def _payload(self, spec: AgentSpec, agent_dir: Path, session_id: str) -> dict[str, Any]:
        origin = self._origin()
        payload: dict[str, Any] = {
            "action": "run",
            "agent_dir": str(agent_dir),
            "shared": str(self.ledger["shared"]),
            "invocation_id": self.invocation_id,
            "launch_id": session_id,
            "label": spec.label,
            "kind": spec.kind,
            "role": spec.role,
            "story": spec.story,
            "job": spec.job,
            "attempt": spec.attempt,
        }
        if origin is None:
            # Under `workspace_origin` no kind is
            # handed `workspace`: the orchestrator's tree is its own local disk, a path the server's
            # `efs.under` check refuses (`reason: path`). A building kind materialises
            # the origin instead; the other kinds never read a workspace.
            payload["workspace"] = str(self.ledger["workspace"])
        if origin is not None and builds_in_workspace(spec.kind, spec.role, spec.label):
            payload["origin"] = {
                "source": str(origin["source"]),
                "pin": str(origin["pin"]),
                "patches": [*(str(p) for p in origin.get("patches") or ()), *self.landed],
            }
            # A multirepo origin's members travel with it; a single-tree
            # origin's payload carries none.
            if origin.get("members"):
                payload["origin"]["members"] = [dict(m) for m in origin["members"]]
        return payload

    def _members(self) -> tuple[Member, ...]:
        """The ledger origin's members; empty for a single tree or no origin."""
        origin = self._origin()
        if origin is None or not origin.get("members"):
            return ()
        return TreeOrigin.from_json(origin).members

    def _land_members(self, root: Path, members: Sequence[Member], text: str) -> dict[str, Any]:
        """`land_multi` on the root: `repos` the per-repository results, `applied` when
        every section applied, `files` the sum over the applied sections, `error` the failed
        sections' reasons; `skipped_identical` / `kept_existing` `<repo>/<path>`, only when
        non-empty."""
        repos = land_multi(root, members, text)
        result: dict[str, Any] = {
            "applied": all(r["applied"] for r in repos),
            "files": sum(int(r["files"]) for r in repos),
            "repos": repos,
        }
        for key in ("skipped_identical", "kept_existing"):
            paths = [f"{r['repo']}/{p}" for r in repos for p in r.get(key) or ()]
            if paths:
                result[key] = paths
        failed = [f"{r['repo']}: {r['error']}" for r in repos if not r["applied"]]
        if failed:
            result["error"] = "\n".join(failed)
        return result

    def land(self, agent_dir: Path, spec: AgentSpec) -> dict[str, Any]:
        """Land `agent_dir / story.patch` on `ledger["workspace"]` and record `efs/landed`.
        Returns the event's own fields: `applied`, and `files` (the paths the patch touches) or
        `error` (`no story.patch`, or the tail of `git apply`'s stderr), and
        `unlanded_paths` when part of the patch landed and part did not (`_unlanded_paths`; the
        ledger's landing entry carries them as `paths`). An empty patch is a success
        that changes nothing; only a patch that changed the tree joins `landed` (a later
        `materialise` applies every patch it is handed, and `git apply` refuses an empty one).
        Synchronous: `_launch` runs it on a thread under the landing lock."""
        patch = agent_dir / STORY_PATCH
        result: dict[str, Any]
        text = ""
        if not patch.exists():
            result = {"applied": False, "error": f"no {STORY_PATCH}"}
        else:
            text = patch.read_text(encoding="utf-8")
            members = self._members()
            if not text.strip():
                result = {"applied": True, "files": 0}
            elif members:
                # A repository-prefixed patch, split and landed per clone;
                # it joins `landed` when any section applied (a later `materialise` re-splits it and
                # records the sections that fail).
                result = self._land_members(Path(self.ledger["workspace"]), members, text)
                if any(r["applied"] for r in result["repos"]):
                    self.landed.append(str(patch))
            else:
                # A duplicate added file never refuses the whole patch.
                applied = apply_patch(run_git, text, Path(self.ledger["workspace"]))
                if applied.applied:
                    result = {"applied": True, "files": applied.files, **landing_lists(applied)}
                    self.landed.append(str(patch))
                else:
                    lines = [line for line in applied.error.splitlines() if line.strip()]
                    result = {
                        "applied": False,
                        "error": "\n".join(lines[-LAND_ERROR_LINES:]),
                        **landing_lists(applied),
                    }
        #: The landing result per path - what a claim on one path reads.
        unlanded = _unlanded_paths(result, text, self._members())
        if unlanded:
            result["unlanded_paths"] = unlanded
        log_audit_event(
            self.ledger,
            {
                "node": EFS_NODE,
                "phase": PHASE_LANDED,
                "role": spec.label,
                "story": spec.story,
                "patch": str(patch),
                **result,
            },
        )
        #: A story patch that did not land makes the run partial;
        #: so does one that landed but kept the tree's differing version of an added file.
        kept = _kept_existing(result)
        if spec.story and (not result.get("applied") or kept):
            error = (result.get("error") or "") if not result.get("applied") else ""
            landing: dict[str, Any] = {
                "story": spec.story,
                "error": error or f"kept existing: {', '.join(kept)}",
            }
            if patch.exists():
                landing["patch"] = str(patch)
            if unlanded:
                landing["paths"] = unlanded
            #: The entry says which attempt it is of - recovery reads the latest one.
            landing["attempt"] = spec.attempt
            note_partial(self.ledger, landing=landing)
        elif result.get("applied"):
            self._recover_landings(spec)
        return result

    def _present(self, text: str, paths: Sequence[str] | None = None) -> bool:
        """Every change of `text` is already on `ledger["workspace"]`: `git apply --check -R` passes
        (per repository section under members, each in its clone). With `paths`
        - the workspace-relative paths a landing recorded as not in the tree - only the
        sections of the patch for those paths are checked: the rest of the patch landed, and a later
        story may have edited it since. Paths none of which the patch has a section for check
        the whole patch."""
        root = Path(self.ledger["workspace"])
        members = self._members()
        if not members:
            if paths:
                text = sections_of(text, paths) or text
            return root.is_dir() and reverse_applies(run_git, text, root)
        sections = split_patch(text)
        by_repo = {member.repo: member for member in members}
        if paths:
            narrowed: dict[str, str] = {}
            for repo, section in sections.items():
                member = by_repo.get(repo)
                dest = member.dest if member is not None else f"{SCRATCH_DIRNAME}/{repo}"
                cut = len(dest) + 1
                inner = [p[cut:] for p in paths if p.startswith(f"{dest}/")]
                part = sections_of(section, [f"{repo}/{p}" if repo else p for p in inner])
                if part:
                    narrowed[repo] = part
            sections = narrowed or sections
        for repo, section in sections.items():
            member = by_repo.get(repo)
            path = root / (member.dest if member is not None else f"{SCRATCH_DIRNAME}/{repo}")
            if not (path / ".git").exists() or not reverse_applies(run_git, section, path, strip=2):
                return False
        return bool(sections)

    def _recover_landings(self, spec: AgentSpec) -> list[str]:
        """After a successful landing (under the landing lock): every story still under
        `partial.landing` whose recorded `story.patch` reverse-applies cleanly on the tree - the
        sections of it for the entry's recorded `paths`, when it has them - is present after all:
        `note_recovered` moves it to `partial.recovered` and one `efs/recovered` event is
        written. An entry without a readable, non-empty patch stays. Returns the recovered stories.
        The patch and the paths are those of the story's latest attempt
        (`latest_landing_entries`) - an earlier attempt's paths are not checked against a later
        patch, and an earlier attempt of which nothing landed does not force the whole-patch check;
        entries that carry no attempt number are all read.
        """
        latest: dict[str, str] = {}
        for story, entries in latest_landing_entries(self.ledger).items():
            for entry in entries:
                if entry.get("patch"):
                    latest[story] = str(entry["patch"])
        #: A story that landed in part is checked on its recorded paths only.
        unlanded = partial_landing_paths(self.ledger)
        recovered: list[str] = []
        for story, patch_path in latest.items():
            try:
                text = Path(patch_path).read_text(encoding="utf-8")
            except OSError:
                continue
            try:
                present = bool(text.strip()) and self._present(text, unlanded.get(story))
            except OSError:
                present = False
            if not present:
                continue
            note_recovered(self.ledger, story, spec.label)
            log_audit_event(
                self.ledger,
                {"node": EFS_NODE, "phase": PHASE_RECOVERED, "story": story, "by": spec.label},
            )
            recovered.append(story)
        return recovered

    async def _land(self, agent_dir: Path, spec: AgentSpec) -> None:
        """`land` on a thread (a large patch never blocks the loop), one landing at a time."""
        async with self._land_lock:
            await asyncio.to_thread(self.land, agent_dir, spec)

    async def _launch(self, spec: AgentSpec, task: Any) -> AgentOutcome:
        runtime, runtime_arn = self._arn_for(spec)
        agent_dir = self.agent_dir_for(spec).absolute()
        session_id = session_id_for(self.run_id, spec.kind, spec.ident, spec.attempt)
        image = self._image_of(spec)
        # As the parent: a directory that already holds a launch is a name reused inside this
        # run; refused before any session starts, the kind's failure path carries it.
        prior = [
            fname for fname in (OUTPUT_FILE, USAGE_FILE, TRACE_FILE) if (agent_dir / fname).exists()
        ]
        if prior:
            self._record(spec, session_id, image, PHASE_REFUSED, exit_code=None, elapsed_s=0.0)
            raise AgentDirCollision(
                f"{spec.label}: agent directory {agent_dir} already holds {', '.join(prior)} from a "
                "previous launch of this run - a researcher or child must be numbered once per run"
            )
        self._write_input(agent_dir, spec, task)
        timeout_s = self.timeout_for(spec)
        self._note_credentials_skipped()
        began = self._clock()
        self._record(spec, session_id, image, PHASE_LAUNCHED, exit_code=None, elapsed_s=0.0)
        self.launches.append(session_id)
        self._sessions[session_id] = runtime_arn
        tail = _TraceTail(agent_dir / TRACE_FILE)
        tailer = asyncio.create_task(self._tail(tail, session_id))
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
                await self._start(spec, runtime, runtime_arn, session_id, agent_dir)
                code, err = await asyncio.wait_for(
                    self._await_exit(agent_dir, runtime_arn, session_id), timeout=timeout_s
                )
            except TimeoutError:
                status = PHASE_TIMEOUT
                self._stop(runtime_arn, session_id)
                code, err = self._exit_record(agent_dir) or (-1, "")
            except _SessionDead as dead:
                code, err = -1, str(dead)
        except asyncio.CancelledError:
            status = PHASE_KILLED
            with contextlib.suppress(Exception):  # the cancellation must still propagate
                self._stop(runtime_arn, session_id)
            self._sessions.pop(session_id, None)
            self._record(
                spec, session_id, image, status, exit_code=None, elapsed_s=self._clock() - began
            )
            # A killed launch is landed too when the server published before the stop: a partial
            # story is still the record. A missing patch is not recorded here - the session was
            # cut short, the kill is the record of that.
            if self._lands(spec) and (agent_dir / STORY_PATCH).exists():
                with contextlib.suppress(Exception):
                    await self._land(agent_dir, spec)
            raise
        finally:
            self._sessions.pop(session_id, None)
            stop.set()
            tailer.cancel()
            if watcher is not None:
                await asyncio.gather(watcher, return_exceptions=True)
            await asyncio.gather(tailer, return_exceptions=True)
            self._merge(tail, session_id)
        elapsed = self._clock() - began
        _write_stderr(agent_dir, err)
        output = read_agent_output(agent_dir)
        usage = self._fold_usage(agent_dir)
        if self._lands(spec):
            await self._land(agent_dir, spec)
        self._record(
            spec,
            session_id,
            image,
            status,
            exit_code=code,
            elapsed_s=elapsed,
            stderr_tail=_last_line(err),
        )
        return AgentOutcome(
            spec=spec,
            name=session_id,
            status=status,
            exit_code=code,
            output=output,
            agent_dir=agent_dir,
            elapsed_s=elapsed,
            usage=usage,
            stderr_tail=err,
        )

    async def _start(
        self, spec: AgentSpec, runtime: str, runtime_arn: str, session_id: str, agent_dir: Path
    ) -> None:
        """The `run` invocation; the server answers `accepted` at once or the launch is refused.
        A refusal or a failed call is the launch's own failure (`exited` -1, the tail in `stderr.txt`),
        raised as `ContainerFailed` after the record - the kind's path, as a container that could not
        start."""
        payload = self._payload(spec, agent_dir, session_id)
        try:
            answer = await asyncio.to_thread(self._client.invoke, runtime_arn, session_id, payload)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            raise _SessionDead(
                f"invoke_agent_runtime on the {runtime} runtime failed for session {session_id}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        if not answer.get("accepted"):
            reason = answer.get("reason") or answer.get("error") or json.dumps(dict(answer))
            raise _SessionDead(
                f"the {runtime} runtime refused the launch of session {session_id}: {reason}"
            )

    async def _await_exit(
        self, agent_dir: Path, runtime_arn: str, session_id: str
    ) -> tuple[int, str]:
        """Wait for the server's exit record on EFS, probing the session's liveness meanwhile.

        Done when `launch.json` carries `exit_code` (the server writes it after `run_agent` returned,
        so `output.json` and `usage.json` are complete), when `status` answers `finished`, or when a
        `stop` of this session has been issued (`cancel_all`). `output.json` without the exit record
        waits `SETTLE_S` for it, then stands. `none` `DEAD_AFTER_NONE` times in a row is
        `_SessionDead`; any other answer, and a probe that fails, is not a miss and ends the streak -
        a throttled probe between two `none`s is not a dead session.
        """
        last_probe = self._clock()
        misses = 0
        settle_at: float | None = None
        while True:
            exit_record = self._exit_record(agent_dir)
            if exit_record is not None:
                return exit_record
            if session_id in self._stopped:
                return -1, f"session {session_id} was stopped by cancel_all"
            if (agent_dir / OUTPUT_FILE).exists():
                if settle_at is None:
                    settle_at = self._clock() + SETTLE_S
                elif self._clock() >= settle_at:
                    return 0, ""
            if self._clock() - last_probe >= self.status_probe_s:
                last_probe = self._clock()
                state, exit_code = await self._probe(runtime_arn, session_id)
                if state == STATE_NONE:
                    misses += 1
                    if misses >= DEAD_AFTER_NONE:
                        self._stop(runtime_arn, session_id)  # release the microVM that answered
                        raise _SessionDead(
                            f"session {session_id} answered `none` to {misses} status probes in a "
                            "row: the microVM is gone without an exit record"
                        )
                else:
                    misses = 0
                if state == STATE_FINISHED:
                    return self._exit_record(agent_dir) or (
                        exit_code if exit_code is not None else 0,
                        "",
                    )
            await asyncio.sleep(self.poll_s)

    async def _probe(self, runtime_arn: str, session_id: str) -> tuple[str | None, int | None]:
        try:
            answer = await asyncio.to_thread(
                self._client.invoke, runtime_arn, session_id, {"action": "status"}
            )
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - a failed probe is not a dead session
            return None, None
        state = answer.get("state")
        exit_code = answer.get("exit_code")
        return (
            str(state) if state is not None else None,
            (
                int(exit_code)
                if isinstance(exit_code, int) and not isinstance(exit_code, bool)
                else None
            ),
        )

    def _exit_record(self, agent_dir: Path) -> tuple[int, str] | None:
        """`(exit_code, stderr_tail)` from `launch.json` once the server wrote the exit, else None."""
        try:
            data = json.loads((agent_dir / LAUNCH_FILE).read_text(encoding="utf-8"))
        except OSError, ValueError:
            return None
        if not isinstance(data, dict):
            return None
        code = data.get("exit_code")
        if not isinstance(code, int) or isinstance(code, bool):
            return None
        tail = data.get("stderr_tail")
        return code, str(tail) if isinstance(tail, str) else ""

    def _stop(self, runtime_arn: str, session_id: str) -> bool:
        """`stop_runtime_session`; never raises (a session already gone is nothing to stop). Marks the
        session so its wait ends at the next poll."""
        self._stopped.add(session_id)
        try:
            self._client.stop(runtime_arn, session_id)
        except Exception:  # noqa: BLE001 - the stop is best effort, the record says what happened
            return False
        return True

    # ---- records -----------------------------------------------------------------------------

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
        """The parent's row and event with `backend`, `session_id` and `runtime_arn` added, the row
        into `launches.jsonl` (`LAUNCHES_FILE`) where the docker backend writes `containers.jsonl`.
        `name` is the session id. The parent's `_record` is not called: the file name is fixed there.
        """
        extra = {} if stderr_tail is None else {"stderr_tail": stderr_tail}
        columns = {
            "backend": BACKEND_AGENTCORE,
            "session_id": name,
            "runtime_arn": self._arn_of(spec),
        }
        self._append_row(
            {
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
                **columns,
                **extra,
            }
        )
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
                **columns,
                **extra,
            }
        )

    def _append_row(self, row: Mapping[str, Any]) -> None:
        try:
            with (self.run_dir / LAUNCHES_FILE).open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(dict(row)) + "\n")
        except OSError:
            pass

    def _read_rows(self) -> list[dict[str, Any]]:
        try:
            text = (self.run_dir / LAUNCHES_FILE).read_text(encoding="utf-8")
        except OSError:
            return []
        rows: list[dict[str, Any]] = []
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                rows.append(row)
        return rows
