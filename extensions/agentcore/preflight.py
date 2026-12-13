"""The one AgentCore preflight: what stands in for the canary, the bubblewrap measurement, the IMDS
probe, the store probe's container and the credential horizon when the backend is `agentcore`.

Eight checks, each `{"ok", "detail", ...}` under its own key (`CHECKS`), one verdict (`PreflightVerdict`)
whose `refusal` names every failed check - the benchmark prints `line()` and refuses before the gate
and before `run-meta.json`, exactly where the docker-backend checks refuse; the orchestrator calls
`agentcore_preflight(**facts)` through `orchestrator_server.run_preflight`, whose contract (`ok`,
`refusal`) this dataclass fits.

* `endpoints` - every runtime named by `AA_AGENTCORE_RUNTIME_ARN_*` has its `live` endpoint `READY`
  (`get_agent_runtime_endpoint`), and at the expected image digest when the caller knows one
  (`get_agent_runtime` on the endpoint's version; the `containerUri` the deploy pins by digest).
* `efs` - the shared file system is writable: a marker under `invocations/_preflight/` written, read
  back and removed (`InvocationState.list_all` skips that directory).
* `config_mount` - the orchestrator's view of the configuration (a runtime mounts
  two access points, the orchestrator `aa-shared` and `aa-config-admin`): the admin mount is present
  and accepts a write (the one writer's mount; `publish_config` needs it), and `/mnt/aa-config` is
  absent - a present one would be a third mount. The per-type read-only lock (IAM without
  `ClientWrite`, a 1001:1001 owner) is the deploy's property, pinned by the builders' tests, not
  probed from a session that does not mount it.
* `memory` - the memory resource `AA_AGENTCORE_MEMORY_ID` names is `ACTIVE` (`get_memory`); no id
  configured is not a failure (memory is optional per deployment) and says so.
* `store` - the in-image Lorekeeper server answers `tools/list` with the roles' tools under the
  execution role's identity: `arm_store_probe.run_store_probe` over the bare server argv
  (`/usr/bin/python3.12 -m lorekeeper.cli serve`, no container) with the store keys
  `credentials.store_environment` selects; no store configured is `not run`.
* `maven_snapshot` - `<root>/m2/current`
  resolves to a snapshot holding `m2/repository` whose `digest.txt` equals `arm_cache.describe_baseline`'s
  digest of it and, when the client sent `expected_m2_digest` (its local snapshot's digest), equals
  that too; absent or mismatched refuses before any arm is paid for - a warm-looking run that is cold
  would be measured as warm. Seeding is `deploy publish-m2-snapshot <dir>`.
  Skipped - green, `skipped: toolchain node` - for a corpus whose toolchain is not Maven:
  nothing reads a Maven snapshot there.
* `budget` - the declared budget fits the session lifetime minus the margin
  (`budget_s <= max_lifetime_s - LIFETIME_MARGIN_S`), the credential horizon's shape.
* `models` - each role runtime's execution role
  may invoke its role's resolved model: for business / architect_design / developer the model id the
  orchestrator would resolve (`AA_MODEL_<ROLE>` ... `ROLE_MODEL_DEFAULTS`, `config.resolve_models`),
  the role's runtime's `roleArn` (`get_agent_runtime`), and `iam.simulate_principal_policy` on
  `bedrock:InvokeModelWithResponseStream` over the foundation-model and inference-profile ARNs; any
  decision but `allowed` refuses, naming `<role>: <model> <decision> under <role arn>`. A Converse
  probe under the harness's own credentials would not see what a role's execution role
  lacks. A fault of the simulation itself (AccessDenied, no client), a runtime ARN missing from
  the environment or a runtime naming no role is `not run` with the reason - green, like `store`.

Pure over injected clients and callables: the control-plane client, the store probe and its runner, the
roots, the IAM client (`models`, built lazily). `boto3` is imported only by `default_control_client`
and `default_iam_client`, never at import time.
"""

from __future__ import annotations

import functools
import subprocess
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from autonomous_agent.config import ROLE_MODEL_DEFAULTS, resolve_models
from autonomous_agent.containers import CONTAINER_LOREKEEPER_PYTHON
from autonomous_agent.credentials import store_environment
from autonomous_agent.grounding.lorekeeper import server_environment
from autonomous_agent.harness.arm_cache import SHORT_DIGEST, describe_baseline
from autonomous_agent.harness.arm_store_probe import (
    Spawn,
    StoreProbeVerdict,
    run_process,
    run_store_probe,
)
from extensions.agentcore.builders_runtime import INFERENCE_PROFILE_PREFIXES, STORE_MODEL_ACTION
from extensions.agentcore.constants import (
    BACKEND_AGENTCORE,
    LIFETIME_MARGIN_S,
    MAX_LIFETIME_ENV,
    MAX_LIFETIME_S,
    MEMORY_ID_ENV,
    REGION_ENV,
    RUNTIMES,
    runtime_arn_env,
)
from extensions.agentcore.constants import tunable as constants_tunable
from extensions.agentcore.efs import (
    CONFIG_ADMIN_ROOT,
    CONFIG_ROOT,
    CURRENT_SNAPSHOT,
    DIGEST_FILE,
    EFS_ROOT,
    INVOCATIONS_DIR,
    M2_DIR,
    SNAPSHOT_REPOSITORY,
    current_snapshot,
)

#: The eight checks, in the order the verdict reports them.
CHECKS: tuple[str, ...] = (
    "endpoints",
    "efs",
    "config_mount",
    "memory",
    "store",
    "maven_snapshot",
    "budget",
    "models",
)
#: The roles whose model access `models` checks, and the runtime each one runs in.
MODEL_ROLE_RUNTIMES: dict[str, str] = {
    "business": "business",
    "architect_design": "architect",
    "developer": "developer",
}
#: The action the roles' streaming Converse calls are authorised by.
MODEL_ACTION = "bedrock:InvokeModelWithResponseStream"
ALLOWED = "allowed"
#: How the operator seeds the snapshot the `maven_snapshot` check looks for.
PUBLISH_SNAPSHOT_HINT = "python -m extensions.agentcore.deploy publish-m2-snapshot <dir>"
#: Where the EFS marker is written (under `invocations/`; `InvocationState.list_all` skips it).
PREFLIGHT_MARKER_DIR = "_preflight"
#: The endpoint every runtime is invoked through (`deploy apply` creates it).
ENDPOINT_NAME: str = constants_tunable("endpoint_name")
READY = "READY"
ACTIVE = "ACTIVE"
#: The store probe's answers as `run-meta.json` records them (`store_probe`).
STORE_OK = "ok"
STORE_NOT_RUN = "not run"
#: The argv of the in-image Lorekeeper server, as the role images spawn it.
STORE_SERVER_ARGV: tuple[str, ...] = (CONTAINER_LOREKEEPER_PYTHON, "-m", "lorekeeper.cli", "serve")

ControlClient = Any
IamClient = Any
StoreProbe = Callable[..., StoreProbeVerdict]


class StoreSpawn:
    """The `Spawn` of the preflight's bare in-image Lorekeeper server: `Popen`
    with `env=server_environment(env)` - the MCP SDK's default set plus every `LOREKEEPER_*`/`AWS_*`
    variable of `env`, exactly what the roles' MCP client and the harness's health check hand their
    servers - never the session's whole environment. Under `opentelemetry-instrument` the ADOT distro
    writes `OTEL_PROPAGATORS=baggage,xray,tracecontext` (and more) into the process environment, and
    the server's interpreter - the image's `/usr/bin/python3.12`, `opentelemetry-api` without the
    X-Ray propagator - dies at import (`ValueError: Propagator xray not found`)."""

    def __init__(
        self,
        env: Mapping[str, str],
        *,
        popen: Callable[..., subprocess.Popen[bytes]] = subprocess.Popen,
    ) -> None:
        self.env: dict[str, str] = server_environment(env)
        self._popen = popen

    def __call__(self, argv: Sequence[str], **kwargs: Any) -> subprocess.Popen[bytes]:
        return self._popen(list(argv), env=self.env, **kwargs)


def store_spawn(
    env: Mapping[str, str], *, popen: Callable[..., subprocess.Popen[bytes]] = subprocess.Popen
) -> StoreSpawn:
    """`StoreSpawn` over `env` - a `Spawn` for `run_process`."""
    return StoreSpawn(env, popen=popen)


def store_runner_for(env: Mapping[str, str]) -> functools.partial[subprocess.CompletedProcess[str]]:
    """The default `store_runner` of `agentcore_preflight`: `run_process` spawning through
    `store_spawn(env)`."""
    spawn: Spawn = store_spawn(env)
    return functools.partial(run_process, spawn=spawn)


@dataclass(frozen=True)
class PreflightVerdict:
    """What the eight checks found. `ok` iff every check is; `refusal` names every failed one."""

    ok: bool
    checks: dict[str, dict[str, Any]] = field(default_factory=dict)
    refusal: str = ""

    def line(self) -> str:
        """One launch line: `agentcore preflight: ok (…)` or the refusal."""
        if not self.ok:
            return self.refusal
        details = "; ".join(
            f"{name}: {check.get('detail', 'ok')}" for name, check in self.checks.items()
        )
        return f"agentcore preflight: ok ({details})"

    def record(self) -> dict[str, Any]:
        """The `run-meta.json` value under `agentcore`."""
        return {
            "backend": BACKEND_AGENTCORE,
            "ok": self.ok,
            "checks": {name: dict(check) for name, check in self.checks.items()},
            "refusal": self.refusal,
        }

    def store_probe_note(self) -> str:
        """`store_probe`'s run-meta value: `ok`, `not run`, or the failed probe's reason."""
        store = self.checks.get("store") or {}
        if store.get("ran") is False:
            return STORE_NOT_RUN
        if store.get("ok"):
            return STORE_OK
        return str(store.get("detail") or "refused")

    def store_probe_attempts(self) -> int | None:
        store = self.checks.get("store") or {}
        attempts = store.get("attempts")
        return int(attempts) if isinstance(attempts, int) else None


def runtime_id_of(arn: str) -> str:
    """`aa_business-abcdefghij` from `arn:…:runtime/aa_business-abcdefghij`."""
    return arn.rsplit("/", 1)[-1]


def digest_of(container_uri: str) -> str | None:
    """`sha256:…` from `<registry>/<repo>@sha256:…`, or `None` for a tag-form URI."""
    _, sep, digest = container_uri.partition("@")
    return digest if sep else None


def lifetime_s(env: Mapping[str, str]) -> int:
    """`AA_AGENTCORE_MAX_LIFETIME_S` in `env`, else the platform ceiling `MAX_LIFETIME_S`."""
    raw = (env.get(MAX_LIFETIME_ENV) or "").strip()
    return int(raw) if raw.isdigit() else MAX_LIFETIME_S


def default_control_client(env: Mapping[str, str]) -> ControlClient:
    """The real control-plane client, built here and nowhere else at import time."""
    import boto3

    region = env.get(REGION_ENV) or env.get("AWS_REGION") or None
    return boto3.client("bedrock-agentcore-control", region_name=region)


def default_iam_client(env: Mapping[str, str]) -> IamClient:
    """The real IAM client for `models`, built here and nowhere else at import time."""
    import boto3

    region = env.get(REGION_ENV) or env.get("AWS_REGION") or None
    return boto3.client("iam", region_name=region)


def _check(ok: bool, detail: str, **extra: Any) -> dict[str, Any]:
    return {"ok": ok, "detail": detail, **extra}


def check_endpoints(
    control: ControlClient,
    env: Mapping[str, str],
    *,
    expected_digests: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    arns = {r: env[runtime_arn_env(r)] for r in RUNTIMES if env.get(runtime_arn_env(r))}
    if not arns:
        return _check(
            False, "no AA_AGENTCORE_RUNTIME_ARN_<RUNTIME> in the environment", runtimes={}
        )
    problems: list[str] = []
    seen: dict[str, dict[str, Any]] = {}
    for runtime, arn in arns.items():
        rid = runtime_id_of(arn)
        entry: dict[str, Any] = {"runtime_id": rid}
        try:
            endpoint = control.get_agent_runtime_endpoint(
                agentRuntimeId=rid, endpointName=ENDPOINT_NAME
            )
            status = str(endpoint.get("status", ""))
            version = endpoint.get("agentRuntimeVersion") or endpoint.get("liveVersion")
            entry.update(status=status, version=version)
            if status != READY:
                problems.append(f"{runtime} endpoint {ENDPOINT_NAME} is {status or 'unknown'}")
            expected = (expected_digests or {}).get(runtime)
            if expected is not None:
                described = control.get_agent_runtime(
                    agentRuntimeId=rid, agentRuntimeVersion=str(version)
                )
                uri = (
                    described.get("agentRuntimeArtifact", {})
                    .get("containerConfiguration", {})
                    .get("containerUri", "")
                )
                digest = digest_of(str(uri))
                entry["digest"] = digest
                if digest != expected:
                    problems.append(
                        f"{runtime} serves image digest {digest or 'unknown'}, "
                        f"the deploy recorded {expected}"
                    )
        except Exception as exc:  # noqa: BLE001 - a control-plane error is the check's finding
            entry["error"] = f"{type(exc).__name__}: {exc}"
            problems.append(f"{runtime}: {type(exc).__name__}: {exc}")
        seen[runtime] = entry
    if problems:
        return _check(False, "; ".join(problems), runtimes=seen)
    return _check(True, f"{len(seen)} endpoints {READY}", runtimes=seen)


def check_efs(root: Path) -> dict[str, Any]:
    marker_dir = Path(root) / INVOCATIONS_DIR / PREFLIGHT_MARKER_DIR
    marker = marker_dir / f"{uuid.uuid4().hex}.marker"
    try:
        marker_dir.mkdir(parents=True, exist_ok=True)
        marker.write_text("preflight", encoding="utf-8")
        read = marker.read_text(encoding="utf-8")
        marker.unlink()
    except OSError as exc:
        return _check(False, f"{root} is not writable: {exc}", root=str(root))
    if read != "preflight":
        return _check(False, f"{root} read back {read!r}", root=str(root))
    return _check(True, f"{root} writable", root=str(root))


def check_config_mount(config_root: Path, admin_root: Path) -> dict[str, Any]:
    """The orchestrator's two mounts: the admin mount present and writable, no `/mnt/aa-config`."""
    config_root, admin_root = Path(config_root), Path(admin_root)
    if config_root.exists():
        return _check(
            False,
            f"{config_root} is mounted on the orchestrator: it mounts aa-shared and aa-config-admin "
            "only (the platform allows two EFS access points per runtime)",
            config_root=str(config_root),
            admin_root=str(admin_root),
        )
    if not admin_root.is_dir():
        return _check(
            False,
            f"the admin configuration mount {admin_root} is absent",
            config_root=str(config_root),
            admin_root=str(admin_root),
        )
    probe = admin_root / f".preflight-{uuid.uuid4().hex}"
    try:
        probe.write_text("preflight", encoding="utf-8")
        probe.unlink()
    except OSError as exc:
        return _check(
            False,
            f"the admin configuration mount {admin_root} refuses writes ({exc.strerror or exc})",
            config_root=str(config_root),
            admin_root=str(admin_root),
        )
    return _check(
        True,
        f"{admin_root} writable, {config_root} absent (the per-type read-only lock is the deploy's: "
        "IAM without ClientWrite, owner 1001:1001)",
        config_root=str(config_root),
        admin_root=str(admin_root),
    )


def check_memory(control: ControlClient, env: Mapping[str, str]) -> dict[str, Any]:
    memory_id = env.get(MEMORY_ID_ENV) or ""
    if not memory_id:
        return _check(True, f"no memory configured ({MEMORY_ID_ENV} unset)", memory_id=None)
    try:
        status = str(control.get_memory(memoryId=memory_id).get("memory", {}).get("status", ""))
    except Exception as exc:  # noqa: BLE001 - the finding
        return _check(
            False, f"memory {memory_id}: {type(exc).__name__}: {exc}", memory_id=memory_id
        )
    if status != ACTIVE:
        return _check(False, f"memory {memory_id} is {status or 'unknown'}", memory_id=memory_id)
    return _check(True, f"memory {memory_id} {ACTIVE}", memory_id=memory_id)


def check_store(
    env: Mapping[str, str],
    *,
    store_probe: StoreProbe,
    runner: Callable[..., Any],
    run_id: str,
) -> dict[str, Any]:
    store = store_environment(env)
    if not store:
        return _check(True, "not run: no Lorekeeper store configured", ran=False)
    verdict = store_probe(
        runner,
        runtime="",
        image="",
        env=store,
        run_id=run_id,
        argv=list(STORE_SERVER_ARGV),
        identity="the execution role",
    )
    bucket = store.get("LOREKEEPER_S3_KB_BUCKET") or ""
    detail = verdict.line(bucket=bucket) if hasattr(verdict, "line") else str(verdict.reason)
    return _check(
        bool(verdict.ok),
        detail if verdict.ok else (verdict.reason or detail),
        ran=True,
        attempts=int(getattr(verdict, "attempts", 1) or 1),
        tools=list(getattr(verdict, "tools", ()) or ()),
    )


def check_maven_snapshot(
    root: Path | str, expected_digest: str | None = None, *, toolchain: str = "maven"
) -> dict[str, Any]:
    """`<root>/m2/current` resolves to a snapshot holding `m2/repository`; its `digest.txt` equals
    `describe_baseline`'s digest of it; and equals `expected_digest` when the client sent one. Every
    refusal names what is missing or which two digests differ (short forms, as the harness prints
    them); a pass names the snapshot and its size the way the `cache baseline:` line does.

    For a corpus whose `toolchain` is not Maven (`node`) nothing reads a Maven snapshot, so the
    check is green and says it was skipped (`skipped` names the toolchain) with the same facts recorded and `snapshot` `None`; a digest the client sent
    anyway is recorded, never compared. The verdict keeps its check names either way."""
    link = Path(root) / M2_DIR / CURRENT_SNAPSHOT
    facts: dict[str, Any] = {"current": str(link), "expected_digest": expected_digest}
    if toolchain != "maven":
        return _check(
            True,
            f"skipped: toolchain {toolchain} - no Maven snapshot is read",
            skipped=f"toolchain {toolchain}",
            snapshot=None,
            **facts,
        )
    snapshot = current_snapshot(root)
    if snapshot is None:
        return _check(
            False,
            f"no Maven snapshot: {link} does not resolve to a directory holding "
            f"{'/'.join(SNAPSHOT_REPOSITORY)} (seed one with `{PUBLISH_SNAPSHOT_HINT}`)",
            snapshot=None,
            **facts,
        )
    facts["snapshot"] = str(snapshot)
    digest_file = snapshot / DIGEST_FILE
    if not digest_file.is_file():
        return _check(False, f"snapshot {snapshot.name} has no {DIGEST_FILE}", **facts)
    recorded = digest_file.read_text(encoding="utf-8").strip()
    record = describe_baseline(snapshot)
    assert record is not None  # a named, existing directory
    facts["digest"] = record.digest
    if recorded != record.digest:
        return _check(
            False,
            f"snapshot {snapshot.name}: {DIGEST_FILE} says {recorded[:SHORT_DIGEST] or '(empty)'}, "
            f"the {'/'.join(SNAPSHOT_REPOSITORY)} manifest digests to {record.short}",
            recorded_digest=recorded,
            **facts,
        )
    if expected_digest is not None and expected_digest != record.digest:
        return _check(
            False,
            f"snapshot {snapshot.name} digests to {record.short}, the client expected "
            f"{expected_digest[:SHORT_DIGEST] or '(empty)'} (its local AA_ARM_CACHE_BASELINE)",
            **facts,
        )
    m2 = record.kinds["m2"]
    return _check(
        True,
        f"snapshot {record.short} - m2 {m2.files} files, {m2.bytes} bytes"
        + (", matches the client's digest" if expected_digest is not None else ""),
        files=m2.files,
        bytes=m2.bytes,
        **facts,
    )


def check_budget(budget_s: int, max_lifetime_s: int) -> dict[str, Any]:
    limit = int(max_lifetime_s) - LIFETIME_MARGIN_S
    if int(budget_s) > limit:
        return _check(
            False,
            f"the declared budget {int(budget_s)} s is over the session lifetime minus the margin "
            f"({limit} s = {int(max_lifetime_s)} - {LIFETIME_MARGIN_S})",
            budget_s=int(budget_s),
            limit_s=limit,
        )
    return _check(
        True, f"budget {int(budget_s)} s <= {limit} s", budget_s=int(budget_s), limit_s=limit
    )


def role_model_ids(env: Mapping[str, str]) -> dict[str, str]:
    """The model id each of `MODEL_ROLE_RUNTIMES` resolves to under `env`, by `resolve_models`'s
    ladder (no config file); `AA_MODEL_<ROLE>` else `ROLE_MODEL_DEFAULTS` when that ladder raises
    over an unrelated setting."""
    try:
        resolved = resolve_models(env, {})
        return {role: resolved[role].id for role in MODEL_ROLE_RUNTIMES}
    except ValueError, KeyError:
        return {
            role: env.get(f"AA_MODEL_{role.upper()}") or ROLE_MODEL_DEFAULTS.get(role, "")
            for role in MODEL_ROLE_RUNTIMES
        }


def store_model_ids() -> tuple[str, ...]:
    """The store's embedding models the roles must be able to invoke: the project file's
    `[agentcore.deploy] store_model_ids`, read when the check runs. An operator's override of the
    key is a deploy input and does not travel to a session, so a deploy with another store model
    is checked against the project file's - `not run` is not available for it."""
    return tuple(str(item) for item in constants_tunable("deploy.store_model_ids") or ())


def model_resource_arns(model_id: str, region: str, account: str) -> list[str]:
    """What invoking `model_id` is authorised on, as `builders_runtime.model_arns` grants it, with the
    foundation model in the concrete `region` (a simulation evaluates a real resource): the foundation
    model and, for a geographic-prefixed id, the inference profile in `region` and `account`."""
    head, dot, rest = model_id.partition(".")
    base = rest if dot and head in INFERENCE_PROFILE_PREFIXES else model_id
    arns = [f"arn:aws:bedrock:{region}::foundation-model/{base}"]
    if base != model_id:
        arns.append(f"arn:aws:bedrock:{region}:{account}:inference-profile/{model_id}")
    return arns


def _arn_field(arn: str, index: int) -> str:
    parts = arn.split(":")
    return parts[index] if len(parts) > index else ""


def _decisions(answer: Mapping[str, Any]) -> list[str]:
    """Every decision in one `simulate_principal_policy` answer: per resource when it says, else the
    action's."""
    out: list[str] = []
    for result in answer.get("EvaluationResults") or []:
        specific = result.get("ResourceSpecificResults") or []
        if specific:
            out += [str(r.get("EvalResourceDecision", "")) for r in specific]
        else:
            out.append(str(result.get("EvalDecision", "")))
    return out


def check_models(
    control: ControlClient,
    env: Mapping[str, str],
    *,
    iam: IamClient | None = None,
    iam_factory: Callable[[Mapping[str, str]], IamClient] = default_iam_client,
) -> dict[str, Any]:
    """Each role runtime's execution role may invoke its role's model (module docstring)."""
    models = role_model_ids(env)
    roles: dict[str, dict[str, Any]] = {}
    denied: list[str] = []
    not_run: list[str] = []
    client = iam
    client_fault = ""
    for role, runtime in MODEL_ROLE_RUNTIMES.items():
        model = models[role]
        entry: dict[str, Any] = {
            "model": model,
            "runtime": runtime,
            "role_arn": None,
            "decision": None,
        }
        roles[role] = entry
        runtime_arn = env.get(runtime_arn_env(runtime)) or ""
        if not runtime_arn:
            not_run.append(f"{role}: {runtime_arn_env(runtime)} unset")
            continue
        entry["runtime_id"] = runtime_id_of(runtime_arn)
        try:
            described = control.get_agent_runtime(agentRuntimeId=entry["runtime_id"])
        except Exception as exc:  # noqa: BLE001 - reading the role is not the finding
            not_run.append(f"{role}: get_agent_runtime {type(exc).__name__}: {exc}")
            continue
        role_arn = str(described.get("roleArn") or "")
        if not role_arn:
            not_run.append(f"{role}: runtime {entry['runtime_id']} names no roleArn")
            continue
        entry["role_arn"] = role_arn
        if client is None and not client_fault:
            try:
                client = iam_factory(env)
            except Exception as exc:  # noqa: BLE001 - no client is `not run`, never a refusal
                client_fault = f"no IAM client: {type(exc).__name__}: {exc}"
        if client is None:
            not_run.append(f"{role}: {client_fault}")
            continue
        region = _arn_field(runtime_arn, 3) or env.get(REGION_ENV) or env.get("AWS_REGION") or ""
        resources = model_resource_arns(model, region, _arn_field(role_arn, 4))
        entry["resources"] = resources
        try:
            answer = client.simulate_principal_policy(
                PolicySourceArn=role_arn, ActionNames=[MODEL_ACTION], ResourceArns=resources
            )
        except Exception as exc:  # noqa: BLE001 - a fault of the simulation is `not run`
            not_run.append(f"{role}: simulate_principal_policy {type(exc).__name__}: {exc}")
            continue
        decisions = _decisions(answer) or ["no decision"]
        failed = next((d for d in decisions if d != ALLOWED), None)
        entry["decision"] = failed or ALLOWED
        if failed is not None:
            denied.append(f"{role}: {model} {failed} under {role_arn}")
        # The same role may embed a store query - `InvokeModel` on the store
        # model - or its store server searches by substring.
        for store_model in store_model_ids():
            entry["store_model"] = store_model
            store_resources = model_resource_arns(store_model, region, _arn_field(role_arn, 4))
            try:
                store_answer = client.simulate_principal_policy(
                    PolicySourceArn=role_arn,
                    ActionNames=[STORE_MODEL_ACTION],
                    ResourceArns=store_resources,
                )
            except Exception as exc:  # noqa: BLE001 - a fault of the simulation is `not run`
                not_run.append(
                    f"{role}: store model simulate_principal_policy {type(exc).__name__}: {exc}"
                )
                continue
            store_decisions = _decisions(store_answer) or ["no decision"]
            store_failed = next((d for d in store_decisions if d != ALLOWED), None)
            entry["store_decision"] = store_failed or ALLOWED
            if store_failed is not None:
                denied.append(
                    f"{role}: {STORE_MODEL_ACTION} on the store model {store_model} "
                    f"{store_failed} under {role_arn} - the store server would search by "
                    "substring; run `deploy apply`"
                )
    ran = any(entry["decision"] is not None for entry in roles.values())
    if denied:
        return _check(False, "; ".join(denied), ran=True, roles=roles)
    allowed = sum(1 for entry in roles.values() if entry["decision"] == ALLOWED)
    skipped = "not run: " + "; ".join(not_run) if not_run else ""
    if not ran:
        return _check(True, skipped, ran=False, roles=roles)
    detail = f"{allowed} roles allowed {MODEL_ACTION}" + (f"; {skipped}" if skipped else "")
    return _check(True, detail, ran=True, roles=roles)


def agentcore_preflight(
    *,
    env: Mapping[str, str],
    budget_s: int,
    max_lifetime_s: int | None = None,
    control: ControlClient | None = None,
    root: Path | str = EFS_ROOT,
    config_root: Path | str = CONFIG_ROOT,
    admin_root: Path | str = CONFIG_ADMIN_ROOT,
    expected_digests: Mapping[str, str] | None = None,
    store_probe: StoreProbe = run_store_probe,
    store_runner: Callable[..., Any] | None = None,
    invocation_id: str | None = None,
    clock: Callable[[], float] = time.time,
    expected_m2_digest: str | None = None,
    toolchain: str = "maven",
    iam: IamClient | None = None,
    iam_factory: Callable[[Mapping[str, str]], IamClient] = default_iam_client,
    **_facts: Any,
) -> PreflightVerdict:
    """The eight checks over the injected clients (`iam` for `models`, else `iam_factory(env)` built
    the first time a role is simulated); `**_facts` admits the orchestrator's extra facts
    (`settings`, …) so `run_preflight(**facts)` can call this directly. `expected_m2_digest` is the
    client's local snapshot digest, `None` when it sent none; `toolchain` is the corpus's:
    `maven_snapshot` is skipped for anything but `maven`."""
    lifetime = int(max_lifetime_s) if max_lifetime_s is not None else lifetime_s(env)
    client = control if control is not None else default_control_client(env)
    run_id = f"agentcore-preflight-{invocation_id or int(clock())}"
    runner = store_runner if store_runner is not None else store_runner_for(env)
    checks: dict[str, dict[str, Any]] = {
        "endpoints": check_endpoints(client, env, expected_digests=expected_digests),
        "efs": check_efs(Path(root)),
        "config_mount": check_config_mount(Path(config_root), Path(admin_root)),
        "memory": check_memory(client, env),
        "store": check_store(env, store_probe=store_probe, runner=runner, run_id=run_id),
        "maven_snapshot": check_maven_snapshot(Path(root), expected_m2_digest, toolchain=toolchain),
        "budget": check_budget(int(budget_s), lifetime),
        "models": check_models(client, env, iam=iam, iam_factory=iam_factory),
    }
    failed = [name for name in CHECKS if not checks[name]["ok"]]
    if failed:
        refusal = "agentcore preflight: REFUSED - " + "; ".join(
            f"{name}: {checks[name]['detail']}" for name in failed
        )
        return PreflightVerdict(ok=False, checks=checks, refusal=refusal)
    return PreflightVerdict(ok=True, checks=checks)
