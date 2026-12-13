"""The deploy commands - `python -m extensions.agentcore.deploy <plan|apply|update|publish-config|
status|rollback|destroy>`: boto3 behind pure builders, and one state file.

Every control-plane call is a parameter dict from `builders_storage`/`builders_runtime` handed to a
client of the injected `Clients` set (`boto3_clients` is the real one; a fake is a table of canned
answers), the `containers.container_run_argv` + `Runner` shape: the whole command surface runs without
an account, docker or network. The three shell seams are injected the same way - `builder(runtimes)`
runs `images/build.sh`, `pusher(tag, uri)` runs `docker tag` + `docker push` and answers the digest,
`login(registry, username, password)` runs `docker login --password-stdin` - and `sleep` is injected so
a wait can cost nothing.

`apply` is idempotent over `deployment.json` (`DeploymentState`): every resource it creates is recorded
by section and key, a later `apply` reads what exists instead of asking AWS to remember, and the state
is saved after every record so an interrupted `apply` resumes where it stopped. The order:
ECR repositories; the images (built, logged in, pushed, digests recorded); the EFS file system; the two
security groups and the 2049 rule; a mount target per subnet; the seven access points; one execution
role per runtime; the memory resource; CloudWatch Transaction Search once; the four role runtimes with
their policies in place, then the orchestrator with their ARNs in its environment (its policy put
before its runtime exists and again after, so it names its own ARN); one `live` endpoint per runtime,
pinned to the version. A runtime is updated when its recorded image digest differs from the image's
(what `update --images-only` leaves behind); the container URI is pinned by digest so every version
names exactly one image. `destroy` deletes in reverse and refuses while `runs/` on the file system is
non-empty - asked of the orchestrator's `list_runs` action - unless `--keep-efs` (the storage layer
stays: file system, mount targets, access points, security groups) or `--delete-data`.

Credentials are the operator's session. The deploy prints the caller's account and ARN and the
session's `Expiration` (`credentials.expiry_time`) and nothing else of them; the ECR password travels
from `get_authorization_token` to `docker login`'s stdin and is never in an argv, a message or a line.

Exit codes: 0 ok; 1 a `DeployError` (AWS refused, a wait ended in a failed state or ran out, a resource
the command needs is not deployed, the orchestrator refused); 2 a configuration error (the deploy input -
the `[agentcore.deploy]` table of the project configuration - missing or refused, a separate
deploy-only file present, a malformed state, an unknown runtime, the session's account is not the configured
one, a builder refusing the state); 130 interrupted. `access_main`, which the product's access command
calls, answers 3 as well: no deploy input or no recorded role, so no policy to bring up to date.
"""

from __future__ import annotations

import argparse
import base64
import functools
import json
import os
import re
import subprocess
import sys
import time
import urllib.parse
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from autonomous_agent import project_config
from autonomous_agent.config import ROLE_MODEL_DEFAULTS
from autonomous_agent.credentials import CredentialsUnavailable, expiry_time
from autonomous_agent.grounding import mcp_servers
from autonomous_agent.grounding.mcp_servers import ServerDeclaration
from extensions.agentcore import m2_snapshot
from extensions.agentcore.aws_profile import resolve_aws_profile
from extensions.agentcore.builders_runtime import (
    DEFAULT_ENDPOINT_NAME,
    MEMORY_NAME,
    STORE_MODEL_ACTION,
    TRANSACTION_SEARCH_DESTINATION,
    create_runtime_params,
    endpoint_params,
    hosted_runtimes,
    hosted_statements,
    memory_params,
    runtime_environment,
    runtime_policy,
    transaction_search_params,
    trust_policy,
    update_endpoint_params,
    update_runtime_params,
)
from extensions.agentcore.builders_storage import (
    ACCESS_POINTS,
    REQUIRED_ENDPOINT_SERVICES,
    SECURITY_GROUPS,
    access_point_params,
    describe_route_tables_params,
    describe_vpc_endpoints_params,
    ecr_repository_params,
    efs_file_system_params,
    endpoint_type,
    file_system_name,
    hosted_endpoint_services,
    ingress_2049_params,
    missing_endpoints,
    mount_target_params,
    nat_egress,
    security_group_name,
    security_group_params,
)
from extensions.agentcore.client import (
    ClientConfigurationError,
    new_invocation_id,
    read_config_directory,
)
from extensions.agentcore.constants import (
    ACTION_PUBLISH_CONFIG,
    ARM_CLI_FLAGS_LABEL,
    ARM_CLI_LABEL,
    BACKEND_AGENTCORE,
    RUNTIME_NAMES,
    RUNTIMES,
)
from extensions.agentcore.constants import tunable as constants_tunable
from extensions.agentcore.deploy_config import TABLE_NAME, DeployConfig
from extensions.agentcore.deploy_state import STATE_PATH, DeploymentState
from extensions.agentcore.efs import config_digest
from extensions.agentcore.observability import (
    LOG_GROUP_ROOT,
    dashboard_url,
    insights_query,
    log_group_for,
)

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_CONFIGURATION = 2
#: `access_main` found no deployment whose roles it could bring up to date.
EXIT_NOT_DEPLOYED = 3
EXIT_INTERRUPTED = 130

#: The eight subcommands, in the order `--help` lists them.
COMMANDS: tuple[str, ...] = (
    "plan",
    "apply",
    "update",
    "publish-config",
    "publish-m2-snapshot",
    "status",
    "rollback",
    "destroy",
)
#: A wait polls every `WAIT_INTERVAL_S` at most `MAX_WAIT_POLLS` times (15 minutes: an AgentCore
#: runtime takes minutes to reach `READY`, EFS seconds) and then raises a named `DeployError`.
WAIT_INTERVAL_S: float = constants_tunable("deploy_wait_interval_s")
MAX_WAIT_POLLS: int = constants_tunable("deploy_max_wait_polls")
#: IAM is eventually consistent: a runtime created with a role made a moment ago is refused until the
#: role has propagated, so `apply` pauses once after creating any role.
IAM_PROPAGATION_S: float = constants_tunable("iam_propagation_s")
#: What the `Sid` of a hosted MCP server's statement starts with (`mcp_servers.statement_sid`).
MCP_SID_PREFIX = "Mcp"
#: The one endpoint per runtime and the orchestrator action `destroy` asks before touching EFS.
ENDPOINT_NAME = DEFAULT_ENDPOINT_NAME
ACTION_LIST_RUNS = "list_runs"
#: The builder seam. `build.sh` builds the five images (it has no per-runtime mode); the
#: requested runtimes travel in `AA_BUILD_ONLY` so a build.sh that honours it narrows the
#: build without a change here, and `--print-plan` names the tag each runtime got.
BUILD_SH = Path(__file__).resolve().parent / "images" / "build.sh"
BUILD_ONLY_ENV = "AA_BUILD_ONLY"
#: The script's own list of extra distributions (colon-separated). Set, it replaces the deploy
#: input's `extra_dists`: the script reads it itself and no `EXTRA_DIST_OPTION` is passed.
EXTRA_DISTS_ENV = "AA_IMAGE_EXTRA_DISTS"
EXTRA_DIST_OPTION = "--extra-dist"
#: The checkout the script builds from, which a relative `extra_dists` entry is under.
CHECKOUT = Path(__file__).resolve().parents[2]
DOCKER = "docker"
ECR_USERNAME = "AWS"
ROLE_RUNTIMES: tuple[str, ...] = tuple(r for r in RUNTIMES if r != "orchestrator")

_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
#: A `describe_route_tables` refused with one of these keeps the endpoint warnings.
_ROUTE_TABLES_REFUSED: tuple[str, ...] = ("UnauthorizedOperation", "AccessDenied")
_PLAN_LINE = re.compile(r"^(\S+)\s+\S+\s+<-\s+\S+\s+\((\w+)\.Dockerfile\)\s*$")
_VERSION = re.compile(r"^[1-9][0-9]{0,4}$")
_RUNTIME_FAILED = frozenset({"CREATE_FAILED", "UPDATE_FAILED"})
_NOT_FOUND = frozenset(
    {
        "ResourceNotFoundException",
        "NoSuchEntity",
        "NoSuchEntityException",
        "RepositoryNotFoundException",
        "FileSystemNotFound",
        "MountTargetNotFound",
        "AccessPointNotFound",
        "InvalidGroup.NotFound",
    }
)


class DeployError(RuntimeError):
    """AWS refused, a wait failed or ran out, or a resource the command needs is not deployed: exit 1."""


class DeployConfigurationError(ValueError):
    """Something the operator fixes before anything is sent: exit 2."""


# --- clients ---------------------------------------------------------------------------------------


class Clients(Protocol):
    """The nine boto3-shaped clients the deploy speaks to; each attribute answers its service's calls."""

    ecr: Any
    efs: Any
    ec2: Any
    iam: Any
    agentcore_control: Any
    agentcore_data: Any
    logs: Any
    xray: Any
    sts: Any


@dataclass
class ClientSet:
    """A `Clients` plus the boto3 `Session` they came from (`status` reads its credentials' expiry)."""

    ecr: Any
    efs: Any
    ec2: Any
    iam: Any
    agentcore_control: Any
    agentcore_data: Any
    logs: Any
    xray: Any
    sts: Any
    session: Any = None


#: The data-plane client's request shape: a `publish_m2_finish` is answered only after the
#: orchestrator has concatenated,
#: extracted and digested the snapshot on EFS - the platform's synchronous cap is 15 minutes, so the
#: read timeout is that cap, and `total_max_attempts` 1 (one attempt in all) keeps botocore from re-sending a finish whose first
#: copy is still extracting.
DATA_PLANE_READ_TIMEOUT_S: int = constants_tunable("data_plane_read_timeout_s")
DATA_PLANE_CONNECT_TIMEOUT_S: int = constants_tunable("data_plane_connect_timeout_s")
DATA_PLANE_MAX_ATTEMPTS: int = constants_tunable("data_plane_max_attempts")


def data_plane_config() -> Any:
    """`botocore.config.Config` for the `bedrock-agentcore` client: one long request, no retries."""
    from botocore.config import Config

    return Config(
        read_timeout=DATA_PLANE_READ_TIMEOUT_S,
        connect_timeout=DATA_PLANE_CONNECT_TIMEOUT_S,
        # `total_max_attempts`, not `max_attempts`: botocore reads the latter as *retries* and adds one.
        retries={"total_max_attempts": DATA_PLANE_MAX_ATTEMPTS, "mode": "standard"},
    )


def boto3_clients(region: str, profile: str | None = None) -> ClientSet:
    """The real clients over one boto3 `Session` in `region` under `profile` (`None` = the default
    credential chain; `aws_profile.resolve_aws_profile` decides). `boto3` is imported here and
    nowhere else in the module, so every other path runs without it."""
    import boto3

    session = boto3.Session(region_name=region, profile_name=profile)
    return ClientSet(
        ecr=session.client("ecr"),
        efs=session.client("efs"),
        ec2=session.client("ec2"),
        iam=session.client("iam"),
        agentcore_control=session.client("bedrock-agentcore-control"),
        # The data plane carries `publish_m2_finish`, whose answer waits for the
        # orchestrator to extract the snapshot onto EFS - minutes, not botocore's 60 s; and a re-sent
        # finish would race the first extraction. One request, waited for up to
        # the platform's synchronous cap, never retried by the SDK.
        agentcore_data=session.client("bedrock-agentcore", config=data_plane_config()),
        logs=session.client("logs"),
        xray=session.client("xray"),
        sts=session.client("sts"),
        session=session,
    )


# --- the shell seams --------------------------------------------------------------------------------

#: `builder(runtimes)` answers runtime -> the tag it built; it is called with `extra_dists=<dirs>`
#: as well when the deploy input names extra distributions.
Builder = Callable[..., Mapping[str, str]]
Pusher = Callable[[str, str], str]
Login = Callable[[str, str, str], object]
#: `inspector(tag)` answers the arm image's recorded CLI version line (`run_docker_label`).
Inspector = Callable[[str], str]
Runner = Callable[..., Any]


def _run(run: Runner, argv: Sequence[str], **kwargs: Any) -> Any:
    """`run(argv, check=True, ...)` with a `CalledProcessError` turned into a `DeployError` that names
    the command's first two words and its stderr - never its stdin (where the ECR password goes)."""
    try:
        return run(list(argv), check=True, **kwargs)
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or "").strip() if isinstance(exc.stderr, str) else ""
        raise DeployError(
            f"{' '.join(argv[:2])} exited {exc.returncode}"
            + (f": {detail[-2000:]}" if detail else "")
        ) from exc


def parse_build_plan(text: str) -> dict[str, str]:
    """`build.sh --print-plan` lines (`<tag> <latest> <- <parent> (<runtime>.Dockerfile)`) as
    runtime -> tag; other lines are ignored."""
    tags: dict[str, str] = {}
    for line in text.splitlines():
        match = _PLAN_LINE.match(line)
        if match:
            tags[match.group(2)] = match.group(1)
    return tags


def run_build_sh(
    runtimes: Sequence[str],
    *,
    run: Runner = subprocess.run,
    extra_dists: Sequence[str] = (),
) -> dict[str, str]:
    """The real builder: `images/build.sh --print-plan` for the tags, then `images/build.sh` with
    `AA_BUILD_ONLY=<runtimes>` in its environment; returns runtime -> the tag it built. Both runs
    carry one `--extra-dist <dir>` per entry of `extra_dists`."""
    wanted = list(runtimes)
    options = [word for directory in extra_dists for word in (EXTRA_DIST_OPTION, str(directory))]
    plan = _run(
        run,
        ["bash", str(BUILD_SH), "--print-plan", *options],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    tags = parse_build_plan(str(getattr(plan, "stdout", "") or ""))
    missing = [r for r in wanted if r not in tags]
    if missing:
        raise DeployError(
            f"{BUILD_SH} --print-plan names no tag for {missing}; it lists {sorted(tags)}"
        )
    _run(
        run,
        ["bash", str(BUILD_SH), *options],
        env={**os.environ, BUILD_ONLY_ENV: ",".join(wanted)},
    )
    return {r: tags[r] for r in wanted}


def parse_push_digest(text: str) -> str | None:
    """The first `sha256:<64 hex>` in `docker push`'s (or `docker inspect`'s) output, or `None`."""
    match = _DIGEST.search(text)
    return match.group(0) if match else None


def run_docker_push(tag: str, uri: str, *, run: Runner = subprocess.run) -> str:
    """The real pusher: `docker tag <tag> <uri>`, `docker push <uri>`, the digest from the push
    output (else from `docker inspect --format '{{index .RepoDigests 0}}' <uri>`)."""
    text_kwargs: dict[str, Any] = {"capture_output": True, "text": True, "encoding": "utf-8"}
    _run(run, [DOCKER, "tag", tag, uri], **text_kwargs)
    pushed = _run(run, [DOCKER, "push", uri], **text_kwargs)
    digest = parse_push_digest(str(getattr(pushed, "stdout", "") or ""))
    if digest is None:
        inspected = _run(
            run, [DOCKER, "inspect", "--format", "{{index .RepoDigests 0}}", uri], **text_kwargs
        )
        digest = parse_push_digest(str(getattr(inspected, "stdout", "") or ""))
    if digest is None:
        raise DeployError(
            f"docker push {uri} printed no sha256 digest and docker inspect knows none"
        )
    return digest


def run_docker_label(tag: str, *, run: Runner = subprocess.run, label: str = ARM_CLI_LABEL) -> str:
    """The arm image's recorded `claude --version` line: the label
    `constants.ARM_CLI_LABEL` that `images/build.sh` puts on it, from `docker inspect`. `""` when
    the image carries none or docker cannot answer; never raises.
    `label` names another label of the image read the same way."""
    template = f'{{{{ index .Config.Labels "{label}" }}}}'
    try:
        answer = run(
            [DOCKER, "inspect", "--format", template, tag],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
    except OSError, subprocess.SubprocessError:
        return ""
    if getattr(answer, "returncode", 1) != 0:
        return ""
    text = str(getattr(answer, "stdout", "") or "").strip()
    return "" if text in {"", "<no value>"} else text.splitlines()[0].strip()


def run_docker_flags_label(tag: str, *, run: Runner = subprocess.run) -> str:
    """The long options the arm image's `claude --help` names, as the build recorded them on one
    line: the label `constants.ARM_CLI_FLAGS_LABEL`. `""` when the image
    carries none or docker cannot answer; never raises."""
    return run_docker_label(tag, run=run, label=ARM_CLI_FLAGS_LABEL)


def no_label(tag: str) -> str:
    """The inspector of a `Deployer` built without one: nothing is read, nothing recorded."""
    return ""


def run_docker_login(
    registry: str, username: str, password: str, *, run: Runner = subprocess.run
) -> None:
    """The real login: `docker login --username <u> --password-stdin <registry>`, the password on
    stdin only - never in the argv, never printed."""
    _run(
        run,
        [DOCKER, "login", "--username", username, "--password-stdin", registry],
        input=password,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


# --- helpers ----------------------------------------------------------------------------------------


def _error_code(exc: BaseException) -> str:
    """botocore's `ClientError.response["Error"]["Code"]`, read without importing botocore."""
    response = getattr(exc, "response", None)
    if isinstance(response, Mapping):
        error = response.get("Error")
        if isinstance(error, Mapping):
            return str(error.get("Code", ""))
    return ""


def _listed(value: Any) -> list[str]:
    """A policy's `Action` or `Resource` as a list, whether it was written as one or as a string."""
    if isinstance(value, str):
        return [value]
    return [str(item) for item in value or ()]


def _grant_of(statement: Mapping[str, Any]) -> tuple[Any, ...]:
    """What a statement grants, comparable whatever the order and the form IAM answers it in."""
    return (
        statement.get("Effect"),
        sorted(_listed(statement.get("Action"))),
        sorted(_listed(statement.get("Resource"))),
        json.dumps(statement.get("Condition") or {}, sort_keys=True),
    )


def _statement_text(statement: Mapping[str, Any]) -> str:
    """`<actions> on <resources>`, each list joined with a comma."""
    actions = ", ".join(_listed(statement.get("Action")))
    return f"{actions} on {', '.join(_listed(statement.get('Resource')))}"


def _token(prefix: str) -> str:
    """A `clientToken`: `<prefix>-<uuid4 hex>`, 33+ characters of letters, digits and dashes."""
    return f"{prefix}-{uuid.uuid4().hex}"


def _read_status(answer: Mapping[str, Any]) -> str:
    """An AgentCore runtime's or endpoint's `status`."""
    return str(answer.get("status", ""))


def _read_memory_status(answer: Mapping[str, Any]) -> str:
    """`get_memory`'s `memory.status`."""
    return str((answer.get("memory") or {}).get("status", ""))


def _read_lifecycle(key: str) -> Callable[[Mapping[str, Any]], str]:
    """A reader of the first `LifeCycleState` under `key` (`FileSystems`, `MountTargets`,
    `AccessPoints`) of an EFS describe answer."""

    def read(answer: Mapping[str, Any]) -> str:
        return str(answer[key][0].get("LifeCycleState", ""))

    return read


def registry_host(config: DeployConfig) -> str:
    """`<account>.dkr.ecr.<region>.amazonaws.com` - the registry the images are pushed to."""
    return f"{config.account}.dkr.ecr.{config.region}.amazonaws.com"


def container_uri(config: DeployConfig, runtime: str, digest: str | None) -> str:
    """The `containerUri` of a runtime: pinned by `digest` when one is recorded (so every runtime
    version names exactly one image), else the tag form `DeployConfig.image_uri`."""
    if digest:
        return f"{registry_host(config)}/{config.repository_name(runtime)}@{digest}"
    return config.image_uri(runtime)


def _name_tags(tags: Mapping[str, str]) -> list[dict[str, str]]:
    return [{"Key": key, "Value": value} for key, value in tags.items()]


def _runtime_of(value: str) -> str:
    if value not in RUNTIMES:
        raise DeployConfigurationError(f"unknown runtime {value!r}; one of {', '.join(RUNTIMES)}")
    return value


def _runtimes_of(only: Sequence[str]) -> list[str]:
    runtimes = [_runtime_of(r.strip()) for r in only if r.strip()]
    if not runtimes:
        raise DeployConfigurationError(
            f"--only must name at least one runtime: one or more of {', '.join(RUNTIMES)}"
        )
    return list(dict.fromkeys(runtimes))


@dataclass(frozen=True)
class PlanItem:
    """One line of `plan`: what `apply` would do to one resource (`create`, `exists`, `update`,
    `build and push`, `re-point`)."""

    resource: str
    name: str
    action: str


@dataclass(frozen=True)
class Plan:
    """`plan`'s answer: the items in `apply` order and the required VPC endpoints the VPC lacks, each
    with its type (`Interface`/`Gateway`) so the operator creates the right kind."""

    items: tuple[PlanItem, ...]
    missing_endpoints: tuple[tuple[str, str], ...]
    #: The NAT gateways every configured subnet egresses through, in subnet order without
    #: repeats; empty when one subnet has none (then `missing_endpoints` is reported).
    egress_nat: tuple[str, ...] = ()


# --- the deployer -----------------------------------------------------------------------------------


class Deployer:
    """The seven commands over one config, one state and one set of clients."""

    def __init__(
        self,
        config: DeployConfig,
        state: DeploymentState,
        clients: Clients,
        *,
        builder: Builder = run_build_sh,
        pusher: Pusher = run_docker_push,
        login: Login = run_docker_login,
        sleep: Callable[[float], object] = time.sleep,
        out: Callable[[str], object] = print,
        session: Any = None,
        state_path: str | Path | None = None,
        inspector: Inspector = no_label,
        flags_inspector: Inspector = no_label,
        servers: Mapping[str, ServerDeclaration] | None = None,
        env: Mapping[str, str] | None = None,
        checkout: str | Path | None = None,
    ) -> None:
        self.config = config
        #: The environment the image script runs in, read for `EXTRA_DISTS_ENV`.
        self.env: Mapping[str, str] = os.environ if env is None else env
        self.checkout = Path(checkout) if checkout is not None else CHECKOUT
        #: The declared MCP servers, by name; the hosted ones are granted on the execution roles.
        self.servers: dict[str, ServerDeclaration] = dict(servers or {})
        self.state = state
        self.clients = clients
        self.builder = builder
        self.pusher = pusher
        self.login = login
        self.inspector = inspector
        #: `flags_inspector(tag)` answers the arm image's recorded CLI flags line.
        self.flags_inspector = flags_inspector
        self.sleep = sleep
        self.out = out
        self.session = session
        self.state_path = Path(state_path) if state_path is not None else None

    # -- plumbing -------------------------------------------------------------------------------

    def _say(self, text: str) -> None:
        self.out(text)

    def _save(self) -> None:
        if self.state_path is not None:
            self.state.save(self.state_path)

    def _record(self, section: str, key: str, value: Any) -> None:
        self.state.record(section, key, value)
        self._save()

    def _forget(self, section: str, key: str) -> None:
        self.state.forget(section, key)
        self._save()

    def _call(
        self, client: str, op: str, params: Mapping[str, Any], *, tolerate: Iterable[str] = ()
    ) -> tuple[Any, str | None]:
        """`clients.<client>.<op>(**params)`: `(answer, None)`, or `(None, code)` when the error code
        is one of `tolerate`; any other failure is a `DeployError` naming the call and the code."""
        tolerated = set(tolerate)
        method = getattr(getattr(self.clients, client), op)
        try:
            return method(**params), None
        except Exception as exc:  # botocore's errors share no base this module may import
            code = _error_code(exc)
            if code in tolerated:
                return None, code
            raise DeployError(f"{client}.{op} failed: {code or type(exc).__name__}: {exc}") from exc

    def _wait(
        self,
        what: str,
        fetch: Callable[[], tuple[str, str]],
        *,
        ready: str,
        failed: Iterable[str],
    ) -> None:
        """Poll `fetch` (-> `(status, detail)`) until `ready`; a `failed` status or `MAX_WAIT_POLLS`
        polls is a `DeployError` naming `what`."""
        failures = set(failed)
        for _ in range(MAX_WAIT_POLLS):
            status, detail = fetch()
            if status == ready:
                return
            if status in failures:
                raise DeployError(f"{what} ended {status}" + (f": {detail}" if detail else ""))
            self.sleep(WAIT_INTERVAL_S)
        raise DeployError(
            f"{what} did not reach {ready} within {MAX_WAIT_POLLS * WAIT_INTERVAL_S:.0f} s"
        )

    def _wait_gone(self, what: str, fetch: Callable[[], str | None]) -> None:
        """Poll `fetch` (-> a status, or `None` once the resource is not found) until gone."""
        for _ in range(MAX_WAIT_POLLS):
            if fetch() is None:
                return
            self.sleep(WAIT_INTERVAL_S)
        raise DeployError(
            f"{what} was still present after {MAX_WAIT_POLLS * WAIT_INTERVAL_S:.0f} s"
        )

    def _status_or_none(
        self, client: str, op: str, params: Mapping[str, Any], read: Callable[[Any], str]
    ) -> str | None:
        answer, code = self._call(client, op, params, tolerate=_NOT_FOUND)
        return None if code else read(answer)

    def _expiration(self) -> str | None:
        """The session's credential expiry as ISO text; `None` without a session, credentials or
        expiry. The one credential field this module ever prints."""
        if self.session is None:
            return None
        try:
            expiry = expiry_time(self.session)
        except CredentialsUnavailable:
            return None
        return expiry.isoformat() if expiry is not None else None

    def extra_dist_dirs(self) -> tuple[str, ...]:
        """The configured extra distributions as the directories a build passes to the image
        script: a relative entry is under the checkout. Empty when `EXTRA_DISTS_ENV` is set - the
        script reads its variable itself. An entry that is not a directory holding a
        `pyproject.toml` is a `DeployConfigurationError` naming it."""
        if self.env.get(EXTRA_DISTS_ENV):
            return ()
        found: list[str] = []
        for entry in self.config.extra_dists:
            directory = self.checkout / entry
            if not (directory / "pyproject.toml").is_file():
                raise DeployConfigurationError(
                    f"[{TABLE_NAME}] extra_dists: {entry} ({directory}) is not a directory holding "
                    "a pyproject.toml; name a directory of the checkout that does, or remove the "
                    "entry"
                )
            found.append(str(directory))
        return tuple(found)

    def _say_extra_dists(self) -> None:
        """`plan`'s lines of the extra distributions a build would install."""
        from_env = [d for d in self.env.get(EXTRA_DISTS_ENV, "").split(":") if d]
        if from_env:
            self._say(f"plan: {EXTRA_DISTS_ENV} is set and replaces [{TABLE_NAME}] extra_dists")
        else:
            self.extra_dist_dirs()
        for entry in from_env or self.config.extra_dists:
            self._say(f"plan: extra distribution {entry} (orchestrator image only)")

    def _build(self, runtimes: Sequence[str]) -> Mapping[str, str]:
        """The builder's tags for `runtimes`, the extra distributions passed when there are any."""
        extra_dists = self.extra_dist_dirs()
        if extra_dists:
            return self.builder(runtimes, extra_dists=extra_dists)
        return self.builder(runtimes)

    def _check_account(self) -> dict[str, Any]:
        """`sts.get_caller_identity`: the session's account must be the configured one."""
        identity, _ = self._call("sts", "get_caller_identity", {})
        account = str(identity.get("Account", ""))
        if account != self.config.account:
            raise DeployConfigurationError(
                f"the session's account is {account or 'unknown'}, the deploy configuration says "
                f"{self.config.account}: authenticate the session for the configured account (or fix "
                "the file) before deploying"
            )
        expiration = self._expiration()
        self._say(
            f"session: account {account} ({identity.get('Arn', '?')}); Expiration "
            f"{expiration or 'none (long-lived credentials)'}"
        )
        return dict(identity)

    # -- names --------------------------------------------------------------------------------

    def role_name(self, runtime: str) -> str:
        return f"{self.config.name_prefix}-agentcore-{runtime}"

    def policy_name(self, runtime: str) -> str:
        return f"{self.role_name(runtime)}-policy"

    def log_group_arn(self) -> str:
        return (
            f"arn:aws:logs:{self.config.region}:{self.config.account}:log-group:{LOG_GROUP_ROOT}/*"
        )

    def _image_digest(self, runtime: str) -> str | None:
        image = self.state.get("images", runtime)
        digest = image.get("digest") if isinstance(image, Mapping) else None
        return str(digest) if digest else None

    def _runtime_entry(self, runtime: str) -> dict[str, Any]:
        entry = self.state.get("runtimes", runtime)
        if not isinstance(entry, Mapping):
            raise DeployError(f"the {runtime} runtime is not deployed; run apply first")
        return dict(entry)

    def _access_point_arns(self) -> dict[str, str]:
        return {
            name: str(entry["arn"]) for name, entry in self.state.section("access_points").items()
        }

    def _runtime_arns(self) -> dict[str, str]:
        return {
            r: str(entry["arn"])
            for r in RUNTIMES
            if isinstance(entry := self.state.get("runtimes", r), Mapping)
        }

    # -- plan ---------------------------------------------------------------------------------

    def plan(self) -> Plan:
        """What `apply` would create, skip, update or re-point, and the missing VPC endpoints. Reads
        only: `sts.get_caller_identity`, `ec2.describe_vpc_endpoints` and
        `ec2.describe_route_tables` - when every subnet egresses through NAT, no endpoint is
        missing."""
        self._check_account()
        config, state = self.config, self.state
        exists = "exists"

        def item(resource: str, name: str, present: bool, otherwise: str = "create") -> PlanItem:
            return PlanItem(resource, name, exists if present else otherwise)

        items: list[PlanItem] = []
        for r in RUNTIMES:
            items.append(
                item("ecr repository", config.repository_name(r), state.get("ecr", r) is not None)
            )
        for r in RUNTIMES:
            items.append(
                item(
                    "image",
                    config.image_uri(r),
                    self._image_digest(r) is not None,
                    "build and push",
                )
            )
        items.append(
            item(
                "efs file system",
                file_system_name(config),
                state.get("efs", "file_system_id") is not None,
            )
        )
        groups = state.get("efs", "security_groups") or {}
        for which in SECURITY_GROUPS:
            items.append(
                item("security group", security_group_name(config, which), which in groups)
            )
        items.append(
            item(
                "ingress rule",
                f"tcp 2049 {security_group_name(config, 'mount_target')} <- "
                f"{security_group_name(config, 'runtime')}",
                bool(state.get("efs", "ingress")),
            )
        )
        targets = state.get("efs", "mount_targets") or {}
        for subnet in config.subnets:
            items.append(item("mount target", subnet, subnet in targets))
        for spec in ACCESS_POINTS:
            items.append(
                item("access point", spec.name, state.get("access_points", spec.name) is not None)
            )
        for r in RUNTIMES:
            items.append(item("role", self.role_name(r), state.get("roles", r) is not None))
        items.append(item("memory", MEMORY_NAME, state.get("memory", "id") is not None))
        items.append(
            item(
                "transaction search",
                f"{config.region} ({config.account})",
                bool(state.get("transaction_search", "enabled")),
            )
        )
        for r in RUNTIMES:
            entry = state.get("runtimes", r)
            if entry is None:
                action = "create"
            elif entry.get("digest") != self._image_digest(r):
                action = "update"
            else:
                action = exists
            items.append(PlanItem("runtime", RUNTIME_NAMES[r], action))
        for r in RUNTIMES:
            entry = state.get("runtimes", r)
            if entry is None or entry.get("endpoint_arn") is None:
                action = "create"
            elif entry.get("endpoint_version") != entry.get("version"):
                action = "re-point"
            else:
                action = exists
            items.append(PlanItem("endpoint", f"{RUNTIME_NAMES[r]}/{ENDPOINT_NAME}", action))

        required = (
            *REQUIRED_ENDPOINT_SERVICES(config.region),
            *hosted_endpoint_services(config.region, self.servers),
        )
        missing = tuple(
            (name, endpoint_type(name))
            for name in missing_endpoints(required, self._describe_vpc_endpoints())
        )
        # The endpoints are needed only without NAT egress.
        egress_nat: tuple[str, ...] = ()
        if missing:
            egress_nat = self._nat_on_every_subnet()
            if egress_nat:
                missing = ()
        for entry_item in items:
            self._say(f"plan: {entry_item.action:<15} {entry_item.resource} {entry_item.name}")
        self._say_extra_dists()
        # `model_arns` grants the role defaults beside `model_ids`; name the
        # ones the config does not list, so the operator sees where the grant comes from.
        for role, model_id in ROLE_MODEL_DEFAULTS.items():
            if model_id not in config.model_ids:
                self._say(
                    f"plan: role default {model_id} ({role}) is not in model_ids - the policy "
                    "grants it from the code's defaults"
                )
        for name, statement, roles in self._hosted_grants():
            self._say(
                f"plan: mcp server {name}: {_statement_text(statement)} -> {', '.join(roles)}"
            )
        if missing:
            for name, kind in missing:
                self._say(
                    f"plan: missing VPC endpoint {name} ({kind}) in {config.vpc_id} - create it or "
                    "route egress through NAT; the deploy never creates one"
                )
        elif egress_nat:
            self._say(
                f"plan: egress via NAT ({', '.join(egress_nat)}) for every subnet in "
                f"{config.vpc_id} - Interface endpoints optional"
            )
        else:
            self._say(f"plan: every required VPC endpoint is present in {config.vpc_id}")
        return Plan(tuple(items), missing, egress_nat)

    def _hosted_grants(self) -> list[tuple[str, dict[str, Any], list[str]]]:
        """Per declared hosted server with a known grant: its name, its statement and the names of
        the roles that get it, in `RUNTIMES` order."""
        grants: list[tuple[str, dict[str, Any], list[str]]] = []
        for name, declaration in self.servers.items():
            statement = mcp_servers.iam_statement(declaration, self.config.account)
            if statement:
                roles = [self.role_name(r) for r in hosted_runtimes(declaration)]
                grants.append((name, statement, roles))
        return grants

    def _nat_on_every_subnet(self, command: str = "plan") -> tuple[str, ...]:
        """The NAT gateways of the configured subnets when every one has a NAT default route, else
        `()`. A refused `describe_route_tables` is `()` too: the endpoint warnings stay. `command`
        starts the line that reports a refusal."""
        params = dict(describe_route_tables_params(self.config))
        tables: list[Mapping[str, Any]] = []
        while True:
            page, refused = self._call(
                "ec2", "describe_route_tables", params, tolerate=_ROUTE_TABLES_REFUSED
            )
            if refused:
                self._say(
                    f"{command}: ec2.describe_route_tables refused ({refused}) - NAT not checked"
                )
                return ()
            tables.extend(page.get("RouteTables", ()))
            token = page.get("NextToken")
            if not token:
                break
            params["NextToken"] = token
        nats = nat_egress(tables, self.config.subnets)
        if not nats or any(nat is None for nat in nats.values()):
            return ()
        return tuple(dict.fromkeys(str(nat) for nat in nats.values()))

    def _describe_vpc_endpoints(self) -> list[Mapping[str, Any]]:
        pages: list[Mapping[str, Any]] = []
        params = dict(describe_vpc_endpoints_params(self.config))
        while True:
            page, _ = self._call("ec2", "describe_vpc_endpoints", params)
            pages.append(page)
            token = page.get("NextToken")
            if not token:
                return pages
            params["NextToken"] = token

    # -- access --------------------------------------------------------------------------------

    def access(self, dry_run: bool) -> bool:
        """Bring the `Mcp*` statements of every recorded role's inline policy to the declared hosted
        servers, one line per statement: `add`, `remove`, `replace` (same `Sid`, another grant) or
        `unchanged`. A role whose statements differ gets its whole policy put again, unless
        `dry_run`. Then the VPC endpoints the servers' hosts need and the VPC lacks are named, under
        `plan`'s NAT rule. True when a role differed."""
        self._check_account()
        differed = False
        for runtime in RUNTIMES:
            if self.state.get("roles", runtime) is None:
                continue
            role = self.role_name(runtime)
            present = self._granted_statements(runtime)
            wanted = {
                str(statement["Sid"]): statement
                for statement in hosted_statements(runtime, self.servers, self.config.account)
            }
            changed = False
            for sid in sorted({*present, *wanted}):
                shown: Mapping[str, Any]
                if sid not in present:
                    verb, shown = "add", wanted[sid]
                elif sid not in wanted:
                    verb, shown = "remove", present[sid]
                elif _grant_of(present[sid]) != _grant_of(wanted[sid]):
                    verb, shown = "replace", wanted[sid]
                else:
                    verb, shown = "unchanged", wanted[sid]
                changed = changed or verb != "unchanged"
                self._say(f"access: {role}: {verb} {sid} {_statement_text(shown)}")
            if changed and not dry_run:
                self._put_policy(runtime)
            differed = differed or changed
        self._say_hosted_endpoints()
        return differed

    def _granted_statements(self, runtime: str) -> dict[str, Mapping[str, Any]]:
        """The `Mcp*` statements of the role's inline policy as IAM holds it, by `Sid`; none when
        the role has no such policy."""
        answer, missing = self._call(
            "iam",
            "get_role_policy",
            {"RoleName": self.role_name(runtime), "PolicyName": self.policy_name(runtime)},
            tolerate=_NOT_FOUND,
        )
        if missing:
            return {}
        document = answer.get("PolicyDocument") or {}
        if isinstance(document, str):
            document = json.loads(urllib.parse.unquote(document))
        statements = document.get("Statement", ()) if isinstance(document, Mapping) else ()
        if isinstance(statements, Mapping):
            statements = [statements]
        return {
            str(statement["Sid"]): statement
            for statement in statements
            if isinstance(statement, Mapping)
            and str(statement.get("Sid", "")).startswith(MCP_SID_PREFIX)
        }

    def _say_hosted_endpoints(self) -> None:
        """Name the VPC endpoints the declared hosts need and the VPC lacks; nothing is looked up
        when they need none."""
        services = hosted_endpoint_services(self.config.region, self.servers)
        if not services:
            return
        vpc = self.config.vpc_id
        missing = missing_endpoints(services, self._describe_vpc_endpoints())
        if not missing:
            self._say(f"access: every VPC endpoint the hosted servers need is present in {vpc}")
            return
        egress_nat = self._nat_on_every_subnet("access")
        if egress_nat:
            self._say(
                f"access: egress via NAT ({', '.join(egress_nat)}) for every subnet in {vpc} - "
                "the hosted servers need no VPC endpoint"
            )
            return
        for name in missing:
            self._say(
                f"access: missing VPC endpoint {name} ({endpoint_type(name)}) in {vpc} - create "
                "it or route egress through NAT; the deploy never creates one"
            )

    # -- apply ----------------------------------------------------------------------------------

    def apply(self) -> None:
        """Create what the state lacks, in order; update a runtime whose image digest moved."""
        self.extra_dist_dirs()
        self._check_account()
        self._apply_repositories()
        self._apply_images(RUNTIMES)
        self._apply_file_system()
        self._apply_security_groups()
        self._apply_mount_targets()
        self._apply_access_points()
        self._apply_roles()
        self._apply_memory()
        self._apply_transaction_search()
        for runtime in ROLE_RUNTIMES:
            self._put_policy(runtime)
        # Let IAM settle before the service checks the roles at CreateAgentRuntime,
        # as after the roles are created.
        self.sleep(IAM_PROPAGATION_S)
        self._apply_runtimes()
        self._apply_endpoints()
        self._say("apply: done")

    def _apply_repositories(self) -> None:
        for runtime in RUNTIMES:
            name = self.config.repository_name(runtime)
            if self.state.get("ecr", runtime) is not None:
                self._say(f"apply: ecr repository {name} exists")
                continue
            answer, code = self._call(
                "ecr",
                "create_repository",
                ecr_repository_params(self.config, runtime),
                tolerate={"RepositoryAlreadyExistsException"},
            )
            if code:
                answer, _ = self._call("ecr", "describe_repositories", {"repositoryNames": [name]})
                arn = answer["repositories"][0]["repositoryArn"]
            else:
                arn = answer["repository"]["repositoryArn"]
            self._record("ecr", runtime, arn)
            self._say(f"apply: ecr repository {name} {'adopted' if code else 'created'} {arn}")

    def _apply_images(self, runtimes: Sequence[str]) -> None:
        pending = [r for r in runtimes if self._image_digest(r) is None]
        for runtime in runtimes:
            if runtime not in pending:
                self._say(f"apply: image {self.config.image_uri(runtime)} pushed already")
        if pending:
            self._push_images(pending)

    def _push_images(self, runtimes: Sequence[str]) -> None:
        tags = self._build(runtimes)
        missing = [r for r in runtimes if r not in tags]
        if missing:
            raise DeployError(f"the builder answered no tag for {missing}")
        self._login_registry()
        for runtime in runtimes:
            uri = self.config.image_uri(runtime)
            digest = self.pusher(tags[runtime], uri)
            if not isinstance(digest, str) or not _DIGEST.fullmatch(digest):
                raise DeployError(
                    f"the pusher answered {digest!r} for {uri}; a digest is sha256:<64 hex>"
                )
            image: dict[str, Any] = {"uri": uri, "digest": digest}
            if runtime == "arm":
                # The arm CLI's version as the build labelled it; kept from the last push
                # when this image carries no label.
                recorded = self.inspector(tags[runtime]) or self._arm_cli_version()
                if recorded:
                    image["cli_version"] = recorded
                # The flags the build read from this image's `claude --help`. Never kept
                # from the push before: an image without the label may carry another CLI, and a
                # record without flags is asked of the runtime at launch.
                flags = self.flags_inspector(tags[runtime])
                if flags:
                    image["cli_flags"] = flags
            self._record("images", runtime, image)
            self._say(f"push: {uri} {digest}")

    def _arm_cli_version(self) -> str | None:
        """`images.arm.cli_version` of the state, or `None`."""
        entry = self.state.get("images", "arm")
        version = entry.get("cli_version") if isinstance(entry, Mapping) else None
        return str(version) if version else None

    def _arm_cli_flags(self) -> str | None:
        """`images.arm.cli_flags` of the state, or `None`."""
        entry = self.state.get("images", "arm")
        flags = entry.get("cli_flags") if isinstance(entry, Mapping) else None
        return str(flags) if flags else None

    def _login_registry(self) -> None:
        answer, _ = self._call("ecr", "get_authorization_token", {})
        data = (answer.get("authorizationData") or [{}])[0]
        try:
            decoded = base64.b64decode(data["authorizationToken"]).decode("utf-8")
            username, _, password = decoded.partition(":")
        except (KeyError, ValueError, UnicodeDecodeError) as exc:
            raise DeployError("ecr.get_authorization_token answered no usable token") from exc
        endpoint = str(data.get("proxyEndpoint") or f"https://{registry_host(self.config)}")
        registry = endpoint.split("://", 1)[-1]
        self.login(registry, username or ECR_USERNAME, password)
        self._say(f"login: {registry} ok")

    def _apply_file_system(self) -> None:
        if self.state.get("efs", "file_system_id") is not None:
            self._say(f"apply: efs file system {self.state.get('efs', 'file_system_id')} exists")
            return
        params = efs_file_system_params(self.config)
        answer, code = self._call(
            "efs", "create_file_system", params, tolerate={"FileSystemAlreadyExists"}
        )
        if code:
            answer, _ = self._call(
                "efs", "describe_file_systems", {"CreationToken": params["CreationToken"]}
            )
            file_system_id = answer["FileSystems"][0]["FileSystemId"]
        else:
            file_system_id = answer["FileSystemId"]
        self._record("efs", "file_system_id", file_system_id)
        self._wait(
            f"efs file system {file_system_id}",
            lambda: self._file_system_state(file_system_id),
            ready="available",
            failed={"error", "deleting", "deleted"},
        )
        self._say(f"apply: efs file system {file_system_id} available")

    def _file_system_state(self, file_system_id: str) -> tuple[str, str]:
        answer, _ = self._call("efs", "describe_file_systems", {"FileSystemId": file_system_id})
        return str(answer["FileSystems"][0].get("LifeCycleState", "")), ""

    def _apply_security_groups(self) -> None:
        groups = dict(self.state.get("efs", "security_groups") or {})
        for which in SECURITY_GROUPS:
            name = security_group_name(self.config, which)
            if which in groups:
                self._say(f"apply: security group {name} exists ({groups[which]})")
                continue
            answer, code = self._call(
                "ec2",
                "create_security_group",
                security_group_params(self.config, which),
                tolerate={"InvalidGroup.Duplicate"},
            )
            if code:
                answer, _ = self._call(
                    "ec2",
                    "describe_security_groups",
                    {
                        "Filters": [
                            {"Name": "group-name", "Values": [name]},
                            {"Name": "vpc-id", "Values": [self.config.vpc_id]},
                        ]
                    },
                )
                group_id = answer["SecurityGroups"][0]["GroupId"]
            else:
                group_id = answer["GroupId"]
            groups[which] = group_id
            self._record("efs", "security_groups", groups)
            self._say(f"apply: security group {name} {'adopted' if code else 'created'} {group_id}")
        if self.state.get("efs", "ingress"):
            return
        _, code = self._call(
            "ec2",
            "authorize_security_group_ingress",
            ingress_2049_params(groups["mount_target"], groups["runtime"]),
            tolerate={"InvalidPermission.Duplicate"},
        )
        self._record("efs", "ingress", True)
        self._say(
            f"apply: ingress tcp 2049 {groups['mount_target']} <- {groups['runtime']} "
            f"{'exists' if code else 'authorized'}"
        )

    def _apply_mount_targets(self) -> None:
        file_system_id = str(self.state.get("efs", "file_system_id"))
        security_group = str((self.state.get("efs", "security_groups") or {})["mount_target"])
        targets = dict(self.state.get("efs", "mount_targets") or {})
        created: list[str] = []
        for subnet in self.config.subnets:
            if subnet in targets:
                self._say(f"apply: mount target {targets[subnet]} in {subnet} exists")
                continue
            answer, code = self._call(
                "efs",
                "create_mount_target",
                mount_target_params(file_system_id, subnet, security_group),
                tolerate={"MountTargetConflict"},
            )
            if code:
                answer, _ = self._call(
                    "efs", "describe_mount_targets", {"FileSystemId": file_system_id}
                )
                target_id = next(
                    t["MountTargetId"] for t in answer["MountTargets"] if t["SubnetId"] == subnet
                )
            else:
                target_id = answer["MountTargetId"]
            targets[subnet] = target_id
            self._record("efs", "mount_targets", targets)
            created.append(target_id)
            self._say(
                f"apply: mount target {target_id} in {subnet} {'adopted' if code else 'created'}"
            )
        for target_id in created:
            self._wait(
                f"mount target {target_id}",
                functools.partial(self._mount_target_state, target_id),
                ready="available",
                failed={"error", "deleting", "deleted"},
            )

    def _mount_target_state(self, target_id: str) -> tuple[str, str]:
        answer, _ = self._call("efs", "describe_mount_targets", {"MountTargetId": target_id})
        return str(answer["MountTargets"][0].get("LifeCycleState", "")), ""

    def _apply_access_points(self) -> None:
        file_system_id = str(self.state.get("efs", "file_system_id"))
        created: list[str] = []
        for spec in ACCESS_POINTS:
            existing = self.state.get("access_points", spec.name)
            if existing is not None:
                self._say(f"apply: access point {spec.name} exists ({existing['id']})")
                continue
            answer, code = self._call(
                "efs",
                "create_access_point",
                access_point_params(file_system_id, spec, self.config.tags),
                tolerate={"AccessPointAlreadyExists"},
            )
            if code:
                answer, _ = self._call(
                    "efs", "describe_access_points", {"FileSystemId": file_system_id}
                )
                answer = next(
                    ap
                    for ap in answer["AccessPoints"]
                    if any(
                        t.get("Key") == "Name" and t.get("Value") == spec.name
                        for t in ap.get("Tags", [])
                    )
                )
            entry = {"arn": answer["AccessPointArn"], "id": answer["AccessPointId"]}
            self._record("access_points", spec.name, entry)
            created.append(entry["id"])
            self._say(
                f"apply: access point {spec.name} {'adopted' if code else 'created'} {entry['arn']}"
            )
        for access_point_id in created:
            self._wait(
                f"access point {access_point_id}",
                functools.partial(self._access_point_state, access_point_id),
                ready="available",
                failed={"error", "deleting", "deleted"},
            )

    def _access_point_state(self, access_point_id: str) -> tuple[str, str]:
        answer, _ = self._call("efs", "describe_access_points", {"AccessPointId": access_point_id})
        return str(answer["AccessPoints"][0].get("LifeCycleState", "")), ""

    def _apply_roles(self) -> None:
        created = False
        trust = json.dumps(trust_policy(self.config.account, self.config.region))
        for runtime in RUNTIMES:
            name = self.role_name(runtime)
            if self.state.get("roles", runtime) is not None:
                self._say(f"apply: role {name} exists")
                continue
            params: dict[str, Any] = {
                "RoleName": name,
                "AssumeRolePolicyDocument": trust,
                "Description": f"Execution role of the {RUNTIME_NAMES[runtime]} AgentCore runtime",
            }
            if self.config.tags:
                params["Tags"] = _name_tags(self.config.tags)
            answer, code = self._call(
                "iam",
                "create_role",
                params,
                tolerate={"EntityAlreadyExists", "EntityAlreadyExistsException"},
            )
            if code:
                answer, _ = self._call("iam", "get_role", {"RoleName": name})
            arn = answer["Role"]["Arn"]
            self._record("roles", runtime, arn)
            created = created or not code
            self._say(f"apply: role {name} {'adopted' if code else 'created'} {arn}")
        if created:
            self.sleep(IAM_PROPAGATION_S)

    def _put_policy(self, runtime: str) -> None:
        """`put_role_policy` with `builders_runtime.runtime_policy` - always, so a policy follows the
        builders (and, for the orchestrator, the runtimes it knows of)."""
        memory_arn = self.state.get("memory", "arn")
        if not memory_arn:
            raise DeployError("the memory resource is not deployed; run apply first")
        document = runtime_policy(
            runtime,
            self.config,
            access_point_arns=self._access_point_arns(),
            memory_arn=str(memory_arn),
            runtime_arns=self._runtime_arns() if runtime == "orchestrator" else None,
            log_group_arn=self.log_group_arn(),
            hosted=hosted_statements(runtime, self.servers, self.config.account),
        )
        self._call(
            "iam",
            "put_role_policy",
            {
                "RoleName": self.role_name(runtime),
                "PolicyName": self.policy_name(runtime),
                "PolicyDocument": json.dumps(document),
            },
        )
        self._say(f"apply: policy {self.policy_name(runtime)} put")

    def _apply_memory(self) -> None:
        memory_id = self.state.get("memory", "id")
        if memory_id is not None:
            self._say(f"apply: memory {MEMORY_NAME} exists ({memory_id})")
            return
        answer, _ = self._call(
            "agentcore_control",
            "create_memory",
            memory_params(self.config, client_token=_token("aa-memory")),
        )
        memory = answer["memory"]
        self._record("memory", "id", memory["id"])
        self._record("memory", "arn", memory["arn"])
        self._wait(
            f"memory {memory['id']}",
            lambda: self._memory_state(str(memory["id"])),
            ready="ACTIVE",
            failed={"FAILED", "DELETING"},
        )
        self._say(f"apply: memory {MEMORY_NAME} created {memory['arn']} ACTIVE")

    def _memory_state(self, memory_id: str) -> tuple[str, str]:
        answer, _ = self._call("agentcore_control", "get_memory", {"memoryId": memory_id})
        memory = answer.get("memory", {})
        return str(memory.get("status", "")), str(memory.get("failureReason", "") or "")

    def _apply_transaction_search(self) -> None:
        """Enable CloudWatch Transaction Search once per account and region - reading the trace
        destination first: an account that already sends traces to CloudWatch
        Logs (another AgentCore workload, an earlier apply whose state was lost) is recorded as
        pre-existing and never re-sent, because the service refuses to set what is already set
        (`InvalidRequestException: The destination is already set to CloudWatchLogs`).
        The resource policy and the indexing rule are idempotent updates and are
        put either way."""
        if self.state.get("transaction_search", "enabled"):
            self._say("apply: transaction search enabled already")
            return
        params = transaction_search_params(self.config)
        current, _ = self._call("xray", "get_trace_segment_destination", {})
        current = current or {}
        self._call("logs", "put_resource_policy", params["put_resource_policy"])
        source = "apply"
        if current.get("Destination") == TRANSACTION_SEARCH_DESTINATION:
            destination = current
            source = "pre-existing"
        else:
            try:
                destination, _ = self._call(
                    "xray",
                    "update_trace_segment_destination",
                    params["update_trace_segment_destination"],
                )
            except DeployError as exc:
                if "already set to" not in str(exc):
                    raise
                destination, source = current, "pre-existing"
        self._call("xray", "update_indexing_rule", params["update_indexing_rule"])
        self._record("transaction_search", "enabled", True)
        self._record("transaction_search", "source", source)
        self._record(
            "transaction_search",
            "destination",
            {
                "Destination": destination.get("Destination"),
                "Status": destination.get("Status"),
            },
        )
        verb = "already enabled" if source == "pre-existing" else "enabled"
        self._say(
            f"apply: transaction search {verb} in {self.config.region} "
            f"({destination.get('Destination')} {destination.get('Status')})"
        )

    def _runtime_body(self, runtime: str) -> dict[str, Any]:
        """The keyword arguments `create_runtime_params`/`update_runtime_params` share."""
        role_arn = self.state.get("roles", runtime)
        groups = self.state.get("efs", "security_groups") or {}
        if not role_arn or "runtime" not in groups:
            raise DeployError(f"the {runtime} role or the runtime security group is not deployed")
        runtime_arns = self._runtime_arns() if runtime == "orchestrator" else None
        return {
            "image_uri": container_uri(self.config, runtime, self._image_digest(runtime)),
            "role_arn": str(role_arn),
            "access_points": self._access_point_arns(),
            "security_group": str(groups["runtime"]),
            "client_token": _token(f"aa-{runtime}"),
            "environment": runtime_environment(
                runtime,
                self.config,
                runtime_arns=runtime_arns,
                memory_id=self.state.get("memory", "id"),
                **(
                    {"arm_cli_version": self._arm_cli_version()}
                    if runtime == "orchestrator" and self._arm_cli_version()
                    else {}
                ),
                **(
                    {"arm_cli_flags": self._arm_cli_flags()}
                    if runtime == "orchestrator" and self._arm_cli_flags()
                    else {}
                ),
            ),
        }

    def _apply_runtimes(self) -> None:
        touched = [r for r in ROLE_RUNTIMES if self._create_or_update_runtime(r)]
        for runtime in touched:
            self._wait_runtime(runtime)
        fresh = self.state.get("runtimes", "orchestrator") is None
        self._put_policy("orchestrator")
        if self._create_or_update_runtime("orchestrator"):
            self._wait_runtime("orchestrator")
        if fresh:
            self._put_policy("orchestrator")

    def _create_or_update_runtime(self, runtime: str) -> bool:
        """Create a missing runtime, update one whose image digest moved; True when a wait is due."""
        entry = self.state.get("runtimes", runtime)
        if entry is None:
            self._create_runtime(runtime)
            return True
        if entry.get("digest") != self._image_digest(runtime):
            self._update_runtime(runtime)
            return True
        self._say(
            f"apply: runtime {RUNTIME_NAMES[runtime]} exists ({entry['id']} v{entry['version']})"
        )
        return False

    def _create_runtime(self, runtime: str) -> None:
        params = create_runtime_params(runtime, self.config, **self._runtime_body(runtime))
        answer, _ = self._call("agentcore_control", "create_agent_runtime", params)
        entry = {
            "arn": answer["agentRuntimeArn"],
            "id": answer["agentRuntimeId"],
            "version": str(answer.get("agentRuntimeVersion", "1")),
            "previous_version": None,
            "digest": self._image_digest(runtime),
            "endpoint_arn": None,
            "endpoint_version": None,
        }
        self._record("runtimes", runtime, entry)
        self._say(
            f"apply: runtime {RUNTIME_NAMES[runtime]} created {entry['arn']} v{entry['version']}"
        )

    def _update_runtime(self, runtime: str) -> None:
        entry = self._runtime_entry(runtime)
        params = update_runtime_params(
            runtime, self.config, runtime_id=str(entry["id"]), **self._runtime_body(runtime)
        )
        answer, _ = self._call("agentcore_control", "update_agent_runtime", params)
        entry["version"] = str(answer.get("agentRuntimeVersion", entry["version"]))
        entry["digest"] = self._image_digest(runtime)
        self._record("runtimes", runtime, entry)
        self._say(
            f"update: runtime {RUNTIME_NAMES[runtime]} v{entry['version']} on {entry['digest']}"
        )

    def _wait_runtime(self, runtime: str) -> None:
        entry = self._runtime_entry(runtime)
        self._wait(
            f"runtime {RUNTIME_NAMES[runtime]} ({entry['id']})",
            lambda: self._runtime_state(str(entry["id"])),
            ready="READY",
            failed=_RUNTIME_FAILED,
        )
        self._say(f"wait: runtime {RUNTIME_NAMES[runtime]} READY")

    def _runtime_state(self, runtime_id: str) -> tuple[str, str]:
        answer, _ = self._call(
            "agentcore_control", "get_agent_runtime", {"agentRuntimeId": runtime_id}
        )
        return str(answer.get("status", "")), str(answer.get("failureReason", "") or "")

    def _apply_endpoints(self) -> None:
        pending: list[str] = []
        for runtime in RUNTIMES:
            entry = self._runtime_entry(runtime)
            if entry.get("endpoint_arn") is None:
                params = endpoint_params(
                    str(entry["id"]),
                    ENDPOINT_NAME,
                    int(entry["version"]),
                    client_token=_token(f"aa-{runtime}-endpoint"),
                )
                answer, _ = self._call("agentcore_control", "create_agent_runtime_endpoint", params)
                entry["endpoint_arn"] = answer["agentRuntimeEndpointArn"]
                entry["endpoint_version"] = str(entry["version"])
                self._record("runtimes", runtime, entry)
                pending.append(runtime)
                self._say(
                    f"apply: endpoint {RUNTIME_NAMES[runtime]}/{ENDPOINT_NAME} created at "
                    f"v{entry['version']}"
                )
            elif entry.get("endpoint_version") != entry.get("version"):
                self._repoint(runtime, str(entry["version"]))
            else:
                self._say(
                    f"apply: endpoint {RUNTIME_NAMES[runtime]}/{ENDPOINT_NAME} exists at "
                    f"v{entry['endpoint_version']}"
                )
        for runtime in pending:
            self._wait_endpoint(runtime)

    def _repoint(self, runtime: str, version: str) -> None:
        """`update_agent_runtime_endpoint` `live` to `version`, wait `READY`, record the version it
        served before as `previous_version` - what `rollback` takes."""
        entry = self._runtime_entry(runtime)
        if entry.get("endpoint_arn") is None:
            raise DeployError(
                f"the {runtime} runtime has no {ENDPOINT_NAME} endpoint; run apply first"
            )
        params = update_endpoint_params(
            str(entry["id"]),
            ENDPOINT_NAME,
            int(version),
            client_token=_token(f"aa-{runtime}-endpoint"),
        )
        self._call("agentcore_control", "update_agent_runtime_endpoint", params)
        entry["previous_version"] = entry.get("endpoint_version")
        entry["endpoint_version"] = str(version)
        self._record("runtimes", runtime, entry)
        self._wait_endpoint(runtime)
        self._say(
            f"endpoint: {RUNTIME_NAMES[runtime]}/{ENDPOINT_NAME} -> v{version} "
            f"(was v{entry['previous_version']})"
        )

    def _wait_endpoint(self, runtime: str) -> None:
        entry = self._runtime_entry(runtime)
        self._wait(
            f"endpoint {RUNTIME_NAMES[runtime]}/{ENDPOINT_NAME}",
            lambda: self._endpoint_state(str(entry["id"])),
            ready="READY",
            failed=_RUNTIME_FAILED,
        )

    def _endpoint_state(self, runtime_id: str) -> tuple[str, str]:
        answer, _ = self._call(
            "agentcore_control",
            "get_agent_runtime_endpoint",
            {"agentRuntimeId": runtime_id, "endpointName": ENDPOINT_NAME},
        )
        return str(answer.get("status", "")), str(answer.get("failureReason", "") or "")

    # -- update / rollback ----------------------------------------------------------------------

    def update(self, only: Sequence[str], images_only: bool = False) -> None:
        """Build and push the images of `only`; unless `images_only`, make a runtime version on each
        and re-point `live` to it."""
        runtimes = _runtimes_of(only)
        self.extra_dist_dirs()
        self._check_account()
        if not images_only:
            for runtime in runtimes:
                self._runtime_entry(runtime)
        arm_cli_before = self._arm_cli_version()
        arm_flags_before = self._arm_cli_flags()
        self._push_images(runtimes)
        if images_only:
            self._say(f"update: images pushed for {', '.join(runtimes)}; runtimes untouched")
            return
        # The orchestrator's environment carries the arm CLI's recorded
        # version, so a new arm image with another version re-versions the orchestrator too (same
        # image, new environment) - else its launches would judge the version of the arm before.
        # Likewise the flags its `claude --help` names - recorded, changed or
        # gone (an image without the label): the orchestrator must not answer for the arm before.
        arm_cli_after = self._arm_cli_version()
        arm_flags_after = self._arm_cli_flags()
        version_moved = arm_cli_after is not None and arm_cli_after != arm_cli_before
        if (
            "arm" in runtimes
            and "orchestrator" not in runtimes
            and (version_moved or arm_flags_after != arm_flags_before)
            and self.state.get("runtimes", "orchestrator") is not None
        ):
            runtimes = [*runtimes, "orchestrator"]
            what = f"is now {arm_cli_after}" if version_moved else "names other launch flags"
            self._say(
                f"update: the arm CLI {what}; the orchestrator gets a new version "
                "to carry it (same image)"
            )
        for runtime in runtimes:
            self._update_runtime(runtime)
        for runtime in runtimes:
            self._wait_runtime(runtime)
        for runtime in runtimes:
            self._repoint(runtime, str(self._runtime_entry(runtime)["version"]))
        self._say(f"update: done for {', '.join(runtimes)}")

    def rollback(self, only: str, version: str) -> None:
        """Re-point `live` of runtime `only` to `version` and record it."""
        runtime = _runtime_of(only.strip())
        if not _VERSION.match(str(version).strip()):
            raise DeployConfigurationError(
                f"--version must be a runtime version number (1..99999), got {version!r}"
            )
        self._check_account()
        self._runtime_entry(runtime)
        self._repoint(runtime, str(version).strip())
        self._say(f"rollback: {RUNTIME_NAMES[runtime]} live at v{version}")

    # -- publish-config -------------------------------------------------------------------------

    def publish_config(self, config_type: str, directory: str | Path) -> str:
        """Ship `directory` to `/aa-config/<type>` through the orchestrator's `publish_config` action;
        record and return the digest it answers, which must equal `efs.config_digest` of the
        directory."""
        _runtime_of(config_type)
        orchestrator = self._runtime_entry("orchestrator")
        if orchestrator.get("endpoint_arn") is None:
            raise DeployError("the orchestrator has no live endpoint; run apply first")
        try:
            files = read_config_directory(Path(directory))
        except ClientConfigurationError as exc:
            raise DeployConfigurationError(str(exc)) from exc
        local = config_digest(directory)
        self._check_account()
        answer = self._invoke_orchestrator(
            {"action": ACTION_PUBLISH_CONFIG, "type": config_type, "files": files}
        )
        digest = answer.get("digest")
        if not isinstance(digest, str) or not digest:
            raise DeployError(f"the orchestrator answered no digest for publish_config: {answer}")
        self._record("config_digests", config_type, digest)
        self._say(
            f"publish-config: {config_type} <- {directory} ({len(files)} files) digest {digest}"
        )
        if digest != local:
            raise DeployError(
                f"the orchestrator wrote {config_type} with digest {digest}, the local directory "
                f"digests {local}: the files differ after transport (line endings, or a file changed "
                "while publishing); publish again"
            )
        return digest

    def publish_m2_snapshot(
        self, directory: str | Path, *, chunk_bytes: int = m2_snapshot.CHUNK_BYTES
    ) -> dict[str, Any]:
        """Ship the operator's Maven snapshot (`AA_ARM_CACHE_BASELINE`'s directory, `m2/repository`
        and the other kinds present) to `<EFS root>/m2/snapshot-<digest>/` through the orchestrator:
        the tar in `chunk_bytes` base64 chunks,
        each a `publish_m2_chunk`, then `publish_m2_finish`, all on one orchestrator session. One line
        per chunk; the final record - `digest`, `files`, `bytes`, `current`, `published_at` - is
        printed, stored as `efs.m2_snapshot` in the state and returned. The digest the orchestrator
        answers must be the local one."""
        orchestrator = self._runtime_entry("orchestrator")
        if orchestrator.get("endpoint_arn") is None:
            raise DeployError("the orchestrator has no live endpoint; run apply first")
        snapshot = Path(directory)
        try:
            record = m2_snapshot.describe_snapshot(snapshot)
        except m2_snapshot.SnapshotError as exc:
            raise DeployConfigurationError(str(exc)) from exc
        self._check_account()
        m2 = record.kinds["m2"]
        self._say(
            f"publish-m2-snapshot: {snapshot} digest {record.digest} - m2 {m2.files} files, "
            f"{m2.bytes} bytes; chunks of {chunk_bytes} bytes"
        )
        session_id = new_invocation_id()
        digest: str | None = None
        total = 0
        try:
            for chunk in m2_snapshot.iter_chunks(snapshot, chunk_bytes):
                if chunk.digest != record.digest:
                    raise DeployError(
                        f"{snapshot} changed while publishing: it digested {record.digest}, the "
                        f"stream carries {chunk.digest}; publish again"
                    )
                digest, total = chunk.digest, chunk.total
                answer = self._invoke_orchestrator(chunk.as_payload(), session_id=session_id)
                self._say(
                    f"publish-m2-snapshot: chunk {chunk.index + 1}/{chunk.total} "
                    f"({answer.get('received')} received)"
                )
        except m2_snapshot.SnapshotError as exc:
            raise DeployError(str(exc)) from exc
        if digest is None:  # pragma: no cover - a tar is never empty
            raise DeployError(f"{snapshot} produced no chunks")
        self._say(
            "publish-m2-snapshot: finish - the orchestrator extracts the parts on EFS and verifies "
            "the digest; this takes minutes"
        )
        answer = self._invoke_orchestrator(
            m2_snapshot.finish_payload(digest, total), session_id=session_id
        )
        answered = answer.get("digest")
        if answered != record.digest:
            raise DeployError(
                f"the orchestrator installed a snapshot with digest {answered!r}, the local directory "
                f"digests {record.digest}: the snapshot differs after transport; publish again"
            )
        result: dict[str, Any] = {
            "digest": record.digest,
            "files": int(answer.get("files") or 0),
            "bytes": int(answer.get("bytes") or 0),
            "current": answer.get("current"),
            "published_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        self._record("efs", "m2_snapshot", result)
        self._say(
            f"publish-m2-snapshot: snapshot {record.digest} - m2 {result['files']} files, "
            f"{result['bytes']} bytes in {total} chunks; {result['current']} -> "
            f"{answer.get('snapshot') or record.digest}"
        )
        return result

    def _invoke_orchestrator(
        self, payload: Mapping[str, Any], *, session_id: str | None = None
    ) -> Mapping[str, Any]:
        """One data-plane call to the orchestrator's live endpoint; `session_id` (default: a fresh
        one) lets a multi-call operation such as `publish_m2_snapshot` stay on one session."""
        orchestrator = self._runtime_entry("orchestrator")
        action = str(payload.get("action"))
        response, _ = self._call(
            "agentcore_data",
            "invoke_agent_runtime",
            {
                "agentRuntimeArn": str(orchestrator["arn"]),
                "runtimeSessionId": session_id or new_invocation_id(),
                "qualifier": ENDPOINT_NAME,
                "contentType": "application/json",
                "accept": "application/json",
                "payload": json.dumps(payload).encode("utf-8"),
            },
        )
        body = response["response"].read()
        text = body.decode("utf-8") if isinstance(body, bytes) else str(body)
        try:
            answer = json.loads(text) if text.strip() else {}
        except ValueError as exc:
            raise DeployError(f"the orchestrator answered {action} with non-JSON text") from exc
        if not isinstance(answer, Mapping):
            raise DeployError(
                f"the orchestrator answered {action} with a {type(answer).__name__}, not an object"
            )
        if answer.get("error"):
            raise DeployError(f"the orchestrator refused {action}: {answer['error']}")
        return answer

    # -- destroy --------------------------------------------------------------------------------

    def destroy(self, keep_efs: bool = False, delete_data: bool = False) -> None:
        """Delete everything recorded, in reverse order. With a file system recorded and neither flag,
        the orchestrator is asked for `runs/` first and a non-empty answer is a refusal."""
        self._check_account()
        if self.state.get("efs", "file_system_id") is not None and not keep_efs and not delete_data:
            self._refuse_over_runs()
        self._destroy_endpoints()
        self._destroy_runtimes()
        for key in list(self.state.section("transaction_search")):
            self._forget("transaction_search", key)
        self._destroy_memory()
        self._destroy_roles()
        if keep_efs:
            self._say(
                "destroy: --keep-efs: the file system, its mount targets, access points and the "
                "security groups stay"
            )
        else:
            self._destroy_access_points()
            self._destroy_mount_targets()
            self._destroy_security_groups()
            self._destroy_file_system()
            for key in list(self.state.section("config_digests")):
                self._forget("config_digests", key)
        self._destroy_repositories()
        self._say("destroy: done")

    def _refuse_over_runs(self) -> None:
        remedy = (
            "pass --keep-efs to leave the file system (and its runs) in place, or --delete-data to "
            "delete it with everything under runs/"
        )
        orchestrator = self.state.get("runtimes", "orchestrator")
        if not isinstance(orchestrator, Mapping) or orchestrator.get("endpoint_arn") is None:
            raise DeployError(
                f"cannot verify that runs/ on the file system is empty (no orchestrator endpoint to "
                f"ask); {remedy}"
            )
        answer = self._invoke_orchestrator({"action": ACTION_LIST_RUNS})
        runs = answer.get("runs")
        if not isinstance(runs, list):
            raise DeployError(f"the orchestrator answered {ACTION_LIST_RUNS} without a runs list")
        if runs:
            shown = ", ".join(str(r) for r in runs[:5]) + (" ..." if len(runs) > 5 else "")
            raise DeployError(
                f"the file system holds {len(runs)} entries under runs/ ({shown}); {remedy}"
            )
        self._say("destroy: runs/ is empty")

    def _destroy_endpoints(self) -> None:
        pending: list[tuple[str, str]] = []
        for runtime in reversed(RUNTIMES):
            entry = self.state.get("runtimes", runtime)
            if not isinstance(entry, Mapping) or entry.get("endpoint_arn") is None:
                continue
            runtime_id = str(entry["id"])
            self._call(
                "agentcore_control",
                "delete_agent_runtime_endpoint",
                {"agentRuntimeId": runtime_id, "endpointName": ENDPOINT_NAME},
                tolerate=_NOT_FOUND,
            )
            pending.append((runtime, runtime_id))
            self._say(f"destroy: endpoint {RUNTIME_NAMES[runtime]}/{ENDPOINT_NAME} deleting")
        for runtime, runtime_id in pending:
            self._wait_gone(
                f"endpoint {RUNTIME_NAMES[runtime]}/{ENDPOINT_NAME}",
                functools.partial(
                    self._status_or_none,
                    "agentcore_control",
                    "get_agent_runtime_endpoint",
                    {"agentRuntimeId": runtime_id, "endpointName": ENDPOINT_NAME},
                    _read_status,
                ),
            )
            entry = dict(self.state.get("runtimes", runtime))
            entry["endpoint_arn"] = None
            entry["endpoint_version"] = None
            self._record("runtimes", runtime, entry)

    def _destroy_runtimes(self) -> None:
        pending: list[tuple[str, str]] = []
        for runtime in reversed(RUNTIMES):
            entry = self.state.get("runtimes", runtime)
            if not isinstance(entry, Mapping):
                continue
            runtime_id = str(entry["id"])
            self._call(
                "agentcore_control",
                "delete_agent_runtime",
                {"agentRuntimeId": runtime_id},
                tolerate=_NOT_FOUND,
            )
            pending.append((runtime, runtime_id))
            self._say(f"destroy: runtime {RUNTIME_NAMES[runtime]} deleting")
        for runtime, runtime_id in pending:
            self._wait_gone(
                f"runtime {RUNTIME_NAMES[runtime]}",
                functools.partial(
                    self._status_or_none,
                    "agentcore_control",
                    "get_agent_runtime",
                    {"agentRuntimeId": runtime_id},
                    _read_status,
                ),
            )
            self._forget("runtimes", runtime)

    def _destroy_memory(self) -> None:
        memory_id = self.state.get("memory", "id")
        if memory_id is None:
            return
        self._call(
            "agentcore_control",
            "delete_memory",
            {"memoryId": str(memory_id), "clientToken": _token("aa-memory-delete")},
            tolerate=_NOT_FOUND,
        )
        self._wait_gone(
            f"memory {memory_id}",
            functools.partial(
                self._status_or_none,
                "agentcore_control",
                "get_memory",
                {"memoryId": str(memory_id)},
                _read_memory_status,
            ),
        )
        for key in list(self.state.section("memory")):
            self._forget("memory", key)
        self._say(f"destroy: memory {memory_id} deleted")

    def _destroy_roles(self) -> None:
        for runtime in reversed(RUNTIMES):
            if self.state.get("roles", runtime) is None:
                continue
            name = self.role_name(runtime)
            self._call(
                "iam",
                "delete_role_policy",
                {"RoleName": name, "PolicyName": self.policy_name(runtime)},
                tolerate=_NOT_FOUND,
            )
            self._call("iam", "delete_role", {"RoleName": name}, tolerate=_NOT_FOUND)
            self._forget("roles", runtime)
            self._say(f"destroy: role {name} deleted")

    def _destroy_access_points(self) -> None:
        pending: list[tuple[str, str]] = []
        for spec in reversed(ACCESS_POINTS):
            entry = self.state.get("access_points", spec.name)
            if not isinstance(entry, Mapping):
                continue
            access_point_id = str(entry["id"])
            self._call(
                "efs",
                "delete_access_point",
                {"AccessPointId": access_point_id},
                tolerate=_NOT_FOUND,
            )
            pending.append((spec.name, access_point_id))
        for name, access_point_id in pending:
            self._wait_gone(
                f"access point {name}",
                functools.partial(
                    self._status_or_none,
                    "efs",
                    "describe_access_points",
                    {"AccessPointId": access_point_id},
                    _read_lifecycle("AccessPoints"),
                ),
            )
            self._forget("access_points", name)
            self._say(f"destroy: access point {name} deleted")

    def _destroy_mount_targets(self) -> None:
        targets = dict(self.state.get("efs", "mount_targets") or {})
        for subnet, target_id in list(targets.items()):
            self._call(
                "efs", "delete_mount_target", {"MountTargetId": str(target_id)}, tolerate=_NOT_FOUND
            )
        for subnet, target_id in list(targets.items()):
            self._wait_gone(
                f"mount target {target_id}",
                functools.partial(
                    self._status_or_none,
                    "efs",
                    "describe_mount_targets",
                    {"MountTargetId": str(target_id)},
                    _read_lifecycle("MountTargets"),
                ),
            )
            del targets[subnet]
            if targets:
                self._record("efs", "mount_targets", targets)
            else:
                self._forget("efs", "mount_targets")
            self._say(f"destroy: mount target {target_id} in {subnet} deleted")

    def _destroy_security_groups(self) -> None:
        groups = dict(self.state.get("efs", "security_groups") or {})
        for which in reversed(SECURITY_GROUPS):
            if which not in groups:
                continue
            group_id = str(groups[which])
            for _ in range(MAX_WAIT_POLLS):
                _, code = self._call(
                    "ec2",
                    "delete_security_group",
                    {"GroupId": group_id},
                    tolerate=_NOT_FOUND | {"DependencyViolation"},
                )
                if code != "DependencyViolation":
                    break
                self.sleep(WAIT_INTERVAL_S)
            else:
                raise DeployError(
                    f"security group {group_id} is still in use after "
                    f"{MAX_WAIT_POLLS * WAIT_INTERVAL_S:.0f} s"
                )
            del groups[which]
            if groups:
                self._record("efs", "security_groups", groups)
            else:
                self._forget("efs", "security_groups")
            self._say(f"destroy: security group {group_id} deleted")
        self._forget("efs", "ingress")

    def _destroy_file_system(self) -> None:
        file_system_id = self.state.get("efs", "file_system_id")
        if file_system_id is None:
            return
        self._call(
            "efs", "delete_file_system", {"FileSystemId": str(file_system_id)}, tolerate=_NOT_FOUND
        )
        self._wait_gone(
            f"efs file system {file_system_id}",
            lambda: self._status_or_none(
                "efs",
                "describe_file_systems",
                {"FileSystemId": str(file_system_id)},
                lambda a: str(a["FileSystems"][0].get("LifeCycleState", "")),
            ),
        )
        self._forget("efs", "file_system_id")
        self._say(f"destroy: efs file system {file_system_id} deleted")

    def _destroy_repositories(self) -> None:
        for runtime in reversed(RUNTIMES):
            if self.state.get("ecr", runtime) is None:
                self.state.forget("images", runtime)
                continue
            name = self.config.repository_name(runtime)
            self._call(
                "ecr",
                "delete_repository",
                {"repositoryName": name, "force": True},
                tolerate=_NOT_FOUND,
            )
            self.state.forget("images", runtime)
            self._forget("ecr", runtime)
            self._say(f"destroy: ecr repository {name} deleted (with its images)")
        self._save()

    # -- status ---------------------------------------------------------------------------------

    def status(self) -> dict[str, Any]:
        """Runtimes, versions, endpoint states, memory state, EFS ids, the log groups, the dashboard
        URL and a Logs Insights query template; printed and returned."""
        identity = self._check_account()
        config, state = self.config, self.state
        report: dict[str, Any] = {
            "account": str(identity.get("Account", "")),
            "caller": identity.get("Arn"),
            "expiration": self._expiration(),
            "region": config.region,
            "efs": {
                "file_system_id": state.get("efs", "file_system_id"),
                "mount_targets": dict(state.get("efs", "mount_targets") or {}),
                "security_groups": dict(state.get("efs", "security_groups") or {}),
                "access_points": {
                    name: entry.get("id") for name, entry in state.section("access_points").items()
                },
                "m2_snapshot": state.get("efs", "m2_snapshot"),
            },
            "memory": self._memory_status(),
            "runtimes": {},
            "log_groups": [],
            "dashboard_url": dashboard_url(config.region),
            "insights_query": insights_query("<invocation_id>"),
            "config_digests": dict(state.section("config_digests")),
        }
        self._say(f"status: region {config.region}; file system {report['efs']['file_system_id']}")
        # What the roles' policies are built to grant - the chat models and the
        # store's embedding model (the store server's semantic search).
        report["model_ids"] = list(config.model_ids)
        report["store_model_ids"] = list(config.store_model_ids)
        self._say(f"status: models {', '.join(config.model_ids)} (+ the code's role defaults)")
        for store_model in config.store_model_ids:
            self._say(
                f"status: store model {store_model} ({STORE_MODEL_ACTION}, every runtime role)"
            )
        for name, access_point_id in report["efs"]["access_points"].items():
            self._say(f"status: access point {name} {access_point_id}")
        published = report["efs"]["m2_snapshot"]
        if isinstance(published, Mapping):
            self._say(
                f"status: m2 snapshot {published.get('digest')} - m2 {published.get('files')} files, "
                f"{published.get('bytes')} bytes, published {published.get('published_at')}"
            )
        memory = report["memory"]
        self._say(f"status: memory {memory.get('id')} {memory.get('status')}")
        for runtime in RUNTIMES:
            entry = state.get("runtimes", runtime)
            if not isinstance(entry, Mapping):
                report["runtimes"][runtime] = {"status": "not deployed"}
                self._say(f"status: runtime {RUNTIME_NAMES[runtime]} not deployed")
                continue
            runtime_id = str(entry["id"])
            answer, _ = self._call(
                "agentcore_control", "get_agent_runtime", {"agentRuntimeId": runtime_id}
            )
            endpoint: dict[str, Any] = {"status": "none"}
            if entry.get("endpoint_arn") is not None:
                answered, _ = self._call(
                    "agentcore_control",
                    "get_agent_runtime_endpoint",
                    {"agentRuntimeId": runtime_id, "endpointName": ENDPOINT_NAME},
                )
                endpoint = {
                    "name": ENDPOINT_NAME,
                    "status": answered.get("status"),
                    "live_version": answered.get("liveVersion"),
                    "target_version": answered.get("targetVersion"),
                    "failure_reason": answered.get("failureReason"),
                }
            group = log_group_for(runtime_id)
            streams = f"{group}-{ENDPOINT_NAME}/runtime-logs"
            report["runtimes"][runtime] = {
                "name": RUNTIME_NAMES[runtime],
                "id": runtime_id,
                "arn": entry.get("arn"),
                "status": answer.get("status"),
                "version": str(answer.get("agentRuntimeVersion", entry.get("version"))),
                "recorded_version": entry.get("version"),
                "previous_version": entry.get("previous_version"),
                "digest": entry.get("digest"),
                "failure_reason": answer.get("failureReason"),
                "endpoint": endpoint,
                "log_group": group,
                "log_group_streams": streams,
            }
            report["log_groups"].extend([group, streams])
            self._say(
                f"status: runtime {RUNTIME_NAMES[runtime]} {answer.get('status')} "
                f"v{report['runtimes'][runtime]['version']}; endpoint {ENDPOINT_NAME} "
                f"{endpoint.get('status')} live v{endpoint.get('live_version')} "
                f"(previous v{entry.get('previous_version')})"
            )
            self._say(f"status: log group {group} (streams under {streams})")
        self._say(f"status: dashboard {report['dashboard_url']}")
        self._say(f"status: insights query: {report['insights_query']}")
        return report

    def _memory_status(self) -> dict[str, Any]:
        memory_id = self.state.get("memory", "id")
        if memory_id is None:
            return {"id": None, "status": "not deployed"}
        answer, code = self._call(
            "agentcore_control", "get_memory", {"memoryId": str(memory_id)}, tolerate=_NOT_FOUND
        )
        if code:
            return {"id": memory_id, "status": "not found"}
        memory = answer.get("memory", {})
        return {
            "id": memory_id,
            "arn": self.state.get("memory", "arn"),
            "status": memory.get("status"),
            "failure_reason": memory.get("failureReason"),
        }


# --- the command line ------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m extensions.agentcore.deploy",
        description=(
            "Deploy the autonomous agent's five runtimes to Amazon Bedrock AgentCore from "
            "the [agentcore.deploy] table of the project configuration (the project file's "
            "defaults under the operator's autonomous_agent.toml), recording every resource in "
            "deployment.json. Exit 0 ok, 1 a deploy "
            "failure, 2 a configuration error. Credentials: the operator's session; only its "
            "Expiration is printed."
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help=(
            "the operator's autonomous_agent.toml, whose [agentcore.deploy] table is the deploy "
            "input (default: the file AA_CONFIG names, else autonomous_agent.toml in the working "
            "directory)"
        ),
    )
    parser.add_argument(
        "--state",
        type=Path,
        default=STATE_PATH,
        help=f"the deployment state, written by apply (default {STATE_PATH})",
    )
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    sub.add_parser(
        "plan",
        help="list what apply would create or skip and the required VPC endpoints that are missing",
    )
    sub.add_parser("apply", help="create everything the state lacks, in order; idempotent")
    update = sub.add_parser(
        "update", help="rebuild and push images, make a runtime version, re-point live"
    )
    update.add_argument(
        "--only",
        required=True,
        metavar="RUNTIME[,RUNTIME...]",
        help=f"one or more of {', '.join(RUNTIMES)}",
    )
    update.add_argument(
        "--images-only", action="store_true", help="build and push without touching any runtime"
    )
    publish = sub.add_parser(
        "publish-config",
        help="ship a configuration directory to /aa-config/<type> via the orchestrator",
    )
    publish.add_argument(
        "type", choices=RUNTIMES, help="the configuration directory's runtime type"
    )
    publish.add_argument("directory", type=Path, help="the local directory to publish")
    publish_snapshot = sub.add_parser(
        "publish-m2-snapshot",
        help=(
            "ship the operator's Maven snapshot (the AA_ARM_CACHE_BASELINE directory) to "
            "/mnt/aa/m2/snapshot-<digest> via the orchestrator, in 64 MiB chunks; current -> it"
        ),
    )
    publish_snapshot.add_argument(
        "directory",
        type=Path,
        help="the local snapshot: m2/repository (and npm/, go/ when present)",
    )
    sub.add_parser(
        "status",
        help="runtimes, versions, endpoints, memory, EFS ids, log groups, dashboard URL, a query",
    )
    rollback = sub.add_parser("rollback", help="re-point a runtime's live endpoint to a version")
    rollback.add_argument(
        "--only", required=True, metavar="RUNTIME", help=f"one of {', '.join(RUNTIMES)}"
    )
    rollback.add_argument(
        "--version", required=True, metavar="N", help="the runtime version to serve"
    )
    destroy = sub.add_parser(
        "destroy", help="delete everything in reverse order; refuses while runs/ holds entries"
    )
    destroy.add_argument(
        "--keep-efs", action="store_true", help="leave the file system and what hangs off it"
    )
    destroy.add_argument(
        "--delete-data", action="store_true", help="delete the file system even with runs/ entries"
    )
    return parser


def _dispatch(deployer: Deployer, args: argparse.Namespace) -> None:
    command = args.command
    if command == "plan":
        deployer.plan()
    elif command == "apply":
        deployer.apply()
    elif command == "update":
        deployer.update(str(args.only).split(","), images_only=bool(args.images_only))
    elif command == "publish-config":
        deployer.publish_config(args.type, args.directory)
    elif command == "publish-m2-snapshot":
        deployer.publish_m2_snapshot(args.directory)
    elif command == "status":
        deployer.status()
    elif command == "rollback":
        deployer.rollback(args.only, args.version)
    elif command == "destroy":
        deployer.destroy(keep_efs=bool(args.keep_efs), delete_data=bool(args.delete_data))
    else:  # pragma: no cover - argparse's `choices` refuses anything else
        raise DeployConfigurationError(f"unknown command {command!r}")


def main(
    argv: Sequence[str] | None = None,
    *,
    clients: Clients | None = None,
    builder: Builder = run_build_sh,
    pusher: Pusher = run_docker_push,
    login: Login = run_docker_login,
    sleep: Callable[[float], object] = time.sleep,
    out: Callable[[str], object] = print,
    env: Mapping[str, str] | None = None,
    inspector: Inspector | None = None,
    flags_inspector: Inspector | None = None,
) -> int:
    """Parse, read the config and the state, run one command. `clients` defaults to `boto3_clients`
    in the configured region under the profile `aws_profile.resolve_aws_profile(env)` picks -
    `AWS_PROFILE`, else `autonomous_agent.toml`'s `aws_profile`, else the default chain - printed as the
    first line; injected clients are used as given and nothing is resolved. `env` defaults to the process
    environment. Errors are one actionable line on stderr."""
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    # One operator file: `--config` names it for the deploy input and the profile alike.
    environ = dict(os.environ if env is None else env)
    if args.config is not None:
        environ[project_config.CONFIG_PATH_ENV] = str(args.config)
    try:
        config = DeployConfig.load(env=environ)
        state = DeploymentState.load(args.state)
        servers = mcp_servers.load(environ, BACKEND_AGENTCORE)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_CONFIGURATION
    try:
        if clients is None:
            choice = resolve_aws_profile(environ)
            out(choice.line())
            clients = boto3_clients(config.region, profile=choice.profile)
        deployer = Deployer(
            config,
            state,
            clients,
            builder=builder,
            pusher=pusher,
            login=login,
            sleep=sleep,
            out=out,
            session=getattr(clients, "session", None),
            state_path=args.state,
            # The real label reader rides with the real builder; an injected builder's
            # tags are not images docker knows.
            inspector=(
                inspector
                if inspector is not None
                else (run_docker_label if builder is run_build_sh else no_label)
            ),
            flags_inspector=(
                flags_inspector
                if flags_inspector is not None
                else (run_docker_flags_label if builder is run_build_sh else no_label)
            ),
            servers=servers,
            env=environ,
        )
        _dispatch(deployer, args)
        return EXIT_OK
    except DeployConfigurationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_CONFIGURATION
    except DeployError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_FAILED
    except ValueError as exc:  # a builder refusing the config or the state
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_CONFIGURATION
    except KeyboardInterrupt:
        print("interrupted; the state file records what was created so far", file=sys.stderr)
        return EXIT_INTERRUPTED


def access_main(
    *,
    env: Mapping[str, str] | None = None,
    dry_run: bool = False,
    out: Callable[[str], object] = print,
    clients: Clients | None = None,
    state_path: str | Path = STATE_PATH,
) -> int:
    """Bring the execution roles of the recorded deployment to the declared hosted MCP servers
    (`Deployer.access`), reading the config, the state and the clients as `main` does. Without a
    deploy input, or with a state that records no role, there is nothing to bring anywhere: one
    line says so and the answer is `EXIT_NOT_DEPLOYED`, before any client is built. Every other
    error is `main`'s line and code."""
    environ = dict(os.environ if env is None else env)
    try:
        config = DeployConfig.load(env=environ)
    except ValueError:
        out(
            f"access: no AgentCore deployment is configured ([{TABLE_NAME}] of the operator's "
            "file is not set) - no execution role to grant"
        )
        return EXIT_NOT_DEPLOYED
    try:
        state = DeploymentState.load(state_path)
        servers = mcp_servers.load(environ, BACKEND_AGENTCORE)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_CONFIGURATION
    if not any(state.get("roles", runtime) is not None for runtime in RUNTIMES):
        out(
            f"access: no AgentCore deployment is recorded in {state_path} - no execution role "
            "to grant"
        )
        return EXIT_NOT_DEPLOYED
    try:
        if clients is None:
            choice = resolve_aws_profile(environ)
            out(choice.line())
            clients = boto3_clients(config.region, profile=choice.profile)
        deployer = Deployer(
            config,
            state,
            clients,
            out=out,
            session=getattr(clients, "session", None),
            state_path=state_path,
            servers=servers,
        )
        deployer.access(dry_run)
        return EXIT_OK
    except DeployConfigurationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_CONFIGURATION
    except DeployError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_FAILED
    except ValueError as exc:  # a builder refusing the config or the state
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_CONFIGURATION
    except KeyboardInterrupt:
        print("interrupted; a role's policy is put whole or not at all", file=sys.stderr)
        return EXIT_INTERRUPTED


__all__ = [
    "BUILD_ONLY_ENV",
    "BUILD_SH",
    "COMMANDS",
    "ENDPOINT_NAME",
    "EXIT_CONFIGURATION",
    "EXIT_FAILED",
    "EXIT_NOT_DEPLOYED",
    "EXIT_OK",
    "EXTRA_DISTS_ENV",
    "ClientSet",
    "Clients",
    "DeployConfigurationError",
    "DeployError",
    "Deployer",
    "Plan",
    "PlanItem",
    "access_main",
    "boto3_clients",
    "build_parser",
    "container_uri",
    "main",
    "parse_build_plan",
    "parse_push_digest",
    "registry_host",
    "run_build_sh",
    "run_docker_login",
    "run_docker_push",
]


if __name__ == "__main__":
    sys.exit(main())
