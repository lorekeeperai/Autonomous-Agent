"""The operator's client for the orchestrator runtime - `python -m extensions.agentcore.client`.

Eight subcommands, one per orchestrator action (`constants.ACTIONS`): `run`, `abx` and `arm` (an arm
from a typed prompt) start a flow,
`status`/`report`/`cancel` read or end one, `list` names the invocations on the shared file system,
`publish-config` ships a configuration directory to the orchestrator's writer. A ninth, `logs`,
addresses CloudWatch rather than the orchestrator: it archives the orchestrator runtime's log for one
invocation. The data plane is
`InvokeAgentRuntime` on the `bedrock-agentcore` client - SigV4 by boto3 from the operator's session -
behind the `Invoker` protocol, so the whole command surface is tested with a fake and `boto3` is
imported only inside `boto3_invoker`.

**The first line printed by every command is the invocation_id.** It is the orchestrator session's
`runtimeSessionId`: the operator's `--invocation-id` when given, else `new_invocation_id()` -
`aa-<YYYYMMDDTHHMMSS>-<uuid4 hex>`, 51 characters, over the platform's floor of
`constants.SESSION_ID_MIN`. A script reads the id from the first line whatever the exit code; the
answer follows as JSON (`report` as text), and every error goes to stderr.

Exit codes: 0 ok (with `--wait`: the flow reached `completed`); 1 a refused answer, a transport
failure, or a flow that ended `failed`/`cancelled`; 2 a configuration error - no runtime ARN anywhere,
an overrides document `overrides.parse_overrides` refuses, an unreadable file, a malformed id - found
before anything is sent.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import os
import re
import sys
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from autonomous_agent.config import config_path, load_config_file
from autonomous_agent.corpus_registry import registry as corpus_registry
from autonomous_agent.harness import arm_repeat, harness_config
from autonomous_agent.harness.adhoc_arm import AUTO as START_REPO_AUTO
from autonomous_agent.harness.adhoc_arm import (
    add_arm_options,
    arm_value,
    read_prompt,
    source_from_the_store,
)
from autonomous_agent.harness.adhoc_arm import store_corpus as adhoc_store_corpus
from autonomous_agent.harness.arm_cache import baseline_dir, describe_baseline
from autonomous_agent.harness.corpus import REGISTRY, Corpus, get_corpus
from extensions.agentcore.aws_profile import resolve_aws_profile
from extensions.agentcore.constants import (
    ACTION_ABX,
    ACTION_ARM,
    ACTION_CANCEL,
    ACTION_LIST,
    ACTION_PUBLISH_CONFIG,
    ACTION_REPORT,
    ACTION_RUN,
    ACTION_STATUS,
    CORPUS_REGISTRATION_KEY,
    REGION_ENV,
    RUNTIMES,
    SESSION_ID_MAX,
    SESSION_ID_MIN,
    STATE_COMPLETED,
    TERMINAL_STATES,
    runtime_arn_env,
)
from extensions.agentcore.constants import tunable as constants_tunable
from extensions.agentcore.observability import log_group_for

#: Where `deploy apply` records the deployment; the orchestrator's ARN is `runtimes.orchestrator.arn`.
DEFAULT_STATE_PATH = Path(__file__).resolve().parent / "deployment.json"
#: `--wait` asks for `status` this often (seconds) unless `--poll` says otherwise.
DEFAULT_POLL_S: int = constants_tunable("client_poll_s")
#: The one endpoint `deploy apply` creates per runtime.
DEFAULT_QUALIFIER: str = constants_tunable("endpoint_name")
#: `InvokeAgentRuntime.runtimeSessionId`'s charset, as the operator may type one.
INVOCATION_ID_CHARSET = "A-Za-z0-9_-"
_INVOCATION_ID = re.compile(f"^[{INVOCATION_ID_CHARSET}]+$")
#: The runtime whose ARN the client needs.
ORCHESTRATOR = "orchestrator"
#: An ARN's region is its fourth field: `arn:aws:bedrock-agentcore:<region>:<account>:runtime/<id>`.
_ARN_REGION_FIELD = 3
#: `logs`: the profile CloudWatch is read under, over `AWS_PROFILE`.
LOGS_PROFILE_ENV = "AA_AGENTCORE_PROFILE"
#: `logs` without `--since`/`--until` pads the invocation's `started_at`/`finished_at` by this much.
LOGS_WINDOW_PAD_S: int = constants_tunable("logs_window_pad_s")
#: The stream AgentCore's ADOT bridge writes the OTel records to, in the runtime's log group; the
#: harness lines are in `YYYY/MM/DD/[runtime-logs]<uuid>` streams of the same group.
OTEL_STREAM = "otel-rt-logs"
RUNTIME_LOGS_STREAM_MARK = "[runtime-logs]"

EXIT_OK = 0
EXIT_REFUSED = 1
EXIT_CONFIGURATION = 2
#: Ctrl-C during `--wait`: the flow keeps running; the printed id is what `status` takes next.
EXIT_INTERRUPTED = 130

#: The dash-spelled subcommand of the underscore-spelled action.
SUBCOMMAND_FOR_ACTION: dict[str, str] = {
    ACTION_RUN: "run",
    ACTION_ABX: "abx",
    ACTION_ARM: "arm",
    ACTION_STATUS: "status",
    ACTION_REPORT: "report",
    ACTION_CANCEL: "cancel",
    ACTION_LIST: "list",
    ACTION_PUBLISH_CONFIG: "publish-config",
}
ACTION_FOR_SUBCOMMAND: dict[str, str] = {v: k for k, v in SUBCOMMAND_FOR_ACTION.items()}
#: The two subcommands that start a flow, the ones the operator's overlay is sent with.
FLOW_SUBCOMMANDS: tuple[str, ...] = ("run", "abx", "arm")
#: The corpus a launch runs on when it names none: the configured one, `""` when there is none.
DEFAULT_CORPUS: str = harness_config.default("corpus")


class ClientConfigurationError(ValueError):
    """Something the operator fixes before a request can be sent: exit 2."""


class InvocationFailed(RuntimeError):
    """The transport failed or the orchestrator refused: exit 1."""


class Invoker(Protocol):
    """One request to the orchestrator session `session_id`; the decoded JSON answer."""

    def __call__(self, payload: Mapping[str, Any], *, session_id: str) -> Mapping[str, Any]: ...


# --- the invocation id --------------------------------------------------------------------------


def validate_invocation_id(invocation_id: str) -> str:
    """The id as given when it satisfies `runtimeSessionId`'s length and charset, else `ValueError`."""
    if not SESSION_ID_MIN <= len(invocation_id) <= SESSION_ID_MAX:
        raise ValueError(
            f"invocation id {invocation_id!r} is {len(invocation_id)} characters; the runtime "
            f"session id must be {SESSION_ID_MIN}-{SESSION_ID_MAX}"
        )
    if not _INVOCATION_ID.match(invocation_id):
        raise ValueError(f"invocation id {invocation_id!r} must use only [{INVOCATION_ID_CHARSET}]")
    return invocation_id


def new_invocation_id(now: datetime | None = None, token: str | None = None) -> str:
    """`aa-<YYYYMMDDTHHMMSS>-<uuid4 hex>`: the orchestrator session id and the `invocations/` entry.

    `now` defaults to the UTC clock and `token` to a fresh `uuid4().hex`; both are parameters so a test
    can pin the value. The result is checked by `validate_invocation_id`, so a caller-supplied token
    that leaves the id short or outside the charset is refused rather than sent.
    """
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%S")
    return validate_invocation_id(f"aa-{stamp}-{token or uuid.uuid4().hex}")


# --- the transport ------------------------------------------------------------------------------


#: Seconds the client waits for the orchestrator's answer: the longest synchronous invocation and a
#: margin for the transport.
INVOKE_READ_TIMEOUT_S: int = int(constants_tunable("sync_cap_s")) + 60


def boto3_invoker(
    runtime_arn: str,
    region: str | None,
    qualifier: str = DEFAULT_QUALIFIER,
    profile: str | None = None,
) -> Invoker:
    """An `Invoker` over `boto3.Session(profile_name=profile).client("bedrock-agentcore")
    .invoke_agent_runtime` (SigV4 by boto3); `profile` `None` is the default credential chain
    (`aws_profile.resolve_aws_profile` decides).

    `boto3` is imported here and nowhere else in the module, so every other path - and the suite -
    runs without it. The client's read timeout is `INVOKE_READ_TIMEOUT_S`. The answer is a streaming body; it is read whole and decoded as JSON.
    """
    import boto3
    from botocore.config import Config

    # The orchestrator may take as long as a synchronous request is allowed to: a shorter wait
    # ends while the request is still being answered, and the request is then sent again.
    client = boto3.Session(profile_name=profile, region_name=region).client(
        "bedrock-agentcore", config=Config(read_timeout=INVOKE_READ_TIMEOUT_S)
    )

    def invoke(payload: Mapping[str, Any], *, session_id: str) -> Mapping[str, Any]:
        response = client.invoke_agent_runtime(
            agentRuntimeArn=runtime_arn,
            runtimeSessionId=session_id,
            qualifier=qualifier,
            contentType="application/json",
            accept="application/json",
            payload=json.dumps(payload).encode("utf-8"),
        )
        body = response["response"].read()
        text = body.decode("utf-8") if isinstance(body, bytes) else str(body)
        decoded = json.loads(text) if text.strip() else {}
        if not isinstance(decoded, Mapping):
            raise InvocationFailed(
                f"the orchestrator answered a {type(decoded).__name__}, not an object"
            )
        return decoded

    return invoke


# --- configuration ------------------------------------------------------------------------------


#: The machine-only key of the operator file that names the orchestrator runtime.
RUNTIME_ARN_TOML_KEY = "orchestrator_runtime_arn"


def resolve_runtime_arn(flag: str | None, state_path: Path, env: Mapping[str, str]) -> str:
    """`--runtime-arn`, else `deployment.json`'s orchestrator entry, else the environment, else the
    operator file's `orchestrator_runtime_arn`; or exit 2. The last is what a checkout that did
    not run `deploy apply` has."""
    if flag:
        return flag
    recorded = _recorded_orchestrator_arn(state_path)
    if recorded:
        return recorded
    from_env = env.get(runtime_arn_env(ORCHESTRATOR), "").strip()
    if from_env:
        return from_env
    from_file = load_config_file(env).get(RUNTIME_ARN_TOML_KEY)
    if from_file is not None and not isinstance(from_file, str):
        raise ClientConfigurationError(
            f"{RUNTIME_ARN_TOML_KEY} in {config_path(env)} must be a string, got "
            f"{type(from_file).__name__}"
        )
    if from_file and from_file.strip():
        return from_file.strip()
    raise ClientConfigurationError(
        "no orchestrator runtime ARN: pass --runtime-arn, or record the deployment in "
        f"{state_path} (runtimes.orchestrator.arn, written by deploy apply), or set "
        f"{runtime_arn_env(ORCHESTRATOR)}, or set {RUNTIME_ARN_TOML_KEY} in {config_path(env)}"
    )


def _recorded_orchestrator_arn(state_path: Path) -> str | None:
    if not state_path.is_file():
        return None
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ClientConfigurationError(
            f"cannot read the deployment state {state_path}: {exc}"
        ) from exc
    runtimes = state.get("runtimes") if isinstance(state, Mapping) else None
    entry = runtimes.get(ORCHESTRATOR) if isinstance(runtimes, Mapping) else None
    arn = entry.get("arn") if isinstance(entry, Mapping) else None
    return arn.strip() if isinstance(arn, str) and arn.strip() else None


def resolve_region(flag: str | None, runtime_arn: str, env: Mapping[str, str]) -> str | None:
    """`--region`, else `AA_AGENTCORE_REGION`, else the region field of the runtime ARN."""
    if flag:
        return flag
    from_env = env.get(REGION_ENV, "").strip()
    if from_env:
        return from_env
    fields = runtime_arn.split(":")
    if len(fields) > _ARN_REGION_FIELD and fields[_ARN_REGION_FIELD]:
        return fields[_ARN_REGION_FIELD]
    return None


def validate_overrides(document: Mapping[str, Any]) -> None:
    """Refuse an overrides document the server would refuse, before anything is sent.

    `overrides.parse_overrides` is bound here at call time, not imported at module level, so the
    client imports (and every other command runs) without it; a document it rejects is a `ValueError`
    naming the key, which `main` reports as exit 2. A test replaces this function to stand in for the
    validator.
    """
    overrides = importlib.import_module("extensions.agentcore.overrides")
    overrides.parse_overrides(document)


def read_overrides(path: Path) -> dict[str, Any]:
    """The overrides document at `path`, read as JSON and validated; a refusal is exit 2."""
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ClientConfigurationError(f"cannot read the overrides file {path}: {exc}") from exc
    except ValueError as exc:
        raise ClientConfigurationError(f"the overrides file {path} is not JSON: {exc}") from exc
    if not isinstance(document, dict):
        raise ClientConfigurationError(
            f"the overrides file {path} must hold a JSON object, not {type(document).__name__}"
        )
    try:
        validate_overrides(document)
    except ValueError as exc:
        raise ClientConfigurationError(f"overrides refused ({path}): {exc}") from exc
    return document


def read_requirements(value: str) -> str:
    """`--requirements TEXT|@file`: the text itself, or the file's content; empty is refused."""
    if value.startswith("@"):
        path = Path(value[1:])
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ClientConfigurationError(
                f"cannot read the requirements file {path}: {exc}"
            ) from exc
    else:
        text = value
    if not text.strip():
        raise ClientConfigurationError("--requirements must not be empty")
    return text


def read_config_directory(directory: Path) -> dict[str, str]:
    """Every regular file under `directory`, keyed by its POSIX relative path, as UTF-8 text.

    Configuration directories are text (`settings.json`, `models.json`, steering files), so the
    payload carries text and a file that is not UTF-8 is refused by name rather than mangled.
    """
    if not directory.is_dir():
        raise ClientConfigurationError(f"--dir {directory} is not a directory")
    files: dict[str, str] = {}
    for path in sorted(p for p in directory.rglob("*") if p.is_file()):
        try:
            files[path.relative_to(directory).as_posix()] = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ClientConfigurationError(
                f"{path} is not UTF-8 text; a configuration directory carries text files only"
            ) from exc
        except OSError as exc:
            raise ClientConfigurationError(f"cannot read {path}: {exc}") from exc
    if not files:
        raise ClientConfigurationError(f"--dir {directory} holds no files")
    return files


def parse_task_ids(value: str) -> list[str]:
    """`t1,t2` → `["t1", "t2"]`; the ids are the server's to validate against the registry."""
    tasks = [part.strip() for part in value.split(",") if part.strip()]
    if not tasks:
        raise argparse.ArgumentTypeError("--tasks must name at least one task id")
    return tasks


# --- the parser ---------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m extensions.agentcore.client",
        description=(
            "Drive the orchestrator runtime on Amazon Bedrock AgentCore. The first line printed is "
            "always the invocation_id; the answer follows as JSON (report: as text). Exit 0 ok, 1 a "
            "refused answer or a flow that did not complete, 2 a configuration error."
        ),
    )
    # The connection options live on every subcommand (a parent parser), not on the root: argparse
    # lets a subcommand's defaults overwrite what the root parsed, so defining them in both places
    # would silently drop `client --runtime-arn X run ...`. Spelled after the subcommand, as the
    # product CLI and the harness spell theirs.
    connection = argparse.ArgumentParser(add_help=False)
    connection.add_argument(
        "--runtime-arn",
        default=None,
        help="the orchestrator runtime's ARN; default: deployment.json, then "
        f"{runtime_arn_env(ORCHESTRATOR)}",
    )
    connection.add_argument(
        "--region", default=None, help=f"AWS region; default: {REGION_ENV}, then the ARN's region"
    )
    connection.add_argument(
        "--state",
        type=Path,
        default=DEFAULT_STATE_PATH,
        help=f"the deployment state written by deploy apply (default {DEFAULT_STATE_PATH})",
    )
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def command(name: str, help_text: str) -> argparse.ArgumentParser:
        return sub.add_parser(name, help=help_text, parents=[connection])

    def with_id(p: argparse.ArgumentParser, *, required: bool) -> None:
        p.add_argument(
            "--invocation-id",
            default=None,
            required=required,
            help="the orchestrator session to address"
            + ("" if required else "; default: a fresh one, printed first"),
        )

    def with_flow_options(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--overrides",
            type=Path,
            default=None,
            metavar="file.json",
            help=(
                "an overrides document (settings, models, env, harness, memory, project), "
                "validated here"
            ),
        )
        p.add_argument(
            "--no-operator-file",
            action="store_true",
            help=(
                "do not send the operator's autonomous_agent.toml (its agentcore view, host-only "
                "keys left out) as overrides.project"
            ),
        )
        with_id(p, required=False)
        p.add_argument(
            "--wait",
            action="store_true",
            help="poll status until a terminal state; exit 0 on completed",
        )
        p.add_argument(
            "--poll",
            type=float,
            default=DEFAULT_POLL_S,
            metavar="SECONDS",
            help=f"the --wait interval (default {DEFAULT_POLL_S})",
        )

    run = command("run", "start the pipeline on a requirements prompt")
    run.add_argument("--requirements", required=True, metavar="TEXT|@file")
    with_flow_options(run)

    abx = command("abx", "run registered tasks through arms A, B and X in the orchestrator")
    abx.add_argument("--arm", default="A+B+X", metavar="A|B|X|A+B+X", help="default A+B+X")
    abx.add_argument("--tasks", required=True, type=parse_task_ids, metavar="ID[,ID...]")
    abx.add_argument(
        "--corpus",
        default=DEFAULT_CORPUS,
        metavar="NAME",
        help=f"the registered corpus the tasks are written against (default {DEFAULT_CORPUS or 'none'})",
    )
    with_flow_options(abx)

    # An arm run from a typed prompt - `local_arm_run.py`'s twin.
    arm = command("arm", "run arm A, B or X from a typed prompt")
    add_arm_options(arm)
    arm.add_argument("--prompt", required=True, metavar="TEXT|@file")
    arm.add_argument(
        "--hyperspace",
        action="append",
        default=[],
        metavar="ID",
        help=(
            "run on the repositories of this hyperspace of the store; the corpus is registered "
            "on first use and published to the shared file system"
        ),
    )
    arm.add_argument(
        "--space",
        action="append",
        default=[],
        metavar="SPACE_ID",
        help="run on the one repository of this space of the store; registered on first use",
    )
    arm.add_argument(
        "--corpus",
        default=None,
        metavar="NAME",
        help=(
            "a built-in corpus or a registration made with add-corpus "
            f"(default {DEFAULT_CORPUS or 'none'})"
        ),
    )
    arm.add_argument(
        "--url-base",
        default="",
        metavar="URL",
        help="with --hyperspace or --space: where the repositories ingested from a local path are",
    )
    arm.add_argument(
        "--no-publish",
        action="store_true",
        help="with --hyperspace or --space: send no clones; the runtimes fetch the repositories",
    )
    arm.add_argument(
        "--start-repo",
        default=None,
        metavar="REPO|auto",
        help=(
            "the repository the arm starts in. Default for a many-repository corpus: auto - "
            "the store chooses from the prompt, inside the orchestrator; name one to override"
        ),
    )
    arm.add_argument("--no-gate", action="store_true", help="skip the build-and-test gate")
    arm.add_argument(
        "--repeat",
        type=arm_repeat.repeat_count,
        default=1,
        metavar="N",
        help=arm_repeat.REPEAT_HELP + "; over 1 it needs --wait and takes no --invocation-id",
    )
    with_flow_options(arm)

    for name, help_text in (
        ("status", "print an invocation's state.json as JSON"),
        ("report", "print an invocation's rendered report as text"),
        ("cancel", "cancel a live invocation"),
    ):
        with_id(command(name, help_text), required=True)

    with_id(command("list", "list the invocations on the shared file system"), required=False)

    publish = command("publish-config", "ship a configuration directory to /aa-config/<type>")
    publish.add_argument("--type", required=True, choices=RUNTIMES, help="the runtime type")
    publish.add_argument("--dir", required=True, type=Path, help="the directory to publish")
    with_id(publish, required=False)

    logs = command(
        "logs",
        "archive the orchestrator runtime's CloudWatch log for one invocation (FilterLogEvents)",
    )
    with_id(logs, required=True)
    logs.add_argument(
        "--out", required=True, type=Path, help="the file the log lines are written to"
    )
    logs.add_argument(
        "--since",
        default=None,
        metavar="ISO|epoch",
        help=f"window start; default: the invocation's started_at - {LOGS_WINDOW_PAD_S} s",
    )
    logs.add_argument(
        "--until",
        default=None,
        metavar="ISO|epoch",
        help=f"window end; default: finished_at (or now when live) + {LOGS_WINDOW_PAD_S} s",
    )
    # The `-live` group holds every invocation's events, so filtering by the invocation id is
    # the default; `--all-events` keeps the whole window, `--grep-invocation` is accepted as a
    # no-op alias.
    scope = logs.add_mutually_exclusive_group()
    scope.add_argument(
        "--all-events",
        action="store_true",
        help="keep every event of the window, every invocation's (default: only the invocation's "
        'own events, filterPattern = "<invocation id>"; --otel is filtered the same way; --out '
        "also keeps the lines of the invocation's log stream(s) that carry no id, or of the "
        "window when no stream is found, less the lines naming another invocation)",
    )
    scope.add_argument(
        "--grep-invocation",
        action="store_true",
        help="filterPattern = the invocation id; the default now, accepted for older commands",
    )
    logs.add_argument(
        "--otel",
        type=Path,
        default=None,
        metavar="file.jsonl",
        help=f"also write the {OTEL_STREAM} stream's records (one JSON line each) to this file",
    )
    logs.add_argument(
        "--endpoint",
        default=DEFAULT_QUALIFIER,
        help=f"the endpoint whose log group is read: <group>-<endpoint> (default {DEFAULT_QUALIFIER})",
    )
    return parser


# --- the commands -------------------------------------------------------------------------------


def expected_m2_digest(env: Mapping[str, str]) -> str | None:
    """The digest of the operator's local Maven snapshot - `describe_baseline` over the directory
    `AA_ARM_CACHE_BASELINE` names - or `None` when the variable is unset or empty. The `abx` payload of a Maven corpus carries it as
    `expected_m2_digest`, so the orchestrator's `maven_snapshot` preflight refuses a snapshot on EFS
    that is not this one before any arm is paid for. A variable naming something that is not a
    directory is the operator's to fix (`ClientConfigurationError`, exit 2), as the harness refuses it
    locally."""
    try:
        baseline = baseline_dir(env)
    except ValueError as exc:
        raise ClientConfigurationError(str(exc)) from exc
    if baseline is None:
        return None
    record = describe_baseline(baseline)
    assert record is not None  # baseline_dir returned an existing directory
    return record.digest


def corpus_named(name: str) -> Corpus:
    """The registered corpus `--corpus` names (`autonomous_agent.harness.corpus.get_corpus`), or exit 2 naming it and
    the registered names."""
    try:
        return get_corpus(name)
    except KeyError:
        known = ", ".join(sorted(REGISTRY))
        # The operator's own registrations are named beside the built-ins.
        own = ", ".join(corpus_registry.registered_names()) or "none"
        raise ClientConfigurationError(
            f"--corpus {name!r} is not a registered corpus; registered: {known}; "
            f"registered on this machine: {own} (autonomous-agent add-corpus --hyperspace <id> | "
            "--space <space id>)"
        ) from None
    except ValueError as exc:
        raise ClientConfigurationError(f"--corpus {name!r}: {exc}") from None


def store_corpus(
    args: argparse.Namespace, env: Mapping[str, str], seams: Any = None
) -> tuple[str, bool] | None:
    """`(corpus name, whether it is a built-in corpus)` of an `arm` launch on `--hyperspace` or
    `--space` - `autonomous_agent.harness.adhoc_arm.store_corpus`, registering on this machine on first use;
    `None` when the launch names neither. The lines of the registration go to stderr: stdout's
    first line stays the invocation id."""
    try:
        return adhoc_store_corpus(
            args.corpus,
            args.hyperspace,
            args.space,
            url_base=args.url_base,
            env=env,
            seams=seams,
            out=sys.stderr,
        )
    except ValueError as refusal:
        raise ClientConfigurationError(str(refusal)) from None


def publish_for_launch(
    name: str,
    env: Mapping[str, str],
    invoker: Invoker,
    publisher: Callable[[Mapping[str, Any]], object] | None = None,
) -> bool:
    """Ship the clones of the registered corpus `name` to the shared file system before a launch,
    unless this machine already published it at the registration it holds now. Nothing records
    whether the runtimes could fetch the repositories themselves, so the clones are sent once per
    registration. Returns whether it published."""
    document = corpus_registry.load(name, env)
    digest = corpus_registry.digest(document)
    if corpus_registry.published_digest(name, env) == digest:
        print(f"publish {name}: already published at digest {digest[:8]}", file=sys.stderr)
        return False
    if publisher is not None:
        publisher(document)
    else:
        from extensions.agentcore import corpus_publish

        session_id = new_invocation_id()

        def send(payload: Mapping[str, Any]) -> Mapping[str, Any]:
            return invoker(payload, session_id=session_id)

        try:
            corpus_publish.publish(document, env, out=sys.stderr, invoke=send)
        except corpus_publish.PublishRefusal as refusal:
            raise InvocationFailed(f"publish refused: {refusal}") from None
    corpus_registry.mark_published(document, env)
    return True


def attach_registration(payload: dict[str, Any], corpus: Corpus) -> None:
    """`corpus_registration` for a corpus the operator registered from the store: the
    document itself, so the orchestrator resolves the corpus with no change to an image's files.
    A built-in corpus sends none. The document holds URLs without userinfo, names, branches and
    commit ids - no credential and no path of this machine."""
    if not corpus.dir_name:
        return
    try:
        payload[CORPUS_REGISTRATION_KEY] = corpus_registry.load(corpus.name)
    except (KeyError, ValueError) as exc:
        raise ClientConfigurationError(f"--corpus {corpus.name!r}: {exc}") from None


#: The launch's variables a hosted flow is sent in `overrides.env` when the
#: overrides file does not name them - the model retry budgets, per role or for all
#: (`config.RETRY_ATTEMPTS_ENV`, `config.SERVICE_RETRY_ATTEMPTS_ENV`), so the hosted side retries
#: on the launch's budget and not on the image's.
#: Nothing else of the operator's environment is forwarded: every other value is the image's, the
#: type configuration's or the overrides file's.
FORWARDED_ENV_PREFIXES: tuple[str, ...] = (
    "AA_MODEL_RETRY_ATTEMPTS",
    "AA_MODEL_SERVICE_RETRY_ATTEMPTS",
)


def forward_launch_env(overrides: dict[str, Any], env: Mapping[str, str]) -> list[str]:
    """Set the `FORWARDED_ENV_PREFIXES` variables of `env` in `overrides["env"]` where the document
    does not name them; the names set, sorted. The document's own value always wins."""
    section = overrides.get("env")
    named = dict(section) if isinstance(section, Mapping) else {}
    added: list[str] = []
    for key in sorted(env):
        value = str(env[key]).strip()
        if value and key.startswith(FORWARDED_ENV_PREFIXES) and key not in named:
            named[key] = value
            added.append(key)
    if added:
        overrides["env"] = named
    return added


#: The overrides section the operator's overlay travels in, and the environment it is resolved for
#: (`overrides.SECTION_PROJECT`, `overrides.PROJECT_ENVIRONMENT` - spelled here because this
#: module binds `overrides` only at call time).
PROJECT_SECTION = "project"
PROJECT_ENVIRONMENT = "agentcore"
#: `project_config.CONFIG_PATH_ENV`: the variable that names the operator's file.
OPERATOR_FILE_ENV = "AA_CONFIG"


def operator_overlay(env: Mapping[str, str]) -> dict[str, Any]:
    """What of the operator's file a hosted flow is sent: its own keys resolved
    for `agentcore`, host-only keys, the deploy input and unread keys left out
    (`project_config.forwardable`); `{}` when there is no file or nothing to send. An unreadable file
    is the operator's to fix: exit 2."""
    from autonomous_agent import project_config

    try:
        return project_config.forwardable(project_config.load_operator(env), PROJECT_ENVIRONMENT)
    except ValueError as exc:
        raise ClientConfigurationError(f"the operator file cannot be sent: {exc}") from exc


def forward_operator_file(overrides: dict[str, Any], operator: Mapping[str, Any] | None) -> bool:
    """Put `operator` in `overrides["project"]` unless the document names the section itself or
    there is nothing to send; whether it was put."""
    if not operator or PROJECT_SECTION in overrides:
        return False
    overrides[PROJECT_SECTION] = dict(operator)
    return True


def build_payload(
    args: argparse.Namespace,
    env: Mapping[str, str] | None = None,
    *,
    forwarded: list[str] | None = None,
    operator: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The request for `args.command`, every file read and validated; `ClientConfigurationError` on
    anything the operator must fix. `env` (default: the process environment) is read for
    `AA_ARM_CACHE_BASELINE` on `abx`.

    An `abx` payload carries `corpus` - the `--corpus` name, `train-ticket` by default - and the same
    name as `overrides.harness.corpus`, over whatever the overrides file says: the flag is the one
    source, so the orchestrator's harness namespace and this client agree on the toolchain. The Maven
    snapshot digest is attached only for a Maven corpus; a Node corpus reads no Maven snapshot, so
    `AA_ARM_CACHE_BASELINE` is not even looked at.

    A `run` and an `abx` payload carry the launch's model retry budgets in
    `overrides.env` (`forward_launch_env`); `forwarded`, when given, receives the names set.

    `operator`, when given and not empty, is the operator's overlay
    (`operator_overlay`) and rides as `overrides.project` unless the overrides file names that
    section; this function never reads the operator's file itself - `main` does.
    """
    action = ACTION_FOR_SUBCOMMAND[args.command]
    environment = os.environ if env is None else env
    if action == ACTION_RUN:
        overrides = read_overrides(args.overrides) if args.overrides else {}
        names = forward_launch_env(overrides, environment)
        if forwarded is not None:
            forwarded.extend(names)
        forward_operator_file(overrides, operator)
        return {
            "action": action,
            "requirements": read_requirements(args.requirements),
            "overrides": overrides,
        }
    if action == ACTION_ABX:
        corpus = corpus_named(args.corpus)
        overrides = read_overrides(args.overrides) if args.overrides else {}
        names = forward_launch_env(overrides, environment)
        if forwarded is not None:
            forwarded.extend(names)
        forward_operator_file(overrides, operator)
        overrides.setdefault("harness", {})["corpus"] = corpus.name
        payload: dict[str, Any] = {
            "action": action,
            "arm": args.arm,
            "tasks": list(args.tasks),
            "corpus": corpus.name,
            "overrides": overrides,
        }
        attach_registration(payload, corpus)
        if corpus.toolchain == "maven":
            digest = expected_m2_digest(environment)
            if digest is not None:
                payload["expected_m2_digest"] = digest
        return payload
    if action == ACTION_ARM:
        # The `abx` payload's shape with a prompt where the task ids are.
        corpus = corpus_named(args.corpus or DEFAULT_CORPUS)
        try:
            prompt = read_prompt(args.prompt)
        except ValueError as exc:
            raise ClientConfigurationError(str(exc)) from exc
        overrides = read_overrides(args.overrides) if args.overrides else {}
        names = forward_launch_env(overrides, environment)
        if forwarded is not None:
            forwarded.extend(names)
        forward_operator_file(overrides, operator)
        overrides.setdefault("harness", {})["corpus"] = corpus.name
        payload = {
            "action": action,
            "arm": args.arm,
            "prompt": prompt,
            "corpus": corpus.name,
            "overrides": overrides,
        }
        if args.start_repo:
            payload["start_repo"] = args.start_repo
        if args.no_gate:
            payload["no_gate"] = True
        attach_registration(payload, corpus)
        if corpus.toolchain == "maven":
            digest = expected_m2_digest(environment)
            if digest is not None:
                payload["expected_m2_digest"] = digest
        return payload
    if action == ACTION_PUBLISH_CONFIG:
        return {"action": action, "type": args.type, "files": read_config_directory(args.dir)}
    return {"action": action}


def is_refused(action: str, answer: Mapping[str, Any]) -> bool:
    """A refusal carries `error`; a start that did not answer `accepted` is one too."""
    if answer.get("error"):
        return True
    return action in (ACTION_RUN, ACTION_ABX, ACTION_ARM) and answer.get("status") != "accepted"


def report_text(answer: Mapping[str, Any]) -> str:
    """`report` prints the rendered document; the JSON answer when no text field is present."""
    for key in ("report", "text"):
        value = answer.get(key)
        if isinstance(value, str):
            return value
    return _dumps(answer)


def _dumps(answer: Mapping[str, Any]) -> str:
    return json.dumps(answer, indent=2, sort_keys=True, ensure_ascii=False, default=str)


def elapsed_text(seconds: float) -> str:
    """`42 s` under a minute, `mm:ss` under an hour, `h:mm:ss` from there."""
    whole = max(0, int(seconds))
    if whole < 60:
        return f"{whole} s"
    hours, rest = divmod(whole, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


def _wait(
    invoker: Invoker,
    invocation_id: str,
    poll_s: float,
    out: Callable[[str], object],
    sleep: Callable[[float], object],
    clock: Callable[[], float] = time.time,
    terminal: dict[str, Any] | None = None,
) -> int:
    """Poll `status` every `poll_s` until a `TERMINAL_STATES` state: 0 on completed, 1 otherwise.
    `terminal`, when given, receives the terminal answer.

    Each line is `<UTC time> +<time since the wait began> <state> (<stage>)`, followed while the
    flow runs by the answer's `progress` (what each arm X trial is doing). The terminal answer's
    `closing` lines (summary, arm X's documents) are printed last."""
    began = clock()
    while True:
        sleep(poll_s)
        answer = _send(invoker, {"action": ACTION_STATUS}, invocation_id)
        state = str(answer.get("state", "unknown"))
        stage = answer.get("stage")
        now = clock()
        stamp = datetime.fromtimestamp(now, UTC).strftime("%H:%M:%S")
        line = f"{stamp} +{elapsed_text(now - began)} {state}"
        line += f" ({stage})" if stage else ""
        if state not in TERMINAL_STATES:
            progress = [str(p) for p in answer.get("progress") or ()]
            line += f" — {'; '.join(progress)}" if progress else ""
        out(line)
        if is_refused(ACTION_STATUS, answer):
            raise InvocationFailed(f"status refused: {answer.get('error')}")
        if state in TERMINAL_STATES:
            if terminal is not None:
                terminal.update(answer)
            if state != STATE_COMPLETED:
                reason = answer.get("halt_reason")
                out(f"halt_reason: {reason}" if reason else f"ended {state}")
            for closing in answer.get("closing") or ():
                out(str(closing))
            return EXIT_OK if state == STATE_COMPLETED else EXIT_REFUSED


def _send(invoker: Invoker, payload: Mapping[str, Any], invocation_id: str) -> Mapping[str, Any]:
    try:
        return invoker(payload, session_id=invocation_id)
    except InvocationFailed:
        raise
    except Exception as exc:  # botocore's errors share no base this module may import
        raise InvocationFailed(
            f"{payload.get('action')} failed: {type(exc).__name__}: {exc}"
        ) from exc


# --- logs ---------------------------------------------------------------------------------------


def parse_when(value: str) -> float:
    """`--since`/`--until`: an epoch (seconds, `1762340400` or `1762340400.5`) or an ISO 8601 stamp
    (`2026-11-05T10:00:00Z`; a naive stamp is UTC); seconds since the epoch, else `ValueError`."""
    text = value.strip()
    try:
        return float(text)
    except ValueError:
        pass
    try:
        parsed = datetime.fromisoformat(text)  # Python 3.11+ accepts a trailing Z
    except ValueError as exc:
        raise ValueError(
            f"{value!r} is neither an epoch nor an ISO 8601 timestamp (2026-11-05T10:00:00Z)"
        ) from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.timestamp()


def runtime_id_of(runtime_arn: str) -> str:
    """The `agentRuntimeId` of `arn:…:runtime/<id>` - what `log_group_for` takes."""
    _, _, tail = runtime_arn.rpartition("/")
    if not tail.strip():
        raise ClientConfigurationError(f"the runtime ARN {runtime_arn!r} names no runtime id")
    return tail.strip()


def logs_group(runtime_arn: str, endpoint: str = DEFAULT_QUALIFIER) -> str:
    """The orchestrator runtime's log group: `log_group_for(<id>)-<endpoint>` - the `live` endpoint
    `deploy apply` creates; the `-DEFAULT` group of the default endpoint holds none of this
    pipeline's runs."""
    return f"{log_group_for(runtime_id_of(runtime_arn))}-{endpoint}"


def boto3_logs_client(env: Mapping[str, str], region: str | None) -> Any:
    """`boto3.Session(profile_name=<AA_AGENTCORE_PROFILE else AWS_PROFILE>, region_name=region)
    .client("logs")`; `boto3` is imported here only."""
    import boto3

    profile = (env.get(LOGS_PROFILE_ENV) or "").strip() or None
    if profile is None:
        profile = resolve_aws_profile(env).profile
    return boto3.Session(profile_name=profile, region_name=region).client("logs")


def logs_window(
    args: argparse.Namespace,
    invoker: Invoker | None,
    invocation_id: str,
    now: Callable[[], float],
) -> tuple[float, float]:
    """`(since, until)` in epoch seconds: the flags when both are given, else the invocation's state
    document (`started_at`, `finished_at` or now) padded by `LOGS_WINDOW_PAD_S` on each side."""
    since = parse_when(args.since) if args.since else None
    until = parse_when(args.until) if args.until else None
    if since is None or until is None:
        if invoker is None:
            raise ClientConfigurationError("logs: --since and --until need the status transport")
        document = _send(invoker, {"action": ACTION_STATUS}, invocation_id)
        if is_refused(ACTION_STATUS, document):
            raise InvocationFailed(f"status refused: {document.get('error')}")
        started = document.get("started_at")
        if since is None:
            if not isinstance(started, (int, float)):
                raise InvocationFailed(
                    f"logs: the state document of {invocation_id} has no started_at; pass --since"
                )
            since = float(started) - LOGS_WINDOW_PAD_S
        if until is None:
            finished = document.get("finished_at")
            end = float(finished) if isinstance(finished, (int, float)) else now()
            until = end + LOGS_WINDOW_PAD_S
    if until < since:
        raise ClientConfigurationError(f"logs: --until ({until}) is before --since ({since})")
    return since, until


def fetch_log_events(
    logs_client: Any,
    group: str,
    since: float,
    until: float,
    pattern: str | None = None,
    streams: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Every `FilterLogEvents` event of `group` in `[since, until]`, paged over `nextToken`;
    of `streams` alone when given."""
    request: dict[str, Any] = {
        "logGroupName": group,
        "startTime": int(since * 1000),
        "endTime": int(until * 1000),
    }
    if pattern:
        request["filterPattern"] = pattern
    if streams:
        request["logStreamNames"] = list(streams)
    events: list[dict[str, Any]] = []
    token: str | None = None
    while True:
        answer = logs_client.filter_log_events(**request, **({"nextToken": token} if token else {}))
        events.extend(answer.get("events") or [])
        token = answer.get("nextToken")
        if not token:
            return events


def _event_ts(event: Mapping[str, Any]) -> str:
    return datetime.fromtimestamp(float(event.get("timestamp", 0)) / 1000, UTC).isoformat()


def write_log_lines(events: list[dict[str, Any]], path: Path) -> int:
    """`<ISO timestamp> <message>` per event, in timestamp order; the count."""
    ordered = sorted(
        events, key=lambda e: (float(e.get("timestamp", 0)), str(e.get("eventId", "")))
    )
    lines = [f"{_event_ts(e)} {str(e.get('message', '')).rstrip()}" for e in ordered]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    return len(lines)


#: A logging record as the runtime prints it: an optional `YYYY-MM-DD HH:MM:SS,mmm` stamp, the
#: level, then ` [logger]`, ` logger:` or `:logger:`.
_LOGGER_RECORD = re.compile(
    r"^(?:\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d+ )?"
    r"(?P<level>DEBUG|INFO|WARNING|ERROR|CRITICAL)(?::\S| \[| \S+:(?:\s|$))"
)
_QUIET_LEVELS = frozenset({"DEBUG", "INFO"})
#: The harness-only file beside the full archive.
HARNESS_LOG_NAME = "agentcore-harness-{invocation_id}.log"


def is_harness_line(message: str) -> bool:
    """Whether a `[runtime-logs]` line belongs in the harness-only file.

    The orchestrator's stream is mostly records the logging machinery wrote - the trace echo, the
    libraries' INFO lines, the runtime's JSON documents - around the few dozen lines the harness
    itself printed. A line is kept when it
    is none of those: not empty, not a JSON document, not a logger's record at DEBUG or INFO. A
    record at WARNING or above is kept whoever logged it - a full connection pool, a failed
    embedding - since it is what a reader of the harness's lines looks for next.
    """
    text = message.strip()
    if not text or text.startswith("{"):
        return False
    record = _LOGGER_RECORD.match(text)
    return record is None or record.group("level") not in _QUIET_LEVELS


def harness_log_path(out_path: Path, invocation_id: str) -> Path:
    """`agentcore-harness-<inv>.log` in the directory of the full archive `out_path`."""
    return out_path.parent / HARNESS_LOG_NAME.format(invocation_id=invocation_id)


def write_otel_records(events: list[dict[str, Any]], path: Path) -> int:
    """One line per record - the event's message, a JSON document, as the bridge wrote it."""
    ordered = sorted(
        events, key=lambda e: (float(e.get("timestamp", 0)), str(e.get("eventId", "")))
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(f"{str(e.get('message', '')).strip()}\n" for e in ordered), encoding="utf-8"
    )
    return len(ordered)


def _is_otel(event: Mapping[str, Any]) -> bool:
    return str(event.get("logStreamName", "")).startswith(OTEL_STREAM)


#: The shape of a generated invocation id (`new_invocation_id`): what tells another invocation's
#: line apart in a stream or a window.
_GENERATED_ID = re.compile(r"aa-\d{8}T\d{6}-[0-9a-f]{32}")
#: `FilterLogEvents` admits at most this many `logStreamNames`.
LOG_STREAMS_MAX = 100


def _names_another(event: Mapping[str, Any], invocation_id: str) -> bool:
    """Whether the event's message carries a generated invocation id and not this one."""
    message = str(event.get("message", ""))
    return invocation_id not in message and _GENERATED_ID.search(message) is not None


def own_harness_events(
    logs_client: Any,
    group: str,
    since: float,
    until: float,
    invocation_id: str,
    matched: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], str]:
    """The orchestrator's own lines of the invocation, and how they were scoped.

    The harness's stderr lines (`arm cli`, the pricing lines, `USAGE DISAGREEMENT`) carry no
    invocation id, so the id pattern alone would drop most of them. The
    events that do carry the id name the invocation's log stream(s): every `[runtime-logs]` event
    of those streams in the window is kept (`stream`). With no such stream the whole window is
    (`window`). Either way an event that names another invocation's id is dropped.
    """
    streams = sorted({str(e.get("logStreamName", "")) for e in matched if not _is_otel(e)} - {""})[
        :LOG_STREAMS_MAX
    ]
    scope = "stream" if streams else "window"
    wider = fetch_log_events(logs_client, group, since, until, None, streams or None)
    kept: dict[tuple[str, str, str], dict[str, Any]] = {}
    for event in [*matched, *wider]:
        if _is_otel(event) or _names_another(event, invocation_id):
            continue
        key = (
            str(event.get("eventId", "")),
            str(event.get("timestamp", "")),
            str(event.get("message", "")),
        )
        kept.setdefault(key, dict(event))
    return list(kept.values()), scope


def run_logs(
    args: argparse.Namespace,
    invocation_id: str,
    *,
    invoker: Invoker | None,
    logs_client: Any,
    out: Callable[[str], object],
    now: Callable[[], float],
) -> int:
    """The `logs` command on resolved inputs: one `FilterLogEvents` pass over the group's window; the
    `[runtime-logs]` streams' events to `--out`, the `otel-rt-logs` stream's to `--otel`;
    the harness's own lines of `--out` also to `agentcore-harness-<inv>.log` beside it."""
    group = logs_group(args.runtime_arn_resolved, args.endpoint)
    since, until = logs_window(args, invoker, invocation_id, now)
    # The invocation id is the default pattern; one pass feeds --out and --otel.
    pattern = None if args.all_events else f'"{invocation_id}"'
    try:
        events = fetch_log_events(logs_client, group, since, until, pattern)
    except Exception as exc:  # botocore's errors share no base this module may import
        raise InvocationFailed(f"logs: FilterLogEvents on {group} failed: {exc}") from exc
    harness = [e for e in events if not _is_otel(e)]
    scope = ""
    if pattern is not None:
        # The harness's own lines carry no invocation id; keep the invocation's stream(s).
        with_id = len(harness)
        try:
            harness, scope = own_harness_events(
                logs_client, group, since, until, invocation_id, events
            )
        except Exception as exc:  # botocore's errors share no base this module may import
            raise InvocationFailed(f"logs: FilterLogEvents on {group} failed: {exc}") from exc
        extra = len(harness) - with_id
        scope = f"{extra} without the invocation id, kept by {scope}" if extra > 0 else ""
    count = write_log_lines(harness, args.out)
    out(f"logs: {count} events → {args.out}")
    if scope and count:
        out(f"logs: {scope}")
    if pattern is not None:
        # The harness's own lines once more, alone, beside the full archive (which stays
        # whole). Not for `--all-events`: that window is every invocation's.
        own = [e for e in harness if is_harness_line(str(e.get("message", "")))]
        if own:
            beside = harness_log_path(args.out, invocation_id)
            out(f"logs: {write_log_lines(own, beside)} harness lines → {beside}")
    if count == 0:
        window = f"{datetime.fromtimestamp(since, UTC).isoformat()} … "
        window += datetime.fromtimestamp(until, UTC).isoformat()
        print(f"warning: logs: 0 events in {group} over {window}", file=sys.stderr)
    if args.otel is not None:
        records = [e for e in events if _is_otel(e)]
        if not records:
            try:
                answer = logs_client.describe_log_streams(
                    logGroupName=group, logStreamNamePrefix=OTEL_STREAM, limit=1
                )
            except Exception as exc:
                raise InvocationFailed(
                    f"logs: DescribeLogStreams on {group} failed: {exc}"
                ) from exc
            if not answer.get("logStreams"):
                print(
                    f"otel: the {OTEL_STREAM} stream is absent from {group}; nothing written to "
                    f"{args.otel}",
                    file=sys.stderr,
                )
                return EXIT_OK
        written = write_otel_records(records, args.otel)
        out(f"otel: {written} records → {args.otel}")
    return EXIT_OK


def print_flushed(line: str) -> None:
    """`print(line, flush=True)` - `main`'s default `out`: under `nohup` stdout
    is block-buffered, and the first line - the invocation id - must show at once, not at exit."""
    print(line, flush=True)


def main(
    argv: list[str] | None = None,
    *,
    invoker: Invoker | None = None,
    out: Callable[[str], object] = print_flushed,
    sleep: Callable[[float], object] = time.sleep,
    env: Mapping[str, str] | None = None,
    logs_client: Any | None = None,
    now: Callable[[], float] = time.time,
    corpus_seams: Any | None = None,
    open_store: Any | None = None,
    publisher: Callable[[Mapping[str, Any]], object] | None = None,
) -> int:
    """Parse, print the invocation_id, send one request, print the answer; `--wait` polls.

    `invoker` defaults to `boto3_invoker` over the resolved ARN and region; a test injects a fake.
    `env` defaults to the process environment. `logs_client` (the `logs` command only) defaults to
    `boto3_logs_client`; `now` is the clock an unfinished invocation's window ends at. Errors are one
    actionable line on stderr, never a traceback; the exit code is the only other signal.
    """
    args = build_parser().parse_args(argv)
    seams = _Seams(invoker, out, sleep, env, logs_client, now, corpus_seams, open_store, publisher)
    repeat = int(getattr(args, "repeat", 1))
    if repeat == 1:
        return _main_once(args, seams)
    refusal = repeat_refusal(args)
    if refusal:
        print(f"error: {refusal}", file=sys.stderr)
        return EXIT_CONFIGURATION

    def once(index: int) -> arm_repeat.RunRecord:
        del index
        seen: dict[str, Any] = {}
        # Each run parses the command again: a launch fills its namespace in.
        code = _main_once(build_parser().parse_args(argv), seams, seen)
        return run_record(code, seen)

    records, exit_code = arm_repeat.run_repeated(repeat, once)
    for line in arm_repeat.summary_lines(records):
        out(line)
    return exit_code


@dataclasses.dataclass(frozen=True)
class _Seams:
    """What `main` was called with, for each launch it makes."""

    invoker: Invoker | None
    out: Callable[[str], object]
    sleep: Callable[[float], object]
    env: Mapping[str, str] | None
    logs_client: Any | None
    now: Callable[[], float]
    corpus_seams: Any | None
    open_store: Any | None
    publisher: Callable[[Mapping[str, Any]], object] | None


def repeat_refusal(args: argparse.Namespace) -> str | None:
    """Why a `--repeat` over 1 cannot run as typed: its figures are the finished invocation's, and
    every run is its own invocation."""
    if not getattr(args, "wait", False):
        return "--repeat needs --wait: the spread is read from each finished invocation"
    if getattr(args, "invocation_id", None):
        return "--repeat takes no --invocation-id: each run is its own invocation"
    return None


#: The gate summaries of a gate that did not run.
_GATE_NOT_RUN = ("gate: skipped", "--skip-maven", "gate could not run")


def run_record(code: int, seen: Mapping[str, Any]) -> arm_repeat.RunRecord:
    """One launch of the repeat loop, from what it left in `seen`: its `invocation_id` and, once
    the flow ended, the `terminal` status answer. A launch without one was refused before the flow
    started, or its end was not seen: either way no further launch follows it. An arm passed its
    gate when the flow completed and the arm's gate ran."""
    invocation_id = str(seen.get("invocation_id") or "")
    answer = seen.get("terminal")
    if not isinstance(answer, Mapping):
        return arm_repeat.RunRecord(
            run_id=invocation_id,
            exit_code=code,
            reason=f"refused before launch (exit code {code})",
            launched=False,
        )
    cells = {str(k).lower(): v for k, v in (answer.get("arms") or {}).items()}
    completed = answer.get("state") == STATE_COMPLETED
    arms = []
    for figures in arm_repeat.figures_from_closing(answer.get("closing") or ()):
        cell = cells.get(figures.arm.lower())
        gate = str(cell.get("gate") or "") if isinstance(cell, Mapping) else ""
        ran = bool(gate) and not gate.startswith(_GATE_NOT_RUN)
        passed = True if completed and ran and figures.status == arm_repeat.STATUS_OK else None
        arms.append(dataclasses.replace(figures, gate_passed=passed))
    reason = (
        "" if code == EXIT_OK else str(answer.get("halt_reason") or f"ended {answer.get('state')}")
    )
    return arm_repeat.RunRecord(
        run_id=invocation_id, exit_code=code, arms=tuple(arms), reason=reason
    )


def _main_once(args: argparse.Namespace, seams: _Seams, seen: dict[str, Any] | None = None) -> int:
    """One command: print the invocation_id, send one request, print the answer; `--wait` polls.
    `seen`, when given, receives the `invocation_id` and the `terminal` status answer."""
    invoker, out, sleep, env = seams.invoker, seams.out, seams.sleep, seams.env
    logs_client, now, corpus_seams = seams.logs_client, seams.now, seams.corpus_seams
    open_store, publisher = seams.open_store, seams.publisher
    environment = os.environ if env is None else env
    try:
        invocation_id = (
            validate_invocation_id(args.invocation_id)
            if args.invocation_id
            else new_invocation_id()
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_CONFIGURATION
    out(invocation_id)
    if seen is not None:
        seen["invocation_id"] = invocation_id
    try:
        if args.command == "logs":
            return _main_logs(args, invocation_id, environment, invoker, logs_client, out, now)
        forwarded: list[str] = []
        operator: dict[str, Any] = {}
        # The process environment names the file or leaves it to the working directory's; an
        # injected `env` (a test, an embedding caller) sends a file only when it names one.
        names_file = env is None or bool(environment.get(OPERATOR_FILE_ENV))
        if args.command in FLOW_SUBCOMMANDS and not args.no_operator_file and names_file:
            operator = operator_overlay(environment)
        from_store = None
        if args.command == "arm":
            try:
                args.arm = arm_value(args)
            except ValueError as refusal:
                raise ClientConfigurationError(str(refusal)) from None
            try:
                source_from_the_store(
                    args,
                    read_prompt(args.prompt),
                    corpus_seams,
                    open_store,
                    env=environment,
                    out=sys.stderr,
                )
            except ValueError as refusal:
                raise ClientConfigurationError(str(refusal)) from None
            named = store_corpus(args, environment, corpus_seams)
            if named is not None:
                args.corpus, builtin = named
                if builtin:
                    # What `--corpus <built-in> --start-repo auto` sends.
                    args.start_repo = args.start_repo or START_REPO_AUTO
                else:
                    from_store = args.corpus
        payload = build_payload(args, environment, forwarded=forwarded, operator=operator)
        sent = payload.get("overrides", {}).get(PROJECT_SECTION) if operator else None
        if sent is not None and sent == operator:
            from autonomous_agent import project_config

            names = project_config.forwarded_keys(operator)
            # stderr, as the profile line: stdout's first line stays the id.
            print(
                f"operator file: {len(names)} keys forwarded ({', '.join(names)})",
                file=sys.stderr,
            )
        if forwarded:
            # stderr, as the profile line: stdout's first line stays the id.
            print(
                "env forwarded from the launch environment: " + ", ".join(forwarded),
                file=sys.stderr,
            )
        if invoker is None:
            runtime_arn = resolve_runtime_arn(args.runtime_arn, args.state, environment)
            choice = resolve_aws_profile(environment)
            print(choice.line(), file=sys.stderr)  # stderr: stdout's first line stays the id
            invoker = boto3_invoker(
                runtime_arn,
                resolve_region(args.region, runtime_arn, environment),
                profile=choice.profile,
            )
        if from_store is not None and not args.no_publish:
            publish_for_launch(from_store, environment, invoker, publisher)
        action = str(payload["action"])
        answer = _send(invoker, payload, invocation_id)
        out(report_text(answer) if action == ACTION_REPORT else _dumps(answer))
        if is_refused(action, answer):
            reason = answer.get("error") or "the answer did not say accepted"
            raise InvocationFailed(f"{action} refused: {reason}")
        if getattr(args, "wait", False):
            if seen is None:
                return _wait(invoker, invocation_id, float(args.poll), out, sleep)
            terminal: dict[str, Any] = {}
            try:
                return _wait(
                    invoker, invocation_id, float(args.poll), out, sleep, terminal=terminal
                )
            finally:
                if terminal:
                    seen["terminal"] = terminal
        return EXIT_OK
    except ClientConfigurationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_CONFIGURATION
    except InvocationFailed as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    except KeyboardInterrupt:
        print(
            f"interrupted; the flow continues - status --invocation-id {invocation_id}",
            file=sys.stderr,
        )
        return EXIT_INTERRUPTED


def _main_logs(
    args: argparse.Namespace,
    invocation_id: str,
    environment: Mapping[str, str],
    invoker: Invoker | None,
    logs_client: Any | None,
    out: Callable[[str], object],
    now: Callable[[], float],
) -> int:
    """Resolve the ARN, region, transports for `logs` (inside `main`'s error handling)."""
    runtime_arn = resolve_runtime_arn(args.runtime_arn, args.state, environment)
    region = resolve_region(args.region, runtime_arn, environment)
    args.runtime_arn_resolved = runtime_arn
    if invoker is None and not (args.since and args.until):
        choice = resolve_aws_profile(environment)
        print(choice.line(), file=sys.stderr)
        invoker = boto3_invoker(runtime_arn, region, profile=choice.profile)
    if logs_client is None:
        logs_client = boto3_logs_client(environment, region)
    try:
        return run_logs(
            args, invocation_id, invoker=invoker, logs_client=logs_client, out=out, now=now
        )
    except ClientConfigurationError:
        raise
    except ValueError as exc:  # parse_when
        raise ClientConfigurationError(f"logs: {exc}") from exc


if __name__ == "__main__":
    sys.exit(main())
