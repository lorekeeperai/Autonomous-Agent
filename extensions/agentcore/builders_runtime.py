"""The runtime side of `deploy apply`, as pure parameter builders.

Every function here returns the exact dict `deploy` hands to a boto3 client - the IAM trust and
execution policies of the five runtimes, the `aa_memory` resource, the CloudWatch Transaction Search
parameter set, the allow-listed runtime environment, `create_agent_runtime`/`update_agent_runtime`
and the endpoint calls - and none of them imports boto3, reads a file or talks to AWS, so each call's
parameters can be checked without an account. The shapes are the botocore model's: a runtime or
endpoint name is `[a-zA-Z][a-zA-Z0-9_]{0,47}`, a `clientToken` 33-256 characters of
`[a-zA-Z0-9](-*[a-zA-Z0-9])*`, at most 5 `filesystemConfigurations` as
`{"efsAccessPoint": {"accessPointArn", "mountPath"}}`, at most 50 `environmentVariables`, a
`lifecycleConfiguration` of `idleRuntimeSessionTimeout` and `maxLifetime` (the ceiling
`constants.MAX_LIFETIME_S` asserted again here, so a hand-built config is refused like a parsed one).

The IAM shape: a role per runtime trusted only from this account's AgentCore
(`aws:SourceAccount` + `aws:SourceArn`); Bedrock invoke on the configured model ids (the inference
profile and the foundation model it routes to); EFS `ClientMount` + `ClientWrite` through `aa-shared`,
`ClientMount` **alone** through the runtime's own `aa-config-<runtime>` - the first of the two
read-only locks, decided by `AccessPointSpec.writers` - and never another type's configuration;
ECR pull of its own repository; CloudWatch Logs, X-Ray and the `bedrock-agentcore` metric namespace
for the instrumented process; the memory data plane on the one memory resource; S3 read on
the store buckets (plus the `s3vectors` queries when a vector bucket is configured). The orchestrator
additionally invokes and stops sessions of the five runtimes, reads the endpoints/runtimes/memory for
its preflight, and writes through `aa-config-admin`. Nothing is granted on `*` except the two the
APIs allow nowhere else (`ecr:GetAuthorizationToken`, the X-Ray/metric puts), and no environment ever
carries a credential: the execution role is a runtime's identity.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from autonomous_agent.arm_provider import DEFAULT_MODEL_ID
from autonomous_agent.config import AGENT_BACKEND_ENV, ROLE_MODEL_DEFAULTS
from autonomous_agent.containers import CREDENTIAL_KEYS, agent_env
from autonomous_agent.credentials import STORE_CREDENTIAL_KEYS
from autonomous_agent.grounding import mcp_servers
from autonomous_agent.grounding.mcp_servers import ServerDeclaration
from autonomous_agent.model_probe import MODEL_PROBE_ACTIONS
from extensions.agentcore.builders_storage import AccessPointSpec, mounts_for_runtime
from extensions.agentcore.constants import (
    ARM_CLI_FLAGS_ENV,
    ARM_CLI_VERSION_ENV,
    BACKEND_AGENTCORE,
    MAX_LIFETIME_ENV,
    MAX_LIFETIME_S,
    MEMORY_ID_ENV,
    OTEL_ENV,
    REGION_ENV,
    RUNTIME_NAMES,
    RUNTIMES,
    runtime_arn_env,
)
from extensions.agentcore.constants import tunable as constants_tunable
from extensions.agentcore.deploy_config import DeployConfig

#: IAM.
POLICY_VERSION = "2012-10-17"
SERVICE_PRINCIPAL = "bedrock-agentcore.amazonaws.com"
#: The one store key whose bucket is an S3 Vectors bucket, queried through `s3vectors:*`.
VECTOR_BUCKET_KEY = "LOREKEEPER_S3_VECTOR_BUCKET"
#: Geographic inference-profile prefixes (`us.anthropic.…` routes to `anthropic.…` in several
#: regions, so the role needs the profile *and* the foundation model it fans out to).
INFERENCE_PROFILE_PREFIXES: frozenset[str] = frozenset(
    {"us", "eu", "apac", "global", "jp", "au", "ca", "sa", "us-gov"}
)
#: The prefix of a global cross-Region inference profile.
GLOBAL_PROFILE_PREFIX = "global"
#: The one action the store server's query embedding takes.
STORE_MODEL_ACTION = "bedrock:InvokeModel"
#: The actions the roles need on the memory resource (`MemoryClientLike`).
#: What the service asks of an execution role whose runtime mounts EFS.
EFS_DESCRIBE_ACTIONS: tuple[str, ...] = (
    "elasticfilesystem:DescribeAccessPoints",
    "elasticfilesystem:DescribeMountTargets",
)
MEMORY_ACTIONS: tuple[str, ...] = (
    "bedrock-agentcore:CreateEvent",
    "bedrock-agentcore:GetEvent",
    "bedrock-agentcore:ListEvents",
    "bedrock-agentcore:RetrieveMemoryRecords",
)
#: What the orchestrator does to the other runtimes' sessions and reads in its preflight.
SESSION_ACTIONS: tuple[str, ...] = (
    "bedrock-agentcore:InvokeAgentRuntime",
    "bedrock-agentcore:InvokeAgentRuntimeCommand",
    "bedrock-agentcore:StopRuntimeSession",
)
PREFLIGHT_ACTIONS: tuple[str, ...] = (
    "bedrock-agentcore:GetAgentRuntime",
    "bedrock-agentcore:GetAgentRuntimeEndpoint",
    "bedrock-agentcore:GetMemory",
)
#: The role runtimes whose execution-role policy the orchestrator's preflight simulates.
SIMULATED_ROLE_RUNTIMES: tuple[str, ...] = ("business", "architect", "developer")
S3_VECTORS_ACTIONS: tuple[str, ...] = (
    "s3vectors:GetVectorBucket",
    "s3vectors:ListIndexes",
    "s3vectors:GetIndex",
    "s3vectors:ListVectors",
    "s3vectors:GetVectors",
    "s3vectors:QueryVectors",
)
#: The metric namespace the AgentCore runtime and the ADOT distro publish under.
METRIC_NAMESPACE = "bedrock-agentcore"

#: Memory. The namespace root is `memory.NAMESPACE_ROOT`, spelled again because `memory` imports
#: Strands and these builders stay importable without it.
MEMORY_NAME = "aa_memory"
MEMORY_NAMESPACE_ROOT = "/aa"
MEMORY_STRATEGY_SEMANTIC = "semantic"
MEMORY_STRATEGY_SUMMARY = "summary"

#: CloudWatch Transaction Search, enabled once per account and region: the resource policy that lets
#: X-Ray write spans to CloudWatch Logs, the destination switch and the indexing rule (the fraction of
#: spans indexed for trace queries; every span is still ingested into `aws/spans`).
TRANSACTION_SEARCH_POLICY_NAME = "TransactionSearchXRayAccess"
TRANSACTION_SEARCH_DESTINATION = "CloudWatchLogs"
TRANSACTION_SEARCH_INDEXING_RULE = "Default"
TRANSACTION_SEARCH_INDEXING_PERCENT = 1

#: Runtimes and endpoints.
SERVER_PROTOCOL = "HTTP"
NETWORK_MODE = "VPC"
DEFAULT_ENDPOINT_NAME: str = constants_tunable("endpoint_name")
ENVIRONMENT_MAX = 50
CLIENT_TOKEN_MIN = 33
CLIENT_TOKEN_MAX = 256
VERSION_MAX = 99_999
#: Keys that never enter a runtime's environment: the static credential triple, the frozen store
#: triple and the host's profile name (`containers.HOST_ONLY_LOREKEEPER_KEYS`' first member; the
#: second, `LOREKEEPER_PYTHON`, is set by `agent_env` to the image's own interpreter).
FORBIDDEN_ENV_KEYS: frozenset[str] = frozenset(
    CREDENTIAL_KEYS | STORE_CREDENTIAL_KEYS | {"LOREKEEPER_AWS_PROFILE"}
)

_NAME = re.compile(r"^[a-zA-Z][a-zA-Z0-9_]{0,47}$")
_CLIENT_TOKEN = re.compile(r"^[a-zA-Z0-9](-*[a-zA-Z0-9]){0,256}$")
_ACCOUNT = re.compile(r"^\d{12}$")


# ---------------------------------------------------------------------------------------------------
# Shared checks
# ---------------------------------------------------------------------------------------------------


def _known_runtime(runtime: str) -> None:
    if runtime not in RUNTIMES:
        raise ValueError(f"unknown runtime {runtime!r}; one of {', '.join(RUNTIMES)}")


def _nonempty(value: str, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{what} must be a non-empty string, got {value!r}")
    return value


def _name(value: str, what: str) -> str:
    if not isinstance(value, str) or not _NAME.match(value):
        raise ValueError(
            f"{what} must match [a-zA-Z][a-zA-Z0-9_]{{0,47}} (letters, digits, underscore; no dash), "
            f"got {value!r}"
        )
    return value


def _client_token(value: str) -> str:
    if (
        not isinstance(value, str)
        or not CLIENT_TOKEN_MIN <= len(value) <= CLIENT_TOKEN_MAX
        or not _CLIENT_TOKEN.match(value)
    ):
        raise ValueError(
            f"clientToken must be {CLIENT_TOKEN_MIN}-{CLIENT_TOKEN_MAX} characters of letters, digits "
            f"and dashes (never two dashes at the ends), got {value!r}"
        )
    return value


def _version(value: int) -> str:
    """`agentRuntimeVersion` is a string of 1-5 digits without a leading zero."""
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= VERSION_MAX:
        raise ValueError(f"version must be an integer 1..{VERSION_MAX}, got {value!r}")
    return str(value)


def _checked_runtime_arns(
    runtime: str, runtime_arns: Mapping[str, str] | None
) -> dict[str, str] | None:
    """The orchestrator's view of the other runtimes: required there, refused anywhere else.

    Every key is one of `RUNTIMES`; every non-orchestrator runtime must be present (the orchestrator's
    own ARN exists only after it is created, so `apply` may fill it in on a second pass).
    """
    if runtime != "orchestrator":
        if runtime_arns is not None:
            raise ValueError(
                f"runtime_arns belong to the orchestrator alone; the {runtime} runtime launches "
                "nothing (R6: only the orchestrator's dispatcher invokes sessions)"
            )
        return None
    if not isinstance(runtime_arns, Mapping) or not runtime_arns:
        raise ValueError(
            "runtime_arns is required for the orchestrator: the ARNs of the runtimes it launches, "
            f"keyed by {', '.join(RUNTIMES)}"
        )
    unknown = sorted(set(runtime_arns) - set(RUNTIMES))
    if unknown:
        raise ValueError(
            f"runtime_arns names unknown runtimes {unknown}; one of {', '.join(RUNTIMES)}"
        )
    missing = [r for r in RUNTIMES if r != "orchestrator" and r not in runtime_arns]
    if missing:
        raise ValueError(
            f"runtime_arns lacks {missing}: the orchestrator launches every other runtime"
        )
    return {
        r: _nonempty(runtime_arns[r], f"runtime_arns[{r!r}]") for r in RUNTIMES if r in runtime_arns
    }


def _check_environment(environment: Mapping[str, str]) -> dict[str, str]:
    """`environmentVariables`: strings both sides, at most `ENVIRONMENT_MAX`, never a credential."""
    forbidden = sorted(k for k in environment if k in FORBIDDEN_ENV_KEYS)
    if forbidden:
        raise ValueError(
            f"environmentVariables may not carry {forbidden}: a credential or the host's profile never "
            "enters a runtime (the execution role is its identity)"
        )
    if len(environment) > ENVIRONMENT_MAX:
        raise ValueError(
            f"environmentVariables holds {len(environment)} entries; the platform admits at most "
            f"{ENVIRONMENT_MAX}"
        )
    for key, value in environment.items():
        if not isinstance(key, str) or not key or not isinstance(value, str):
            raise ValueError(
                f"environmentVariables entries must be non-empty str -> str, got {key!r}"
            )
    return dict(environment)


# ---------------------------------------------------------------------------------------------------
# IAM
# ---------------------------------------------------------------------------------------------------


def _statement(
    sid: str,
    actions: tuple[str, ...] | list[str],
    resources: list[str] | str,
    condition: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    statement: dict[str, Any] = {
        "Sid": sid,
        "Effect": "Allow",
        "Action": list(actions),
        "Resource": resources,
    }
    if condition:
        statement["Condition"] = {k: dict(v) for k, v in condition.items()}
    return statement


def _dedupe(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


def trust_policy(account: str, region: str) -> dict[str, Any]:
    """The execution role's trust: AgentCore in this account and region, and nobody else.

    `aws:SourceAccount` and an `ArnLike` `aws:SourceArn` on `arn:aws:bedrock-agentcore:<region>:
    <account>:*` are the confused-deputy guard the service documents; the role cannot be assumed on
    behalf of another account's runtime.
    """
    if not isinstance(account, str) or not _ACCOUNT.match(account):
        raise ValueError(f"account must be exactly 12 digits, got {account!r}")
    if not isinstance(region, str) or not region or any(ch.isspace() for ch in region):
        raise ValueError(f"region must be an AWS region such as us-east-1, got {region!r}")
    return {
        "Version": POLICY_VERSION,
        "Statement": [
            {
                "Sid": "AgentCoreAssumeRole",
                "Effect": "Allow",
                "Principal": {"Service": SERVICE_PRINCIPAL},
                "Action": "sts:AssumeRole",
                "Condition": {
                    "StringEquals": {"aws:SourceAccount": account},
                    "ArnLike": {"aws:SourceArn": f"arn:aws:bedrock-agentcore:{region}:{account}:*"},
                },
            }
        ],
    }


def model_arns(config: DeployConfig) -> list[str]:
    """The Bedrock resources the roles may invoke: for each configured id, the foundation model (in
    every region, as cross-region routing requires) and, when the id carries a geographic prefix, the
    inference profile in the deploy's region and account."""
    out: list[str] = []
    # The code's role defaults too, after the operator's ids - a role's default model may be absent
    # from `model_ids` - and the agent arms' default (`arm_provider.DEFAULT_MODEL_ID`), so a change
    # of the defaults is covered without an edit of the operator's `model_ids`.
    for model_id in [*config.model_ids, *ROLE_MODEL_DEFAULTS.values(), DEFAULT_MODEL_ID]:
        head, dot, rest = model_id.partition(".")
        base = rest if dot and head in INFERENCE_PROFILE_PREFIXES else model_id
        out.append(f"arn:aws:bedrock:*::foundation-model/{base}")
        if base != model_id:
            out.append(
                f"arn:aws:bedrock:{config.region}:{config.account}:inference-profile/{model_id}"
            )
    return _dedupe(out)


def store_model_arns(config: DeployConfig) -> list[str]:
    """The Bedrock resources of the store's embedding models, in `model_arns`'s
    form: the foundation model in every region (a `global.` or geographic profile routes across
    regions, and the request is authorised on the foundation model it lands on as well as on the
    profile), for a `global.` id the region-less foundation model too, and, for a prefixed id, the
    inference profile in the deploy's region and account."""
    out: list[str] = []
    for model_id in config.store_model_ids:
        head, dot, rest = model_id.partition(".")
        base = rest if dot and head in INFERENCE_PROFILE_PREFIXES else model_id
        out.append(f"arn:aws:bedrock:*::foundation-model/{base}")
        if head == GLOBAL_PROFILE_PREFIX and base != model_id:
            # A global profile is also authorised on the region-less foundation model (Bedrock
            # user guide, *Global cross-Region inference*); named, not left to `*` matching "".
            out.append(f"arn:aws:bedrock:::foundation-model/{base}")
        if base != model_id:
            out.append(
                f"arn:aws:bedrock:{config.region}:{config.account}:inference-profile/{model_id}"
            )
    return _dedupe(out)


def _efs_statement(
    runtime: str, spec: AccessPointSpec, access_point_arn: str, config: DeployConfig
) -> dict[str, Any]:
    """Mount through one access point; write only where `spec.writers` names this runtime."""
    actions = ["elasticfilesystem:ClientMount"]
    if runtime in spec.writers:
        actions.append("elasticfilesystem:ClientWrite")
    sid = "Efs" + "".join(part.capitalize() for part in spec.name.split("-"))
    return _statement(
        sid,
        actions,
        f"arn:aws:elasticfilesystem:{config.region}:{config.account}:file-system/*",
        {"StringEquals": {"elasticfilesystem:AccessPointArn": access_point_arn}},
    )


def _access_point_arn(spec: AccessPointSpec, access_points: Mapping[str, str]) -> str:
    try:
        return _nonempty(access_points[spec.name], f"access point {spec.name!r} ARN")
    except KeyError:
        raise ValueError(
            f"access_points lacks {spec.name!r} (mounted at {spec.mount_path}); it maps every access "
            f"point name to its ARN, got {sorted(access_points)}"
        ) from None


def hosted_runtimes(declaration: ServerDeclaration) -> tuple[str, ...]:
    """The runtimes whose sessions call a hosted server, in `RUNTIMES` order: every runtime for the
    store server; for another server the agent arm when it lists arm `a` or `b`, the three role
    runtimes when it lists arm `x`, and the orchestrator always (its handshake before a run)."""
    if declaration.name == mcp_servers.LOREKEEPER:
        return tuple(RUNTIMES)
    wanted = {"orchestrator"}
    if {"a", "b"} & set(declaration.arms):
        wanted.add("arm")
    if "x" in declaration.arms:
        wanted.update(SIMULATED_ROLE_RUNTIMES)
    return tuple(r for r in RUNTIMES if r in wanted)


def hosted_statements(
    runtime: str,
    declarations: Mapping[str, ServerDeclaration] | Iterable[ServerDeclaration],
    account: str,
) -> list[dict[str, Any]]:
    """The statements that let `runtime`'s execution role call the declared hosted servers, sorted
    by `Sid`. A server started as a child process, or one whose action or ARN is not known, yields
    none."""
    declared = declarations.values() if isinstance(declarations, Mapping) else declarations
    statements = [
        statement
        for declaration in declared
        if declaration.hosted and runtime in hosted_runtimes(declaration)
        if (statement := mcp_servers.iam_statement(declaration, account))
    ]
    return sorted(statements, key=lambda statement: str(statement["Sid"]))


def runtime_policy(
    runtime: str,
    config: DeployConfig,
    *,
    access_point_arns: Mapping[str, str],
    memory_arn: str,
    runtime_arns: Mapping[str, str] | None = None,
    log_group_arn: str,
    hosted: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """The execution role's inline policy for one runtime (the EFS rule is the first read-only lock).

    `access_point_arns` maps access-point names (`builders_storage.ACCESS_POINTS`) to ARNs; only the
    ones `mounts_for_runtime(runtime)` names are granted - never another type's configuration.
    `log_group_arn` is the runtimes' log-group ARN (normally `…:log-group:/aws/bedrock-agentcore/
    runtimes/*`, since a runtime's id is not known before it exists). `runtime_arns` is required for
    the orchestrator and refused for every other runtime. `hosted` is `hosted_statements(runtime,
    ...)`, appended last.
    """
    _known_runtime(runtime)
    region, account = config.region, config.account
    arns = _checked_runtime_arns(runtime, runtime_arns)
    _nonempty(memory_arn, "memory_arn")
    _nonempty(log_group_arn, "log_group_arn")

    statements: list[dict[str, Any]] = [
        _statement(
            "BedrockInvoke",
            ("bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"),
            model_arns(config),
        )
    ]
    # Every runtime's session can start the store server (the orchestrator's
    # requirements gate, the agent arm, the three role sessions), and the server embeds each query
    # with one model call - `InvokeModel`, never the streaming action. Without the grant the server
    # logs `Query embedding failed, falling back to substring` and searches by substring.
    store_models = store_model_arns(config)
    if store_models:
        statements.append(_statement("StoreEmbedding", (STORE_MODEL_ACTION,), store_models))
    statements += [
        _efs_statement(runtime, spec, _access_point_arn(spec, access_point_arns), config)
        for spec in mounts_for_runtime(runtime)
    ]
    statements += [
        # `CreateAgentRuntime` resolves the mounted access points' mount targets
        # under the execution role before it creates the runtime ("Execution role is missing required
        # filesystem permissions. Ensure the role has elasticfilesystem:DescribeAccessPoints and
        # elasticfilesystem:DescribeMountTargets"). On `*` - the service's check
        # evaluates the two actions with no resource context, so an account-scoped grant is
        # refused; both
        # are read-only describes. No access-point condition, which describe calls do not take.
        _statement("EfsDescribe", EFS_DESCRIBE_ACTIONS, "*"),
        _statement("EcrToken", ("ecr:GetAuthorizationToken",), "*"),
        _statement(
            "EcrPull",
            ("ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer"),
            [f"arn:aws:ecr:{region}:{account}:repository/{config.repository_name(runtime)}"],
        ),
        _statement(
            "LogsGroups",
            ("logs:CreateLogGroup", "logs:DescribeLogStreams"),
            [log_group_arn],
        ),
        _statement(
            "LogsDescribe",
            ("logs:DescribeLogGroups",),
            [f"arn:aws:logs:{region}:{account}:log-group:*"],
        ),
        _statement(
            "LogsStreams",
            ("logs:CreateLogStream", "logs:PutLogEvents"),
            [f"{log_group_arn}:log-stream:*"],
        ),
        _statement(
            "XRay",
            (
                "xray:PutTraceSegments",
                "xray:PutTelemetryRecords",
                "xray:GetSamplingRules",
                "xray:GetSamplingTargets",
            ),
            "*",
        ),
        _statement(
            "Metrics",
            ("cloudwatch:PutMetricData",),
            "*",
            {"StringEquals": {"cloudwatch:namespace": METRIC_NAMESPACE}},
        ),
        _statement("MemoryDataPlane", MEMORY_ACTIONS, [memory_arn]),
    ]
    buckets = config.store_buckets
    if buckets:
        statements += [
            _statement("StoreObjects", ("s3:GetObject",), [f"arn:aws:s3:::{b}/*" for b in buckets]),
            _statement("StoreBuckets", ("s3:ListBucket",), [f"arn:aws:s3:::{b}" for b in buckets]),
        ]
    vector_bucket = config.store.get(VECTOR_BUCKET_KEY)
    if vector_bucket:
        vector_arn = f"arn:aws:s3vectors:{region}:{account}:bucket/{vector_bucket}"
        statements.append(
            _statement("StoreVectors", S3_VECTORS_ACTIONS, [vector_arn, f"{vector_arn}/index/*"])
        )
    if arns is not None:
        runtimes = list(arns.values())
        endpoints = [f"{arn}/runtime-endpoint/*" for arn in runtimes]
        statements += [
            _statement("Sessions", SESSION_ACTIONS, runtimes + endpoints),
            _statement("Preflight", PREFLIGHT_ACTIONS, runtimes + endpoints + [memory_arn]),
            # The preflight's `models` check simulates each role runtime's
            # execution-role policy on its model; on those roles only (`Deployer.role_name`).
            # The harness's model-id probe lists the region's inference
            # profiles (and foundation models, for a bare id) under this role; neither listing
            # takes a resource. Without it the probe reads `AccessDeniedException` and judges nothing.
            _statement("ModelProbe", MODEL_PROBE_ACTIONS, "*"),
            _statement(
                "PreflightSimulateRoles",
                ("iam:SimulatePrincipalPolicy",),
                [
                    f"arn:aws:iam::{account}:role/{config.name_prefix}-agentcore-{r}"
                    for r in SIMULATED_ROLE_RUNTIMES
                ],
            ),
        ]
    statements += [dict(statement) for statement in hosted]
    return {"Version": POLICY_VERSION, "Statement": statements}


# ---------------------------------------------------------------------------------------------------
# Memory and Transaction Search
# ---------------------------------------------------------------------------------------------------


def memory_params(config: DeployConfig, *, client_token: str | None = None) -> dict[str, Any]:
    """`create_memory` for `aa_memory`: SEMANTIC and SUMMARIZATION extraction over
    `/aa/{actorId}/semantic` and `/aa/{actorId}/{sessionId}/summary` - a summary strategy must carry
    `{sessionId}` in its namespace (the service refuses the form without it) - events expiring after the configured days, the KMS key when one is
    configured, the operator's tags."""
    params: dict[str, Any] = {
        "name": MEMORY_NAME,
        "eventExpiryDuration": config.memory_expiry_days,
        "memoryStrategies": [
            {
                "semanticMemoryStrategy": {
                    "name": f"aa_{MEMORY_STRATEGY_SEMANTIC}",
                    "namespaces": [
                        f"{MEMORY_NAMESPACE_ROOT}/{{actorId}}/{MEMORY_STRATEGY_SEMANTIC}"
                    ],
                }
            },
            {
                "summaryMemoryStrategy": {
                    "name": f"aa_{MEMORY_STRATEGY_SUMMARY}",
                    "namespaces": [
                        f"{MEMORY_NAMESPACE_ROOT}/{{actorId}}/{{sessionId}}/{MEMORY_STRATEGY_SUMMARY}"
                    ],
                }
            },
        ],
    }
    if config.kms_key_arn:
        params["encryptionKeyArn"] = config.kms_key_arn
    if config.tags:
        params["tags"] = dict(config.tags)
    if client_token is not None:
        params["clientToken"] = _nonempty(client_token, "clientToken")
    return params


def transaction_search_params(config: DeployConfig) -> dict[str, dict[str, Any]]:
    """The three calls that enable CloudWatch Transaction Search once per account and region, keyed
    by boto3 method: `logs.put_resource_policy` (X-Ray may write to `aws/spans` and the Application
    Signals data log group, from this account's X-Ray only), `xray.update_trace_segment_destination`
    (`CloudWatchLogs`) and `xray.update_indexing_rule` (`TRANSACTION_SEARCH_INDEXING_PERCENT` of spans
    indexed for trace queries). The resource policy pins the account, which is why this takes the
    config rather than nothing."""
    region, account = config.region, config.account
    document = {
        "Version": POLICY_VERSION,
        "Statement": [
            {
                "Sid": TRANSACTION_SEARCH_POLICY_NAME,
                "Effect": "Allow",
                "Principal": {"Service": "xray.amazonaws.com"},
                "Action": "logs:PutLogEvents",
                "Resource": [
                    f"arn:aws:logs:{region}:{account}:log-group:aws/spans:*",
                    f"arn:aws:logs:{region}:{account}:log-group:/aws/application-signals/data:*",
                ],
                "Condition": {
                    "StringEquals": {"aws:SourceAccount": account},
                    "ArnLike": {"aws:SourceArn": f"arn:aws:xray:{region}:{account}:*"},
                },
            }
        ],
    }
    return {
        "put_resource_policy": {
            "policyName": TRANSACTION_SEARCH_POLICY_NAME,
            "policyDocument": json.dumps(document, separators=(",", ":")),
        },
        "update_trace_segment_destination": {"Destination": TRANSACTION_SEARCH_DESTINATION},
        "update_indexing_rule": {
            "Name": TRANSACTION_SEARCH_INDEXING_RULE,
            "Rule": {
                "Probabilistic": {
                    "DesiredSamplingPercentage": float(TRANSACTION_SEARCH_INDEXING_PERCENT)
                }
            },
        },
    }


# ---------------------------------------------------------------------------------------------------
# The runtime environment
# ---------------------------------------------------------------------------------------------------


def runtime_environment(
    runtime: str,
    config: DeployConfig,
    *,
    runtime_arns: Mapping[str, str] | None = None,
    memory_id: str | None = None,
    arm_cli_version: str | None = None,
    arm_cli_flags: str | None = None,
) -> dict[str, str]:
    """`environmentVariables` for one runtime - the allow-listed non-secret set, pinned.

    On the orchestrator, `arm_cli_version` - the arm image's recorded
    `claude --version` line - as `AA_AGENTCORE_ARM_CLI_VERSION`; a `ValueError` anywhere else.
    Likewise `arm_cli_flags` - the long options the arm image's
    `claude --help` names, one line - as `AA_AGENTCORE_ARM_CLI_FLAGS`.

    `containers.agent_env`'s fixed keys as the images' values (`HOME`, `PATH`, `LANG`, `JAVA_HOME`,
    `LOREKEEPER_PYTHON`, `UV_CACHE_DIR`, `AWS_REGION`), the `LOREKEEPER_*` store keys from the config,
    `constants.OTEL_ENV`, `AA_AGENT_BACKEND=agentcore`, `AA_AGENTCORE_REGION`, `AA_AGENTCORE_MEMORY_ID`
    when the memory exists, and on the orchestrator `AA_AGENTCORE_RUNTIME_ARN_<RUNTIME>` per launched
    runtime and `AA_AGENTCORE_MAX_LIFETIME_S`. Never a credential: any key of `FORBIDDEN_ENV_KEYS` in
    the store mapping is a `ValueError`, as is a role runtime handed `runtime_arns`.
    """
    _known_runtime(runtime)
    store = dict(config.store)
    forbidden = sorted(k for k in store if k in FORBIDDEN_ENV_KEYS)
    if forbidden:
        raise ValueError(
            f"the store configuration may not carry {forbidden}: a credential or the host's profile "
            "never enters a runtime's environment (the execution role is its identity)"
        )
    extra: dict[str, str] = {AGENT_BACKEND_ENV: BACKEND_AGENTCORE, REGION_ENV: config.region}
    if memory_id is not None:
        extra[MEMORY_ID_ENV] = _nonempty(memory_id, "memory_id")
    arns = _checked_runtime_arns(runtime, runtime_arns)
    if arns is not None:
        extra.update({runtime_arn_env(r): arn for r, arn in arns.items()})
        extra[MAX_LIFETIME_ENV] = str(config.lifecycle.max_lifetime_s)
    if arm_cli_version:
        if runtime != "orchestrator":
            raise ValueError(
                f"arm_cli_version belongs to the orchestrator alone; the {runtime} runtime "
                "launches no arm"
            )
        extra[ARM_CLI_VERSION_ENV] = arm_cli_version
    if arm_cli_flags:
        if runtime != "orchestrator":
            raise ValueError(
                f"arm_cli_flags belongs to the orchestrator alone; the {runtime} runtime "
                "launches no arm"
            )
        extra[ARM_CLI_FLAGS_ENV] = arm_cli_flags
    env = agent_env(region=config.region, credentials=None, lorekeeper=store, extra=extra)
    env.update(OTEL_ENV)
    return _check_environment(env)


# ---------------------------------------------------------------------------------------------------
# Runtimes and endpoints
# ---------------------------------------------------------------------------------------------------


def _lifecycle_configuration(config: DeployConfig) -> dict[str, int]:
    lifecycle = config.lifecycle
    if lifecycle.max_lifetime_s > MAX_LIFETIME_S:
        raise ValueError(
            f"maxLifetime {lifecycle.max_lifetime_s} is above the platform's {MAX_LIFETIME_S} s "
            "(constants.MAX_LIFETIME_S); DeployConfig refuses this too"
        )
    if lifecycle.idle_timeout_s > lifecycle.max_lifetime_s:
        raise ValueError(
            f"idleRuntimeSessionTimeout {lifecycle.idle_timeout_s} is above maxLifetime "
            f"{lifecycle.max_lifetime_s}"
        )
    return {
        "idleRuntimeSessionTimeout": lifecycle.idle_timeout_s,
        "maxLifetime": lifecycle.max_lifetime_s,
    }


def _filesystem_configurations(
    runtime: str, access_points: Mapping[str, str]
) -> list[dict[str, Any]]:
    return [
        {
            "efsAccessPoint": {
                "accessPointArn": _access_point_arn(spec, access_points),
                "mountPath": spec.mount_path,
            }
        }
        for spec in mounts_for_runtime(runtime)
    ]


def _runtime_body(
    runtime: str,
    config: DeployConfig,
    *,
    image_uri: str,
    role_arn: str,
    access_points: Mapping[str, str],
    security_group: str,
    client_token: str,
    environment: Mapping[str, str],
) -> dict[str, Any]:
    """What `create_agent_runtime` and `update_agent_runtime` share."""
    _known_runtime(runtime)
    return {
        "agentRuntimeArtifact": {
            "containerConfiguration": {"containerUri": _nonempty(image_uri, "containerUri")}
        },
        "roleArn": _nonempty(role_arn, "roleArn"),
        "protocolConfiguration": {"serverProtocol": SERVER_PROTOCOL},
        "networkConfiguration": {
            "networkMode": NETWORK_MODE,
            "networkModeConfig": {
                "subnets": list(config.subnets),
                "securityGroups": [_nonempty(security_group, "securityGroups")],
            },
        },
        "filesystemConfigurations": _filesystem_configurations(runtime, access_points),
        "lifecycleConfiguration": _lifecycle_configuration(config),
        "environmentVariables": _check_environment(environment),
        "clientToken": _client_token(client_token),
    }


def create_runtime_params(
    runtime: str,
    config: DeployConfig,
    *,
    image_uri: str,
    role_arn: str,
    access_points: Mapping[str, str],
    security_group: str,
    client_token: str,
    environment: Mapping[str, str],
) -> dict[str, Any]:
    """`create_agent_runtime` for one of the five: `RUNTIME_NAMES[runtime]`, the image, the role,
    HTTP, VPC mode on the configured subnets and the runtime security group, the access points
    `mounts_for_runtime` names (two for a role runtime, three for the orchestrator), the lifecycle
    under `MAX_LIFETIME_S`, the environment (`runtime_environment`), the tags, a client token of at
    least 33 characters."""
    body = _runtime_body(
        runtime,
        config,
        image_uri=image_uri,
        role_arn=role_arn,
        access_points=access_points,
        security_group=security_group,
        client_token=client_token,
        environment=environment,
    )
    params: dict[str, Any] = {"agentRuntimeName": RUNTIME_NAMES[runtime], **body}
    if config.tags:
        params["tags"] = dict(config.tags)
    return params


def update_runtime_params(
    runtime: str,
    config: DeployConfig,
    *,
    runtime_id: str,
    image_uri: str,
    role_arn: str,
    access_points: Mapping[str, str],
    security_group: str,
    client_token: str,
    environment: Mapping[str, str],
) -> dict[str, Any]:
    """`update_agent_runtime`: the same body keyed by `agentRuntimeId` - the API takes neither the
    name nor tags on an update."""
    body = _runtime_body(
        runtime,
        config,
        image_uri=image_uri,
        role_arn=role_arn,
        access_points=access_points,
        security_group=security_group,
        client_token=client_token,
        environment=environment,
    )
    return {"agentRuntimeId": _nonempty(runtime_id, "agentRuntimeId"), **body}


def endpoint_params(
    runtime_id: str,
    name: str = DEFAULT_ENDPOINT_NAME,
    version: int | None = None,
    *,
    client_token: str | None = None,
) -> dict[str, Any]:
    """`create_agent_runtime_endpoint`: `live` (or `name`) on `runtime_id`, pinned to `version` when
    given (else the runtime's latest)."""
    params: dict[str, Any] = {
        "agentRuntimeId": _nonempty(runtime_id, "agentRuntimeId"),
        "name": _name(name, "endpoint name"),
    }
    if version is not None:
        params["agentRuntimeVersion"] = _version(version)
    if client_token is not None:
        params["clientToken"] = _client_token(client_token)
    return params


def update_endpoint_params(
    runtime_id: str, name: str, version: int, *, client_token: str | None = None
) -> dict[str, Any]:
    """`update_agent_runtime_endpoint`: re-point endpoint `name` of `runtime_id` at `version` - what
    `update` does after a new image and `rollback` does back."""
    params: dict[str, Any] = {
        "agentRuntimeId": _nonempty(runtime_id, "agentRuntimeId"),
        "endpointName": _name(name, "endpoint name"),
        "agentRuntimeVersion": _version(version),
    }
    if client_token is not None:
        params["clientToken"] = _client_token(client_token)
    return params
