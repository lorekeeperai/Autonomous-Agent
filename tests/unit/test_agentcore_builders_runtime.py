"""The AgentCore deploy: the
runtime-side parameter builders - IAM trust and execution policies, the memory resource, CloudWatch
Transaction Search, the allow-listed runtime environment, the five runtimes and their endpoints.

Every builder is pure: no boto3 import, no I/O, a JSON-serialisable dict out. Where the botocore model
in `.venv` knows the operation (`bedrock-agentcore-control`: `CreateAgentRuntime`, `UpdateAgentRuntime`,
`CreateMemory`, `CreateAgentRuntimeEndpoint`, `UpdateAgentRuntimeEndpoint`; `xray` and `logs` for
Transaction Search) the dict is validated against its input shape - `botocore.validate` checks types,
required members and minimum lengths, so the regex patterns the model carries are asserted here too.
"""

from __future__ import annotations

import ast
import dataclasses
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import botocore.session
import botocore.validate
import pytest

from autonomous_agent import containers
from autonomous_agent.containers import CREDENTIAL_KEYS
from autonomous_agent.credentials import STORE_CREDENTIAL_KEYS
from autonomous_agent.model_probe import MODEL_PROBE_ACTIONS
from extensions.agentcore import builders_runtime, builders_storage, constants, memory
from extensions.agentcore.builders_runtime import (
    create_runtime_params,
    endpoint_params,
    memory_params,
    runtime_environment,
    runtime_policy,
    transaction_search_params,
    trust_policy,
    update_endpoint_params,
    update_runtime_params,
)
from extensions.agentcore.constants import (
    BACKEND_AGENTCORE,
    MAX_LIFETIME_S,
    OTEL_ENV,
    RUNTIME_NAMES,
    RUNTIMES,
    runtime_arn_env,
)
from extensions.agentcore.deploy_config import DeployConfig, Lifecycle
from extensions.agentcore.efs import CONFIG_ADMIN_ROOT, CONFIG_ROOT, EFS_ROOT

ROOT = Path(__file__).resolve().parents[2]
MODULE = ROOT / "extensions" / "agentcore" / "builders_runtime.py"

REGION = "us-east-1"
ACCOUNT = "123456789012"
KMS_KEY_ARN = f"arn:aws:kms:{REGION}:{ACCOUNT}:key/12345678-1234-1234-1234-123456789012"
MEMORY_ARN = f"arn:aws:bedrock-agentcore:{REGION}:{ACCOUNT}:memory/aa_memory-abcdefghij"
LOG_GROUP_ARN = f"arn:aws:logs:{REGION}:{ACCOUNT}:log-group:/aws/bedrock-agentcore/runtimes/*"
ROLE_ARN = f"arn:aws:iam::{ACCOUNT}:role/aa-agentcore-business"
SECURITY_GROUP = "sg-0123456789abcdef0"
CLIENT_TOKEN = "-".join(("aa-business-2026-10-25", "0123456789abcdef" * 2))
RUNTIME_ID = "aa_business-0123456789"
ROLE_RUNTIMES = tuple(r for r in RUNTIMES if r != "orchestrator")

#: The API patterns of the botocore model; `botocore.validate` does not check them.
NAME_PATTERN = re.compile(r"^[a-zA-Z][a-zA-Z0-9_]{0,47}$")
CLIENT_TOKEN_PATTERN = re.compile(r"^[a-zA-Z0-9](-*[a-zA-Z0-9]){0,256}$")
MOUNT_PATH_PATTERN = re.compile(r"^/mnt/[a-zA-Z0-9._-]+/?$")
VERSION_PATTERN = re.compile(r"^[1-9][0-9]{0,4}$")

_MODELS = botocore.session.get_session()


def _validate(
    operation: str, params: Mapping[str, Any], service: str = "bedrock-agentcore-control"
) -> None:
    """Raise `ParamValidationError` unless `params` fit the operation's input shape."""
    shape = _MODELS.get_service_model(service).operation_model(operation).input_shape
    botocore.validate.validate_parameters(dict(params), shape)


def _config(**overrides: Any) -> DeployConfig:
    data: dict[str, Any] = {
        "region": REGION,
        "account": ACCOUNT,
        "vpc_id": "vpc-0123456789abcdef0",
        "subnets": ["subnet-0123456789abcdef0", "subnet-0123456789abcdef1"],
        "ecr_prefix": "aa",
        "image_tag": "2026-10-abc1234",
        "store": {"LOREKEEPER_S3_KB_BUCKET": "kb-bucket", "LOREKEEPER_AWS_REGION": REGION},
        "model_ids": ["us.anthropic.claude-fable-5-1"],
        "tags": {"project": "autonomous-agent"},
    }
    data.update(overrides)
    return DeployConfig.from_mapping(data, source="test.toml")


def _access_point_arns() -> dict[str, str]:
    """One fake access-point ARN per `builders_storage.ACCESS_POINTS` spec, keyed by its name."""
    return {
        spec.name: f"arn:aws:elasticfilesystem:{REGION}:{ACCOUNT}:access-point/fsap-{i:017x}"
        for i, spec in enumerate(builders_storage.ACCESS_POINTS, start=1)
    }


def _runtime_arns() -> dict[str, str]:
    return {
        runtime: f"arn:aws:bedrock-agentcore:{REGION}:{ACCOUNT}:runtime/{RUNTIME_NAMES[runtime]}-0123456789"
        for runtime in RUNTIMES
    }


def _policy_for(runtime: str, config: DeployConfig | None = None) -> dict[str, Any]:
    config = config or _config()
    return runtime_policy(
        runtime,
        config,
        access_point_arns=_access_point_arns(),
        memory_arn=MEMORY_ARN,
        runtime_arns=_runtime_arns() if runtime == "orchestrator" else None,
        log_group_arn=LOG_GROUP_ARN,
    )


def _as_list(value: Any) -> list[Any]:
    return list(value) if isinstance(value, list) else [value]


def _statements(policy: Mapping[str, Any]) -> list[dict[str, Any]]:
    assert policy["Version"] == "2012-10-17"
    statements = policy["Statement"]
    assert isinstance(statements, list) and statements
    return statements


def _with_action(policy: Mapping[str, Any], action: str) -> list[dict[str, Any]]:
    return [s for s in _statements(policy) if action in _as_list(s["Action"])]


def _efs_statements(policy: Mapping[str, Any], access_point_arn: str) -> list[dict[str, Any]]:
    """The statements whose `elasticfilesystem:AccessPointArn` condition names `access_point_arn`."""
    out = []
    for statement in _statements(policy):
        condition = statement.get("Condition", {})
        for operator_values in condition.values():
            if access_point_arn in _as_list(
                operator_values.get("elasticfilesystem:AccessPointArn", [])
            ):
                out.append(statement)
    return out


def _mentions(document: Mapping[str, Any], needle: str) -> bool:
    return needle in json.dumps(document)


def _env(runtime: str, **kwargs: Any) -> dict[str, str]:
    config = kwargs.pop("config", None) or _config()
    if runtime == "orchestrator" and "runtime_arns" not in kwargs:
        kwargs["runtime_arns"] = _runtime_arns()
    return runtime_environment(runtime, config, memory_id="aa_memory-abcdefghij", **kwargs)


def _create(runtime: str, **overrides: Any) -> dict[str, Any]:
    config = overrides.pop("config", None) or _config()
    kwargs: dict[str, Any] = {
        "image_uri": config.image_uri(runtime),
        "role_arn": ROLE_ARN,
        "access_points": _access_point_arns(),
        "security_group": SECURITY_GROUP,
        "client_token": CLIENT_TOKEN,
        "environment": _env(runtime, config=config),
    }
    kwargs.update(overrides)
    return create_runtime_params(runtime, config, **kwargs)


# ---------------------------------------------------------------------------------------------------
# Purity
# ---------------------------------------------------------------------------------------------------


#: `Namespace` in the bedrock-agentcore-control model.
NAMESPACE_PATTERN = re.compile(r"[a-zA-Z0-9\-_\/]*(\{[a-zA-Z][a-zA-Z0-9]*\}[a-zA-Z0-9\-_\/]*)*")


def test_exit_criteria_summary_namespace_with_sessionid() -> None:
    """A summary namespace carries `{sessionId}`."""
    params = memory_params(_config())
    _validate("CreateMemory", params)
    by_kind = {next(iter(s)): next(iter(s.values())) for s in params["memoryStrategies"]}
    (summary_namespace,) = by_kind["summaryMemoryStrategy"]["namespaces"]
    (semantic_namespace,) = by_kind["semanticMemoryStrategy"]["namespaces"]
    assert "{sessionId}" in summary_namespace and "{actorId}" in summary_namespace
    assert "{sessionId}" not in semantic_namespace and "{actorId}" in semantic_namespace
    assert NAMESPACE_PATTERN.fullmatch(summary_namespace)
    assert NAMESPACE_PATTERN.fullmatch(semantic_namespace)
    from extensions.agentcore.memory import namespace_for

    assert namespace_for("inv-1", "business") == "/aa/inv-1/business/semantic"
    assert (
        namespace_for("inv-1", "business", kind="summary", session_id="launch1")
        == "/aa/inv-1/business/launch1/summary"
    )


def test_module_is_pure() -> None:
    """No boto3/botocore import, no file I/O: the builders return dicts the deploy hands to boto3."""
    tree = ast.parse(MODULE.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert not imported & {"boto3", "botocore", "bedrock_agentcore", "strands"}, sorted(imported)
    calls = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "open" not in calls and "print" not in calls
    assert builders_runtime.MEMORY_NAMESPACE_ROOT == memory.NAMESPACE_ROOT


# ---------------------------------------------------------------------------------------------------
# IAM
# ---------------------------------------------------------------------------------------------------


#: What the service asks of the execution role before it creates a runtime with EFS mounts
#: ("Ensure the role has elasticfilesystem:DescribeAccessPoints and
#: elasticfilesystem:DescribeMountTargets").
EFS_DESCRIBE_ACTIONS = {
    "elasticfilesystem:DescribeAccessPoints",
    "elasticfilesystem:DescribeMountTargets",
}


def test_exit_criteria_efs_describe_permissions_on_the_execution_roles() -> None:
    """The execution roles carry the two EFS describe permissions."""
    arns = _access_point_arns()
    for runtime in RUNTIMES:
        policy = _policy_for(runtime)
        describes = [
            s for s in _statements(policy) if EFS_DESCRIBE_ACTIONS & set(_as_list(s["Action"]))
        ]
        assert len(describes) == 1, runtime
        (describe,) = describes
        assert set(_as_list(describe["Action"])) == EFS_DESCRIBE_ACTIONS
        assert _as_list(describe["Resource"]) == [
            "*"
        ], "AA-336: the service checks with no resource"
        # The mount statements are conditioned, and write only on the shared one.
        (shared,) = _efs_statements(policy, arns["aa-shared"])
        assert "elasticfilesystem:ClientWrite" in _as_list(shared["Action"])
        if runtime != "orchestrator":  # the orchestrator mounts the admin view instead
            (config_statement,) = _efs_statements(policy, arns[f"aa-config-{runtime}"])
            assert _as_list(config_statement["Action"]) == ["elasticfilesystem:ClientMount"]


def test_exit_criteria_efs_describe_on_any_resource() -> None:
    """The two EFS describe actions are granted on any resource."""
    arns = _access_point_arns()
    for runtime in RUNTIMES:
        policy = _policy_for(runtime)
        (describe,) = [s for s in _statements(policy) if s.get("Sid") == "EfsDescribe"]
        assert set(_as_list(describe["Action"])) == EFS_DESCRIBE_ACTIONS
        assert _as_list(describe["Resource"]) == ["*"] and "Condition" not in describe
        for statement in _statements(policy):
            actions = _as_list(statement["Action"])
            if any(a.startswith("elasticfilesystem:Client") for a in actions):
                assert "*" not in _as_list(statement["Resource"]), runtime
                assert "elasticfilesystem:AccessPointArn" in json.dumps(statement["Condition"])
        (shared,) = _efs_statements(policy, arns["aa-shared"])
        assert "elasticfilesystem:ClientWrite" in _as_list(shared["Action"])


def test_trust_policy_pins_the_source() -> None:
    policy = trust_policy(ACCOUNT, REGION)
    json.dumps(policy)
    (statement,) = _statements(policy)
    assert statement["Effect"] == "Allow"
    assert statement["Principal"] == {"Service": "bedrock-agentcore.amazonaws.com"}
    assert _as_list(statement["Action"]) == ["sts:AssumeRole"]
    condition = statement["Condition"]
    assert condition["StringEquals"] == {"aws:SourceAccount": ACCOUNT}
    assert condition["ArnLike"] == {
        "aws:SourceArn": f"arn:aws:bedrock-agentcore:{REGION}:{ACCOUNT}:*"
    }
    with pytest.raises(ValueError, match="account"):
        trust_policy("12345", REGION)
    with pytest.raises(ValueError, match="region"):
        trust_policy(ACCOUNT, "")


def test_role_policy_names_the_access_points_and_omits_client_write_on_config() -> None:
    arns = _access_point_arns()
    runtime_arns = _runtime_arns()
    orchestrator_only = {
        "bedrock-agentcore:InvokeAgentRuntime",
        "bedrock-agentcore:InvokeAgentRuntimeCommand",
        "bedrock-agentcore:StopRuntimeSession",
        "bedrock-agentcore:GetAgentRuntimeEndpoint",
        "bedrock-agentcore:GetAgentRuntime",
        "bedrock-agentcore:GetMemory",
    }
    for runtime in RUNTIMES:
        policy = _policy_for(runtime)
        json.dumps(policy)
        # The shared access point: mount and write, conditioned on its ARN and nothing broader.
        (shared,) = _efs_statements(policy, arns["aa-shared"])
        assert set(_as_list(shared["Action"])) == {
            "elasticfilesystem:ClientMount",
            "elasticfilesystem:ClientWrite",
        }, runtime
        assert shared["Effect"] == "Allow"
        if runtime == "orchestrator":
            # The orchestrator mounts two access points - the shared tree and
            # the admin view - so its own type's reader access point is not granted.
            assert _efs_statements(policy, arns["aa-config-orchestrator"]) == []
        else:
            # The type's own configuration access point: mount only.
            (config_statement,) = _efs_statements(policy, arns[f"aa-config-{runtime}"])
            assert _as_list(config_statement["Action"]) == [
                "elasticfilesystem:ClientMount"
            ], runtime
        # Never another type's configuration directory.
        for other in RUNTIMES:
            if other != runtime:
                assert not _mentions(policy, arns[f"aa-config-{other}"]), (runtime, other)
        # Every EFS data-plane statement is conditioned on an access point: no bare mount grant.
        for statement in _statements(policy):
            if any(a.startswith("elasticfilesystem:Client") for a in _as_list(statement["Action"])):
                assert "elasticfilesystem:AccessPointArn" in json.dumps(
                    statement["Condition"]
                ), runtime
        # CreateAgentRuntime resolves the mounted access points under the execution role, so the
        # two describe actions ride along, without the (inapplicable) access-point condition.
        (describe,) = [s for s in _statements(policy) if s.get("Sid") == "EfsDescribe"]
        assert set(_as_list(describe["Action"])) == EFS_DESCRIBE_ACTIONS, runtime
        # On `*`: the service's pre-check evaluates the two actions with no resource, so a grant
        # scoped to the account's file systems and access points is refused at CreateAgentRuntime.
        assert _as_list(describe["Resource"]) == ["*"], runtime
        assert "Condition" not in describe
        for statement in _statements(policy):
            if any(a.startswith("elasticfilesystem:Client") for a in _as_list(statement["Action"])):
                assert "*" not in _as_list(statement["Resource"]), runtime
        # Bedrock invoke on the configured model ids: the inference profile and the foundation model.
        # `InvokeModel` is also in the store-embedding statement, which holds
        # the store's model and not the streaming action.
        invoke = [
            s for s in _with_action(policy, "bedrock:InvokeModel") if s["Sid"] != "StoreEmbedding"
        ]
        assert invoke and invoke == _with_action(policy, "bedrock:InvokeModelWithResponseStream")
        resources = {r for s in invoke for r in _as_list(s["Resource"])}
        assert (
            f"arn:aws:bedrock:{REGION}:{ACCOUNT}:inference-profile/us.anthropic.claude-fable-5-1"
            in resources
        )
        assert "arn:aws:bedrock:*::foundation-model/anthropic.claude-fable-5-1" in resources
        assert "*" not in resources
        # ECR pull on this runtime's repository, the token on `*` as the API requires.
        (token,) = _with_action(policy, "ecr:GetAuthorizationToken")
        assert _as_list(token["Resource"]) == ["*"]
        (pull,) = _with_action(policy, "ecr:BatchGetImage")
        assert "ecr:GetDownloadUrlForLayer" in _as_list(pull["Action"])
        assert _as_list(pull["Resource"]) == [
            f"arn:aws:ecr:{REGION}:{ACCOUNT}:repository/aa/aa-agentcore-{runtime}"
        ]
        # Logs, X-Ray and metrics for the instrumented process.
        assert _with_action(policy, "logs:CreateLogGroup")
        (put_events,) = _with_action(policy, "logs:PutLogEvents")
        assert all(LOG_GROUP_ARN in r for r in _as_list(put_events["Resource"]))
        assert _with_action(policy, "logs:CreateLogStream")
        (xray,) = _with_action(policy, "xray:PutTraceSegments")
        assert "xray:PutTelemetryRecords" in _as_list(xray["Action"])
        (metrics,) = _with_action(policy, "cloudwatch:PutMetricData")
        assert metrics["Condition"] == {
            "StringEquals": {"cloudwatch:namespace": "bedrock-agentcore"}
        }
        # Memory: the four data-plane actions on the one memory resource.
        (mem,) = _with_action(policy, "bedrock-agentcore:CreateEvent")
        assert set(_as_list(mem["Action"])) == {
            "bedrock-agentcore:CreateEvent",
            "bedrock-agentcore:GetEvent",
            "bedrock-agentcore:ListEvents",
            "bedrock-agentcore:RetrieveMemoryRecords",
        }
        assert _as_list(mem["Resource"]) == [MEMORY_ARN]
        # The store: read on the configured bucket only; no vector bucket, no s3vectors.
        (get_object,) = _with_action(policy, "s3:GetObject")
        assert _as_list(get_object["Resource"]) == ["arn:aws:s3:::kb-bucket/*"]
        (list_bucket,) = _with_action(policy, "s3:ListBucket")
        assert _as_list(list_bucket["Resource"]) == ["arn:aws:s3:::kb-bucket"]
        assert not _mentions(policy, "s3vectors")
        # Nothing is ever granted on every resource except the two actions the APIs require it for.
        for statement in _statements(policy):
            if "*" in _as_list(statement["Resource"]):
                assert set(_as_list(statement["Action"])) <= {
                    "ecr:GetAuthorizationToken",
                    "xray:PutTraceSegments",
                    "xray:PutTelemetryRecords",
                    "xray:GetSamplingRules",
                    "xray:GetSamplingTargets",
                    "cloudwatch:PutMetricData",
                    # CreateAgentRuntime's check needs these two on `*`.
                    *EFS_DESCRIBE_ACTIONS,
                    # The model probe's two listings take no resource
                    # (orchestrator only - `test_aa671_model_probe_on_agentcore.py`).
                    *MODEL_PROBE_ACTIONS,
                }, (runtime, statement)
        # The orchestrator's extras, and only the orchestrator's.
        present = {
            a for s in _statements(policy) for a in _as_list(s["Action"])
        } & orchestrator_only
        if runtime == "orchestrator":
            assert present == orchestrator_only
            (invoke_rt,) = _with_action(policy, "bedrock-agentcore:InvokeAgentRuntime")
            assert "bedrock-agentcore:StopRuntimeSession" in _as_list(invoke_rt["Action"])
            resources = set(_as_list(invoke_rt["Resource"]))
            for arn in runtime_arns.values():
                assert arn in resources and f"{arn}/runtime-endpoint/*" in resources
            (admin,) = _efs_statements(policy, arns["aa-config-admin"])
            assert set(_as_list(admin["Action"])) == {
                "elasticfilesystem:ClientMount",
                "elasticfilesystem:ClientWrite",
            }
            (get_memory,) = _with_action(policy, "bedrock-agentcore:GetMemory")
            assert MEMORY_ARN in _as_list(get_memory["Resource"])
        else:
            assert not present, (runtime, present)
            assert not _mentions(policy, arns["aa-config-admin"]), runtime
            assert not _mentions(policy, "runtime-endpoint"), runtime
    # The vector bucket adds the s3vectors query actions on it, and the S3 read covers both buckets.
    with_vectors = _policy_for(
        "developer",
        _config(
            store={
                "LOREKEEPER_S3_KB_BUCKET": "kb-bucket",
                "LOREKEEPER_S3_VECTOR_BUCKET": "vector-bucket",
            }
        ),
    )
    (vectors,) = _with_action(with_vectors, "s3vectors:QueryVectors")
    assert all(
        r.startswith(f"arn:aws:s3vectors:{REGION}:{ACCOUNT}:bucket/vector-bucket")
        for r in _as_list(vectors["Resource"])
    )
    assert all(a.startswith("s3vectors:") for a in _as_list(vectors["Action"]))
    (get_object,) = _with_action(with_vectors, "s3:GetObject")
    assert set(_as_list(get_object["Resource"])) == {
        "arn:aws:s3:::kb-bucket/*",
        "arn:aws:s3:::vector-bucket/*",
    }
    # Refusals: the runtime ARNs belong to the orchestrator alone, and it cannot do without them.
    with pytest.raises(ValueError, match="runtime_arns"):
        runtime_policy(
            "developer",
            _config(),
            access_point_arns=arns,
            memory_arn=MEMORY_ARN,
            runtime_arns=runtime_arns,
            log_group_arn=LOG_GROUP_ARN,
        )
    with pytest.raises(ValueError, match="runtime_arns"):
        runtime_policy(
            "orchestrator",
            _config(),
            access_point_arns=arns,
            memory_arn=MEMORY_ARN,
            log_group_arn=LOG_GROUP_ARN,
        )
    with pytest.raises(ValueError, match="aa-config-developer"):
        runtime_policy(
            "developer",
            _config(),
            access_point_arns={"aa-shared": arns["aa-shared"]},
            memory_arn=MEMORY_ARN,
            log_group_arn=LOG_GROUP_ARN,
        )
    with pytest.raises(ValueError, match="unknown runtime"):
        _policy_for("executer")


# ---------------------------------------------------------------------------------------------------
# Memory and Transaction Search
# ---------------------------------------------------------------------------------------------------


def test_memory_and_transaction_search_params() -> None:
    params = memory_params(_config())
    json.dumps(params)
    _validate("CreateMemory", params)
    assert params["name"] == "aa_memory" and NAME_PATTERN.match(params["name"])
    assert params["eventExpiryDuration"] == 30
    assert "encryptionKeyArn" not in params
    assert params["tags"] == {"project": "autonomous-agent"}
    strategies = params["memoryStrategies"]
    assert len(strategies) == 2
    (semantic,) = [s["semanticMemoryStrategy"] for s in strategies if "semanticMemoryStrategy" in s]
    (summary,) = [s["summaryMemoryStrategy"] for s in strategies if "summaryMemoryStrategy" in s]
    assert semantic["namespaces"] == ["/aa/{actorId}/semantic"]
    # A SUMMARIZATION namespace must carry {sessionId} - the service refuses
    # `/aa/{actorId}/summary` at CreateMemory.
    assert summary["namespaces"] == ["/aa/{actorId}/{sessionId}/summary"]
    for namespace in (*semantic["namespaces"], *summary["namespaces"]):
        assert NAMESPACE_PATTERN.fullmatch(namespace), namespace
    assert NAME_PATTERN.match(semantic["name"]) and NAME_PATTERN.match(summary["name"])
    assert semantic["name"] != summary["name"]
    # KMS only when configured; the expiry follows the file.
    encrypted = memory_params(_config(kms_key_arn=KMS_KEY_ARN, memory_expiry_days=7))
    _validate("CreateMemory", encrypted)
    assert encrypted["encryptionKeyArn"] == KMS_KEY_ARN
    assert encrypted["eventExpiryDuration"] == 7
    # An optional client token rides through for an idempotent `apply`.
    assert memory_params(_config(), client_token=CLIENT_TOKEN)["clientToken"] == CLIENT_TOKEN
    assert "clientToken" not in params

    search = transaction_search_params(_config())
    json.dumps(search)
    assert set(search) == {
        "put_resource_policy",
        "update_trace_segment_destination",
        "update_indexing_rule",
    }
    _validate("UpdateTraceSegmentDestination", search["update_trace_segment_destination"], "xray")
    _validate("UpdateIndexingRule", search["update_indexing_rule"], "xray")
    _validate("PutResourcePolicy", search["put_resource_policy"], "logs")
    assert search["update_trace_segment_destination"] == {"Destination": "CloudWatchLogs"}
    rule = search["update_indexing_rule"]
    assert rule["Name"] == "Default"
    assert 0 < rule["Rule"]["Probabilistic"]["DesiredSamplingPercentage"] <= 100
    resource_policy = search["put_resource_policy"]
    assert resource_policy["policyName"]
    document = json.loads(resource_policy["policyDocument"])
    (statement,) = _statements(document)
    assert statement["Principal"] == {"Service": "xray.amazonaws.com"}
    assert _as_list(statement["Action"]) == ["logs:PutLogEvents"]
    resources = _as_list(statement["Resource"])
    assert f"arn:aws:logs:{REGION}:{ACCOUNT}:log-group:aws/spans:*" in resources
    assert f"arn:aws:logs:{REGION}:{ACCOUNT}:log-group:/aws/application-signals/data:*" in resources
    assert statement["Condition"]["StringEquals"] == {"aws:SourceAccount": ACCOUNT}
    assert statement["Condition"]["ArnLike"] == {
        "aws:SourceArn": f"arn:aws:xray:{REGION}:{ACCOUNT}:*"
    }


# ---------------------------------------------------------------------------------------------------
# The runtime environment
# ---------------------------------------------------------------------------------------------------


def test_runtime_environment_is_allow_listed_and_never_a_credential() -> None:
    config = _config()
    fixed = containers.agent_env(region=REGION)
    for runtime in RUNTIMES:
        env = _env(runtime, config=config)
        assert len(env) <= 50
        assert all(isinstance(k, str) and isinstance(v, str) and v for k, v in env.items())
        # `agent_env`'s fixed keys as the images' values.
        for key in (
            "HOME",
            "PATH",
            "LANG",
            "JAVA_HOME",
            "LOREKEEPER_PYTHON",
            "UV_CACHE_DIR",
            "AWS_REGION",
        ):
            assert env[key] == fixed[key], (runtime, key)
        # The store keys, the OTEL variables, the backend switch, the region, the memory id.
        for key, value in config.store.items():
            assert env[key] == value
        for key, value in OTEL_ENV.items():
            assert env[key] == value
        assert env["AA_AGENT_BACKEND"] == BACKEND_AGENTCORE
        assert env[constants.REGION_ENV] == REGION
        assert env[constants.MEMORY_ID_ENV] == "aa_memory-abcdefghij"
        # Never a credential or the host's profile.
        forbidden = CREDENTIAL_KEYS | STORE_CREDENTIAL_KEYS | {"LOREKEEPER_AWS_PROFILE"}
        assert not forbidden & set(env), runtime
        # The orchestrator carries the five ARNs and the lifetime; a role runtime none of them.
        arn_keys = {runtime_arn_env(r) for r in RUNTIMES}
        if runtime == "orchestrator":
            assert arn_keys <= set(env)
            for other, arn in _runtime_arns().items():
                assert env[runtime_arn_env(other)] == arn
            assert env[constants.MAX_LIFETIME_ENV] == str(config.lifecycle.max_lifetime_s)
        else:
            assert not arn_keys & set(env), runtime
            assert constants.MAX_LIFETIME_ENV not in env, runtime
    # Without a memory id (the first `apply`, before the memory exists) the key is simply absent.
    assert constants.MEMORY_ID_ENV not in runtime_environment("business", config)
    # Refusals: a credential key or the host's profile in the store mapping, a role runtime handed
    # the ARNs, the orchestrator without them, an unknown runtime.
    for key in ("AWS_ACCESS_KEY_ID", "LOREKEEPER_AWS_SECRET_ACCESS_KEY", "LOREKEEPER_AWS_PROFILE"):
        poisoned = dataclasses.replace(config, store={**config.store, key: "x"})
        with pytest.raises(ValueError, match=key):
            runtime_environment("developer", poisoned)
    with pytest.raises(ValueError, match="runtime_arns"):
        runtime_environment("developer", config, runtime_arns=_runtime_arns())
    with pytest.raises(ValueError, match="runtime_arns"):
        runtime_environment("orchestrator", config)
    with pytest.raises(ValueError, match="runtime_arns"):
        runtime_environment("orchestrator", config, runtime_arns={"business": "arn:x"})
    with pytest.raises(ValueError, match="unknown runtime"):
        runtime_environment("executer", config)


# ---------------------------------------------------------------------------------------------------
# Runtimes and endpoints
# ---------------------------------------------------------------------------------------------------


def test_create_runtime_params_shape() -> None:
    config = _config()
    arns = _access_point_arns()
    for runtime in RUNTIMES:
        params = _create(runtime, config=config)
        json.dumps(params)
        _validate("CreateAgentRuntime", params)
        assert params["agentRuntimeName"] == RUNTIME_NAMES[runtime]
        assert NAME_PATTERN.match(params["agentRuntimeName"])
        assert params["agentRuntimeArtifact"] == {
            "containerConfiguration": {"containerUri": config.image_uri(runtime)}
        }
        assert params["roleArn"] == ROLE_ARN
        assert params["protocolConfiguration"] == {"serverProtocol": "HTTP"}
        assert params["networkConfiguration"] == {
            "networkMode": "VPC",
            "networkModeConfig": {
                "subnets": list(config.subnets),
                "securityGroups": [SECURITY_GROUP],
            },
        }
        assert params["lifecycleConfiguration"] == {
            "idleRuntimeSessionTimeout": config.lifecycle.idle_timeout_s,
            "maxLifetime": config.lifecycle.max_lifetime_s,
        }
        assert params["lifecycleConfiguration"]["maxLifetime"] <= MAX_LIFETIME_S
        assert params["environmentVariables"] == _env(runtime, config=config)
        assert len(params["environmentVariables"]) <= 50
        assert params["tags"] == {"project": "autonomous-agent"}
        assert len(params["clientToken"]) >= 33 and CLIENT_TOKEN_PATTERN.match(
            params["clientToken"]
        )
        # The filesystem configurations: shared + own config, the orchestrator also admin.
        mounts = params["filesystemConfigurations"]
        by_path = {
            m["efsAccessPoint"]["mountPath"]: m["efsAccessPoint"]["accessPointArn"] for m in mounts
        }
        assert all(set(m) == {"efsAccessPoint"} for m in mounts)
        assert all(MOUNT_PATH_PATTERN.match(path) for path in by_path)
        assert by_path[EFS_ROOT] == arns["aa-shared"]
        assert len(mounts) == 2, "two EFS access points per runtime (AA-337)"
        if runtime == "orchestrator":
            assert by_path[CONFIG_ADMIN_ROOT] == arns["aa-config-admin"]
            assert CONFIG_ROOT not in by_path
        else:
            assert by_path[CONFIG_ROOT] == arns[f"aa-config-{runtime}"]
            assert CONFIG_ADMIN_ROOT not in by_path
        for other in RUNTIMES:
            if other != runtime:
                assert arns[f"aa-config-{other}"] not in by_path.values()
        # The update body: the same, keyed by id, without the name and the tags the API rejects.
        update = update_runtime_params(
            runtime, config, runtime_id=RUNTIME_ID, **_create_kwargs(runtime, config)
        )
        _validate("UpdateAgentRuntime", update)
        assert update["agentRuntimeId"] == RUNTIME_ID
        assert "agentRuntimeName" not in update and "tags" not in update
        for key in (
            "agentRuntimeArtifact",
            "roleArn",
            "protocolConfiguration",
            "networkConfiguration",
            "lifecycleConfiguration",
            "environmentVariables",
            "filesystemConfigurations",
            "clientToken",
        ):
            assert update[key] == params[key], (runtime, key)
    # No tags configured: the key is absent rather than an empty map.
    assert "tags" not in _create("business", config=_config(tags={}))
    # Refusals.
    above = dataclasses.replace(
        config, lifecycle=Lifecycle(idle_timeout_s=900, max_lifetime_s=MAX_LIFETIME_S + 1)
    )
    with pytest.raises(ValueError, match="maxLifetime"):
        _create("business", config=above)
    too_short, spaced = "short-token", "bad token with spaces padded to thirty-three chars!"
    with pytest.raises(ValueError, match="clientToken"):
        _create("business", client_token=too_short)
    with pytest.raises(ValueError, match="clientToken"):
        _create("business", client_token=spaced)
    with pytest.raises(ValueError, match="aa-config-business"):
        _create("business", access_points={"aa-shared": arns["aa-shared"]})
    with pytest.raises(ValueError, match="environmentVariables"):
        _create("business", environment={f"AA_KEY_{i}": "v" for i in range(51)})
    with pytest.raises(ValueError, match="AWS_SECRET_ACCESS_KEY"):
        _create("business", environment={**_env("business"), "AWS_SECRET_ACCESS_KEY": "x"})
    with pytest.raises(ValueError, match="unknown runtime"):
        _create("executer")
    with pytest.raises(ValueError, match="agentRuntimeId"):
        update_runtime_params(
            "business", config, runtime_id="", **_create_kwargs("business", config)
        )


def _create_kwargs(runtime: str, config: DeployConfig) -> dict[str, Any]:
    return {
        "image_uri": config.image_uri(runtime),
        "role_arn": ROLE_ARN,
        "access_points": _access_point_arns(),
        "security_group": SECURITY_GROUP,
        "client_token": CLIENT_TOKEN,
        "environment": _env(runtime, config=config),
    }


def test_endpoint_params() -> None:
    live = endpoint_params(RUNTIME_ID)
    json.dumps(live)
    _validate("CreateAgentRuntimeEndpoint", live)
    assert live == {"agentRuntimeId": RUNTIME_ID, "name": "live"}
    pinned = endpoint_params(RUNTIME_ID, name="live", version=3, client_token=CLIENT_TOKEN)
    _validate("CreateAgentRuntimeEndpoint", pinned)
    assert pinned["agentRuntimeVersion"] == "3" and VERSION_PATTERN.match(
        pinned["agentRuntimeVersion"]
    )
    assert pinned["clientToken"] == CLIENT_TOKEN
    assert endpoint_params(RUNTIME_ID, name="canary")["name"] == "canary"

    update = update_endpoint_params(RUNTIME_ID, "live", 2)
    json.dumps(update)
    _validate("UpdateAgentRuntimeEndpoint", update)
    assert update == {
        "agentRuntimeId": RUNTIME_ID,
        "endpointName": "live",
        "agentRuntimeVersion": "2",
    }
    assert (
        update_endpoint_params(RUNTIME_ID, "live", 2, client_token=CLIENT_TOKEN)["clientToken"]
        == CLIENT_TOKEN
    )

    for bad_version in (0, -1, 100_000):
        with pytest.raises(ValueError, match="version"):
            endpoint_params(RUNTIME_ID, version=bad_version)
        with pytest.raises(ValueError, match="version"):
            update_endpoint_params(RUNTIME_ID, "live", bad_version)
    with pytest.raises(ValueError, match="name"):
        endpoint_params(RUNTIME_ID, name="live-endpoint")
    with pytest.raises(ValueError, match="agentRuntimeId"):
        endpoint_params("")
