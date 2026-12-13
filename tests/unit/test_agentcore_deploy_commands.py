"""The deploy
commands - `plan`, `apply`, `update`, `publish-config`, `status`, `rollback`, `destroy` - over fake
clients.

The fakes are tables: every call of every client is recorded as `(client, op, kwargs)` in one shared
log, in order, and answered from a canned account whose ids follow the botocore model's patterns; the
builder, pusher and login seams record into the same log, so the whole sequence `apply` runs is one
list. Where the model knows the operation, the recorded kwargs are validated against its input shape
(`botocore.validate`); no test calls AWS, runs docker or sleeps.
"""

from __future__ import annotations

import base64
import dataclasses
import hashlib
import io
import json
import subprocess
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import botocore.session
import botocore.validate
import pytest

from autonomous_agent import processes
from autonomous_agent.harness.arm_cache import describe_baseline
from extensions.agentcore import deploy, efs, m2_snapshot
from extensions.agentcore.builders_storage import ACCESS_POINTS, REQUIRED_ENDPOINT_SERVICES
from extensions.agentcore.constants import MEMORY_ID_ENV, RUNTIME_NAMES, RUNTIMES, runtime_arn_env
from extensions.agentcore.deploy import (
    IAM_PROPAGATION_S,
    DeployConfigurationError,
    Deployer,
    DeployError,
    build_parser,
    main,
)
from extensions.agentcore.deploy_config import DeployConfig
from extensions.agentcore.deploy_state import DeploymentState
from extensions.agentcore.efs import config_digest
from extensions.agentcore.observability import dashboard_url, insights_query, log_group_for


def _joined(separator: str, *parts: str) -> str:
    """A fixture value assembled from parts, so that no literal has a credential's shape."""
    return separator.join(parts)


REGION = "us-east-1"
ACCOUNT = "123456789012"
REGISTRY = f"{ACCOUNT}.dkr.ecr.{REGION}.amazonaws.com"
FS_ID = "fs-0123456789abcdef0"
SG_RUNTIME = "sg-0123456789abcdef0"
SG_MOUNT_TARGET = "sg-0123456789abcdef1"
MEMORY_ID = "aa_memory-abcdefghij"
MEMORY_ARN = f"arn:aws:bedrock-agentcore:{REGION}:{ACCOUNT}:memory/{MEMORY_ID}"
ECR_PASSWORD = _joined("-", "ecr-password", "that-must-never-be-printed")
ROLE_RUNTIMES = tuple(r for r in RUNTIMES if r != "orchestrator")
SUBCOMMANDS = (
    "plan",
    "apply",
    "update",
    "publish-config",
    "publish-m2-snapshot",
    "status",
    "rollback",
    "destroy",
)

_MODELS = botocore.session.get_session()
_SERVICE_OF = {
    "ecr": "ecr",
    "efs": "efs",
    "ec2": "ec2",
    "iam": "iam",
    "logs": "logs",
    "xray": "xray",
    "sts": "sts",
    "agentcore_control": "bedrock-agentcore-control",
    "agentcore_data": "bedrock-agentcore",
}


def _pascal(op: str) -> str:
    return "".join(part.capitalize() for part in op.split("_"))


def _validate(call: Call) -> None:
    """Raise `ParamValidationError` unless the recorded kwargs fit the operation's input shape."""
    model = _MODELS.get_service_model(_SERVICE_OF[call.client])
    shape = model.operation_model(_pascal(call.op)).input_shape
    botocore.validate.validate_parameters(dict(call.kwargs), shape)


def _config() -> DeployConfig:
    return DeployConfig.from_mapping(
        {
            "region": REGION,
            "account": ACCOUNT,
            "vpc_id": "vpc-0123456789abcdef0",
            "subnets": ["subnet-0123456789abcdef0", "subnet-0123456789abcdef1"],
            "ecr_prefix": "aa",
            "image_tag": "2026-10-abc1234",
            "store": {"LOREKEEPER_S3_KB_BUCKET": "kb-bucket", "LOREKEEPER_AWS_REGION": REGION},
            "model_ids": ["us.anthropic.claude-fable-5-1"],
            "tags": {"project": "autonomous-agent"},
        },
        source="test.toml",
    )


def _write_config(path: Path) -> Path:
    path.write_text(
        "[agentcore.deploy]\n"
        f'region = "{REGION}"\n'
        f'account = "{ACCOUNT}"\n'
        'vpc_id = "vpc-0123456789abcdef0"\n'
        'subnets = ["subnet-0123456789abcdef0", "subnet-0123456789abcdef1"]\n'
        'ecr_prefix = "aa"\n'
        'image_tag = "2026-10-abc1234"\n'
        'model_ids = ["us.anthropic.claude-fable-5-1"]\n'
        "\n[agentcore.deploy.store]\n"
        'LOREKEEPER_S3_KB_BUCKET = "kb-bucket"\n'
        f'LOREKEEPER_AWS_REGION = "{REGION}"\n'
        "\n[agentcore.deploy.tags]\n"
        'project = "autonomous-agent"\n',
        encoding="utf-8",
    )
    return path


# --- the fakes ------------------------------------------------------------------------------------


@dataclasses.dataclass
class Call:
    client: str
    op: str
    kwargs: dict[str, Any]


class _AwsError(Exception):
    """A botocore `ClientError` look-alike: `.response["Error"]["Code"]` is what the deploy reads."""

    def __init__(self, code: str, message: str = "") -> None:
        super().__init__(f"An error occurred ({code}): {message}")
        self.response = {"Error": {"Code": code, "Message": message}}


class FakeClient:
    """One boto3-shaped client: every method records into the account's log and is answered by it."""

    def __init__(self, name: str, account: FakeAccount) -> None:
        self._name = name
        self._account = account

    def __getattr__(self, op: str) -> Any:
        if op.startswith("_"):
            raise AttributeError(op)

        def call(**kwargs: Any) -> Any:
            return self._account.answer(self._name, op, kwargs)

        return call


@dataclasses.dataclass
class FakeClients:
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


class FakeAccount:
    """Canned answers for the nine clients with ids in the model's patterns; a shared ordered log."""

    def __init__(
        self,
        *,
        vpc_endpoints: Sequence[str] | None = None,
        route_tables: Sequence[dict[str, Any]] = (),
        route_tables_error: str | None = None,
        runs: Sequence[str] = (),
        account: str = ACCOUNT,
        published: Path | None = None,
        efs_root: Path | None = None,
        transaction_search_enabled: bool = False,
    ) -> None:
        self.log: list[Call] = []
        # An account that already has Transaction Search answers CloudWatchLogs
        # and refuses the update the way the service does.
        self.transaction_search_enabled = transaction_search_enabled
        self.deleted: set[str] = set()
        self.versions: dict[str, int] = {}
        self.endpoint_versions: dict[tuple[str, str], str] = {}
        self.vpc_endpoints = (
            list(REQUIRED_ENDPOINT_SERVICES(REGION))
            if vpc_endpoints is None
            else list(vpc_endpoints)
        )
        # `ec2.describe_route_tables` answers these tables (none by default:
        # no NAT, so `plan` keeps the endpoint warnings), or raises `route_tables_error`.
        self.route_tables = list(route_tables)
        self.route_tables_error = route_tables_error
        self.runs = list(runs)
        self.account = account
        self.published = published
        # The shared file system the orchestrator's `publish_m2_chunk` and
        # `publish_m2_finish` write to - the real `m2_snapshot` code over a temporary root.
        self.efs_root = efs_root
        self.clients = FakeClients(
            **{name: FakeClient(name, self) for name in _SERVICE_OF},
        )

    # -- helpers the tests read ---------------------------------------------------------------

    def calls(self, client: str | None = None, op: str | None = None) -> list[Call]:
        return [
            c
            for c in self.log
            if (client is None or c.client == client) and (op is None or c.op == op)
        ]

    def first_occurrences(self) -> list[tuple[str, str]]:
        seen: list[tuple[str, str]] = []
        for c in self.log:
            key = (c.client, c.op)
            if key not in seen:
                seen.append(key)
        return seen

    @staticmethod
    def runtime_id(runtime: str) -> str:
        return f"{RUNTIME_NAMES[runtime]}-0123456789"

    @staticmethod
    def runtime_arn(runtime: str) -> str:
        return f"arn:aws:bedrock-agentcore:{REGION}:{ACCOUNT}:runtime/{FakeAccount.runtime_id(runtime)}"

    # -- the dispatcher -----------------------------------------------------------------------

    def answer(self, client: str, op: str, kwargs: dict[str, Any]) -> Any:
        self.log.append(Call(client, op, dict(kwargs)))
        handler = getattr(self, f"_{client}_{op}", None)
        if handler is None:
            raise AssertionError(f"unexpected call {client}.{op}({sorted(kwargs)})")
        return handler(kwargs)

    def _gone(self, identifier: str, code: str) -> None:
        if identifier in self.deleted:
            raise _AwsError(code, identifier)

    # -- sts ----------------------------------------------------------------------------------

    def _sts_get_caller_identity(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        return {
            "Account": self.account,
            "Arn": f"arn:aws:sts::{self.account}:assumed-role/Operator/session",
            "UserId": "AROAEXAMPLEEXAMPLE:session",
        }

    # -- ecr ----------------------------------------------------------------------------------

    def _ecr_create_repository(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        name = kwargs["repositoryName"]
        return {
            "repository": {
                "repositoryArn": f"arn:aws:ecr:{REGION}:{ACCOUNT}:repository/{name}",
                "repositoryUri": f"{REGISTRY}/{name}",
                "repositoryName": name,
            }
        }

    def _ecr_get_authorization_token(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        token = base64.b64encode(f"AWS:{ECR_PASSWORD}".encode()).decode("ascii")
        return {
            "authorizationData": [
                {"authorizationToken": token, "proxyEndpoint": f"https://{REGISTRY}"}
            ]
        }

    def _ecr_delete_repository(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        return {"repository": {"repositoryName": kwargs["repositoryName"]}}

    # -- efs ----------------------------------------------------------------------------------

    def _efs_create_file_system(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        return {"FileSystemId": FS_ID, "LifeCycleState": "creating"}

    def _efs_describe_file_systems(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        self._gone(kwargs["FileSystemId"], "FileSystemNotFound")
        return {"FileSystems": [{"FileSystemId": FS_ID, "LifeCycleState": "available"}]}

    def _efs_delete_file_system(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        self.deleted.add(kwargs["FileSystemId"])
        return {}

    def _efs_create_mount_target(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        index = int(kwargs["SubnetId"][-1], 16)
        return {"MountTargetId": f"fsmt-{index:017x}", "LifeCycleState": "creating"}

    def _efs_describe_mount_targets(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        self._gone(kwargs["MountTargetId"], "MountTargetNotFound")
        return {
            "MountTargets": [
                {"MountTargetId": kwargs["MountTargetId"], "LifeCycleState": "available"}
            ]
        }

    def _efs_delete_mount_target(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        self.deleted.add(kwargs["MountTargetId"])
        return {}

    def _efs_create_access_point(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        name = next(t["Value"] for t in kwargs["Tags"] if t["Key"] == "Name")
        index = [spec.name for spec in ACCESS_POINTS].index(name) + 1
        ap_id = f"fsap-{index:017x}"
        return {
            "AccessPointId": ap_id,
            "AccessPointArn": f"arn:aws:elasticfilesystem:{REGION}:{ACCOUNT}:access-point/{ap_id}",
            "LifeCycleState": "creating",
        }

    def _efs_describe_access_points(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        self._gone(kwargs["AccessPointId"], "AccessPointNotFound")
        return {
            "AccessPoints": [
                {"AccessPointId": kwargs["AccessPointId"], "LifeCycleState": "available"}
            ]
        }

    def _efs_delete_access_point(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        self.deleted.add(kwargs["AccessPointId"])
        return {}

    # -- ec2 ----------------------------------------------------------------------------------

    def _ec2_create_security_group(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        return {
            "GroupId": SG_RUNTIME if kwargs["GroupName"].endswith("runtime") else SG_MOUNT_TARGET
        }

    def _ec2_authorize_security_group_ingress(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        return {"Return": True}

    def _ec2_describe_vpc_endpoints(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        return {
            "VpcEndpoints": [
                {"ServiceName": name, "State": "available", "VpcEndpointId": f"vpce-{i:017x}"}
                for i, name in enumerate(self.vpc_endpoints, start=1)
            ]
        }

    def _ec2_describe_route_tables(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        if self.route_tables_error:
            raise _AwsError(self.route_tables_error, "describe_route_tables")
        return {"RouteTables": list(self.route_tables)}

    def _ec2_delete_security_group(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        return {"Return": True}

    # -- iam ----------------------------------------------------------------------------------

    def _iam_create_role(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        name = kwargs["RoleName"]
        return {"Role": {"Arn": f"arn:aws:iam::{ACCOUNT}:role/{name}", "RoleName": name}}

    def _iam_put_role_policy(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        return {}

    def _iam_delete_role_policy(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        return {}

    def _iam_delete_role(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        return {}

    # -- logs / xray ---------------------------------------------------------------------------

    def _logs_put_resource_policy(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        return {"resourcePolicy": {"policyName": kwargs["policyName"]}}

    def _xray_get_trace_segment_destination(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        if self.transaction_search_enabled:
            return {"Destination": "CloudWatchLogs", "Status": "ACTIVE"}
        return {"Destination": "XRay", "Status": "ACTIVE"}

    def _xray_update_trace_segment_destination(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        if self.transaction_search_enabled:
            raise _AwsError(
                "InvalidRequestException", "The destination is already set to CloudWatchLogs"
            )
        self.transaction_search_enabled = True
        return {"Destination": kwargs["Destination"], "Status": "ACTIVE"}

    def _xray_update_indexing_rule(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        return {"IndexingRule": {"Name": kwargs["Name"], "Rule": kwargs["Rule"]}}

    # -- agentcore control plane -----------------------------------------------------------------

    def _memory(self, status: str) -> dict[str, Any]:
        return {
            "memory": {"id": MEMORY_ID, "arn": MEMORY_ARN, "name": "aa_memory", "status": status}
        }

    def _agentcore_control_create_memory(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        return self._memory("CREATING")

    def _agentcore_control_get_memory(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        self._gone(kwargs["memoryId"], "ResourceNotFoundException")
        return self._memory("ACTIVE")

    def _agentcore_control_delete_memory(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        self.deleted.add(kwargs["memoryId"])
        return {"memoryId": kwargs["memoryId"], "status": "DELETING"}

    def _runtime(self, runtime_id: str, status: str) -> dict[str, Any]:
        return {
            "agentRuntimeArn": f"arn:aws:bedrock-agentcore:{REGION}:{ACCOUNT}:runtime/{runtime_id}",
            "agentRuntimeId": runtime_id,
            "agentRuntimeVersion": str(self.versions[runtime_id]),
            "status": status,
        }

    def _agentcore_control_create_agent_runtime(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        runtime_id = f"{kwargs['agentRuntimeName']}-0123456789"
        self.versions[runtime_id] = 1
        return self._runtime(runtime_id, "CREATING")

    def _agentcore_control_get_agent_runtime(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        runtime_id = kwargs["agentRuntimeId"]
        self._gone(runtime_id, "ResourceNotFoundException")
        self.versions.setdefault(runtime_id, 1)
        return self._runtime(runtime_id, "READY")

    def _agentcore_control_update_agent_runtime(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        runtime_id = kwargs["agentRuntimeId"]
        self.versions[runtime_id] = self.versions.get(runtime_id, 1) + 1
        return self._runtime(runtime_id, "UPDATING")

    def _agentcore_control_delete_agent_runtime(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        self.deleted.add(kwargs["agentRuntimeId"])
        return {"agentRuntimeId": kwargs["agentRuntimeId"], "status": "DELETING"}

    def _endpoint(self, runtime_id: str, name: str, status: str) -> dict[str, Any]:
        version = self.endpoint_versions[(runtime_id, name)]
        return {
            "agentRuntimeEndpointArn": (
                f"arn:aws:bedrock-agentcore:{REGION}:{ACCOUNT}:runtime/{runtime_id}"
                f"/runtime-endpoint/{name}"
            ),
            "agentRuntimeArn": f"arn:aws:bedrock-agentcore:{REGION}:{ACCOUNT}:runtime/{runtime_id}",
            "liveVersion": version,
            "targetVersion": version,
            "name": name,
            "status": status,
        }

    def _agentcore_control_create_agent_runtime_endpoint(
        self, kwargs: dict[str, Any]
    ) -> dict[str, Any]:
        key = (kwargs["agentRuntimeId"], kwargs["name"])
        self.endpoint_versions[key] = kwargs.get(
            "agentRuntimeVersion", str(self.versions.get(key[0], 1))
        )
        return self._endpoint(*key, "CREATING")

    def _agentcore_control_get_agent_runtime_endpoint(
        self, kwargs: dict[str, Any]
    ) -> dict[str, Any]:
        key = (kwargs["agentRuntimeId"], kwargs["endpointName"])
        self._gone(f"{key[0]}/{key[1]}", "ResourceNotFoundException")
        self.endpoint_versions.setdefault(key, "1")
        return self._endpoint(*key, "READY")

    def _agentcore_control_update_agent_runtime_endpoint(
        self, kwargs: dict[str, Any]
    ) -> dict[str, Any]:
        key = (kwargs["agentRuntimeId"], kwargs["endpointName"])
        self.endpoint_versions[key] = kwargs["agentRuntimeVersion"]
        return self._endpoint(*key, "UPDATING")

    def _agentcore_control_delete_agent_runtime_endpoint(
        self, kwargs: dict[str, Any]
    ) -> dict[str, Any]:
        self.deleted.add(f"{kwargs['agentRuntimeId']}/{kwargs['endpointName']}")
        return {"status": "DELETING"}

    # -- agentcore data plane: the orchestrator's answers -----------------------------------------

    def _agentcore_data_invoke_agent_runtime(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        payload = json.loads(kwargs["payload"].decode("utf-8"))
        action = payload["action"]
        if action == "publish_config":
            assert self.published is not None, "the test must give the fake a directory to write"
            target = self.published / payload["type"]
            for relative, text in payload["files"].items():
                destination = target / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text(text, encoding="utf-8")
            answer: dict[str, Any] = {
                "type": payload["type"],
                "digest": config_digest(target),
                "files": len(payload["files"]),
            }
        elif action == "list_runs":
            answer = {"runs": list(self.runs)}
        elif action in ("publish_m2_chunk", "publish_m2_finish"):
            if self.efs_root is None:
                answer = {"error": f"{action}: the fake has no shared file system"}
            else:
                receive = (
                    m2_snapshot.receive_chunk
                    if action == "publish_m2_chunk"
                    else m2_snapshot.finish
                )
                # A refusal is already the answer `{"error": ...}`, as the orchestrator returns it.
                answer = receive(efs.ensure_layout(self.efs_root), payload)
        else:
            answer = {"error": f"unknown action {action}"}
        return {
            "statusCode": 200,
            "contentType": "application/json",
            "runtimeSessionId": kwargs["runtimeSessionId"],
            "response": io.BytesIO(json.dumps(answer).encode("utf-8")),
        }


class FakeSession:
    """A boto3 `Session` look-alike: refreshable credentials with the three values and an expiry."""

    def __init__(self, access_key: str, secret_key: str, token: str, expiry: datetime) -> None:
        self._credentials = type(
            "Credentials",
            (),
            {
                "access_key": access_key,
                "secret_key": secret_key,
                "token": token,
                "_expiry_time": expiry,
            },
        )()

    def get_credentials(self) -> Any:
        return self._credentials

    def client(self, service_name: str, *, region_name: str | None = None) -> Any:
        raise AssertionError("status reads the session's credentials, never builds a client")


class Harness:
    """Builds a `Deployer` over one fake account, with recording builder/pusher/login seams."""

    def __init__(self, account: FakeAccount, tmp_path: Path) -> None:
        self.account = account
        self.config = _config()
        self.state_path = tmp_path / "deployment.json"
        self.lines: list[str] = []
        self.sleeps: list[float] = []
        self.push_round = 0

    def builder(self, runtimes: Sequence[str]) -> dict[str, str]:
        self.account.log.append(Call("builder", "build", {"runtimes": list(runtimes)}))
        return {r: f"aa-agentcore-{r}:2026-10-abc1234" for r in runtimes}

    def pusher(self, tag: str, uri: str) -> str:
        self.account.log.append(Call("pusher", "push", {"tag": tag, "uri": uri}))
        self.push_round += 1
        return "sha256:" + hashlib.sha256(f"{uri}#{self.push_round}".encode()).hexdigest()

    def login(self, registry: str, username: str, password: str) -> None:
        assert password == ECR_PASSWORD
        self.account.log.append(
            Call("login", "docker login", {"registry": registry, "username": username})
        )

    def deployer(self, state: DeploymentState, *, session: Any = None) -> Deployer:
        return Deployer(
            self.config,
            state,
            self.account.clients,
            builder=self.builder,
            pusher=self.pusher,
            login=self.login,
            sleep=self.sleeps.append,
            out=self.lines.append,
            session=session,
            state_path=self.state_path,
        )

    def text(self) -> str:
        return "\n".join(self.lines)


def _applied(tmp_path: Path, **account_kwargs: Any) -> tuple[FakeAccount, Harness, Deployer]:
    """A deployer over a state a first `apply` filled; the log cleared of that apply."""
    account = FakeAccount(**account_kwargs)
    harness = Harness(account, tmp_path)
    deployer = harness.deployer(DeploymentState.empty())
    deployer.apply()
    account.log.clear()
    harness.lines.clear()
    return account, harness, deployer


#: The resource types `apply` touches, in creation order, as the first
#: occurrence of each `(client, op)` in the recorded log - the builder/pusher/login seams included.
EXPECTED_APPLY_ORDER: list[tuple[str, str]] = [
    ("sts", "get_caller_identity"),
    ("ecr", "create_repository"),
    ("builder", "build"),
    ("ecr", "get_authorization_token"),
    ("login", "docker login"),
    ("pusher", "push"),
    ("efs", "create_file_system"),
    ("efs", "describe_file_systems"),
    ("ec2", "create_security_group"),
    ("ec2", "authorize_security_group_ingress"),
    ("efs", "create_mount_target"),
    ("efs", "describe_mount_targets"),
    ("efs", "create_access_point"),
    ("efs", "describe_access_points"),
    ("iam", "create_role"),
    ("agentcore_control", "create_memory"),
    ("agentcore_control", "get_memory"),
    ("xray", "get_trace_segment_destination"),
    ("logs", "put_resource_policy"),
    ("xray", "update_trace_segment_destination"),
    ("xray", "update_indexing_rule"),
    ("iam", "put_role_policy"),
    ("agentcore_control", "create_agent_runtime"),
    ("agentcore_control", "get_agent_runtime"),
    ("agentcore_control", "create_agent_runtime_endpoint"),
    ("agentcore_control", "get_agent_runtime_endpoint"),
]

#: `destroy` in reverse: the first occurrence of each delete, Transaction Search left alone.
EXPECTED_DESTROY_ORDER: list[str] = [
    "delete_agent_runtime_endpoint",
    "delete_agent_runtime",
    "delete_memory",
    "delete_role_policy",
    "delete_role",
    "delete_access_point",
    "delete_mount_target",
    "delete_security_group",
    "delete_file_system",
    "delete_repository",
]


# --- apply ----------------------------------------------------------------------------------------


def test_apply_creates_everything_in_order_and_is_idempotent(tmp_path: Path) -> None:
    account = FakeAccount()
    harness = Harness(account, tmp_path)
    config = harness.config
    state = DeploymentState.empty()

    harness.deployer(state).apply()

    # The resource types in creation order; every AWS call shaped as the model wants it.
    assert account.first_occurrences() == EXPECTED_APPLY_ORDER
    for call in account.log:
        if call.client in _SERVICE_OF:
            _validate(call)

    # Five repositories, five builds pushed to their URIs, one login with the registry (no password).
    repositories = [c.kwargs["repositoryName"] for c in account.calls("ecr", "create_repository")]
    assert repositories == [config.repository_name(r) for r in RUNTIMES]
    assert account.calls("builder") and account.calls("builder")[0].kwargs["runtimes"] == list(
        RUNTIMES
    )
    pushes = account.calls("pusher")
    assert [c.kwargs["uri"] for c in pushes] == [config.image_uri(r) for r in RUNTIMES]
    assert account.calls("login") == [
        Call("login", "docker login", {"registry": REGISTRY, "username": "AWS"})
    ]

    # Storage: one file system, two security groups, the 2049 rule, a mount target per subnet,
    # the seven access points in `ACCESS_POINTS` order.
    assert len(account.calls("efs", "create_file_system")) == 1
    assert len(account.calls("ec2", "create_security_group")) == 2
    ingress = account.calls("ec2", "authorize_security_group_ingress")
    assert len(ingress) == 1 and ingress[0].kwargs["GroupId"] == SG_MOUNT_TARGET
    assert [c.kwargs["SubnetId"] for c in account.calls("efs", "create_mount_target")] == list(
        config.subnets
    )
    access_point_names = [
        next(t["Value"] for t in c.kwargs["Tags"] if t["Key"] == "Name")
        for c in account.calls("efs", "create_access_point")
    ]
    assert access_point_names == [spec.name for spec in ACCESS_POINTS]

    # Roles: one per runtime, the trust policy; policies put for the four, then the orchestrator
    # before and after its own runtime exists (the second pass names its own ARN).
    roles = account.calls("iam", "create_role")
    assert len(roles) == 5
    for call in roles:
        trust = json.loads(call.kwargs["AssumeRolePolicyDocument"])
        assert trust["Statement"][0]["Principal"] == {"Service": "bedrock-agentcore.amazonaws.com"}
    policies = account.calls("iam", "put_role_policy")
    assert len(policies) == 6
    assert policies[-1].kwargs["RoleName"].endswith("orchestrator")
    assert account.runtime_arn("orchestrator") in policies[-1].kwargs["PolicyDocument"]
    assert account.runtime_arn("orchestrator") not in policies[-2].kwargs["PolicyDocument"]

    # Memory before the runtimes; Transaction Search once.
    assert len(account.calls("agentcore_control", "create_memory")) == 1
    assert len(account.calls("xray", "update_trace_segment_destination")) == 1

    # Runtimes: the four first, the orchestrator last with their ARNs and the memory id in its
    # environment; the role runtimes carry no ARN; the image is pinned by digest.
    creates = account.calls("agentcore_control", "create_agent_runtime")
    assert [c.kwargs["agentRuntimeName"] for c in creates] == [RUNTIME_NAMES[r] for r in RUNTIMES]
    orchestrator_env = creates[-1].kwargs["environmentVariables"]
    for runtime in ROLE_RUNTIMES:
        assert orchestrator_env[runtime_arn_env(runtime)] == account.runtime_arn(runtime)
    assert orchestrator_env[MEMORY_ID_ENV] == MEMORY_ID
    for call in creates[:-1]:
        assert not any(
            k.startswith("AA_AGENTCORE_RUNTIME_ARN_") for k in call.kwargs["environmentVariables"]
        )
        assert call.kwargs["environmentVariables"][MEMORY_ID_ENV] == MEMORY_ID
    for call, runtime in zip(creates, RUNTIMES, strict=True):
        uri = call.kwargs["agentRuntimeArtifact"]["containerConfiguration"]["containerUri"]
        assert uri.startswith(f"{REGISTRY}/{config.repository_name(runtime)}@sha256:")
        assert len(call.kwargs["filesystemConfigurations"]) == 2, "two per runtime (AA-337)"

    # Endpoints: `live` on every runtime, pinned to version 1.
    endpoints = account.calls("agentcore_control", "create_agent_runtime_endpoint")
    assert [(c.kwargs["name"], c.kwargs["agentRuntimeVersion"]) for c in endpoints] == [
        ("live", "1")
    ] * 5

    # IAM settles twice - after the roles are created and after the policies are
    # put - so the service's permission check at CreateAgentRuntime sees the statements.
    assert harness.sleeps == [IAM_PROPAGATION_S, IAM_PROPAGATION_S]

    # The state records everything and was saved.
    assert harness.state_path.is_file()
    saved = DeploymentState.load(harness.state_path)
    assert saved.as_dict() == state.as_dict()
    assert set(saved.section("ecr")) == set(RUNTIMES)
    assert set(saved.section("images")) == set(RUNTIMES)
    assert saved.get("efs", "file_system_id") == FS_ID
    assert saved.get("efs", "security_groups") == {
        "runtime": SG_RUNTIME,
        "mount_target": SG_MOUNT_TARGET,
    }
    assert set(saved.section("access_points")) == {spec.name for spec in ACCESS_POINTS}
    assert set(saved.section("roles")) == set(RUNTIMES)
    assert saved.get("memory", "id") == MEMORY_ID
    assert saved.get("transaction_search", "enabled") is True
    for runtime in RUNTIMES:
        entry = saved.get("runtimes", runtime)
        assert entry["id"] == account.runtime_id(runtime)
        assert entry["version"] == "1" and entry["endpoint_version"] == "1"
        assert entry["digest"] == saved.get("images", runtime)["digest"]

    # Second apply over the saved state, one image re-pushed meanwhile: nothing created, every
    # policy re-put once, the one changed runtime updated and its endpoint re-pointed.
    new_digest = "sha256:" + "d" * 64
    saved.record(
        "images", "developer", {"uri": config.image_uri("developer"), "digest": new_digest}
    )
    account.log.clear()
    harness.deployer(saved).apply()
    assert not [c for c in account.log if c.op.startswith("create_")]
    assert (
        not account.calls("builder") and not account.calls("pusher") and not account.calls("login")
    )
    for call in account.log:
        _validate(call)
    assert len(account.calls("iam", "put_role_policy")) == 5
    assert len(account.calls("xray", "update_trace_segment_destination")) == 0
    assert len(account.calls("xray", "get_trace_segment_destination")) == 0, "the state decides"
    updates = account.calls("agentcore_control", "update_agent_runtime")
    assert len(updates) == 1
    assert updates[0].kwargs["agentRuntimeId"] == account.runtime_id("developer")
    assert (
        updates[0]
        .kwargs["agentRuntimeArtifact"]["containerConfiguration"]["containerUri"]
        .endswith(f"@{new_digest}")
    )
    repoints = account.calls("agentcore_control", "update_agent_runtime_endpoint")
    assert [(c.kwargs["agentRuntimeId"], c.kwargs["agentRuntimeVersion"]) for c in repoints] == [
        (account.runtime_id("developer"), "2")
    ]
    developer = saved.get("runtimes", "developer")
    assert developer["version"] == "2" and developer["previous_version"] == "1"
    assert developer["digest"] == new_digest and developer["endpoint_version"] == "2"

    # Third apply: a fixed point.
    account.log.clear()
    harness.deployer(saved).apply()
    assert not [c for c in account.log if c.op.startswith(("create_", "update_agent"))]


def test_transaction_search_already_enabled_is_recorded_not_updated(tmp_path: Path) -> None:
    """An update to a destination that is already CloudWatchLogs is refused by the service (`The
    destination is already set to CloudWatchLogs`), so the destination is read first, a
    CloudWatchLogs answer is recorded as
    pre-existing, the resource policy and the indexing rule are still put, and apply goes on."""
    account = FakeAccount(transaction_search_enabled=True)
    harness = Harness(account, tmp_path)
    state = DeploymentState.empty()
    harness.deployer(state).apply()

    assert len(account.calls("xray", "get_trace_segment_destination")) == 1
    assert account.calls("xray", "update_trace_segment_destination") == []
    assert len(account.calls("logs", "put_resource_policy")) == 1
    assert len(account.calls("xray", "update_indexing_rule")) == 1
    assert state.get("transaction_search", "enabled") is True
    assert state.get("transaction_search", "source") == "pre-existing"
    assert state.get("transaction_search", "destination") == {
        "Destination": "CloudWatchLogs",
        "Status": "ACTIVE",
    }
    assert any("already enabled" in line for line in harness.lines), harness.lines
    assert len(account.calls("agentcore_control", "create_agent_runtime")) == 5, "apply went on"
    # A fresh account records the apply as its own.
    fresh = FakeAccount()
    fresh_state = DeploymentState.empty()
    Harness(fresh, tmp_path / "fresh").deployer(fresh_state).apply()
    assert fresh_state.get("transaction_search", "source") == "apply"
    assert len(fresh.calls("xray", "update_trace_segment_destination")) == 1
    # Second apply over the saved state: the step is skipped on the state alone.
    account.log.clear()
    harness.deployer(state).apply()
    assert not account.calls("xray")


def test_exit_criteria_transaction_search_already_enabled(tmp_path: Path) -> None:
    """Transaction Search already enabled: apply records it and goes on."""
    enabled = FakeAccount(transaction_search_enabled=True)
    state = DeploymentState.empty()
    Harness(enabled, tmp_path / "on").deployer(state).apply()
    assert enabled.calls("xray", "update_trace_segment_destination") == []
    assert state.get("transaction_search", "enabled") is True
    assert state.get("transaction_search", "source") == "pre-existing"
    assert set(state.section("runtimes")) == set(RUNTIMES), "apply reached the runtimes"
    fresh = FakeAccount()
    fresh_state = DeploymentState.empty()
    harness = Harness(fresh, tmp_path / "off")
    harness.deployer(fresh_state).apply()
    assert len(fresh.calls("xray", "update_trace_segment_destination")) == 1
    assert len(fresh.calls("logs", "put_resource_policy")) == 1
    assert len(fresh.calls("xray", "update_indexing_rule")) == 1
    fresh.log.clear()
    harness.deployer(fresh_state).apply()
    assert fresh.calls("xray") == [] and fresh.calls("logs") == []


# --- plan -----------------------------------------------------------------------------------------


def test_plan_lists_missing_endpoints_and_creates_nothing(tmp_path: Path) -> None:
    required = REQUIRED_ENDPOINT_SERVICES(REGION)
    missing = (f"com.amazonaws.{REGION}.ecr.dkr", f"com.amazonaws.{REGION}.bedrock-agentcore")
    account = FakeAccount(vpc_endpoints=[s for s in required if s not in missing])
    harness = Harness(account, tmp_path)

    plan = harness.deployer(DeploymentState.empty()).plan()

    assert [name for name, _kind in plan.missing_endpoints] == list(missing)
    assert dict(plan.missing_endpoints) == {missing[0]: "Interface", missing[1]: "Interface"}
    assert plan.items and not any(item.action == "exists" for item in plan.items)
    assert {item.action for item in plan.items} == {"create", "build and push"}
    kinds = [item.resource for item in plan.items]
    assert kinds.index("ecr repository") < kinds.index("efs file system") < kinds.index("role")
    assert kinds.index("memory") < kinds.index("runtime") < kinds.index("endpoint")
    text = harness.text()
    for name in missing:
        assert name in text
    assert f"com.amazonaws.{REGION}.s3" not in text
    assert {(c.client, c.op) for c in account.log} <= {
        ("sts", "get_caller_identity"),
        ("ec2", "describe_vpc_endpoints"),
        ("ec2", "describe_route_tables"),
    }
    assert not harness.state_path.exists()

    # Over a state that already holds the repositories, those are listed as existing.
    state = DeploymentState.empty()
    for runtime in RUNTIMES:
        state.record("ecr", runtime, f"arn:aws:ecr:{REGION}:{ACCOUNT}:repository/aa/{runtime}")
    plan = harness.deployer(state).plan()
    by_resource = {(i.resource, i.name): i.action for i in plan.items}
    assert by_resource[("ecr repository", "aa/aa-agentcore-developer")] == "exists"
    assert by_resource[("efs file system", "aa-agentcore")] == "create"


# --- update / rollback ----------------------------------------------------------------------------


def test_update_only_and_images_only_and_rollback(tmp_path: Path) -> None:
    account, harness, deployer = _applied(tmp_path)
    config = harness.config
    developer = account.runtime_id("developer")

    deployer.update(["developer"])
    assert [c.kwargs["runtimes"] for c in account.calls("builder")] == [["developer"]]
    pushes = account.calls("pusher")
    assert [c.kwargs["uri"] for c in pushes] == [config.image_uri("developer")]
    new_digest = deployer.state.get("images", "developer")["digest"]
    updates = account.calls("agentcore_control", "update_agent_runtime")
    assert len(updates) == 1 and updates[0].kwargs["agentRuntimeId"] == developer
    assert (
        updates[0]
        .kwargs["agentRuntimeArtifact"]["containerConfiguration"]["containerUri"]
        .endswith(f"@{new_digest}")
    )
    repoints = account.calls("agentcore_control", "update_agent_runtime_endpoint")
    assert [
        (c.kwargs["agentRuntimeId"], c.kwargs["endpointName"], c.kwargs["agentRuntimeVersion"])
        for c in repoints
    ] == [(developer, "live", "2")]
    entry = deployer.state.get("runtimes", "developer")
    assert entry["previous_version"] == "1" and entry["version"] == "2"
    assert entry["endpoint_version"] == "2" and entry["digest"] == new_digest
    for call in account.log:
        if call.client in _SERVICE_OF:
            _validate(call)
    # Only the developer was touched.
    assert {c.kwargs["agentRuntimeId"] for c in account.calls("agentcore_control")} == {developer}

    # --images-only: build and push, no runtime call at all.
    account.log.clear()
    before = deployer.state.get("runtimes", "arm")["digest"]
    deployer.update(["arm"], images_only=True)
    assert [c.kwargs["runtimes"] for c in account.calls("builder")] == [["arm"]]
    assert [c.kwargs["uri"] for c in account.calls("pusher")] == [config.image_uri("arm")]
    assert not account.calls("agentcore_control")
    assert deployer.state.get("images", "arm")["digest"] != before
    assert deployer.state.get("runtimes", "arm")["digest"] == before

    # rollback: re-point `live` and record; nothing built, no runtime version made.
    account.log.clear()
    deployer.rollback("developer", "1")
    assert not account.calls("builder") and not account.calls("pusher")
    assert not account.calls("agentcore_control", "update_agent_runtime")
    repoints = account.calls("agentcore_control", "update_agent_runtime_endpoint")
    assert [(c.kwargs["agentRuntimeId"], c.kwargs["agentRuntimeVersion"]) for c in repoints] == [
        (developer, "1")
    ]
    entry = deployer.state.get("runtimes", "developer")
    assert entry["endpoint_version"] == "1" and entry["previous_version"] == "2"
    assert entry["version"] == "2"
    assert DeploymentState.load(harness.state_path).as_dict() == deployer.state.as_dict()

    # Refusals: an unknown runtime is a configuration error; a runtime never deployed, a DeployError.
    with pytest.raises(DeployConfigurationError, match="unknown runtime"):
        deployer.update(["nope"])
    with pytest.raises(DeployConfigurationError, match="--only"):
        deployer.update([])
    with pytest.raises(DeployError, match="not deployed"):
        harness.deployer(DeploymentState.empty()).rollback("developer", "1")


# --- publish-config -------------------------------------------------------------------------------


def test_publish_config_goes_through_the_orchestrator(tmp_path: Path) -> None:
    account, harness, deployer = _applied(tmp_path, published=tmp_path / "efs-config")
    directory = tmp_path / "developer-config"
    (directory / "steering").mkdir(parents=True)
    (directory / "settings.json").write_text('{"max_turns": 7}\n', encoding="utf-8")
    (directory / "steering" / "notes.md").write_text("# steering\nprefer tests\n", encoding="utf-8")
    expected = config_digest(directory)

    digest = deployer.publish_config("developer", directory)

    invocations = account.calls("agentcore_data", "invoke_agent_runtime")
    assert len(invocations) == 1
    call = invocations[0]
    _validate(call)
    assert call.kwargs["agentRuntimeArn"] == account.runtime_arn("orchestrator")
    assert call.kwargs["qualifier"] == "live"
    assert len(call.kwargs["runtimeSessionId"]) >= 33
    payload = json.loads(call.kwargs["payload"].decode("utf-8"))
    assert payload["action"] == "publish_config"
    assert payload["type"] == "developer"
    assert payload["files"] == {
        "settings.json": '{"max_turns": 7}\n',
        "steering/notes.md": "# steering\nprefer tests\n",
    }
    assert digest == expected
    assert deployer.state.get("config_digests", "developer") == expected
    assert DeploymentState.load(harness.state_path).get("config_digests", "developer") == expected
    assert expected in harness.text()
    assert {c.client for c in account.log} <= {"sts", "agentcore_data"}

    # The orchestrator must exist; an unknown type is a configuration error.
    with pytest.raises(DeployConfigurationError, match="unknown runtime"):
        deployer.publish_config("nope", directory)
    with pytest.raises(DeployError, match="orchestrator"):
        harness.deployer(DeploymentState.empty()).publish_config("developer", directory)


# --- publish-m2-snapshot --------------------------------------------------------------------------


def _write_snapshot(base: Path) -> Path:
    """A snapshot in `arm_cache`'s shape: a dozen small files under `m2/repository`."""
    repository = base / "m2" / "repository"
    pattern = bytes(range(256))
    for i in range(12):
        target = repository / "org" / "example" / f"dep{i}" / f"1.{i}" / f"dep{i}-1.{i}.jar"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(pattern * (i * 3))
    return base


def test_publish_m2_snapshot_streams_chunks_and_records_the_digest(tmp_path: Path) -> None:
    assert deploy.COMMANDS == SUBCOMMANDS and len(SUBCOMMANDS) == 8
    root = tmp_path / "aa"
    account, harness, deployer = _applied(tmp_path, efs_root=root)
    snapshot = _write_snapshot(tmp_path / "aa-arm-cache-baseline")
    record = describe_baseline(snapshot)
    assert record is not None
    expected = record.digest
    chunk_bytes = 4096

    result = deployer.publish_m2_snapshot(snapshot, chunk_bytes=chunk_bytes)

    # One orchestrator session carries every chunk and the finish, each payload in its expected shape.
    invocations = account.calls("agentcore_data", "invoke_agent_runtime")
    assert len(invocations) >= 3, "several chunks and the finish"
    for call in invocations:
        _validate(call)
        assert call.kwargs["agentRuntimeArn"] == account.runtime_arn("orchestrator")
        assert call.kwargs["qualifier"] == "live"
    sessions = {c.kwargs["runtimeSessionId"] for c in invocations}
    assert len(sessions) == 1 and len(next(iter(sessions))) >= 33, "one session, not one per chunk"
    payloads = [json.loads(c.kwargs["payload"].decode("utf-8")) for c in invocations]
    *chunks, finish = payloads
    total = len(chunks)
    for index, chunk in enumerate(chunks):
        assert chunk["action"] == "publish_m2_chunk"
        assert chunk["digest"] == expected and chunk["index"] == index and chunk["total"] == total
        data = base64.b64decode(chunk["data"], validate=True)
        assert len(data) == chunk_bytes or (index == total - 1 and 0 < len(data) <= chunk_bytes)
    assert finish == {"action": "publish_m2_finish", "digest": expected, "total": total}
    assert {c.client for c in account.log} <= {"sts", "agentcore_data"}

    # The shared file system holds the snapshot, `current` points at it, the digest file is there.
    published = efs.snapshot_dir(root, expected)
    assert efs.current_snapshot(root) == published
    assert (published / efs.DIGEST_FILE).read_text(encoding="utf-8").strip() == expected
    assert not efs.incoming_dir(root, expected).exists()
    verified = describe_baseline(published)
    assert verified is not None and verified.digest == expected

    # The record: returned, in the state, saved, and printed with one line per chunk.
    assert result["digest"] == expected
    assert result["files"] == 12 and result["bytes"] == record.kinds["m2"].bytes
    assert result["current"] == str(root / efs.M2_DIR / efs.CURRENT_SNAPSHOT)
    datetime.fromisoformat(result["published_at"])
    stored = deployer.state.get("efs", "m2_snapshot")
    assert stored == result
    assert DeploymentState.load(harness.state_path).get("efs", "m2_snapshot") == result
    text = harness.text()
    assert f"publish-m2-snapshot: chunk 1/{total}" in text
    assert f"publish-m2-snapshot: chunk {total}/{total}" in text
    assert text.count("publish-m2-snapshot: chunk ") == total
    assert expected in text and "12 files" in text

    # Refusals: not a snapshot (configuration), no orchestrator (deploy), a refusing orchestrator.
    (tmp_path / "empty").mkdir()
    with pytest.raises(DeployConfigurationError, match="m2/repository"):
        deployer.publish_m2_snapshot(tmp_path / "empty")
    with pytest.raises(DeployConfigurationError, match="m2/repository"):
        deployer.publish_m2_snapshot(tmp_path / "absent")
    with pytest.raises(DeployError, match="orchestrator"):
        harness.deployer(DeploymentState.empty()).publish_m2_snapshot(snapshot)
    account.efs_root = None
    with pytest.raises(DeployError, match="refused publish_m2_chunk"):
        deployer.publish_m2_snapshot(snapshot)
    assert deployer.state.get("efs", "m2_snapshot") == result, "a failed publish records nothing"

    # And as the operator types it: `deploy publish-m2-snapshot <dir>` through main.
    account.efs_root = tmp_path / "aa-main"
    config_path = _write_config(tmp_path / "autonomous_agent.toml")
    lines: list[str] = []
    code = main(
        ["--config", str(config_path), "--state", str(harness.state_path)]
        + ["publish-m2-snapshot", str(snapshot)],
        clients=account.clients,
        out=lines.append,
    )
    assert code == 0, lines
    assert efs.current_snapshot(account.efs_root) == efs.snapshot_dir(account.efs_root, expected)
    assert any(line.startswith("publish-m2-snapshot: chunk 1/1") for line in lines), lines
    assert "publish-m2-snapshot" in build_parser().format_help()


# --- destroy --------------------------------------------------------------------------------------


def test_destroy_refuses_over_runs_unless_told(tmp_path: Path) -> None:
    account, harness, deployer = _applied(tmp_path, runs=["run-20261025T1700-abc"])

    with pytest.raises(DeployError, match="runs/"):
        deployer.destroy()
    assert not [c for c in account.log if c.op.startswith("delete_")]
    listed = account.calls("agentcore_data", "invoke_agent_runtime")
    assert len(listed) == 1
    assert json.loads(listed[0].kwargs["payload"].decode("utf-8")) == {"action": "list_runs"}
    assert deployer.state.get("efs", "file_system_id") == FS_ID

    # keep_efs: the compute layer goes, the file system and what hangs off it stay.
    account.log.clear()
    deployer.destroy(keep_efs=True)
    ops = {c.op for c in account.log}
    assert {
        "delete_agent_runtime_endpoint",
        "delete_agent_runtime",
        "delete_memory",
        "delete_role_policy",
        "delete_role",
        "delete_repository",
    } <= ops
    assert not ops & {
        "delete_file_system",
        "delete_mount_target",
        "delete_access_point",
        "delete_security_group",
    }
    assert not account.calls("agentcore_data")
    for call in account.log:
        _validate(call)
    assert deployer.state.get("efs", "file_system_id") == FS_ID
    assert len(deployer.state.section("access_points")) == len(ACCESS_POINTS)
    for section in ("runtimes", "memory", "roles", "ecr", "images"):
        assert not deployer.state.section(section), section
    assert DeploymentState.load(harness.state_path).as_dict() == deployer.state.as_dict()

    # delete_data: everything, in reverse order, without asking the orchestrator.
    account, harness, deployer = _applied(tmp_path / "second", runs=["run-1", "run-2"])
    deployer.destroy(delete_data=True)
    deletes = [op for _client, op in account.first_occurrences() if op.startswith("delete_")]
    assert deletes == EXPECTED_DESTROY_ORDER
    assert not account.calls("agentcore_data")
    assert len(account.calls("agentcore_control", "delete_agent_runtime_endpoint")) == 5
    assert len(account.calls("agentcore_control", "delete_agent_runtime")) == 5
    assert len(account.calls("efs", "delete_access_point")) == len(ACCESS_POINTS)
    assert len(account.calls("efs", "delete_mount_target")) == 2
    assert len(account.calls("ec2", "delete_security_group")) == 2
    assert len(account.calls("ecr", "delete_repository")) == 5
    assert all(c.kwargs.get("force") is True for c in account.calls("ecr", "delete_repository"))
    assert deployer.state.is_empty
    assert DeploymentState.load(harness.state_path).is_empty


# --- status ---------------------------------------------------------------------------------------


def test_status_prints_log_groups_dashboard_and_query_and_only_expiration(tmp_path: Path) -> None:
    account, harness, _ = _applied(tmp_path)
    access_key = "AKIAIOSFODNN7EXAMPLE"
    secret_key = _joined("/", "wJalrXUtnFEMI", "K7MDENG", "bPxRfiCYEXAMPLEKEY")
    token = _joined("", "FwoGZXIvYXdzEBYaD", "EXAMPLESESSIONTOKEN")
    session = FakeSession(access_key, secret_key, token, datetime(2026, 10, 25, 20, 0, tzinfo=UTC))
    deployer = harness.deployer(DeploymentState.load(harness.state_path), session=session)

    report = deployer.status()

    text = harness.text()
    for runtime in RUNTIMES:
        group = log_group_for(account.runtime_id(runtime))
        assert group in text
        assert f"{group}-live/runtime-logs" in text
    assert dashboard_url(REGION) in text
    assert insights_query("<invocation_id>") in text
    assert "Expiration" in text and "2026-10-25T20:00:00+00:00" in text
    for secret in (access_key, secret_key, token):
        assert secret not in text
    assert report["account"] == ACCOUNT
    assert report["expiration"] == "2026-10-25T20:00:00+00:00"
    assert report["memory"]["status"] == "ACTIVE"
    assert report["efs"]["file_system_id"] == FS_ID
    for runtime in RUNTIMES:
        entry = report["runtimes"][runtime]
        assert entry["status"] == "READY" and entry["version"] == "1"
        assert entry["endpoint"]["status"] == "READY" and entry["endpoint"]["live_version"] == "1"
        assert entry["log_group"] == log_group_for(account.runtime_id(runtime))
    assert report["dashboard_url"] == dashboard_url(REGION)
    assert not [c for c in account.log if c.op.startswith(("create_", "update_", "delete_"))]
    for call in account.log:
        _validate(call)


# --- main -----------------------------------------------------------------------------------------


def test_main_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    help_text = build_parser().format_help()
    for name in SUBCOMMANDS:
        assert name in help_text
    assert "--config" in help_text and "--state" in help_text

    state_path = tmp_path / "deployment.json"
    missing = tmp_path / "missing.toml"
    assert main(["--config", str(missing), "--state", str(state_path), "plan"]) == 2
    assert "autonomous_agent.example.toml" in capsys.readouterr().err

    config_path = _write_config(tmp_path / "autonomous_agent.toml")
    account = FakeAccount()
    common = ["--config", str(config_path), "--state", str(state_path)]

    # A DeployError (a runtime that was never deployed) is exit 1.
    code = main(
        [*common, "rollback", "--only", "developer", "--version", "1"], clients=account.clients
    )
    assert code == 1
    assert "not deployed" in capsys.readouterr().err

    # A configuration error found by the deployer is exit 2.
    assert main([*common, "update", "--only", "nope"], clients=account.clients) == 2
    assert "unknown runtime" in capsys.readouterr().err

    # The session's account must be the configured one.
    other = FakeAccount(account="210987654321")
    assert main([*common, "plan"], clients=other.clients) == 2
    assert "210987654321" in capsys.readouterr().err

    lines: list[str] = []
    assert main([*common, "plan"], clients=account.clients, out=lines.append) == 0
    assert any("create" in line for line in lines)
    assert not state_path.exists()
    assert deploy.__doc__ and "python -m extensions.agentcore.deploy" in deploy.__doc__


# --- the real shell seams, as argv -------------------------------------------------------------------


def test_real_builder_pusher_and_login_shell_out_by_argv() -> None:
    """`run_build_sh`, `run_docker_push` and `run_docker_login` over a recording `subprocess.run`:
    the argv each runs, the digest parsed, the password on stdin and nowhere else."""
    runs: list[tuple[list[str], dict[str, Any]]] = []
    plan_text = (
        "aa-agentcore-business:2026-10-abc1234 aa-agentcore-business:latest <- aa-business:2026-09 "
        "(business.Dockerfile)\n"
        "aa-agentcore-developer:2026-10-abc1234 aa-agentcore-developer:latest <- "
        "aa-developer:2026-09 (developer.Dockerfile)\n"
    )
    digest = "sha256:" + "a" * 64

    def run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        runs.append((list(argv), dict(kwargs)))
        if argv[-1] == "--print-plan":
            return processes.completed(argv, 0, stdout=plan_text, stderr="")
        if argv[:2] == ["docker", "push"]:
            return processes.completed(
                argv, 0, stdout=f"2026-10-abc1234: digest: {digest} size: 1234\n", stderr=""
            )
        return processes.completed(argv, 0, stdout="", stderr="")

    tags = deploy.run_build_sh(["developer"], run=run)
    assert tags == {"developer": "aa-agentcore-developer:2026-10-abc1234"}
    assert [argv for argv, _ in runs] == [
        ["bash", str(deploy.BUILD_SH), "--print-plan"],
        ["bash", str(deploy.BUILD_SH)],
    ]
    assert runs[0][1]["encoding"] == "utf-8"
    assert runs[1][1]["env"][deploy.BUILD_ONLY_ENV] == "developer"
    with pytest.raises(DeployError, match="arm"):
        deploy.run_build_sh(["arm"], run=run)

    runs.clear()
    uri = f"{REGISTRY}/aa/aa-agentcore-developer:2026-10-abc1234"
    assert deploy.run_docker_push("aa-agentcore-developer:2026-10-abc1234", uri, run=run) == digest
    assert [argv for argv, _ in runs] == [
        ["docker", "tag", "aa-agentcore-developer:2026-10-abc1234", uri],
        ["docker", "push", uri],
    ]

    runs.clear()
    deploy.run_docker_login(REGISTRY, "AWS", ECR_PASSWORD, run=run)
    argv, kwargs = runs[0]
    assert argv == ["docker", "login", "--username", "AWS", "--password-stdin", REGISTRY]
    assert kwargs["input"] == ECR_PASSWORD
    assert ECR_PASSWORD not in " ".join(argv)

    def failing(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise subprocess.CalledProcessError(1, argv, output="", stderr="denied")

    with pytest.raises(DeployError, match="docker login exited 1: denied") as refused:
        deploy.run_docker_login(REGISTRY, "AWS", ECR_PASSWORD, run=failing)
    assert ECR_PASSWORD not in str(refused.value)
    assert deploy.parse_push_digest("no digest here") is None
