"""The storage
side of `deploy apply` as pure parameter builders.

`extensions/agentcore/builders_storage.py` returns the exact boto3 parameter dicts for the ECR
repositories, the EFS file system, its mount targets, the two security groups and the 2049 rule, the
seven access points and the VPC-endpoint check; nothing in it calls AWS. The POSIX scheme is the point:
a reader access point maps the process to 1000:1000 while the directory is created owned by 1001:1001
mode 0755, so a write fails on permission bits before IAM is asked; the admin access point is the only
one whose POSIX user is the owner. Where it is cheap, a parameter dict
is validated against the botocore service model of the call it is built for - a client with a region
needs no credentials and no network.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import boto3
import pytest
from botocore.validate import validate_parameters

from extensions.agentcore import builders_storage
from extensions.agentcore.builders_storage import (
    ACCESS_POINTS,
    REQUIRED_ENDPOINT_SERVICES,
    AccessPointSpec,
    access_point_params,
    describe_vpc_endpoints_params,
    ecr_repository_params,
    efs_file_system_params,
    ingress_2049_params,
    missing_endpoints,
    mount_target_params,
    mounts_for_runtime,
    security_group_params,
)
from extensions.agentcore.constants import RUNTIMES
from extensions.agentcore.deploy_config import DeployConfig
from extensions.agentcore.efs import CONFIG_ADMIN_ROOT, CONFIG_ROOT, EFS_ROOT

ROOT = Path(__file__).resolve().parents[2]
MODULE = ROOT / "extensions" / "agentcore" / "builders_storage.py"

KMS_ARN = "arn:aws:kms:us-east-1:123456789012:key/12345678-1234-1234-1234-123456789012"
ROLE_RUNTIMES = tuple(runtime for runtime in RUNTIMES if runtime != "orchestrator")
FS_ID = "fs-0123456789abcdef0"
RUNTIME_SG = "sg-0aaaaaaaaaaaaaaaa"
MOUNT_TARGET_SG = "sg-0bbbbbbbbbbbbbbbb"


def _config(**overrides: Any) -> DeployConfig:
    """A valid `DeployConfig` with tags; `overrides` replace top-level keys of the mapping."""
    data: dict[str, Any] = {
        "region": "us-east-1",
        "account": "123456789012",
        "vpc_id": "vpc-0123456789abcdef0",
        "subnets": ["subnet-0123456789abcdef0", "subnet-0123456789abcdef1"],
        "ecr_prefix": "aa",
        "image_tag": "2026-10-abc1234",
        "store": {"LOREKEEPER_S3_KB_BUCKET": "kb-bucket", "LOREKEEPER_AWS_REGION": "us-east-1"},
        "model_ids": ["us.anthropic.claude-fable-5-1"],
        "tags": {"project": "autonomous-agent", "owner": "edof"},
    }
    data.update(overrides)
    return DeployConfig.from_mapping(data, source="<test>")


def _validate(service: str, operation: str, params: dict[str, Any]) -> None:
    """Raise `ParamValidationError` unless `params` fit the operation's input shape."""
    client = boto3.client(service, region_name="us-east-1")
    shape = client.meta.service_model.operation_model(operation).input_shape
    validate_parameters(params, shape)


def _tag_map(tags: list[dict[str, str]]) -> dict[str, str]:
    assert all(set(tag) == {"Key", "Value"} for tag in tags), tags
    out = {tag["Key"]: tag["Value"] for tag in tags}
    assert len(out) == len(tags), f"duplicate tag keys in {tags}"
    return out


# ---------------------------------------------------------------------------------------------------
# ECR
# ---------------------------------------------------------------------------------------------------


def test_ecr_repositories_one_per_runtime() -> None:
    """Five repositories, one per runtime, under the ECR prefix; scan on push; the operator's tags;
    the KMS key only when configured; each dict fits `CreateRepository`."""
    config = _config()
    params = {runtime: ecr_repository_params(config, runtime) for runtime in RUNTIMES}
    names = [p["repositoryName"] for p in params.values()]
    assert len(names) == 5 and len(set(names)) == 5
    for runtime, p in params.items():
        assert p["repositoryName"] == f"aa/aa-agentcore-{runtime}"
        assert p["repositoryName"] == config.repository_name(runtime)
        assert p["imageScanningConfiguration"] == {"scanOnPush": True}
        assert _tag_map(p["tags"]) == dict(config.tags)
        assert "encryptionConfiguration" not in p, "no KMS key configured, none passed"
        _validate("ecr", "CreateRepository", p)

    with_kms = ecr_repository_params(_config(kms_key_arn=KMS_ARN), "developer")
    assert with_kms["encryptionConfiguration"] == {"encryptionType": "KMS", "kmsKey": KMS_ARN}
    _validate("ecr", "CreateRepository", with_kms)

    with pytest.raises(ValueError, match="unknown runtime"):
        ecr_repository_params(config, "executer")


# ---------------------------------------------------------------------------------------------------
# EFS, mount targets, security groups
# ---------------------------------------------------------------------------------------------------


def test_efs_and_mount_targets_and_security_groups() -> None:
    """The file system is encrypted (KMS only when configured), general purpose, elastic, tagged with
    a `Name`; one mount target per subnet carries the mount-target SG; the two security groups live
    in the configured VPC; the 2049 rule admits TCP 2049 from the runtime SG and nothing else."""
    config = _config()

    efs = efs_file_system_params(config)
    assert efs["Encrypted"] is True
    assert "KmsKeyId" not in efs, "no KMS key configured, none passed"
    assert efs["PerformanceMode"] == "generalPurpose"
    assert efs["ThroughputMode"] == "elastic"
    assert "ProvisionedThroughputInMibps" not in efs
    tags = _tag_map(efs["Tags"])
    assert tags["Name"] and tags["Name"].startswith(config.name_prefix)
    assert {k: v for k, v in tags.items() if k != "Name"} == dict(config.tags)
    assert 1 <= len(efs["CreationToken"]) <= 64
    assert efs == efs_file_system_params(config), "deterministic: the same token on every call"
    _validate("efs", "CreateFileSystem", efs)

    with_kms = efs_file_system_params(_config(kms_key_arn=KMS_ARN))
    assert with_kms["Encrypted"] is True
    assert with_kms["KmsKeyId"] == KMS_ARN
    _validate("efs", "CreateFileSystem", with_kms)

    targets = [mount_target_params(FS_ID, subnet, MOUNT_TARGET_SG) for subnet in config.subnets]
    assert len(targets) == len(config.subnets) == 2
    assert [t["SubnetId"] for t in targets] == list(config.subnets)
    for target in targets:
        assert target["FileSystemId"] == FS_ID
        assert target["SecurityGroups"] == [MOUNT_TARGET_SG]
        _validate("efs", "CreateMountTarget", target)

    runtime_sg = security_group_params(config, "runtime")
    mount_sg = security_group_params(config, "mount_target")
    for sg in (runtime_sg, mount_sg):
        assert sg["VpcId"] == config.vpc_id
        assert sg["Description"]
        assert sg["GroupName"].startswith(config.name_prefix)
        [spec] = sg["TagSpecifications"]
        assert spec["ResourceType"] == "security-group"
        sg_tags = _tag_map(spec["Tags"])
        assert sg_tags["Name"] == sg["GroupName"]
        assert {k: v for k, v in sg_tags.items() if k != "Name"} == dict(config.tags)
        _validate("ec2", "CreateSecurityGroup", sg)
    assert runtime_sg["GroupName"] != mount_sg["GroupName"]
    with pytest.raises(ValueError, match="runtime, mount_target"):
        security_group_params(config, "database")

    rule = ingress_2049_params(MOUNT_TARGET_SG, RUNTIME_SG)
    assert rule["GroupId"] == MOUNT_TARGET_SG
    assert set(rule) == {"GroupId", "IpPermissions"}, "no CidrIp/IpProtocol shortcut, no tags"
    [permission] = rule["IpPermissions"]
    assert permission["IpProtocol"] == "tcp"
    assert permission["FromPort"] == permission["ToPort"] == 2049
    [pair] = permission["UserIdGroupPairs"]
    assert pair["GroupId"] == RUNTIME_SG
    for other_source in ("IpRanges", "Ipv6Ranges", "PrefixListIds"):
        assert other_source not in permission, f"{other_source} would widen the 2049 rule"
    _validate("ec2", "AuthorizeSecurityGroupIngress", rule)


# ---------------------------------------------------------------------------------------------------
# The seven access points and the POSIX scheme
# ---------------------------------------------------------------------------------------------------


def test_seven_access_points_and_the_posix_scheme() -> None:
    """Exactly seven specs: `aa-shared` (owner == POSIX user), one `aa-config-<type>` per runtime
    (POSIX 1000:1000, owner 1001:1001 - the second lock), and `aa-config-admin`, the only one whose
    POSIX user is 1001; `access_point_params` carries the identity, the root and the creation info.
    """
    assert len(ACCESS_POINTS) == 7
    assert all(isinstance(spec, AccessPointSpec) for spec in ACCESS_POINTS)
    by_name = {spec.name: spec for spec in ACCESS_POINTS}
    assert len(by_name) == 7, "names are unique"
    assert set(by_name) == {"aa-shared", "aa-config-admin"} | {
        f"aa-config-{runtime}" for runtime in RUNTIMES
    }
    assert len({spec.root for spec in ACCESS_POINTS}) == 7, "roots are unique"
    assert all(spec.mode == "0755" for spec in ACCESS_POINTS)

    shared = by_name["aa-shared"]
    assert shared.root == "/aa"
    assert (shared.posix_uid, shared.posix_gid) == (1000, 1000)
    assert (shared.owner_uid, shared.owner_gid) == (shared.posix_uid, shared.posix_gid)
    assert shared.mount_path == EFS_ROOT == "/mnt/aa"
    assert set(shared.writers) == set(RUNTIMES), "every runtime writes under /mnt/aa"

    for runtime in RUNTIMES:
        spec = by_name[f"aa-config-{runtime}"]
        assert spec.root == f"/aa-config/{runtime}"
        assert (spec.posix_uid, spec.posix_gid) == (1000, 1000), "the process is the agent user"
        assert (spec.owner_uid, spec.owner_gid) == (1001, 1001), "the directory has a foreign owner"
        assert spec.mount_path == CONFIG_ROOT == "/mnt/aa-config"
        assert spec.writers == (), "nobody writes through a reader access point"

    admin = by_name["aa-config-admin"]
    assert admin.root == "/aa-config"
    assert (admin.posix_uid, admin.posix_gid) == (1001, 1001)
    assert (admin.owner_uid, admin.owner_gid) == (1001, 1001)
    assert admin.mount_path == CONFIG_ADMIN_ROOT == "/mnt/aa-config-admin"
    assert admin.writers == ("orchestrator",)
    assert [spec.name for spec in ACCESS_POINTS if spec.posix_uid == 1001] == ["aa-config-admin"]
    assert [spec.name for spec in ACCESS_POINTS if spec.posix_gid == 1001] == ["aa-config-admin"]

    tags = {"project": "autonomous-agent"}
    for spec in ACCESS_POINTS:
        params = access_point_params(FS_ID, spec, tags)
        assert params["FileSystemId"] == FS_ID
        assert params["PosixUser"] == {"Uid": spec.posix_uid, "Gid": spec.posix_gid}
        assert params["RootDirectory"]["Path"] == spec.root
        assert params["RootDirectory"]["CreationInfo"] == {
            "OwnerUid": spec.owner_uid,
            "OwnerGid": spec.owner_gid,
            "Permissions": "0755",
        }
        assert _tag_map(params["Tags"]) == {"Name": spec.name, **tags}
        assert 1 <= len(params["ClientToken"]) <= 64
        assert params == access_point_params(FS_ID, spec, tags), "deterministic client token"
        _validate("efs", "CreateAccessPoint", params)
    tokens = {access_point_params(FS_ID, spec, tags)["ClientToken"] for spec in ACCESS_POINTS}
    assert len(tokens) == 7, "one idempotency token per access point"

    reader = access_point_params(FS_ID, by_name["aa-config-developer"], {})
    assert reader["PosixUser"]["Uid"] != reader["RootDirectory"]["CreationInfo"]["OwnerUid"]
    writer = access_point_params(FS_ID, admin, {})
    assert writer["PosixUser"]["Uid"] == writer["RootDirectory"]["CreationInfo"]["OwnerUid"]


# ---------------------------------------------------------------------------------------------------
# Which runtime mounts what
# ---------------------------------------------------------------------------------------------------


def test_mounts_for_runtime() -> None:
    """A role runtime mounts two access points - `aa-shared` at `/mnt/aa` and its own
    `aa-config-<type>` at `/mnt/aa-config`; the orchestrator a third, `aa-config-admin` at
    `/mnt/aa-config-admin`; never another type's configuration; never more than the platform's five.
    """
    for runtime in ROLE_RUNTIMES:
        mounts = mounts_for_runtime(runtime)
        assert len(mounts) == 2
        assert [spec.name for spec in mounts] == ["aa-shared", f"aa-config-{runtime}"]
        assert [spec.mount_path for spec in mounts] == ["/mnt/aa", "/mnt/aa-config"]

    # The platform allows two EFS access points per runtime (`At most 2 EFS
    # access point configurations are allowed`), so the orchestrator mounts
    # the shared tree and the admin view of every type's configuration - its own included.
    orchestrator = mounts_for_runtime("orchestrator")
    assert len(orchestrator) == 2
    assert [spec.name for spec in orchestrator] == ["aa-shared", "aa-config-admin"]
    assert [spec.mount_path for spec in orchestrator] == ["/mnt/aa", "/mnt/aa-config-admin"]

    for runtime in RUNTIMES:
        mounts = mounts_for_runtime(runtime)
        assert len(mounts) == 2, "the service admits two EFS access points per runtime (AA-337)"
        paths = [spec.mount_path for spec in mounts]
        assert len(set(paths)) == len(paths), "no two access points at one mount path"
        foreign = [
            spec.name
            for spec in mounts
            if spec.name.startswith("aa-config-")
            and spec.name not in {f"aa-config-{runtime}", "aa-config-admin"}
        ]
        assert foreign == [], f"{runtime} mounts another type's configuration: {foreign}"
        assert all(spec in ACCESS_POINTS for spec in mounts)

    with pytest.raises(ValueError, match="unknown runtime"):
        mounts_for_runtime("executer")


# ---------------------------------------------------------------------------------------------------
# VPC endpoints
# ---------------------------------------------------------------------------------------------------


def _described(*service_names: str, state: str = "available") -> dict[str, Any]:
    return {
        "VpcEndpoints": [
            {
                "VpcEndpointId": f"vpce-{index:017x}",
                "VpcEndpointType": "Gateway" if name.endswith(".s3") else "Interface",
                "VpcId": "vpc-0123456789abcdef0",
                "ServiceName": name,
                "State": state,
            }
            for index, name in enumerate(service_names)
        ],
    }


def test_missing_endpoints() -> None:
    """The required list for `us-east-1` names the eight services; a described set lacking two of
    them reports exactly those two, in the required order; an endpoint being deleted does not count.
    """
    required = REQUIRED_ENDPOINT_SERVICES("us-east-1")
    assert required == (
        "com.amazonaws.us-east-1.bedrock-runtime",
        "com.amazonaws.us-east-1.ecr.api",
        "com.amazonaws.us-east-1.ecr.dkr",
        "com.amazonaws.us-east-1.s3",
        "com.amazonaws.us-east-1.sts",
        "com.amazonaws.us-east-1.logs",
        "com.amazonaws.us-east-1.xray",
        "com.amazonaws.us-east-1.bedrock-agentcore",
    )
    assert REQUIRED_ENDPOINT_SERVICES("eu-west-1")[0] == "com.amazonaws.eu-west-1.bedrock-runtime"

    assert missing_endpoints(required, _described(*required)) == []

    lacking = [name for name in required if not name.endswith((".xray", ".ecr.dkr"))]
    assert missing_endpoints(required, _described(*lacking)) == [
        "com.amazonaws.us-east-1.ecr.dkr",
        "com.amazonaws.us-east-1.xray",
    ]
    assert missing_endpoints(required, {"VpcEndpoints": []}) == list(required)
    assert missing_endpoints(required, {}) == list(required)

    # An endpoint on its way out is not egress the runtimes can use.
    present = _described(*required)
    present["VpcEndpoints"][3]["State"] = "deleting"
    present["VpcEndpoints"][4]["State"] = "failed"
    assert missing_endpoints(required, present) == [
        "com.amazonaws.us-east-1.s3",
        "com.amazonaws.us-east-1.sts",
    ]

    # Paginated results: a sequence of pages reads as one set.
    pages = [_described(*required[:4]), _described(*required[4:])]
    assert missing_endpoints(required, pages) == []

    # A describe call scoped to the configured VPC.
    config = _config()
    describe = describe_vpc_endpoints_params(config)
    assert describe == {"Filters": [{"Name": "vpc-id", "Values": [config.vpc_id]}]}
    _validate("ec2", "DescribeVpcEndpoints", describe)


# ---------------------------------------------------------------------------------------------------
# Purity
# ---------------------------------------------------------------------------------------------------


def test_builders_are_pure_and_json_serialisable() -> None:
    """The module imports neither boto3 nor botocore and performs no I/O (checked on its AST, so
    prose may name them); every builder's result round-trips through `json.dumps`."""
    tree = ast.parse(MODULE.read_text(encoding="utf-8"))
    imported: set[str] = set()
    calls: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                calls.add(func.id)
            elif isinstance(func, ast.Attribute):
                calls.add(func.attr)
    assert not imported & {"boto3", "botocore", "subprocess", "socket", "urllib", "requests"}
    assert not calls & {"open", "read_text", "write_text", "read_bytes", "write_bytes", "run"}

    config = _config(kms_key_arn=KMS_ARN)
    outputs: list[Any] = [
        *(ecr_repository_params(config, runtime) for runtime in RUNTIMES),
        efs_file_system_params(config),
        mount_target_params(FS_ID, config.subnets[0], MOUNT_TARGET_SG),
        security_group_params(config, "runtime"),
        security_group_params(config, "mount_target"),
        ingress_2049_params(MOUNT_TARGET_SG, RUNTIME_SG),
        *(access_point_params(FS_ID, spec, config.tags) for spec in ACCESS_POINTS),
        describe_vpc_endpoints_params(config),
        list(REQUIRED_ENDPOINT_SERVICES(config.region)),
    ]
    for output in outputs:
        assert json.loads(json.dumps(output)) == output
    assert builders_storage.__doc__ and "pure parameter builders" in builders_storage.__doc__


# ---------------------------------------------------------------------------------------------------
# The orchestrator mounts two access points
# ---------------------------------------------------------------------------------------------------


def test_exit_criteria_orchestrator_mounts_two_access_points() -> None:
    """The orchestrator mounts two access points: the shared tree and the admin view."""
    from tests.unit.test_agentcore_builders_runtime import (
        _access_point_arns,
        _create,
        _mentions,
        _policy_for,
    )

    for runtime in RUNTIMES:
        mounts = mounts_for_runtime(runtime)
        assert len(mounts) == 2, runtime
        assert mounts[0].name == "aa-shared"
        assert len(_create(runtime)["filesystemConfigurations"]) == 2, runtime
    assert [spec.name for spec in mounts_for_runtime("orchestrator")] == [
        "aa-shared",
        "aa-config-admin",
    ]
    arns = _access_point_arns()
    orchestrator = _policy_for("orchestrator")
    assert not _mentions(orchestrator, arns["aa-config-orchestrator"])
    assert _mentions(orchestrator, arns["aa-config-admin"])
    for runtime in ROLE_RUNTIMES:
        assert mounts_for_runtime(runtime)[1].name == f"aa-config-{runtime}"
