"""The storage side of `deploy apply` as pure parameter builders.

Every function here returns the exact parameter dict of one control-plane call - `CreateRepository`,
`CreateFileSystem`, `CreateMountTarget`, `CreateSecurityGroup`, `AuthorizeSecurityGroupIngress`,
`CreateAccessPoint`, `DescribeVpcEndpoints` - and nothing here calls AWS, reads a file or imports an
SDK: `deploy.apply` hands the dicts to its injected clients, the way `containers.container_run_argv`
builds a `docker run` that a `Runner` executes, so every parameter can be checked without an account.
The dicts are JSON-serialisable: plain dicts, lists, strings, integers and booleans.

The access-point scheme is the point of the module. `aa-shared`
(root `/aa`) maps every process to the agent user 1000:1000 and creates its root owned by the same
identity, so every runtime reads and writes under `/mnt/aa`. A type's `aa-config-<type>` (root
`/aa-config/<type>`) also maps the process to 1000:1000 but creates the directory owned by
**1001:1001** mode 0755 - a foreign owner, so a write fails on permission bits before IAM is asked;
the role's IAM grant (`builders_runtime`) is the first lock, `ClientMount` without `ClientWrite`, and
this is the second. `aa-config-admin` (root `/aa-config`) is the one access point whose POSIX user
*is* the owner, 1001:1001: the orchestrator writes every type's configuration through it, which is why
it mounts three access points where a role runtime mounts two (`mounts_for_runtime`).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from autonomous_agent.grounding import mcp_servers
from autonomous_agent.grounding.mcp_servers import ServerDeclaration
from extensions.agentcore.constants import RUNTIMES
from extensions.agentcore.deploy_config import DeployConfig
from extensions.agentcore.efs import CONFIG_ADMIN_ROOT, CONFIG_ROOT, EFS_ROOT

#: The identity every image runs as (`USER agent`, uid 1000) - what a reader access point maps the
#: process to - and the foreign owner a configuration directory is created with.
AGENT_UID = 1000
AGENT_GID = 1000
CONFIG_OWNER_UID = 1001
CONFIG_OWNER_GID = 1001
#: The mode of every access-point root: the owner writes, everyone else reads and traverses.
DIRECTORY_MODE = "0755"
#: NFS, the one port a mount-target security group admits.
NFS_PORT = 2049

#: The access-point names (fixed: `builders_runtime`'s IAM policies and the images' mount paths
#: name them, so they do not follow `DeployConfig.name_prefix`).
SHARED_ACCESS_POINT = "aa-shared"
CONFIG_ADMIN_ACCESS_POINT = "aa-config-admin"
#: The root directories on the file system (the mount paths are `efs.EFS_ROOT`, `efs.CONFIG_ROOT`
#: and `efs.CONFIG_ADMIN_ROOT`).
SHARED_ROOT_DIRECTORY = "/aa"
CONFIG_ROOT_DIRECTORY = "/aa-config"

#: The two security groups `apply` creates: the runtimes' (egress to the mount targets and the VPC
#: endpoints) and the mount targets' (ingress 2049 from the runtimes' group only).
SECURITY_GROUPS: tuple[str, ...] = ("runtime", "mount_target")

#: The VPC endpoints a runtime needs with no NAT, as `com.amazonaws.<region>.<suffix>`: Bedrock
#: runtime for the models, ECR api and dkr for the image pull, S3 for the ECR layers and the store
#: buckets (a gateway endpoint), STS for the role, CloudWatch Logs and X-Ray for the OTel exporter,
#: and the AgentCore data plane for the orchestrator's `InvokeAgentRuntime` and the memory calls.
ENDPOINT_SERVICE_SUFFIXES: tuple[str, ...] = (
    "bedrock-runtime",
    "ecr.api",
    "ecr.dkr",
    "s3",
    "sts",
    "logs",
    "xray",
    "bedrock-agentcore",
)
#: The interface endpoint service of the AgentCore gateways, needed when a hosted MCP server is one.
GATEWAY_ENDPOINT_SUFFIX = "bedrock-agentcore.gateway"
#: Of those, the ones created as gateway endpoints (route-table entries); the rest are interface
#: endpoints. `plan` prints the type beside a missing name so the operator creates the right kind.
GATEWAY_SERVICE_SUFFIXES: tuple[str, ...] = ("s3",)
#: `DescribeVpcEndpoints.State` values that mean the endpoint is not (or no longer) usable egress.
_UNUSABLE_ENDPOINT_STATES: frozenset[str] = frozenset(
    {"deleting", "deleted", "rejected", "failed", "expired"}
)


def _known_runtime(runtime: str) -> None:
    if runtime not in RUNTIMES:
        raise ValueError(f"unknown runtime {runtime!r}; one of {', '.join(RUNTIMES)}")


def _known_security_group(which: str) -> None:
    if which not in SECURITY_GROUPS:
        raise ValueError(f"unknown security group {which!r}; one of {', '.join(SECURITY_GROUPS)}")


@dataclass(frozen=True)
class AccessPointSpec:
    """One EFS access point: who the process becomes, what root it sees and how that root is created.

    `posix_uid`/`posix_gid` is the identity every file operation through the access point carries;
    `owner_uid`/`owner_gid`/`mode` is `CreationInfo`, how EFS creates `root` the first time it is
    mounted; `mount_path` is where the runtimes mount it; `writers` names the runtimes whose IAM role
    gets `ClientWrite` through it (`builders_runtime` reads it; a reader access point has none).
    """

    name: str
    root: str
    posix_uid: int
    posix_gid: int
    owner_uid: int
    owner_gid: int
    mode: str
    mount_path: str
    writers: tuple[str, ...]


def config_access_point_name(runtime: str) -> str:
    """`aa-config-<runtime>` for one of `RUNTIMES`."""
    _known_runtime(runtime)
    return f"aa-config-{runtime}"


_SHARED = AccessPointSpec(
    name=SHARED_ACCESS_POINT,
    root=SHARED_ROOT_DIRECTORY,
    posix_uid=AGENT_UID,
    posix_gid=AGENT_GID,
    owner_uid=AGENT_UID,
    owner_gid=AGENT_GID,
    mode=DIRECTORY_MODE,
    mount_path=EFS_ROOT,
    writers=RUNTIMES,
)
_CONFIG_READERS: tuple[AccessPointSpec, ...] = tuple(
    AccessPointSpec(
        name=config_access_point_name(runtime),
        root=f"{CONFIG_ROOT_DIRECTORY}/{runtime}",
        posix_uid=AGENT_UID,
        posix_gid=AGENT_GID,
        owner_uid=CONFIG_OWNER_UID,
        owner_gid=CONFIG_OWNER_GID,
        mode=DIRECTORY_MODE,
        mount_path=CONFIG_ROOT,
        writers=(),
    )
    for runtime in RUNTIMES
)
_CONFIG_ADMIN = AccessPointSpec(
    name=CONFIG_ADMIN_ACCESS_POINT,
    root=CONFIG_ROOT_DIRECTORY,
    posix_uid=CONFIG_OWNER_UID,
    posix_gid=CONFIG_OWNER_GID,
    owner_uid=CONFIG_OWNER_UID,
    owner_gid=CONFIG_OWNER_GID,
    mode=DIRECTORY_MODE,
    mount_path=CONFIG_ADMIN_ROOT,
    writers=("orchestrator",),
)
#: The seven access points, in the order `apply` creates them.
ACCESS_POINTS: tuple[AccessPointSpec, ...] = (_SHARED, *_CONFIG_READERS, _CONFIG_ADMIN)
_ACCESS_POINTS_BY_NAME: dict[str, AccessPointSpec] = {spec.name: spec for spec in ACCESS_POINTS}


def access_point(name: str) -> AccessPointSpec:
    """The spec named `name`; `ValueError` for a name that is not one of the seven."""
    try:
        return _ACCESS_POINTS_BY_NAME[name]
    except KeyError:
        raise ValueError(
            f"unknown access point {name!r}; one of {', '.join(_ACCESS_POINTS_BY_NAME)}"
        ) from None


def mounts_for_runtime(runtime: str) -> tuple[AccessPointSpec, ...]:
    """What a runtime mounts, in `filesystemConfigurations` order - exactly two, the platform's
    ceiling (`At most 2 EFS access point configurations are allowed`): a role
    runtime `aa-shared` at `/mnt/aa` and its own `aa-config-<runtime>` at `/mnt/aa-config`; the
    orchestrator `aa-shared` and `aa-config-admin` at `/mnt/aa-config-admin`, the writable view of
    every type's configuration through which it also reads its own - never another type's reader
    access point."""
    _known_runtime(runtime)
    if runtime == "orchestrator":
        return (_SHARED, _CONFIG_ADMIN)
    return (_SHARED, access_point(config_access_point_name(runtime)))


# ---------------------------------------------------------------------------------------------------
# ECR
# ---------------------------------------------------------------------------------------------------


def ecr_repository_params_named(
    name: str, tags: Mapping[str, str], kms_key_arn: str | None = None
) -> dict[str, Any]:
    """`ecr.create_repository` for the repository `name`: scanned on push, mutable tags (a build
    re-points a tag it has pushed before), the operator's tags, the KMS key when one is configured
    (ECR's default is otherwise SSE-S3)."""
    params: dict[str, Any] = {
        "repositoryName": name,
        "imageTagMutability": "MUTABLE",
        "imageScanningConfiguration": {"scanOnPush": True},
        "tags": _tags(tags),
    }
    if kms_key_arn:
        params["encryptionConfiguration"] = {"encryptionType": "KMS", "kmsKey": kms_key_arn}
    return params


def ecr_repository_params(config: DeployConfig, runtime: str) -> dict[str, Any]:
    """`ecr.create_repository` for one runtime's image: `<ecr_prefix>/aa-agentcore-<runtime>`, with
    the parameters every repository of the deployment is created with."""
    return ecr_repository_params_named(
        config.repository_name(runtime), config.tags, config.kms_key_arn
    )


# ---------------------------------------------------------------------------------------------------
# EFS: file system, mount targets, access points
# ---------------------------------------------------------------------------------------------------


def file_system_name(config: DeployConfig) -> str:
    """The file system's `Name` tag and creation token: `<name_prefix>-agentcore`."""
    return f"{config.name_prefix}-agentcore"


def efs_file_system_params(config: DeployConfig) -> dict[str, Any]:
    """`efs.create_file_system`: encrypted (with the configured KMS key, else the service key),
    general purpose, elastic throughput, tagged `Name` plus the operator's tags. The creation token
    is the name, so a repeated `apply` asks for the same file system rather than a second one."""
    params: dict[str, Any] = {
        "CreationToken": file_system_name(config),
        "PerformanceMode": "generalPurpose",
        "Encrypted": True,
        "ThroughputMode": "elastic",
        "Tags": _tags(config.tags, name=file_system_name(config)),
    }
    if config.kms_key_arn:
        params["KmsKeyId"] = config.kms_key_arn
    return params


def mount_target_params(
    file_system_id: str, subnet_id: str, security_group_id: str
) -> dict[str, Any]:
    """`efs.create_mount_target` in one subnet, guarded by the mount-target security group."""
    return {
        "FileSystemId": file_system_id,
        "SubnetId": subnet_id,
        "SecurityGroups": [security_group_id],
    }


def access_point_params(
    file_system_id: str, spec: AccessPointSpec, tags: Mapping[str, str]
) -> dict[str, Any]:
    """`efs.create_access_point` for `spec`: the POSIX identity the process gets, the root it sees and
    `CreationInfo` (owner and mode) EFS creates that root with. The client token is the access point's
    name on this file system, so a repeated `apply` is answered with the existing access point."""
    return {
        "ClientToken": f"{spec.name}-{file_system_id}",
        "FileSystemId": file_system_id,
        "PosixUser": {"Uid": spec.posix_uid, "Gid": spec.posix_gid},
        "RootDirectory": {
            "Path": spec.root,
            "CreationInfo": {
                "OwnerUid": spec.owner_uid,
                "OwnerGid": spec.owner_gid,
                "Permissions": spec.mode,
            },
        },
        "Tags": _tags(tags, name=spec.name),
    }


# ---------------------------------------------------------------------------------------------------
# EC2: security groups, the 2049 rule, the VPC endpoints
# ---------------------------------------------------------------------------------------------------


def security_group_name(config: DeployConfig, which: str) -> str:
    """`<name_prefix>-agentcore-runtime` or `<name_prefix>-agentcore-efs`."""
    _known_security_group(which)
    suffix = "runtime" if which == "runtime" else "efs"
    return f"{config.name_prefix}-agentcore-{suffix}"


def security_group_params(config: DeployConfig, which: str) -> dict[str, Any]:
    """`ec2.create_security_group` in the configured VPC for `runtime` (the sessions' network
    interfaces) or `mount_target` (the file system's). Neither carries a rule here: a new group's
    egress is open, and the one ingress rule is `ingress_2049_params`."""
    _known_security_group(which)
    name = security_group_name(config, which)
    description = (
        "AgentCore runtime sessions of the autonomous agent (egress to EFS and the VPC endpoints)"
        if which == "runtime"
        else "EFS mount targets of the autonomous agent (NFS from the runtime security group only)"
    )
    return {
        "GroupName": name,
        "Description": description,
        "VpcId": config.vpc_id,
        "TagSpecifications": [
            {"ResourceType": "security-group", "Tags": _tags(config.tags, name=name)}
        ],
    }


def ingress_2049_params(mount_target_sg: str, runtime_sg: str) -> dict[str, Any]:
    """`ec2.authorize_security_group_ingress` on the mount-target group: TCP 2049 from the runtime
    group and nothing else - no CIDR, no prefix list, no second port."""
    return {
        "GroupId": mount_target_sg,
        "IpPermissions": [
            {
                "IpProtocol": "tcp",
                "FromPort": NFS_PORT,
                "ToPort": NFS_PORT,
                "UserIdGroupPairs": [
                    {
                        "GroupId": runtime_sg,
                        "Description": "NFS from the AgentCore runtime sessions",
                    }
                ],
            }
        ],
    }


def REQUIRED_ENDPOINT_SERVICES(region: str) -> tuple[str, ...]:
    """The VPC endpoint service names a runtime in `region` needs when the VPC has no NAT, in
    `ENDPOINT_SERVICE_SUFFIXES` order. (Upper-case because it reads as the per-region constant it
    is.)"""
    return tuple(f"com.amazonaws.{region}.{suffix}" for suffix in ENDPOINT_SERVICE_SUFFIXES)


def hosted_endpoint_services(
    region: str,
    declarations: Mapping[str, ServerDeclaration] | Iterable[ServerDeclaration],
) -> tuple[str, ...]:
    """The VPC endpoint service names the declared hosted servers add to
    `REQUIRED_ENDPOINT_SERVICES(region)`: the gateway service when a gateway of `region` is
    declared. A hosted runtime is reached through the AgentCore data plane, which is required
    already; a server of another region is reached through NAT only and adds nothing."""
    declared = declarations.values() if isinstance(declarations, Mapping) else declarations
    gateway = any(
        declaration.hosted
        and mcp_servers.target_of(declaration) == mcp_servers.GATEWAY
        and mcp_servers.region_of(declaration) == region
        for declaration in declared
    )
    return (f"com.amazonaws.{region}.{GATEWAY_ENDPOINT_SUFFIX}",) if gateway else ()


def endpoint_type(service_name: str) -> str:
    """`Gateway` for the S3 endpoint, `Interface` for every other required service."""
    suffix = service_name.rsplit(".", 1)[-1]
    return "Gateway" if suffix in GATEWAY_SERVICE_SUFFIXES else "Interface"


def describe_vpc_endpoints_params(config: DeployConfig) -> dict[str, Any]:
    """`ec2.describe_vpc_endpoints` scoped to the configured VPC."""
    return {"Filters": [{"Name": "vpc-id", "Values": [config.vpc_id]}]}


def describe_route_tables_params(config: DeployConfig) -> dict[str, Any]:
    """`ec2.describe_route_tables` scoped to the configured VPC."""
    return {"Filters": [{"Name": "vpc-id", "Values": [config.vpc_id]}]}


def nat_egress(
    route_tables: Iterable[Mapping[str, Any]], subnets: Iterable[str]
) -> dict[str, str | None]:
    """Per subnet, the NAT gateway its `0.0.0.0/0` route goes to, or `None`. A subnet
    without an explicit association uses the VPC's main route table, as EC2 does."""
    tables = list(route_tables)

    def nat_of(table: Mapping[str, Any]) -> str | None:
        for route in table.get("Routes", ()):
            if route.get("DestinationCidrBlock") == "0.0.0.0/0" and route.get("NatGatewayId"):
                return str(route["NatGatewayId"])
        return None

    explicit: dict[str, Mapping[str, Any]] = {}
    main: Mapping[str, Any] | None = None
    for table in tables:
        for association in table.get("Associations", ()):
            if association.get("SubnetId"):
                explicit[str(association["SubnetId"])] = table
            elif association.get("Main"):
                main = table
    answer: dict[str, str | None] = {}
    for subnet in subnets:
        chosen = explicit.get(subnet, main)
        answer[subnet] = nat_of(chosen) if chosen is not None else None
    return answer


def missing_endpoints(
    required: Iterable[str],
    described: Mapping[str, Any] | Iterable[Mapping[str, Any]],
) -> list[str]:
    """The names in `required` that `described` - one `describe_vpc_endpoints` result or a sequence
    of its pages - holds no usable endpoint for, in `required` order without repeats. An endpoint
    that is deleting, deleted, rejected, failed or expired does not count as present."""
    pages: Iterable[Mapping[str, Any]]
    pages = [described] if isinstance(described, Mapping) else described
    present: set[str] = set()
    for page in pages:
        for endpoint in page.get("VpcEndpoints", ()):
            state = str(endpoint.get("State", "")).lower()
            if state in _UNUSABLE_ENDPOINT_STATES:
                continue
            name = endpoint.get("ServiceName")
            if name:
                present.add(name)
    missing: list[str] = []
    for name in required:
        if name not in present and name not in missing:
            missing.append(name)
    return missing


# ---------------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------------


def _tags(tags: Mapping[str, str], *, name: str | None = None) -> list[dict[str, str]]:
    """The `[{"Key", "Value"}]` list every create call takes; a `Name` first when given (and it wins
    over a `Name` among the operator's tags, so the resource is called what the deploy calls it)."""
    out: list[dict[str, str]] = []
    if name is not None:
        out.append({"Key": "Name", "Value": name})
    out.extend(
        {"Key": key, "Value": value}
        for key, value in tags.items()
        if not (name is not None and key == "Name")
    )
    return out
