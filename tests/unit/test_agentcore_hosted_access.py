"""The grants hosted MCP servers need on the AgentCore execution roles: the statements of the
builders, the lines `plan` prints, and `access`, which brings each role's policy to exactly the
declared servers. Everything runs over the fake account of the deploy command tests; nothing calls
AWS.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pytest

from autonomous_agent import project_config
from autonomous_agent.grounding import mcp_servers
from autonomous_agent.grounding.mcp_servers import ServerDeclaration
from extensions.agentcore import deploy
from extensions.agentcore.builders_runtime import hosted_statements, runtime_policy
from extensions.agentcore.builders_storage import (
    REQUIRED_ENDPOINT_SERVICES,
    hosted_endpoint_services,
)
from extensions.agentcore.constants import RUNTIMES
from extensions.agentcore.deploy import EXIT_NOT_DEPLOYED, EXIT_OK, Deployer, access_main
from extensions.agentcore.deploy_state import DeploymentState
from tests.unit.test_agentcore_builders_runtime import (
    LOG_GROUP_ARN,
    MEMORY_ARN,
    _access_point_arns,
    _policy_for,
    _runtime_arns,
)
from tests.unit.test_agentcore_deploy_commands import (
    ACCOUNT,
    REGION,
    FakeAccount,
    Harness,
    _AwsError,
    _config,
    _write_config,
)

GATEWAY_ID = "lorekeeper-gw-abc123"
GATEWAY_URL = f"https://{GATEWAY_ID}.gateway.bedrock-agentcore.{REGION}.amazonaws.com/mcp"
GATEWAY_ARN = f"arn:aws:bedrock-agentcore:{REGION}:{ACCOUNT}:gateway/{GATEWAY_ID}"
GATEWAY_SERVICE = f"com.amazonaws.{REGION}.bedrock-agentcore.gateway"
SERVED_ARN = f"arn:aws:bedrock-agentcore:{REGION}:{ACCOUNT}:runtime/docs_server-0123456789"
SERVED_URL = (
    f"https://bedrock-agentcore.{REGION}.amazonaws.com/runtimes/{quote(SERVED_ARN, safe='')}"
    "/invocations?qualifier=DEFAULT"
)
INVOKE_GATEWAY = "bedrock-agentcore:InvokeGateway"
INVOKE_RUNTIME = "bedrock-agentcore:InvokeAgentRuntime"
ROLE_RUNTIMES = ("business", "architect", "developer")
NAT_TABLES = [
    {
        "Associations": [{"Main": True}],
        "Routes": [{"DestinationCidrBlock": "0.0.0.0/0", "NatGatewayId": "nat-0123456789abcdef0"}],
    }
]


def _lorekeeper() -> ServerDeclaration:
    return ServerDeclaration(name="lorekeeper", transport="http", url=GATEWAY_URL, arms=("b", "x"))


def _docs(*arms: str) -> ServerDeclaration:
    return ServerDeclaration(name="team-docs", transport="http", url=SERVED_URL, arms=arms)


def _servers(*declared: ServerDeclaration) -> dict[str, ServerDeclaration]:
    return {decl.name: decl for decl in declared}


def _mcp(document: Any) -> list[dict[str, Any]]:
    return [s for s in document["Statement"] if str(s.get("Sid", "")).startswith("Mcp")]


def _policy(runtime: str, hosted: Any) -> dict[str, Any]:
    return runtime_policy(
        runtime,
        _config(),
        access_point_arns=_access_point_arns(),
        memory_arn=MEMORY_ARN,
        runtime_arns=_runtime_arns() if runtime == "orchestrator" else None,
        log_group_arn=LOG_GROUP_ARN,
        hosted=hosted,
    )


class PolicyAccount(FakeAccount):
    """The fake account with the inline policies kept: what was put is what is read back, as a
    URL-encoded string for one role and as a document for the others, the two forms IAM clients
    answer."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.policies: dict[tuple[str, str], dict[str, Any]] = {}

    def _iam_put_role_policy(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        key = (kwargs["RoleName"], kwargs["PolicyName"])
        self.policies[key] = json.loads(kwargs["PolicyDocument"])
        return {}

    def _iam_get_role_policy(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        key = (kwargs["RoleName"], kwargs["PolicyName"])
        if key not in self.policies:
            raise _AwsError("NoSuchEntity", kwargs["PolicyName"])
        document: Any = self.policies[key]
        if kwargs["RoleName"].endswith("-arm"):
            document = quote(json.dumps(document))
        return {"RoleName": key[0], "PolicyName": key[1], "PolicyDocument": document}

    def mcp_sids(self, role: str) -> list[str]:
        return [s["Sid"] for s in _mcp(self.policies[(role, f"{role}-policy")])]


def _deployed(
    tmp_path: Path, servers: dict[str, ServerDeclaration], **account_kwargs: Any
) -> tuple[PolicyAccount, Harness, DeploymentState]:
    """An account and a state a first `apply` filled with `servers` declared; the log cleared."""
    account = PolicyAccount(**account_kwargs)
    harness = Harness(account, tmp_path)
    state = DeploymentState.empty()
    _deployer(harness, state, servers).apply()
    account.log.clear()
    harness.lines.clear()
    return account, harness, state


def _deployer(
    harness: Harness, state: DeploymentState, servers: dict[str, ServerDeclaration] | None
) -> Deployer:
    return Deployer(
        harness.config,
        state,
        harness.account.clients,
        builder=harness.builder,
        pusher=harness.pusher,
        login=harness.login,
        sleep=harness.sleeps.append,
        out=harness.lines.append,
        state_path=harness.state_path,
        servers=servers,
    )


def _access_lines(harness: Harness, verb: str) -> list[str]:
    return [line for line in harness.lines if line.startswith("access: ") and f": {verb} " in line]


# --- the builders -----------------------------------------------------------------------------------


def test_policy_without_declarations_is_unchanged() -> None:
    stdio = ServerDeclaration(name="local-tool", command="tool", arms=("a", "b", "x"))
    for runtime in RUNTIMES:
        today = _policy_for(runtime)
        assert _policy(runtime, ()) == today
        assert hosted_statements(runtime, {}, ACCOUNT) == []
        assert hosted_statements(runtime, _servers(stdio), ACCOUNT) == []
        assert _policy(runtime, hosted_statements(runtime, _servers(stdio), ACCOUNT)) == today
        assert _mcp(today) == []


def test_lorekeeper_gateway_statement_on_every_runtime() -> None:
    servers = _servers(_lorekeeper())
    wanted = {
        "Sid": "McpLorekeeper",
        "Effect": "Allow",
        "Action": [INVOKE_GATEWAY],
        "Resource": [GATEWAY_ARN],
    }
    assert mcp_servers.iam_statement(_lorekeeper(), ACCOUNT) == wanted
    for runtime in RUNTIMES:
        statements = hosted_statements(runtime, servers, ACCOUNT)
        assert statements == [wanted]
        document = _policy(runtime, statements)
        assert document["Statement"][-1] == wanted
        assert document["Statement"][:-1] == _policy_for(runtime)["Statement"]


def test_other_server_statement_follows_its_arms() -> None:
    def granted(*arms: str) -> set[str]:
        servers = _servers(_docs(*arms))
        return {r for r in RUNTIMES if hosted_statements(r, servers, ACCOUNT)}

    assert granted("a") == {"arm", "orchestrator"}
    assert granted("b") == {"arm", "orchestrator"}
    assert granted("x") == {*ROLE_RUNTIMES, "orchestrator"}
    assert granted("a", "b", "x") == set(RUNTIMES)
    assert granted() == {"orchestrator"}

    both = _servers(_docs("a"), _lorekeeper())
    assert [s["Sid"] for s in hosted_statements("arm", both, ACCOUNT)] == [
        "McpLorekeeper",
        "McpTeamDocs",
    ]
    assert [s["Sid"] for s in hosted_statements("developer", both, ACCOUNT)] == ["McpLorekeeper"]
    assert hosted_statements("arm", both.values(), ACCOUNT) == hosted_statements(
        "arm", both, ACCOUNT
    )


def test_runtime_target_grants_the_arn_and_its_endpoints() -> None:
    servers = _servers(_docs("x"))
    (statement,) = hosted_statements("developer", servers, ACCOUNT)
    assert statement == {
        "Sid": "McpTeamDocs",
        "Effect": "Allow",
        "Action": [INVOKE_RUNTIME],
        "Resource": [SERVED_ARN, f"{SERVED_ARN}/runtime-endpoint/*"],
    }
    assert statement == mcp_servers.iam_statement(_docs("x"), ACCOUNT)

    # A runtime is reached through the AgentCore data-plane endpoint, which is required anyway.
    assert hosted_endpoint_services(REGION, servers) == ()
    assert f"com.amazonaws.{REGION}.bedrock-agentcore" in REQUIRED_ENDPOINT_SERVICES(REGION)
    assert hosted_endpoint_services(REGION, _servers(_lorekeeper())) == (GATEWAY_SERVICE,)
    assert hosted_endpoint_services(REGION, _servers(_lorekeeper(), _docs("x"))) == (
        GATEWAY_SERVICE,
    )
    # A gateway of another region is reached through NAT only.
    assert hosted_endpoint_services("eu-west-1", _servers(_lorekeeper())) == ()
    stdio = ServerDeclaration(name="lorekeeper", url=GATEWAY_URL)
    assert hosted_endpoint_services(REGION, _servers(stdio)) == ()
    assert hosted_endpoint_services(REGION, {}) == ()


# --- plan -------------------------------------------------------------------------------------------


def test_plan_prints_the_statements_and_the_missing_gateway_endpoint(tmp_path: Path) -> None:
    account = PolicyAccount()
    harness = Harness(account, tmp_path)
    servers = _servers(_lorekeeper(), _docs("a"))

    plan = _deployer(harness, DeploymentState.empty(), servers).plan()

    every_role = ", ".join(f"aa-agentcore-{r}" for r in RUNTIMES)
    assert (
        f"plan: mcp server lorekeeper: {INVOKE_GATEWAY} on {GATEWAY_ARN} -> {every_role}"
        in harness.lines
    )
    assert (
        f"plan: mcp server team-docs: {INVOKE_RUNTIME} on {SERVED_ARN}, "
        f"{SERVED_ARN}/runtime-endpoint/* -> aa-agentcore-arm, aa-agentcore-orchestrator"
        in harness.lines
    )
    assert plan.missing_endpoints == ((GATEWAY_SERVICE, "Interface"),)
    assert any(
        f"missing VPC endpoint {GATEWAY_SERVICE} (Interface)" in line for line in harness.lines
    )
    assert not account.calls("iam")

    # Without a declaration no server line and no gateway endpoint.
    harness.lines.clear()
    plan = _deployer(harness, DeploymentState.empty(), None).plan()
    assert plan.missing_endpoints == ()
    assert not any("mcp server" in line for line in harness.lines)

    # With the gateway endpoint in the VPC nothing is missing.
    present = PolicyAccount(vpc_endpoints=[*REQUIRED_ENDPOINT_SERVICES(REGION), GATEWAY_SERVICE])
    plan = _deployer(Harness(present, tmp_path), DeploymentState.empty(), servers).plan()
    assert plan.missing_endpoints == ()


def test_plan_requires_no_gateway_endpoint_behind_nat(tmp_path: Path) -> None:
    account = PolicyAccount(route_tables=NAT_TABLES)
    harness = Harness(account, tmp_path)

    plan = _deployer(harness, DeploymentState.empty(), _servers(_lorekeeper())).plan()

    assert plan.missing_endpoints == ()
    assert plan.egress_nat == ("nat-0123456789abcdef0",)
    assert not any("missing VPC endpoint" in line for line in harness.lines)
    assert any("mcp server lorekeeper" in line for line in harness.lines)


# --- access -----------------------------------------------------------------------------------------


def test_access_dry_run_prints_add_and_puts_nothing(tmp_path: Path) -> None:
    account, harness, state = _deployed(tmp_path, {})
    before = copy.deepcopy(account.policies)

    differed = _deployer(harness, state, _servers(_lorekeeper())).access(dry_run=True)

    assert differed is True
    assert _access_lines(harness, "add") == [
        f"access: aa-agentcore-{r}: add McpLorekeeper {INVOKE_GATEWAY} on {GATEWAY_ARN}"
        for r in RUNTIMES
    ]
    assert not account.calls("iam", "put_role_policy")
    assert account.policies == before
    assert len(account.calls("iam", "get_role_policy")) == len(RUNTIMES)
    assert any(
        f"missing VPC endpoint {GATEWAY_SERVICE} (Interface)" in line for line in harness.lines
    )

    # A role without an inline policy has no statement yet.
    account.policies.clear()
    harness.lines.clear()
    assert _deployer(harness, state, _servers(_lorekeeper())).access(dry_run=True) is True
    assert len(_access_lines(harness, "add")) == len(RUNTIMES)


def test_access_puts_the_policy_when_a_statement_is_missing(tmp_path: Path) -> None:
    account, harness, state = _deployed(tmp_path, {}, route_tables=NAT_TABLES)
    servers = _servers(_docs("a"))

    differed = _deployer(harness, state, servers).access(dry_run=False)

    assert differed is True
    put = [c.kwargs["RoleName"] for c in account.calls("iam", "put_role_policy")]
    assert sorted(put) == ["aa-agentcore-arm", "aa-agentcore-orchestrator"]
    for runtime in RUNTIMES:
        role = f"aa-agentcore-{runtime}"
        expected = ["McpTeamDocs"] if runtime in ("arm", "orchestrator") else []
        assert account.mcp_sids(role) == expected
    assert _access_lines(harness, "add") == [
        f"access: aa-agentcore-{r}: add McpTeamDocs {INVOKE_RUNTIME} on {SERVED_ARN}, "
        f"{SERVED_ARN}/runtime-endpoint/*"
        for r in RUNTIMES
        if r in ("arm", "orchestrator")
    ]
    # A runtime target needs no endpoint beyond the required ones, so none is looked up.
    assert not account.calls("ec2")
    assert not any("VPC endpoint" in line for line in harness.lines)


def test_access_removes_a_statement_no_longer_declared(tmp_path: Path) -> None:
    account, harness, state = _deployed(tmp_path, _servers(_lorekeeper(), _docs("x")))
    assert account.mcp_sids("aa-agentcore-developer") == ["McpLorekeeper", "McpTeamDocs"]
    others = {
        key: [s for s in doc["Statement"] if s not in _mcp(doc)]
        for key, doc in account.policies.items()
    }

    differed = _deployer(harness, state, _servers(_lorekeeper())).access(dry_run=False)

    assert differed is True
    removed = _access_lines(harness, "remove")
    assert removed == [
        f"access: aa-agentcore-{r}: remove McpTeamDocs {INVOKE_RUNTIME} on {SERVED_ARN}, "
        f"{SERVED_ARN}/runtime-endpoint/*"
        for r in RUNTIMES
        if r != "arm"
    ]
    assert len(_access_lines(harness, "unchanged")) == len(RUNTIMES)
    put = [c.kwargs["RoleName"] for c in account.calls("iam", "put_role_policy")]
    assert "aa-agentcore-arm" not in put and len(put) == len(RUNTIMES) - 1
    for (role, _name), document in account.policies.items():
        assert account.mcp_sids(role) == ["McpLorekeeper"]
        assert [s for s in document["Statement"] if s not in _mcp(document)] == others[
            (role, _name)
        ]

    # A statement whose resource moved is replaced.
    harness.lines.clear()
    moved = ServerDeclaration(
        name="lorekeeper",
        transport="http",
        url=GATEWAY_URL.replace(GATEWAY_ID, "lorekeeper-gw-next"),
    )
    assert _deployer(harness, state, _servers(moved)).access(dry_run=True) is True
    assert len(_access_lines(harness, "replace")) == len(RUNTIMES)


def test_access_is_unchanged_on_a_second_run(tmp_path: Path) -> None:
    account, harness, state = _deployed(tmp_path, {}, route_tables=NAT_TABLES)
    servers = _servers(_lorekeeper(), _docs("b", "x"))
    assert _deployer(harness, state, servers).access(dry_run=False) is True
    account.log.clear()
    harness.lines.clear()

    differed = _deployer(harness, state, servers).access(dry_run=False)

    assert differed is False
    assert not account.calls("iam", "put_role_policy")
    assert not _access_lines(harness, "add") and not _access_lines(harness, "remove")
    assert len(_access_lines(harness, "unchanged")) == 2 * len(RUNTIMES)
    assert not any("missing VPC endpoint" in line for line in harness.lines)
    assert any("NAT" in line for line in harness.lines)


def test_apply_and_access_write_the_same_policy(tmp_path: Path) -> None:
    servers = _servers(_lorekeeper(), _docs("a", "x"))
    applied, _harness, _state = _deployed(tmp_path / "applied", servers)
    account, harness, state = _deployed(tmp_path / "access", {})
    assert account.policies != applied.policies

    assert _deployer(harness, state, servers).access(dry_run=False) is True

    assert account.policies == applied.policies
    for runtime in RUNTIMES:
        role = f"aa-agentcore-{runtime}"
        assert _mcp(account.policies[(role, f"{role}-policy")]) == hosted_statements(
            runtime, servers, ACCOUNT
        )


# --- access_main ------------------------------------------------------------------------------------


def test_access_main_without_a_deployment_reports_not_deployed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert EXIT_NOT_DEPLOYED not in (
        deploy.EXIT_OK,
        deploy.EXIT_FAILED,
        deploy.EXIT_CONFIGURATION,
        deploy.EXIT_INTERRUPTED,
    )
    assert "EXIT_NOT_DEPLOYED" in deploy.__all__ and "access_main" in deploy.__all__
    account = PolicyAccount()
    lines: list[str] = []

    # No `[agentcore.deploy]` to read.
    missing = {project_config.CONFIG_PATH_ENV: str(tmp_path / "missing.toml")}
    code = access_main(
        env=missing, out=lines.append, clients=account.clients, state_path=tmp_path / "none.json"
    )
    assert code == EXIT_NOT_DEPLOYED

    # A deploy input and a state that records no role.
    config_path = _write_config(tmp_path / "autonomous_agent.toml")
    with config_path.open("a", encoding="utf-8") as handle:
        handle.write(f'\n[mcp_servers.lorekeeper]\ntransport = "http"\nurl = "{GATEWAY_URL}"\n')
    env = {project_config.CONFIG_PATH_ENV: str(config_path)}
    code = access_main(
        env=env, out=lines.append, clients=account.clients, state_path=tmp_path / "none.json"
    )
    assert code == EXIT_NOT_DEPLOYED
    assert not account.log
    assert len(lines) == 2 and all(line.startswith("access: ") for line in lines)
    captured = capsys.readouterr()
    assert captured.err == "" and "error" not in "\n".join(lines).lower()

    # With a recorded deployment the declarations of the file are what the roles get.
    (tmp_path / "run").mkdir()
    deployed, harness, _state = _deployed(tmp_path / "run", {})
    lines.clear()
    code = access_main(
        env=env,
        dry_run=True,
        out=lines.append,
        clients=deployed.clients,
        state_path=harness.state_path,
    )
    assert code == EXIT_OK
    assert f"access: aa-agentcore-arm: add McpLorekeeper {INVOKE_GATEWAY} on {GATEWAY_ARN}" in lines
    assert not deployed.calls("iam", "put_role_policy")
    code = access_main(
        env=env, out=lines.append, clients=deployed.clients, state_path=harness.state_path
    )
    assert code == EXIT_OK
    assert len(deployed.calls("iam", "put_role_policy")) == len(RUNTIMES)

    # A session of another account is the configuration error `main` reports.
    other = PolicyAccount(account="210987654321")
    code = access_main(
        env=env, out=lines.append, clients=other.clients, state_path=harness.state_path
    )
    assert code == deploy.EXIT_CONFIGURATION
    assert "210987654321" in capsys.readouterr().err
