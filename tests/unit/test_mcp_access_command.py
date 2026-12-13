"""The `mcp-access` command: what each hosted server needs, the local identity's check, the deploy."""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pytest

from autonomous_agent import cli, mcp_access, processes
from autonomous_agent import project_config as pc
from autonomous_agent.grounding import mcp_servers as ms
from autonomous_agent.grounding.hosted_mcp_bridge import BridgeError

ACCOUNT = "123456789012"
OTHER_ACCOUNT = "999999999999"
USER_ARN = f"arn:aws:iam::{ACCOUNT}:user/operator"
STORE_ARN = f"arn:aws:sts::{OTHER_ACCOUNT}:assumed-role/store/session"
GATEWAY_URL = "https://lk-gw-abc123.gateway.bedrock-agentcore.eu-west-1.amazonaws.com/mcp"
GATEWAY_ARN = f"arn:aws:bedrock-agentcore:eu-west-1:{ACCOUNT}:gateway/lk-gw-abc123"
RUNTIME_ARN = f"arn:aws:bedrock-agentcore:us-east-1:{ACCOUNT}:runtime/my_server-AbC123"
RUNTIME_URL = (
    "https://bedrock-agentcore.us-east-1.amazonaws.com/runtimes/"
    f"{quote(RUNTIME_ARN, safe='')}/invocations?qualifier=DEFAULT"
)
GATEWAY = f'[mcp_servers.lorekeeper]\ntransport = "http"\nurl = "{GATEWAY_URL}"\n'
RUNTIME = f'[mcp_servers.docs]\ntransport = "http"\nurl = "{RUNTIME_URL}"\ntools = ["read"]\n'
NOT_DEPLOYED = 3


def _env(tmp_path: Path, text: str, **more: str) -> dict[str, str]:
    path = tmp_path / "operator.toml"
    path.write_text(text, encoding="utf-8")
    return {pc.CONFIG_PATH_ENV: str(path), **more}


def _args(dry_run: bool = False, state: str | None = None) -> argparse.Namespace:
    return argparse.Namespace(command="mcp-access", dry_run=dry_run, state=state)


class Seams:
    """The three seams of `run`, recording what they were asked."""

    def __init__(
        self,
        *,
        refused: dict[str, BridgeError] | None = None,
        deploy_code: int = 0,
        deploy_lines: tuple[str, ...] = (),
    ) -> None:
        self.refused = refused or {}
        self.deploy_code = deploy_code
        self.deploy_lines = deploy_lines
        self.probed: list[tuple[str, str | None]] = []
        self.identified: list[str | None] = []
        self.deployed: list[tuple[bool, Any]] = []
        self.lines: list[str] = []

    def prober(self, decl: ms.ServerDeclaration, profile: str | None) -> list[str]:
        self.probed.append((decl.name, profile))
        if decl.name in self.refused:
            raise self.refused[decl.name]
        return ["search_code", "search_docs", "get_document"]

    def identity(self, profile: str | None) -> tuple[str, str]:
        self.identified.append(profile)
        return (STORE_ARN, OTHER_ACCOUNT) if profile else (USER_ARN, ACCOUNT)

    def deploy_access(
        self, env: Any, dry_run: bool, out: Callable[[str], object], state_path: Any
    ) -> int:
        self.deployed.append((dry_run, state_path))
        for line in self.deploy_lines:
            out(line)
        return self.deploy_code

    def run(self, env: dict[str, str], args: argparse.Namespace | None = None) -> int:
        return mcp_access.run(
            args or _args(),
            env=env,
            out=self.lines.append,
            prober=self.prober,
            identity=self.identity,
            deploy_access=self.deploy_access,
        )


def test_no_hosted_declaration_is_nothing_to_do(tmp_path: Path) -> None:
    seams = Seams()
    assert seams.run(_env(tmp_path, "")) == 0
    assert seams.lines == ["mcp-access: no hosted server is declared - nothing to do"]
    assert (seams.probed, seams.identified, seams.deployed) == ([], [], [])


def test_configuration_finding_exits_2_and_changes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seams = Seams()
    env = _env(tmp_path, '[mcp_servers.docs]\ntransport = "http"\n')
    assert seams.run(env) == 2
    errors = capsys.readouterr().err.splitlines()
    assert errors == [f"mcp-access: {finding}" for finding in ms.findings(pc.merged(env))]
    assert errors and "[mcp_servers.docs] `url` is not set" in errors[0]
    assert (seams.lines, seams.probed, seams.identified, seams.deployed) == ([], [], [], [])


def test_prints_action_and_resource_per_declaration(tmp_path: Path) -> None:
    seams = Seams()
    assert seams.run(_env(tmp_path, GATEWAY + RUNTIME)) == 0
    assert (
        f"mcp-access: lorekeeper (gateway) needs bedrock-agentcore:InvokeGateway on {GATEWAY_ARN}"
        in seams.lines
    )
    assert (
        "mcp-access: docs (runtime) needs bedrock-agentcore:InvokeAgentRuntime on "
        f"{RUNTIME_ARN}, {RUNTIME_ARN}/runtime-endpoint/*" in seams.lines
    )


def test_local_identity_that_can_call_is_reported(tmp_path: Path) -> None:
    seams = Seams()
    assert seams.run(_env(tmp_path, RUNTIME)) == 0
    assert f"mcp-access: local identity {USER_ARN}: can call docs (3 tools)" in seams.lines
    assert seams.probed == [("docs", None)]


def test_refused_local_identity_gets_the_statement_and_exit_1(tmp_path: Path) -> None:
    seams = Seams(refused={"docs": BridgeError("HTTP 403: not authorized", 403)})
    env = _env(tmp_path, GATEWAY + RUNTIME)
    assert seams.run(env) == 1
    head = f"mcp-access: local identity {USER_ARN} is refused by docs (HTTP 403: not authorized)"
    index = seams.lines.index(f"{head} - grant:")
    printed = seams.lines[index + 1]
    assert all(line.startswith("  ") for line in printed.splitlines())
    statement = ms.iam_statement(ms.load(env)["docs"], ACCOUNT)
    assert statement and json.loads(textwrap.dedent(printed)) == statement
    # The server that answers is still reported, and the deploy still runs.
    assert f"mcp-access: local identity {USER_ARN}: can call lorekeeper (3 tools)" in seams.lines
    assert len(seams.deployed) == 1


def test_lorekeeper_is_probed_under_the_store_profile(tmp_path: Path) -> None:
    seams = Seams()
    env = _env(tmp_path, GATEWAY + RUNTIME, LOREKEEPER_AWS_PROFILE="store")
    assert seams.run(env) == 0
    assert seams.probed == [("lorekeeper", "store"), ("docs", None)]
    assert f"mcp-access: local identity {STORE_ARN}: can call lorekeeper (3 tools)" in seams.lines
    assert f"mcp-access: local identity {USER_ARN}: can call docs (3 tools)" in seams.lines
    unset = Seams()
    assert unset.run(_env(tmp_path, GATEWAY)) == 0
    assert unset.probed == [("lorekeeper", None)]


def test_dry_run_is_passed_to_the_deploy(tmp_path: Path) -> None:
    line = "access: aa-developer: add McpDocs bedrock-agentcore:InvokeAgentRuntime on arn"
    seams = Seams(deploy_lines=(line,))
    env = _env(tmp_path, RUNTIME)
    assert seams.run(env, _args(dry_run=True, state=str(tmp_path / "state.json"))) == 0
    assert seams.deployed == [(True, str(tmp_path / "state.json"))]
    assert "mcp-access: AgentCore: " + line.removeprefix("access: ") in seams.lines
    applied = Seams()
    assert applied.run(env) == 0
    assert applied.deployed == [(False, None)]
    for code in (1, 2):
        assert Seams(deploy_code=code).run(env) == code


def test_no_deployment_is_reported_not_failed(tmp_path: Path) -> None:
    line = "access: no AgentCore deployment is recorded in state.json - no execution role to grant"
    seams = Seams(deploy_code=NOT_DEPLOYED, deploy_lines=(line,))
    assert seams.run(_env(tmp_path, RUNTIME)) == 0
    assert seams.lines[-1] == "mcp-access: AgentCore: " + line.removeprefix("access: ")


def test_gateway_account_falls_back_to_the_local_identity(tmp_path: Path) -> None:
    needs = "mcp-access: lorekeeper (gateway) needs bedrock-agentcore:InvokeGateway on "
    seams = Seams()
    assert seams.run(_env(tmp_path, GATEWAY)) == 0
    assert needs + GATEWAY_ARN in seams.lines
    declared = Seams()
    text = GATEWAY + f'[agentcore.deploy]\naccount = "{OTHER_ACCOUNT}"\n'
    assert declared.run(_env(tmp_path, text)) == 0
    assert needs + GATEWAY_ARN.replace(ACCOUNT, OTHER_ACCOUNT) in declared.lines


def test_command_is_registered_on_the_product_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seams = Seams()
    monkeypatch.setenv(pc.CONFIG_PATH_ENV, _env(tmp_path, RUNTIME)[pc.CONFIG_PATH_ENV])
    monkeypatch.delenv("LOREKEEPER_AWS_PROFILE", raising=False)
    monkeypatch.setattr(mcp_access, "default_prober", seams.prober)
    monkeypatch.setattr(mcp_access, "default_identity", seams.identity)
    monkeypatch.setattr(mcp_access, "default_deploy_access", seams.deploy_access)
    assert mcp_access.COMMANDS == ("mcp-access",)
    assert cli.main(["mcp-access", "--dry-run"]) == 0
    printed = capsys.readouterr().out
    assert f"mcp-access: local identity {USER_ARN}: can call docs (3 tools)" in printed
    assert seams.deployed == [(True, None)]


def test_product_module_does_not_import_the_benchmark_or_extensions_at_import() -> None:
    code = (
        "import sys; import autonomous_agent.mcp_access; "
        "print(sorted(n for n in sys.modules if n.split('.')[0] in "
        "('bench' + 'marks', 'extensions', 'boto3')))"
    )
    done = processes.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"
