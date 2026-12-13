"""The `mcp-access` subcommand of the product CLI: who can call the hosted MCP servers.

For every hosted `[mcp_servers.<name>]` declaration the command prints the action and the resources
a caller needs, calls the server with the local identity and says whether it answers - a refused
identity is shown the statement to grant and is never edited - and then brings the execution roles
of a recorded AgentCore deployment to the declarations (`--dry-run` only shows that).

`register` adds the command to the parser of `autonomous-agent`; `dispatch` runs it. What reaches
AWS is a seam of `run`: the probe, the caller identity and the deploy.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import textwrap
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any

from autonomous_agent import project_config
from autonomous_agent.grounding import hosted_mcp_bridge, mcp_servers
from autonomous_agent.grounding.mcp_servers import ServerDeclaration

COMMAND = "mcp-access"
COMMANDS: tuple[str, ...] = (COMMAND,)
#: The variable that names the profile Lorekeeper is called under.
STORE_PROFILE_ENV = "LOREKEEPER_AWS_PROFILE"
EXIT_OK, EXIT_REFUSED, EXIT_CONFIGURATION = 0, 1, 2
#: The deploy's answer when no AgentCore deployment is configured or recorded.
EXIT_NOT_DEPLOYED = 3
#: What the deploy's own lines start with, replaced by this command's prefix.
DEPLOY_PREFIX = "access: "

Out = Callable[[str], object]
Prober = Callable[[ServerDeclaration, str | None], list[str]]
Identity = Callable[[str | None], tuple[str, str]]
DeployAccess = Callable[[Mapping[str, str] | None, bool, Out, str | None], int]


def register(sub: Any) -> None:
    """Add `mcp-access` to the `autonomous-agent` parser's subparsers."""
    parser = sub.add_parser(
        COMMAND, help="check and grant the access the declared hosted MCP servers need"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="show the role changes, change nothing"
    )
    parser.add_argument(
        "--state", default=None, metavar="PATH", help="the AgentCore deployment state file"
    )


def default_identity(profile: str | None) -> tuple[str, str]:
    """`(arn, account)` of the caller under `profile`, of the session's identity when `None`."""
    import boto3  # type: ignore[import-untyped]

    caller = boto3.Session(profile_name=profile).client("sts").get_caller_identity()
    return str(caller["Arn"]), str(caller["Account"])


def default_prober(decl: ServerDeclaration, profile: str | None) -> list[str]:
    """The tool names the server lists for the credentials of `profile`; a refusal is the
    bridge's `BridgeError`."""
    bridge = hosted_mcp_bridge.Bridge(
        decl.url,
        region=mcp_servers.region_of(decl),
        service=decl.service,
        prefixes=decl.tool_prefixes,
        allowed=() if decl.name == mcp_servers.LOREKEEPER else decl.tools,
        credentials=lambda: hosted_mcp_bridge.credentials_of(profile),
        name=decl.name,
        action=mcp_servers.iam_action(decl),
        resource=mcp_servers.resource_arn(decl),
    )
    return hosted_mcp_bridge.probe(bridge)


def default_deploy_access(
    env: Mapping[str, str] | None, dry_run: bool, out: Out, state_path: str | None
) -> int:
    """Bring the execution roles of the recorded AgentCore deployment to the declarations."""
    # Imported here, never at module level: the product reaches `extensions` only inside a function.
    from extensions.agentcore import deploy

    return deploy.access_main(
        env=env, dry_run=dry_run, out=out, state_path=state_path or deploy.STATE_PATH
    )


def _profile(decl: ServerDeclaration, env: Mapping[str, str]) -> str | None:
    """The profile a server is called under: the store's for Lorekeeper, else the session's."""
    return (env.get(STORE_PROFILE_ENV) or None) if decl.name == mcp_servers.LOREKEEPER else None


def _check(
    decl: ServerDeclaration, profile: str | None, out: Out, prober: Prober, identity: Identity
) -> bool:
    """Print what one server needs and whether the local identity can call it."""
    try:
        arn, account = identity(profile)
    except Exception as error:  # noqa: BLE001 - any failure to read the identity is one line
        where = f"profile {profile}" if profile else "the session"
        out(f"{COMMAND}: local identity of {where} cannot be read ({error}) - {decl.name} skipped")
        return False
    owned = mcp_servers.resource_arn(decl, decl.account or account)
    known = replace(decl, arn=owned) if owned else decl
    resources = ", ".join(mcp_servers.iam_resources(known)) or "a resource that is not known"
    action = mcp_servers.iam_action(known) or "an action that is not known"
    out(f"{COMMAND}: {decl.name} ({mcp_servers.target_of(decl)}) needs {action} on {resources}")
    try:
        tools = prober(known, profile)
    except hosted_mcp_bridge.BridgeError as error:
        out(f"{COMMAND}: local identity {arn} is refused by {decl.name} ({error.message}) - grant:")
        out(textwrap.indent(json.dumps(mcp_servers.iam_statement(known), indent=2), "  "))
        return False
    out(f"{COMMAND}: local identity {arn}: can call {decl.name} ({len(tools)} tools)")
    return True


def run(
    args: argparse.Namespace,
    *,
    env: Mapping[str, str] | None = None,
    out: Out = print,
    prober: Prober | None = None,
    identity: Identity | None = None,
    deploy_access: DeployAccess | None = None,
) -> int:
    """Run `mcp-access`: 2 on a configuration finding (nothing else is done), 1 when the local
    identity is refused or the deploy failed, else 0."""
    found = mcp_servers.findings(project_config.merged(env))
    if found:
        for finding in found:
            print(f"{COMMAND}: {finding}", file=sys.stderr)
        return EXIT_CONFIGURATION
    hosted = [decl for decl in mcp_servers.load(env).values() if decl.hosted]
    if not hosted:
        out(f"{COMMAND}: no hosted server is declared - nothing to do")
        return EXIT_OK
    environ = os.environ if env is None else env
    probe, who = prober or default_prober, identity or default_identity
    code = EXIT_OK
    for decl in hosted:
        if not _check(decl, _profile(decl, environ), out, probe, who):
            code = EXIT_REFUSED

    def deploy_out(line: str) -> None:
        out(f"{COMMAND}: AgentCore: {str(line).removeprefix(DEPLOY_PREFIX)}")

    deployed = (deploy_access or default_deploy_access)(
        env, bool(args.dry_run), deploy_out, getattr(args, "state", None)
    )
    if deployed in (EXIT_OK, EXIT_NOT_DEPLOYED):
        return code
    return deployed


def dispatch(args: argparse.Namespace, env: Mapping[str, str] | None = None) -> int:
    """Run the subcommand `args.command`."""
    return run(args, env=env)
