"""The MCP servers the project file declares, `[mcp_servers.<name>]`.

A server is a child process (`transport = "stdio"`: `command`, `args`, `env`) or a hosted server
reached over streamable HTTP with SigV4-signed requests (`transport = "http"`: `url`, `region`,
`service`). A hosted server is an AgentCore gateway or an AgentCore runtime; which one, and the
resource a caller needs a grant on, follow from the URL unless `target` and `arn` say so. This
module derives all of that in one place - the target, the ARN, the IAM statement, the arguments of
the signing bridge - and names what a declaration gets wrong.

Standard library and `project_config` only.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from autonomous_agent import project_config

#: The store server's name: the one server whose tool lists are per role.
LOREKEEPER = "lorekeeper"
#: The arms a server can be granted to.
ARMS: tuple[str, ...] = ("a", "b", "x")
#: The arms that read Lorekeeper; arm A is the control without it.
LOREKEEPER_ARMS: tuple[str, ...] = ("b", "x")
STDIO = "stdio"
HTTP = "http"
TRANSPORTS: tuple[str, ...] = (STDIO, HTTP)
GATEWAY = "gateway"
RUNTIME = "runtime"
TARGETS: tuple[str, ...] = (GATEWAY, RUNTIME)
#: The SigV4 service name a hosted server's requests are signed for.
DEFAULT_SERVICE = "bedrock-agentcore"
#: The action a caller of each target needs.
ACTIONS: dict[str, str] = {
    GATEWAY: "bedrock-agentcore:InvokeGateway",
    RUNTIME: "bedrock-agentcore:InvokeAgentRuntime",
}
#: What a runtime's endpoints add to its ARN in a policy.
RUNTIME_ENDPOINTS = "/runtime-endpoint/*"
#: The process that signs for a hosted server: a module where the package is installed, a plain
#: file where it is not.
BRIDGE_MODULE = "autonomous_agent.grounding.hosted_mcp_bridge"
BRIDGE_FILE = Path(__file__).with_name("hosted_mcp_bridge.py")

_GATEWAY_HOST = re.compile(
    r"^(?P<id>[a-z0-9-]+)\.gateway\.bedrock-agentcore\.(?P<region>[a-z0-9-]+)\.amazonaws\.com$"
)
_RUNTIME_HOST = re.compile(r"^bedrock-agentcore\.(?P<region>[a-z0-9-]+)\.amazonaws\.com$")
_RUNTIME_PATH = re.compile(r"^/runtimes/(?P<arn>[^/]+)/invocations/?$")


@dataclass(frozen=True)
class ServerDeclaration:
    """One `[mcp_servers.<name>]` table. `account` is the deploy account the document named, kept
    for a gateway's ARN; it is no key of the table."""

    name: str
    transport: str = STDIO
    url: str = ""
    region: str = ""
    service: str = DEFAULT_SERVICE
    target: str = ""
    arn: str = ""
    tool_prefixes: tuple[str, ...] = ()
    tools: tuple[str, ...] = ()
    arms: tuple[str, ...] = ARMS
    command: str = ""
    args: tuple[str, ...] = ()
    env: Mapping[str, str] = field(default_factory=dict)
    account: str = ""

    @property
    def hosted(self) -> bool:
        """Whether the server is reached over HTTP rather than started as a child process."""
        return self.transport == HTTP


def is_lorekeeper_like(name: str) -> bool:
    """A server name that starts with `lorekeeper`, whatever its case: Lorekeeper reached another
    way, so never a server of arm A."""
    return name.lower().startswith(LOREKEEPER)


def _text(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _strings(value: Any) -> tuple[str, ...] | None:
    """A list of strings as a tuple; `None` when the value is anything else."""
    if not isinstance(value, (list, tuple)) or not all(isinstance(item, str) for item in value):
        return None
    return tuple(value)


def _arms(name: str, listed: tuple[str, ...] | None) -> tuple[str, ...]:
    if name == LOREKEEPER:
        return LOREKEEPER_ARMS
    if listed is None:
        return LOREKEEPER_ARMS if is_lorekeeper_like(name) else ARMS
    return listed


def declaration(name: str, table: Mapping[str, Any]) -> ServerDeclaration:
    """The declaration one table makes. A key of the wrong type reads as unset here; `findings`
    names it."""
    env = table.get("env")
    return ServerDeclaration(
        name=name,
        transport=_text(table.get("transport")) or STDIO,
        url=_text(table.get("url")),
        region=_text(table.get("region")),
        service=_text(table.get("service")) or DEFAULT_SERVICE,
        target=_text(table.get("target")),
        arn=_text(table.get("arn")),
        tool_prefixes=_strings(table.get("tool_prefixes")) or (),
        tools=_strings(table.get("tools")) or (),
        arms=_arms(name, _strings(table.get("arms"))),
        command=_text(table.get("command")),
        args=tuple(str(argument) for argument in table.get("args") or ()),
        env={str(k): str(v) for k, v in env.items()} if isinstance(env, Mapping) else {},
    )


def _tables(document: Mapping[str, Any]) -> dict[str, Any]:
    servers = document.get("mcp_servers")
    return dict(servers) if isinstance(servers, Mapping) else {}


def _account(document: Mapping[str, Any]) -> str:
    """The deploy account a document names, in its scope table or already resolved."""
    for path in (("deploy", "account"), ("agentcore", "deploy", "account")):
        try:
            value = project_config.lookup(document, path)
        except KeyError:
            continue
        if isinstance(value, str) and value:
            return value
    return ""


def declarations(document: Mapping[str, Any], account: str = "") -> dict[str, ServerDeclaration]:
    """Every `[mcp_servers.*]` table of a document, by name, in the document's order. `account`
    (else the document's deploy account) is kept on each declaration."""
    known = account or _account(document)
    return {
        name: replace(declaration(name, table), account=known)
        for name, table in _tables(document).items()
        if isinstance(table, Mapping)
    }


def load(
    env: Mapping[str, str] | None = None, backend: str | None = None
) -> dict[str, ServerDeclaration]:
    """The declarations a run sees: the project file under the operator's file (`AA_CONFIG` of
    `env`, the process environment by default), resolved for `backend`'s scope."""
    merged = project_config.merged(env)
    environment = project_config.environment_for(backend) if backend else None
    return declarations(project_config.resolve(merged, environment), _account(merged))


def url_target(url: str) -> tuple[str, str, str]:
    """`(target, region, resource)` of a hosted server's URL: a gateway and its id, a runtime and
    its ARN, or three empty strings for any other address."""
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
    except ValueError:
        return "", "", ""
    gateway = _GATEWAY_HOST.match(host)
    if gateway:
        return GATEWAY, gateway["region"], gateway["id"]
    runtime, path = _RUNTIME_HOST.match(host), _RUNTIME_PATH.match(parts.path)
    if runtime and path:
        return RUNTIME, runtime["region"], unquote(path["arn"])
    return "", "", ""


def target_of(decl: ServerDeclaration) -> str:
    """`gateway` or `runtime`: the declared target, else the URL's; `""` when neither says."""
    return decl.target or url_target(decl.url)[0]


def region_of(decl: ServerDeclaration) -> str:
    """The region requests are signed for: the declared one, else the URL's."""
    return decl.region or url_target(decl.url)[1]


def resource_arn(decl: ServerDeclaration, account: str = "") -> str:
    """The ARN a caller needs a grant on: the declared `arn`, else the one the URL gives. A
    gateway's needs an account (`account`, else the declaration's); `""` when it is not known."""
    if decl.arn:
        return decl.arn
    target, region, resource = url_target(decl.url)
    if target == RUNTIME:
        return resource
    owner = account or decl.account
    if target == GATEWAY and owner:
        return f"arn:aws:bedrock-agentcore:{region}:{owner}:gateway/{resource}"
    return ""


def iam_action(decl: ServerDeclaration) -> str:
    """The action a caller of this server needs; `""` for a server that is not hosted."""
    return ACTIONS.get(target_of(decl), "") if decl.hosted else ""


def iam_resources(decl: ServerDeclaration, account: str = "") -> list[str]:
    """The resources of the grant: the ARN, and for a runtime its endpoints; `[]` when the ARN is
    not known."""
    arn = resource_arn(decl, account) if decl.hosted else ""
    if not arn:
        return []
    return [arn, arn + RUNTIME_ENDPOINTS] if target_of(decl) == RUNTIME else [arn]


def statement_sid(name: str) -> str:
    """`Mcp` and the name's letters and digits in CamelCase."""
    words = re.findall(r"[A-Za-z0-9]+", name)
    return "Mcp" + "".join(word[0].upper() + word[1:] for word in words)


def iam_statement(decl: ServerDeclaration, account: str = "") -> dict[str, Any]:
    """The policy statement that lets a role call this server; `{}` when the server is not hosted
    or its action or ARN is not known."""
    action, resources = iam_action(decl), iam_resources(decl, account)
    if not action or not resources:
        return {}
    return {
        "Sid": statement_sid(decl.name),
        "Effect": "Allow",
        "Action": [action],
        "Resource": resources,
    }


def bridge_command() -> list[str]:
    """How the signing bridge is started where this package is installed."""
    return [sys.executable, "-m", BRIDGE_MODULE]


def bridge_args(decl: ServerDeclaration, account: str = "") -> list[str]:
    """The bridge's arguments for a hosted server, after the interpreter and the module or file.
    The tool list is passed for a server other than Lorekeeper, whose lists are per role; the
    action and resource are passed when the ARN is known, for the bridge's refusal text."""
    args = ["--url", decl.url, "--name", decl.name]
    region = region_of(decl)
    if region:
        args += ["--region", region]
    args += ["--service", decl.service]
    for prefix in decl.tool_prefixes:
        args += ["--tool-prefix", prefix]
    if decl.name != LOREKEEPER:
        for tool in decl.tools:
            args += ["--tool", tool]
    action, arn = iam_action(decl), resource_arn(decl, account)
    if action and arn:
        args += ["--action", action, "--resource", arn]
    return args


def _quoted(values: tuple[str, ...]) -> str:
    return " or ".join(f'"{value}"' for value in values)


def _list_findings(name: str, table: Mapping[str, Any]) -> list[str]:
    where = f"[mcp_servers.{name}]"
    found: list[str] = []
    for key in ("tool_prefixes", "tools", "arms"):
        if key in table and _strings(table[key]) is None:
            found.append(f'{where} `{key}` is not a list of strings: write it as ["...", "..."].')
    if "" in (_strings(table.get("tool_prefixes")) or ()):
        found.append(f"{where} `tool_prefixes` lists an empty prefix: remove it.")
    arms = _strings(table.get("arms")) or ()
    unknown = [arm for arm in arms if arm not in ARMS]
    if unknown:
        found.append(
            f"{where} `arms` lists {_quoted(tuple(unknown))}: the arms are {_quoted(ARMS)}."
        )
    if "a" in arms and is_lorekeeper_like(name):
        found.append(
            f'{where} `arms` lists "a": arm A is the control without Lorekeeper, so remove "a" '
            "or give the server a name that does not start with `lorekeeper`."
        )
    return found


def _table_findings(name: str, table: Mapping[str, Any]) -> list[str]:
    where = f"[mcp_servers.{name}]"
    found: list[str] = []
    transport = table.get("transport", STDIO)
    if transport not in TRANSPORTS:
        found.append(f'{where} `transport` is "{transport}": set it to {_quoted(TRANSPORTS)}.')
    target, url, arn = table.get("target", ""), _text(table.get("url")), table.get("arn", "")
    if target and target not in TARGETS:
        found.append(
            f'{where} `target` is "{target}": set it to {_quoted(TARGETS)}, or remove it to '
            "take the target from `url`."
        )
    from_url = url_target(url)[0]
    if target in TARGETS and from_url and target != from_url:
        found.append(
            f'{where} `target` is "{target}" and `url` is the address of a "{from_url}": set '
            f'`target` to "{from_url}" or remove it.'
        )
    if transport == HTTP and not url:
        found.append(
            f'{where} `url` is not set and `transport` is "{HTTP}": set `url` to the '
            f'server\'s address, or `transport` to "{STDIO}".'
        )
    elif transport == HTTP and not from_url and not (target and arn):
        found.append(
            f"{where} `url` is neither an AgentCore gateway's nor a runtime's address: set both "
            f"`target` ({_quoted(TARGETS)}) and `arn`."
        )
    return [*found, *_list_findings(name, table)]


def findings(document: Mapping[str, Any]) -> list[str]:
    """What the document's server declarations get wrong, one sentence each naming the table, the
    key and the fix; `[]` when nothing. A scope table's declarations are read as that environment
    resolves them."""
    found: list[str] = []
    for environment in (None, *project_config.ENVIRONMENTS):
        for name, table in _tables(project_config.resolve(document, environment)).items():
            if isinstance(table, Mapping):
                sentences = _table_findings(str(name), table)
            else:
                sentences = [f"`mcp_servers.{name}` is not a table: write [mcp_servers.{name}]."]
            found.extend(sentence for sentence in sentences if sentence not in found)
    return found
