"""Lorekeeper as the pipeline's context layer.

One client per run, opened by the caller and held open across the developer fan-out: MCP-backed
tools stop working outside their client's context, and a client per agent would spawn one
`lorekeeper.cli serve` subprocess per agent.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
from collections.abc import AsyncIterator, Callable, Iterable, Mapping
from typing import Any

from mcp import StdioServerParameters, stdio_client
from mcp.client.stdio import get_default_environment
from strands.tools.mcp import MCPClient

from autonomous_agent import project_config
from autonomous_agent.config import Settings
from autonomous_agent.grounding import mcp_servers
from autonomous_agent.grounding.server_stderr import filtered_stderr

#: The Lorekeeper server's table of the project file: how it is launched and
#: which of its tools the roles read.
MCP_SERVER = "lorekeeper"
#: The variable that names the AWS profile the store is read with; the signing bridge signs with
#: that profile when the variable is set.
PROFILE_VARIABLE = "LOREKEEPER_AWS_PROFILE"


def server_table(
    env: Mapping[str, str] | None = None, backend: str | None = None
) -> dict[str, Any]:
    """`[mcp_servers.lorekeeper]` as the run sees it: the project file under the operator's file
    (`AA_CONFIG` of `env`, the process environment by default), resolved for `backend`'s scope."""
    environment = project_config.environment_for(backend) if backend else None
    document = project_config.resolve(project_config.merged(env), environment)
    return dict(document.get("mcp_servers", {}).get(MCP_SERVER, {}))


#: The nine read tools (`[mcp_servers.lorekeeper] tools`). `space_blast_radius` is
#: the whole-repository blast radius in one call - what the roles
#: are prompted to start with; a server that cannot answer it is refused by `preflight` before any
#: spend.
LOREKEEPER_READ_TOOLS = frozenset(project_config.default(("mcp_servers", MCP_SERVER, "tools")))

# Three names for two sets, deliberately: the names say who gets what, and the sets may diverge.
# The roles that design or plan a change to existing code - the architect and
# the Developer - need the traversal tools to establish its blast radius (the mandatory
# step in their prompts); the Business Agent and the Executer change no code and keep the narrower
# discovery subset, which is a cheaper prompt as well as a smaller surface.
AUTHORITY_TOOLS = LOREKEEPER_READ_TOOLS
DEVELOPER_TOOLS = LOREKEEPER_READ_TOOLS  # The read tools, traversal included
# `[mcp_servers.lorekeeper] business_tools`. The Business Agent (and its researchers)
# may read a whole space's blast radius; it still holds no per-component traversal
# (`trace_dependencies`, `find_call_chain`, ...).
IMPLEMENTER_TOOLS = frozenset(project_config.default(("mcp_servers", MCP_SERVER, "business_tools")))


class CorpusNotIngested(RuntimeError):
    """The MCP server answered, but there is nothing to ground against."""


#: The variable families the spawned server receives from the process. Prefix-scoped
#: by design: the server needs its own configuration (`LOREKEEPER_*`: knowledge-base bucket, profile,
#: region) and the credentials boto resolves (`AWS_*`); nothing else in the operator's shell -
#: `ANTHROPIC_*`, tokens, `CLAUDE_CODE_*` - is any of the server's business.
SERVER_ENV_PREFIXES: tuple[str, ...] = tuple(
    project_config.default(("mcp_servers", MCP_SERVER, "env_prefixes"))
)


def server_environment(
    env: Mapping[str, str] | None = None,
    *,
    declared: Mapping[str, str] | None = None,
    prefixes: Iterable[str] | None = None,
) -> dict[str, str]:
    """The environment an MCP server is spawned with: the SDK's default set plus the pass-through.

    `StdioServerParameters` without `env=` makes the MCP
    SDK spawn the child with `get_default_environment()` - HOME, PATH, USER and a few more - so an
    exported `LOREKEEPER_S3_KB_BUCKET` would never reach the server and its configuration would come
    only from a `.env` its own dotenv source finds in the *cwd*. So every
    `LOREKEEPER_*` and `AWS_*` variable of `env` (the process environment by default - the variables
    `.env` exports once sourced) rides along, and sourcing `.env` works from any directory. A
    `declared` mapping - a `.mcp.json` server's own `env` block - wins over the pass-through.
    """
    source = os.environ if env is None else env
    out = dict(get_default_environment())
    passed = SERVER_ENV_PREFIXES if prefixes is None else tuple(prefixes)
    out.update({k: v for k, v in source.items() if k.startswith(passed)})
    if declared:
        out.update(declared)
    return out


def lorekeeper_server_parameters(
    settings: Settings, env: Mapping[str, str] | None = None, transport: str | None = None
) -> StdioServerParameters:
    """How the Lorekeeper server is spawned - pure, so a test can read it without a subprocess.

    The command, the arguments and the pass-through prefixes are
    `[mcp_servers.lorekeeper]`; an empty `command` is `settings.lorekeeper_python`, and the module
    the shipped arguments name follows `settings.lorekeeper_module`. A table with
    `transport = "http"` spawns the signing bridge to the hosted server instead, with the same
    environment; `transport="stdio"` here spawns the direct server whatever the table declares."""
    backend = getattr(settings, "agent_backend", None)
    table = server_table(env, backend)
    environment = server_environment(env, prefixes=table.get("env_prefixes"))
    if transport != mcp_servers.STDIO and mcp_servers.declaration(MCP_SERVER, table).hosted:
        declared = mcp_servers.load(env, backend)[MCP_SERVER]
        command, *module = mcp_servers.bridge_command()
        return StdioServerParameters(
            command=command,
            args=[*module, *mcp_servers.bridge_args(declared), "--profile-env", PROFILE_VARIABLE],
            env=environment,
        )
    shipped_module = project_config.default(("mcp_servers", MCP_SERVER, "args"))[1]
    args = [
        settings.lorekeeper_module if argument == shipped_module else str(argument)
        for argument in table.get("args", [])
    ]
    return StdioServerParameters(
        command=str(table.get("command") or settings.lorekeeper_python),
        args=args,
        env=environment,
    )


@contextlib.asynccontextmanager
async def server_transport(
    settings: Settings, env: Mapping[str, str] | None = None, transport: str | None = None
) -> AsyncIterator[Any]:
    """The store server's stdio transport, its stderr behind `server_stderr.filtered_stderr`:
    every line reaches this process's stderr, except that the
    server's recurring connection-pool warning is printed once and summed in one line.
    `transport` is `lorekeeper_server_parameters`'s."""
    params = lorekeeper_server_parameters(settings, env, transport)
    with filtered_stderr(sys.stderr) as errlog:
        async with stdio_client(params, errlog=errlog) as streams:
            yield streams


def lorekeeper_client(
    settings: Settings, env: Mapping[str, str] | None = None, transport: str | None = None
) -> MCPClient:
    """The client of the declared Lorekeeper server; `transport="stdio"` is the direct server
    whatever is declared."""
    return MCPClient(lambda: server_transport(settings, env, transport))


def tool_name_of(tool: Any) -> str:
    """A tool's name, whether it is an MCP tool (`tool_name`) or a plain callable (`name`)."""
    return getattr(tool, "tool_name", getattr(tool, "name", ""))


def list_repositories_via(client: Any) -> Any:
    """Call `list_repositories` over MCP and decode its JSON payload, for `preflight`.

    A text block is identified by **carrying text**, not by declaring `type: "text"`.
    The SDK's `MCPToolResult` blocks are `{"text": "..."}` with no `type` key at all, so
    a type check would match nothing.

    The return type is deliberately `Any`: the server's payload for this tool is a JSON
    *array* of spaces.
    """
    result = client.call_tool_sync("preflight", "list_repositories", {})
    for block in result.get("content", []):
        if isinstance(block, dict) and isinstance(block.get("text"), str):
            return json.loads(block["text"])
    raise CorpusNotIngested(
        f"list_repositories returned no text content block, so the corpus cannot be "
        f"checked: {result!r}"
    )


def scope_tools(tools: Iterable[Any], allowed: frozenset[str]) -> list[Any]:
    return [t for t in tools if tool_name_of(t) in allowed]


def preflight(tools: Iterable[Any], list_repositories: Callable[[], dict[str, Any]]) -> None:
    """Fail fast rather than let agents design against an empty graph.

    An empty result is not an error in Lorekeeper's own contract, so treating "no spaces" as a
    configuration problem is this pipeline's job.
    """
    available = {tool_name_of(t) for t in tools}
    missing = sorted(LOREKEEPER_READ_TOOLS - available)
    if missing:
        raise CorpusNotIngested(
            f"Lorekeeper MCP server did not advertise expected tools: {', '.join(missing)}"
        )
    result = list_repositories()
    # The tool returns a bare JSON array of spaces. A dict with a `repositories` key is
    # accepted too, so a projection change does not break the gate; the list
    # form is what the server sends.
    if isinstance(result, list):
        repositories: Any = result
    elif isinstance(result, dict):
        repositories = result.get("repositories", [])
    else:
        raise CorpusNotIngested(
            f"list_repositories returned unexpected type {type(result).__name__}, "
            f"expected a list of spaces or a dict carrying one"
        )
    if not repositories:
        raise CorpusNotIngested(
            "Lorekeeper reports no ingested spaces. Ingest the target repositories into a "
            "hyperspace before running the pipeline."
        )
