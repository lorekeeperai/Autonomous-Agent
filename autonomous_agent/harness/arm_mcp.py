"""The MCP config files a contained arm receives, and the argv rewrite that hands the `claude` CLI
container paths.

**Why per-trial files with container paths.** Inside a container a host path does not exist: the
trial's own file(s) are mounted
read-only under `/etc/arm` by basename (`ArmMounts.pairs`), so the file must be per trial - one arm's
container never mounts another's - and the argv must name the mounted path. For arm B the Lorekeeper
server is spawned **inside the image** (`python3 -m lorekeeper.cli serve`), so its command is the
image's interpreter, not `${LOREKEEPER_PYTHON:-python3}`, and its `env` holds the `LOREKEEPER_*`
values the caller passes - the harness's environment is never read here, which is what keeps the
allow-list (`arm_container.container_env`) the only channel.

Two functions, both leaves: `write_container_mcp_configs` writes the files, `container_argv` rewrites
the `claude` argv `abx_harness.agent_arm_argv` built with host paths. Nothing
here runs a process or reads `os.environ`.

**The store identity.** The server must authenticate as the store's identity
while `claude` keeps the Bedrock one, and the file sits under the run directory, so the server's
`env` block never holds a credential value: it names them by Claude Code's `${VAR}` expansion
(`SERVER_CREDENTIAL_EXPANSIONS` - `AWS_ACCESS_KEY_ID: ${LOREKEEPER_AWS_ACCESS_KEY_ID}` and so on), the
mechanism `.mcp.json` already relies on, resolved from the container environment `container_env`
built when the server is spawned. A mapping handed to `lorekeeper_server_document` that carries one
of `arm_credentials.STORE_CREDENTIAL_KEYS` is a secret about to be written and is refused.

**The tool cache.** Every *other* server with a `command` - a stdio server, such
as the granted `aws-mcp` (`uvx mcp-proxy-for-aws-cli@latest`) - is written with
`containers.TOOL_CACHE_ENV` (`UV_CACHE_DIR=/tmp/uv-cache`) added to its `env`, the server's own keys
kept and winning (`with_tool_cache_env`). `uvx` builds the tool environment under `uv`'s cache, and
`/home/agent/.cache` is a tmpfs Docker mounts `noexec`, so a proxy installed there fails to start
with `Permission denied (os error 13)`. `/tmp` is the per-container tmpfs with `exec`
(`TMP_TMPFS_OPTIONS`). The variable rides in the server document - the mechanism `.mcp.json` already
uses for `AWS_REGION` - because the arm's container environment (`container_env`, the `-e` list) is
an allow-list, and because it belongs to the one process that needs it. The operator's `.mcp.json`
is never edited.

**A hosted Lorekeeper.** When the project file declares Lorekeeper as a hosted server, the document
starts the signing bridge instead of the in-image server: `python3 <bridge file> <bridge arguments>`
with the same identity block and no store key. The bridge is one self-contained file, copied per
trial beside the document (`bridge_file_name`) so the container mounts it under `/etc/arm` like the
document itself, and a session reads it from the run directory.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from autonomous_agent.grounding import mcp_servers
from autonomous_agent.harness import harness_config
from autonomous_agent.harness.arm_container import (
    CONTAINER_HOME,
    CONTAINER_WORKSPACE,
    LOREKEEPER_PREFIX,
    TOOL_CACHE_ENV,
    ArmMounts,
    foreign_host_paths,
)
from autonomous_agent.harness.arm_credentials import STORE_CREDENTIAL_KEYS

#: The name `.mcp.json` gives the grounding server. Must equal `abx_harness.LOREKEEPER_SERVER_NAME`
#: (pinned by `tests/harness/test_arm_mcp.py`); restated because this leaf cannot import the
#: harness without the harness importing it back.
LOREKEEPER_SERVER_NAME: str = harness_config.default("mcp.lorekeeper_server_name")
#: The in-image server command: the image installs the Lorekeeper package for its `python3`.
LOREKEEPER_SERVER_COMMAND: tuple[str, ...] = (
    harness_config.default("mcp.lorekeeper_command"),
    *harness_config.default("mcp.lorekeeper_args"),
)
#: The interpreter that runs the signing bridge's file inside a container or a session.
BRIDGE_INTERPRETER = "python3"
#: `LOREKEEPER_*` keys that select something on the **host** and are dropped from the file: the
#: interpreter is the image's, so a host `LOREKEEPER_PYTHON` would only name a path that is absent.
HOST_ONLY_LOREKEEPER_KEYS: frozenset[str] = frozenset({"LOREKEEPER_PYTHON"})
#: The server's own `AWS_*`, each an expansion of the store credential the container environment
#: carries (`arm_credentials.store_credentials`), so the process authenticates as the store's identity
#: and the file holds no value. The token expands to nothing for a long-lived pair; the region falls
#: back to the harness's default when the store keys name none.
#: The store region the server falls back to (`[harness.mcp] default_store_region`).
_DEFAULT_STORE_REGION: str = harness_config.default("mcp.default_store_region")
SERVER_CREDENTIAL_EXPANSIONS: Mapping[str, str] = {
    "AWS_ACCESS_KEY_ID": "${LOREKEEPER_AWS_ACCESS_KEY_ID}",
    "AWS_SECRET_ACCESS_KEY": "${LOREKEEPER_AWS_SECRET_ACCESS_KEY}",
    "AWS_SESSION_TOKEN": "${LOREKEEPER_AWS_SESSION_TOKEN:-}",
    "AWS_REGION": "${LOREKEEPER_AWS_REGION:-" + _DEFAULT_STORE_REGION + "}",
}
#: Where a local Lorekeeper store may legitimately sit inside the container: the two writable mounts.
#: Any other absolute `LOREKEEPER_*` value names a host path the container does not have.
STORE_PREFIXES: tuple[str, ...] = (CONTAINER_WORKSPACE, CONTAINER_HOME)
#: The two flags whose values are host paths the container sees under other names.
PATH_FLAGS: tuple[str, ...] = ("--add-dir", "--mcp-config")


def _store_side(value: str) -> bool:
    return any(value == p or value.startswith(p + "/") for p in STORE_PREFIXES)


def lorekeeper_config_name(arm: str, trial: int) -> str:
    """`mcp-<arm>-<n>.json`: arm B's Lorekeeper server, one file per trial."""
    return f"mcp-{arm}-{trial}.json"


def other_config_name(arm: str, trial: int) -> str:
    """`mcp-other-<arm>-<n>.json`: every other server, one file per trial."""
    return f"mcp-other-{arm}-{trial}.json"


def bridge_file_name(arm: str, trial: int) -> str:
    """`mcp-bridge-<arm>-<n>.py`: the signing bridge's per-trial copy, beside arm B's document."""
    return f"mcp-bridge-{arm}-{trial}.py"


def map_host_path(host: str, mounts: ArmMounts) -> str | None:
    """The container path a host path is visible at, or `None` when no declared mount covers it.

    A mount source maps to its target; a path under a source maps under the target (the multirepo
    layout's extra dirs sit inside the trial worktree). Lexical, never resolved: the harness spells
    every mount and every argv value from the same `Path`.
    """
    path = Path(host)
    if not path.is_absolute():
        return None
    for source, target, _read_only in mounts.pairs():
        if path == source:
            return target
        try:
            relative = path.relative_to(source)
        except ValueError:
            continue
        return f"{target}/{relative.as_posix()}"
    return None


def lorekeeper_server_document(
    env: Mapping[str, str],
    *,
    ambient_identity: bool = False,
    hosted: Sequence[str] | None = None,
) -> dict[str, Any]:
    """The `mcpServers` document for arm B's in-image Lorekeeper server.

    `hosted`: for a hosted Lorekeeper, the signing bridge's argument list after the interpreter -
    the bridge file's path as the arm sees it, then `mcp_servers.bridge_args`. The entry is then
    `BRIDGE_INTERPRETER` with those arguments and the identity block alone: `env` is checked as
    below and none of its keys is written, since a hosted server reads no store of the arm's.

    `ambient_identity`: under the AgentCore launcher the session's execution
    role is the store identity and no `LOREKEEPER_AWS_*` value reaches the session, so the
    `env` block is the kept store keys plus `AWS_REGION` and **no static credential expansion** -
    the server inherits the session's container-credential variables. (Claude Code keeps an unset
    `${VAR}` without a default as text, so an expansion of an absent variable would hand the server
    that literal as its credential.) The docker runtime gets the full expansions.

    `env` holds the `LOREKEEPER_*` values the server needs, taken from the caller's mapping only. A
    key outside the prefix is a `ValueError` (the same rule as `container_env`); a host-only key is
    dropped (`HOST_ONLY_LOREKEEPER_KEYS`); a value that is an absolute path the container cannot see
    is a `ValueError`, because the file is mounted inside and a host store path would be a leak that
    fails only when the server first reads it. The `env` block is the kept store keys followed by
    `SERVER_CREDENTIAL_EXPANSIONS`; a store credential key (`STORE_CREDENTIAL_KEYS`) in `env` is a
    `ValueError` naming the key and never its value - the credentials belong in the container
    environment, and this file is written under the run directory.
    """
    foreign = sorted(k for k in env if not k.startswith(LOREKEEPER_PREFIX))
    if foreign:
        raise ValueError(
            f"lorekeeper environment may hold only {LOREKEEPER_PREFIX}* keys; got {foreign}"
        )
    literal = sorted(k for k in env if k in STORE_CREDENTIAL_KEYS)
    if literal:
        expansions = ", ".join(f"{k}={v}" for k, v in SERVER_CREDENTIAL_EXPANSIONS.items())
        raise ValueError(
            f"a store credential would be written into the server document under the run "
            f"directory: {', '.join(literal)}. Hand it to the container environment "
            f"(container_env(lorekeeper=...)); the document names it by expansion: {expansions}."
        )
    kept = {k: env[k] for k in sorted(env) if k not in HOST_ONLY_LOREKEEPER_KEYS}
    leaks = [f"{k}={v}" for k, v in kept.items() if v.startswith("/") and not _store_side(v)]
    if leaks:
        raise ValueError(
            f"the Lorekeeper server runs inside the container, which has no such path: "
            f"{', '.join(leaks)}. Point it at the S3 store or at a path under "
            f"{' or '.join(STORE_PREFIXES)}."
        )
    identity = (
        {"AWS_REGION": SERVER_CREDENTIAL_EXPANSIONS["AWS_REGION"]}
        if ambient_identity
        else dict(SERVER_CREDENTIAL_EXPANSIONS)
    )
    if hosted is not None:
        server = {"command": BRIDGE_INTERPRETER, "args": list(hosted), "env": identity}
        return {"mcpServers": {LOREKEEPER_SERVER_NAME: server}}
    return {
        "mcpServers": {
            LOREKEEPER_SERVER_NAME: {
                "command": LOREKEEPER_SERVER_COMMAND[0],
                "args": list(LOREKEEPER_SERVER_COMMAND[1:]),
                "env": {**kept, **identity},
            }
        }
    }


def with_tool_cache_env(servers: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """`servers` with `containers.TOOL_CACHE_ENV` added to the `env` of every server that has a
    `command` (a stdio server the CLI spawns); the server's own `env` keys are kept and win on a
    clash; a server without a `command` (http, sse) is copied unchanged. Pure: nothing in `servers`
    is mutated. See the module docstring."""
    out: dict[str, dict[str, Any]] = {}
    for name, config in servers.items():
        server = dict(config)
        if server.get("command"):
            server["env"] = {**TOOL_CACHE_ENV, **dict(server.get("env") or {})}
        out[name] = server
    return out


def is_bridge_entry(config: Any) -> bool:
    """Whether a server entry starts the signing bridge as a module: a hosted server as the
    harness's own process opens it."""
    args = config.get("args") if isinstance(config, Mapping) else None
    return isinstance(args, (list, tuple)) and list(args[:2]) == ["-m", mcp_servers.BRIDGE_MODULE]


def _other_documents(other: Mapping[str, Any], location: str) -> dict[str, dict[str, Any]]:
    """`other` as the arm starts it: a bridge entry runs the bridge file at `location` under
    `BRIDGE_INTERPRETER` with its own `env`; every other server goes through
    `with_tool_cache_env`."""
    servers = with_tool_cache_env(
        {name: config for name, config in other.items() if not is_bridge_entry(config)}
    )
    out: dict[str, dict[str, Any]] = {}
    for name, config in other.items():
        if is_bridge_entry(config):
            out[name] = {
                "command": BRIDGE_INTERPRETER,
                "args": [location, *list(config["args"])[2:]],
                "env": dict(config.get("env") or {}),
            }
        else:
            out[name] = servers[name]
    return out


def write_container_mcp_configs(
    run_dir: Path,
    arm: str,
    trial: int,
    *,
    lorekeeper: bool,
    other: Mapping[str, Any],
    lorekeeper_env: Mapping[str, str] | None = None,
    ambient_identity: bool = False,
    hosted_lorekeeper: Sequence[str] | None = None,
    bridge_location: str | None = None,
) -> tuple[Path, ...]:
    """The per-trial MCP config file(s) the container mounts under `/etc/arm`, in argv order.

    When `lorekeeper` (arm B): `mcp-<arm>-<n>.json` with the in-image server, `lorekeeper_env`'s
    `LOREKEEPER_*` values and the store identity's expansions (`lorekeeper_server_document`; a
    credential value in `lorekeeper_env` is refused there). Then, when `other` names any server:
    `mcp-other-<arm>-<n>.json` with `other` - the same `{name: config}` mapping
    `abx_harness.other_mcp_servers` returns - written through `with_tool_cache_env` (every
    stdio server gains `UV_CACHE_DIR=/tmp/uv-cache`, its own keys kept; the rest unchanged). Nothing
    to write yields `()`, and a refused value writes
    nothing at all. Returned in the order `agent_arm_argv` lists them: Lorekeeper first.

    `hosted_lorekeeper`: `mcp_servers.bridge_args` of a hosted Lorekeeper declaration, `None` for
    the in-image server. With it and `lorekeeper`, the document starts the signing bridge at
    `bridge_location` - the path the arm sees the bridge file at, the copy's own path by default -
    and the bridge's source is copied to `run_dir / bridge_file_name(arm, trial)`. The copy is not
    a config file and is not returned.

    An `other` entry that starts the signing bridge as a module (`is_bridge_entry`: a hosted
    server other than Lorekeeper) is written as the bridge file at `bridge_location` under
    `BRIDGE_INTERPRETER` with the entry's arguments and `env`, and the same copy is written.
    """
    documents: list[tuple[Path, dict[str, Any]]] = []
    bridge_copy: Path | None = None
    hosted: list[str] | None = None
    copy = run_dir / bridge_file_name(arm, trial)
    location = bridge_location or str(copy)
    if lorekeeper:
        if hosted_lorekeeper is not None:
            bridge_copy = copy
            hosted = [location, *hosted_lorekeeper]
        document = lorekeeper_server_document(
            lorekeeper_env or {}, ambient_identity=ambient_identity, hosted=hosted
        )
        documents.append((run_dir / lorekeeper_config_name(arm, trial), document))
    if other:
        servers = _other_documents(other, location)
        if any(map(is_bridge_entry, other.values())):
            bridge_copy = copy
        documents.append((run_dir / other_config_name(arm, trial), {"mcpServers": servers}))
    if documents:
        run_dir.mkdir(parents=True, exist_ok=True)
    for path, document in documents:
        path.write_text(json.dumps(document, indent=2), encoding="utf-8")
    if bridge_copy is not None:
        shutil.copyfile(mcp_servers.BRIDGE_FILE, bridge_copy)
    return tuple(path for path, _ in documents)


def container_argv(
    host_args: Sequence[str], mounts: ArmMounts, *, readable: Sequence[str] = ()
) -> list[str]:
    """`host_args` - the `claude` argv `agent_arm_argv` built - with container paths in place of host.

    `readable`: container-side directories appended as `--add-dir <dir>` after the
    mapping and before the audit - `run_agent_arm` passes the container's `/tmp`, the per-trial tmpfs,
    so the CLI's `blockReadsOutsideWorkingDirectories` does not refuse the arm's reads of its own
    `/tmp/preflight.log`. A value that is not an absolute container-side path (a host path, a relative
    one) is a `ValueError`: this parameter can never name something the container does not have.

    Every value following `--add-dir` or `--mcp-config` (both variadic: values run until the next
    flag) is mapped through the declared mounts - the worktree becomes `/workspace`, a declared MCP
    file `/etc/arm/<basename>`, a directory inside the worktree `/workspace/<relative>`; a value no
    mount covers is a `ValueError` naming the flag and the path. Every other token is unchanged, so
    the prompt, the settings document and the system prompt are byte-identical. Afterwards the whole
    argv is audited twice, and a hit is a `ValueError`, never a rewrite: a declared mount source
    appearing **anywhere** in any token (a worktree path quoted mid-sentence in a system prompt,
    say), and `foreign_host_paths`' rule for the rest - an absolute path at a token's start or after
    `=`/`:` that is not the container's own. A path this function was not told about is a path the
    container will not have.
    """
    out: list[str] = []
    i = 0
    while i < len(host_args):
        token = host_args[i]
        out.append(token)
        i += 1
        if token not in PATH_FLAGS:
            continue
        values: list[str] = []
        while i < len(host_args) and not host_args[i].startswith("-"):
            values.append(host_args[i])
            i += 1
        if not values:
            raise ValueError(f"{token} has no value to rewrite")
        for value in values:
            mapped = map_host_path(value, mounts)
            if mapped is None:
                raise ValueError(
                    f"{token} names {value}, which no declared mount covers "
                    f"(mounted: {', '.join(mounts.host_paths())})"
                )
            out.append(mapped)
    for directory in readable:
        if not directory.startswith("/") or foreign_host_paths([directory], mounts):
            raise ValueError(
                f"readable {directory!r} is not a container-side directory; the container will not "
                f"have it (mounted: {', '.join(mounts.host_paths())})"
            )
        out += ["--add-dir", directory]
    sources = mounts.host_paths()
    leaks = [src for token in out for src in sources if src in token]
    leaks += [p for p in foreign_host_paths(out, mounts) if p not in leaks]
    if leaks:
        raise ValueError(
            f"host path(s) remain in the container argv outside {'/'.join(PATH_FLAGS)}: "
            f"{', '.join(dict.fromkeys(leaks))}"
        )
    return out
