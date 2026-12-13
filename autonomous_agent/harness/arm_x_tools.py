"""Arm X's parity tools: ``bash``, ``clone_repository`` and ``git_fetch``, plus the git-exclude writers.

The three Strands tools that give arm X the tool surface the agent arms have, and the two
git-exclude writers (``prepare_scratch``, ``exclude_pipeline_documents``) that exist only for them.
Each section opens with a comment block saying how its tool is shaped.
"""

from __future__ import annotations

import re
import shlex
import subprocess
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mcp import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamablehttp_client
from strands import tool
from strands.tools.mcp import MCPClient

from autonomous_agent import processes
from autonomous_agent.activity import EXIT_CODE_KEY
from autonomous_agent.grounding.lorekeeper import server_environment
from autonomous_agent.harness import harness_config

if TYPE_CHECKING:
    from autonomous_agent.harness.multirepo import RepoDaemon

# ================================================================================================
# bash
# ================================================================================================
# Arm X's blanket shell: the parity equivalent of the agent arms' unscoped `Bash` grant.
#
# Unlike `git_fetch`, there is deliberately no
# whitelist here: `sh -c` because pipes and redirects are the point of a shell grant, and
# what bounds it is exactly what bounds the agent arms' Bash — the host user and the trial's
# clock. Without `exec_argv` it runs on the host for every role (the same disclosed property
# `git_fetch` carries), with the trial's worktree as its working directory, which is where the
# agent arms' shell starts.

#: What the tool is called in the transcript, the allowlists and the accounting.
# --- other MCP servers ------------------------------------------------------------------------
#
# Every non-`lorekeeper` server in this project's `.mcp.json` is granted to every arm. The agent
# arms receive them as a second `--mcp-config` file and the CLI expands `${VAR}` / `${VAR:-default}`
# itself; arm X runs in-process, so the harness opens one Strands `MCPClient` per server here and
# has to do the expansion the CLI would. Tool names are prefixed `mcp__<server>__<tool>` - Strands
# renames `f"{prefix}_{tool}"`, hence the trailing underscore - so an arm-X call reads exactly as
# the CLI arms' does and `activity.py`'s `mcp__` classifier counts it as an MCP call.

#: `${NAME}` or `${NAME:-default}` - the two forms the agent CLI expands in `.mcp.json`.
_ENV_REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def expand_mcp_env(value: str, env: Mapping[str, str]) -> str:
    """Expand `${VAR}` and `${VAR:-default}` as the CLI does: unset or empty falls to the default
    (the shell's `:-` rule), and an unset `${VAR}` with no default becomes the empty string."""

    def _sub(match: re.Match[str]) -> str:
        current = env.get(match.group(1), "")
        if current:
            return current
        return match.group(2) if match.group(2) is not None else ""

    return _ENV_REF.sub(_sub, value)


def expanded_server(server: Mapping[str, Any], env: Mapping[str, str]) -> dict[str, Any]:
    """The server block with every string the CLI would expand, expanded.

    `abx_harness._preflight_mcp_client`'s agent-arms-only fallback builds the Lorekeeper preflight
    client from `.mcp.json`'s declared block with it, so the command is the expanded interpreter and
    not the literal `${LOREKEEPER_PYTHON:-python3}`.
    """
    out: dict[str, Any] = dict(server)
    if isinstance(out.get("command"), str):
        out["command"] = expand_mcp_env(out["command"], env)
    if isinstance(out.get("args"), list):
        out["args"] = [expand_mcp_env(a, env) if isinstance(a, str) else a for a in out["args"]]
    for key in ("env", "headers"):
        if isinstance(out.get(key), dict):
            out[key] = {
                k: (expand_mcp_env(v, env) if isinstance(v, str) else v)
                for k, v in out[key].items()
            }
    if isinstance(out.get("url"), str):
        out["url"] = expand_mcp_env(out["url"], env)
    return out


def other_mcp_clients(
    servers: Mapping[str, Mapping[str, Any]], env: Mapping[str, str]
) -> list[Any]:
    """One `MCPClient` per other server, unopened, tools prefixed `mcp__<server>__`.

    A stdio server (`command` + `args` + `env`) is spawned with the SDK's default environment
    plus its declared `env`, which is what the CLI does; an http server (`type: "http"` or a
    bare `url`) goes over streamable HTTP with its `headers`. Anything else raises `ValueError`,
    which the preflight turns into a pre-spend refusal - the operator configured the server, so a
    shape this harness cannot open is a configuration fault, not something to skip quietly.
    """
    clients: list[Any] = []
    for name, raw in servers.items():
        cfg = expanded_server(raw, env)
        kind = cfg.get("type") or ("http" if cfg.get("url") else "stdio")
        if kind == "stdio" and cfg.get("command"):
            # The SDK's default environment plus the shell's `LOREKEEPER_*`/`AWS_*`, the
            # declared block winning - so a proxy such as `aws-mcp` signs with the shell's
            # credentials under arm X exactly as it does under the CLI.
            params = StdioServerParameters(
                command=cfg["command"],
                args=list(cfg.get("args") or []),
                env=server_environment(env, declared=cfg.get("env") or None),
            )

            def _stdio(params: StdioServerParameters = params) -> Any:
                return stdio_client(params)

            transport: Any = _stdio
        elif kind in ("http", "streamable-http", "streamable_http") and cfg.get("url"):
            url, headers = cfg["url"], cfg.get("headers") or None

            def _http(url: str = url, headers: Any = headers) -> Any:
                return streamablehttp_client(url, headers=headers)

            transport = _http
        else:
            raise ValueError(
                f"unsupported MCP server type for {name!r}: {kind!r} "
                "(a stdio server needs `command`, an http server needs `url`)"
            )
        clients.append(MCPClient(transport, prefix=f"mcp__{name}_"))
    return clients


def other_server_tools(clients: Sequence[Any]) -> list[Any]:
    """Every tool the opened other servers advertise, in server order, already prefixed."""
    return [t for client in clients for t in client.list_tools_sync()]


BASH_TOOL_NAME = "bash"

#: A build or test run is the whole reason this grant exists, so the cap is generous; the
#: harness clock (1,800 s per agent-arm trial, arm X's own budget) is the real bound.
#: The contained shape runs the same figure as an in-container `timeout`, so both shapes cut a
#: runaway command alike.
BASH_TIMEOUT_S: int = harness_config.default("bash_timeout_s")
_BASH_TIMEOUT_S = BASH_TIMEOUT_S

#: Enough of a build log to act on without flooding a role's context.
_BASH_OUTPUT_CAP = 20_000


def build_bash_tool(
    workdir: Path,
    *,
    exec_argv: Callable[[str], Sequence[str]] | None = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> Any:
    """A blanket `bash` tool closed over one trial's worktree.

    With `exec_argv` the command does not run on the host. The harness passes
    `lambda c: exec_argv(runtime, name, c, BASH_TIMEOUT_S)`
    (`arm_container.exec_argv`), so every call becomes `docker exec -w /workspace <run
    container> sh -c 'timeout -k 5 600 sh -c <command>'` - the same output cap, the same exit-code
    report, but the process tree lives and dies inside the trial's container, where the host's
    filesystem does not exist. `runner` is the subprocess seam (`subprocess.run` by default). Without
    `exec_argv` the tool is the host shell in the worktree.

    The result is the tool-result dict - the text as its one content
    block, plus the command's exit code under `activity.EXIT_CODE_KEY` beside `content`, where
    `RoleActivityRecorder` reads it for the `tool`/`result` event (`exit_code`, and `ok` judged on
    it, as for `sandbox_shell`). A command that did not finish carries none.

    Closed over the working directory only — nothing else is the harness's to decide, since
    "blanket" is the request. A role can `cd` wherever the host user can; so can the agent
    arms it exists to match.
    """
    cwd = workdir.resolve()
    run = runner if runner is not None else subprocess.run

    def _answer(text: str, exit_code: int | None = None) -> dict[str, Any]:
        """The tool result: the text the model reads, and the command's exit code
        beside `content` where there is one (`activity.EXIT_CODE_KEY`, as `sandbox_shell`'s)."""
        result: dict[str, Any] = {"status": "success", "content": [{"text": text}]}
        if exit_code is not None:
            result[EXIT_CODE_KEY] = exit_code
        return result

    def _contained(command: str) -> dict[str, Any]:
        assert exec_argv is not None
        try:
            proc = run(
                list(exec_argv(command)),
                capture_output=True,
                text=True,
                timeout=BASH_TIMEOUT_S + 30,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return _answer(f"`{command}` did not finish within {BASH_TIMEOUT_S}s.")
        out = (proc.stdout + proc.stderr)[:_BASH_OUTPUT_CAP]
        if proc.returncode != 0:
            return _answer(f"`{command}` failed (exit {proc.returncode}):\n{out}", proc.returncode)
        return _answer(out or "(no output)", 0)

    @tool(name=BASH_TOOL_NAME)
    def bash_impl(command: str) -> dict[str, Any]:
        """Run a shell command in this run's workspace, exactly as you would type it.

        Args:
            command: The command line, run through a real shell — pipes, redirects and `&&`
                work. The working directory is this run's workspace; build and test commands
                (for example `mvn test`) run against the code there.

        Returns:
            The command's combined output (truncated if very long), and its exit code when
            it failed.
        """
        if exec_argv is not None:
            return _contained(command)
        try:
            # The tool is a shell by design: it runs the command the role typed. This branch is the
            # uncontained form (no run container was asked for); it is bounded by the trial's
            # worktree as cwd, the timeout and the output cap, with the host user's reach.
            proc = processes.run(
                ["sh", "-c", command],
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=_BASH_TIMEOUT_S,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return _answer(f"`{command}` did not finish within {_BASH_TIMEOUT_S}s.")
        out = (proc.stdout + proc.stderr)[:_BASH_OUTPUT_CAP]
        if proc.returncode != 0:
            # The arm should see the real error, not a generic failure - same rule as
            # `git_fetch`: a failing command is a finding the arm should read.
            return _answer(f"`{command}` failed (exit {proc.returncode}):\n{out}", proc.returncode)
        return _answer(out or "(no output)", 0)

    return bash_impl


# ================================================================================================
# clone_repository
# ================================================================================================
# Arm X's one way to pay the clone the multi-repo layout charges. Owned by the harness.
#
# **Why this lives in the harness and not in the pipeline.** Under ``--layout multirepo`` each
# service is served as its own git remote and reading a peer costs a clone - that is the whole point
# of the layout (see ``multirepo.py``). Arm B is handed ``Bash`` for it (see ``agent_arm_argv`` in
# ``abx_harness.py``). Arm X's developers get Lorekeeper read tools plus ``file_editor``, which cannot
# fetch a repository, so this tool is their way to clone a peer.
#
# The capability lives here rather than in ``autonomous_agent/``: the
# pipeline ships with no ability to fetch a repository, and ``build_roles(extra_developer_tools=...)``
# is empty outside the benchmark. What arm X gets is this closure, and only for this layout, so arm X
# under ``--layout multirepo`` is a *variant* of the shipped product.
#
# **Three constraints this tool must satisfy.**
#
# * Its destination argument is spelled ``path``, which is in the ``Guardrail``'s ``_PATH_KEYS``
#   (``guardrails/hooks.py:15``). That is what makes the clone jailed for free: the developer's jail is
#   the whole trial root (see ``run_multirepo_trial`` in ``abx_harness.py``), so a clone under ``scratch/`` is already legal and needs
#   no loosening. A tool spelling it ``dest`` or ``target`` would be **unguarded** - allowlisted by
#   name with arguments the jail never inspects, which is worse than no allowlist (``command`` is
#   not a path key either, so the guardrail cannot see a shell string at all).
# * The clone must land in a directory **named exactly after the service**, because
#   ``multirepo.cloned_repos`` keys what it finds by directory name and ignores anything else. A clone
#   into ``peer/`` would be invisible to ``collect``, so the arm's work would not be scored.
#   It is enforced rather than corrected, so the model is
#   told, not quietly overridden.
# * Only a **served** service may be fetched. The service list is public to both arms already (the
#   preamble names every repository), so validating against it leaks nothing; it stops a typo being
#   reported as a network failure.

#: What the tool is called in the transcript, the allowlist and the accounting. Named here so the
#: harness can allowlist it without importing the closure.
CLONE_TOOL_NAME = "clone_repository"


def build_clone_tool(daemon: RepoDaemon, services: list[str], scratch: Path) -> Any:
    """A `clone_repository` tool closed over one running estate and one trial's scratch directory.

    Closed over rather than parameterised because the port and the scratch path are facts about the
    trial, not decisions for the model: an arm that could name its own destination root would be able
    to clone outside the tree `collect` scores, and an arm that could name a port could reach
    something that is not this estate.
    """
    served = sorted(services)
    scratch_root = scratch.resolve()

    @tool(name=CLONE_TOOL_NAME)
    def clone_repository_impl(service: str, path: str) -> str:
        """Clone one of the organisation's other repositories so you can read or change it.

        Repository contents are not searchable until cloned - this is the only way to see another
        repository's files. Use it when a change needs a service other than the one you start in.

        Args:
            service: The repository name, exactly as listed in the working-environment section of
                your task. Only those names are served.
            path: Absolute destination directory, which **must** be inside the scratch directory
                named in your task and **must** end with the service name - for example
                `<scratch>/ts-config-service` for service `ts-config-service`. A clone placed
                anywhere else is not counted as part of your work.

        Returns:
            A confirmation naming the local path and how many files it contains, or an explanation
            of what was wrong with the request. Edit the clone in place with `file_editor`; that
            clone is the deliverable for that repository.
        """
        if service not in served:
            return (
                f"No repository named {service!r} is served. The repositories are: "
                f"{', '.join(served)}."
            )

        target = Path(path).expanduser()
        if not target.is_absolute():
            return f"path must be absolute; got {path!r}."
        target = target.resolve()

        if scratch_root != target.parent and scratch_root not in target.parents:
            return (
                f"path must be inside {scratch_root}; got {target}. Clone into "
                f"{scratch_root / service} instead."
            )
        if target.name != service:
            return (
                f"the destination directory must be named {service!r} so the repository is "
                f"recognised; got {target.name!r}. Use {target.parent / service} instead."
            )

        if (target / ".git").exists():
            return f"{service} is already cloned at {target}; read or edit it there."

        try:
            daemon.clone(service, target)
        except RuntimeError as exc:
            # The arm should see the git error rather than a generic failure: a refused clone is a
            # finding about the estate, not a bug in the task.
            return f"cloning {service} failed: {exc}"

        files = sum(1 for p in target.rglob("*") if p.is_file() and ".git" not in p.parts)
        return (
            f"Cloned {service} to {target} ({files} files). Edit it in place with file_editor; "
            f"that clone is the deliverable for {service}."
        )

    return clone_repository_impl


# ================================================================================================
# git_fetch and the git-exclude writers
# ================================================================================================
# Arm X's scoped git tool: the pipeline-shaped `Bash(git clone:*)` / `Bash(git ls-remote:*)`.
#
# The agent arms hold those two Bash patterns; the harness
# injects this tool into **every** role via `build_roles(extra_role_tools=…)`
# (`autonomous_agent/harness/abx_harness.py::run_arm_x`). It is deliberately *narrower* than the CLI patterns in the
# ways a pattern cannot be: the CLI hands whatever follows `git clone` to a real shell, while this
# tool never touches one — `shlex` tokens straight to `subprocess`, no dash options
# (`--upload-pack=<cmd>` executes an arbitrary program), only fetch transports (`git://`,
# `http(s)://`, `file://`; `ext::` executes its payload), and a destination the model does not
# choose: clones land inside the scratch directory the harness closed the tool over — inside the
# worktree (see `prepare_scratch`), git-excluded so the scorers never read a fetched repository
# as authored work. Refusals are returned
# sentences rather than exceptions, as in the `clone_repository` section above: a refused fetch is a finding the arm
# should read, not a crash.
#
# Beside `clone_repository` rather than replacing it: `clone_repository` is the multirepo layout's
# service-name affordance for the Developer, this is the all-roles parity grant.

#: The clone destination inside a trial's worktree. Inside, so the roles' `file_editor`
#: workspace jail covers what `git_fetch` lands there (a scratch beside the worktree would hold
#: clones the roles are forbidden to read). Kept out of the score not by geography but by a git exclude:
#: `prepare_scratch` writes this name into the worktree's exclude file, so `capture_diff`'s
#: untracked-file synthesis and `touched_services`' status walk never see it.
SCRATCH_DIR_NAME = ".parity-scratch"

#: The pipeline's own document names, hidden from arm X's diff at capture. The Developer is
#: *instructed* to write `tasks.md` into its jailed
#: workspace - the scored worktree - and under `authority_edits` any host-side role can misplace
#: its deliverable at the root the same way; without this exclude the run's own paperwork would
#: fail `no_new_service`. The authoritative copies live in
#: the AA run directory (`aa-runs/`) regardless. Each run records the list it
#: ran under in `run_meta.json`, so a report reads a run's semantics from its record.
PIPELINE_DOCUMENT_NAMES: tuple[str, ...] = (
    "tasks.md",
    "requirements.md",
    "design.md",
    "status.md",
    "HALT.md",
)


def _write_exclude_lines(worktree: Path, lines: Sequence[str]) -> bool:
    """Append `lines` to the worktree's git exclude file, once each. False on a non-git tree.

    The path comes from `git rev-parse --git-path info/exclude`, which resolves correctly for a
    linked worktree; idempotent, so a resumed trial does not stack duplicate lines. One writer
    for every exclude the harness places (`prepare_scratch`, `exclude_pipeline_documents`), so
    a third caller cannot hand-roll a subtly different append.
    """
    probe = subprocess.run(
        ["git", "rev-parse", "--git-path", "info/exclude"],
        cwd=worktree,
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode != 0:
        # Not a git tree - the harness's own stubbed tests, and nothing else: every real trial
        # worktree is one. With no git there is no diff to protect, so the exclude has nothing
        # to do.
        return False
    exclude_path = Path(probe.stdout.strip())
    if not exclude_path.is_absolute():
        exclude_path = worktree / exclude_path
    existing = exclude_path.read_text(encoding="utf-8") if exclude_path.exists() else ""
    missing = [line for line in lines if line not in existing.splitlines()]
    if missing:
        exclude_path.parent.mkdir(parents=True, exist_ok=True)
        exclude_path.write_text(
            existing
            + ("" if existing.endswith("\n") or not existing else "\n")
            + "".join(line + "\n" for line in missing),
            encoding="utf-8",
        )
    return True


def prepare_scratch(worktree: Path) -> Path:
    """Create the parity scratch inside `worktree` and hide it from the score.

    The two properties this buys are the whole point: the workspace jail can reach the clones
    (readable), and the scoring instruments cannot (invisible). On a non-git tree the directory
    alone is the contract the tool and the jail need.
    """
    scratch = worktree / SCRATCH_DIR_NAME
    scratch.mkdir(parents=True, exist_ok=True)
    _write_exclude_lines(worktree, [f"{SCRATCH_DIR_NAME}/"])
    return scratch


def exclude_pipeline_documents(worktree: Path) -> tuple[str, ...]:
    """Hide the pipeline's own root-level documents from the score.

    Root-anchored (`/tasks.md`), deliberately: only a document *misplaced at the worktree root*
    is the run's own paperwork - the same name written inside a service directory is authored
    work and must keep scoring. Returns the names hidden so callers can record them; `()` on a
    non-git tree, where nothing was hidden because there is no diff to hide it from.
    """
    if _write_exclude_lines(worktree, [f"/{name}" for name in PIPELINE_DOCUMENT_NAMES]):
        return PIPELINE_DOCUMENT_NAMES
    return ()


#: What the tool is called in the transcript, the allowlists and the accounting. Named here so
#: the harness can allowlist it without importing the closure.
GIT_FETCH_TOOL_NAME = "git_fetch"

#: Fetch transports only. `ext::` and `fd::` run commands; ssh reaches credentials. The benchmark
#: estates are served over git:// (the daemon) and file:// (tests); http(s) is allowed because the
#: CLI arms' pattern allows it and it fetches rather than executes.
_SCHEMES = ("git://", "http://", "https://", "file://")

_USAGE = (
    "Only `git clone <url> [directory]` and `git ls-remote <url> [ref...]` are served. "
    f"URLs must start with one of {', '.join(_SCHEMES)}; no option (`-`/`--`) tokens; "
    "a clone directory must be a bare name, not a path."
)

#: Enough for a ref listing or a clone's chatter without flooding a role's context.
_GIT_FETCH_OUTPUT_CAP = 4_000

_GIT_FETCH_TIMEOUT_S: int = harness_config.default("git_fetch_timeout_s")


def build_git_fetch_tool(scratch: Path) -> Any:
    """A `git_fetch` tool closed over one trial's scratch directory.

    Closed over rather than parameterised for `clone_repository`'s reason: the destination root is a
    fact about the trial, not a decision for the model. An arm that could name its own destination
    could clone into the scored worktree and have a fetched repository read as authored work.
    """
    scratch_root = scratch.resolve()

    @tool(name=GIT_FETCH_TOOL_NAME)
    def git_fetch_impl(command: str) -> str:
        """Fetch another repository so you can read it: `git clone` or `git ls-remote`.

        Args:
            command: The full git command, exactly as you would type it — for example
                `git clone git://host/service-name` or `git ls-remote git://host/service-name`.
                Only those two subcommands are served. A cloned repository lands inside this
                run's scratch directory under the name you gave (or the repository's own name),
                and the reply tells you the resulting path.

        Returns:
            The command's output and, for a clone, the local path it landed at — or an
            explanation of what was wrong with the request.
        """
        try:
            tokens = shlex.split(command)
        except ValueError as exc:
            return f"could not parse the command ({exc}). {_USAGE}"
        if len(tokens) < 3 or tokens[0] != "git" or tokens[1] not in ("clone", "ls-remote"):
            return f"not a served command: {command!r}. {_USAGE}"
        if any(t.startswith("-") for t in tokens[2:]):
            return f"option tokens are not served: {command!r}. {_USAGE}"
        url = tokens[2]
        if not url.startswith(_SCHEMES):
            return f"URL scheme not served: {url!r}. {_USAGE}"

        if tokens[1] == "clone":
            name = tokens[3] if len(tokens) > 3 else url.rstrip("/").rsplit("/", 1)[-1]
            name = name.removesuffix(".git") or "repository"
            # A bare name, so the destination cannot climb out of the scratch directory.
            if "/" in name or name in (".", ".."):
                return (
                    f"the clone directory must be a bare name inside this run's scratch "
                    f"directory; got {name!r}. {_USAGE}"
                )
            target = scratch_root / name
            if target.exists():
                return f"{target} already exists; read it there or ls-remote instead."
            argv = ["git", "clone", url, str(target)]
        else:
            argv = ["git", "ls-remote", url, *tokens[3:]]

        try:
            # An argument vector, no shell: `git clone` or `git ls-remote` with a URL of a served
            # scheme, no option token and a bare directory name, all checked above.
            proc = processes.run(
                argv,
                cwd=scratch_root,
                capture_output=True,
                text=True,
                timeout=_GIT_FETCH_TIMEOUT_S,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return f"`{' '.join(argv)}` did not finish within {_GIT_FETCH_TIMEOUT_S}s."
        out = (proc.stdout + proc.stderr)[:_GIT_FETCH_OUTPUT_CAP]
        if proc.returncode != 0:
            # The arm should see the git error rather than a generic failure: a refused fetch
            # is a finding about the estate, not a bug in the task.
            return f"`{' '.join(argv)}` failed (exit {proc.returncode}):\n{out}"
        if tokens[1] == "clone":
            return f"Cloned to {scratch_root / name}. Read it there.\n{out}"
        return out or "(no refs reported)"

    return git_fetch_impl
