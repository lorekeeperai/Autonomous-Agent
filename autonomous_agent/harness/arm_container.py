"""The pure builders behind the contained arms: image name, mount set,
allow-listed environment, `docker run`/`kill`/`exec` argv and the sandboxed `--settings` document.

**Why a module of pure functions.** An arm launched with a blanket `Bash` grant and the harness's
whole environment can reach this checkout and read the task registry - the expected-directory
list. So the paths are **absent**: each trial runs in a throwaway container with a fixed set of
mount kinds and an environment built from an allow-list, and this module is the one place that
shape is decided, so a test can read every argument without a daemon.

Nothing here runs a process, reads `os.environ`, or touches a path other than to spell it.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from autonomous_agent import processes
from autonomous_agent.containers import (
    CACHE_TMPFS_OPTIONS,
    CONTAINER_CONFIG_DIR,
    CONTAINER_ETC,
    CONTAINER_HOME,
    CONTAINER_JAVA_HOME,
    CONTAINER_LANG,
    CONTAINER_TMP,
    CONTAINER_TMPFS,
    CONTAINER_USER,
    CONTAINER_UV_CACHE_DIR,
    CONTAINER_WORKSPACE,
    CREDENTIAL_KEYS,
    KEEP_ALIVE_COMMAND,
    LOREKEEPER_PREFIX,
    PIDS_LIMIT,
    REQUIRED_CREDENTIAL_KEYS,
    TMP_TMPFS_OPTIONS,
    TMPFS_OPTIONS,
    TOOL_CACHE_ENV,
    LaunchArgv,
    LaunchEnvironmentMissing,
    container_run_argv,
    exec_argv,
    foreign_host_paths,
    kill_argv,
    launch_env_of,
    process_environment,
)
from autonomous_agent.harness import harness_config

#: The image the contained arms run in (`arm_image/build.sh` builds it); empty counts as unset.
ARM_IMAGE_ENV = "AA_ARM_IMAGE"
DEFAULT_ARM_IMAGE: str = harness_config.default("images.arm")

#: The container-side paths, tmpfs options, user, pids limit, keep-alive command, the images'
#: environment constants and the credential/Lorekeeper key sets live in the product:
#: the roles run in containers built by the same
#: rules, so `autonomous_agent/containers.py` owns the shape and this module re-exports every name
#: its callers and tests import. `CONTAINER_PATH` here is the *arm* image's PATH (no `/opt/aa/venv`),
#: because that image carries Claude Code and not this package.
#: `CONTAINER_ESTATE`: where a contained
#: agent arm sees the estate's bare mirrors - read-only, under the container home so the argv audit
#: (`containers.foreign_host_paths`) reads it as the container's own.
CONTAINER_ESTATE = f"{CONTAINER_HOME}/estate"

__all__ = [
    "ARM_CLI_FLAGS_NOT_JUDGED_UNTIL",
    "ARM_IMAGE_ENV",
    "CACHE_TMPFS_OPTIONS",
    "CONTAINER_CONFIG_DIR",
    "CONTAINER_ESTATE",
    "CONTAINER_ETC",
    "CONTAINER_HOME",
    "CONTAINER_JAVA_HOME",
    "CONTAINER_LANG",
    "CONTAINER_PATH",
    "CONTAINER_TMP",
    "CONTAINER_TMPFS",
    "CONTAINER_USER",
    "CONTAINER_UV_CACHE_DIR",
    "CONTAINER_WORKSPACE",
    "CONTEXT_BOUND_DEFAULT_SOURCE",
    "CONTEXT_BOUND_ENV",
    "CONTEXT_BOUND_FLAG",
    "CONTEXT_BOUND_FLAGGED_ENV",
    "CONTEXT_BOUND_MAX",
    "CONTEXT_BOUND_MIN",
    "CONTEXT_BOUND_OFF",
    "CONTEXT_BOUND_OPTION_SOURCE",
    "CREDENTIAL_KEYS",
    "DEFAULT_ARM_IMAGE",
    "DEFAULT_CONTEXT_BOUND",
    "DEFAULT_DENY_READ",
    "KEEP_ALIVE_COMMAND",
    "LOREKEEPER_PREFIX",
    "NODE24_BIN",
    "PIDS_LIMIT",
    "READ_BOUNDARIES",
    "READ_BOUNDARY_CLI",
    "READ_BOUNDARY_CONTAINER",
    "READ_BOUNDARY_ENV",
    "READ_DENY_RULES",
    "REQUIRED_CREDENTIAL_KEYS",
    "SHELL_DENIED_ENV",
    "TMPFS_OPTIONS",
    "TMP_TMPFS_OPTIONS",
    "TOOLCHAIN_PATHS",
    "TOOL_CACHE_ENV",
    "ArmMounts",
    "LaunchArgv",
    "LaunchEnvironmentMissing",
    "arm_image",
    "bedrock_domains",
    "cli_flags_line",
    "cli_flags_record",
    "cli_flags_refusal",
    "container_env",
    "container_path",
    "container_run_argv",
    "context_bound_refusal",
    "context_bound_setting",
    "context_bound_source",
    "exec_argv",
    "flags_in_help",
    "flags_not_judged_refuses",
    "foreign_host_paths",
    "kill_argv",
    "launch_cli_flags",
    "launch_env_of",
    "process_environment",
    "read_boundary_of",
    "read_boundary_setting",
    "run_launch",
    "sandboxed_settings_document",
]

CONTAINER_PATH = (
    f"{CONTAINER_HOME}/.local/bin:/opt/maven/bin:/usr/local/go/bin:/usr/local/bin:/usr/bin:/bin"
)

#: Node 24, side by side at `/opt/node24` in the arm image. Node 20 stays at `/usr/local` for
#: Claude Code and the
#: image's own `PATH` is `CONTAINER_PATH`, so a Maven run's container never sees Node 24;
#: a Node corpus gets `/opt/node24/bin` *first* through `container_path("node")`,
#: and Claude Code then runs on Node 24 under that PATH (the CLI supports Node 18+; build.sh smokes
#: `claude --version` under both).
NODE24_BIN = "/opt/node24/bin"
TOOLCHAIN_PATHS: Mapping[str, str] = {
    "maven": CONTAINER_PATH,
    "node": f"{NODE24_BIN}:{CONTAINER_PATH}",
}

#: The sandbox document's read denials: everything a mount could sit under except the workspace.
DEFAULT_DENY_READ: tuple[str, ...] = tuple(harness_config.default("arms.sandbox.deny_read"))
#: Read rules Claude Code evaluates for its own `Read` tool; the sandbox bounds `Bash`.
READ_DENY_RULES: tuple[str, ...] = ("Read(//)", "Read(~/)")
#: Never handed to a shell subprocess inside the container.
SHELL_DENIED_ENV: tuple[str, ...] = tuple(harness_config.default("arms.sandbox.denied_env"))

#: Where an arm's reads are bounded. `container`
#: (the default): the per-trial container is the boundary, so the inline document carries neither
#: `permissions.blockReadsOutsideWorkingDirectories` nor the `Read(//)`/`Read(~/)` rules - a shell command,
#: a script, an interpreter or the `Read` tool may read any path the container exposes, because every such
#: path is the arm's own (the audit's `contained_arm` channel). `cli`: the CLI's own read block
#: on top of the container. The block refuses shell commands for their *shape* (a subshell, a
#: `"$f"` expansion, `python3 -c`, a `find` over a computed path), each a legitimate read inside the service.
READ_BOUNDARY_ENV = "AA_ARM_READ_BOUNDARY"
READ_BOUNDARY_CONTAINER = "container"
READ_BOUNDARY_CLI = "cli"
READ_BOUNDARIES: tuple[str, ...] = (READ_BOUNDARY_CONTAINER, READ_BOUNDARY_CLI)

#: The context bound an agent arm is launched with. Without a bound a session never compacts within
#: the model's window, so every turn re-reads the whole context and cache reads are a large share of an
#: arm's cost. The mechanism is the CLI's own
#: `--autocompact <auto|tokens>` ("Auto-compact window size (auto, or 100k-1M tokens)", `claude --help` of
#: the arm image's CLI): the session is summarised when its context nears the window. `AA_ARM_CONTEXT_BOUND`
#: is that window in tokens (`150000`, or `150k`), `off` (or `0`) for no flag;
#: unset is `DEFAULT_CONTEXT_BOUND`. Applied alike to every agent arm, in a container and in a hosted
#: session (the flag rides the argv the harness builds for both).
CONTEXT_BOUND_ENV = "AA_ARM_CONTEXT_BOUND"
CONTEXT_BOUND_FLAG = "--autocompact"
DEFAULT_CONTEXT_BOUND: int = harness_config.default("context_bound")
#: The range the CLI accepts for the flag (its own refusal names it).
CONTEXT_BOUND_MIN: int = harness_config.default("context_bound_min")
CONTEXT_BOUND_MAX: int = harness_config.default("context_bound_max")
#: The values that switch the bound off.
CONTEXT_BOUND_OFF: tuple[str, ...] = ("off", "0")
#: `run-meta.json`'s `context_bound_source` when the variable is unset, and when the harness option set it.
CONTEXT_BOUND_DEFAULT_SOURCE = "default"
CONTEXT_BOUND_OPTION_SOURCE = "--agent-context-bound"
#: Set by the harness beside the variable when its `--agent-context-bound` wrote it: the value the
#: variable held before (empty for none).
CONTEXT_BOUND_FLAGGED_ENV = "AA_ARM_CONTEXT_BOUND_FLAGGED"

_ABSOLUTE = re.compile(r"(^|[=:])(/[^\s:]*)")
_CONTEXT_BOUND = re.compile(r"^(\d+)(k?)$")


def arm_image(env: Mapping[str, str]) -> str:
    """`AA_ARM_IMAGE`, or the default; an empty value counts as unset (the repository's convention)."""
    return env.get(ARM_IMAGE_ENV) or str(harness_config.value("images.arm"))


def read_boundary_setting(env: Mapping[str, str]) -> str:
    """`AA_ARM_READ_BOUNDARY`: `cli` when it says so (case and surrounding space ignored), `container`
    otherwise - an empty or unknown value counts as unset, the repository's convention."""
    value = (env.get(READ_BOUNDARY_ENV) or "").strip().lower()
    if not value:
        # `[harness] read_boundary` under the operator's overlay.
        value = str(harness_config.value("read_boundary")).strip().lower()
    return READ_BOUNDARY_CLI if value == READ_BOUNDARY_CLI else READ_BOUNDARY_CONTAINER


def _context_bound(env: Mapping[str, str]) -> tuple[int | None, str]:
    """`(bound, refusal)` of `AA_ARM_CONTEXT_BOUND`: the bound in tokens (`None` for off) and `""`,
    or `None` and why the value cannot be used."""
    raw = env.get(CONTEXT_BOUND_ENV) or ""
    value = raw.strip().lower()
    if not value:
        # `[harness] context_bound` under the operator's overlay; 0 switches the bound off.
        configured = int(harness_config.value("context_bound"))
        return (configured or None), ""
    if value in CONTEXT_BOUND_OFF:
        return None, ""
    match = _CONTEXT_BOUND.match(value)
    tokens = int(match.group(1)) * (1000 if match.group(2) else 1) if match else None
    if tokens is None or not CONTEXT_BOUND_MIN <= tokens <= CONTEXT_BOUND_MAX:
        return None, (
            f"{CONTEXT_BOUND_ENV}={raw!r} is not a context bound: give tokens from {CONTEXT_BOUND_MIN} to "
            f"{CONTEXT_BOUND_MAX} (the range the CLI's {CONTEXT_BOUND_FLAG} accepts; `150k` is 150000), "
            f"`off` for none, or unset it for the default of {DEFAULT_CONTEXT_BOUND}"
        )
    return tokens, ""


def context_bound_refusal(env: Mapping[str, str]) -> str:
    """Why `AA_ARM_CONTEXT_BOUND` cannot be used, `""` when it can - asked before anything is spent, so a
    value the CLI would refuse never costs both agent arms their launch."""
    return _context_bound(env)[1]


def context_bound_setting(env: Mapping[str, str]) -> int | None:
    """`AA_ARM_CONTEXT_BOUND` in tokens: `DEFAULT_CONTEXT_BOUND` when unset or empty, `None` when it says
    `off` (or `0`). Raises `ValueError` with `context_bound_refusal`'s words on any other value the CLI
    would not take."""
    bound, refusal = _context_bound(env)
    if refusal:
        raise ValueError(refusal)
    return bound


def context_bound_source(env: Mapping[str, str]) -> str:
    """What set the bound: `--agent-context-bound` when the harness option wrote the variable, the
    variable's name when it holds a value of its own, `default` otherwise."""
    if CONTEXT_BOUND_FLAGGED_ENV in env:
        return CONTEXT_BOUND_OPTION_SOURCE
    return (
        CONTEXT_BOUND_ENV
        if (env.get(CONTEXT_BOUND_ENV) or "").strip()
        else CONTEXT_BOUND_DEFAULT_SOURCE
    )


def launch_cli_flags(env: Mapping[str, str]) -> tuple[str, ...]:
    """The flags this launch will pass to the arm CLI that exist only from some CLI build on -
    the context bound's, and only when the bound is on. The arm-CLI preflight asks the
    image's `claude --help` for each before anything is spent; a flag added to the launch that an older
    CLI lacks is added here. A bound its own check refuses names no flag: that refusal is printed first.
    """
    bound, refusal = _context_bound(env)
    return (CONTEXT_BOUND_FLAG,) if bound is not None and not refusal else ()


def flags_in_help(help_text: str, flags: Sequence[str]) -> tuple[str, ...]:
    """Those of `flags` the CLI's `--help` text names as a whole option: `--flag` followed by
    anything but a letter, a digit, `-` or `_`, so a longer option that starts alike is not it."""
    return tuple(
        flag
        for flag in flags
        if re.search(rf"(?<![\w-]){re.escape(flag)}(?![\w-])", help_text or "")
    )


def _flags_missing(flags: Sequence[str], known: Sequence[str] | None) -> list[str]:
    return [] if known is None else [flag for flag in flags if flag not in known]


#: The last day a place that does not
#: answer for the launch's flags is `arm cli flags: not judged`. After it the launch is
#: refused in three lines, as an unknown flag is. Until the day an arm image or arm runtime that
#: cannot answer for its flags is recorded and not refused; after it, a place still silent must
#: answer (an arm runtime answers the `preflight` action for them), or the launch runs with the
#: bound off.
ARM_CLI_FLAGS_NOT_JUDGED_UNTIL = date(2026, 11, 26)


def flags_not_judged_refuses(today: date | None = None) -> bool:
    """Whether a place that did not answer for the launch's flags is refused: `today`
    (default: the day the launch runs, in UTC) is after `ARM_CLI_FLAGS_NOT_JUDGED_UNTIL`."""
    return (today or datetime.now(UTC).date()) > ARM_CLI_FLAGS_NOT_JUDGED_UNTIL


def _unanswered_refuses(not_judged_refuses: bool | None) -> bool:
    """The caller's choice, else the dated switch as it reads today."""
    return flags_not_judged_refuses() if not_judged_refuses is None else bool(not_judged_refuses)


def _context_bound_off_remedy() -> str:
    return (
        f"set the context bound off ({CONTEXT_BOUND_ENV}=off, or {CONTEXT_BOUND_OPTION_SOURCE} off)"
    )


def cli_flags_refusal(
    flags: Sequence[str],
    known: Sequence[str] | None,
    *,
    where: str,
    not_judged_refuses: bool | None = None,
) -> str | None:
    """Three lines when the CLI in `where` (the arm image, the arm runtime) does not know a flag the
    launch will pass, else `None` - every flag known, none asked, or a help that was not read
    (`known` is `None`: not judged, `cli_flags_line` says so).

    Under `not_judged_refuses` (default: `flags_not_judged_refuses()`, the day
    `ARM_CLI_FLAGS_NOT_JUDGED_UNTIL` has passed) a help that was not read is refused too, in three
    lines of its own."""
    if flags and known is None and _unanswered_refuses(not_judged_refuses):
        remedies = ["rebuild the arm image and redeploy the arm runtime so that it answers"]
        if CONTEXT_BOUND_FLAG in flags:
            remedies.append(_context_bound_off_remedy())
        return (
            f"arm cli flags: REFUSED - {where} did not answer for {', '.join(flags)}\n"
            "  the check could not be made: with a CLI that lacks the flag every agent arm would end "
            "at its first command, after the gate and the pipeline arm were paid for\n"
            f"  {', or '.join(remedies)}, then relaunch "
            "(switch: arm_container.ARM_CLI_FLAGS_NOT_JUDGED_UNTIL)"
        )
    missing = _flags_missing(flags, known)
    if not missing:
        return None
    named = ", ".join(missing)
    remedies = []
    if CONTEXT_BOUND_FLAG in missing:
        remedies.append(_context_bound_off_remedy())
    remedies.append(
        "rebuild the arm image with a CLI that knows the flag (and redeploy the arm runtime)"
    )
    return (
        f"arm cli flags: REFUSED - the CLI in {where} does not know {named}\n"
        "  every agent arm would end at its first command, before its first turn and after the gate "
        "and the pipeline arm were paid for\n"
        f"  {', or '.join(remedies)}, then relaunch"
    )


def cli_flags_line(
    flags: Sequence[str],
    known: Sequence[str] | None,
    *,
    where: str,
    not_judged_refuses: bool | None = None,
) -> str:
    """The one launch line of the flag check: ok with the flags, REFUSED with the missing ones,
    not judged when the help was not read (refused under `not_judged_refuses`); `""` when the
    launch passes no such flag."""
    if not flags:
        return ""
    if known is None:
        if _unanswered_refuses(not_judged_refuses):
            return f"arm cli flags: REFUSED - {where} did not answer for {', '.join(flags)}"
        return (
            f"arm cli flags: not judged - {where} did not answer for {', '.join(flags)}; "
            "recorded, not refused"
        )
    missing = _flags_missing(flags, known)
    if missing:
        return f"arm cli flags: REFUSED - {', '.join(missing)} unknown to the CLI in {where}"
    return f"arm cli flags: ok - {', '.join(flags)} known to the CLI in {where}"


def cli_flags_record(
    flags: Sequence[str],
    known: Sequence[str] | None,
    *,
    source: str,
    not_judged_refuses: bool | None = None,
) -> dict[str, Any]:
    """The flag check as `run-meta.json` keeps it (`arm_cli_flags`): `asked`, `known` (`None`
    when the help was not read), `verdict` (`ok`, `refused`, `not_judged`, `not_asked`) and `source`.
    The verdict is `cli_flags_line`'s (a help not read is `refused` after the stated day).
    """
    if not flags:
        verdict = "not_asked"
    elif known is None:
        verdict = "refused" if _unanswered_refuses(not_judged_refuses) else "not_judged"
    else:
        verdict = "refused" if _flags_missing(flags, known) else "ok"
    return {
        "asked": list(flags),
        "known": None if known is None else [flag for flag in flags if flag in known],
        "verdict": verdict,
        "source": source,
    }


def read_boundary_of(settings_json: str) -> str:
    """Which boundary a settings document encodes: `cli` when it carries the CLI's read block, `container`
    otherwise. Read off the document itself, so a record of the policy a trial ran under is the policy
    the CLI was handed and not a second reading of the environment. Never raises: an unreadable document
    is `container`, the shape with nothing added."""
    try:
        permissions = json.loads(settings_json).get("permissions") or {}
    except ValueError, AttributeError:
        return READ_BOUNDARY_CONTAINER
    if (
        isinstance(permissions, Mapping)
        and permissions.get("blockReadsOutsideWorkingDirectories") is True
    ):
        return READ_BOUNDARY_CLI
    return READ_BOUNDARY_CONTAINER


def bedrock_domains(region: str) -> tuple[str, ...]:
    """The two hosts a Bedrock-backed CLI needs to reach: the runtime and STS."""
    hosts = harness_config.value("arms.sandbox.allowed_domains")
    return tuple(str(host).replace("{region}", region) for host in hosts)


@dataclass(frozen=True)
class ArmMounts:
    """The five mount kinds a trial's container may have, and nothing else.

    `worktree` is mounted read-write at the workspace; `config_dir` (the trial's `CLAUDE_CONFIG_DIR`,
    `None` for the arm-X run container) read-write at `CONTAINER_CONFIG_DIR`; each cache pair
    `(host, container)` read-write; `estate` (the multirepo layout's bare mirrors,
    `None` for every mono trial) **read-only** at `CONTAINER_ESTATE`; each MCP config file read-only
    under `CONTAINER_ETC` by its name.
    """

    worktree: Path
    config_dir: Path | None
    caches: tuple[tuple[Path, str], ...] = ()
    mcp_configs: tuple[Path, ...] = ()
    estate: Path | None = None

    def pairs(self) -> list[tuple[Path, str, bool]]:
        """`(host, container, read_only)` in the fixed order the argv uses."""
        out: list[tuple[Path, str, bool]] = [(self.worktree, CONTAINER_WORKSPACE, False)]
        if self.config_dir is not None:
            out.append((self.config_dir, CONTAINER_CONFIG_DIR, False))
        out.extend((host, target, False) for host, target in self.caches)
        if self.estate is not None:
            out.append((self.estate, CONTAINER_ESTATE, True))
        out.extend((cfg, f"{CONTAINER_ETC}/{cfg.name}", True) for cfg in self.mcp_configs)
        return out

    def bind_args(self) -> list[str]:
        args: list[str] = []
        for host, target, read_only in self.pairs():
            args += ["-v", f"{host}:{target}" + (":ro" if read_only else "")]
        return args

    def host_paths(self) -> tuple[str, ...]:
        return tuple(str(host) for host, _, _ in self.pairs())


def run_launch(argv: Sequence[str], **kwargs: Any) -> subprocess.CompletedProcess[Any]:
    """`subprocess.run` for a container command, with the launch environment.

    The default runner of every place the harness starts a container. A `docker run` argv names its
    variables (`-e NAME`); this starts the runtime's client with the harness's own environment plus
    exactly their values (`process_environment`), from where the runtime copies them - no value is
    in the argument vector a process listing shows. A command that names no variable (`kill`,
    `exec`, `ps`) runs under the inherited environment; an explicit `env=` is the
    caller's. An argv that lost its values raises `LaunchEnvironmentMissing` before any process.
    """
    if kwargs.get("env") is None:
        kwargs["env"] = process_environment(argv, os.environ)
    # An argument vector, no shell: a container-runtime command the harness builds; the
    # variables it names get their values from the allow-listed launch environment.
    return processes.run(argv, **kwargs)


def container_path(toolchain: str) -> str:
    """The `PATH` a contained arm runs under for `toolchain`: `CONTAINER_PATH` for `maven` (the
    image's own, unchanged), `/opt/node24/bin` prepended for `node`. Any other word is a
    `ValueError` naming the known ones - the toolchain comes from the corpus, never from text."""
    try:
        return TOOLCHAIN_PATHS[toolchain]
    except KeyError:
        known = ", ".join(sorted(TOOLCHAIN_PATHS))
        raise ValueError(f"unknown toolchain {toolchain!r}; known: {known}") from None


def container_env(
    *,
    credentials: Mapping[str, str] | None,
    region: str,
    model_id: str,
    lorekeeper: Mapping[str, str] | None = None,
    java_home: str = CONTAINER_JAVA_HOME,
    path: str | None = None,
    toolchain: str = "maven",
) -> dict[str, str]:
    """The whole environment a contained arm receives - built, never inherited.

    Exactly: `HOME`, `PATH`, `LANG`, `JAVA_HOME`, `CLAUDE_CONFIG_DIR`, `CLAUDE_CODE_USE_BEDROCK`,
    `AWS_REGION`, `ANTHROPIC_DEFAULT_FABLE_MODEL`, the credential keys present in `credentials`
    (the two static ones required, the session token optional; `None` for a container that calls
    no AWS API itself - arm X's run container) and, for a grounded arm, the
    `LOREKEEPER_*` variables its MCP server needs. Any other key in either mapping is a `ValueError`:
    the allow-list is the point, and a caller passing `os.environ` here would defeat it.

    `PATH` is `path` when given, else `container_path(toolchain)` - `CONTAINER_PATH` for the
    default `maven`, for every caller that names no toolchain.
    """
    if path is None:
        path = container_path(toolchain)
    if credentials is not None:
        extra = set(credentials) - CREDENTIAL_KEYS
        if extra:
            raise ValueError(
                f"credentials may hold only {sorted(CREDENTIAL_KEYS)}; got {sorted(extra)}"
            )
        missing = REQUIRED_CREDENTIAL_KEYS - set(credentials)
        if missing:
            raise ValueError(f"credentials lack {sorted(missing)}")
    env: dict[str, str] = {
        "HOME": CONTAINER_HOME,
        "PATH": path,
        "LANG": CONTAINER_LANG,
        "JAVA_HOME": java_home,
        "CLAUDE_CONFIG_DIR": CONTAINER_CONFIG_DIR,
        "CLAUDE_CODE_USE_BEDROCK": "1",
        "AWS_REGION": region,
        "ANTHROPIC_DEFAULT_FABLE_MODEL": model_id,
    }
    if credentials is not None:
        env.update({k: credentials[k] for k in sorted(credentials)})
    if lorekeeper:
        foreign = [k for k in lorekeeper if not k.startswith(LOREKEEPER_PREFIX)]
        if foreign:
            raise ValueError(
                f"lorekeeper environment may hold only {LOREKEEPER_PREFIX}* keys; got {sorted(foreign)}"
            )
        env.update({k: lorekeeper[k] for k in sorted(lorekeeper)})
    return env


def sandboxed_settings_document(
    base_json: str,
    *,
    allowed_domains: Sequence[str],
    deny_read: Sequence[str] = DEFAULT_DENY_READ,
    allow_read: Sequence[str] = (),
    inner_sandbox: bool = True,
    read_boundary: str = READ_BOUNDARY_CLI,
) -> str:
    """The arm's inline `--settings`: the existing document plus Claude Code's own sandbox.

    Every key of `base_json` survives (`disableAllHooks`, `env`, `model`, `permissions.defaultMode`);
    added: `permissions.blockReadsOutsideWorkingDirectories`, the `Read(//)`/`Read(~/)` deny rules
    (union with any existing deny list), and a `sandbox` block that is on, fails closed when
    bubblewrap is missing, never retries outside the sandbox, denies reads of `deny_read`, allows
    the workspace and `allow_read` (the cache mounts), limits egress to `allowed_domains` and hides the secret and the session token from
    shell subprocesses. Defence in depth inside the container, not a substitute for it.

    `inner_sandbox=False` emits no `sandbox` block at all - the permission rules
    stay, because the CLI evaluates them without bubblewrap. Where bubblewrap cannot start inside
    the hardened container (Docker's builtin seccomp profile blocks unprivileged user namespaces),
    `failIfUnavailable: true` would refuse every trial; the harness passes what the canary measured.

    `read_boundary`: `cli` (this function's default) adds the read block and the two `Read` rules;
    `container` adds neither and
    leaves the base document's `permissions` as they are, because inside the per-trial container every
    readable path is the arm's own. The `sandbox` block is the same under both.
    """
    doc: dict[str, Any] = json.loads(base_json)
    if read_boundary == READ_BOUNDARY_CLI:
        permissions: dict[str, Any] = dict(doc.get("permissions") or {})
        deny = list(permissions.get("deny") or [])
        deny += [rule for rule in READ_DENY_RULES if rule not in deny]
        permissions["deny"] = deny
        permissions["blockReadsOutsideWorkingDirectories"] = True
        doc["permissions"] = permissions
    if not inner_sandbox:
        doc.pop("sandbox", None)
        return json.dumps(doc)
    doc["sandbox"] = {
        "enabled": True,
        "failIfUnavailable": bool(harness_config.value("arms.sandbox.fail_if_unavailable")),
        "allowUnsandboxedCommands": bool(
            harness_config.value("arms.sandbox.allow_unsandboxed_commands")
        ),
        "filesystem": {
            "denyRead": list(deny_read),
            "allowRead": [
                CONTAINER_WORKSPACE,
                *(p for p in allow_read if p != CONTAINER_WORKSPACE),
            ],
        },
        "network": {"allowedDomains": list(allowed_domains)},
        "credentials": {"envVars": [{"name": n, "mode": "deny"} for n in SHELL_DENIED_ENV]},
    }
    return json.dumps(doc)
