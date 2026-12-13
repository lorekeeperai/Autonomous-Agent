"""The store preflight probe: one throwaway start of the arm image running the
in-image Lorekeeper server the way a grounded trial's container will, minus `claude`, and asking it
one thing - answer `initialize`.

**Why a probe and not trust.** A server (`python3 -m lorekeeper.cli serve`) that dies at startup
with `botocore AccessDenied` on the store bucket leaves Claude Code recording `lorekeeper=failed`
and the trial running ungrounded. The store has its own frozen identity
(`arm_credentials.store_credentials`, carried as `LOREKEEPER_AWS_*` and expanded into the server's
`AWS_*` by the server document, `arm_mcp.SERVER_CREDENTIAL_EXPANSIONS`) - and this module measures
that it works **before** the first grounded trial is paid for: the same image, the same hardening
(`container_run_argv`), exactly the environment `container_env` builds for the grounded trial, the
same server command under the same `${LOREKEEPER_AWS_*}` expansions (`sh` expands `${VAR:-default}`
exactly as Claude Code does), one JSON-RPC `initialize` request on stdin, and a verdict from what
came back. A store refusal costs seconds and no Bedrock call.

**The shape.** No mount at all: a probe has no worktree, no config dir, no caches and no MCP file to
mount, so `PROBE_MOUNTS` is an `ArmMounts` that declares no pair - `bind_args()` is empty and
`host_paths()` names nothing - and the container's working directory is the image's own `/workspace`.
The environment is the caller's, passed through untouched: the probe measures what the trial will
carry, so it must not build its own.

**The verdict.** `ok` iff the process ended 0 **and** some stdout line is a JSON object holding
`"result"` (one `initialize` line then EOF yields exactly one such
line and exit 0, the server logging `Transport closed, shutting down`) **and** the advertised tools
cover `REQUIRED_TOOLS`. Anything else is `ok=False` with `reason` = what happened (`exited N`,
`no JSON-RPC result on stdout`, `timed out after N s`, `the server advertises N tools …`) and the
stderr tail (`STDERR_TAIL_CHARS`, 600) - **redacted first, cut second**, so a credential value
straddling the cut leaves no fragment. `redact` runs over every message the verdict carries; the
environment's credential values (`secret_values`) are what it replaces, with `[REDACTED]`.

**The tool list.** stdin carries three lines,
`PROBE_REQUESTS`: `initialize`, the `notifications/initialized` notification and `tools/list` - the
server answers the two requests with one result line each and exits 0 at EOF, store or no store.
`advertised_tools` reads `result.tools[].name`
into `StoreProbeVerdict.tools`; `missing_tools` is what `REQUIRED_TOOLS` (the product's
`LOREKEEPER_READ_TOOLS`, the scope every role is built with) lacks in it. A missing name is a
refusal before spend - the image carries a Lorekeeper that predates the tool - naming the count,
the names and the remedy: rebuild from the operator's checkout (`autonomous_agent/harness/arm_image/build.sh`, like
`autonomous_agent/images/build.sh`, derives it from `autonomous_agent.toml`'s `lorekeeper_python`;
`AA_LOREKEEPER_SRC` overrides).

**Runner seam.** `run_store_probe(runner, ...)` runs whatever `runner(argv)` returns - the canary's
`Runner` protocol - so every test but the one marked `live` drives it without a daemon;
`run_process` is the real one. A `subprocess.TimeoutExpired` raised by the runner is the timeout
verdict. Nothing here reads `os.environ`.

**The handshake.** The server (`lorekeeper/mcp_server/server.py::serve_stdio`) returns when its
read stream ends, so on a slow start an early EOF would leave `tools/list` unanswered. So
`run_process` spawns `docker run -i …` with pipes and `handshake` writes each request **after**
reading the previous answer, closing stdin only once the `tools/list` result is in hand (per-read
bound `HANDSHAKE_TIMEOUT_S`; a bound that trips kills the container by name and raises
`TimeoutExpired`). `run_store_probe` retries once, after `RETRY_DELAY_S`, when an attempt
ends without that result (EOF, exit or timeout - not a list that came back short, which is a wrong
image, not a race) and records it: `StoreProbeVerdict.attempts`, `retried`, `first_attempt`, the
`(2nd attempt: …)` note on the line, `run-meta.json` → `store_probe_attempts`. The image build's
smoke (`autonomous_agent/images/build.sh`) delegates to `main` (`python -m autonomous_agent.harness.arm_store_probe
--smoke-image <tag>`): the same handshake and retry over the bare server (no store, no `-e`,
`CONTAINER_LOREKEEPER_PYTHON`), printing build.sh's own lines.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import select
import shlex
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import IO, Any, Protocol, TextIO

from autonomous_agent import processes
from autonomous_agent.containers import CONTAINER_LOREKEEPER_PYTHON
from autonomous_agent.grounding.lorekeeper import LOREKEEPER_READ_TOOLS
from autonomous_agent.harness import harness_config
from autonomous_agent.harness.arm_canary import Runner
from autonomous_agent.harness.arm_container import (
    CONTAINER_WORKSPACE,
    CREDENTIAL_KEYS,
    ArmMounts,
    container_run_argv,
    kill_argv,
    process_environment,
)
from autonomous_agent.harness.arm_credentials import STORE_CREDENTIAL_KEYS, STORE_PROFILE_ENV
from autonomous_agent.harness.arm_mcp import LOREKEEPER_SERVER_COMMAND, SERVER_CREDENTIAL_EXPANSIONS

#: How long the server gets to start and answer: an S3 `ListBucket` plus the MCP handshake take a
#: few seconds; the bound is for a stalled network or a daemon pulling an absent image.
STORE_PROBE_TIMEOUT_S: int = harness_config.default("store_probe_timeout_s")
#: How long one answer may take once its request is written: the `initialize` answer
#: carries the S3 `ListBucket` on a cold start; `tools/list` is immediate. Per read, inside
#: `STORE_PROBE_TIMEOUT_S`.
HANDSHAKE_TIMEOUT_S: int = harness_config.default("store_handshake_timeout_s")
#: The pause before the one retry of an attempt that ended without a `tools/list` result.
RETRY_DELAY_S: int = harness_config.default("store_retry_delay_s")
#: `docker run`'s flag that keeps the container's stdin open for the handshake.
STDIN_FLAG = "-i"
#: How much of the server's stderr rides on a refusal - enough for a traceback's last frames.
STDERR_TAIL_CHARS = 600
#: What a credential value becomes in any message.
REDACTED = "[REDACTED]"
#: The container's `--name`; docker names allow `[A-Za-z0-9_.-]` (sanitised as the canary does).
STORE_PROBE_NAME_PREFIX = "aa-store-probe-"
#: The image build's smoke container: `build.sh` delegates its Lorekeeper check to `main`.
SMOKE_NAME_PREFIX = "aa-image-smoke-"
#: build.sh's own wording, printed by `main` so the build log reads as build.sh's.
SMOKE_OK_TEMPLATE = (
    "build.sh: smoke {tag}: the in-image Lorekeeper server advertises {count} tools, every required "
    "one present{note}"
)
SMOKE_FAILED_TEMPLATE = "build.sh: smoke {tag} failed: the in-image Lorekeeper server {what}"
SMOKE_MISSING_TEMPLATE = (
    "advertises {count} tools but not {missing}; it was built from {source} ({provenance}) - "
)
SMOKE_REMEDY = "point AA_LOREKEEPER_SRC, or autonomous_agent.toml's lorekeeper_python, at a checkout that has them"
_NAME_SAFE = re.compile(r"[^A-Za-z0-9_.-]")
#: The identity source named when no store profile is set.
HARNESS_SESSION = "the harness session"

#: The MCP protocol revision the request declares and who is asking.
PROTOCOL_VERSION = "2024-11-05"
CLIENT_INFO: Mapping[str, str] = {
    "name": "autonomous-agent/arm_store_probe",
    "version": "2026-09",
}
#: One JSON-RPC 2.0 `initialize` line - the whole of stdin. EOF follows, and the server exits.
INITIALIZE_REQUEST: str = json.dumps(
    {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": dict(CLIENT_INFO),
        },
    },
    separators=(",", ":"),
)
#: The `initialized` notification (no id) and the `tools/list` request that follow it.
INITIALIZED_NOTIFICATION: str = json.dumps(
    {"jsonrpc": "2.0", "method": "notifications/initialized"}, separators=(",", ":")
)
TOOLS_LIST_REQUEST: str = json.dumps(
    {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}, separators=(",", ":")
)
#: The whole of stdin, one line each, in this order. EOF follows, and the server exits.
PROBE_REQUESTS: tuple[str, ...] = (INITIALIZE_REQUEST, INITIALIZED_NOTIFICATION, TOOLS_LIST_REQUEST)
#: The tool names the in-image server must advertise: the scope every role is built with.
REQUIRED_TOOLS: frozenset[str] = LOREKEEPER_READ_TOOLS
#: The scripts that build the images the server runs in - named in the remedy.
ARM_IMAGE_BUILD = "autonomous_agent/harness/arm_image/build.sh"
ROLE_IMAGES_BUILD = "autonomous_agent/images/build.sh"
#: How a tools refusal's reason starts.
ADVERTISES = "the server advertises"
#: The credential keys whose values are redacted: the store's and the trial's.
SECRET_KEYS: frozenset[str] = STORE_CREDENTIAL_KEYS | CREDENTIAL_KEYS


@dataclass(frozen=True)
class ProbeMounts(ArmMounts):
    """`ArmMounts` with nothing in it.

    `ArmMounts` requires a worktree because every trial has one; the probe has none, and nothing else
    to mount either, so this variant declares no pair at all: `bind_args()` emits no `-v` and
    `host_paths()` names nothing. The `worktree` field is kept to satisfy the base's shape and holds
    the container's own `/workspace` - the directory the image provides and `container_run_argv`
    sets as the working directory - so no host path is ever spelled.
    """

    worktree: Path = Path(CONTAINER_WORKSPACE)
    config_dir: Path | None = None

    def pairs(self) -> list[tuple[Path, str, bool]]:
        return []


#: The probe's mount set: none.
PROBE_MOUNTS: ArmMounts = ProbeMounts()


@dataclass(frozen=True)
class StoreProbeVerdict:
    """Whether the in-image server answered. `reason` is empty when ok, else what happened with the
    redacted stderr tail; `identity` is the identity source the caller named (the profile, or the
    harness session) - reported, never decided here."""

    ok: bool
    reason: str = ""
    identity: str = ""
    #: The tool names the server advertised (`tools/list`, sorted); empty when it never answered.
    tools: tuple[str, ...] = ()
    #: The required names it did not advertise - set only when that is what refused it.
    missing: tuple[str, ...] = ()
    #: How many processes were started (1 or 2), whether the second was a retry, and the
    #: first attempt's redacted reason when it was - so a run that needed the retry says so.
    attempts: int = 1
    retried: bool = False
    first_attempt: str = ""

    def _note(self) -> str:
        return f" (2nd attempt: the first {self.first_attempt})" if self.retried and self.ok else ""

    def _first(self) -> str:
        return f"; first attempt: {self.first_attempt}" if self.retried and not self.ok else ""

    def _as(self, bucket: str) -> str:
        parts: list[str] = []
        if self.identity:
            parts.append(f"as {self.identity}")
        if bucket:
            parts.append(f"against bucket {bucket}")
        return (" " + " ".join(parts)) if parts else ""

    def line(self, *, bucket: str = "") -> str:
        """The one stderr line the smoke test prints, ok or not."""
        if self.ok:
            return (
                "store probe: ok - the in-image Lorekeeper server answered initialize; "
                f"{len(self.tools)} tools" + self._as(bucket) + self._note()
            )
        if self.missing:
            return (
                "store probe: REFUSED - the in-image Lorekeeper server lacks required tools"
                + self._as(bucket)
                + f": {self.reason}"
                + self._first()
            )
        return (
            "store probe: REFUSED - the in-image Lorekeeper server did not answer initialize"
            + self._as(bucket)
            + f": {self.reason}"
            + self._first()
        )

    def refusal(self, *, bucket: str = "") -> str:
        """What to print and stop with, or `""` when ok."""
        if self.ok:
            return ""
        if self.missing:
            return (
                f"the store probe started the arm image and ran "
                f"`{shlex.join(LOREKEEPER_SERVER_COMMAND)}`{self._as(bucket)}; the server answered "
                f"initialize, but {self.reason}{self._first()}. Every grounded trial would spawn "
                "the same server and every role is scoped to those tools, so no trial starts."
            )
        return (
            f"the store probe started the arm image and ran "
            f"`{shlex.join(LOREKEEPER_SERVER_COMMAND)}`{self._as(bucket)}, and the server did not "
            f"answer initialize - {self.reason}{self._first()}. "
            "Every grounded trial would spawn the same server, so no trial starts."
        )


def missing_tools(
    verdict: StoreProbeVerdict, required: frozenset[str] = REQUIRED_TOOLS
) -> list[str]:
    """The required names `verdict.tools` lacks, sorted - every one when nothing was advertised."""
    return sorted(required - set(verdict.tools))


def tools_remedy(missing: Sequence[str], advertised: int, *, listed: bool) -> str:
    """The reason a tools refusal carries: the count, the names, why, and how to repair it."""
    where = "" if listed else " (no tools/list result on stdout)"
    return (
        f"{ADVERTISES} {advertised} tools{where}, missing: {', '.join(missing)} - the image carries "
        f"a Lorekeeper that predates them; rebuild it from the operator's checkout: "
        f"{ARM_IMAGE_BUILD} (like {ROLE_IMAGES_BUILD}) derives the source from autonomous_agent.toml's "
        f"lorekeeper_python, or set AA_LOREKEEPER_SRC=<checkout>"
    )


def redact(text: str, secrets: Iterable[str]) -> str:
    """`text` with every non-empty value in `secrets` replaced by `REDACTED`, longest first, so a
    value that contains another leaves no fragment of either."""
    for secret in sorted({s for s in secrets if s}, key=len, reverse=True):
        text = text.replace(secret, REDACTED)
    return text


def secret_values(env: Mapping[str, str]) -> tuple[str, ...]:
    """The credential values in a container environment - the store's `LOREKEEPER_AWS_*` and the
    trial's `AWS_*` - in a fixed order; empty values are not secrets."""
    return tuple(env[k] for k in sorted(SECRET_KEYS) if env.get(k))


def identity_source(env: Mapping[str, str]) -> str:
    """How the smoke test names where the store identity came from: the profile
    `LOREKEEPER_AWS_PROFILE` names, or `the harness session` - read from the **host** environment,
    the way `store_credentials` reads it; empty counts as unset."""
    profile = env.get(STORE_PROFILE_ENV) or ""
    return f"profile {profile!r} ({STORE_PROFILE_ENV})" if profile else HARNESS_SESSION


def store_probe_command() -> str:
    """The `sh -c` script: the server run under the server document's own `AWS_*` expansions
    (`SERVER_CREDENTIAL_EXPANSIONS`, valid `sh` syntax as written), so the process authenticates as
    the store identity exactly as it will under Claude Code; `exec` so the server **is** the
    container's process and the handshake's stdin and EOF reach it directly. Nothing
    is piped into it: the requests arrive on the container's stdin from `handshake`, one after the
    previous answer. The exit status is the server's."""
    assignments = " ".join(
        f'{key}="{value}"' for key, value in SERVER_CREDENTIAL_EXPANSIONS.items()
    )
    return f"{assignments} exec {shlex.join(LOREKEEPER_SERVER_COMMAND)}"


def _interactive(argv: list[str], command: Sequence[str]) -> list[str]:
    """`argv` with `STDIN_FLAG` right before the image: the container's stdin stays open.
    Placed last among the options so every reader of `container_run_argv`'s prefix (`docker run
    --rm …`) sees that prefix unchanged; `docker run` takes its options in any order."""
    image_at = len(argv) - len(command) - 1
    return argv[:image_at] + [STDIN_FLAG] + argv[image_at:]


def store_probe_argv(*, runtime: str, image: str, env: Mapping[str, str], run_id: str) -> list[str]:
    """`docker run -i` for the probe: `container_run_argv`'s hardening, no mount, `-e` exactly `env`
    (named; the values travel beside the argv, `run_process` hands them to the client)
    (the caller builds it with `container_env` for the grounded trial), named
    `aa-store-probe-<run id>` and labelled `aa.run_id=<run id>`, running `store_probe_command`,
    stdin kept open for the handshake."""
    command = ["sh", "-c", store_probe_command()]
    return _interactive(
        container_run_argv(
            runtime=runtime,
            image=image,
            name=STORE_PROBE_NAME_PREFIX + _NAME_SAFE.sub("-", run_id),
            run_id=run_id,
            mounts=PROBE_MOUNTS,
            env=env,
            command=command,
        ),
        command,
    )


def smoke_argv(
    *, runtime: str, image: str, server_python: str = CONTAINER_LOREKEEPER_PYTHON
) -> list[str]:
    """`docker run -i` for the image build's smoke: the same hardening and no mount,
    **no** `-e` and no `sh -c` - the bare `<server_python> -m lorekeeper.cli serve` the role images
    carry (`CONTAINER_LOREKEEPER_PYTHON`), store or no store, named `aa-image-smoke-<tag>`."""
    safe = _NAME_SAFE.sub("-", image)
    command = [server_python, *LOREKEEPER_SERVER_COMMAND[1:]]
    return _interactive(
        container_run_argv(
            runtime=runtime,
            image=image,
            name=SMOKE_NAME_PREFIX + safe,
            run_id=f"build-smoke-{safe}",
            mounts=PROBE_MOUNTS,
            env={},
            command=command,
        ),
        command,
    )


def _text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _tail(text: str, secrets: Iterable[str]) -> str:
    """The last `STDERR_TAIL_CHARS` of `text` on one line - redacted **before** the cut."""
    clean = redact(text, secrets).strip()[-STDERR_TAIL_CHARS:]
    return " | ".join(part for part in clean.splitlines() if part.strip())


def _results(stdout: str) -> list[dict[str, object]]:
    """Every stdout line that is a JSON object holding `"result"`, parsed, in order."""
    found: list[dict[str, object]] = []
    for raw in stdout.splitlines():
        line = raw.strip()
        if not line.startswith("{"):
            continue
        try:
            message = json.loads(line)
        except ValueError:
            continue
        if isinstance(message, dict) and "result" in message:
            found.append(message)
    return found


def _has_result(stdout: str) -> bool:
    return bool(_results(stdout))


def _tools_listed(stdout: str) -> bool:
    """Whether some result line carries a `tools` list at all (an empty one counts)."""
    for message in _results(stdout):
        result = message.get("result")
        if isinstance(result, dict) and isinstance(result.get("tools"), list):
            return True
    return False


def advertised_tools(stdout: str) -> tuple[str, ...]:
    """The tool names in the `tools/list` result - `result.tools[].name` of any result line whose
    `tools` is a list - sorted and deduplicated; other lines and shapes are ignored."""
    names: set[str] = set()
    for message in _results(stdout):
        result = message.get("result")
        tools = result.get("tools") if isinstance(result, dict) else None
        if not isinstance(tools, list):
            continue
        for entry in tools:
            if isinstance(entry, dict) and isinstance(entry.get("name"), str):
                names.add(entry["name"])
    return tuple(sorted(names))


def _reason(what: str, stdout: str, stderr: str, secrets: Iterable[str]) -> str:
    """`what`, then the stderr tail; failing that, the stdout tail; failing both, said so."""
    tail = _tail(stderr, secrets)
    if tail:
        return f"{what}: {tail}"
    out = _tail(stdout, secrets)
    if out:
        return f"{what}: stdout: {out}"
    return f"{what} (nothing on stderr)"


def parse_probe(
    stdout: str,
    stderr: str,
    returncode: int,
    secrets: Iterable[str],
    *,
    required: frozenset[str] = REQUIRED_TOOLS,
) -> StoreProbeVerdict:
    """The verdict in the process's output: ok iff it ended 0, some stdout line is a JSON object
    holding `"result"`, and the advertised tools (`advertised_tools`) cover `REQUIRED_TOOLS`.
    Otherwise `exited N` (with `without a JSON-RPC result` when there was none either), `no
    JSON-RPC result on stdout` - each plus the redacted tail - or the tools refusal
    (`tools_remedy`: the count, the missing names, the rebuild). The tools it did advertise ride on
    every verdict. `identity` is left for the caller (`run_store_probe` fills it)."""
    secrets = tuple(secrets)
    answered = _has_result(stdout)
    tools = advertised_tools(stdout)
    if returncode == 0 and answered:
        missing = sorted(required - set(tools))
        if not missing:
            return StoreProbeVerdict(ok=True, tools=tools)
        reason = tools_remedy(missing, len(tools), listed=_tools_listed(stdout))
        return StoreProbeVerdict(ok=False, reason=reason, tools=tools, missing=tuple(missing))
    if returncode != 0:
        what = f"exited {returncode}" + ("" if answered else " without a JSON-RPC result")
    else:
        what = "no JSON-RPC result on stdout"
    return StoreProbeVerdict(ok=False, reason=_reason(what, stdout, stderr, secrets), tools=tools)


def _kill_named(argv: Sequence[str]) -> None:
    """Best effort after a host-side timeout: the client was killed, the container was not (it runs
    until the server exits), so end it by the name the argv gave it. Never raises."""
    if "--name" not in argv:
        return
    name = argv[list(argv).index("--name") + 1]
    try:
        processes.run(
            kill_argv(argv[0], name),
            capture_output=True,
            text=True,
            encoding="utf-8",
            stdin=subprocess.DEVNULL,
            timeout=30,
            check=False,
        )
    except OSError, subprocess.SubprocessError:
        pass


@dataclass(frozen=True)
class HandshakeResult:
    """What one request/response handshake saw. `stdout` is every JSON-RPC line read, in
    order, newline-terminated - what `parse_probe` reads; `timed_out` says a per-read bound
    tripped before the answer it was waiting for."""

    initialized: bool
    tools: tuple[str, ...]
    answered_tools_list: bool
    elapsed_s: float
    stdout: str
    timed_out: bool


class _Lines:
    """Lines off a pipe's file descriptor under a deadline: `select` then `os.read`, so a wait never
    outlives the bound and a partial line is kept for the next read. `None` at EOF or when the
    deadline passes before a full line arrived (`timed_out` tells which)."""

    def __init__(self, stream: IO[bytes]) -> None:
        self._fd = stream.fileno()
        self._buffer = b""
        self.eof = False
        self.timed_out = False

    def readline(self, deadline: float) -> str | None:
        while True:
            newline = self._buffer.find(b"\n")
            if newline >= 0:
                line, self._buffer = self._buffer[: newline + 1], self._buffer[newline + 1 :]
                return line.decode("utf-8", errors="replace")
            if self.eof:
                return None
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.timed_out = True
                return None
            ready, _, _ = select.select([self._fd], [], [], remaining)
            if not ready:
                self.timed_out = True
                return None
            chunk = os.read(self._fd, 65536)
            if not chunk:
                self.eof = True
            self._buffer += chunk


def _result_with_id(line: str, wanted: object) -> dict[str, object] | None:
    raw = line.strip()
    if not raw.startswith("{"):
        return None
    try:
        message = json.loads(raw)
    except ValueError:
        return None
    if isinstance(message, dict) and "result" in message and message.get("id") == wanted:
        return message
    return None


def _send(stdin: IO[bytes], line: str) -> bool:
    try:
        stdin.write(line.encode("utf-8") + b"\n")
        stdin.flush()
        return True
    except BrokenPipeError, OSError, ValueError:
        return False


def handshake(
    stdin: IO[bytes], stdout: IO[bytes], *, timeout_s: float = HANDSHAKE_TIMEOUT_S
) -> HandshakeResult:
    """The request/response driver: write `initialize`, read until its result (id 1),
    write the `initialized` notification and `tools/list`, read until that result (id 2); every
    JSON-RPC line read is kept. Each wait is bounded by `timeout_s` on its own; non-JSON lines are
    ignored; EOF before an answer ends the handshake with what was read. Never closes `stdin` -
    the caller does, once this has returned, which is the whole point."""
    started = time.monotonic()
    lines = _Lines(stdout)
    seen: list[str] = []
    initialized = False
    answered_tools = False
    tools: tuple[str, ...] = ()
    initialize_id = json.loads(INITIALIZE_REQUEST)["id"]
    tools_id = json.loads(TOOLS_LIST_REQUEST)["id"]
    if _send(stdin, INITIALIZE_REQUEST):
        deadline = time.monotonic() + timeout_s
        while (line := lines.readline(deadline)) is not None:
            if line.strip().startswith("{"):
                seen.append(line if line.endswith("\n") else line + "\n")
            if _result_with_id(line, initialize_id) is not None:
                initialized = True
                break
    if initialized and _send(stdin, INITIALIZED_NOTIFICATION) and _send(stdin, TOOLS_LIST_REQUEST):
        deadline = time.monotonic() + timeout_s
        while (line := lines.readline(deadline)) is not None:
            if line.strip().startswith("{"):
                seen.append(line if line.endswith("\n") else line + "\n")
            message = _result_with_id(line, tools_id)
            if message is not None:
                result = message.get("result")
                if isinstance(result, dict) and isinstance(result.get("tools"), list):
                    answered_tools = True
                    tools = advertised_tools(line)
                break
    return HandshakeResult(
        initialized=initialized,
        tools=tools,
        answered_tools_list=answered_tools,
        elapsed_s=time.monotonic() - started,
        stdout="".join(seen),
        timed_out=lines.timed_out,
    )


class Spawn(Protocol):
    """`subprocess.Popen`'s shape, as the handshake runner needs it (binary pipes)."""

    def __call__(self, argv: Sequence[str], **kwargs: Any) -> subprocess.Popen[bytes]: ...


def _popen(argv: Sequence[str], **kwargs: Any) -> subprocess.Popen[bytes]:
    """The default `Spawn`: `subprocess.Popen` in binary mode."""
    return processes.popen(list(argv), **kwargs)


def _drain(stream: IO[bytes] | None, into: list[bytes]) -> threading.Thread:
    def pump() -> None:
        if stream is None:
            return
        try:
            into.extend(iter(lambda: stream.read(65536), b""))
        except OSError, ValueError:
            pass

    thread = threading.Thread(target=pump, daemon=True)
    thread.start()
    return thread


def _end(proc: subprocess.Popen[bytes], argv: Sequence[str], grace_s: float = 10) -> None:
    """Best effort after a bound tripped: the container by name, then the client process."""
    _kill_named(argv)
    try:
        proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired, OSError:
        pass


def run_process(
    argv: Sequence[str],
    *,
    timeout_s: float = STORE_PROBE_TIMEOUT_S,
    spawn: Spawn = _popen,
    handshake_timeout_s: float = HANDSHAKE_TIMEOUT_S,
) -> subprocess.CompletedProcess[str]:
    """The real runner: `spawn(argv)` with stdin/stdout/stderr pipes - `docker run -i …`
    in production, the fake server in tests - `handshake` over them, stderr drained on a thread,
    stdin closed **after** the `tools/list` answer, exit awaited within what is left of `timeout_s`.
    Returns a `CompletedProcess` whose stdout is the JSON-RPC lines the handshake read (plus anything
    the server wrote before exiting) and whose stderr is the server's log, which is what
    `parse_probe` reads. A bound that trips - the per-read `handshake_timeout_s`, or `timeout_s` on the
    exit - kills the container by name and the client, and **raises** `subprocess.TimeoutExpired`
    carrying what was read; `run_store_probe` turns that into the timeout verdict."""
    started = time.monotonic()
    # The values of the variables the argv names reach the runtime through its client's
    # environment, never through the argv; an argv that names none (the image build's smoke)
    # is spawned with the inherited environment.
    launch = process_environment(argv, os.environ)
    extra: dict[str, Any] = {} if launch is None else {"env": launch}
    proc = spawn(
        list(argv), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **extra
    )
    assert proc.stdin is not None and proc.stdout is not None
    err_chunks: list[bytes] = []
    err_thread = _drain(proc.stderr, err_chunks)
    per_read = min(handshake_timeout_s, timeout_s)
    result = handshake(proc.stdin, proc.stdout, timeout_s=per_read)
    try:
        proc.stdin.close()
    except BrokenPipeError, OSError:
        pass

    def stderr_text() -> str:
        err_thread.join(timeout=5)
        return b"".join(err_chunks).decode("utf-8", errors="replace")

    if result.timed_out:
        _end(proc, argv)
        raise processes.timed_out(list(argv), per_read, output=result.stdout, stderr=stderr_text())
    remaining = max(0.0, timeout_s - (time.monotonic() - started))
    rest = _Lines(proc.stdout)
    deadline = time.monotonic() + remaining
    tail = list(iter(lambda: rest.readline(deadline), None))
    try:
        returncode = proc.wait(timeout=max(1.0, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        _end(proc, argv)
        raise processes.timed_out(
            list(argv), timeout_s, output=result.stdout + "".join(tail), stderr=stderr_text()
        ) from None
    return processes.completed(
        list(argv), returncode, stdout=result.stdout + "".join(tail), stderr=stderr_text()
    )


def _attempt(
    runner: Runner,
    argv: Sequence[str],
    *,
    secrets: Sequence[str],
    timeout_s: float,
    required: frozenset[str],
) -> tuple[StoreProbeVerdict, bool]:
    """One process through `runner`: the verdict, and whether a `tools/list` result came back at
    all (a list that came back short is a wrong image, not a race, and is not retried)."""
    try:
        proc = runner(argv)
    except subprocess.TimeoutExpired as exc:
        what = (
            f"timed out after {exc.timeout:g} s"
            if exc.timeout
            else f"timed out after {timeout_s:g} s"
        )
        stderr = _text(exc.stderr)
        tail = _tail(stderr, secrets)
        reason = f"{what}: {tail}" if tail else what
        return StoreProbeVerdict(ok=False, reason=reason), _tools_listed(_text(exc.output))
    stdout = proc.stdout or ""
    verdict = parse_probe(stdout, proc.stderr or "", proc.returncode, secrets, required=required)
    return verdict, _tools_listed(stdout)


def run_store_probe(
    runner: Runner,
    *,
    runtime: str,
    image: str,
    env: Mapping[str, str],
    run_id: str,
    timeout_s: float = STORE_PROBE_TIMEOUT_S,
    identity: str = "",
    argv: Sequence[str] | None = None,
    required: frozenset[str] = REQUIRED_TOOLS,
    retry_delay_s: float = RETRY_DELAY_S,
    sleep: Callable[[float], object] = time.sleep,
) -> StoreProbeVerdict:
    """One hardened container (`store_probe_argv`, or `argv` when the caller built it - the image
    build's smoke) through `runner`; the verdict is `parse_probe` of what came back, the secrets
    being `env`'s credential values, and `identity` the identity source the caller was told
    (`identity_source(host_env)`) - named, never decided. A `subprocess.TimeoutExpired` from the
    runner is `timed out after <s> s` with the redacted stderr it carried.

    **One retry.** An attempt that ends without a `tools/list` result - the server
    exited or hit EOF before answering it, or the handshake timed out - is run once more, in a
    fresh process, after `retry_delay_s` (`sleep` is injectable so a test never waits). The verdict
    records `attempts`, `retried` and the first attempt's reason; a list that came back short is
    refused at once (the image is wrong, not slow)."""
    argv = (
        list(argv)
        if argv is not None
        else store_probe_argv(runtime=runtime, image=image, env=env, run_id=run_id)
    )
    secrets = secret_values(env)
    verdict, listed = _attempt(
        runner, argv, secrets=secrets, timeout_s=timeout_s, required=required
    )
    if verdict.ok or listed:
        return replace(verdict, identity=identity)
    first = verdict.reason
    sleep(retry_delay_s)
    second, _ = _attempt(runner, argv, secrets=secrets, timeout_s=timeout_s, required=required)
    return replace(second, identity=identity, attempts=2, retried=True, first_attempt=first)


# --- the image build's smoke ---------------------------------------------------------------------


def main(
    argv: Sequence[str] | None = None,
    *,
    runner: Runner | None = None,
    stderr: TextIO | None = None,
    sleep: Callable[[float], object] = time.sleep,
) -> int:
    """`python -m autonomous_agent.harness.arm_store_probe --smoke-image <tag> [--require <name>…] [--source <path>]
    [--provenance <text>] [--runtime docker] [--server-python <path>]`: the image build's Lorekeeper
    smoke. The hardened bare server (`smoke_argv`) through the handshake with the one retry, then
    build.sh's own lines on stderr: `SMOKE_OK_TEMPLATE` (with the 2nd-attempt note when the retry
    carried it) and exit 0, or `SMOKE_FAILED_TEMPLATE` and exit 1 - a short list naming the missing
    tools, the source and the provenance (`SMOKE_MISSING_TEMPLATE` + `SMOKE_REMEDY`), any other
    failure its reason. `runner`, `stderr` and `sleep` are seams for the tests."""
    parser = argparse.ArgumentParser(prog="python -m autonomous_agent.harness.arm_store_probe")
    parser.add_argument("--smoke-image", required=True, metavar="TAG")
    parser.add_argument("--require", nargs="*", default=None, metavar="TOOL")
    parser.add_argument("--source", default="<unknown source>")
    parser.add_argument("--provenance", default="<unknown provenance>")
    parser.add_argument("--runtime", default="docker")
    parser.add_argument("--server-python", default=CONTAINER_LOREKEEPER_PYTHON)
    args = parser.parse_args(list(argv) if argv is not None else None)
    out = stderr if stderr is not None else sys.stderr
    run = runner if runner is not None else run_process
    required = frozenset(args.require) if args.require else REQUIRED_TOOLS
    tag = args.smoke_image
    verdict = run_store_probe(
        run,
        runtime=args.runtime,
        image=tag,
        env={},
        run_id=f"build-smoke-{tag}",
        argv=smoke_argv(runtime=args.runtime, image=tag, server_python=args.server_python),
        required=required,
        sleep=sleep,
    )
    if verdict.ok:
        print(
            SMOKE_OK_TEMPLATE.format(tag=tag, count=len(verdict.tools), note=verdict._note()),
            file=out,
        )
        return 0
    if verdict.missing:
        what = (
            SMOKE_MISSING_TEMPLATE.format(
                count=len(verdict.tools),
                missing=" ".join(verdict.missing),
                source=args.source,
                provenance=args.provenance,
            )
            + SMOKE_REMEDY
        )
        if not _tools_listed_in(verdict):
            what = f"{verdict.reason}; " + what
    else:
        what = verdict.reason
    print(SMOKE_FAILED_TEMPLATE.format(tag=tag, what=what) + verdict._first(), file=out)
    return 1


def _tools_listed_in(verdict: StoreProbeVerdict) -> bool:
    """Whether the refusal's reason says a list came back (vs `no tools/list result on stdout`)."""
    return "(no tools/list result on stdout)" not in verdict.reason


if __name__ == "__main__":  # pragma: no cover - the build script's entry point
    raise SystemExit(main())
