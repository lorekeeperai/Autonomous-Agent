"""The Executer's sandbox: a container this pipeline creates, mounts and removes.

Omitting a sandbox runs model-generated build commands directly on the host with the agent
process's permissions, so the default here is to refuse rather than to fall back.

**The run workspace is mounted, and that is what makes the Executer mean anything.** A bind mount
can only be set when a container is **created**, and
`strands.sandbox.docker.DockerSandbox` is a thin `docker exec` wrapper with no creation capability
at all. So `sandbox_session` creates the container itself, with the workspace bound at
`SANDBOX_WORKING_DIR`, and removes it on the way out.

There are **two** host shapes, and which one you get is decided by configuration:

- `sandbox_container` (`AA_SANDBOX_CONTAINER`) — attach to a **running** container. It **wins**
  when both are set. The container's mounts are the operator's, so nothing here can promise the
  Executer is looking at this run's code.
- `sandbox_image` (`AA_SANDBOX_IMAGE`) — create a container from an image, per run, with this run's
  workspace mounted.

**Container contract — partly an operator responsibility.** Whichever shape is used, the
image or container must have:

- **no AWS credentials** and **no Atlassian credentials** on its environment or filesystem. The
  Executer runs model-authored build and test commands; anything reachable from inside the container
  is reachable by whatever those commands do. Nothing here injects credentials, and nothing should.
- **no host mounts beyond the run workspace.** The Executer runs model-authored commands, so the mount
  set is the blast radius of whatever those commands do. A broad mount widens it to the host. The
  created container has exactly **one** mount unless `sandbox_cache_mount` is configured, which is
  opt-in and absent by default for precisely this reason - or unless the
  run's toolchain is Node and `npm_cache_dir` is set, which mounts that host npm cache at
  `CONTAINER_NPM` in the operator mount's place (the operator's wins when both are set).
- a working directory it may write: `SANDBOX_WORKING_DIR` is created by the bind mount in the
  created shape, and must already exist and be writable in the attached one.

**What is deliberately *not* restricted: the network.** A build resolves dependencies, so a
`--network none` container would fail every realistic `mvn`/`pip`/`npm` invocation and the gate
would report a property of the sandbox rather than of the code. The blast radius is bounded by the
mount set and by the absence of credentials, not by the network.

**A third shape, for the Executer that already is inside a container.** Under
`contained_roles` the Executer runs inside `aa-executer` with the workspace mounted, so its shell has
no second container to `docker exec` into: `LocalSandbox` runs `sh -c` as a *local process* in
`SANDBOX_WORKING_DIR` and **vends** the same two tools `DockerSandbox` vends — `sandbox_shell` and
`sandbox_file_editor`, through the SDK's own tool factories. That last word is the whole reason the
class exists: an `Agent` holds exactly the tools its sandbox's `get_tools()` returns, and the SDK's
`NotASandboxLocalEnvironment` returns none. `agent_main._local_sandbox` builds this shape.
"""

from __future__ import annotations

import asyncio
import base64
import fcntl
import json
import math
import os
import posixpath
import re
import shlex
import shutil
import struct
import subprocess
import sys
import threading
import time
import weakref
import zlib
from collections.abc import AsyncGenerator, Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext, suppress
from pathlib import Path
from typing import Any
from uuid import uuid4

from strands.sandbox.base import Sandbox
from strands.sandbox.docker import DockerSandbox
from strands.sandbox.errors import SandboxTimeoutError
from strands.sandbox.posix_shell import PosixShellSandbox, build_shell_env_prefix
from strands.sandbox.stream_process import _kill_tree, _stream_process
from strands.sandbox.types import ExecutionResult, StreamChunk, StreamType
from strands.tools.decorator import tool
from strands.types.tools import AgentTool, ToolContext
from strands.vended_tools.file_editor.file_editor import DEFAULT_FILE_EDITOR_DESCRIPTION
from strands.vended_tools.shell.types import SANDBOX_SHELL_DESCRIPTION, ShellExecutionError

from autonomous_agent import estate_libraries, processes, project_config
from autonomous_agent.activity import (
    EXIT_CODE_KEY,
    MASKED_EXIT_KEY,
    PRINTED_EXITS_KEY,
    current_attempt_seq,
    log_audit_event,
)
from autonomous_agent.build_commands import (
    BUILD_WORDS,
    build_invocations,
    build_selection,
    is_build_command,
    lock_reason,
    masked_exit,
    needs_build_lock,
    printed_exits,
    unreadable_build,
    unrolled_loops,
    without_data_heredocs,
)
from autonomous_agent.config import (
    BUILD_LOCK_FILE,
    SANDBOX_CONTAINER_ENV,
    SANDBOX_IMAGE_ENV,
    Settings,
)
from autonomous_agent.containers import CONTAINER_NPM
from autonomous_agent.ledger import RunLedger
from autonomous_agent.maven_reactor import WHOLE_TREE, lock_keys
from autonomous_agent.package_scripts import scripts_reader
from autonomous_agent.roles.editor import make_editor
from autonomous_agent.run_durations import stashed_clean, stashed_durations
from autonomous_agent.toolchain import MAVEN, NODE, Toolchain

# The container path everything the Executer touches must stay under: the bind-mount target, and
# `DockerSandbox`'s working directory, and therefore the root its Guardrail jails the sandbox tools
# to. One constant for all three, because a mount at a path the jail does not match would be a
# workspace the Executer can see and not write.
SANDBOX_WORKING_DIR: str = project_config.default("sandbox.working_dir")

#: What the created container runs so that it stays up. `DockerSandbox` works by `docker exec`, so
#: it needs a container that is still running — unlike `autonomous_agent/harness/maven.py`, which runs one
#: `mvn` and lets the container exit. PID 1 here ignores SIGTERM, which is why teardown uses
#: `rm --force` (an immediate SIGKILL) rather than `stop` and its 10-second grace period.
#:
#: Known image dependency: an image whose `sleep` rejects a non-numeric argument leaves a container
#: that exits at once. That is detected rather than discovered later — see `_assert_running` — and
#: `tail -f /dev/null` is the usual substitute if an image ever needs one.
KEEP_ALIVE_COMMAND: tuple[str, ...] = ("sleep", "infinity")

#: Prefix for the container name, so a container this pipeline created is identifiable on a host
#: that has others, and `docker ps` says which run owns it.
CONTAINER_NAME_PREFIX: str = project_config.default("containers.name_prefix")

#: Absolute path to a container runtime, overriding the probe below.
RUNTIME_ENV = "AA_SANDBOX_RUNTIME"

#: Probed in order, and **`docker` first, unlike `autonomous_agent/harness/maven.py`'s order**. That difference is
#: deliberate and load-bearing: `DockerSandbox.execute_streaming` spawns the literal command
#: `docker` for every `exec`, so a container created with `finch` is only reachable if a
#: docker-compatible shim also exists. Preferring `docker` makes the create and the exec agree
#: whenever it works at all; the others are kept because they do install such a shim, and because
#: refusing them outright would exclude the runtime this project's own harness runs on.
RUNTIME_CANDIDATES: tuple[str, ...] = tuple(project_config.default("sandbox.runtime_candidates"))


def preferred_runtime() -> str:
    """The container CLI the operator prefers: `AA_SANDBOX_RUNTIME`, else `[sandbox] runtime`, else none."""
    return os.environ.get(RUNTIME_ENV) or str(project_config.default("sandbox.runtime"))


#: Seconds for one runtime command. Generous because `run` may pull the image on first use, which
#: is minutes on a cold host; the graph's own budget (`AA_EXECUTION_TIMEOUT`, 3,600 s) is the
#: outer bound and this stays well inside it.
COMMAND_TIMEOUT_S: int = project_config.default("sandbox.command_timeout_s")

#: A runner takes argv and returns the finished process. Injected so the tests assert on the argv
#: that *would* be executed and no test needs a docker daemon — the same seam
#: `autonomous_agent/harness/maven.py` lacks and pays for by being unrunnable without one.
CommandRunner = Callable[[Sequence[str]], "subprocess.CompletedProcess[str]"]

_NAME_UNSAFE = re.compile(r"[^A-Za-z0-9_.-]")


#: Base64 characters per write command - far under Linux's `MAX_ARG_STRLEN`
#: (131,072 bytes), the cap on the one argument every product shell runs a command as (`docker exec
#: … sh -c <command>`, `sh -c <command>`).
WRITE_CHUNK_CHARS: int = project_config.default("sandbox.write_chunk_chars")


class ChunkedWrite:
    """`write_file` that stays under the kernel's argument limit.

    The SDK's `PosixShellSandbox.write_file` sends the whole file as one base64 heredoc command, and a
    product shell runs a command as one argument, so a file whose base64 exceeds 131,072 bytes (about
    96 KB) fails `Argument list too long`. Up to
    `WRITE_CHUNK_CHARS` the SDK's command is kept; above it the base64 is appended in commands of at
    most that many characters to `<path>.aa-b64.<uuid4 hex>`, then decoded into place and the temporary
    removed.

    Each call has its own temporary, so two writes of one path in one turn (parallel tool use) never
    share one; the writes of one path run one at a time (`_write_lock`, last writer wins), and the
    temporary is removed on any failure - a non-zero step, an exception or a cancellation.
    """

    async def write_file(self, path: str, content: bytes, **kwargs: Any) -> None:
        # A directory is not a write target. Unchecked, the chunked branch ends in
        # `base64: read error: Is a directory` and the SDK's single command in an equally oblique shell
        # error; one `[ -d ]` through the sandbox's own `execute` answers it wherever the sandbox runs.
        probe = await self.execute(_directory_test(path))  # type: ignore[attr-defined]
        if probe.exit_code == 0:
            raise IsADirectoryError(f"{path} is a directory; give the file's path")
        encoded = base64.b64encode(content).decode("ascii")
        if len(encoded) <= WRITE_CHUNK_CHARS:
            await super().write_file(path, content, **kwargs)  # type: ignore[misc]
            return
        quoted = shlex.quote(path)
        temporary = shlex.quote(f"{path}.aa-b64.{uuid4().hex}")
        steps = [
            f'mkdir -p "$(dirname {quoted})" && : > {temporary}',
            *(
                f"printf '%s' {encoded[i : i + WRITE_CHUNK_CHARS]} >> {temporary}"
                for i in range(0, len(encoded), WRITE_CHUNK_CHARS)
            ),
            f"base64 -d {temporary} > {quoted} && rm -f {temporary}",
        ]
        async with _write_lock(path):
            try:
                for step in steps:
                    result = await self.execute(step)  # type: ignore[attr-defined]
                    if result.exit_code != 0:
                        raise OSError(result.stderr or f"Failed to write file: {path}")
            except BaseException:
                with suppress(Exception):
                    await self.execute(_removal(temporary))  # type: ignore[attr-defined]
                raise


#: One `asyncio.Lock` per (event loop, target path). An `asyncio.Lock` belongs to
#: the loop it first waits on, so the table is per loop (weakly keyed - a finished loop drops its own).
_WRITE_LOCKS: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[str, asyncio.Lock]] = (
    weakref.WeakKeyDictionary()
)


def _write_lock(path: str) -> asyncio.Lock:
    """The lock that serialises `ChunkedWrite.write_file` calls of `path` on the running loop."""
    locks = _WRITE_LOCKS.setdefault(asyncio.get_running_loop(), {})
    return locks.setdefault(os.path.normpath(path), asyncio.Lock())


#: Seconds the in-container `timeout` waits past the host-side deadline: the SDK's
#: deadline on the `docker exec` client fires first and raises its `SandboxTimeoutError`; the container's
#: own bound then reaps what the killed client leaves running inside (`docker exec` does not forward it).
CONTAINER_TIMEOUT_GRACE_S: int = project_config.default("sandbox.timeout_grace_s")


def container_bounded_command(command: str, timeout: float | None) -> str:
    """`command` bounded inside the container: `timeout -k 5 <N> sh -c <quoted>`
    with `N` the whole seconds of `timeout` plus `CONTAINER_TIMEOUT_GRACE_S` - the house pattern of
    `containers.exec_argv`; `None` (no timeout) leaves the command as given. Nesting under a model's own
    `timeout -s KILL …` is fine: the inner bound is the tighter one."""
    if timeout is None:
        return command
    seconds = max(1, math.ceil(timeout)) + CONTAINER_TIMEOUT_GRACE_S
    return f"timeout -k 5 {seconds} sh -c {shlex.quote(command)}"


def _directory_test(path: str) -> str:
    """The shell test that succeeds when `path` is a directory; the path is quoted."""
    return f"[ -d {shlex.quote(path)} ]"


def _removal(quoted: str) -> str:
    """The shell command that removes the file whose quoted path is `quoted`."""
    return f"rm -f {quoted}"


async def _stream_bounded(
    program: str, args: list[str], *, timeout: float, enoent_message: str
) -> AsyncGenerator[StreamChunk | ExecutionResult]:
    """The SDK's `_stream_process` with a deadline that holds whatever the shell's state.
    The SDK kills the process group at the deadline only `if proc.returncode is None`: once
    `sh` has exited, a backgrounded child still holding stdout (`(server &) ; probe`) keeps the reader
    waiting for an EOF. Here the deadline SIGKILLs the group (the
    session `sh` led; the kernel keeps its id while any member lives) and raises `SandboxTimeoutError`
    whenever the stream has not ended. A `timeout -k 5 N sh -c` wrapper cannot do this: GNU `timeout`
    returns as soon as `sh` does. Otherwise the same engine - chunks as they arrive, one final result,
    `128 + signal` exit codes, the group killed when the consumer stops early."""
    try:
        proc = await processes.spawn(
            [program, *args],
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
    except FileNotFoundError:
        yield ExecutionResult(exit_code=127, stdout="", stderr=enoent_message)
        return

    queue: asyncio.Queue[StreamChunk | None] = asyncio.Queue()
    out_buf: list[str] = []
    err_buf: list[str] = []
    timed_out = False
    finished = False

    async def pump(stream: asyncio.StreamReader, stream_type: StreamType, buf: list[str]) -> None:
        while data := await stream.read(65536):
            text = data.decode(errors="replace")
            buf.append(text)
            await queue.put(StreamChunk(data=text, stream_type=stream_type))

    assert proc.stdout is not None and proc.stderr is not None
    pumps = asyncio.gather(
        pump(proc.stdout, "stdout", out_buf), pump(proc.stderr, "stderr", err_buf)
    )

    async def reader() -> None:
        await pumps
        await proc.wait()
        await queue.put(None)

    async def enforce_timeout() -> None:
        nonlocal timed_out
        await asyncio.sleep(timeout)
        timed_out = True
        _kill_tree(proc)  # the group, even when `sh` itself is already gone
        await queue.put(None)

    tasks = [asyncio.ensure_future(reader()), asyncio.ensure_future(enforce_timeout())]
    try:
        while (item := await queue.get()) is not None:
            yield item
        if timed_out:
            raise SandboxTimeoutError(timeout)
        finished = True
        returncode = proc.returncode if proc.returncode is not None else 1
        exit_code = 128 - returncode if returncode < 0 else returncode
        yield ExecutionResult(exit_code=exit_code, stdout="".join(out_buf), stderr="".join(err_buf))
    finally:
        if not finished:
            _kill_tree(proc)
        pumps.cancel()
        for task in tasks:
            task.cancel()
        await asyncio.gather(pumps, *tasks, return_exceptions=True)


#: The SDK shell tool's default `timeout` (`strands.vended_tools.shell`), kept for `make_exit_shell`.
SHELL_DEFAULT_TIMEOUT_S: int = project_config.default("sandbox.shell_default_timeout_s")

#: What every vended shell's description says of the exit status.
SHELL_EXIT_SENTENCE = (
    "A non-zero exit status is the first line of `error`, as `[exit N]`; exit 0 adds nothing, so "
    "never print `$?` yourself."
)


def exit_status_line(exit_code: int) -> str:
    """The one form a result states its command's exit status in: `[exit N]` for a status
    that is not zero, nothing for zero - a passing call's content is the SDK's, byte for byte."""
    return f"[exit {exit_code}]" if exit_code else ""


#: What the shell tool's description says of the repeat-call bound, one sentence: the earlier
#: run may be another session's of the run.
REPEAT_BOUND_SENTENCE = (
    "A build or test run that takes far longer than the same selection took earlier in the "
    "session or in the run is ended as probably hung (the result says so)."
)

#: Where the earlier runs that bounded a call are from - the `hung` event's `earlier_from`:
#: the session's own, the run's record (`run_durations`), or both.
EARLIER_SESSION = "session"
EARLIER_RUN = "run"
EARLIER_BOTH = "both"


class ClampedTimeoutError(SandboxTimeoutError):
    """A build or test call that ran into the limit its `timeout` was clamped to.
    The SDK's text - `Execution timed out after N seconds` - then the clamp and the limit asked for,
    so the model reads why the timeout was shorter than the one it asked for."""

    def __init__(self, limit_s: float, asked_s: float) -> None:
        super().__init__(int(limit_s))
        self.limit_s = int(limit_s)
        self.asked_s = int(asked_s)
        message = (
            f"{self.args[0]}: the `timeout` was clamped from the {self.asked_s} s asked for - one "
            f"build or test call is limited to {self.limit_s} s. Asking for more changes nothing; "
            "run a narrower selection."
        )
        self.args = (message,)


class ProbablyHungError(SandboxTimeoutError):
    """A build or test call ended by the bound of its selection's earlier runs.
    The SDK's text - `Execution timed out after N seconds` - then why this limit and not the one asked
    for, and what to do."""

    def __init__(
        self,
        limit_s: float,
        asked_s: float,
        earlier_s: float,
        earlier_runs: int,
        *,
        where: str = "session",
    ) -> None:
        super().__init__(int(limit_s))
        self.limit_s = int(limit_s)
        self.asked_s = int(asked_s)
        self.earlier_s = round(earlier_s)
        self.earlier_runs = earlier_runs
        runs = "run" if earlier_runs == 1 else "runs"
        # `run` when a duration another session of the run measured is among them.
        message = (
            f"{self.args[0]}: ended as probably hung - the same selection took {self.earlier_s} s "
            f"at most in its {earlier_runs} earlier {runs} of this {where}, so this run was limited "
            f"to {self.limit_s} s, not the {self.asked_s} s asked for. Run a narrower selection, or "
            "one test class at a time, to find the one that hangs; a repeat of this selection gets "
            "twice this limit."
        )
        self.args = (message,)


def make_exit_shell(*, sandbox: Sandbox, name: str, description: str) -> AgentTool:
    """The SDK's `make_shell` with the command's exit code on the tool result.

    Same name, input schema, exceptions and content - `{"output": stdout, "error": stderr}` as JSON, so
    the model and the shell compaction (`context_bounds`) read the SDK's shape - plus
    `activity.EXIT_CODE_KEY` beside `content`, which `activity._is_error_result` judges `ok` on: the
    SDK's tool drops the exit code.

    A status that is not zero is also in the content - `exit_status_line`, the
    first line of `error`, where the compaction's head cap keeps it - and the description says so
    once (`SHELL_EXIT_SENTENCE`). A call ended by its clamped limit raises
    `ClampedTimeoutError`, which names the clamp and the limit asked for. A call ended by
    the bound of its selection's earlier runs arrives as the sandbox's own `ProbablyHungError` and
    passes through as it is.
    """
    if SHELL_EXIT_SENTENCE not in description:
        description = f"{description} {SHELL_EXIT_SENTENCE}"

    @tool(name=name, description=description, context="tool_context")
    async def shell_tool(
        command: str, tool_context: ToolContext, timeout: int = SHELL_DEFAULT_TIMEOUT_S
    ) -> dict[str, Any]:
        """Executes a shell command and returns its output.

        Args:
            command: The shell command to execute.
            tool_context: Injected by the framework. Not user-facing.
            timeout: Timeout in seconds (default: 120).
        """
        # What the sandbox will clamp this call's `timeout` to, read before the call so the
        # result can say so; the sandbox itself clamps and records the event.
        clamp = getattr(sandbox, "build_call_clamp", None)
        limit = clamp(command, timeout) if callable(clamp) else None
        try:
            result = await sandbox.execute(command, timeout=timeout)
        except ProbablyHungError:
            raise  # it already says what ended the call and why
        except SandboxTimeoutError as exc:
            if limit is not None:
                raise ClampedTimeoutError(limit, timeout) from exc
            raise
        except Exception as exc:
            raise ShellExecutionError(str(exc)) from exc
        payload = {"output": result.stdout, "error": result.stderr}
        status = exit_status_line(result.exit_code)
        if status:
            # First, so the compaction's cap on a long stderr (its head is kept) keeps it.
            payload["error"] = f"{status}{chr(10) if payload['error'] else ''}{payload['error']}"
        if limit is not None:
            # A line of `error`, not a third key: the shell compaction reads exactly these two.
            payload["error"] += (
                f"{chr(10) if payload['error'] else ''}[timeout clamped from {int(timeout)} s to "
                f"{int(limit)} s: one build or test call is limited to {int(limit)} s]"
            )
        answer: dict[str, Any] = {
            "status": "success",
            "content": [{"text": json.dumps(payload, ensure_ascii=False)}],
            EXIT_CODE_KEY: result.exit_code,
        }
        # The status the line itself printed (`…; echo exit=$?`), beside the
        # exit code - the model reads it in its own output, so the content gains nothing for it.
        masked = masked_exit(command, result.stdout)
        if masked is not None:
            answer[MASKED_EXIT_KEY] = masked
            # Every status the line printed, when there are several - the masked one is
            # the last, and this records an earlier failed step (`lint=1` before `test=0`).
            printed = printed_exits(command, result.stdout)
            if len(printed) > 1:
                answer[PRINTED_EXITS_KEY] = list(printed)
        if limit is not None:
            answer[TIMEOUT_CLAMPED_KEY] = timeout
        return answer

    return shell_tool


#: What a session's child processes do not inherit: under `opentelemetry-instrument` every child
#: `python3` would load the instrumentation's `sitecustomize` and log its warnings to stderr.
INSTRUMENTATION_ENV_PREFIXES: tuple[str, ...] = ("OTEL_",)
INSTRUMENTATION_ENV_KEYS: frozenset[str] = frozenset({"AGENT_OBSERVABILITY_ENABLED"})
#: A `PYTHONPATH` entry naming this is the instrumentation's own.
INSTRUMENTATION_PATH_MARK = "opentelemetry"
_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def instrumentation_free_prefix(environ: Mapping[str, str]) -> str:
    """The shell prefix that keeps the instrumentation of `environ` out of a command:
    `unset` of every `OTEL_*` variable and `AGENT_OBSERVABILITY_ENABLED`, and
    `PYTHONPATH` without its instrumentation entries (unset when nothing else is on it). `""` when
    `environ` holds none of them, so an uninstrumented process runs the command as given.
    """
    drop = sorted(
        key
        for key in environ
        if _ENV_NAME.match(key)
        and (key in INSTRUMENTATION_ENV_KEYS or key.startswith(INSTRUMENTATION_ENV_PREFIXES))
    )
    path = ""
    entries = [entry for entry in (environ.get("PYTHONPATH") or "").split(os.pathsep) if entry]
    kept = [entry for entry in entries if INSTRUMENTATION_PATH_MARK not in entry]
    if len(kept) != len(entries):
        if kept:
            path = f"export PYTHONPATH={shlex.quote(os.pathsep.join(kept))}; "
        else:
            drop = sorted([*drop, "PYTHONPATH"])
    unset = f"unset {' '.join(drop)}; " if drop else ""
    return unset + path


class LocalSandbox(ChunkedWrite, PosixShellSandbox):
    """The Executer's shell when the Executer itself runs inside a container:
    `sh -c <command>` as a local process in `working_dir`, streamed through the SDK's own
    process engine (`strands.sandbox.stream_process._stream_process` - the one `DockerSandbox` uses:
    a new session, the whole process group SIGKILLed past the timeout, `SandboxTimeoutError`).

    `get_tools()` vends `sandbox_file_editor` and `sandbox_shell` with `roles/editor.make_editor` (the SDK's `make_file_editor`)
    and `make_shell` - the same names, schemas and base descriptions as `DockerSandbox.get_tools()`,
    only the location sentence differs - so `factory.SANDBOX_TOOLS`, the Executer's allowlist, the
    Guardrail's `container_tools` exemption, the activity recorder and the benchmark's audit see the
    tools they already know. `cwd` and `env` are honoured as a shell prefix (`cd …`,
    `build_shell_env_prefix`); the file operations are `PosixShellSandbox`'s shell defaults. The
    per-call `timeout` (the shell tool passes the model's, 120 s by default) wins; `default_timeout_s`
    - the run's execution timeout, from `agent_main` - bounds a call that names none.
    """

    def __init__(
        self, working_dir: str = SANDBOX_WORKING_DIR, *, default_timeout_s: float | None = None
    ) -> None:
        self.working_dir = working_dir
        self.default_timeout_s = default_timeout_s
        #: Called with each command after its process ended and before its result is handed
        #: on, off the event loop; what it raises is dropped and the result is never changed.
        self.after_command: Callable[[str], None] | None = None

    async def execute_streaming(  # type: ignore[override]
        self,
        command: str,
        *,
        timeout: float | None = None,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> AsyncGenerator[StreamChunk | ExecutionResult]:
        async for chunk in self._stream(command, timeout=timeout, cwd=cwd, env=env):
            if isinstance(chunk, ExecutionResult) and self.after_command is not None:
                with suppress(Exception):
                    await asyncio.to_thread(self.after_command, command)
            yield chunk

    async def _stream(
        self,
        command: str,
        *,
        timeout: float | None,
        cwd: str | None,
        env: dict[str, str] | None,
    ) -> AsyncGenerator[StreamChunk | ExecutionResult]:
        effective_cwd = cwd if cwd is not None else self.working_dir
        prefix = build_shell_env_prefix(env) if env else ""
        # The session's instrumentation stays out of the command's processes.
        clean = instrumentation_free_prefix(os.environ)
        script = f"{clean}cd {shlex.quote(effective_cwd)} && {prefix}{command}"
        effective_timeout = timeout if timeout is not None else self.default_timeout_s
        enoent = "sh is not installed or not on PATH"
        if effective_timeout is None:
            async for chunk in _stream_process("sh", ["-c", script], enoent_message=enoent):
                yield chunk
            return
        # Bounded in-process: a backgrounded child holding stdout after `sh` exits
        # cannot keep the call alive past its timeout (`_stream_bounded`).
        async for chunk in _stream_bounded(
            "sh", ["-c", script], timeout=effective_timeout, enoent_message=enoent
        ):
            yield chunk

    def get_tools(self) -> list[AgentTool]:
        where = f"Files are under {self.working_dir} in this container."
        return [
            make_editor(
                sandbox=self,
                name="sandbox_file_editor",
                description=f"{DEFAULT_FILE_EDITOR_DESCRIPTION} {where}",
            ),
            make_exit_shell(
                sandbox=self,
                name="sandbox_shell",
                description=(
                    f"{SANDBOX_SHELL_DESCRIPTION} Runs locally in this container. "
                    f"Working directory: {self.working_dir}."
                ),
            ),
        ]


#: The trace events of the build lock: `node` and two phases - `waited`, a build that
#: waited for a sibling's build to finish (contended only), and `released`, every locked build when its
#: stream ends. Neither `tool` nor `model`, so `activity.recount_events` ignores them.
TRACE_NODE_BUILD_LOCK = "build_lock"
PHASE_WAITED = "waited"
PHASE_RELEASED = "released"
#: The trace event of a clamped build or test call: `shell_timeout`/`clamped` with
#: `role`, `seq`, `timeout_clamped_from` (what the model asked for), `timeout_s` (what the call got) and
#: the command's head. The tool result carries the same two keys.
TRACE_NODE_SHELL_TIMEOUT = "shell_timeout"
PHASE_CLAMPED = "clamped"
#: The trace event of a call ended by the bound of its selection's earlier runs:
#: `shell_timeout`/`hung` with `role`, `seq`, `timeout_s` (the bound the call ran into), `asked_s`
#: (the limit the model asked for), `earlier_s` and `earlier_runs` (the longest earlier completed run
#: of the selection and how many there were), `multiple`, `floor_s`, `ended` (how many calls of the
#: selection the bound has ended, this one included), the `selection` and the command's head.
PHASE_HUNG = "hung"
TIMEOUT_CLAMPED_KEY = "timeout_clamped_from"
#: How much of the locked command the events keep.
LOCKED_COMMAND_CHARS = 300
#: The byte range module keys are hashed into: byte 0 is never a key's, so the whole-tree range
#: `(0, 0)` - the whole file - overlaps every key and no key overlaps another by construction except by
#: hash collision, which merely serialises the two.
KEY_RANGE = 2**20
#: `struct flock` as Linux LP64 lays it out: `l_type`, `l_whence`, `l_start`, `l_len`, `l_pid` (+ padding).
_FLOCK_FORMAT = "@hhqqi0q"


def key_offset(key: str) -> int:
    """The one byte of the lock file a module key locks: `1 + crc32(key) % KEY_RANGE`."""
    return 1 + zlib.crc32(key.encode("utf-8")) % KEY_RANGE


def _ranges(keys: frozenset[str]) -> list[tuple[int, int]]:
    """The `(start, length)` ranges a key set takes, in ascending offset order (so two commands never
    deadlock): the whole file for the whole tree, one byte per module key, a shared byte once."""
    if WHOLE_TREE in keys:
        return [(0, 0)]
    return [(offset, 1) for offset in sorted({key_offset(key) for key in keys})]


def _lock_range(fd: int, start: int, length: int, *, blocking: bool) -> None:
    """One exclusive write lock over `length` bytes from `start` (`0, 0` = the whole file).

    An **open-file-description** lock (`F_OFD_SETLK[W]`, Linux >= 3.15) where the platform has it, the
    POSIX `fcntl.lockf` record lock elsewhere. Both are the byte-range locks EFS (NFSv4) and a bind mount
    implement, and across processes - the containers of a run, the AgentCore sessions - they behave alike.
    They differ inside one process, and that is why the OFD form is preferred: a POSIX record lock is
    owned by the *process*, so two handles in one process never conflict and closing either handle drops
    the other's locks - the pipeline process that holds several children's sandboxes
    on the host path, and the hermetic tests, both need two handles on one file to exclude each other,
    which only the per-description lock gives.
    """
    command = getattr(fcntl, "F_OFD_SETLKW" if blocking else "F_OFD_SETLK", None)
    if command is not None:
        fcntl.fcntl(
            fd, command, struct.pack(_FLOCK_FORMAT, fcntl.F_WRLCK, os.SEEK_SET, start, length, 0)
        )
        return
    fcntl.lockf(fd, fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB, length, start)


def _unlock_range(fd: int, start: int, length: int) -> None:
    command = getattr(fcntl, "F_OFD_SETLK", None)
    if command is not None:
        fcntl.fcntl(
            fd, command, struct.pack(_FLOCK_FORMAT, fcntl.F_UNLCK, os.SEEK_SET, start, length, 0)
        )
        return
    fcntl.lockf(fd, fcntl.LOCK_UN, length, start)


def _acquire(path: Path, keys: frozenset[str]) -> tuple[Any, list[tuple[int, int]], float]:
    """Open the lock file (created if absent, never truncated) and take the ranges `keys` name on it, in
    ascending offset order; returns the open handle, the ranges taken and the seconds waited summed over
    the ranges (0.0 when every one was free). Blocking - called off the event loop. On any failure the
    ranges already taken are released and the handle closed before the error propagates."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "a+", encoding="utf-8")  # noqa: SIM115 - held until `_release`
    taken: list[tuple[int, int]] = []
    waited = 0.0
    try:
        for start, length in _ranges(keys):
            try:
                _lock_range(handle.fileno(), start, length, blocking=False)
            except BlockingIOError, PermissionError:
                started = time.monotonic()
                _lock_range(handle.fileno(), start, length, blocking=True)
                waited += time.monotonic() - started
            taken.append((start, length))
    except BaseException:
        _release(handle, taken)
        raise
    return handle, taken, waited


#: The first slot byte of the lock file: past every key's byte (`1..KEY_RANGE`),
#: one byte per slot. The whole-tree range covers them, so a whole-tree build - which runs alone by its
#: keys - takes its slot on its own handle without a wait.
SLOT_BASE = KEY_RANGE + 1
#: How often a build waiting for a slot looks again, seconds: a byte-range lock can wait on one range,
#: not on "any of N", so the wait is a poll over the slots.
SLOT_POLL_S: float = project_config.default("sandbox.slot_poll_s")


def _acquire_slot(handle: Any, bound: int) -> tuple[tuple[int, int], float]:
    """Take the first free of the `bound` slot bytes on `handle`; returns the range taken and the seconds
    waited (0.0 when one was free at once). Blocking - called off the event loop."""
    started: float | None = None
    while True:
        for slot in range(bound):
            try:
                _lock_range(handle.fileno(), SLOT_BASE + slot, 1, blocking=False)
            except BlockingIOError, PermissionError:
                continue
            return (SLOT_BASE + slot, 1), (0.0 if started is None else time.monotonic() - started)
        if started is None:
            started = time.monotonic()
        time.sleep(SLOT_POLL_S)


def _acquire_bounded(
    path: Path, keys: frozenset[str], bound: int | None
) -> tuple[Any, list[tuple[int, int]], float, float]:
    """`_acquire`, then - under a bound - one slot: the keys first, so a build waiting on its
    repository holds no slot; a build waiting for a slot holds its keys, which only a build of the same
    repository would want. Returns the handle, every range taken (the slot last), the seconds waited on
    the keys and the seconds waited for the slot. On a failure everything taken is released."""
    handle, taken, waited = _acquire(path, keys)
    if bound is None:
        return handle, taken, waited, 0.0
    try:
        slot, slot_waited = _acquire_slot(handle, bound)
    except BaseException:
        _release(handle, taken)
        raise
    taken.append(slot)
    return handle, taken, waited, slot_waited


def _release(handle: Any, taken: Sequence[tuple[int, int]]) -> None:
    """Unlock the ranges `_acquire` took, then close the handle (which releases them anyway: an OFD lock
    lives with its open file description). Never raises past the close."""
    try:
        for start, length in taken:
            try:
                _unlock_range(handle.fileno(), start, length)
            except OSError:
                continue
    finally:
        handle.close()


def _lock_reason(command: str) -> str | None:
    """`build_commands.lock_reason`, never raising: an event must not be lost to its own detail."""
    try:
        return lock_reason(command)
    except Exception:  # noqa: BLE001
        return None


def key_label(keys: frozenset[str]) -> str:
    """How the events spell a key set: `*` for the whole tree, else the sorted keys joined by `,`."""
    return WHOLE_TREE if WHOLE_TREE in keys else ",".join(sorted(keys))


#: Where the peers' clones sit in arm X's workspace - the trial root, with the start repository as the
#: directory named after it beside this one (`nodes.test_preflight`
#: and `guardrails.hooks` read the same layout).
SCRATCH_DIR: str = project_config.default("guardrails.scratch_dir")
#: The first segment of a `build_scope_dir` result that lies outside the workspace - an absolute path's
#: empty root (`/tmp/x`), `..` (`../y`), `~` (`~/z`): the key is the directory as given, so the event
#: says where the build went.
_OUTSIDE_WORKSPACE = frozenset({"", "..", "~"})


def node_lock_keys(command: str, workspace: Path | str) -> frozenset[str] | None:
    """The Node counterpart of `maven_reactor.lock_keys`:
    `None` when the line builds nothing (`is_build_command` false - `grep npm package.json`), else one
    key per build of the line, the repository each
    runs in, read from `build_invocations(command, workspace)` - the reader the scope rule judges with:
    `scratch/<repo>` for a peer's clone (a directory inside it folds to the clone, so two commands on one
    repository serialise), the top-level directory for the start repository (`<start_repo>/src` ->
    `<start_repo>`; `.` at the workspace root), `WHOLE_TREE` for `scratch` itself - a command over every
    clone is the whole estate. No file is read: a Node repository has no reactor to close over, so two
    children on different repositories never wait on each other. `cd scratch/<a> && npm
    test; cd ../<b> && npm test` holds the keys of both `<a>` and `<b>`.

    A build inside a `for` loop over values written on the line holds the keys of its iterations
    (`build_commands.unrolled_loops`): `for d in scratch/<a> scratch/<b>; do (cd
    $d && npm test); done` holds the two repositories, and a loop over test files inside one repository
    holds that repository. A `cd` into a variable, a variable among the build's arguments and a loop
    whose values are not on the line hold the whole estate.
    """
    # A file's text is no command to the lock; a written script is one file by either
    # spelling of its path from the workspace.
    command = without_data_heredocs(command, cwd=str(workspace))
    # A loop over values written on the line is keyed per iteration, as the scope rule
    # judges it: read as written, its `cd $d` or `$f` would hold the whole estate.
    command = unrolled_loops(command)[0]
    if unreadable_build(command) is not None:
        # What the build receives, or where it runs, is not on the line: the whole estate.
        return frozenset({WHOLE_TREE})
    if not is_build_command(command):
        return None
    keys: set[str] = set()
    for directory, _tool, _arguments in build_invocations(command, str(workspace)):
        parts = directory.split("/")
        if directory == "." or parts[0] in _OUTSIDE_WORKSPACE:
            keys.add(directory)
        elif parts[0] == SCRATCH_DIR:
            keys.add(WHOLE_TREE if len(parts) == 1 else f"{SCRATCH_DIR}/{parts[1]}")
        else:
            keys.add(parts[0])
    return frozenset(keys or {"."})


class BuildLockedSandbox(ChunkedWrite, PosixShellSandbox):
    """Builds that touch the same modules run one at a time per run: the sandbox every Developer-family agent is handed, wrapped.

    `execute_streaming` delegates to `inner` - the in-container `LocalSandbox` or the host path's
    `DockerSandbox` - and, when `maven_reactor.lock_keys` says the command runs a build, holds exclusive
    byte-range locks on `lock_path` from before the command starts until its stream ends: the whole file
    for a whole-tree build, one byte per module key (`key_offset`) for a `-pl` selection and, under `-am`,
    its upstream closure read from the reactor's poms beside the lock file. Two builds run concurrently
    iff their key sets are disjoint and neither is the whole tree. The lock file is
    `<workspace>/.aa-build.lock` (`config.BUILD_LOCK_FILE`): in every container of a run that is
    `/workspace/.aa-build.lock`, on the host the mounted directory's own file - the same inode through the
    bind mount, the same NFSv4 ranges on EFS - so the kernel serialises the containers against each other
    and against the host. The acquire runs off the event loop (`asyncio.to_thread`), so a child waiting
    for a sibling's build does not stall its own agent's other work. A contended acquisition is one
    `build_lock`/`waited` trace event (`role`, `key`, `waited_s`, the command's head) and an entry in
    `waits`; every locked command is one `build_lock`/`released` event (`role`, `key`, `waited_s`,
    `held_s`, the command's head) when its stream ends, so a reader of the trace can draw holds and waits.

    **Python-side, not `flock(1) -c` around the command**: the same file and the
    same kernel lock, but the wait can only be measured and recorded from the process that takes the lock,
    and the model's command text runs exactly as written. `lock_path=None` - the attach path with nothing
    mounted - runs every command unlocked. A command that builds nothing (`cat … | grep mvn`,
    `sed … pom.xml`, `mvn -v`) never touches the file.

    `get_tools()` vends the two sandbox tools bound to *this* object with the inner sandbox's descriptions,
    so every command they run passes through the lock; the file operations are `PosixShellSandbox`'s shell
    defaults over `execute_streaming`, so they pass through `inner` too.

    **Keyed by toolchain.** `toolchain` decides what a
    build line holds: `MAVEN` (the default) is `maven_reactor.lock_keys` over the reactor beside the lock
    file, exactly as above; `NODE` is `node_lock_keys` - one key per repository, `scratch/<repo>` or the
    start repository's directory, the whole tree for `scratch` itself - read from the command line against
    the sandbox's working directory, so two children testing different repositories run concurrently and
    the integration pass's per-repository runs serialise against them. A
    Maven workspace of several repositories is keyed the same way by `maven_reactor.lock_keys`: one
    key per repository, the whole file for a build at the workspace root.
    """

    def __init__(
        self,
        inner: Sandbox,
        *,
        lock_path: Path | None,
        ledger: RunLedger | None,
        role: str,
        toolchain: Toolchain = MAVEN,
        max_timeout_s: float | None = None,
        build_width: int | None = None,
        max_builds: int | None = None,
        build_call_max_s: float | None = None,
        repeat_multiple: float | None = None,
        repeat_floor_s: float | None = None,
        search_roots: Sequence[str] | None = None,
    ) -> None:
        self.inner = inner
        self.lock_path = Path(lock_path) if lock_path is not None else None
        self.ledger = ledger
        self.role = role
        self.toolchain = toolchain
        #: The cap on the model's per-call `timeout`: `None` is no cap -
        #: the SDK's shell tool hands the model's argument (120 s by default) straight through
        #: and `inner`'s default bounds a call that names none. The integration pass is built with
        #: `Settings.integration_shell_timeout_s` (3,600 s by default), a story child with
        #: `DEFAULT_CHILD_SHELL_TIMEOUT_S`; the vended `sandbox_shell` description names the cap, so the
        #: model knows the window it has instead of backgrounding the run (`background` rule).
        self.max_timeout_s = max_timeout_s
        #: At most `build_width` build commands of this agent run at once:
        #: the integration pass's gate at `developer_concurrency`,
        #: taken after the keyed lock so a command waiting on its repository holds no slot; `None` (every
        #: other agent, and the pass under `agentcore`) is no gate. Non-build commands never take it.
        self.build_gate: asyncio.Semaphore | None = (
            asyncio.Semaphore(build_width) if build_width is not None else None
        )
        #: At most `max_builds` locked commands run at once on this lock file, whatever their keys
        #: (`Settings.max_concurrent_builds`): one slot byte each, taken after the
        #: keys and released with them, across processes like the keys. `None` is no bound. The
        #: `released` event - and a `waited` one - carries `slot_waited_s` and `max_builds`.
        self.max_builds = max_builds
        #: The limit of one build or test call (`Settings.integration_call_max_s`
        #: for the integration pass, `None` - no limit beyond `max_timeout_s` - for every other agent):
        #: a larger `timeout` on a line `needs_build_lock` reads as a build is clamped to it
        #: (`build_call_clamp`), recorded as one `shell_timeout`/`clamped` event and named on the tool
        #: result as `timeout_clamped_from`. A call that is no build keeps `max_timeout_s`.
        self.build_call_max_s = build_call_max_s
        #: The bound of a build or test call whose selection completed earlier in this session
        #: (`Settings.repeat_call_multiple` and `repeat_call_floor_s` for every
        #: Developer-family agent, `None` - no bound - when either is missing): `max(repeat_floor_s,
        #: repeat_multiple x the longest earlier completed run)`, twice that after each call it
        #: ended, applied when it is lower than the limit the call would otherwise get
        #: (`repeat_call_bound`). `completed` holds the durations per selection
        #: (`build_commands.build_selection`), `ended` how many calls of each the bound ended;
        #: both live as long as this object - one agent's session. A
        #: duration the test preflight measured for the selection (`run_durations`, on `ledger`)
        #: bounds it too, a first run of the session included - also a suite run
        #: that completed with known failures (the `hung` event's `earlier_clean`). `clock` times a call from the
        #: moment it starts running, after any wait for the build lock.
        self.repeat_multiple = repeat_multiple
        self.repeat_floor_s = repeat_floor_s
        self.completed: dict[str, list[float]] = {}
        self.ended: dict[str, int] = {}
        self.clock: Callable[[], float] = time.monotonic
        self.working_dir: str = str(getattr(inner, "working_dir", None) or SANDBOX_WORKING_DIR)
        #: What a selection is read with beside the line itself: the package
        #: scripts of the workspace this process sees beside the lock file (`None` with no lock
        #: file - the line's own reading), and where a `find` is filesystem-wide beside `/` -
        #: the caller's roots (the guard's storage mount) and the directory above the working
        #: directory; `None` from the caller is `/` alone.
        self.scripts = scripts_reader(
            self.lock_path.parent if self.lock_path is not None else None, self.working_dir
        )
        self.search_roots: tuple[str, ...] = (
            ()
            if search_roots is None
            else (*search_roots, posixpath.dirname(posixpath.normpath(self.working_dir)))
        )
        #: Every contended wait, seconds, in order.
        self.waits: list[float] = []

    async def execute_streaming(  # type: ignore[override]
        self,
        command: str,
        *,
        timeout: float | None = None,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> AsyncGenerator[StreamChunk | ExecutionResult]:
        asked = timeout  # what the model asked for, before the clamp and the window
        limit = self.build_call_clamp(command, timeout)
        if limit is not None and timeout is not None:
            self._record_clamp(command, timeout, limit)
            timeout = limit
        if timeout is not None and self.max_timeout_s is not None:
            timeout = min(timeout, self.max_timeout_s)
        # A selection that completed earlier in this session bounds this run, when that is
        # lower than what the clamp and the window left - the lower of the two wins.
        selection = self._selection(command)
        bound = self.repeat_call_bound(selection, timeout)
        if bound is not None:
            timeout = bound
        # The host path's `docker exec`: the SDK kills only the client at the
        # deadline, so the command is also bounded inside the container. A `LocalSandbox` inner bounds
        # itself in-process; the lock keys below read the command as the model wrote it.
        to_run = (
            container_bounded_command(command, timeout)
            if isinstance(self.inner, DockerSandbox)
            else command
        )
        keys: frozenset[str] | None = None
        if self.lock_path is not None and needs_build_lock(command, cwd=self.working_dir):
            if self.toolchain.name == MAVEN.name:
                # The reactor's poms live beside the lock file; reading them is file I/O, so off the loop too.
                # The command names the workspace as the container does: `anchor`.
                keys = await asyncio.to_thread(
                    lock_keys, command, self.lock_path.parent, anchor=self.working_dir
                )
            else:
                # A Node key is the command line's alone, relative to the directory the shell runs it in.
                keys = node_lock_keys(command, self.working_dir)
        if keys is not None:
            await in_process_estate_libraries(self, command)
        run = self._timed(
            self.inner.execute_streaming(to_run, timeout=timeout, cwd=cwd, env=env, **kwargs),
            command,
            selection,
            bound,
            asked,
        )
        if self.lock_path is None or keys is None:
            async for chunk in run:
                yield chunk
            return
        handle, taken, waited, slot_waited = await asyncio.to_thread(
            _acquire_bounded, self.lock_path, keys, self.max_builds
        )
        key = key_label(keys)
        acquired = time.monotonic()
        slot = None if self.max_builds is None else slot_waited
        try:
            if waited > 0.0:
                self.waits.append(waited)
            if waited > 0.0 or slot_waited > 0.0:
                self._record(PHASE_WAITED, command, key, waited, slot_waited=slot)
            async with self.build_gate if self.build_gate is not None else nullcontext():
                async for chunk in run:
                    yield chunk
        finally:
            held = time.monotonic() - acquired
            _release(handle, taken)
            self._record(PHASE_RELEASED, command, key, waited, held, slot_waited=slot)

    def _selection(self, command: str) -> str | None:
        """What a build or test line selects (`build_commands.build_selection`), or `None` for a
        line the repeat-call bound leaves alone: no bound on this agent, no build, an install or a
        line no reader can follow. Never raises."""
        if self.repeat_multiple is None or self.repeat_floor_s is None:
            return None
        try:
            if not is_build_command(command):
                return None
            return build_selection(
                command, self.working_dir, scripts=self.scripts, search_roots=self.search_roots
            )
        except Exception:  # noqa: BLE001 - an unreadable line keeps the limit it had
            return None

    def repeat_call_bound(self, selection: str | None, timeout: float | None) -> float | None:
        """The limit a call of `selection` gets from its earlier completed runs in this session,
        or `None` when they bound nothing: no selection, a first run, no `timeout`, or a
        bound at or above `timeout` - what the clamp and the window left of the limit asked for."""
        if selection is None or timeout is None:
            return None
        if self.repeat_multiple is None or self.repeat_floor_s is None:
            return None
        earlier, _source = self._earlier(selection)
        if not earlier:
            return None
        bound = max(self.repeat_floor_s, self.repeat_multiple * max(earlier))
        bound *= 2 ** self.ended.get(selection, 0)
        return bound if bound < timeout else None

    def _earlier(self, selection: str) -> tuple[list[float], str]:
        """The completed runs that bound `selection`, and where they are from: this
        session's own (`session`), the one another session of the run measured and the ledger
        holds (`run_durations`; `run`), or `both`. Read at each call: the record is written
        after this object is built. Never raises."""
        own = list(self.completed.get(selection, []))
        shared = stashed_durations(self.ledger).get(selection)
        if shared is None:
            return own, EARLIER_SESSION
        return [*own, shared], EARLIER_BOTH if own else EARLIER_RUN

    async def _timed(
        self,
        stream: AsyncGenerator[StreamChunk | ExecutionResult],
        command: str,
        selection: str | None,
        bound: float | None,
        asked: float | None,
    ) -> AsyncGenerator[StreamChunk | ExecutionResult]:
        """`stream` - one call of the inner sandbox - with its selection's duration kept when it
        completes, and `ProbablyHungError` in place of the timeout when it ran into `bound`.
        A call with no selection passes through untouched."""
        if selection is None:
            async for chunk in stream:
                yield chunk
            return
        started = self.clock()
        try:
            async for chunk in stream:
                if isinstance(chunk, ExecutionResult):
                    self.completed.setdefault(selection, []).append(self.clock() - started)
                yield chunk
        except SandboxTimeoutError as exc:
            if bound is None:
                raise
            earlier, source = self._earlier(selection)
            self.ended[selection] = self.ended.get(selection, 0) + 1
            self._record_hung(command, selection, bound, asked if asked is not None else bound)
            raise ProbablyHungError(
                bound,
                asked if asked is not None else bound,
                max(earlier),
                len(earlier),
                where="session" if source == EARLIER_SESSION else "run",
            ) from exc

    def _record_hung(self, command: str, selection: str, bound: float, asked: float) -> None:
        """One `shell_timeout`/`hung` event through the audit log's writer; never raises."""
        try:
            earlier, source = self._earlier(selection)
            log_audit_event(
                self.ledger,
                {
                    "node": TRACE_NODE_SHELL_TIMEOUT,
                    "phase": PHASE_HUNG,
                    "role": self.role,
                    "seq": current_attempt_seq(self.ledger, self.role),
                    "timeout_s": bound,
                    "asked_s": asked,
                    "earlier_s": round(max(earlier), 3),
                    "earlier_runs": len(earlier),
                    "earlier_from": source,
                    # Whether the run's record for it is of a clean run.
                    **(
                        {}
                        if source == EARLIER_SESSION
                        else {"earlier_clean": stashed_clean(self.ledger).get(selection, True)}
                    ),
                    "multiple": self.repeat_multiple,
                    "floor_s": self.repeat_floor_s,
                    "ended": self.ended.get(selection, 0),
                    "selection": selection[:LOCKED_COMMAND_CHARS],
                    "command": command[:LOCKED_COMMAND_CHARS],
                },
            )
        except Exception:  # noqa: BLE001 - a lost record must never become a lost build
            return

    def build_call_clamp(self, command: str, timeout: float | None) -> float | None:
        """The limit a build or test call's `timeout` is clamped to, or `None` when nothing is
        clamped: no limit on this agent, a limit at or above its window, a `timeout` within the limit,
        or a line `needs_build_lock` does not read as a build. Never raises."""
        limit = self.build_call_max_s
        if limit is None or timeout is None or timeout <= limit:
            return None
        if self.max_timeout_s is not None and limit >= self.max_timeout_s:
            return None
        try:
            return limit if needs_build_lock(command, cwd=self.working_dir) else None
        except Exception:  # noqa: BLE001 - an unreadable line keeps the window it had
            return None

    def _record_clamp(self, command: str, requested: float, limit: float) -> None:
        """One `shell_timeout`/`clamped` event through the audit log's writer; never raises."""
        try:
            log_audit_event(
                self.ledger,
                {
                    "node": TRACE_NODE_SHELL_TIMEOUT,
                    "phase": PHASE_CLAMPED,
                    "role": self.role,
                    "seq": current_attempt_seq(self.ledger, self.role),
                    TIMEOUT_CLAMPED_KEY: requested,
                    "timeout_s": limit,
                    "command": command[:LOCKED_COMMAND_CHARS],
                },
            )
        except Exception:  # noqa: BLE001 - a lost record must never become a lost build
            return

    def _record(
        self,
        phase: str,
        command: str,
        key: str,
        waited: float,
        held: float | None = None,
        *,
        slot_waited: float | None = None,
    ) -> None:
        """One `build_lock` event (`waited` or `released`) through the audit log's writer; never raises."""
        event: dict[str, Any] = {
            "node": TRACE_NODE_BUILD_LOCK,
            "phase": phase,
            "role": self.role,
            "key": key,
            "waited_s": round(waited, 3),
        }
        if held is not None:
            event["held_s"] = round(held, 3)
        if slot_waited is not None:
            # The wait for one of `max_builds` slots, apart from the wait on the keys.
            event["slot_waited_s"] = round(slot_waited, 3)
            event["max_builds"] = self.max_builds
        event["command"] = command[:LOCKED_COMMAND_CHARS]
        # The head above can be all here-document; the tool and the keys say why it locked.
        event["tool"] = _lock_reason(command)
        event["keys"] = key.split(",")
        try:
            event["seq"] = current_attempt_seq(self.ledger, self.role)
            log_audit_event(self.ledger, event)
        except Exception:  # noqa: BLE001 - a lost record must never become a lost build
            return

    def get_tools(self) -> list[AgentTool]:
        descriptions = {
            tool.tool_name: str(tool.tool_spec.get("description", ""))
            for tool in self.inner.get_tools()
        }
        where = f"Files are under {self.working_dir}."
        shell_description = descriptions.get(
            "sandbox_shell", f"{SANDBOX_SHELL_DESCRIPTION} Working directory: {self.working_dir}."
        )
        if self.max_timeout_s is not None:
            # The window, stated where the model reads the tool - a larger `timeout` is clamped.
            shell_description += (
                f" `timeout` is capped at {int(self.max_timeout_s)} s; run a build or test run in the "
                "foreground within it, never backgrounded."
            )
            if self.build_call_max_s is not None and self.build_call_max_s < self.max_timeout_s:
                # The limit of one build or test call, stated where the window is.
                shell_description += (
                    f" Within that window one build or test call is limited to "
                    f"{int(self.build_call_max_s)} s (a larger `timeout` is clamped and the result "
                    "says so)."
                )
        if self.repeat_multiple is not None and self.repeat_floor_s is not None:
            # Said once where the model reads the tool, so the shorter limit is no surprise.
            shell_description += " " + REPEAT_BOUND_SENTENCE
        return [
            make_editor(
                sandbox=self,
                name="sandbox_file_editor",
                description=descriptions.get(
                    "sandbox_file_editor", f"{DEFAULT_FILE_EDITOR_DESCRIPTION} {where}"
                ),
            ),
            make_exit_shell(sandbox=self, name="sandbox_shell", description=shell_description),
        ]


#: The runs and workspaces whose in-process record of the estate's libraries was written.
_IN_PROCESS_RECORDED: set[tuple[str, str]] = set()
_IN_PROCESS_LOCK = threading.Lock()


def _record_in_process(workspace: Path, ledger: RunLedger | None) -> None:
    records = estate_libraries.prepare(workspace, skip_why=estate_libraries.WHY_IN_PROCESS)
    for event in estate_libraries.events(records, estate_libraries.AT_IN_PROCESS):
        log_audit_event(ledger, event)


async def in_process_estate_libraries(sandbox: BuildLockedSandbox, command: str) -> None:
    """Before the first Maven build command of a run whose roles share the operator's process:
    one `build`/`estate_libraries` event per repository of a many-repository workspace, once per
    run and workspace, naming the estate's libraries it builds against - each skipped, because
    the builds there resolve from a Maven repository that is not the session's own and nothing
    is installed into it. A sandbox in this process (a contained session, prepared at its
    start), another toolchain or no workspace does nothing. Never raises."""
    try:
        if (
            sandbox.lock_path is None
            or sandbox.toolchain.name != MAVEN.name
            or isinstance(sandbox.inner, LocalSandbox)
        ):
            return
        workspace = sandbox.lock_path.parent
        key = (str((sandbox.ledger or {}).get("run_dir") or ""), str(workspace))
        with _IN_PROCESS_LOCK:
            if key in _IN_PROCESS_RECORDED:
                return
            _IN_PROCESS_RECORDED.add(key)
        await asyncio.to_thread(_record_in_process, workspace, sandbox.ledger)
    except Exception:  # noqa: BLE001 - the record never costs the command
        return


def lock_path_for(inner: Sandbox, workspace: Path | None) -> Path | None:
    """Where the build lock lives for a sandbox: the local sandbox's working directory (the mounted
    `/workspace` inside a container), else the host workspace the run container mounts; `None` when
    neither is known - the attach path with nothing mounted."""
    if isinstance(inner, LocalSandbox):
        return Path(inner.working_dir) / BUILD_LOCK_FILE
    if workspace is not None:
        return Path(workspace) / BUILD_LOCK_FILE
    return None


def locked_sandbox(
    inner: Sandbox,
    *,
    ledger: RunLedger | None,
    role: str,
    workspace: Path | None = None,
    lock_path: Path | None = None,
    toolchain: Toolchain = MAVEN,
    max_timeout_s: float | None = None,
    build_width: int | None = None,
    max_builds: int | None = None,
    build_call_max_s: float | None = None,
    repeat_multiple: float | None = None,
    repeat_floor_s: float | None = None,
    search_roots: Sequence[str] | None = None,
) -> BuildLockedSandbox:
    """`inner` under the run's build lock, for one agent (`role` is the label its events carry):
    `lock_path` when given, else `lock_path_for(inner, workspace)`; `toolchain` picks the keys
    (`MAVEN`'s reactor keys by default, `NODE`'s repository keys); `max_timeout_s` caps the
    model's per-call `timeout` (`None` leaves it uncapped); `build_width` gates its build commands
    (`None` is no gate); `max_builds` bounds the locked commands in flight on the lock file
    across keys (`None` is no bound); `build_call_max_s` limits one build or test call
    (`None` is no limit beyond `max_timeout_s`); `repeat_multiple` and `repeat_floor_s` bound a call
    whose selection completed earlier in the session (`None` is no bound); `search_roots`
    is where a `find` joined to a build is filesystem-wide beside `/` (`None` is `/`
    alone)."""
    path = lock_path if lock_path is not None else lock_path_for(inner, workspace)
    return BuildLockedSandbox(
        inner,
        lock_path=path,
        ledger=ledger,
        role=role,
        toolchain=toolchain,
        max_timeout_s=max_timeout_s,
        build_width=build_width,
        max_builds=max_builds,
        build_call_max_s=build_call_max_s,
        repeat_multiple=repeat_multiple,
        repeat_floor_s=repeat_floor_s,
        search_roots=search_roots,
    )


class SandboxRequired(RuntimeError):
    """No sandbox configured and none explicitly waived."""


class SandboxUnavailable(SandboxRequired):
    """A sandbox was configured and could not be provided: no runtime, no daemon, no image, bad mount.

    **A subclass of `SandboxRequired` on purpose.** The two are the same event for every caller: the
    Executer cannot be given a container, so the run must stop with a sentence an operator can act
    on. `cli.main` catches `SandboxRequired` and prints it with exit code 2, and
    `autonomous_agent/harness/abx_harness.py` treats it as a configuration failure, so this failure mode
    inherits both behaviours.
    It is a distinct type because the fix is distinct: `SandboxRequired` means *configure one*,
    this means *the one you configured did not work*.
    """


def _run(cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
    """Default runner: capture everything, never raise on a non-zero exit.

    `check=False` because a failure's *message* is the whole value here — `CalledProcessError`
    discards stderr unless it is asked for, and stderr is where "Cannot connect to the Docker
    daemon" and "Unable to find image" live. `stdin=DEVNULL` so a runtime that decides to prompt
    fails instead of hanging on a terminal nobody is watching.
    """
    return processes.run(
        list(cmd),
        capture_output=True,
        text=True,
        timeout=COMMAND_TIMEOUT_S,
        stdin=subprocess.DEVNULL,
        check=False,
    )


def find_container_runtime(
    explicit: str | None = None, *, runner: CommandRunner = _run
) -> str | None:
    """First candidate that actually answers `images`, or None.

    Probed by running it rather than by `which`: a name on PATH may be a shell wrapper no
    subprocess can use, and that reads as a working runtime. The environment names a *preference*
    and the value tried is always the matching literal, so nothing ambient ever becomes argv[0].

    **A deliberate duplicate of `autonomous_agent/harness/maven.py::find_container_runtime`**, not an import of
    it. The roles do not depend on the harness, which pulls in a corpus, `defusedxml` and a pinned
    SHA: importing it here would make it a runtime dependency of every agent process. Two differences
    from that copy, both stated where they are made: `RUNTIME_CANDIDATES` puts `docker` first (see
    its note), and the probe goes through the injected `runner`, so it can be driven without a daemon.
    """
    named = preferred_runtime()
    preferred = tuple(c for c in RUNTIME_CANDIDATES if c == named)
    seen: set[str] = set()
    for candidate in (explicit, *preferred, *RUNTIME_CANDIDATES):
        if not candidate:
            continue
        path = candidate if os.path.isabs(candidate) else shutil.which(candidate)
        if not path or path in seen:
            continue
        seen.add(path)
        try:
            probe = runner([path, "images"])
        except OSError, subprocess.SubprocessError:
            continue
        if probe.returncode == 0:
            return path
    return None


#: The exact shape `container_name` produces: the prefix, a sanitised run-id stem (docker-legal
#: characters, at most 40), a dash, eight lowercase hex digits. Deliberately tighter than the
#: `aa-` prefix alone: this box runs long-lived operator containers (`aa-sandbox`, `aa-executer`)
#: that share the prefix, and a leftover detector loose enough to name them would tell the
#: operator to remove real infrastructure on every run.
_TRIAL_NAME = re.compile(rf"^{CONTAINER_NAME_PREFIX}[A-Za-z0-9_.-]{{1,40}}-[0-9a-f]{{8}}$")


def is_trial_container_name(name: str) -> bool:
    """True iff `name` is one this module's `container_name` could have produced."""
    return _TRIAL_NAME.fullmatch(name) is not None


def leftover_trial_containers(*, runner: CommandRunner | None = None, runtime: str) -> list[str]:
    """Running containers this module created for some run, in `ps` order. Never raises.

    A killed harness leaks a *running* container: PID 1 is `KEEP_ALIVE_COMMAND`, so `--rm`'s
    trigger (PID 1 exiting) never fires on a SIGKILL, and the Python-side teardown obviously
    never runs either. `docker ps` only lists running containers, so everything returned here is
    either that leak or a concurrent trial still using its container — which is why callers warn
    and never remove. Any probe failure returns `[]`: a broken warning must not break the run it
    decorates.
    """
    run = runner if runner is not None else _run
    try:
        probe = run(
            [runtime, "ps", "--filter", f"name={CONTAINER_NAME_PREFIX}", "--format", "{{.Names}}"]
        )
    except OSError, subprocess.SubprocessError:
        return []
    if probe.returncode != 0:
        return []
    return [name for name in probe.stdout.split() if is_trial_container_name(name)]


def _leftover_warning(runtime: str, names: Sequence[str]) -> str:
    """Warn-only: the removal is a command the operator runs, never this code."""
    commands = "\n".join(f"  {runtime} rm --force {name}" for name in names)
    return (
        f"WARNING: {len(names)} container(s) this pipeline created are still running — a killed "
        f"run leaks its container, because PID 1 is `{' '.join(KEEP_ALIVE_COMMAND)}` and `--rm` "
        f"only fires when PID 1 exits (docs/gotchas.md §Sandbox and run lifecycle). A concurrent "
        f"trial's container also appears here; remove only what nothing is using:\n{commands}"
    )


def container_name(run_id: str) -> str:
    """A docker-legal, run-identifying, collision-proof container name.

    Three requirements at once. Legal: a docker name is `[a-zA-Z0-9][a-zA-Z0-9_.-]*`, and a run id
    is a CLI-derived or Jira-derived string that need not be. Identifying: `docker ps` on a shared
    host should say which run owns the container. Unique: a resume, or two trials of the same
    benchmark task, reuse the run id — and a duplicate name fails `run` outright, which would turn
    a re-run into a configuration error. Hence the random suffix.
    """
    stem = _NAME_UNSAFE.sub("-", run_id)[:40].strip("-._") or "run"
    return f"{CONTAINER_NAME_PREFIX}{stem}-{uuid4().hex[:8]}"


def _create_argv(
    *, runtime: str, image: str, name: str, run_id: str, workspace: Path, cache_mount: str | None
) -> list[str]:
    """The argv that creates the container, shaped after `autonomous_agent/harness/maven.py::_mvn`.

    That is the one container invocation in this repo which is known to work every run, so its
    shape is copied rather than invented: `run`, the bind mount, `-w`, then the image and the
    command. What differs is `--detach` and the keep-alive command, because `_mvn` runs one build
    and exits while this container has to survive long enough to be `exec`'d into repeatedly.

    `--rm` is belt and braces beside the explicit teardown: it does nothing while the keep-alive
    command runs, and cleans up if the container is stopped by anything other than this module.
    **Neither layer survives `kill -9` of the harness**: `--rm` triggers when PID 1
    exits, PID 1 is the keep-alive command and nothing has told it to exit, and the `finally`
    that runs `_remove` died with the process — so a SIGKILLed run leaves a *running* container
    (and its worktree). `leftover_trial_containers` is the detection, `docs/gotchas.md` §Sandbox
    and run lifecycle the recovery; the `--label` below is what keeps such a leak attributable
    to its run once the name's 40-character stem has truncated the id.
    """
    return [
        runtime,
        "run",
        "--detach",
        "--rm",
        "--name",
        name,
        "--label",
        f"aa.run_id={run_id}",
        # The one mount: this run's workspace, at the path the Guardrail jails the Executer to.
        # Absolute, always — a container runtime given a relative path does not mount the tree at
        # all, and a build then fails on an empty tree.
        "-v",
        f"{workspace}:{SANDBOX_WORKING_DIR}",
        # Opt-in second mount, absent by default. **It widens the blast radius**: the Executer runs
        # model-authored commands, so every host path mounted here is reachable by them, and a
        # dependency cache is a directory the host's own builds read back afterwards. It exists
        # because without it every run re-downloads its dependencies (the Maven gate keeps a warm
        # `~/.m2` for exactly that reason), and it is a separate setting rather than a default so
        # that widening the radius is something an operator asked for. `config._cache_mount` has
        # already validated the `HOST:CONTAINER` shape.
        *(["-v", cache_mount] if cache_mount else []),
        "-w",
        SANDBOX_WORKING_DIR,
        image,
        *KEEP_ALIVE_COMMAND,
    ]


def _fix_it(runtime: str, image: str, detail: str) -> str:
    """The tail every `SandboxUnavailable` message shares: what failed, and what to change."""
    return (
        f"{detail}\n"
        f"Fix one of: the image ({SANDBOX_IMAGE_ENV}={image!r}) — check it exists locally or can be "
        f"pulled; the runtime ({runtime}) — check the daemon is running; or name an already-running "
        f"container with {SANDBOX_CONTAINER_ENV} instead, in which case mounting this run's "
        f"workspace into it is yours to arrange. A plan-only run (AA_IMPLEMENT_CODE unset) needs "
        f"no container at all."
    )


def _remove(runner: CommandRunner, runtime: str, name: str) -> None:
    """Remove the container, and never raise.

    Teardown runs while an exception may already be in flight, and an error raised here would
    replace the one that actually ended the run — trading the diagnosis for the cleanup. A
    container that is already gone (`--rm` got there first) is the *normal* case for this call, not
    a fault, so a non-zero exit is ignored rather than reported.
    """
    try:
        runner([runtime, "rm", "--force", name])
    except OSError, subprocess.SubprocessError:
        return


def _assert_running(runner: CommandRunner, runtime: str, image: str, name: str) -> None:
    """Fail now if the container started and stopped, rather than at the Executer's first command.

    `run --detach` exits 0 as soon as the container is started, so an image that rejects
    `KEEP_ALIVE_COMMAND` — or an entrypoint that exits — leaves a container that is gone by the
    time anything execs into it. Caught here, that is a configuration message at role-construction
    time; left uncaught, it is a `docker exec` failure mid-run, after the three authoring roles
    have been paid for.
    """
    try:
        probe = runner([runtime, "inspect", "--format", "{{.State.Running}}", name])
    except OSError, subprocess.SubprocessError:
        # An inspect that cannot be executed says nothing about the container. The `run` above
        # succeeded, so the sandbox is given the benefit of the doubt rather than a failure
        # invented from a broken probe.
        return
    if probe.returncode == 0 and probe.stdout.strip().lower() == "false":
        raise SandboxUnavailable(
            _fix_it(
                runtime,
                image,
                f"the sandbox container {name!r} was created from {image!r} and exited immediately, "
                f"so there is nothing for the Executer to run commands in. The image must accept "
                f"{' '.join(KEEP_ALIVE_COMMAND)!r} and stay up.",
            )
        )


@contextmanager
def sandbox_session(
    settings: Settings,
    workspace: Path | str | None = None,
    *,
    run_id: str = "",
    required: bool = True,
    runner: CommandRunner | None = None,
    runtime: str | None = None,
) -> Iterator[DockerSandbox | None]:
    """One container per run, with this run's workspace mounted, removed when the block ends.

    Yields the `DockerSandbox` to pass to the Executer `Agent`, or `None` when no sandbox is
    configured and `required=False`.

    The **context manager is the point**: the container has to outlive role construction and die
    with the run, on the success path, the failure path and the "Bedrock threw something nobody
    enumerated" path alike, and a `try/finally` a caller has to remember is a container left
    running on a host with a workspace mounted into it. Wrap the graph invocation in this, not just
    `build_roles`: a sandbox handed to an Agent is a handle to a container, so the block must still
    be open when the Executer runs. Nesting is not needed and not supported — one run, one
    container.

    Arguments, and where a caller gets them:

    - `workspace` — the host directory to mount, i.e. `ledger["workspace"]`. Positional, because it
      is not optional in any real run and a caller reading `sandbox_session(settings, workspace)`
      needs no docstring. Resolved to an absolute path (a relative `-v` source mounts nothing) and
      created if missing (a runtime asked to mount a path that does not exist creates it
      **root-owned**, which the Developer's files then are not).
    - `run_id` — `ledger["run_id"]`, used only to name the container so `docker ps` is legible. It
      has a default because it is cosmetic: left out, the run id is taken from the workspace's
      parent directory, which *is* the run id for a workspace built by `ledger.new_run`
      (`runs/<run-id>/workspace`). A caller with a ledger in hand should still pass it — a harness
      that points `ledger["workspace"]` somewhere else (`autonomous_agent/harness/abx_harness.py` points it at a corpus
      worktree) gets a name from that path instead, which is legible but not the run id.
    - `required` — as `build_sandbox`: False is the trusted-local-development waiver, and it waives
      only the *nothing configured* case. A configured sandbox that cannot be created still raises,
      because "you asked for a container and there is none" is never something to continue past.
    - `runner`, `runtime` — test seams, and an escape hatch for a host whose runtime the probe
      cannot find. Defaults are the real subprocess and the probe.

    Raises `SandboxRequired` when nothing is configured (and not waived), and `SandboxUnavailable`
    — a subclass, so existing handlers already catch it — for every way a configured sandbox can
    fail to appear. Both are raised at role-construction time, where nothing has been spent yet.
    """
    if settings.sandbox_container:
        # Attach: it wins over an image.
        # The operator created this container and the operator removes it — teardown here
        # would delete infrastructure this pipeline does not own, and would do it on the *first*
        # run, which is the kind of surprise a context manager should never spring.
        yield DockerSandbox(settings.sandbox_container, working_dir=SANDBOX_WORKING_DIR)
        return

    if not settings.sandbox_image:
        if required:
            raise SandboxRequired(
                f"the Executer needs a container to build in: set {SANDBOX_IMAGE_ENV} to an image "
                f"to create one per run with this run's workspace mounted, or "
                f"{SANDBOX_CONTAINER_ENV} to attach to a container that is already running. "
                f"Pass require_sandbox=False only for trusted local development."
            )
        yield None
        return

    if workspace is None:
        # An image with nowhere to mount would build a stranger's tree, so it is refused
        # rather than run unmounted. Reachable only from a caller that built roles without a run
        # (`build_roles(..., ledger=None)`), which is a dry run and should pass `required=False`.
        raise SandboxRequired(
            f"{SANDBOX_IMAGE_ENV} is set but no run workspace was given, so there is nothing to "
            f"mount into the container and the Executer would build the image's own contents. Pass "
            f"workspace=Path(ledger['workspace']) — roles must be built against a run."
        )

    run = runner if runner is not None else _run
    chosen = runtime or find_container_runtime(runner=run)
    if not chosen:
        raise SandboxUnavailable(
            f"no container runtime answered `images`, so the Executer's sandbox cannot be created. "
            f"Tried: {', '.join(RUNTIME_CANDIDATES)}. Install one, or set {RUNTIME_ENV} to the "
            f"absolute path of one of those names."
        )

    # Before creating a container, say what a killed run left behind. Warn-only: the
    # listing can include a concurrent trial's live container — nothing
    # here may remove what it did not create this run.
    leftovers = leftover_trial_containers(runner=run, runtime=chosen)
    if leftovers:
        print(_leftover_warning(chosen, leftovers), file=sys.stderr)

    image = settings.sandbox_image
    host = Path(workspace).resolve()
    host.mkdir(parents=True, exist_ok=True)
    cache_mount = settings.sandbox_cache_mount
    if cache_mount:
        # Same reason `autonomous_agent/harness/maven.py::_mvn` does it for `~/.m2`: an absent host path is
        # created by the runtime as root, and a cache the host cannot then write is worse than none.
        Path(cache_mount.rpartition(":")[0]).mkdir(parents=True, exist_ok=True)
    elif settings.toolchain == NODE.name and settings.npm_cache_dir:
        # Under Node the toolchain's own cache is the second
        # mount - the host npm cache at `CONTAINER_NPM`, created first for the reason above - unless the
        # operator named one, which wins. `npm_cache_dir`
        # arrives as text through `settings.json`, hence `Path()`. Maven mounts nothing here: its cache
        # reaches a session as the snapshot tail (`agent_main.prepare_maven_snapshot`).
        npm = Path(settings.npm_cache_dir)
        npm.mkdir(parents=True, exist_ok=True)
        cache_mount = f"{npm}:{CONTAINER_NPM}"

    # `runs/<run-id>/workspace` by construction, so the parent directory names the run when the
    # caller did not. Cosmetic either way: the name only has to be legal, unique and recognisable.
    effective_run_id = run_id or host.parent.name
    name = container_name(effective_run_id)
    argv = _create_argv(
        runtime=chosen,
        image=image,
        name=name,
        run_id=effective_run_id,
        workspace=host,
        cache_mount=cache_mount,
    )
    try:
        created = run(argv)
    except (OSError, subprocess.SubprocessError) as exc:
        # Nothing to remove: the runtime never ran, so no container exists to leak.
        raise SandboxUnavailable(
            _fix_it(chosen, image, f"could not run {' '.join(argv)}: {exc}")
        ) from exc

    if created.returncode != 0:
        # `run` can fail *after* creating the container (a rejected mount, a name already taken by
        # a dead one), so removal is attempted before the error is raised. `_remove` never raises.
        _remove(run, chosen, name)
        raise SandboxUnavailable(
            _fix_it(
                chosen,
                image,
                f"`{' '.join(argv)}` exited {created.returncode}: "
                f"{(created.stderr or created.stdout or '').strip()[-2000:]}",
            )
        )

    try:
        _assert_running(run, chosen, image, name)
        yield DockerSandbox(name, working_dir=SANDBOX_WORKING_DIR)
    finally:
        _remove(run, chosen, name)


def build_sandbox(settings: Settings, *, required: bool = True) -> DockerSandbox | None:
    """Attach to a container an operator is already running. **Creates nothing.**

    It cannot own a container's lifetime: it returns a value rather than yielding
    one, so there is no point at which it could remove what it made — and a function that creates a
    container nobody removes is worse than one that creates none. `sandbox_session` is the API for
    the created shape, and an image configured without a container says so here rather than
    silently falling back to an unmounted container.
    """
    if settings.sandbox_container:
        return DockerSandbox(settings.sandbox_container, working_dir=SANDBOX_WORKING_DIR)
    # The waiver is checked **before** the image, and the order is the whole point. `required=False`
    # is a caller saying it wants no sandbox at all - `--no-sandbox` - and a waived caller must get
    # `None`, never an exception: an `AA_SANDBOX_IMAGE` left in the environment must not end such a
    # run at role construction. A setting nobody asked to be enforced may not override an explicit
    # waiver.
    if not required:
        return None
    if settings.sandbox_image:
        raise SandboxUnavailable(
            f"{SANDBOX_IMAGE_ENV}={settings.sandbox_image!r} is configured, but build_sandbox only "
            f"attaches to an existing container — creating one needs a lifetime to remove it in. "
            f"Use roles.sandbox.sandbox_session(settings, workspace=..., run_id=...) as a context "
            f"manager around the run, or set {SANDBOX_CONTAINER_ENV} to attach instead."
        )
    # Unconditional: `required` is already known true here, because the waiver returned above.
    raise SandboxRequired(
        f"{SANDBOX_CONTAINER_ENV} must name a running container for the Executer to build in, "
        f"or {SANDBOX_IMAGE_ENV} an image to create one from per run (see sandbox_session, "
        f"which is the only shape that mounts this run's workspace). "
        f"Pass require_sandbox=False only for trusted local development."
    )


__all__ = [
    "BUILD_WORDS",
    "CONTAINER_NAME_PREFIX",
    "KEEP_ALIVE_COMMAND",
    "KEY_RANGE",
    "PHASE_RELEASED",
    "PHASE_WAITED",
    "RUNTIME_CANDIDATES",
    "RUNTIME_ENV",
    "SANDBOX_WORKING_DIR",
    "TRACE_NODE_BUILD_LOCK",
    "BuildLockedSandbox",
    "CommandRunner",
    "SandboxRequired",
    "SandboxUnavailable",
    "build_sandbox",
    "container_name",
    "find_container_runtime",
    "is_build_command",
    "is_trial_container_name",
    "key_label",
    "key_offset",
    "leftover_trial_containers",
    "lock_path_for",
    "locked_sandbox",
    "sandbox_session",
]
