"""Every process this code base starts is started here, from an argument vector.

The vector is a sequence of strings and its program is one of `PROGRAMS`; each program is started by
a call that names it by a string literal, so no vector can start another one. A program named by a
path runs by its base name with its directory first on the child's `PATH`. Started asynchronously,
a container runtime only runs a container and a shell only reads a command. No shell reads the
vector: `shell=` and `executable=` are refused, and a command line that needs a shell names `sh` or
`bash` as its program. `completed` and `timed_out` build the records a runner returns or raises;
they start nothing.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
from collections.abc import Callable, Mapping, Sequence
from typing import Any

#: Options of the interpreter that may open its vector; anything else is a script.
INTERPRETER_OPTIONS: tuple[str, ...] = ("-I", "-c", "-m")
INTERPRETER = "python"
#: The names an interpreter is started by, the more specific first.
INTERPRETERS: tuple[str, ...] = ("python3", "python")
REFUSED_OPTIONS: tuple[str, ...] = ("executable", "shell")


class LaunchRefused(ValueError):
    """The vector, its program or an option is not one the launcher starts."""


def completed(
    args: Any, returncode: int, stdout: Any = None, stderr: Any = None
) -> subprocess.CompletedProcess[Any]:
    """The record of a finished process, as `subprocess.run` returns it."""
    record: subprocess.CompletedProcess[Any] = subprocess.CompletedProcess(
        "", returncode, stdout, stderr
    )
    record.args = args
    return record


def timed_out(
    cmd: Any, timeout: float, output: Any = None, stderr: Any = None
) -> subprocess.TimeoutExpired:
    """The exception of a process that outlived `timeout`, as `subprocess.run` raises it."""
    error = subprocess.TimeoutExpired("", timeout, output, stderr)
    error.cmd = cmd
    return error


_Run = Callable[[list[str], dict[str, Any]], "subprocess.CompletedProcess[Any]"]
_Popen = Callable[[list[str], dict[str, Any]], "subprocess.Popen[Any]"]
_Spawn = Callable[[list[str], dict[str, Any]], Any]


def _run_interpreter(rest: list[str], options: dict[str, Any]) -> subprocess.CompletedProcess[Any]:
    form, tail = _interpreter_form(rest)
    if form == "-I":
        return subprocess.run(["python", "-I", *tail], **options)  # noqa: PLW1510
    if form == "-c":
        return subprocess.run(["python", "-c", *tail], **options)  # noqa: PLW1510
    if form == "-m":
        return subprocess.run(["python", "-m", *tail], **options)  # noqa: PLW1510
    return subprocess.run(["python", "--", *tail], **options)  # noqa: PLW1510


def _popen_interpreter(rest: list[str], options: dict[str, Any]) -> subprocess.Popen[Any]:
    form, tail = _interpreter_form(rest)
    if form == "-I":
        return subprocess.Popen(["python", "-I", *tail], **options)
    if form == "-c":
        return subprocess.Popen(["python", "-c", *tail], **options)
    if form == "-m":
        return subprocess.Popen(["python", "-m", *tail], **options)
    return subprocess.Popen(["python", "--", *tail], **options)


def _run_interpreter3(rest: list[str], options: dict[str, Any]) -> subprocess.CompletedProcess[Any]:
    form, tail = _interpreter_form(rest)
    if form == "-I":
        return subprocess.run(["python3", "-I", *tail], **options)  # noqa: PLW1510
    if form == "-c":
        return subprocess.run(["python3", "-c", *tail], **options)  # noqa: PLW1510
    if form == "-m":
        return subprocess.run(["python3", "-m", *tail], **options)  # noqa: PLW1510
    return subprocess.run(["python3", "--", *tail], **options)  # noqa: PLW1510


def _popen_interpreter3(rest: list[str], options: dict[str, Any]) -> subprocess.Popen[Any]:
    form, tail = _interpreter_form(rest)
    if form == "-I":
        return subprocess.Popen(["python3", "-I", *tail], **options)
    if form == "-c":
        return subprocess.Popen(["python3", "-c", *tail], **options)
    if form == "-m":
        return subprocess.Popen(["python3", "-m", *tail], **options)
    return subprocess.Popen(["python3", "--", *tail], **options)


def _interpreter_form(rest: list[str]) -> tuple[str, list[str]]:
    """`(option, what follows it)`; `--` for a script, whose path then cannot read as an option."""
    if not rest:
        raise LaunchRefused("the interpreter is started with a module, code or a script")
    if rest[0] in INTERPRETER_OPTIONS:
        return rest[0], rest[1:]
    if rest[0].startswith("-") and os.path.sep not in rest[0]:
        known = ", ".join(INTERPRETER_OPTIONS)
        raise LaunchRefused(f"the interpreter is not started with {rest[0]!r}; known: {known}")
    return "--", rest


# fmt: off
_RUN: Mapping[str, _Run] = {
    "bash": lambda rest, options: subprocess.run(["bash", *rest], **options),  # noqa: PLW1510
    "claude": lambda rest, options: subprocess.run(["claude", *rest], **options),  # noqa: PLW1510
    "docker": lambda rest, options: subprocess.run(["docker", *rest], **options),  # noqa: PLW1510
    "finch": lambda rest, options: subprocess.run(["finch", *rest], **options),  # noqa: PLW1510
    "git": lambda rest, options: subprocess.run(["git", *rest], **options),  # noqa: PLW1510
    "mvn": lambda rest, options: subprocess.run(["mvn", *rest], **options),  # noqa: PLW1510
    "nerdctl": lambda rest, options: subprocess.run(["nerdctl", *rest], **options),  # noqa: PLW1510
    "podman": lambda rest, options: subprocess.run(["podman", *rest], **options),  # noqa: PLW1510
    "python": _run_interpreter,
    "python3": _run_interpreter3,
    "sh": lambda rest, options: subprocess.run(["sh", *rest], **options),  # noqa: PLW1510
}
_POPEN: Mapping[str, _Popen] = {
    "bash": lambda rest, options: subprocess.Popen(["bash", *rest], **options),
    "claude": lambda rest, options: subprocess.Popen(["claude", *rest], **options),
    "docker": lambda rest, options: subprocess.Popen(["docker", *rest], **options),
    "finch": lambda rest, options: subprocess.Popen(["finch", *rest], **options),
    "git": lambda rest, options: subprocess.Popen(["git", *rest], **options),
    "mvn": lambda rest, options: subprocess.Popen(["mvn", *rest], **options),
    "nerdctl": lambda rest, options: subprocess.Popen(["nerdctl", *rest], **options),
    "podman": lambda rest, options: subprocess.Popen(["podman", *rest], **options),
    "python": _popen_interpreter,
    "python3": _popen_interpreter3,
    "sh": lambda rest, options: subprocess.Popen(["sh", *rest], **options),
}
_SPAWN: Mapping[str, _Spawn] = {
    "bash": lambda rest, options: asyncio.create_subprocess_exec("bash", "-c", *rest, **options),
    "docker": lambda rest, options: asyncio.create_subprocess_exec("docker", "run", *rest, **options),
    "finch": lambda rest, options: asyncio.create_subprocess_exec("finch", "run", *rest, **options),
    "nerdctl": lambda rest, options: asyncio.create_subprocess_exec("nerdctl", "run", *rest, **options),
    "podman": lambda rest, options: asyncio.create_subprocess_exec("podman", "run", *rest, **options),
    "sh": lambda rest, options: asyncio.create_subprocess_exec("sh", "-c", *rest, **options),
}
# fmt: on

#: The word that follows each program started asynchronously: a runtime runs a container, a
#: shell reads a command.
SPAWN_WORDS: Mapping[str, str] = {
    "bash": "-c",
    "docker": "run",
    "finch": "run",
    "nerdctl": "run",
    "podman": "run",
    "sh": "-c",
}

#: The programs the code base starts.
PROGRAMS: tuple[str, ...] = tuple(sorted(_RUN))


def _beside(directory: str, program: str) -> str:
    """The listed name of the interpreter `directory/program`: its own, or a link beside it
    (`python3.12` runs as `python3`); any other program keeps its name."""
    if not program.startswith(INTERPRETER) or program in INTERPRETERS:
        return program
    for name in INTERPRETERS:
        if os.path.exists(os.path.join(directory, name)):
            return name
    return program


def _resolved(
    argv: Sequence[str], options: dict[str, Any], table: Mapping[str, Any]
) -> tuple[str, list[str], dict[str, Any]]:
    """`(program name, the rest of the vector, the options)` of a vector the launcher starts."""
    if isinstance(argv, (str, bytes)) or not isinstance(argv, Sequence) or not argv:
        raise LaunchRefused("a process is started from an argument vector, not from a string")
    vector = [os.fspath(part) if isinstance(part, os.PathLike) else part for part in argv]
    if not all(isinstance(part, str) for part in vector):
        raise LaunchRefused("every word of an argument vector is a string")
    for name in REFUSED_OPTIONS:
        if options.get(name):
            raise LaunchRefused(f"`{name}=` is not an option of the launcher")
    options = {key: value for key, value in options.items() if key not in REFUSED_OPTIONS}
    directory, program = os.path.split(vector[0])
    if directory:
        program = _beside(directory, program)
        inherited = options.get("env")
        env = dict(os.environ if inherited is None else inherited)
        env["PATH"] = os.pathsep.join(part for part in (directory, env.get("PATH", "")) if part)
        options["env"] = env
    if program not in table:
        known = ", ".join(sorted(table))
        raise LaunchRefused(f"{program!r} is not a program the launcher starts; known: {known}")
    return program, vector[1:], options


def run(argv: Sequence[str], **options: Any) -> subprocess.CompletedProcess[Any]:
    """`subprocess.run` for a listed program; the options are `subprocess.run`'s."""
    program, rest, options = _resolved(argv, options, _RUN)
    return _RUN[program](rest, options)


def popen(argv: Sequence[str], **options: Any) -> subprocess.Popen[Any]:
    """`subprocess.Popen` for a listed program; the options are `subprocess.Popen`'s."""
    program, rest, options = _resolved(argv, options, _POPEN)
    return _POPEN[program](rest, options)


async def spawn(argv: Sequence[str], **options: Any) -> asyncio.subprocess.Process:
    """`asyncio.create_subprocess_exec` for a container runtime's `run` or a shell's `-c`."""
    program, rest, options = _resolved(argv, options, _SPAWN)
    word = SPAWN_WORDS[program]
    if rest[:1] != [word]:
        raise LaunchRefused(f"asynchronously, {program!r} is started as `{program} {word}` only")
    process: asyncio.subprocess.Process = await _SPAWN[program](rest[1:], options)
    return process
