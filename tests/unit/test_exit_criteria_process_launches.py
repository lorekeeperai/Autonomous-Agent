"""No tracked Python file starts a process from a command that is not a literal, passes
`shell=True`, or formats a sandbox command inside the `execute` call."""

from __future__ import annotations

import ast
import re
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EXCLUDED_PREFIX = ".sdd/"
MARKER = "nosem" + "grep"

#: Names of `subprocess` that take no command.
NOT_A_COMMAND = frozenset({"CalledProcessError", "SubprocessError", "list2cmdline"})
SHELLS = re.compile(r"(sh|bash|ksh|csh|tcsh|zsh)")
INTERPRETER = re.compile(r"(python)")
COMMAND_KEYWORDS = ("args", "cmd")


def tracked_python_files() -> list[str]:
    try:
        done = subprocess.run(
            ["git", "-C", str(ROOT), "ls-files", "*.py"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        pytest.skip("git is unavailable")
    if done.returncode != 0:
        pytest.skip("not a git checkout")
    return [
        name
        for name in done.stdout.splitlines()
        if name and not name.startswith(EXCLUDED_PREFIX) and (ROOT / name).is_file()
    ]


def _text(node: ast.expr | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def literal_command(node: ast.expr) -> bool:
    """A string literal, or a list or tuple that starts with one; a shell's `-c` and an
    interpreter's first argument must be literals as well."""
    if _text(node) is not None:
        return True
    if not isinstance(node, (ast.List, ast.Tuple)) or not node.elts:
        return False
    program = _text(node.elts[0])
    if program is None:
        return False
    rest = node.elts[1:]
    if SHELLS.search(program) and len(rest) >= 2 and _text(rest[0]) == "-c":
        return _text(rest[1]) is not None
    if INTERPRETER.search(program) and rest:
        return _text(rest[0]) is not None
    return True


def _names(tree: ast.Module) -> tuple[set[str], dict[str, str], set[str], dict[str, str]]:
    """The names this module binds to `subprocess`, to its members, to `asyncio` and to
    `asyncio`'s process starters."""
    modules, members = {"subprocess"}, {}
    loops, starters = {"asyncio"}, {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "subprocess":
                    modules.add(alias.asname or alias.name)
                if alias.name == "asyncio":
                    loops.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module == "subprocess":
            for alias in node.names:
                members[alias.asname or alias.name] = alias.name
        elif isinstance(node, ast.ImportFrom) and node.module == "asyncio":
            for alias in node.names:
                if alias.name.startswith("create_subprocess_"):
                    starters[alias.asname or alias.name] = alias.name
    return modules, members, loops, starters


def _process_member(
    func: ast.expr, modules: set[str], members: dict[str, str], loops: set[str]
) -> str | None:
    """The `subprocess` member `func` names, through the module, an alias or another module's
    `subprocess` attribute; `None` for anything else."""
    if isinstance(func, ast.Name):
        return members.get(func.id)
    if not isinstance(func, ast.Attribute):
        return None
    owner = func.value
    if isinstance(owner, ast.Name) and owner.id in modules:
        return func.attr
    if isinstance(owner, ast.Attribute) and owner.attr == "subprocess":
        if isinstance(owner.value, ast.Name) and owner.value.id in loops:
            return None
        return func.attr
    return None


def _starter(func: ast.expr, loops: set[str], starters: dict[str, str]) -> str | None:
    if isinstance(func, ast.Name):
        return starters.get(func.id)
    if (
        isinstance(func, ast.Attribute)
        and func.attr.startswith("create_subprocess_")
        and isinstance(func.value, ast.Name)
        and func.value.id in loops
    ):
        return func.attr
    return None


def _shell_flag(call: ast.Call) -> bool:
    for keyword in call.keywords:
        if keyword.arg == "shell":
            value = keyword.value
            return not (isinstance(value, ast.Constant) and value.value in (False, None))
    return False


def process_findings(source: str) -> list[tuple[int, int, str]]:
    """`(first line, last line, what)` of every call that starts a process, or builds a process
    record, from a command that is not a positional literal."""
    tree = ast.parse(source)
    modules, members, loops, starters = _names(tree)
    found: list[tuple[int, int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        span = (node.lineno, node.end_lineno or node.lineno)
        starter = _starter(node.func, loops, starters)
        if starter is not None:
            needed = 2 if starter == "create_subprocess_exec" else 1
            words = node.args[:needed]
            if len(words) < needed or any(_text(word) is None for word in words):
                found.append((*span, f"asyncio.{starter}"))
            continue
        member = _process_member(node.func, modules, members, loops)
        if member is None or member in NOT_A_COMMAND:
            continue
        if _shell_flag(node):
            found.append((*span, f"subprocess.{member} shell"))
            continue
        if not node.args:
            if any(
                keyword.arg in COMMAND_KEYWORDS or keyword.arg is None for keyword in node.keywords
            ):
                found.append((*span, f"subprocess.{member} by keyword"))
            continue
        if not literal_command(node.args[0]):
            found.append((*span, f"subprocess.{member}"))
    return found


def _formatted(node: ast.expr) -> bool:
    if isinstance(node, ast.JoinedStr):
        return any(isinstance(part, ast.FormattedValue) for part in node.values)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mod)):
        return True
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "format"
    )


def _scopes(tree: ast.Module) -> Iterator[ast.AST]:
    yield tree
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node


def execute_findings(source: str) -> list[tuple[int, int, str]]:
    """`(first line, last line, what)` of every `.execute(...)` whose text is formatted in the
    call, or in a name the same function assigns."""
    tree = ast.parse(source)
    found: set[tuple[int, int, str]] = set()
    for scope in _scopes(tree):
        formatted_names = {
            target.id
            for node in ast.walk(scope)
            if isinstance(node, ast.Assign) and _formatted(node.value)
            for target in node.targets
            if isinstance(target, ast.Name)
        }
        for node in ast.walk(scope):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "execute"
                and node.args
            ):
                continue
            text = node.args[0]
            if _formatted(text) or (isinstance(text, ast.Name) and text.id in formatted_names):
                found.add((node.lineno, node.end_lineno or node.lineno, "execute"))
    return sorted(found)


def _report(findings: dict[str, list[tuple[int, int, str]]]) -> str:
    return "\n".join(
        f"{name}:{first}: {what}" for name, rows in findings.items() for first, _, what in rows
    )


def test_no_process_call_in_the_tree_has_a_command_that_is_not_a_literal() -> None:
    findings = {}
    for name in tracked_python_files():
        rows = process_findings((ROOT / name).read_text(encoding="utf-8"))
        if rows:
            findings[name] = rows
    assert not findings, _report(findings)


def test_no_sandbox_command_is_formatted_in_the_execute_call() -> None:
    findings = {}
    for name in tracked_python_files():
        rows = execute_findings((ROOT / name).read_text(encoding="utf-8"))
        if rows:
            findings[name] = rows
    assert not findings, _report(findings)


def test_no_scanner_marker_is_left() -> None:
    marked = [
        name
        for name in tracked_python_files()
        if MARKER in (ROOT / name).read_text(encoding="utf-8")
    ]
    assert not marked, "\n".join(marked)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("import subprocess\nsubprocess.run(['git', 'status'])\n", 0),
        ("import subprocess\nsubprocess.run(['git', *rest], **options)\n", 0),
        ("import subprocess\nsubprocess.run(argv)\n", 1),
        ("import subprocess\nsubprocess.run([program, 'x'])\n", 1),
        ("import subprocess\nsubprocess.run(['sh', '-c', command])\n", 1),
        ("import subprocess\nsubprocess.run(['sh', '-c', 'true'])\n", 0),
        ("import subprocess\nsubprocess.run(['sh', *rest])\n", 0),
        ("import subprocess\nsubprocess.run(['python', script])\n", 1),
        ("import subprocess\nsubprocess.run(['python', '-m', *rest])\n", 0),
        ("import subprocess\nsubprocess.run('ls', shell=True)\n", 1),
        ("import subprocess\nsubprocess.TimeoutExpired(cmd=argv, timeout=1)\n", 1),
        ("import subprocess\nsubprocess.TimeoutExpired(cmd='mvn', timeout=1)\n", 1),
        ("import subprocess\nsubprocess.CompletedProcess('', 0)\n", 0),
        ("import subprocess\nsubprocess.CalledProcessError(1, argv)\n", 0),
        ("from subprocess import run as go\ngo(argv)\n", 1),
        ("import other\nother.subprocess.Popen(argv)\n", 1),
        ("import asyncio\nasyncio.create_subprocess_exec(*argv)\n", 1),
        ("import asyncio\nasyncio.create_subprocess_exec('docker', *rest)\n", 1),
        ("import asyncio\nasyncio.create_subprocess_exec('docker', 'run', *rest)\n", 0),
        ("import asyncio\nasyncio.create_subprocess_exec(program, 'run')\n", 1),
        ("import asyncio\nasyncio.create_subprocess_exec('docker')\n", 1),
        ("import asyncio\nasyncio.subprocess.Process(x)\n", 0),
    ],
)
def test_the_reader_tells_a_literal_command_from_any_other(source: str, expected: int) -> None:
    assert len(process_findings(source)) == expected


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("def f(box, p):\n    box.execute(f'ls {p}')\n", 1),
        ("def f(box, p):\n    text = 'ls ' + p\n    box.execute(text)\n", 1),
        ("def f(box, p):\n    box.execute('ls')\n", 0),
        ("def f(box, p):\n    box.execute(shlex.join(['ls', p]))\n", 0),
        ("def f(box, p):\n    box.execute(command_of(p))\n", 0),
    ],
)
def test_the_reader_tells_a_formatted_execute_from_a_plain_one(source: str, expected: int) -> None:
    assert len(execute_findings(source)) == expected
