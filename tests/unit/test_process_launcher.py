"""The launcher starts a listed program from an argument vector and nothing else."""

from __future__ import annotations

import ast
import asyncio
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import processes

SOURCE = Path(processes.__file__)


def test_a_string_command_is_refused() -> None:
    with pytest.raises(processes.LaunchRefused, match="argument vector"):
        processes.run("git status")  # type: ignore[arg-type]
    with pytest.raises(processes.LaunchRefused, match="argument vector"):
        processes.run([])
    with pytest.raises(processes.LaunchRefused, match="argument vector"):
        processes.popen(["git", 3])  # type: ignore[list-item]


def test_a_program_outside_the_list_is_refused() -> None:
    with pytest.raises(processes.LaunchRefused, match="no-such-program"):
        processes.run(["no-such-program", "--version"])
    with pytest.raises(processes.LaunchRefused, match="no-such-program"):
        processes.popen(["/opt/x/no-such-program"])
    with pytest.raises(processes.LaunchRefused, match="git"):
        asyncio.run(processes.spawn(["git", "status"]))


@pytest.mark.parametrize("option", [{"shell": True}, {"executable": "/bin/sh"}])
def test_shell_and_executable_options_are_refused(option: dict[str, Any]) -> None:
    with pytest.raises(processes.LaunchRefused, match=next(iter(option))):
        processes.run(["git", "--version"], **option)


def test_a_listed_program_runs_from_its_vector(tmp_path: Path) -> None:
    done = processes.run(["git", "--version"], capture_output=True, text=True, check=False)
    assert done.returncode == 0
    assert done.stdout.startswith("git version")
    shell = processes.run(
        ["sh", "-c", "echo $0 $1; exit 3", "a b", "c"], capture_output=True, text=True, check=False
    )
    assert (shell.returncode, shell.stdout) == (3, "a b c\n")
    with processes.popen(
        ["sh", "-c", "cat"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as proc:
        out, _ = proc.communicate(b"through")
    assert out == b"through"


def test_the_running_interpreter_runs_modules_code_and_scripts(tmp_path: Path) -> None:
    script = tmp_path / "-odd name.py"
    script.write_text("import sys\nprint(sys.prefix, *sys.argv[1:])\n", encoding="utf-8")
    for vector in (
        [sys.executable, "-c", "import sys; print(sys.prefix, 'x')"],
        [sys.executable, str(script), "x"],
        [sys.executable, "-I", str(script), "x"],
    ):
        done = processes.run(vector, capture_output=True, text=True, check=False)
        assert done.stdout == f"{sys.prefix} x\n", (vector, done.stderr)
    module = processes.run(
        [sys.executable, "-m", "json.tool", "--help"], capture_output=True, text=True, check=False
    )
    assert module.returncode == 0
    with pytest.raises(processes.LaunchRefused, match="-X"):
        processes.run([sys.executable, "-X", "dev", str(script)])


def test_a_program_named_by_a_path_runs_by_name_with_its_directory_first_on_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    program = tmp_path / "bin" / "git"
    program.parent.mkdir()
    program.write_text("#!/bin/sh\necho mine $1\n", encoding="utf-8")
    program.chmod(0o755)
    done = processes.run([str(program), "x"], capture_output=True, text=True, check=False)
    assert done.stdout == "mine x\n"

    seen: dict[str, Any] = {}

    def fake(vector: list[str], **options: Any) -> subprocess.CompletedProcess[str]:
        seen.update(vector=vector, options=options)
        return processes.completed(vector, 0)

    monkeypatch.setattr(subprocess, "run", fake)
    processes.run([str(program), "x"], env={"PATH": "/usr/bin", "KEPT": "1"})
    assert seen["vector"] == ["git", "x"]
    assert seen["options"]["env"] == {"PATH": f"{program.parent}{os.pathsep}/usr/bin", "KEPT": "1"}
    processes.run(["git", "x"], timeout=3)
    assert seen == {"vector": ["git", "x"], "options": {"timeout": 3}}


def test_a_versioned_interpreter_runs_by_the_link_beside_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[list[str]] = []
    monkeypatch.setattr(
        subprocess, "run", lambda vector, **options: seen.append(vector) or options["env"]["PATH"]
    )
    (tmp_path / "python3").touch()
    path = processes.run([str(tmp_path / "python3.12"), "-m", "x"], env={})
    assert seen == [["python3", "-m", "x"]] and path == str(tmp_path)
    (tmp_path / "python3").unlink()
    with pytest.raises(processes.LaunchRefused, match="python3.12"):
        processes.run([str(tmp_path / "python3.12"), "-m", "x"])


def test_a_container_runtime_starts_asynchronously(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Any] = []

    async def fake(*vector: str, **options: Any) -> str:
        seen.append((vector, options))
        return "started"

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake)
    assert asyncio.run(processes.spawn(["docker", "run", "x"], env=None)) == "started"
    assert asyncio.run(processes.spawn(["sh", "-c", "true"])) == "started"
    assert seen == [(("docker", "run", "x"), {"env": None}), (("sh", "-c", "true"), {})]


def test_an_asynchronous_launch_with_another_first_word_is_refused() -> None:
    with pytest.raises(processes.LaunchRefused, match="`docker run`"):
        asyncio.run(processes.spawn(["docker", "exec", "x"]))
    with pytest.raises(processes.LaunchRefused, match="`sh -c`"):
        asyncio.run(processes.spawn(["sh", "script.sh"]))
    with pytest.raises(processes.LaunchRefused, match="`podman run`"):
        asyncio.run(processes.spawn(["podman"]))


def test_result_and_timeout_records_carry_the_vector_and_start_nothing() -> None:
    record = processes.completed(["mvn", "test"], 2, stdout="out", stderr="err")
    assert isinstance(record, subprocess.CompletedProcess)
    assert (record.args, record.returncode, record.stdout, record.stderr) == (
        ["mvn", "test"],
        2,
        "out",
        "err",
    )
    assert processes.completed("mvn", 0).stdout is None
    error = processes.timed_out(["mvn", "test"], 5, output=b"partial", stderr=b"e")
    assert isinstance(error, subprocess.TimeoutExpired)
    assert (error.cmd, error.timeout, error.output, error.stdout, error.stderr) == (
        ["mvn", "test"],
        5,
        b"partial",
        b"partial",
        b"e",
    )
    assert "['mvn', 'test']" in str(error)
    assert processes.timed_out(cmd="mvn", timeout=60).cmd == "mvn"


def test_every_launch_call_of_the_launcher_names_its_program_by_a_literal() -> None:
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    named: set[str] = set()
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        if node.func.attr in ("run", "Popen"):
            vector = node.args[0]
            assert isinstance(vector, ast.List), ast.unparse(node)
            first = vector.elts[0]
        elif node.func.attr == "create_subprocess_exec":
            first, word = node.args[:2]
            assert isinstance(word, ast.Constant) and isinstance(word.value, str), ast.unparse(node)
            assert processes.SPAWN_WORDS[ast.literal_eval(first)] == word.value
        else:
            continue
        assert isinstance(first, ast.Constant) and isinstance(first.value, str), ast.unparse(node)
        named.add(first.value)
    assert named == set(processes.PROGRAMS)
    assert list(processes.PROGRAMS) == sorted(processes.PROGRAMS)
