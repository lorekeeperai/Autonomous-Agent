"""A script file a command writes and then runs is judged like the same lines typed.

A foreground build, an install or a parallel build inside such a script meets every rule, and the
line takes a build lock, whether the script is written from a here-document or with `echo` or
`printf … > file`. A file that is written and not run stays text.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.build_commands import (
    build_invocations,
    is_background_command,
    is_install_command,
    maven_threads,
    needs_build_lock,
    without_data_heredocs,
)
from autonomous_agent.guardrails.hooks import (
    RULE_BACKGROUND,
    RULE_GIT,
    RULE_INSTALL,
    RULE_SCOPE,
    Guardrail,
    GuardrailViolation,
)

SCOPE = ("lib-alpha",)
HEREDOC = (
    "cat > run.sh <<'EOF'\n#!/bin/bash\n# the build's steps\n{body}\nEOF\nchmod +x run.sh\n{run}"
)
ECHO = "echo '#!/bin/sh' > run.sh; echo '{body}' >> run.sh; {run}"
PRINTF = "printf 'set -e\\n{body}\\n' > run.sh && {run}"
TEE = "tee run.sh <<EOF >/dev/null\n{body}\nEOF\n{run}"
WRITERS = [HEREDOC, ECHO, PRINTF, TEE]
RUNS = [
    "bash run.sh",
    "./run.sh",
    "sh -e ./run.sh > run.log 2>&1",
    ". run.sh",
    "timeout 600 bash run.sh",
]


def _guard() -> Guardrail:
    return Guardrail(
        role="developer",
        allowed_tools={"sandbox_shell"},
        workspace=Path("/nonexistent/ws"),
        container_tools={"sandbox_shell"},
        container_root="/workspace",
        soft=True,
        max_soft_refusals=3,
        build_scope=SCOPE,
    )


def _refused(line: str) -> str | None:
    try:
        _guard().check_call("sandbox_shell", {"command": line})
    except GuardrailViolation as refused:
        return refused.rule
    return None


@pytest.mark.parametrize("writer", WRITERS)
@pytest.mark.parametrize("run", RUNS)
def test_a_written_then_run_script_is_judged_like_the_same_line_typed(
    writer: str, run: str
) -> None:
    install = writer.format(body="mvn -o -q -pl lib-alpha install", run=run)
    assert is_install_command(without_data_heredocs(install))
    assert needs_build_lock(install)
    assert _refused(install) == RULE_INSTALL == _refused("mvn -o -q -pl lib-alpha install")

    whole_tree = writer.format(body="mvn -o -q test", run=run)
    assert needs_build_lock(whole_tree)
    assert _refused(whole_tree) == RULE_SCOPE == _refused("mvn -o -q test")

    parallel = writer.format(body="mvn -o -q -T 4 -pl lib-alpha test", run=run)
    assert maven_threads(without_data_heredocs(parallel)) == "4"
    assert needs_build_lock(parallel)

    own = writer.format(body="mvn -o -q -pl lib-alpha test", run=run)
    assert _refused(own) is None
    assert needs_build_lock(own)

    rewind = writer.format(body="git reset --hard", run=run)
    assert _refused(rewind) == RULE_GIT


@pytest.mark.parametrize("writer", WRITERS)
def test_a_file_written_and_not_run_is_text(writer: str) -> None:
    for run in ("ls -l run.sh", "cat run.sh", "bash other.sh", "chmod +x run.sh"):
        line = writer.format(body="mvn -o -q install", run=run)
        assert not needs_build_lock(line), line
        assert _refused(line) is None, line


def test_the_script_s_build_runs_where_the_line_had_reached() -> None:
    line = "cd lib-alpha && printf 'mvn -o -q test\\n' > run.sh && bash run.sh"
    assert build_invocations(without_data_heredocs(line), ".") == [
        ("lib-alpha", "mvn", ["-o", "-q", "test"])
    ]


def test_a_backgrounded_build_in_a_written_script_is_still_one() -> None:
    for writer in WRITERS:
        line = writer.format(body="mvn -o -q -pl lib-alpha test &", run="bash run.sh")
        assert is_background_command(line), line
        assert _refused(line) == RULE_BACKGROUND, line
    line = ECHO.format(body="mvn -o -q -pl lib-alpha test", run="bash run.sh &")
    assert is_background_command(line)


def test_a_line_that_writes_no_script_is_returned_as_written() -> None:
    for line in ("mvn -o -q -pl lib-alpha test", "echo done > out.txt; cat out.txt", "bash run.sh"):
        assert without_data_heredocs(line) == line
