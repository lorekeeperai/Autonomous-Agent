"""A line continuation followed by white space does not end the command for the token-based rules.

`mvn test \\` + line break + an indented next line is one command: the token splitter drops the
escaped line break, so a `&` at the end of the continued command backgrounds the whole command
and the build in it reads as a backgrounded one.
"""

from __future__ import annotations

import pytest

from autonomous_agent.build_commands import _simple_commands, _tokens, is_background_command
from autonomous_agent.guardrails.hooks import background_violation

CONTINUED = [
    "mvn -o -q test \\\n    -pl lib-alpha &",
    "mvn -o -q test \\\n\t-pl lib-alpha \\\n\t-Dtest=AlphaTest > build.log 2>&1 &",
    "mvn -o -q test\\\n -pl lib-alpha &",
    "cd lib-alpha && \\\n  mvn -o -q test \\\n  -DskipITs &",
    "bash -c 'mvn -o -q test \\\n   -pl lib-alpha &'",
]


@pytest.mark.parametrize("line", CONTINUED)
def test_a_continued_command_with_blanks_reads_as_one_command(line: str) -> None:
    typed = line.replace("\\\n", "")
    assert _simple_commands(line, newlines=True) == _simple_commands(typed, newlines=True)
    assert _simple_commands(line) == _simple_commands(typed)
    assert is_background_command(line)
    assert background_violation(line) == background_violation(typed) is not None


def test_a_line_break_that_is_not_continued_still_ends_the_command() -> None:
    assert _simple_commands("mvn -o -q test\n  sleep 5 &", newlines=True) == [
        (["mvn", "-o", "-q", "test"], False),
        (["sleep", "5"], True),
    ]
    assert not is_background_command("mvn -o -q test\n  sleep 5 &")
    # An escaped backslash before the line break is a backslash, not a continuation.
    assert _tokens("echo a\\\\\nls", newlines=True) == ["echo", "a\\", "\n", "ls"]
    assert not is_background_command("echo mvn\\\\\nsleep 5 &")
