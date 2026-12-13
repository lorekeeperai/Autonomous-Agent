"""The command reader honours quotes.

One quote-aware scan splits every line into its simple commands, so a quoted argument that holds a
command separator followed by a build tool's name - a commit message, an echoed sentence - is one
word of the command it belongs to and not a build; what a double-quoted string *runs* (a command
substitution) is still read.
"""

from __future__ import annotations

import pytest

from autonomous_agent.build_commands import (
    build_invocations,
    is_build_command,
    is_maven_install_command,
    maven_phases,
)
from autonomous_agent.guardrails.hooks import (
    clone_violation,
    root_link_violation,
    scope_violation,
)
from autonomous_agent.toolchain import MAVEN, NODE

ROOT = "/workspace"
SCOPE = ["svc-alpha/"]

QUOTED_MENTIONS = [
    'git commit -m "fix the limit; mvn test passes"',
    "git commit -m 'fix the limit; mvn test passes'",
    'echo "done && npm test next"',
    "echo 'first | mvn install'",
    'printf "%s\\n" "a (mvn -o -q test) b"',
    "bash -c 'git commit -m \"fix; mvn test passes\"'",
    "sh -c \"echo 'done; npm test'\"",
    'git commit -m "line one\nmvn test\nline three"',
]

UNQUOTED_BUILDS = [
    "git commit -m fix; mvn test",
    'git commit -m "fix the limit"; mvn test',
    "echo done && npm test",
    "bash -c 'git commit -m fix; mvn test'",
    'out="$(mvn -o -q test 2>&1)"; echo "$out"',
    'echo "result: `mvn -o -q test`"',
    "echo \"$(bash -c 'mvn -o -q test')\"",
]


def test_a_quoted_argument_naming_a_build_tool_is_not_a_build() -> None:
    for line in QUOTED_MENTIONS:
        assert not is_build_command(line), line
        assert build_invocations(line, ROOT) == [], line
        assert scope_violation(line, SCOPE, MAVEN, cwd=ROOT) is None, line
        assert scope_violation(line, ["scratch/repo-a/"], NODE, cwd=ROOT) is None, line
    assert not is_maven_install_command("echo 'first | mvn install'")
    assert maven_phases('git commit -m "fix; mvn test"') == frozenset()


@pytest.mark.parametrize("line", UNQUOTED_BUILDS)
def test_an_unquoted_or_substituted_build_still_is_one(line: str) -> None:
    assert is_build_command(line)
    why = scope_violation(line, SCOPE, MAVEN, cwd=ROOT)
    if "mvn" in line:
        assert why is not None and "whole tree" in why


def test_a_build_keeps_its_words_beside_quoted_text() -> None:
    line = 'cd svc-alpha && mvn -o -q test -Dnote="a; b" && git commit -m "ok; mvn"'
    assert build_invocations(line, ROOT) == [
        ("svc-alpha", "mvn", ["-o", "-q", "test", "-Dnote=a; b"])
    ]
    # A build continued over a line break is one build with every word.
    assert build_invocations("mvn -o -q \\\n  -pl svc-alpha test", ROOT) == [
        (".", "mvn", ["-o", "-q", "-pl", "svc-alpha", "test"])
    ]
    assert scope_violation("mvn -o -q \\\n  -pl svc-alpha test", SCOPE, MAVEN, cwd=ROOT) is None
    # A substitution inside a quoted module list is still unreadable.
    why = scope_violation('mvn -o -q -pl "$(cat modules)" test', SCOPE, MAVEN, cwd=ROOT)
    assert why is not None and "not written on the line" in why


def test_a_here_document_body_is_read_line_by_line() -> None:
    # An apostrophe in a file's text does not swallow the build after it.
    line = "cat > notes.txt <<'EOF'\nit's a note\nEOF\nmvn -o -q test"
    assert build_invocations(line, ROOT) == [(".", "mvn", ["-o", "-q", "test"])]
    line = "cat > notes.txt <<EOF\nit's a note\nEOF\ncd svc-alpha && mvn -o -q test\necho 'ok'"
    assert build_invocations(line, ROOT) == [("svc-alpha", "mvn", ["-o", "-q", "test"])]


def test_the_link_and_clone_rules_split_the_same_way() -> None:
    quoted = 'git commit -m "moved; ln -s scratch/repo-a repo-a"'
    assert root_link_violation(quoted, SCOPE, cwd=ROOT) is None
    assert root_link_violation("true; ln -s scratch/repo-a repo-a", SCOPE, cwd=ROOT) is not None
    quoted = 'echo "then; git clone https://example.invalid/repo-z.git"'
    assert clone_violation(quoted, estate_source="/estate", cwd=ROOT) is None
    assert (
        clone_violation(
            "true; git clone https://example.invalid/repo-z.git", estate_source="/estate", cwd=ROOT
        )
        is not None
    )


def test_an_unbalanced_quote_is_read_as_before() -> None:
    assert is_build_command("echo 'unbalanced; mvn test")
    assert is_build_command('mvn -o -q -pl svc-alpha test -Dnote="open')


def test_a_nested_script_inside_a_substitution_is_read() -> None:
    line = "bash -c \"echo $(sh -c 'cd svc-alpha && mvn -o -q test')\""
    assert build_invocations(line, ROOT) == [("svc-alpha", "mvn", ["-o", "-q", "test"])]
    # A line of a file's text whose quotes do not balance is read as plain words, in place.
    line = "cat > notes.txt <<EOF\nit's here; cd svc-alpha && mvn -o test\nEOF"
    assert build_invocations(line, ROOT) == [("svc-alpha", "mvn", ["-o", "test"])]
