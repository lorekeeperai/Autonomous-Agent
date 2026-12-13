"""A command whose only content is an interpreter here-document takes no build lock.

Lock events keep the first 300 characters of their command, so an event of a command that opens
with a here-document can show no build although one stands on the line *after* the
here-document's closing word (`… EOF` then a linter or a test run); on the Node toolchain that
build takes one key per repository (`node_lock_keys`). These tests pin both halves on both
toolchains: the here-document alone takes no key although its text names build tools, and a build
beside it does.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.build_commands import needs_build_lock
from autonomous_agent.maven_reactor import WHOLE_TREE, lock_keys
from autonomous_agent.roles.sandbox import node_lock_keys

#: An interpreter's source that edits a file; its text names every build tool at a line's start.
EDIT = (
    "{cd}{interpreter} <<'EOF'\n"
    "p='test/unit/widget.test.js'\n"
    "s=open(p).read()\n"
    'old="""\n'
    "npm run test:unit\n"
    "npx tape test/unit\n"
    "mvn -q test\n"
    "yarn test\n"
    '"""\n'
    "assert s.count(old)==1\n"
    "open(p,'w').write(s.replace(old,''))\n"
    "EOF"
)
INTERPRETERS = ["python3 -", "python3", "node -", "node", "perl", "ruby -"]
DIRECTORIES = ["", "cd scratch/lib-alpha && ", "cd /workspace/scratch/lib-alpha && "]
#: A file writer's here-document.
WRITE = (
    "cd scratch/lib-alpha && cat > test/unit/widget.test.js <<'EOF'\n"
    "'use strict'\n"
    "// run with: npm test\n"
    "npm run test:unit\n"
    "EOF"
)


def _maven_workspace(tmp_path: Path) -> Path:
    (tmp_path / "pom.xml").write_text(
        "<project><modules><module>mod-a</module></modules></project>", encoding="utf-8"
    )
    (tmp_path / "mod-a").mkdir()
    (tmp_path / "mod-a" / "pom.xml").write_text("<project/>", encoding="utf-8")
    return tmp_path


@pytest.mark.parametrize("interpreter", INTERPRETERS)
@pytest.mark.parametrize("cd", DIRECTORIES)
def test_an_interpreter_heredoc_alone_takes_no_key_on_either_toolchain(
    tmp_path: Path, cd: str, interpreter: str
) -> None:
    command = EDIT.format(cd=cd, interpreter=interpreter)
    assert needs_build_lock(command) is False
    assert node_lock_keys(command, "/workspace") is None
    assert lock_keys(command, _maven_workspace(tmp_path), anchor="/workspace") is None


def test_a_file_writers_heredoc_alone_takes_no_key_on_either_toolchain(tmp_path: Path) -> None:
    assert needs_build_lock(WRITE) is False
    assert node_lock_keys(WRITE, "/workspace") is None
    assert lock_keys(WRITE, _maven_workspace(tmp_path), anchor="/workspace") is None


@pytest.mark.parametrize(
    ("tail", "key"),
    [
        ("\ntimeout 300 npx tape 'test/unit/**/*.test.js' > t.log 2>&1", "scratch/lib-alpha"),
        ("\nnpx standard src; timeout 850 npm run test:unit > t.log 2>&1", "scratch/lib-alpha"),
        ("\necho edited && npm test", "scratch/lib-alpha"),
        ("\ncd ../lib-beta && npm test", "scratch/lib-beta"),
    ],
)
def test_a_node_build_after_the_heredoc_takes_its_repository_key(tail: str, key: str) -> None:
    """The edit, the closing word, then a build."""
    command = EDIT.format(cd="cd /workspace/scratch/lib-alpha && ", interpreter="python3 -") + tail
    assert needs_build_lock(command) is True
    assert node_lock_keys(command, "/workspace") == frozenset({key})


def test_a_maven_build_after_the_heredoc_takes_its_key(tmp_path: Path) -> None:
    workspace = _maven_workspace(tmp_path)
    edit = EDIT.format(cd="", interpreter="python3 -")
    assert lock_keys(edit + "\nmvn -q -pl mod-a test", workspace) == frozenset({"mod-a"})
    assert lock_keys(edit + "\nmvn -q test", workspace) == frozenset({WHOLE_TREE})


def test_the_first_300_characters_of_such_a_command_name_no_build() -> None:
    """The build stands beyond what a lock event keeps, so the event reads as here-document-only."""
    command = EDIT.format(cd="cd /workspace/scratch/lib-alpha && ", interpreter="python3 -")
    command = command.replace("assert", "# " + "x" * 300 + "\nassert") + "\nnpm test"
    head = command[:300]
    assert "\nEOF" not in head and needs_build_lock(head) is False
    assert needs_build_lock(command) is True
