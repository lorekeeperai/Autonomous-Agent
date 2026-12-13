"""Lock and reader details.

- An absolute `cd` in container paths is mapped before the lock reads it, so the build is keyed by
  its module and not as the whole tree.
- A module list after `cd <module>` is keyed relative to the directory, not as written.
- The body of a here-document that is a file's text is not a command to the lock.
- The refusal record's here-document elision, the root-link rule and the clone rule use the shared
  reader: a quoted separator does not hide the feeder, and a `cd` ends at its subshell's close.
- The shared reader's module docstring names the current source of the Node lock key.
"""

from __future__ import annotations

import inspect
from pathlib import Path

from autonomous_agent import build_commands
from autonomous_agent.build_commands import (
    HEREDOC_DATA_COMMANDS,
    HEREDOC_ELIDED,
    elide_heredocs,
    needs_build_lock,
)
from autonomous_agent.guardrails.hooks import clone_violation, root_link_violation
from autonomous_agent.maven_reactor import WHOLE_TREE, lock_keys
from autonomous_agent.roles import sandbox
from autonomous_agent.roles.sandbox import node_lock_keys
from tests.unit.test_maven_reactor import write_fixture_reactor

ANCHOR = "/workspace"
ESTATE = "/srv/estate"


def _nested_reactor(tmp_path: Path) -> Path:
    """The fixture reactor with `a/inner` as one more module of the root."""
    workspace = write_fixture_reactor(tmp_path / "ws")
    root = workspace / "pom.xml"
    root.write_text(
        root.read_text(encoding="utf-8").replace(
            "<module>c</module>", "<module>c</module>\n    <module>a/inner</module>"
        ),
        encoding="utf-8",
    )
    (workspace / "a" / "inner").mkdir()
    (workspace / "a" / "inner" / "pom.xml").write_text(
        (workspace / "c" / "pom.xml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    return workspace


def test_an_absolute_cd_in_container_paths_is_mapped_for_the_lock(tmp_path: Path) -> None:
    workspace = write_fixture_reactor(tmp_path / "ws")
    line = "cd /workspace/a && mvn -o -q test"
    # Read against the lock file's (host) directory alone, the container path is nowhere.
    assert lock_keys(line, workspace) == {WHOLE_TREE}
    assert lock_keys(line, workspace, anchor=ANCHOR) == {"a"}
    assert lock_keys("mvn -o -q -f /workspace/b/pom.xml test", workspace, anchor=ANCHOR) == {"b"}
    assert lock_keys("cd /workspace && mvn -o -q -pl c test", workspace, anchor=ANCHOR) == {"c"}
    # The host path still reads, the root stays the tree, another tree is not a module.
    assert lock_keys(f"cd {workspace}/b && mvn -o -q test", workspace, anchor=ANCHOR) == {"b"}
    assert lock_keys("cd /workspace && mvn -o -q test", workspace, anchor=ANCHOR) == {WHOLE_TREE}
    assert lock_keys("cd /elsewhere/a && mvn -o -q test", workspace, anchor=ANCHOR) == {WHOLE_TREE}
    # The sandbox hands the lock its working directory.
    assert "anchor=self.working_dir" in inspect.getsource(sandbox.BuildLockedSandbox)


def test_a_module_list_after_a_cd_is_keyed_relative_to_the_directory(tmp_path: Path) -> None:
    workspace = _nested_reactor(tmp_path)
    assert lock_keys("cd a && mvn -o -q -pl inner test", workspace) == {"a/inner"}
    assert lock_keys(
        "cd /workspace/a && mvn -o -q -pl ./inner/ test", workspace, anchor=ANCHOR
    ) == {"a/inner"}
    assert lock_keys("cd a && mvn -o -q -f inner/pom.xml test", workspace) == {"a/inner"}
    assert lock_keys("cd a/inner && mvn -o -q -pl ../../b test", workspace) == {"b"}
    # An artifact id is the reactor's whatever the directory; at the root the list is as written.
    assert lock_keys("cd a && mvn -o -q -pl :b test", workspace) == {"b"}
    assert lock_keys("mvn -o -q -pl a,b test", workspace) == {"a", "b"}
    assert lock_keys("mvn -o -q -pl b -am test", workspace) == {"b", "a", "common"}
    # A list that reaches above the root is the tree; from a directory the reader cannot place
    # it is kept as written.
    assert lock_keys("cd /elsewhere/a && mvn -o -q -pl inner test", workspace) == {"inner"}
    assert lock_keys("cd a && mvn -o -q -pl ../../b test", workspace) == {WHOLE_TREE}


def test_a_data_here_document_body_is_not_a_command_to_the_lock(tmp_path: Path) -> None:
    workspace = write_fixture_reactor(tmp_path / "ws")
    notes = "cat > notes.txt <<'EOF'\nmvn -o -q test runs the suite\nnpm test is the other one\nEOF"
    assert not needs_build_lock(notes)
    assert lock_keys(notes, workspace) is None
    assert node_lock_keys(notes, workspace) is None
    # What follows the terminator is a command; a shell's here-document is a script.
    after = notes + "\nmvn -o -q -pl a test"
    assert needs_build_lock(after)
    assert lock_keys(after, workspace) == {"a"}
    script = "bash <<'EOF'\nmvn -o -q -pl b test\nEOF"
    assert needs_build_lock(script)
    assert lock_keys(script, workspace) == {"b"}
    assert node_lock_keys(
        "tee log.txt <<EOF\nnpm test\nEOF\ncd scratch/repo-a && npm test", "."
    ) == {"scratch/repo-a"}


def test_the_elision_finds_the_feeder_with_the_shared_reader() -> None:
    elided = HEREDOC_ELIDED.format(lines=1)
    for opening in (
        'cat > "a;b.txt" <<EOF',
        "tee 'notes (draft).txt' <<EOF",
        'echo "x | y" && cat > out.txt <<EOF',
        "cd docs && cat > page.md <<EOF",
    ):
        line = f"{opening}\nmvn test\nEOF"
        assert elide_heredocs(line, only_for=HEREDOC_DATA_COMMANDS) == f"{opening}\n{elided}\nEOF"
    # A script's body, and a quoted mention of a file writer before a shell, stay.
    for line in ("bash <<EOF\nmvn test\nEOF", 'echo "cat; tee" && bash <<EOF\nmvn test\nEOF'):
        assert elide_heredocs(line, only_for=HEREDOC_DATA_COMMANDS) == line
    assert "_SIMPLE_COMMAND_SPLIT.split" not in inspect.getsource(elide_heredocs)


def test_the_root_link_rule_ends_a_cd_at_its_subshell_s_close() -> None:
    scope = ["scratch/repo-a/"]
    for line in (
        "(cd scratch && ls); ln -s scratch/repo-a repo-a",
        "bash -c 'cd scratch/repo-a && ls'; ln -s scratch/repo-a repo-a",
        'here="$(cd scratch && pwd)"; ln -s scratch/repo-a repo-a',
        "bash -c 'ln -s scratch/repo-a repo-a'",
    ):
        why = root_link_violation(line, scope, cwd=ANCHOR)
        assert why is not None and "`repo-a`" in why and "cd scratch/<repo>" in why, line
    for line in (
        "cd scratch/repo-a && ln -s ../repo-b/lib lib",
        "(cd scratch/repo-a && ln -s ../repo-b/lib lib)",
        "(cd /tmp && ln -s /workspace/scratch/repo-a repo-a)",
        'echo "ln -s scratch/repo-a repo-a"',
    ):
        assert root_link_violation(line, scope, cwd=ANCHOR) is None, line


def test_the_clone_rule_ends_a_cd_at_its_subshell_s_close() -> None:
    clone = f"git clone {ESTATE}/repo-b.git scratch/repo-b"
    for line in (
        clone,
        f"(cd /tmp && ls); {clone}",
        f"bash -c 'cd scratch && ls'; {clone}",
        f'echo "git clone https://example.invalid/x.git"; {clone}',
    ):
        assert clone_violation(line, estate_source=ESTATE, cwd=ANCHOR) is None, line
    for line in (
        f"cd scratch && {clone}",
        f"(cd scratch && {clone})",
        f"bash -c 'cd scratch && {clone}'",
        "bash -c 'git clone https://example.invalid/repo-b.git scratch/repo-b'",
    ):
        why = clone_violation(line, estate_source=ESTATE, cwd=ANCHOR)
        assert why is not None and f"`git clone {ESTATE}/repo-b.git scratch/repo-b`" in why, line


def test_the_three_readers_share_one_walk_of_the_line() -> None:
    for reader in (build_commands.build_invocations, root_link_violation, clone_violation):
        source = inspect.getsource(reader)
        assert "commands_in_place(" in source, reader.__name__
        assert '== "cd"' not in source, reader.__name__


def test_the_module_docstring_names_the_current_source_of_the_node_lock_key() -> None:
    doc = inspect.getdoc(build_commands) or ""
    assert "`build_invocations`" in doc
    sentence = next(part for part in doc.split(". ") if "Node lock key" in part)
    assert "build_invocations" in sentence and "build_scope_dir" not in sentence
