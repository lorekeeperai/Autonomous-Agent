"""Every reader of a command line goes through the shared one.

The Node lock takes a key per build of the line; the background rule and the storage-mount rule find
a nested shell's script the way the build reader does, so `bash -lc '…'` and
`bash -o pipefail -c '…'` do not hide what they run; and the body of a here-document fed to a shell
is scanned as the script it is, so a quoted string that spans lines is one word.
"""

from __future__ import annotations

import inspect

from autonomous_agent import build_commands
from autonomous_agent.build_commands import (
    build_invocations,
    is_background_command,
    is_build_command,
)
from autonomous_agent.guardrails import hooks
from autonomous_agent.guardrails.hooks import (
    background_violation,
    efs_violation,
    scope_violation,
)
from autonomous_agent.maven_reactor import WHOLE_TREE
from autonomous_agent.roles.sandbox import node_lock_keys
from autonomous_agent.toolchain import MAVEN

ROOT = "/workspace"
STORE = "/mnt/store"


def test_every_node_build_of_a_line_takes_its_lock_key() -> None:
    line = "cd scratch/repo-a && npm test; cd ../repo-b && npm run test:unit"
    assert node_lock_keys(line, ROOT) == frozenset({"scratch/repo-a", "scratch/repo-b"})
    line = "npm --prefix scratch/repo-a test && npm --prefix scratch/repo-c/lib test"
    assert node_lock_keys(line, ROOT) == frozenset({"scratch/repo-a", "scratch/repo-c"})
    # One build over every clone among them is the whole estate.
    line = "cd scratch/repo-a && npm test; cd .. && npm test"
    assert WHOLE_TREE in (node_lock_keys(line, ROOT) or ())
    # A single build keeps its one key; a line without a build takes none.
    assert node_lock_keys("cd scratch/repo-a && npm test", ROOT) == frozenset({"scratch/repo-a"})
    assert node_lock_keys("npm test", ROOT) == frozenset({"."})
    assert node_lock_keys("grep npm package.json", ROOT) is None


def test_the_background_rule_reads_every_script_flag() -> None:
    for line in (
        "nohup bash -lc 'mvn -o -q test' > /tmp/log 2>&1 &",
        "bash -o pipefail -c 'mvn -o -q test | tee /tmp/log' &",
        "setsid sh -ec 'npm test'",
        # The rule reads a nested script's own `&`.
        "bash -c 'mvn -o -q test > /tmp/log 2>&1 &'",
        "bash -lc 'mvn -o -q test > /tmp/log 2>&1 &'",
    ):
        assert is_background_command(line), line
        assert background_violation(line) is not None, line
    for line in (
        "bash -lc 'mvn -o -q test'",
        "bash -o pipefail -c 'sleep 5 &'",
        "bash build.sh -c 'mvn test' &",
        "echo \"bash -lc 'mvn test &'\"",
    ):
        assert not is_background_command(line), line


def test_the_storage_mount_rule_reads_every_script_flag() -> None:
    def refused(line: str) -> str | None:
        return efs_violation(line, efs_root=STORE, allowed=[f"{STORE}/shared"])

    for line in (
        f"bash -lc 'mvn -o -q -Dmaven.repo.local={STORE}/repo test'",
        f"bash -o pipefail -c 'npm ci --cache {STORE}/cache | tail -5'",
        f"sh -ec 'cp -r target {STORE}/out'",
        f"bash -c 'cp -r target {STORE}/out'",
    ):
        why = refused(line)
        assert why is not None and "rule `efs`" in why, line
    for line in (
        f"bash -lc 'cp {STORE}/shared/a.txt .'",
        f"bash -lc 'cp notes.txt {STORE}/shared/notes.txt'",
        f"echo \"bash -lc 'cp -r target {STORE}/out'\"",
    ):
        assert refused(line) is None, line


def test_a_here_document_fed_to_a_shell_is_scanned_as_a_script() -> None:
    # A quoted string that spans lines is one word of its command, not a build.
    line = "bash <<'EOF'\ngit commit -m \"first line\n; mvn test\"\nEOF"
    assert not is_build_command(line)
    line = "sh -e <<EOF\necho 'step one\nnpm test\nstep three'\nEOF"
    assert not is_build_command(line)
    # A build of the script is one, with the directory the script had reached.
    line = "bash <<'EOF'\ncd svc-alpha\nmvn -o -q \\\n  test\nEOF\necho done"
    assert build_invocations(line, ROOT) == [("svc-alpha", "mvn", ["-o", "-q", "test"])]
    why = scope_violation("bash <<EOF\nmvn -o -q test\nEOF", ["svc-alpha/"], MAVEN, cwd=ROOT)
    assert why is not None and "whole tree" in why
    # A script whose quotes do not balance is read line by line, as a file's text is.
    line = "bash <<'EOF'\necho \"open\nmvn -o -q -pl svc-alpha test\nEOF"
    assert build_invocations(line, ROOT) == [(".", "mvn", ["-o", "-q", "-pl", "svc-alpha", "test"])]
    # A file's text stays line by line: the apostrophe does not reach past its line.
    line = "cat > notes.txt <<EOF\nit's a note\nEOF\nmvn -o -q test"
    assert build_invocations(line, ROOT) == [(".", "mvn", ["-o", "-q", "test"])]


def test_no_private_nested_shell_reader_remains() -> None:
    for function in (
        build_commands._runs_build,
        build_commands.is_background_command,
        hooks.efs_violation,
    ):
        source = inspect.getsource(function)
        assert '"-c"' not in source, function.__name__
    assert "shell_script_of" in inspect.getsource(build_commands._runs_build)
    assert "shell_script_of" in inspect.getsource(hooks.efs_violation)
    assert "build_invocations" in inspect.getsource(node_lock_keys)
