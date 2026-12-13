"""Builds and commands the rules read in full.

Five readings: the whole-filesystem search rule and the storage-mount rule read a
script of several lines command by command; a build backgrounded inside `eval`, or inside a script
file the same line writes and then runs, is a backgrounded build; a `cd` into a command
substitution before a build is unreadable (refused softly under a declared scope, the whole-tree
lock under any); an unreadable build line is read by the install rule and the parallel-build rule;
the body of a here-document fed to anything but a shell is not read as commands by the lock and the
background rule.
"""

from __future__ import annotations

import pytest

from autonomous_agent.build_commands import (
    CD_INTO_SUBSTITUTION,
    hidden_build_lines,
    is_background_command,
    needs_build_lock,
    unreadable_build,
    without_data_heredocs,
)
from autonomous_agent.guardrails.hooks import (
    PLAIN_BUILD_SENTENCE,
    efs_violation,
    find_violation,
    indirect_build_violation,
    install_violation,
    threads_violation,
)
from autonomous_agent.toolchain import MAVEN, NODE

MOUNT = "/mnt/store"
ROOT = "/workspace"


# --- 1. a line break ends a command for the search rule and the storage-mount rule ---------------


@pytest.mark.parametrize(
    "line",
    [
        "echo looking\nfind / -name 'lib-alpha*.jar'",
        "set -e\ncd /workspace\nfind /mnt -name '*.jar' | head",
    ],
)
def test_the_search_rule_reads_a_script_of_several_lines(line: str) -> None:
    why = find_violation(line, storage_root=MOUNT, workspace=ROOT)
    assert why is not None and "rule `find`" in why and f"find {ROOT}" in why


@pytest.mark.parametrize(
    "line",
    [
        "echo found\nfind . -name '*.jar'",
        "ls\nfind /workspace -name pom.xml",
        "echo 'a\nfind / -name x'",  # a quoted line break is text
        "find / -maxdepth 1\necho done",
    ],
)
def test_the_search_rule_keeps_ordinary_scripts(line: str) -> None:
    assert find_violation(line, storage_root=MOUNT, workspace=ROOT) is None


@pytest.mark.parametrize(
    "line",
    [
        f"echo copying\nmkdir -p {MOUNT}/runs/tree",
        f"cd /workspace\necho start\ncp -r svc-alpha {MOUNT}/runs/tree",
        f"echo cloning\ngit clone /srv/origin.git {MOUNT}/runs/clone",
    ],
)
def test_the_storage_mount_rule_reads_a_script_of_several_lines(line: str) -> None:
    why = efs_violation(line, efs_root=MOUNT, allowed=[f"{MOUNT}/shared"])
    assert why is not None and "rule `efs`" in why and "publish a patch" in why


@pytest.mark.parametrize(
    "line",
    [
        f"echo reading\ncp {MOUNT}/corpora/x/pom.xml .",
        f"echo ok\nmkdir -p {MOUNT}/shared/notes",
        f"echo 'first\nmkdir {MOUNT}/runs/x'",
        "echo a\nmkdir -p build/out",
    ],
)
def test_the_storage_mount_rule_keeps_ordinary_scripts(line: str) -> None:
    assert efs_violation(line, efs_root=MOUNT, allowed=[f"{MOUNT}/shared"]) is None


# --- 2. a build backgrounded inside `eval`, or inside a script the line writes and runs ----------


@pytest.mark.parametrize(
    "line",
    [
        "eval 'mvn -o test &'",
        'eval "nohup mvn -o test > /tmp/log 2>&1"',
        "cd svc-alpha && eval 'npm test &' ; echo started",
        "cat > run.sh <<'EOF'\nmvn -o -q test > /tmp/log 2>&1 &\nEOF\nbash run.sh",
        "cat > ./run.sh <<EOF\n#!/bin/sh\nnohup npm test\nEOF\nchmod +x run.sh && ./run.sh",
        "cat <<'EOF' > /tmp/go.sh\nsetsid mvn -o test\nEOF\nsh /tmp/go.sh",
        "tee run.sh <<'EOF'\nmvn test &\nEOF\n. run.sh",
        "cat > run.sh <<'EOF'\nmvn test &\nEOF\ntimeout 60 bash -x run.sh arg",
    ],
)
def test_a_build_backgrounded_out_of_sight_is_a_backgrounded_build(line: str) -> None:
    assert is_background_command(line), line


@pytest.mark.parametrize(
    "line",
    [
        "eval 'mvn -o test'",
        "eval 'sleep 5 &'",
        "echo \"eval 'mvn test &'\"",
        # Written and not run: a file's text.
        "cat > run.sh <<'EOF'\nmvn -o -q test &\nEOF\nchmod +x run.sh",
        # Written, and another file is run.
        "cat > run.sh <<'EOF'\nmvn test &\nEOF\nbash other.sh",
        # Run in the foreground, nothing detached inside.
        "cat > run.sh <<'EOF'\nmvn -o test\nEOF\nbash run.sh",
        "cat > notes.md <<'EOF'\nnohup mvn test &\nEOF\ncat notes.md",
    ],
)
def test_ordinary_eval_and_written_files_are_not_backgrounded_builds(line: str) -> None:
    assert not is_background_command(line), line


# --- 3. a `cd` into a command substitution before a build ----------------------------------------


@pytest.mark.parametrize(
    "line",
    [
        "cd $(git rev-parse --show-toplevel) && mvn -o -q test",
        'cd "$(dirname pom.xml)/svc-alpha" && mvn -o test',
        "cd `pwd`/svc-alpha && npm test",
        "(cd $(cat where.txt); mvn -o test)",
        "cd scratch/$(basename x) && mvn -o -pl svc-alpha test",
    ],
)
def test_a_cd_into_a_command_substitution_before_a_build_is_unreadable(line: str) -> None:
    through = unreadable_build(line)
    assert through is not None and through.startswith(CD_INTO_SUBSTITUTION), (line, through)
    assert needs_build_lock(line)
    why = indirect_build_violation(line, ["svc-alpha"], MAVEN)
    assert why is not None and PLAIN_BUILD_SENTENCE in why
    assert "name the directory itself in the `cd`" in why
    # Soft only under a declared scope: an undeclared one and the whole-run pass are not refused.
    assert indirect_build_violation(line, (), MAVEN) is None
    assert indirect_build_violation(line, None, MAVEN) is None


@pytest.mark.parametrize(
    "line",
    [
        "cd svc-alpha && mvn -o test",
        "cd $(git rev-parse --show-toplevel) && ls",
        "cd $(pwd) && cd /workspace/svc-alpha && mvn -o test",
        "(cd $(cat where.txt) && ls); mvn -o -pl svc-alpha test",
        'echo "$(date)" && cd svc-alpha && mvn -o test',
        "cd svc-alpha && mvn -o test -Dstamp=$(date +%s)",
        "cd '$(x)' && mvn -o test",
    ],
)
def test_a_readable_cd_stays_readable(line: str) -> None:
    assert unreadable_build(line) is None, line


# --- 4. an unreadable build line is read by the install rule and the parallel-build rule ---------


@pytest.mark.parametrize(
    ("line", "hidden"),
    [
        ("bash retry.sh 3 mvn -o -T 1C install", "mvn -o -T 1C install"),
        ("stdbuf -oL mvn -o deploy", "mvn -o deploy"),
        ("MVN=mvn; $MVN -T 2 install", "mvn -T 2 install"),
        ("find . -name pom.xml -execdir mvn install \\;", "mvn install ';'"),
        ("ls | parallel 'mvn -f {} install'", "mvn -f {} install"),
    ],
)
def test_the_install_rule_reads_an_unreadable_build_line(line: str, hidden: str) -> None:
    assert hidden_build_lines(line) == [hidden]
    why = install_violation(line, MAVEN)
    assert why is not None and "mvn -o … test" in why


def test_the_node_install_rule_reads_an_unreadable_build_line() -> None:
    why = install_violation("stdbuf -oL npm publish", NODE)
    assert why is not None and "npm run test:unit" in why


@pytest.mark.parametrize(
    "line",
    [
        "bash retry.sh 3 mvn -o -T 1C test",
        "stdbuf -oL mvn -o --threads 2 verify",
        "MVN=mvn; $MVN -T 2 test",
        "cd $D && mvn -o -T 1C test",
        "cd $(cat where.txt) && mvn -o -T 1C test",
    ],
)
def test_the_parallel_build_rule_reads_an_unreadable_build_line(line: str) -> None:
    assert install_violation(line, MAVEN) is None
    why = threads_violation(line, cwd=ROOT)
    assert why is not None and "rule `threads`" in why and "without `-T`" in why


@pytest.mark.parametrize(
    "line",
    [
        "bash retry.sh 3 mvn -o test",
        "bash retry.sh 3 mvn -o -T 1C -pl svc-alpha -amd test",
        "bash install.sh",
        "stdbuf -oL grep -r install .",
        "command -v mvn && echo install",
        "cd svc-alpha && mvn -o -T 1C test",
        "echo 'bash retry.sh mvn -T 1C install'",
    ],
)
def test_ordinary_lines_keep_their_install_and_parallel_verdicts(line: str) -> None:
    assert install_violation(line, MAVEN) is None, line
    assert threads_violation(line, cwd=ROOT) is None, line


# --- 5. a here-document fed to another writer or an interpreter is not commands ------------------


@pytest.mark.parametrize(
    "line",
    [
        "python3 - <<'EOF'\nmvn = 1\nnpm = [mvn]\nEOF",
        "python3 <<EOF\nnohup mvn test &\nEOF",
        "sed -n p <<'EOF' > notes.txt\nmvn -o test &\nEOF",
        "node <<'EOF'\nnpm run build &\nEOF",
        "while read name; do echo $name; done <<EOF\nmvn test &\nEOF",
    ],
)
def test_a_here_document_fed_to_no_shell_is_not_read_as_commands(line: str) -> None:
    assert not needs_build_lock(line), line
    assert not is_background_command(line), line
    assert "lines elided" in without_data_heredocs(line)


@pytest.mark.parametrize(
    "line",
    [
        "bash <<'EOF'\nmvn -o test &\nEOF",
        "sh -e <<EOF\nnohup npm test\nEOF",
        "sudo bash <<EOF\nmvn test &\nEOF",
        "env LANG=C bash <<'EOF'\nmvn test &\nEOF",
    ],
)
def test_a_here_document_fed_to_a_shell_is_still_a_script(line: str) -> None:
    assert needs_build_lock(line), line
    assert is_background_command(line), line
    assert without_data_heredocs(line) == line


def test_a_build_on_the_line_of_a_data_here_document_is_still_a_build() -> None:
    line = "python3 gen.py <<'EOF' && mvn -o -q test\nnpm = 1\nEOF"
    assert needs_build_lock(line)
    assert not is_background_command(line)
