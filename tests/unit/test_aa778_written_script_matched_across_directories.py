"""A script written in one directory and run from another, or written by a relative path and run
by an absolute one, is matched to its text.

`with_written_scripts` matches a written script to the words that run it by the file, not by the
spelling: `cd lib-alpha && cat > run.sh <<EOF … EOF` then `cd .. && bash lib-alpha/run.sh` runs
the written script, while `cat > run.sh …` then `cd lib-beta && bash run.sh` runs another file of
the same name. Both sides are placed in the directory the line had reached (each `cd`
moving it, a subshell's `cd` ending with it), and - where the reader knows the directory the
shell starts in (`cwd`: the build lock's readers) - an absolute spelling is the same file.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.build_commands import (
    is_background_command,
    is_install_command,
    needs_build_lock,
    with_written_scripts,
    without_data_heredocs,
)
from autonomous_agent.maven_reactor import WHOLE_TREE, lock_keys
from autonomous_agent.roles.sandbox import node_lock_keys

HEREDOC = "cat > {file} <<'EOF'\n#!/bin/sh\n{body}\nEOF"

#: (the line, what makes the two spellings one file) - no start directory is needed for any.
ACROSS_DIRECTORIES = [
    # written inside a directory, run from its parent
    "cd lib-alpha && " + HEREDOC + "\ncd .. && bash lib-alpha/run.sh",
    # written from the parent, run inside the directory
    HEREDOC.replace("{file}", "lib-alpha/{file}") + "\ncd lib-alpha && ./run.sh",
    # two directory changes that end where the write was
    "cd lib-alpha && " + HEREDOC + "\ncd ../lib-beta && npm ls; cd ../lib-alpha && sh run.sh",
    # a subshell's directory ends with it
    "(cd lib-alpha && " + HEREDOC + "\n)\nbash lib-alpha/run.sh",
    # an absolute directory change, then the absolute spelling
    "cd /workspace/lib-alpha && " + HEREDOC + "\nbash /workspace/lib-alpha/run.sh",
    # the absolute spelling first, then a directory change and the relative one
    HEREDOC.replace("{file}", "/workspace/lib-alpha/{file}")
    + "\ncd /workspace/lib-alpha && . ./run.sh",
    # written by `echo`
    "cd lib-alpha && echo '{body}' > {file}; cd ..; sh lib-alpha/run.sh",
    # written by `tee`
    "cd lib-alpha && tee {file} <<EOF >/dev/null\n{body}\nEOF\ncd ..; bash lib-alpha/run.sh",
]


@pytest.mark.parametrize("line", ACROSS_DIRECTORIES)
def test_a_script_run_from_another_directory_is_read_where_it_is_run(line: str) -> None:
    command = line.format(file="run.sh", body="npm test")
    assert needs_build_lock(command) is True
    read = without_data_heredocs(command)
    assert "( " in read and "npm test\n)" in read
    install = line.format(file="run.sh", body="mvn -q install")
    assert is_install_command(without_data_heredocs(install)) is True


def test_the_same_spelling_in_one_directory_still_matches() -> None:
    command = "cd lib-alpha && " + HEREDOC.format(file="run.sh", body="npm test") + "\nbash run.sh"
    assert needs_build_lock(command) is True
    assert node_lock_keys(command, "/workspace") == frozenset({"lib-alpha"})


@pytest.mark.parametrize(
    "line",
    [
        # another file of the same name, in another directory
        HEREDOC + "\ncd lib-beta && bash run.sh",
        "cd lib-alpha && " + HEREDOC + "\ncd ../lib-beta && ./run.sh",
        "cd lib-alpha && " + HEREDOC + "\ncd .. && bash run.sh",
        "(cd lib-alpha && " + HEREDOC + "\n)\nbash run.sh",
        # an absolute file elsewhere
        "cd /workspace/lib-alpha && " + HEREDOC + "\nbash /opt/tools/run.sh",
        "echo '{body}' > {file}; cd lib-beta; sh run.sh",
    ],
)
def test_an_unrelated_file_of_the_same_name_elsewhere_is_not_the_written_one(line: str) -> None:
    command = line.format(file="run.sh", body="npm test")
    assert needs_build_lock(command) is False
    assert "npm test\n)" not in without_data_heredocs(command)
    assert node_lock_keys(command, "/workspace") is None


RELATIVE_THEN_ABSOLUTE = HEREDOC.format(file="run.sh", body="{body}") + "\nbash /workspace/run.sh"
ABSOLUTE_THEN_RELATIVE = (
    HEREDOC.format(file="/workspace/lib-alpha/run.sh", body="{body}")
    + "\ncd lib-alpha && timeout 600 ./run.sh"
)


@pytest.mark.parametrize("line", [RELATIVE_THEN_ABSOLUTE, ABSOLUTE_THEN_RELATIVE])
def test_the_two_spellings_of_one_path_match_where_the_start_directory_is_known(line: str) -> None:
    command = line.format(body="npm test")
    assert needs_build_lock(command, cwd="/workspace") is True
    assert "npm test\n)" in without_data_heredocs(command, cwd="/workspace")
    assert "npm test\n)" in with_written_scripts(command, cwd="/workspace")
    # Another start directory: the absolute path is another file.
    assert needs_build_lock(command, cwd="/srv/other") is False
    # No start directory known: the two spellings stay two files.
    assert needs_build_lock(command) is False


def test_the_node_lock_reads_the_script_from_its_start_directory() -> None:
    assert node_lock_keys(RELATIVE_THEN_ABSOLUTE.format(body="npm test"), "/workspace") == (
        frozenset({"."})
    )
    assert node_lock_keys(ABSOLUTE_THEN_RELATIVE.format(body="npm test"), "/workspace") == (
        frozenset({"lib-alpha"})
    )
    # The key is where the script runs, not where it was written.
    command = (
        "cd /workspace/scratch/lib-alpha && "
        + HEREDOC.format(file="run.sh", body="npm test")
        + "\ncd /workspace/scratch/lib-beta && bash ../lib-alpha/run.sh"
    )
    assert node_lock_keys(command, "/workspace") == frozenset({"scratch/lib-beta"})
    assert node_lock_keys(RELATIVE_THEN_ABSOLUTE.format(body="npm test"), "/srv/other") is None


def test_the_maven_lock_reads_the_script_from_its_anchor(tmp_path: Path) -> None:
    (tmp_path / "pom.xml").write_text(
        "<project><modules><module>mod-a</module></modules></project>", encoding="utf-8"
    )
    (tmp_path / "mod-a").mkdir()
    (tmp_path / "mod-a" / "pom.xml").write_text("<project/>", encoding="utf-8")
    command = RELATIVE_THEN_ABSOLUTE.format(body="mvn -q test")
    assert lock_keys(command, tmp_path, anchor="/workspace") == frozenset({WHOLE_TREE})
    scoped = RELATIVE_THEN_ABSOLUTE.format(body="mvn -q -pl mod-a test")
    assert lock_keys(scoped, tmp_path, anchor="/workspace") == frozenset({"mod-a"})
    assert lock_keys(command, tmp_path, anchor="/srv/other") is None
    # Without an anchor the workspace's own path is the start directory.
    own = HEREDOC.format(file="run.sh", body="mvn -q test") + f"\nbash {tmp_path}/run.sh"
    assert lock_keys(own, tmp_path) == frozenset({WHOLE_TREE})


def test_a_detached_build_in_a_script_run_from_another_directory_is_a_background_build() -> None:
    command = (
        "cd lib-alpha && "
        + HEREDOC.format(file="run.sh", body="nohup mvn -q test > build.log 2>&1 &")
        + "\ncd .. && bash lib-alpha/run.sh"
    )
    assert is_background_command(command) is True


def test_a_directory_no_reader_can_place_matches_only_itself() -> None:
    """`cd "$DIR"`: the same spelling after it is the same file; a path from outside is not."""
    same = 'cd "$DIR" && ' + HEREDOC.format(file="run.sh", body="npm test") + "\nbash run.sh"
    assert "npm test\n)" in without_data_heredocs(same)
    other = (
        'cd "$DIR" && '
        + HEREDOC.format(file="run.sh", body="npm test")
        + "\ncd /workspace && bash run.sh"
    )
    assert "npm test\n)" not in without_data_heredocs(other, cwd="/workspace")


def test_a_line_that_writes_no_script_is_returned_identical() -> None:
    for command in (
        "cd lib-alpha && npm test > test.log 2>&1",
        "cd /workspace/lib-alpha && bash run.sh > run.log",
    ):
        assert with_written_scripts(command, cwd="/workspace") == command
        assert without_data_heredocs(command, cwd="/workspace") == command
