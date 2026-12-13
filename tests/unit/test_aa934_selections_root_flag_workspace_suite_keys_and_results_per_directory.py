"""(a) A package manager's workspace-root flag takes no value - `pnpm -w test` runs the script
`test` at the root; (b) two workspaces of one directory are two suite keys; (c) a failed
preflight suite run counts when results were read under the directory it ran in, not anywhere
in the session; (d) the two settings comments say where an earlier run can be from; (e) a
hosted session's absolute work directory is stripped from a selection before two sessions'
selections are compared.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from autonomous_agent import config, run_durations
from autonomous_agent.build_commands import build_selection, is_node_install_command
from autonomous_agent.nodes.test_preflight import (
    _suite_key,
    counts_with_failures,
    result_directories,
)
from autonomous_agent.toolchain import MAVEN, NODE

CWD = "/workspace"


def _selection(line: str) -> str | None:
    return build_selection(f"cd /workspace/repo-a && {line}", CWD)


# --- (a) the workspace-root flag ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("pnpm -w test", "repo-a: npm test workspace-root"),
        ("pnpm -w run test:unit", "repo-a: npm run test:unit workspace-root"),
        ("pnpm --workspace-root test", "repo-a: npm test workspace-root"),
        ("pnpm -w exec jest", "repo-a: pnpm exec jest workspace-root"),
        ("pnpm -w test -- src/x.test.js", "repo-a: npm test workspace-root [narrowed]"),
        # Under the manager where the letter names a workspace it takes one.
        ("npm -w pkg-a test", "repo-a: npm test workspace=pkg-a"),
        ("npx -w pkg-a jest", "repo-a: npx jest workspace=pkg-a"),
    ],
)
def test_the_root_flag_takes_no_value_and_the_script_is_read(line: str, expected: str) -> None:
    assert _selection(line) == expected


def test_the_root_s_script_and_the_directory_s_are_two_selections() -> None:
    assert _selection("pnpm -w test") != _selection("pnpm test")
    assert _selection("pnpm test") == "repo-a: npm test"
    # An install at the root is no selection, and a publish there is one.
    assert _selection("pnpm -w install") is None
    assert _selection("pnpm -w add left-pad") is None
    assert is_node_install_command("cd repo-a && pnpm -w publish")
    assert not is_node_install_command("cd repo-a && pnpm -w test")


# --- (b) two workspaces of one directory ----------------------------------------------------------


def test_two_workspaces_of_one_directory_have_two_suite_keys() -> None:
    def key(line: str) -> str | None:
        return _suite_key(f"cd /workspace/repo-a && {line}", CWD)

    assert key("npm -w pkg-a test") == "repo-a workspace=pkg-a"
    assert key("npm -w pkg-b test") == "repo-a workspace=pkg-b"
    assert key("pnpm --filter pkg-a test") == "repo-a workspace=pkg-a"
    assert key("yarn workspace pkg-a test") == "repo-a workspace=pkg-a"
    assert key("npm test --workspaces") == "repo-a workspaces"
    assert key("pnpm -w test") == "repo-a workspace-root"
    # No workspace: the directory; a narrowed run is none.
    assert key("npm test") == "repo-a"
    assert key("npm -w pkg-a test -- src/x.test.js") is None


# --- (c) results per directory --------------------------------------------------------------------

SUITE_A = "cd /workspace/repo-a && npm test; echo rc=$?"
SUITE_B = "cd /workspace/scratch/repo-b && npm test; echo rc=$?"
MODULE = "cd /workspace; mvn -o -pl mod-a,mod-b test"


def test_a_failed_suite_run_counts_where_its_own_results_were_read() -> None:
    read = frozenset({"repo-a/test/results"})
    assert counts_with_failures(SUITE_A, CWD, None, read)
    assert not counts_with_failures(SUITE_B, CWD, None, read)
    # A whole-tree run counts on any result; a module list on a result of one of its modules.
    assert counts_with_failures("cd /workspace; mvn -o test", CWD, None, read)
    assert counts_with_failures(MODULE, CWD, None, frozenset({"mod-b/target/surefire-reports"}))
    assert not counts_with_failures(MODULE, CWD, None, frozenset({"mod-c/target/surefire-reports"}))
    # A line that ran two suites counts when each left results; a look-alike name is no match.
    both = f"{SUITE_A}; {SUITE_B}"
    assert not counts_with_failures(both, CWD, None, read)
    assert counts_with_failures(both, CWD, None, read | {"scratch/repo-b/reports"})
    assert not counts_with_failures(SUITE_A, CWD, None, frozenset({"repo-ab/test/results"}))
    # No results, and a caller that cannot tell where (a bool).
    assert not counts_with_failures(SUITE_A, CWD, None, frozenset())
    assert counts_with_failures(SUITE_B, CWD, None, True)
    assert not counts_with_failures(SUITE_B, CWD, None, False)


def test_the_result_directories_are_the_ones_of_reports_newer_than_the_start(
    tmp_path: Path,
) -> None:
    started = time.time() - 100
    new = tmp_path / "mod-a" / "target" / "surefire-reports" / "TEST-a.OneTest.xml"
    old = tmp_path / "mod-b" / "target" / "surefire-reports" / "TEST-b.TwoTest.xml"
    for report in (new, old):
        report.parent.mkdir(parents=True)
        report.write_text("<testsuite/>")
    os.utime(old, (started - 50, started - 50))

    assert result_directories(tmp_path, MAVEN, newer_than=started) == frozenset(
        {"mod-a/target/surefire-reports"}
    )
    junit = tmp_path / "scratch" / "repo-b" / "test" / "results" / "junit.xml"
    junit.parent.mkdir(parents=True, exist_ok=True)
    junit.write_text("<testsuites/>")
    found = result_directories(tmp_path, NODE, newer_than=started)
    assert found and all(d.startswith("scratch/repo-b") for d in found)
    assert result_directories(tmp_path / "nowhere", MAVEN, newer_than=None) == frozenset()


# --- (d) the comments -----------------------------------------------------------------------------


def test_the_settings_comments_say_where_an_earlier_run_can_be_from() -> None:
    source = Path(config.__file__).read_text(encoding="utf-8")
    said = source.count("earlier in the session or,\n")
    assert said == source.count("earlier in the session") == 2
    assert source.count("from the test preflight, in the run") == 2


# --- (e) a hosted session's work directory --------------------------------------------------------

WORK = "/home/agent/.cache/aa-work/aa-0123/child-S-1-1"


def test_a_hosted_session_s_work_directory_is_stripped_from_a_selection() -> None:
    normalise = run_durations.normalise_selection

    assert normalise(f"{WORK}: mvn -o test", WORK) == ".: mvn -o test"
    assert normalise(f"{WORK}/repo-a: npm test", WORK) == "repo-a: npm test"
    assert normalise(f"{WORK}/repo-a: npm test ; {WORK}: mvn -o test", f"{WORK}/") == (
        "repo-a: npm test ; .: mvn -o test"
    )
    # Another directory, a look-alike prefix and a relative selection are not stripped.
    assert normalise(f"{WORK}-2: mvn -o test", WORK) == f"{WORK}-2: mvn -o test"
    assert normalise("/tmp/x: npm test", WORK) == "/tmp/x: npm test"
    assert normalise("repo-a: npm test", WORK) == "repo-a: npm test"
    assert normalise("repo-a: npm test", "") == "repo-a: npm test"
    # So two sessions' selections of one build compare equal.
    other = "/home/agent/.cache/aa-work/aa-0123/role-integration-1"
    assert normalise(f"{WORK}: mvn -o test", WORK) == normalise(f"{other}: mvn -o test", other)


def test_the_work_directory_is_read_from_the_session_s_own_trace() -> None:
    events = [
        {"node": "tool", "phase": "attempt"},
        {"node": "container", "phase": "workspace_linked", "workspace": WORK, "cwd": WORK},
    ]
    assert run_durations.session_work_dir(events) == WORK
    assert run_durations.session_work_dir([{"node": "tool"}]) == ""
