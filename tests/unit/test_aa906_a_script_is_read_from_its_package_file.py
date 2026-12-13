"""Three readings of a build or test selection.

(a) A package file readable from the working directory says what a word after the manager is: a
script of the package or a binary, and - by what the script runs - a test run or not. A script
only *named* like a test (`pretest`, `test:lint`) is no suite run in the preflight's suite
seconds; `yarn <binary>` is not read as a script. Without a readable file the name decides.
(b) `yarn workspace <pkg> <script>` keeps the workspace and the script. (c) A build
joined with a search rooted at a directory the caller names as filesystem-wide (the storage
mount, a directory above the workspace) has no selection.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from autonomous_agent.build_commands import (
    SELECTION_NARROWED,
    build_selection,
    is_build_command,
    needs_build_lock,
    runs_filesystem_wide_search,
    script_runs_tests,
)
from autonomous_agent.guardrails.hooks import DEFAULT_EFS_ROOT, find_violation
from autonomous_agent.nodes.test_preflight import (
    PreflightReport,
    TestPreflight,
    suite_seconds,
)
from autonomous_agent.package_scripts import scripts_reader
from autonomous_agent.roles.sandbox import BuildLockedSandbox, locked_sandbox
from autonomous_agent.toolchain import NODE
from tests.unit.test_aa855_a_hung_call_ends_early import _Scripted, _shell
from tests.unit.test_aa880_a_selection_is_one_whatever_runs_it import _call, _ShellingAgent
from tests.unit.test_build_lock import _ledger
from tests.unit.test_test_preflight_runner import _run

CWD = "/workspace"
SCRIPTS = {
    "test": "npm run test:unit",
    "test:unit": "jest --ci --testPathPattern unit",
    "test:lint": "eslint test/",
    "lint:test": "eslint --ext .test.js .",
    "pretest": "npm run lint",
    "lint": "eslint .",
    "test:int": "cross-env NODE_ENV=test nyc mocha 'test/int/**/*.js'",
    "test:node": "node --test test/",
    "build": "tsc -p .",
}


def _package(root: Path, directory: str, scripts: dict[str, str] | None = None) -> None:
    where = root / directory
    where.mkdir(parents=True, exist_ok=True)
    body: dict[str, Any] = {"name": "pkg-x", "scripts": SCRIPTS if scripts is None else scripts}
    (where / "package.json").write_text(json.dumps(body), encoding="utf-8")


def _in(directory: str, line: str, **kw: Any) -> str | None:
    return build_selection(f"cd {directory} && {line}", CWD, **kw)


# --- (a) a script or a binary, a test run or not ---------------------------------------------------


def test_a_script_runs_tests_by_what_it_runs_not_by_its_name() -> None:
    for name in ("test", "test:unit", "test:int", "test:node"):
        assert script_runs_tests(SCRIPTS, name) is True, name
    for name in ("test:lint", "lint:test", "pretest", "lint", "build"):
        assert script_runs_tests(SCRIPTS, name) is False, name
    # A script the file does not hold is not judged; a script that runs itself ends.
    assert script_runs_tests(SCRIPTS, "missing") is None
    assert script_runs_tests({"a": "npm run b", "b": "yarn a"}, "a") is False


def test_the_package_file_is_read_from_the_working_directory(tmp_path: Path) -> None:
    _package(tmp_path, "repo-a")
    (tmp_path / "repo-b").mkdir()
    (tmp_path / "repo-c").mkdir()
    (tmp_path / "repo-c" / "package.json").write_text("{not json", encoding="utf-8")
    read = scripts_reader(tmp_path, CWD)
    assert read is not None
    assert read("repo-a") == SCRIPTS
    # A directory the command names by its container path is the same directory.
    assert read("/workspace/repo-a") == SCRIPTS
    # No file, a broken file, a directory outside the workspace: not readable, never raises.
    assert read("repo-b") is None and read("repo-c") is None and read("/opt/x") is None
    assert read("../outside") is None
    assert scripts_reader(None, CWD) is None


def test_a_managers_binary_is_not_read_as_a_script(tmp_path: Path) -> None:
    _package(tmp_path, "repo-a")
    scripts = scripts_reader(tmp_path, CWD)
    # `jest` is no script of the package: the manager runs the binary.
    assert _in("repo-a", "yarn jest", scripts=scripts) == "repo-a: yarn jest"
    assert _in("repo-a", "yarn jest test/a.test.js", scripts=scripts) == (
        f"repo-a: yarn jest {SELECTION_NARROWED}"
    )
    assert _in("repo-a", "pnpm eslint .", scripts=scripts) == (
        f"repo-a: pnpm eslint {SELECTION_NARROWED}"
    )
    # A script of the package is one selection whichever manager runs it.
    assert _in("repo-a", "yarn test:unit", scripts=scripts) == "repo-a: npm run test:unit"
    assert _in("repo-a", "pnpm lint", scripts=scripts) == "repo-a: npm run lint"
    # Without a readable file - no reader, or a directory without one - the name's reading.
    assert _in("repo-a", "yarn jest") == "repo-a: npm run jest"
    assert _in("repo-b", "yarn jest", scripts=scripts) == "repo-b: npm run jest"


def test_a_script_named_like_a_test_is_no_suite_run(tmp_path: Path) -> None:
    _package(tmp_path, "repo-a")
    _package(tmp_path, "repo-b", {"test": "tape 'test/**/*.js'"})
    scripts = scripts_reader(tmp_path, CWD)
    session = [
        *_call(1, "cd /workspace/repo-a && npm run pretest", 20.0),
        *_call(2, "cd /workspace/repo-a && yarn test:lint", 31.0),
        *_call(3, "cd /workspace/repo-a && yarn lint:test", 33.0),
        *_call(4, "cd /workspace/repo-a && npm test", 96.4),
        *_call(5, "cd /workspace/repo-b && npm test", 12.0),
        *_call(6, "cd /workspace/repo-a && yarn jest", 50.0),
        *_call(7, "cd /workspace/repo-z && npm run test:lint", 7.0),
    ]
    # The lint scripts are not the suite; a binary that is a test runner still is, and a
    # directory whose file cannot be read keeps the name's reading.
    assert suite_seconds(session, scripts=scripts) == {
        "repo-a": 96.4,
        "repo-b": 12.0,
        "repo-z": 7.0,
    }
    # Without the file the name decides.
    assert suite_seconds(session[:6]) == {"repo-a": 33.0}
    assert suite_seconds(session[:2]) == {"repo-a": 20.0}
    assert suite_seconds(session[:2], scripts=scripts) == {}


def test_the_preflight_reads_the_workspaces_package_files(tmp_path: Path) -> None:
    ledger, workspace = _run(tmp_path)
    _package(Path(workspace), "repo-a")
    session = [
        *_call(1, "cd /workspace/repo-a && yarn test:lint", 200.0, exit_code=0),
        *_call(2, "cd /workspace/repo-a && yarn test:unit", 96.4, exit_code=0),
    ]
    report = PreflightReport(command="yarn test:unit", tests_passed=2, tests_failed=0)
    agent = _ShellingAgent(ledger, session, report=report, workspace=workspace, cases={"ok": ""})
    baseline = asyncio.run(TestPreflight(agent, ledger).result())
    assert baseline is not None and baseline.suite_s == {"repo-a": 96.4}


def test_the_shell_reads_the_package_file_beside_its_lock(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, "developer[S-1]")
    workspace = tmp_path / "ws"
    _package(workspace, "repo-a")
    inner = _Scripted(40.0, 40.0)
    wrapper = locked_sandbox(
        inner,
        ledger=ledger,
        role="developer[S-1]",
        workspace=workspace,
        toolchain=NODE,
        repeat_multiple=4.0,
        repeat_floor_s=300.0,
    )
    wrapper.clock = lambda: inner.now
    assert isinstance(wrapper, BuildLockedSandbox)

    async def scenario() -> None:
        await _shell(wrapper, "cd /workspace/repo-a && yarn jest", 900)
        await _shell(wrapper, "cd /workspace/repo-a && yarn test:unit", 900)

    asyncio.run(scenario())
    assert sorted(wrapper.completed) == ["repo-a: npm run test:unit", "repo-a: yarn jest"]


# --- (b) a workspace's script ------------------------------------------------------------------------


def test_two_workspaces_scripts_are_two_selections() -> None:
    one = _in("repo-a", "yarn workspace pkg-a test")
    assert one == "repo-a: yarn workspace pkg-a test"
    assert _in("repo-a", "yarn workspace pkg-b test") == "repo-a: yarn workspace pkg-b test"
    assert _in("repo-a", "yarn workspace pkg-a build") == "repo-a: yarn workspace pkg-a build"
    # `run` before the script is the same run; what follows the script narrows it.
    assert _in("repo-a", "yarn workspace pkg-a run test > /tmp/l 2>&1") == one
    assert _in("repo-a", "yarn workspace pkg-a test test/a.test.js") == (
        f"repo-a: yarn workspace pkg-a test {SELECTION_NARROWED}"
    )
    # A workspace's install has no selection; the bare subcommand is the manager's own.
    assert _in("repo-a", "yarn workspace pkg-a install") is None
    assert _in("repo-a", "yarn workspace pkg-a add left-pad") is None
    assert _in("repo-a", "yarn workspace") == "repo-a: yarn workspace"
    assert _in("repo-a", "yarn workspaces foreach run test") == (
        "repo-a: yarn workspaces foreach run test"
    )
    assert _in("repo-a", "yarn workspaces foreach run build") != (
        _in("repo-a", "yarn workspaces foreach run test")
    )
    assert _in("repo-a", "yarn workspaces list") == f"repo-a: yarn workspaces {SELECTION_NARROWED}"
    # The suite seconds count a workspace's test script under its directory, with the
    # workspace's word, so two workspaces are two keys.
    session = _call(1, "cd /workspace/repo-a && yarn workspace pkg-a test", 30.0)
    assert suite_seconds(session) == {"repo-a workspace=pkg-a": 30.0}


# --- (c) a search rooted where the caller says the filesystem is wide ----------------------------


def test_a_search_at_a_named_root_or_above_it_leaves_no_selection() -> None:
    roots = ("/mnt/store", "/home/agent/work")
    for line in (
        "mvn -o -pl mod-a test; find /mnt/store -name '*.jar'",
        "mvn -o -pl mod-a test; find /mnt -name '*.jar'",
        "npm test; find /home/agent/work -name x",
        "npm test; find /home -type d -name node_modules",
        "npm test; find /home/agent/work/ / -name x",
    ):
        assert runs_filesystem_wide_search(line, roots), line
        assert build_selection(line, CWD, search_roots=roots) is None, line
        assert is_build_command(line) and needs_build_lock(line, cwd=CWD), line
    for line in (
        "mvn -o -pl mod-a test; find /mnt/store/run-1/shared -name '*.md'",
        "mvn -o -pl mod-a test; find /mnt/storeroom -name x",
        "mvn -o -pl mod-a test; find /mnt/store -maxdepth 1",
        "npm test; find /home/agent/work/child-1 -name x",
        "npm test; find . -name x",
    ):
        assert not runs_filesystem_wide_search(line, roots), line
        assert build_selection(line, CWD, search_roots=roots) is not None, line
    # Without the caller's roots only `/` is filesystem-wide.
    line = "mvn -o -pl mod-a test; find /mnt/store -name '*.jar'"
    assert not runs_filesystem_wide_search(line)
    assert build_selection(line, CWD) is not None


def test_the_shell_is_told_the_guards_mount_and_adds_the_directory_above(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, "developer[S-1]")
    inner = _Scripted(1.0)
    inner.working_dir = "/home/agent/work/child-1"
    wrapper = locked_sandbox(
        inner,
        ledger=ledger,
        role="developer[S-1]",
        repeat_multiple=4.0,
        repeat_floor_s=300.0,
        search_roots=(DEFAULT_EFS_ROOT,),
    )
    build = "mvn -o -pl mod-a test"
    assert wrapper._selection(build) is not None
    assert wrapper._selection(f"{build}; find {DEFAULT_EFS_ROOT} -name x") is None
    assert wrapper._selection(f"{build}; find /home/agent -name x") is None
    assert wrapper._selection(f"{build}; find /home/agent/work/child-1/mod-a -name x") is not None
    # The same line the guard's `find` rule refuses is the one with no selection.
    assert find_violation(
        f"{build}; find {DEFAULT_EFS_ROOT} -name x", storage_root=DEFAULT_EFS_ROOT, workspace="."
    )
    # A sandbox told no roots reads only `/` as filesystem-wide.
    plain = locked_sandbox(
        inner, ledger=ledger, role="developer[S-1]", repeat_multiple=4.0, repeat_floor_s=300.0
    )
    assert plain._selection(f"{build}; find {DEFAULT_EFS_ROOT} -name x") is not None
