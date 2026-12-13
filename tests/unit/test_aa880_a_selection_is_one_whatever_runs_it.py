"""Three facts around the bound a selection's earlier run gives a build or test call.

1. A package script is one selection whichever package manager runs it (`yarn run X`, `yarn X`,
   `npm run X`, `pnpm run X`, `pnpm X`; `npm test` = `npm run test` = `yarn test`), so a session
   that switches manager keeps the bound its earlier run of the script gave.
2. The test preflight records how long the suite run itself took (`suite_s`, per directory), read
   from the shell results the harness timed - not the whole session's `elapsed_s`.
3. A line that joins a build with a filesystem-wide search has no selection: its duration is the
   search's. It is still a build to the lock.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from autonomous_agent.activity import log_audit_event
from autonomous_agent.build_commands import (
    SELECTION_NARROWED,
    build_selection,
    is_build_command,
    needs_build_lock,
    runs_filesystem_wide_search,
)
from autonomous_agent.harness.flow_facts import NO_SUITE_SECONDS, _test_preflight
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.test_preflight import (
    BASELINE_KEY,
    BASELINE_PAGE,
    PHASE_DONE,
    TEST_PREFLIGHT_LABEL,
    TEST_PREFLIGHT_NODE,
    Baseline,
    PreflightReport,
    TestPreflight,
    baseline_page,
    suite_seconds,
)
from tests.unit.test_aa855_a_hung_call_ends_early import ROLE, _Scripted, _shell, _wrapper
from tests.unit.test_build_lock import _ledger
from tests.unit.test_test_preflight_runner import FakeAgent, _run

CWD = "/workspace"


def _in(directory: str, line: str) -> str | None:
    return build_selection(f"cd {directory} && {line}", CWD)


# --- 1. one script, whatever runs it ---------------------------------------------------------------


def test_a_package_script_is_one_selection_whichever_manager_runs_it() -> None:
    script = _in("repo-a", "npm run test:unit")
    assert script == "repo-a: npm run test:unit", "the spelling AA-855 recorded"
    for line in (
        "yarn run test:unit",
        "yarn test:unit",
        "pnpm run test:unit",
        "pnpm test:unit",
        "npm run-script test:unit",
        "npm run --silent test:unit 2>&1 | tail -5",
        "timeout -s KILL 900 yarn test:unit > /tmp/log 2>&1; echo rc=$?",
        "yarn run test:unit -- --runInBand",
    ):
        assert _in("repo-a", line) == script, line
    # The test shorthand is the script `test`.
    shorthand = _in("repo-a", "npm test")
    assert shorthand == "repo-a: npm test"
    for line in (
        "npm run test",
        "yarn test",
        "yarn run test",
        "pnpm test",
        "pnpm run test",
        "npm t",
    ):
        assert _in("repo-a", line) == shorthand, line
    assert shorthand != script


def test_another_script_directory_or_narrowing_is_another_selection() -> None:
    selections = [
        _in("repo-a", "yarn test:unit"),
        _in("repo-a", "yarn test:int"),
        _in("repo-a", "yarn build"),
        _in("repo-a", "yarn test"),
        _in("repo-b", "yarn test:unit"),
        _in("repo-a", "yarn test:unit test/a.test.js"),
    ]
    assert None not in selections and len(set(selections)) == len(selections)
    # A narrowed run is one selection whatever it names and whichever manager runs it.
    narrowed = f"repo-a: npm run test:unit {SELECTION_NARROWED}"
    assert selections[-1] == narrowed
    assert _in("repo-a", "npm run test:unit -- test/b.test.js") == narrowed
    assert _in("repo-a", "pnpm test:unit test/c.test.js") == narrowed


def test_an_install_has_no_selection_and_a_binary_run_is_read_as_before() -> None:
    for install in (
        "npm ci",
        "npm install",
        "npm i",
        "yarn",
        "yarn install --immutable",
        "pnpm install",
        "pnpm i",
        "yarn add left-pad",
        "npm ci && yarn test",
    ):
        assert _in("repo-a", install) is None, install
    # Not script runs: a binary a runner fetches or finds, and a manager's own subcommand, keep
    # the manager's name - `npx jest` and the script `jest` are not folded.
    assert _in("repo-a", "npx jest") == "repo-a: npx jest"
    assert _in("repo-a", "npx jest test/a.test.js") == f"repo-a: npx jest {SELECTION_NARROWED}"
    assert _in("repo-a", "yarn dlx jest") == "repo-a: yarn dlx jest"
    assert _in("repo-a", "npm exec jest") == "repo-a: npm exec jest"
    assert _in("repo-a", "pnpm exec jest") == "repo-a: pnpm exec jest"
    assert _in("repo-a", "pnpm dlx jest") == "repo-a: pnpm dlx jest"
    # A workspace's script keeps the workspace and the script.
    assert _in("repo-a", "yarn workspace pkg-a test") == "repo-a: yarn workspace pkg-a test"
    assert _in("repo-a", "yarn why left-pad") == f"repo-a: yarn why {SELECTION_NARROWED}"
    assert _in("repo-a", "npm ls") == "repo-a: npm ls"
    assert _in("repo-a", "yarn run") == "repo-a: yarn run"
    assert _in("repo-a", "yarn jest") != _in("repo-a", "npx jest")


def test_a_run_through_another_manager_is_bounded_by_the_earlier_one(tmp_path: Path) -> None:
    """A suite that took under two minutes through one manager, then asked for
    with a long limit through another. The second call gets the bound of the first."""
    ledger = _ledger(tmp_path, ROLE)
    inner = _Scripted(108.0, 100.0, 20.0)
    wrapper = _wrapper(inner, ledger)

    async def scenario() -> None:
        await _shell(wrapper, "cd repo-a && npm run test:unit", 3000)
        await _shell(wrapper, "cd repo-a && yarn test:unit", 3000)
        await _shell(wrapper, "cd repo-a && yarn test:int", 3000)

    asyncio.run(scenario())
    # 4 x 108 s; the other script is a first run and keeps what the window leaves of its limit.
    assert inner.timeouts[0] == inner.timeouts[2] != 432.0
    assert inner.timeouts[1] == 432.0
    assert wrapper.completed == {
        "repo-a: npm run test:unit": [108.0, 100.0],
        "repo-a: npm run test:int": [20.0],
    }


# --- 3. a build joined with a filesystem-wide search ------------------------------------------------

JOINED = (
    "cd /workspace && mvn -o -q help:evaluate -Dexpression=settings.localRepository "
    "-DforceStdout; find / -name 'lib-a-*.jar' 2>/dev/null | head"
)


def test_a_line_that_also_searches_the_whole_filesystem_has_no_selection() -> None:
    alone = "cd /workspace && mvn -o -q help:evaluate -Dexpression=settings.localRepository"
    assert build_selection(alone, CWD) == (
        ".: mvn -Dexpression=settings.localRepository -o help:evaluate"
    )
    for line in (
        JOINED,
        "mvn -o -pl mod-a test && find / -name '*.jar'",
        "npm test; find / -type d -name node_modules 2>/dev/null",
        "find -L / -name x; yarn test",
        "npm test; bash -c 'find // -name x'",
        "mvn -o test; find /workspace / -name x",
        "mvn -o test; find / -maxdepth 4 -name x",
    ):
        assert runs_filesystem_wide_search(line), line
        assert build_selection(line, CWD) is None, line
        # A build to the lock and to every build rule: only the duration is not kept.
        assert is_build_command(line) and needs_build_lock(line, cwd=CWD), line
    for line in (
        "mvn -o -pl mod-a test; find . -name '*.xml'",
        "mvn -o -pl mod-a test; find /workspace/mod-a -name '*.xml'",
        "mvn -o -pl mod-a test; find / -maxdepth 1 -type d",
        "mvn -o -pl mod-a test; find / -maxdepth 2 -name x",
        "mvn -o -pl mod-a test; echo 'find / -name x'",
        "mvn -o -pl mod-a test; grep -rn 'find /' notes.md",
        "npm test; find /tmp/logs -name '*.log'",
    ):
        assert not runs_filesystem_wide_search(line), line
        assert build_selection(line, CWD) is not None, line


def test_the_joined_line_takes_the_lock_and_leaves_no_duration(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, ROLE)
    inner = _Scripted(700.0, 2.0, 2.0)
    wrapper = _wrapper(inner, ledger)
    alone = "cd /workspace && mvn -o -q help:evaluate -Dexpression=settings.localRepository"

    async def scenario() -> None:
        await _shell(wrapper, JOINED, 900)
        await _shell(wrapper, alone, 900)
        await _shell(wrapper, alone, 900)

    asyncio.run(scenario())
    # The search's 700 s are no run of the build: the build's own first run keeps its limit, and
    # its bound comes from its own 2 s (the floor).
    assert inner.timeouts == [900, 900, 300.0]
    assert wrapper.completed == {build_selection(alone, CWD): [2.0, 2.0]}
    # The helper the lock decides with reads the joined line as a build.
    assert needs_build_lock(JOINED, cwd=wrapper.working_dir)
    assert wrapper._selection(JOINED) is None


# --- 2. the suite run's own seconds ------------------------------------------------------------------


def _call(seq: int, command: str, elapsed: float | None, **result: Any) -> list[dict[str, Any]]:
    """One timed shell call as the recorder writes it: the attempt, the lock's release, the result."""
    role = TEST_PREFLIGHT_LABEL
    timed = {} if elapsed is None else {"elapsed_s": elapsed}
    return [
        {
            "node": "tool",
            "phase": "attempt",
            "role": role,
            "seq": seq,
            "tool": "sandbox_shell",
            "args": {"command": command},
        },
        {
            "node": "tool",
            "phase": "result",
            "role": role,
            "seq": seq,
            "tool": "sandbox_shell",
            "ok": True,
            **timed,
            **result,
        },
    ]


SESSION = [
    *_call(1, "cd /workspace; ls -la; node -v; npm -v", 0.8),
    *_call(2, "cd /workspace/repo-a; timeout -s KILL 1500 yarn install --immutable", 188.3),
    *_call(3, "cd /workspace/repo-a; timeout -s KILL 1200 yarn build > /tmp/b.log 2>&1", 41.0),
    *_call(4, "cd /workspace/repo-a; yarn run test:xunit > /tmp/t.log 2>&1; echo rc=$?", 3.2),
    *_call(5, "cd /workspace/repo-a; timeout -s KILL 2400 yarn run test:xunit > /tmp/t.log", 96.4),
    *_call(6, "cd /workspace/scratch/repo-b && npm test 2>&1 | tail -20", 12.25),
    *_call(7, "cd /workspace/repo-a; grep -c testcase test/results/*.xml", 0.1),
]


def test_the_suite_seconds_are_the_test_runs_own_per_directory() -> None:
    measured = suite_seconds(SESSION)
    # The longest run of each directory's suite: not the install, the build or the listing.
    assert measured == {"repo-a": 96.4, "scratch/repo-b": 12.25}
    # A Maven tree: the phase decides; a module list is part of the key; a compile is no suite run.
    maven = [
        *_call(1, "cd /workspace && mvn -o -q -DskipTests compile", 50.0),
        *_call(2, "cd /workspace && mvn -B -fae test > /tmp/t.log 2>&1; echo rc=$?", 301.0),
        *_call(3, "cd /workspace && mvn -B -fae -pl mod-b,mod-a verify", 44.0),
        *_call(4, "cd /workspace && mvn -o dependency:tree", 9.0),
    ]
    assert suite_seconds(maven) == {".": 301.0, ". -pl mod-a,mod-b": 44.0}
    # One call that runs two suites is timed once: the key names both.
    both = _call(1, "cd /workspace/a && npm test; cd ../b && npm test", 30.0)
    assert suite_seconds(both) == {"a + b": 30.0}
    # Another role's calls, a call with no time and one no reader can follow are not counted;
    # a result that carries no `elapsed_s` is timed by the lock's `held_s` of the same call.
    other = [{**e, "role": "developer[S-1]"} for e in _call(1, "cd /workspace/a && npm test", 5.0)]
    untimed = _call(2, "cd /workspace/a && npm test", None)
    unread = _call(3, "cd $D && npm test", 7.0)
    assert suite_seconds([*other, *untimed, *unread]) == {}
    held = {
        "node": "build_lock",
        "phase": "released",
        "role": TEST_PREFLIGHT_LABEL,
        "seq": 2,
        "held_s": 61.5,
        "command": "cd /workspace/a && npm test",
    }
    assert suite_seconds([*untimed, held]) == {"a": 61.5}
    assert suite_seconds([]) == {} and suite_seconds([{"node": "tool"}, {}]) == {}


class _ShellingAgent(FakeAgent):
    """The preflight agent with its session's shell calls on the run's trace, as the recorder
    writes them."""

    def __init__(self, ledger: Any, events: list[dict[str, Any]], **kw: Any) -> None:
        super().__init__(**kw)
        self.ledger = ledger
        self.events = events

    async def invoke_async(self, task: Any, invocation_state: dict[str, Any] | None = None) -> Any:
        for event in self.events:
            log_audit_event(self.ledger, dict(event))
        return await super().invoke_async(task, invocation_state)


def test_the_done_event_and_the_baseline_carry_the_suite_seconds(tmp_path: Path) -> None:
    ledger, workspace = _run(tmp_path)
    # A leftover of an earlier attempt under the same label: before this measurement started.
    for event in _call(1, "cd /workspace/repo-z && npm test", 999.0):
        log_audit_event(ledger, {**event, "at": 1.0})
    report = PreflightReport(command="yarn run test:xunit", tests_passed=2, tests_failed=0)
    agent = _ShellingAgent(ledger, SESSION, report=report, workspace=workspace, cases={"ok": ""})
    baseline = asyncio.run(TestPreflight(agent, ledger).result())
    assert baseline is not None
    expected = {"repo-a": 96.4, "scratch/repo-b": 12.25}
    assert baseline.suite_s == expected
    (done,) = [
        e
        for e in read_trace(ledger)
        if e.get("node") == TEST_PREFLIGHT_NODE and e.get("phase") == PHASE_DONE
    ]
    assert done["suite_s"] == expected
    assert isinstance(done["elapsed_s"], float), "the session's time stays beside it"
    assert ledger[BASELINE_KEY]["suite_s"] == expected
    assert Baseline.from_dict(ledger[BASELINE_KEY]) == baseline
    page = (Path(ledger["shared"]) / BASELINE_PAGE).read_text()
    assert "- Suite run: repo-a 96 s, scratch/repo-b 12 s" in page
    # The dump: the event's key; a trace without it says why it has none.
    assert _test_preflight([done])["suite_s"] == expected
    older = {k: v for k, v in done.items() if k != "suite_s"}
    assert _test_preflight([older])["suite_s"] == {"not_applicable": NO_SUITE_SECONDS}


def test_a_session_that_ran_no_suite_records_none(tmp_path: Path) -> None:
    ledger, workspace = _run(tmp_path)
    report = PreflightReport(command="mvn -B -fae test", tests_passed=1, tests_failed=0)
    agent = FakeAgent(report, workspace=workspace, cases={"ok": ""})
    baseline = asyncio.run(TestPreflight(agent, ledger).result())
    assert baseline is not None and baseline.suite_s == {}
    done = [e for e in read_trace(ledger) if e.get("phase") == PHASE_DONE][-1]
    assert done["suite_s"] == {}
    assert "Suite run" not in baseline_page(baseline)
    assert Baseline.from_dict({"failed": []}).suite_s == {}
