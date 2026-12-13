"""A build or test call of a Developer-family session is bounded by what the
same selection took earlier in the session - `max(floor, multiple x the longest earlier completed
run)` when that is lower than the limit asked for. A first run of a selection keeps the limit asked
for; a call ended by the bound says so, in the style of `ClampedTimeoutError`, and the trace holds
one `shell_timeout`/`hung` event. The integration pass's clamp still applies: the lower wins.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

import pytest
from strands.sandbox.errors import SandboxTimeoutError
from strands.sandbox.posix_shell import PosixShellSandbox
from strands.sandbox.types import ExecutionResult, StreamChunk

from autonomous_agent.build_commands import SELECTION_NARROWED, build_selection
from autonomous_agent.config import (
    DEFAULT_CHILD_SHELL_TIMEOUT_S,
    DEFAULT_REPEAT_CALL_FLOOR_S,
    DEFAULT_REPEAT_CALL_MULTIPLE,
    REPEAT_CALL_FLOOR_ENV,
    REPEAT_CALL_MULTIPLE_ENV,
    Settings,
)
from autonomous_agent.ledger import read_trace
from autonomous_agent.roles.sandbox import (
    PHASE_CLAMPED,
    PHASE_HUNG,
    TRACE_NODE_SHELL_TIMEOUT,
    BuildLockedSandbox,
    ClampedTimeoutError,
    ProbablyHungError,
)
from autonomous_agent.toolchain import MAVEN
from tests.unit.test_build_lock import _ledger

ROLE = "developer[S-1]"
#: Two narrowed runs of one module that differ in the filter, the log and what follows the build.
FIRST = (
    "cd /workspace && mvn -o -q -pl mod-a -am test -Dtest='pkg.one.*' -DfailIfNoTests=false "
    '> /tmp/S-1/test.log 2>&1; rc=$?; grep -n "Tests run" /tmp/S-1/test.log | head -40; exit $rc'
)
SECOND = (
    "cd /workspace && mvn -o -pl mod-a -am test -Dtest='OneTest,TwoTest' -DfailIfNoTests=false "
    "> /tmp/S-1/again.log 2>&1; rc=$?; tail -5 /tmp/S-1/again.log; exit $rc"
)
OTHER = "cd /workspace && mvn -o -pl mod-b test -Dtest=ThreeTest"


class _Scripted(PosixShellSandbox):
    """An inner sandbox whose calls take the scripted seconds on the wrapper's clock: a call that
    would take longer than its `timeout` runs into it."""

    def __init__(self, *durations: float) -> None:
        self.working_dir = "/workspace"
        self.durations = list(durations)
        self.timeouts: list[float | None] = []
        self.now = 1000.0

    async def execute_streaming(  # type: ignore[override]
        self,
        command: str,
        *,
        timeout: float | None = None,
        cwd: str | None = None,
        env: Any = None,
        **kw: Any,
    ) -> AsyncGenerator[StreamChunk | ExecutionResult]:
        self.timeouts.append(timeout)
        duration = self.durations.pop(0)
        if timeout is not None and duration > timeout:
            self.now += timeout
            raise SandboxTimeoutError(timeout)
        self.now += duration
        yield ExecutionResult(stdout="ran", stderr="", exit_code=0)


def _wrapper(inner: _Scripted, ledger: Any, **kw: Any) -> BuildLockedSandbox:
    settings: dict[str, Any] = {
        "max_timeout_s": float(DEFAULT_CHILD_SHELL_TIMEOUT_S),
        "repeat_multiple": 4.0,
        "repeat_floor_s": 300.0,
        **kw,
    }
    wrapper = BuildLockedSandbox(
        inner, lock_path=None, ledger=ledger, role=ROLE, toolchain=MAVEN, **settings
    )
    wrapper.clock = lambda: inner.now
    return wrapper


async def _shell(wrapper: BuildLockedSandbox, command: str, timeout: int) -> dict[str, Any]:
    tool = next(t for t in wrapper.get_tools() if t.tool_name == "sandbox_shell")
    result: dict[str, Any] = await tool._tool_func(  # type: ignore[attr-defined]
        command=command, tool_context=None, timeout=timeout
    )
    return result


def test_the_selection_is_what_runs_not_how_it_is_logged() -> None:
    cwd = "/workspace"
    key = build_selection(FIRST, cwd)
    assert key == f".: mvn -am -o -pl mod-a test {SELECTION_NARROWED}"
    # The filter's value, the quiet flag, the log file, a `timeout` prefix and the line's tail are
    # not the selection; the module list is one whatever its order or spelling.
    assert build_selection(SECOND, cwd) == key
    assert build_selection("timeout 600 mvn -B -am -o test -pl ./mod-a/ -Dtest=X 2>&1 | tail", cwd)
    assert build_selection("timeout 600 mvn -B -am -o test -pl ./mod-a/ -Dtest=X", cwd) == key
    assert build_selection("mvn -o test -pl mod-b,mod-a", cwd) == build_selection(
        "mvn -l /tmp/x.log -o --projects mod-a,mod-b test > /dev/null", cwd
    )
    # What does change the run is in it: the module, the goal, a property, the directory - and
    # whether the run is narrowed at all, so a whole suite is never bounded by one test class.
    whole = build_selection("cd /workspace && mvn -o -pl mod-a -am test", cwd)
    assert whole == ".: mvn -am -o -pl mod-a test"
    others = [
        whole,
        build_selection(OTHER, cwd),
        build_selection("mvn -o -pl mod-a -am verify -Dtest=X", cwd),
        build_selection("mvn -o -pl mod-a -am test -Dtest=X -DskipTests", cwd),
        build_selection("cd sub && mvn -o -pl mod-a -am test -Dtest=X", cwd),
    ]
    assert key not in others and len(set(others)) == len(others)
    # A Node run: the tool and its script, narrowed or not; every build of a line, in order.
    assert build_selection("cd scratch/repo-a && npm run test:unit 2>&1 | tail -5", cwd) == (
        "scratch/repo-a: npm run test:unit"
    )
    assert build_selection("cd scratch/repo-a && npm run --silent test:unit -- test/a.test.js", cwd)
    narrowed = f"scratch/repo-a: npx jest {SELECTION_NARROWED}"
    assert build_selection("cd scratch/repo-a && npx jest test/a.test.js --ci", cwd) == narrowed
    assert build_selection("cd scratch/repo-a && npx jest test/b.test.js > /tmp/l", cwd) == narrowed
    assert (
        build_selection("cd a && npm test; cd ../b && npm test", cwd) == "a: npm test ; b: npm test"
    )
    # An install's time is the network's and the cache's, not the selection's: no selection.
    for install in ("npm ci", "yarn", "yarn install --frozen-lockfile", "npm rebuild x; npm test"):
        assert build_selection(f"cd scratch/repo-a && {install}", cwd) is None
    assert build_selection("mvn -o -pl mod-a -am install -DskipTests", cwd) is None
    # No build, or one no reader can follow: no selection.
    assert build_selection("grep -n mvn pom.xml; ls", cwd) is None
    assert build_selection("cd $DIR && npm test", cwd) is None


def test_a_repeat_is_ended_well_before_the_limit_asked_for(tmp_path: Path) -> None:
    """45 s twice, then the same module's narrowed run hangs. It is ended at
    the floor, not at the 900 s asked for; the result and the trace say why."""
    ledger = _ledger(tmp_path, ROLE)
    inner = _Scripted(45.7, 44.7, 5000.0)
    wrapper = _wrapper(inner, ledger)

    async def scenario() -> ProbablyHungError:
        await _shell(wrapper, FIRST, 900)
        await _shell(wrapper, FIRST, 900)
        with pytest.raises(SandboxTimeoutError) as caught:
            await _shell(wrapper, SECOND, 900)
        assert isinstance(caught.value, ProbablyHungError)
        return caught.value

    error = asyncio.run(scenario())
    # A first run keeps the limit asked for; the second is already bounded, and completes.
    assert inner.timeouts == [900, 300.0, 300.0]
    text = str(error)
    assert text.startswith("Execution timed out after 300 seconds")
    assert "probably hung" in text
    assert "took 46 s at most" in text and "900 s asked for" in text
    assert "one test class at a time" in text and "narrower selection" in text
    assert (error.limit_s, error.asked_s, error.earlier_s) == (300, 900, 46)
    assert len(text.split()) <= 70
    (event,) = [e for e in read_trace(ledger) if e["node"] == TRACE_NODE_SHELL_TIMEOUT]
    assert event["phase"] == PHASE_HUNG and event["role"] == ROLE
    assert event["timeout_s"] == 300 and event["asked_s"] == 900
    assert event["earlier_s"] == 45.7 and event["earlier_runs"] == 2
    assert event["multiple"] == 4 and event["floor_s"] == 300 and event["ended"] == 1
    assert event["selection"] == build_selection(SECOND, "/workspace")
    assert event["command"] == SECOND[:300]


def test_a_first_run_and_a_call_that_is_no_build_keep_the_limit_asked_for(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, ROLE)
    inner = _Scripted(45.0, 1.0, 1.0, 20.0, 3.0, 3.0)
    wrapper = _wrapper(inner, ledger)
    whole = "cd /workspace && mvn -o -pl mod-a -am test"
    install = "cd /workspace && mvn -o -pl mod-a -am install -DskipTests"

    async def scenario() -> list[dict[str, Any]]:
        return [
            await _shell(wrapper, FIRST, 900),
            await _shell(wrapper, OTHER, 900),  # another module: a first run
            await _shell(wrapper, whole, 900),  # the whole suite of the module: a first run
            await _shell(wrapper, "sleep 5; ls", 900),  # no build
            await _shell(wrapper, "sleep 5; ls", 900),
            await _shell(wrapper, FIRST, 200),  # a repeat that asked for less than the bound
        ]

    results = asyncio.run(scenario())
    assert inner.timeouts == [900, 900, 900, 900, 900, 200]
    # The bound adds nothing the model reads to a completed call's result.
    for result in results:
        assert json.loads(result["content"][0]["text"]) == {"output": "ran", "error": ""}
    assert all(e["node"] != TRACE_NODE_SHELL_TIMEOUT for e in read_trace(ledger))
    # An install's time is the network's and the cache's, not the selection's: never bounded.
    inner.durations = [2.0, 2.0]
    asyncio.run(_shell(wrapper, install, 900))
    asyncio.run(_shell(wrapper, install, 900))
    assert inner.timeouts[-2:] == [900, 900]


def test_the_bound_is_the_multiple_above_the_floor_and_doubles_after_it_ended_a_call(
    tmp_path: Path,
) -> None:
    ledger = _ledger(tmp_path, ROLE)
    inner = _Scripted(100.0, 120.0, 5000.0, 5000.0, 700.0, 100.0)
    wrapper = _wrapper(inner, ledger, max_timeout_s=3600.0)

    async def scenario() -> None:
        await _shell(wrapper, FIRST, 3600)
        await _shell(wrapper, FIRST, 3600)  # bounded at 4 x 100 s, completes in 120 s
        for _ in range(2):
            with pytest.raises(ProbablyHungError):
                await _shell(wrapper, FIRST, 3600)
        await _shell(wrapper, FIRST, 3600)  # a slow run that is no hang completes on a later try
        await _shell(wrapper, FIRST, 3600)

    asyncio.run(scenario())
    # 4 x 120 s, then twice that after each call the bound ended; once the slow run completed,
    # the bound is that run's multiple - above the limit asked for, so it binds nothing.
    assert inner.timeouts == [3600, 400.0, 480.0, 960.0, 1920.0, 3600]
    events = [e for e in read_trace(ledger) if e["node"] == TRACE_NODE_SHELL_TIMEOUT]
    assert [(e["phase"], e["timeout_s"], e["ended"]) for e in events] == [
        (PHASE_HUNG, 480, 1),
        (PHASE_HUNG, 960, 2),
    ]


def test_the_lower_of_the_bound_and_the_integration_clamp_wins(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, ROLE)
    inner = _Scripted(45.0, 5000.0, 400.0, 5000.0)
    wrapper = _wrapper(inner, ledger, max_timeout_s=3600.0, build_call_max_s=1200.0)

    async def scenario() -> tuple[BaseException, BaseException]:
        await _shell(wrapper, FIRST, 3100)  # clamped by the integration pass's limit alone
        with pytest.raises(SandboxTimeoutError) as hung:
            await _shell(wrapper, FIRST, 3100)  # the bound is lower than the clamp
        await _shell(wrapper, OTHER, 3100)
        with pytest.raises(SandboxTimeoutError) as clamped:
            await _shell(wrapper, OTHER, 3100)  # 4 x 400 s is above the clamp: the clamp
        return hung.value, clamped.value

    hung, clamped = asyncio.run(scenario())
    assert inner.timeouts == [1200.0, 300.0, 1200.0, 1200.0]
    assert isinstance(hung, ProbablyHungError) and hung.asked_s == 3100
    assert isinstance(clamped, ClampedTimeoutError)
    phases = [e["phase"] for e in read_trace(ledger) if e["node"] == TRACE_NODE_SHELL_TIMEOUT]
    assert phases.count(PHASE_HUNG) == 1 and phases.count(PHASE_CLAMPED) == 4


def test_a_wrapper_built_without_the_settings_bounds_nothing(tmp_path: Path) -> None:
    inner = _Scripted(45.0, 800.0)
    wrapper = _wrapper(inner, None, repeat_multiple=None, repeat_floor_s=None)
    asyncio.run(_shell(wrapper, FIRST, 900))
    asyncio.run(_shell(wrapper, FIRST, 900))
    assert inner.timeouts == [900, 900]
    described = _wrapper(_Scripted(), None)
    shell = next(t for t in described.get_tools() if t.tool_name == "sandbox_shell")
    assert "probably hung" in str(shell.tool_spec["description"])
    plain = next(t for t in wrapper.get_tools() if t.tool_name == "sandbox_shell")
    assert "probably hung" not in str(plain.tool_spec["description"])


def test_the_settings_and_their_wiring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from autonomous_agent.ledger import new_run
    from autonomous_agent.roles import factory
    from autonomous_agent.roles.factory import build_roles
    from tests.unit.test_roles import _docker_sandbox, _refuse_to_build_a_container, _settings

    def settings(**env: str) -> Settings:
        return Settings.from_env(
            {"LOREKEEPER_PYTHON": "/x", "AA_CONFIG": str(tmp_path / "absent.toml"), **env}
        )

    assert REPEAT_CALL_MULTIPLE_ENV == "AA_REPEAT_CALL_MULTIPLE"
    assert REPEAT_CALL_FLOOR_ENV == "AA_REPEAT_CALL_FLOOR_S"
    assert (DEFAULT_REPEAT_CALL_MULTIPLE, DEFAULT_REPEAT_CALL_FLOOR_S) == (4, 300)
    assert DEFAULT_REPEAT_CALL_FLOOR_S < DEFAULT_CHILD_SHELL_TIMEOUT_S
    assert settings().repeat_call_multiple == 4 and settings().repeat_call_floor_s == 300
    assert settings(AA_REPEAT_CALL_MULTIPLE="6").repeat_call_multiple == 6
    assert settings(AA_REPEAT_CALL_FLOOR_S="450").repeat_call_floor_s == 450
    toml = tmp_path / "aa.toml"
    toml.write_text(
        'lorekeeper_python = "/x"\nrepeat_call_multiple = 3\nrepeat_call_floor_s = 240\n',
        encoding="utf-8",
    )
    from_file = settings(AA_CONFIG=str(toml))
    assert (from_file.repeat_call_multiple, from_file.repeat_call_floor_s) == (3, 240)
    for name in (REPEAT_CALL_MULTIPLE_ENV, REPEAT_CALL_FLOOR_ENV):
        with pytest.raises(ValueError, match=name):
            settings(**{name: "0"})
    toml.write_text('lorekeeper_python = "/x"\nrepeat_call_floor_s = true\n', encoding="utf-8")
    with pytest.raises(ValueError, match="repeat_call_floor_s in the config file"):
        settings(AA_CONFIG=str(toml))

    monkeypatch.setattr(factory, "build_sandbox", _refuse_to_build_a_container)
    wired = _settings(
        tmp_path, AA_IMPLEMENT_CODE="1", AA_REPEAT_CALL_MULTIPLE="5", AA_REPEAT_CALL_FLOOR_S="350"
    )
    roles = build_roles(
        wired, lorekeeper_tools=[], ledger=new_run(wired, "w1"), sandbox=_docker_sandbox()
    )
    # Every Developer-family agent: a story child and the integration pass alike.
    assert roles.developer_factory is not None and roles.integration is not None
    child = roles.developer_factory("S-1", writes_under=["a/src"]).sandbox
    for sandbox in (child, roles.integration.sandbox):
        assert (sandbox.repeat_multiple, sandbox.repeat_floor_s) == (5, 350)
