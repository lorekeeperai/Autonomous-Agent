"""One build at a time per run.

Every Developer-family agent's sandbox is a `BuildLockedSandbox`: a `sandbox_shell` command whose
simple-command word is `mvn`/`mvnw` runs under an exclusive `fcntl.flock` on `/workspace/.aa-build.lock`
(the host workspace's file on the host path — the same inode through the bind mount, so one lock
serialises every container of the run), taken off the event loop and held until the command's stream
ends; a contended lock is one `build_lock`/`waited` trace event. Other commands run untouched. Python-side
rather than `flock(1) -c` around the command: the wait can only be measured and
recorded from the process that takes the lock, and the model's command text runs unchanged.

**Keyed byte ranges.** There is one
lock file; what a build holds on it is decided by `maven_reactor.lock_keys`: the whole tree is the whole
file (`start 0, len 0`), a module key is one byte at `key_offset(key)`, taken in ascending offset order so
two commands never deadlock. Two builds run concurrently iff their key sets are disjoint and neither is
the whole tree; `-pl a -am` and `-pl b -am` serialise through `common`. Every locked command writes
a `build_lock`/`released` event with `held_s` when its stream ends; `waited` carries `key`.
"""

from __future__ import annotations

import asyncio
import time
import zlib
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

import pytest
from strands.sandbox.base import Sandbox
from strands.sandbox.posix_shell import PosixShellSandbox
from strands.sandbox.types import ExecutionResult, StreamChunk

from autonomous_agent import activity
from autonomous_agent.config import BUILD_LOCK_FILE, INTEGRATION_LABEL
from autonomous_agent.ledger import read_trace
from autonomous_agent.maven_reactor import WHOLE_TREE
from autonomous_agent.roles import factory
from autonomous_agent.roles.factory import SANDBOX_TOOLS, build_roles
from autonomous_agent.roles.sandbox import (
    KEY_RANGE,
    PHASE_RELEASED,
    PHASE_WAITED,
    SANDBOX_WORKING_DIR,
    TRACE_NODE_BUILD_LOCK,
    BuildLockedSandbox,
    LocalSandbox,
    is_build_command,
    key_offset,
    locked_sandbox,
)
from tests.unit.test_maven_reactor import write_fixture_reactor
from tests.unit.test_roles import _docker_sandbox, _refuse_to_build_a_container, _run


class _Inner(PosixShellSandbox):
    """A sandbox whose every command takes `hold` seconds and records when it ran."""

    def __init__(self, hold: float = 0.0) -> None:
        self.hold = hold
        self.working_dir = "/sandboxed"
        self.commands: list[str] = []
        self.intervals: list[tuple[float, float]] = []

    async def execute_streaming(  # type: ignore[override]
        self,
        command: str,
        *,
        timeout: float | None = None,
        cwd: str | None = None,
        env: Any = None,
        **kw: Any,
    ) -> AsyncGenerator[StreamChunk | ExecutionResult]:
        self.commands.append(command)
        started = time.monotonic()
        await asyncio.sleep(self.hold)
        self.intervals.append((started, time.monotonic()))
        yield ExecutionResult(stdout=f"ran {command}", stderr="", exit_code=0)


def _ledger(tmp_path: Path, *roles: str) -> dict[str, Any]:
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    return {
        "run_dir": str(run),
        activity.ACTIVITY_KEY: {role: {activity.TOOL_CALLS_ATTEMPTED: 3} for role in roles},
    }


def test_a_build_command_is_recognised_and_other_commands_are_not() -> None:
    """The simple-command word decides: `mvn`/`mvnw` at a command position - after `cd … &&`, after an
    environment assignment, under `timeout`/`time`/`nice`, inside a subshell - and nowhere else."""
    for command in (
        "mvn -o -q -pl ts-contacts-service -am test",
        "cd /workspace && mvn test",
        "./mvnw verify",
        "JAVA_HOME=/opt/jdk mvn -q test",
        "timeout 600 mvn -o test > /tmp/S-1/test.log 2>&1",
        "(mvn -o -q -pl ts-x test; echo done) | tail -5",
        "ls; /opt/maven/bin/mvn -v",
    ):
        assert is_build_command(command), command
    for command in (
        "grep mvn pom.xml",
        "ls -la",
        "echo mvn",
        "cat /tmp/S-1/test.log | grep -c 'Tests run'",
        "git status --short",
        "find . -name 'mvn*'",
    ):
        assert not is_build_command(command), command


def _events(ledger: dict[str, Any], phase: str) -> list[dict[str, Any]]:
    return [
        e for e in read_trace(ledger) if e["node"] == TRACE_NODE_BUILD_LOCK and e["phase"] == phase
    ]


def _overlap(one: tuple[float, float], two: tuple[float, float]) -> bool:
    (a_start, a_end), (b_start, b_end) = one, two
    return a_start < b_end and b_start < a_end


def test_two_concurrent_builds_are_serialised_and_the_wait_is_recorded(tmp_path: Path) -> None:
    """Two wrappers on one lock file - two children, two containers - never overlap a whole-tree build;
    the one that waited records one `build_lock`/`waited` event with its role, its key and the seconds it
    waited, and both record a `released` event when their stream ends. The whole-tree shape, so the
    assertions hold with or without a reactor beside the lock (the exit-criteria test passes a bare
    directory)."""
    lock = tmp_path / "ws" / BUILD_LOCK_FILE
    lock.parent.mkdir()
    one, two = _Inner(hold=0.25), _Inner(hold=0.25)
    ledger = _ledger(tmp_path, "developer[S-1]", "developer[S-2]")
    first = BuildLockedSandbox(one, lock_path=lock, ledger=ledger, role="developer[S-1]")
    second = BuildLockedSandbox(two, lock_path=lock, ledger=ledger, role="developer[S-2]")

    async def both() -> None:
        await asyncio.gather(
            first.execute("mvn -o -q test"),
            second.execute("sleep 0; mvn -o -q verify"),
        )

    asyncio.run(both())
    assert not _overlap(one.intervals[0], two.intervals[0]), "the two builds overlapped"
    waited = first.waits + second.waits
    assert len(waited) == 1 and waited[0] > 0.1, waited
    # Which of the two waited is the scheduler's choice; the one that did is the one recorded.
    waiter = first if first.waits else second
    events = _events(ledger, PHASE_WAITED)
    assert len(events) == 1
    event = events[0]
    assert event["node"] == "build_lock" and event["phase"] == "waited"
    assert event["role"] == waiter.role and event["waited_s"] >= 0.1
    assert event["key"] == WHOLE_TREE
    assert event["command"].startswith("sleep 0; mvn" if waiter is second else "mvn -o -q test")
    assert event["seq"] == 3
    released = _events(ledger, PHASE_RELEASED)
    assert len(released) == 2
    assert {e["role"] for e in released} == {"developer[S-1]", "developer[S-2]"}
    for e in released:
        assert e["key"] == WHOLE_TREE and e["held_s"] >= 0.2 and e["seq"] == 3
        assert e["command"].startswith("sleep 0; mvn" if e["role"] == second.role else "mvn -o -q")
    assert {e["waited_s"] for e in released} == {0.0, event["waited_s"]}
    assert lock.exists(), "the lock file is created where every container sees it"
    assert sorted(p.name for p in lock.parent.iterdir()) == [BUILD_LOCK_FILE], "no new furniture"


def test_a_non_build_command_takes_no_lock_and_runs_at_once(tmp_path: Path) -> None:
    lock = tmp_path / "ws" / BUILD_LOCK_FILE
    lock.parent.mkdir()
    inner = _Inner()
    ledger = _ledger(tmp_path, "developer[S-1]")
    wrapper = BuildLockedSandbox(inner, lock_path=lock, ledger=ledger, role="developer[S-1]")
    result = asyncio.run(wrapper.execute("ls -la src", cwd="/x", env={"A": "b"}, timeout=5))
    assert result.exit_code == 0 and inner.commands == ["ls -la src"]
    assert not lock.exists() and read_trace(ledger) == [] and wrapper.waits == []
    # Maven printing its version builds nothing: no lock, no event.
    asyncio.run(wrapper.execute("mvn -v"))
    assert not lock.exists() and read_trace(ledger) == [] and wrapper.waits == []
    # An uncontended build takes the lock, records no wait, one `released` event, and frees it for the next.
    asyncio.run(wrapper.execute("mvn -o -q test"))
    asyncio.run(wrapper.execute("mvn -o -q -pl x test"))
    assert lock.exists() and wrapper.waits == [] and _events(ledger, PHASE_WAITED) == []
    released = _events(ledger, PHASE_RELEASED)
    assert [e["key"] for e in released] == [WHOLE_TREE, "x"]
    assert all(e["waited_s"] == 0.0 and e["held_s"] >= 0.0 for e in released)
    assert sorted(p.name for p in lock.parent.iterdir()) == [BUILD_LOCK_FILE]
    # No lock path (the attach path with nothing mounted): a build runs unlocked and records nothing.
    bare = BuildLockedSandbox(inner, lock_path=None, ledger=ledger, role="developer[S-1]")
    asyncio.run(bare.execute("mvn -o -q test"))
    assert bare.waits == [] and inner.commands[-1] == "mvn -o -q test"
    assert len(_events(ledger, PHASE_RELEASED)) == 2


def test_key_offsets_are_stable_bytes_inside_the_range() -> None:
    """A module key is one byte at `1 + crc32(key) % KEY_RANGE`: never byte 0, never past the range,
    the same for the same key on every host; the whole tree is the whole file, not a byte."""
    assert KEY_RANGE == 2**20
    for key in ("a", "common", "ts-common", "ts-contacts-service", ":zzz"):
        offset = key_offset(key)
        assert offset == 1 + zlib.crc32(key.encode("utf-8")) % KEY_RANGE
        assert 1 <= offset <= KEY_RANGE
    assert key_offset("a") != key_offset("c")


def test_disjoint_module_builds_run_concurrently(tmp_path: Path) -> None:
    """`-pl a` and `-pl c` share no key, so the two builds overlap in time; neither waits; each writes
    a `released` event with its key and the seconds it held the range."""
    workspace = write_fixture_reactor(tmp_path / "ws")
    lock = workspace / BUILD_LOCK_FILE
    one, two = _Inner(hold=0.3), _Inner(hold=0.3)
    ledger = _ledger(tmp_path, "developer[S-1]", "developer[S-2]")
    first = BuildLockedSandbox(one, lock_path=lock, ledger=ledger, role="developer[S-1]")
    second = BuildLockedSandbox(two, lock_path=lock, ledger=ledger, role="developer[S-2]")

    async def both() -> None:
        await asyncio.gather(
            first.execute("mvn -o -q -pl a test"),
            second.execute("mvn -o -q -pl c test"),
        )

    started = time.monotonic()
    asyncio.run(both())
    elapsed = time.monotonic() - started
    assert _overlap(one.intervals[0], two.intervals[0]), "disjoint module builds were serialised"
    assert elapsed < 0.55, elapsed
    assert first.waits == [] and second.waits == [] and _events(ledger, PHASE_WAITED) == []
    released = _events(ledger, PHASE_RELEASED)
    assert len(released) == 2
    assert {(e["role"], e["key"]) for e in released} == {
        ("developer[S-1]", "a"),
        ("developer[S-2]", "c"),
    }
    for e in released:
        assert e["waited_s"] == 0.0 and 0.3 <= e["held_s"] < 0.55
        assert e["command"].startswith("mvn -o -q -pl ")
    assert sorted(p.name for p in workspace.iterdir()) == [
        BUILD_LOCK_FILE,
        "a",
        "b",
        "c",
        "common",
        "pom.xml",
    ]


def test_builds_through_a_shared_upstream_and_the_whole_tree_serialise(tmp_path: Path) -> None:
    """`-pl a -am` and `-pl b -am` both close over `common`, so they serialise and the waiter's
    `waited` event names `common` in its key; a whole-tree `mvn test` holds the whole file, so it
    serialises against `-pl c` too, whichever of the two went first."""
    workspace = write_fixture_reactor(tmp_path / "ws")
    lock = workspace / BUILD_LOCK_FILE
    one, two = _Inner(hold=0.25), _Inner(hold=0.25)
    ledger = _ledger(tmp_path, "developer[S-1]", "developer[S-2]")
    first = BuildLockedSandbox(one, lock_path=lock, ledger=ledger, role="developer[S-1]")
    second = BuildLockedSandbox(two, lock_path=lock, ledger=ledger, role="developer[S-2]")

    async def upstream() -> None:
        await asyncio.gather(
            first.execute("mvn -o -q -pl a -am test"),
            second.execute("mvn -o -q -pl b -am test"),
        )

    asyncio.run(upstream())
    assert not _overlap(one.intervals[0], two.intervals[0]), "the two -am builds overlapped"
    waited = _events(ledger, PHASE_WAITED)
    assert len(waited) == 1 and waited[0]["waited_s"] >= 0.1
    waiter = first if first.waits else second
    assert waited[0]["role"] == waiter.role
    assert "common" in waited[0]["key"].split(",")
    assert waited[0]["key"] in ("a,common", "a,b,common"), "the sorted keys joined by a comma"
    released = _events(ledger, PHASE_RELEASED)
    assert {e["key"] for e in released} == {"a,common", "a,b,common"}
    assert all(e["held_s"] >= 0.2 for e in released)

    async def whole_tree_against_a_module() -> None:
        await asyncio.gather(
            first.execute("mvn -o -q test"),
            second.execute("mvn -o -q -pl c test"),
        )

    asyncio.run(whole_tree_against_a_module())
    assert not _overlap(one.intervals[1], two.intervals[1]), "the whole tree overlapped a module"
    waited = _events(ledger, PHASE_WAITED)
    assert len(waited) == 2 and waited[1]["key"] in (WHOLE_TREE, "c")
    released = _events(ledger, PHASE_RELEASED)
    assert len(released) == 4 and {e["key"] for e in released[2:]} == {WHOLE_TREE, "c"}
    assert len(first.waits) + len(second.waits) == 2


def test_the_locked_sandbox_vends_the_two_tools_bound_to_itself(tmp_path: Path) -> None:
    """`get_tools()` vends `sandbox_shell` and `sandbox_file_editor` with the inner sandbox's
    descriptions, bound to the wrapper - so every command the tools run passes through the lock - and
    the file operations still reach the inner shell."""
    inner = LocalSandbox(working_dir=str(tmp_path))
    wrapper = locked_sandbox(
        inner, lock_path=tmp_path / BUILD_LOCK_FILE, ledger=None, role="developer"
    )
    assert isinstance(wrapper, BuildLockedSandbox) and isinstance(wrapper, Sandbox)
    assert wrapper.inner is inner and wrapper.working_dir == str(tmp_path)
    tools = {t.tool_name: t for t in wrapper.get_tools()}
    assert set(tools) == set(SANDBOX_TOOLS)
    inner_tools = {t.tool_name: t for t in inner.get_tools()}
    for name, tool in tools.items():
        assert tool.tool_spec["description"] == inner_tools[name].tool_spec["description"]
    result = asyncio.run(wrapper.execute("echo through-the-lock"))
    assert result.stdout.strip() == "through-the-lock"
    payload = b"hello"
    asyncio.run(wrapper.write_file(str(tmp_path / "a.txt"), payload))
    assert asyncio.run(wrapper.read_file(str(tmp_path / "a.txt"))) == payload


def test_build_roles_wraps_every_developer_family_sandbox_with_the_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The whole-run Developer, every story child, the integration pass and the test preflight hold a
    `BuildLockedSandbox` around the run's sandbox, locking `<workspace>/.aa-build.lock` on the host path
    (the mount's own file) under their own label; a plan-only build wraps nothing."""
    settings, ledger = _run(tmp_path, implement_code=True)
    monkeypatch.setattr(factory, "build_sandbox", _refuse_to_build_a_container)
    injected = _docker_sandbox()
    roles = build_roles(settings, lorekeeper_tools=[], ledger=ledger, sandbox=injected)
    expected_lock = Path(ledger["workspace"]).resolve() / BUILD_LOCK_FILE
    for label, agent in (
        ("developer", roles.developer),
        ("developer[S-1]", roles.developer_factory("S-1")),
        (INTEGRATION_LABEL, roles.integration),
        ("developer[test_preflight]", roles.test_preflight.agent),
    ):
        sandbox = agent.sandbox
        assert isinstance(sandbox, BuildLockedSandbox), label
        assert sandbox.inner is injected and sandbox.role == label, label
        assert sandbox.lock_path == expected_lock, label
        assert sandbox.ledger is ledger, label
        assert sandbox.working_dir == SANDBOX_WORKING_DIR
        assert set(SANDBOX_TOOLS) <= set(agent.tool_names), label
    # In a container the inner is the local sandbox and the lock is the mounted workspace's own file.
    local = LocalSandbox(working_dir=str(tmp_path / "workspace"))
    wrapped = locked_sandbox(local, workspace=Path("/somewhere/else"), ledger=None, role="x")
    assert wrapped.lock_path == tmp_path / "workspace" / BUILD_LOCK_FILE
    plan_settings, plan_ledger = _run(tmp_path / "plan", implement_code=False)
    plan = build_roles(plan_settings, lorekeeper_tools=[], ledger=plan_ledger, sandbox=injected)
    assert not isinstance(plan.developer.sandbox, BuildLockedSandbox)


def test_exit_criteria_node_build_locks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A Developer-family sandbox built without `toolchain=` runs `BuildLockedSandbox`'s Maven branch
    and holds `*` on every npm build. Under `AA_TOOLCHAIN=node` the whole-run Developer, a story
    child, the integration pass and
    the preflight hold a `NODE` lock, keyed per repository; under Maven they hold `MAVEN`."""
    from autonomous_agent.config import Settings
    from autonomous_agent.ledger import new_run
    from autonomous_agent.roles.sandbox import node_lock_keys
    from autonomous_agent.toolchain import MAVEN, NODE

    monkeypatch.setattr(factory, "build_sandbox", _refuse_to_build_a_container)
    injected = _docker_sandbox()
    maven_settings, maven_ledger = _run(tmp_path / "maven", implement_code=True)
    node_settings = Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "node" / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "node" / "artifacts"),
            "AA_AUTHORITY_MODEL": "a",
            "AA_IMPLEMENTER_MODEL": "i",
            "AA_FAN_OUT_DEVELOPERS": "0",
            "AA_IMPLEMENT_CODE": "1",
            "AA_TOOLCHAIN": "node",
        }
    )
    for settings, ledger, expected in (
        (maven_settings, maven_ledger, MAVEN),
        (node_settings, new_run(node_settings, "r-node"), NODE),
    ):
        roles = build_roles(settings, lorekeeper_tools=[], ledger=ledger, sandbox=injected)
        for label, agent in (
            ("developer", roles.developer),
            ("developer[S-1]", roles.developer_factory("S-1")),
            (INTEGRATION_LABEL, roles.integration),
            ("developer[test_preflight]", roles.test_preflight.agent),
        ):
            sandbox = agent.sandbox
            assert isinstance(sandbox, BuildLockedSandbox), label
            assert sandbox.toolchain is expected, (
                label,
                settings.toolchain,
                sandbox.toolchain.name,
            )
    command = "cd /workspace/central-ledger && npm test 2>&1 | tail -30"
    assert node_lock_keys(command, SANDBOX_WORKING_DIR) == frozenset({"central-ledger"})
    assert node_lock_keys(
        "cd scratch/quoting-service && npm run test:unit", SANDBOX_WORKING_DIR
    ) == (frozenset({"scratch/quoting-service"}))
