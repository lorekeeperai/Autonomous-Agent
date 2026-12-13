"""`extensions/agentcore/dispatcher.py` on a fake session client: no AWS call anywhere in this file.

The fake plays the role runtime's `agent_server` - on `run` it answers `accepted` at once and, on a
thread, writes `launch.json`, the artifact the launch's kind expects into `output.json` (read from
`input/agent.json`, as the server's `run_agent` would), a few trace lines and a `usage.json`; on
`status` it answers from its table (`running`, `finished`, or `none` for a microVM that is gone); on
`stop` it records the call. What is under test is the orchestrator side: the payload, the runtime ARN
by kind, the session ids, `launches.jsonl` and the `container` events, the caps, the timeout, the
cancel, the dead-session probe, the sweep, the skipped credentials, and that the trace merge, the
usage fold and the stand-in's result are the parent's.
"""

from __future__ import annotations

import ast
import asyncio
import io
import json
import re
import sys
import threading
import time
import types
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import credentials as credentials_module
from autonomous_agent import dispatcher as parent_module
from autonomous_agent.activity import USAGE_KEY
from autonomous_agent.agent_protocol import (
    INPUT_DIR,
    KIND_ROLE,
    SETTINGS_FILE,
    STDERR_FILE,
    AgentOutput,
    AgentSpec,
    write_agent_output,
)
from autonomous_agent.config import Settings
from autonomous_agent.contracts import RequirementSet, TaskPlan
from autonomous_agent.dispatcher import (
    AGENTS_DIR,
    CONTAINER_NODE,
    CONTAINERS_FILE,
    PHASE_EXITED,
    PHASE_KILLED,
    PHASE_LAUNCHED,
    PHASE_SWEPT,
    PHASE_TIMEOUT,
    ContainedAgent,
    ContainerFailed,
)
from autonomous_agent.ledger import new_run, read_trace
from extensions.agentcore import dispatcher as module
from extensions.agentcore.constants import (
    BACKEND_AGENTCORE,
    LAUNCH_FILE,
    LAUNCHES_FILE,
    OVERRIDES_FILE,
    SESSION_ID_MAX,
    SESSION_ID_MIN,
    runtime_arn_env,
)
from extensions.agentcore.dispatcher import (
    PHASE_CREDENTIALS_SKIPPED,
    AgentCoreDispatcher,
    Boto3SessionClient,
    session_id_for,
)
from tests.unit.test_dispatcher import SECRET, _artifact_for, _settings

ARNS: dict[str, str] = {
    runtime: f"arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/aa_{runtime}-abc123"
    for runtime in ("business", "architect", "developer")
}
SESSION_ID_CHARS = re.compile(r"^[A-Za-z0-9_-]+$")
STDERR_LAST_LINE = "stderr: last line"


def _dump(path: Path, data: Mapping[str, Any]) -> None:
    """Atomic, as the server writes: a poller never reads a half file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    tmp.replace(path)


class FakeSession:
    """One session the fake plays: what it writes and when. `hang=True` writes nothing after the
    start record and answers `running` until stopped; `dead=True` writes nothing after the start record
    and answers `none` (a fresh microVM under the same id)."""

    def __init__(
        self,
        *,
        delay: float = 0.0,
        output: AgentOutput | None | str = "auto",
        trace: Sequence[dict[str, Any]] = (),
        usage: dict[str, Any] | None = None,
        exit_code: int = 0,
        hang: bool = False,
        dead: bool = False,
    ) -> None:
        self.delay = delay
        self.output = output
        self.trace = list(trace)
        self.usage = usage
        self.exit_code = exit_code
        self.hang = hang
        self.dead = dead


class FakeSessionClient:
    """The `SessionClient` the tests drive; see the module docstring."""

    def __init__(self, make: Callable[[str, Mapping[str, Any]], FakeSession] | None = None) -> None:
        self.make = make or (lambda session_id, payload: FakeSession())
        self.invocations: list[tuple[str, str, dict[str, Any]]] = []
        self.stops: list[tuple[str, str, str]] = []
        self.states: dict[str, str] = {}
        self.live = 0
        self.max_live = 0
        self._open: set[str] = set()
        self._lock = threading.Lock()

    def runs(self) -> list[tuple[str, str, dict[str, Any]]]:
        return [call for call in self.invocations if call[2].get("action") == "run"]

    def probes(self, session_id: str | None = None) -> list[tuple[str, str, dict[str, Any]]]:
        return [
            call
            for call in self.invocations
            if call[2].get("action") == "status" and (session_id is None or call[1] == session_id)
        ]

    def invoke(
        self,
        runtime_arn: str,
        session_id: str,
        payload: Mapping[str, Any],
        qualifier: str = "live",
    ) -> Mapping[str, Any]:
        self.invocations.append((runtime_arn, session_id, dict(payload)))
        action = payload.get("action")
        if action == "run":
            session = self.make(session_id, payload)
            with self._lock:
                self._open.add(session_id)
                self.live += 1
                self.max_live = max(self.max_live, self.live)
            self.states[session_id] = "none" if session.dead else "running"
            threading.Thread(
                target=self._play,
                args=(session_id, session, Path(payload["agent_dir"])),
                daemon=True,
            ).start()
            return {
                "accepted": True,
                "launch": session_id,
                "invocation_id": payload.get("invocation_id"),
            }
        if action == "status":
            return {"state": self.states.get(session_id, "none"), "launch": session_id}
        return {"error": "unknown action"}

    def stop(self, runtime_arn: str, session_id: str, qualifier: str = "live") -> None:
        self.stops.append((runtime_arn, session_id, qualifier))
        self._finish(session_id)

    def _finish(self, session_id: str) -> None:
        with self._lock:
            if session_id in self._open:
                self._open.discard(session_id)
                self.live -= 1

    def _play(self, session_id: str, session: FakeSession, agent_dir: Path) -> None:
        started = {"launch_id": session_id, "started_at": time.time()}
        _dump(agent_dir / LAUNCH_FILE, started)
        if session.trace:
            with (agent_dir / "trace.jsonl").open("a", encoding="utf-8") as fh:
                for event in session.trace:
                    fh.write(json.dumps(event) + "\n")
        if session.hang or session.dead:
            return
        time.sleep(session.delay)
        if session.usage is not None:
            (agent_dir / "usage.json").write_text(json.dumps(session.usage), encoding="utf-8")
        if session.output == "auto":
            spec = AgentSpec.from_json(
                json.loads((agent_dir / INPUT_DIR / "agent.json").read_text(encoding="utf-8"))
            )
            write_agent_output(agent_dir, _artifact_for(spec))
        elif isinstance(session.output, AgentOutput):
            write_agent_output(agent_dir, session.output)
        _dump(
            agent_dir / LAUNCH_FILE,
            {
                **started,
                "exit_code": session.exit_code,
                "finished_at": time.time(),
                "stderr_tail": STDERR_LAST_LINE,
            },
        )
        self.states[session_id] = "finished"
        self._finish(session_id)


def _dispatcher(
    tmp_path: Path,
    client: FakeSessionClient,
    settings: Settings | None = None,
    **kwargs: Any,
) -> tuple[AgentCoreDispatcher, dict[str, Any]]:
    settings = settings or _settings(tmp_path)
    ledger = new_run(settings, "run-1")
    options: dict[str, Any] = {"runtime_arns": dict(ARNS), "poll_s": 0.01, **kwargs}
    return AgentCoreDispatcher(settings, ledger, client=client, **options), ledger


def _rows(ledger: dict[str, Any]) -> list[dict[str, Any]]:
    path = Path(ledger["run_dir"]) / LAUNCHES_FILE
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _container_events(ledger: dict[str, Any]) -> list[dict[str, Any]]:
    return [e for e in read_trace(ledger) if e.get("node") == CONTAINER_NODE]


def test_launch_invokes_the_kind_runtime_and_reads_output(tmp_path: Path) -> None:
    client = FakeSessionClient()
    m2 = tmp_path / "efs" / "m2"
    settings = _settings(tmp_path, AA_MAVEN_CACHE_DIR=str(m2))
    overrides = {"settings": {"max_concurrent_developers": 3}, "roles": {"business": {}}}
    invocation = "aa-20261025T1800-" + "f" * 32
    d, ledger = _dispatcher(
        tmp_path, client, settings, overrides=overrides, invocation_id=invocation
    )
    agent = d.role_agent("business")
    assert isinstance(agent, ContainedAgent) and agent.contained is True
    result = asyncio.run(agent.invoke_async("Write the requirements."))
    assert isinstance(result.structured_output, RequirementSet)
    runs = client.runs()
    assert len(runs) == 1, "one session per launch"
    arn, session_id, payload = runs[0]
    assert arn == ARNS["business"], "the kind's runtime: the business role runs in aa_business"
    agent_dir = Path(ledger["run_dir"]) / AGENTS_DIR / "role-business-1"
    assert payload == {
        "action": "run",
        "agent_dir": str(agent_dir),
        "workspace": ledger["workspace"],
        "shared": ledger["shared"],
        "invocation_id": invocation,
        "launch_id": session_id,
        "label": "business",
        "kind": KIND_ROLE,
        "role": "business",
        "story": None,
        "job": None,
        "attempt": 1,
    }
    assert client.probes() == [], "a session that ends inside the probe interval is never probed"
    inp = agent_dir / INPUT_DIR
    assert (inp / "task.json").exists() and (inp / "agent.json").exists()
    assert json.loads((inp / OVERRIDES_FILE).read_text(encoding="utf-8")) == overrides
    written = json.loads((inp / SETTINGS_FILE).read_text(encoding="utf-8"))
    assert written["runs_dir"] == str(agent_dir / "runs"), "the EFS variant: under the agent dir"
    assert written["artifacts_dir"] == str(agent_dir / "artifacts")
    assert written["maven_cache_dir"] == str(m2), "the shared cache path both sides see"
    assert written["contained_roles"] is False and written["fan_out_developers"] is False
    rows = _rows(ledger)
    assert [r["status"] for r in rows] == [PHASE_LAUNCHED, PHASE_EXITED]
    assert rows[1]["exit_code"] == 0 and rows[1]["kind"] == KIND_ROLE
    assert rows[1]["name"] == session_id and rows[1]["stderr_tail"] == STDERR_LAST_LINE
    assert (agent_dir / STDERR_FILE).read_text(encoding="utf-8") == STDERR_LAST_LINE
    events = _container_events(ledger)
    assert [e["phase"] for e in events if e["phase"] != PHASE_CREDENTIALS_SKIPPED] == [
        PHASE_LAUNCHED,
        PHASE_EXITED,
    ]
    assert agent.last_outcome is not None and agent.last_outcome.status == PHASE_EXITED
    assert agent.last_outcome.name == session_id
    assert d.launches == [session_id] and client.stops == []
    assert d.runtime == BACKEND_AGENTCORE, "never probed for docker"


def test_session_ids_are_long_enough_and_recorded(tmp_path: Path) -> None:
    fixed = uuid.UUID(int=0x1234)
    sid = session_id_for(
        "smoketest-multi-company-v1-25102026T0516", "child", "S-1", 2, token=lambda: fixed
    )
    assert sid == f"smoketes-child-S-1-2-{fixed.hex}", "<run8>-<kind>-<ident>-<attempt>-<uuid4 hex>"
    assert SESSION_ID_MIN <= len(sid) <= SESSION_ID_MAX and SESSION_ID_CHARS.match(sid)
    odd = session_id_for("run 1", "researcher", "architect_design/2 ✓", 1)
    assert SESSION_ID_CHARS.match(odd) and len(odd) >= SESSION_ID_MIN
    assert odd.startswith("run-1-researcher-architect_design-2-1-")
    long = session_id_for("run-1", "child", "S" * 400, 1)
    assert len(long) == SESSION_ID_MAX and re.search(r"-1-[0-9a-f]{32}$", long)
    assert session_id_for("r", "role", "x", 1) != session_id_for("r", "role", "x", 1)

    client = FakeSessionClient()
    d, ledger = _dispatcher(tmp_path, client)
    asyncio.run(d.build_child("S-1").invoke_async("build"))
    asyncio.run(d.build_child("S-1").invoke_async("again"))
    ids = [call[1] for call in client.runs()]
    assert len(set(ids)) == 2, "unique per attempt"
    for sid in ids:
        assert len(sid) >= SESSION_ID_MIN and SESSION_ID_CHARS.match(sid)
    assert ids[0].startswith("run-1-child-S-1-1-") and ids[1].startswith("run-1-child-S-1-2-")
    rows = _rows(ledger)
    assert [(r["status"], r["session_id"]) for r in rows] == [
        (PHASE_LAUNCHED, ids[0]),
        (PHASE_EXITED, ids[0]),
        (PHASE_LAUNCHED, ids[1]),
        (PHASE_EXITED, ids[1]),
    ]
    containers_columns = {
        "name",
        "kind",
        "role",
        "label",
        "story",
        "job",
        "attempt",
        "image",
        "status",
        "exit_code",
        "elapsed_s",
        "at",
    }
    for row in rows:
        assert containers_columns <= set(row), "containers.jsonl's columns"
        assert row["backend"] == BACKEND_AGENTCORE
        assert row["runtime_arn"] == ARNS["developer"] and row["name"] == row["session_id"]
        assert row["story"] == "S-1" and row["label"] == "developer[S-1]"
    events = [e for e in _container_events(ledger) if e["phase"] in (PHASE_LAUNCHED, PHASE_EXITED)]
    assert [(e["phase"], e["session_id"]) for e in events] == [
        (r["status"], r["session_id"]) for r in rows
    ]
    for event in events:
        assert event["backend"] == BACKEND_AGENTCORE and event["runtime_arn"] == ARNS["developer"]
        assert event["name"] == event["session_id"]
    assert not (
        Path(ledger["run_dir"]) / CONTAINERS_FILE
    ).exists(), "launches.jsonl, not containers"


def test_caps_timeout_and_cancel(tmp_path: Path) -> None:
    # Three children under a cap of two: never more than two sessions open at once.
    client = FakeSessionClient(lambda sid, payload: FakeSession(delay=0.05))
    settings = _settings(tmp_path, AA_MAX_CONCURRENT_DEVELOPERS="2")
    d, _ledger = _dispatcher(tmp_path, client, settings)

    async def go() -> None:
        children = [d.build_child(sid) for sid in ("S-1", "S-2", "S-3")]
        results = await asyncio.gather(*(c.invoke_async(f"build {c}") for c in children))
        assert all(isinstance(r.structured_output, TaskPlan) for r in results)

    asyncio.run(go())
    assert client.max_live == 2 and len(client.runs()) == 3 and client.stops == []
    assert {call[0] for call in client.runs()} == {ARNS["developer"]}

    # A hanging session under AA_AGENT_TIMEOUT_S=1: stopped, recorded `timeout`, the kind's failure.
    hanging = FakeSessionClient(lambda sid, payload: FakeSession(hang=True))
    d2, ledger2 = _dispatcher(
        tmp_path / "t", hanging, _settings(tmp_path / "t", AA_AGENT_TIMEOUT_S="1")
    )
    with pytest.raises(ContainerFailed, match="timeout"):
        asyncio.run(d2.role_agent("architect_design").invoke_async("design"))
    sid2 = hanging.runs()[0][1]
    assert hanging.stops == [(ARNS["architect"], sid2, "live")]
    assert [r["status"] for r in _rows(ledger2)] == [PHASE_LAUNCHED, PHASE_TIMEOUT]
    assert _container_events(ledger2)[-1]["phase"] == PHASE_TIMEOUT
    assert d2._sessions == {}

    # A cancelled launch: stopped, recorded `killed`, the cancellation propagates.
    cancelled = FakeSessionClient(lambda sid, payload: FakeSession(hang=True))
    d3, ledger3 = _dispatcher(tmp_path / "c", cancelled)

    async def cancellation_path() -> None:
        launch = asyncio.create_task(d3.build_child("S-9").invoke_async("x"))
        while not d3._sessions:
            await asyncio.sleep(0.005)
        launch.cancel()
        with pytest.raises(asyncio.CancelledError):
            await launch

    asyncio.run(cancellation_path())
    sid3 = cancelled.runs()[0][1]
    assert cancelled.stops == [(ARNS["developer"], sid3, "live")]
    assert _rows(ledger3)[-1]["status"] == PHASE_KILLED and d3._sessions == {}

    # cancel_all stops every live session and the launch ends as the kind's failure.
    everyone = FakeSessionClient(lambda sid, payload: FakeSession(hang=True))
    d4, ledger4 = _dispatcher(tmp_path / "a", everyone)

    async def cancel_all_path() -> None:
        launch = asyncio.create_task(d4.role_agent("business").invoke_async("x"))
        while not d4._sessions:
            await asyncio.sleep(0.005)
        stopped = await d4.cancel_all()
        assert stopped == [everyone.runs()[0][1]]
        with pytest.raises(ContainerFailed, match="stopped"):
            await launch

    asyncio.run(cancel_all_path())
    sid4 = everyone.runs()[0][1]
    assert everyone.stops == [(ARNS["business"], sid4, "live")]
    assert _rows(ledger4)[-1]["status"] == PHASE_EXITED and d4._sessions == {}


def test_dead_session_is_the_kinds_failure(tmp_path: Path) -> None:
    client = FakeSessionClient(lambda sid, payload: FakeSession(dead=True))
    d, ledger = _dispatcher(tmp_path, client, status_probe_s=0.02)
    with pytest.raises(ContainerFailed) as info:
        asyncio.run(d.role_agent("business").invoke_async("x"))
    sid = client.runs()[0][1]
    message = str(info.value)
    assert sid in message and "none" in message, "the failure names the dead session"
    assert len(client.probes(sid)) == 2, "`none` twice, then dead"
    rows = _rows(ledger)
    assert [r["status"] for r in rows] == [PHASE_LAUNCHED, PHASE_EXITED]
    assert rows[1]["exit_code"] == -1 and sid in rows[1]["stderr_tail"]
    assert client.stops == [
        (ARNS["business"], sid, "live")
    ], "the microVM that answered is released"
    assert d._sessions == {}
    # A live session that keeps answering `running` is never declared dead by the probe.
    alive = FakeSessionClient(lambda sid, payload: FakeSession(delay=0.1))
    d2, _ledger2 = _dispatcher(tmp_path / "live", alive, status_probe_s=0.02)
    result = asyncio.run(d2.role_agent("business").invoke_async("x"))
    assert isinstance(result.structured_output, RequirementSet)
    assert alive.probes() and alive.stops == []


def test_sweep_stops_recorded_live_sessions_only(tmp_path: Path) -> None:
    client = FakeSessionClient()
    d, ledger = _dispatcher(tmp_path, client)
    asyncio.run(d.role_agent("business").invoke_async("x"))
    finished = client.runs()[0][1]
    # A second launch recorded `launched` by a dispatcher that never wrote its terminal row.
    orphan = session_id_for("run-1", "child", "S-7", 1)
    row = dict(_rows(ledger)[0])
    row.update(
        {
            "name": orphan,
            "session_id": orphan,
            "kind": "child",
            "role": "developer",
            "label": "developer[S-7]",
            "story": "S-7",
            "runtime_arn": ARNS["developer"],
        }
    )
    with (Path(ledger["run_dir"]) / LAUNCHES_FILE).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")
    assert d.sweep() == [orphan]
    assert client.stops == [(ARNS["developer"], orphan, "live")], "the finished one is left alone"
    assert finished not in [s[1] for s in client.stops]
    swept = [e for e in _container_events(ledger) if e["phase"] == PHASE_SWEPT]
    assert len(swept) == 1
    assert swept[0]["ids"] == [orphan] and swept[0]["removed"] == 1
    assert swept[0]["backend"] == BACKEND_AGENTCORE
    assert _rows(ledger)[-1]["status"] == PHASE_SWEPT and _rows(ledger)[-1]["session_id"] == orphan
    # Idempotent: the swept row is terminal, so a second sweep stops nothing.
    assert d.sweep() == [] and len(client.stops) == 1
    # A run that never launched has nothing to sweep and does not raise.
    empty, ledger_empty = _dispatcher(tmp_path / "e", FakeSessionClient())
    assert empty.sweep() == []
    assert [e["removed"] for e in _container_events(ledger_empty) if e["phase"] == PHASE_SWEPT] == [
        0
    ]


def test_credentials_skipped_once_and_no_secret_in_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*args: Any, **kwargs: Any) -> dict[str, str]:
        raise AssertionError("launch_credentials must never be called on the AgentCore backend")

    monkeypatch.setattr(parent_module, "launch_credentials", refuse)
    monkeypatch.setattr(credentials_module, "launch_credentials", refuse)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAAGENTCORE")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", SECRET)
    monkeypatch.setenv("AWS_SESSION_TOKEN", "tok-agentcore-7b8c")
    client = FakeSessionClient()
    d, ledger = _dispatcher(tmp_path, client)
    asyncio.run(d.role_agent("business").invoke_async("x"))
    asyncio.run(d.build_child("S-1").invoke_async("y"))
    events = _container_events(ledger)
    skipped = [e for e in events if e["phase"] == PHASE_CREDENTIALS_SKIPPED]
    assert len(skipped) == 1, "one credentials_skipped event per run, not per launch"
    assert "execution role" in skipped[0]["reason"] and skipped[0]["backend"] == BACKEND_AGENTCORE
    phases = [e["phase"] for e in events]
    assert phases.index(PHASE_CREDENTIALS_SKIPPED) < phases.index(PHASE_LAUNCHED)
    run_dir = Path(ledger["run_dir"])
    recorded = (run_dir / LAUNCHES_FILE).read_text(encoding="utf-8")
    recorded += (run_dir / "trace.jsonl").read_text(encoding="utf-8")
    for agent_dir in (run_dir / AGENTS_DIR).iterdir():
        for path in agent_dir.rglob("*"):
            if path.is_file():
                recorded += path.read_text(encoding="utf-8")
    for call in client.invocations:
        recorded += json.dumps(call[2])
    for value in (SECRET, "AKIAAGENTCORE", "tok-agentcore-7b8c"):
        assert value not in recorded


def test_usage_fold_and_trace_merge_are_inherited(tmp_path: Path) -> None:
    usage = {
        "usage_by_role": {"developer[S-1]": {"inputTokens": 100, "outputTokens": 10}},
        "activity_by_role": {"developer[S-1]": {"tool_calls": 3}},
        "context_by_role": {"developer[S-1]": {"peak": 5000}},
        "agent_usage": {"inputTokens": 100, "outputTokens": 10, "totalTokens": 110},
    }
    lines = [
        {"node": "tool", "phase": "attempt", "role": "developer[S-1]", "seq": 1, "tool": "search"},
        {"node": "tool", "phase": "result", "role": "developer[S-1]", "seq": 1, "tool": "search"},
        {"node": "guardrail", "phase": "relocated", "role": "developer[S-1]", "seq": 2},
    ]
    client = FakeSessionClient(
        lambda sid, payload: FakeSession(usage=usage, trace=lines, delay=0.03)
    )
    d, ledger = _dispatcher(tmp_path, client)
    child = d.build_child("S-1")
    asyncio.run(child.invoke_async("x"))
    sid = client.runs()[0][1]
    assert ledger[USAGE_KEY]["developer[S-1]"] == {"inputTokens": 100, "outputTokens": 10}
    assert ledger["activity_by_role"]["developer[S-1]"] == {"tool_calls": 3}
    assert child.event_loop_metrics.accumulated_usage == {
        "inputTokens": 100,
        "outputTokens": 10,
        "totalTokens": 110,
    }
    merged = [e for e in read_trace(ledger) if "container" in e]
    assert [e["seq"] for e in merged] == [1, 1, 2], "the session's own seq is kept for pairing"
    assert [e["run_seq"] for e in merged] == [1, 2, 3], "and the run-level order is monotone"
    assert {e["container"] for e in merged} == {sid}, "`container` names the session"
    # A retry adds to the label's total and continues the run-level count.
    asyncio.run(d.build_child("S-1").invoke_async("again"))
    assert ledger[USAGE_KEY]["developer[S-1]"] == {"inputTokens": 200, "outputTokens": 20}
    assert ledger["context_by_role"]["developer[S-1]"] == {"peak": 10000}
    merged = [e for e in read_trace(ledger) if "container" in e]
    assert [e["run_seq"] for e in merged] == [1, 2, 3, 4, 5, 6]
    assert {e["container"] for e in merged} == {call[1] for call in client.runs()}


def test_missing_runtime_arn_is_named(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = FakeSessionClient()
    settings = _settings(tmp_path)
    ledger = new_run(settings, "run-1")
    d = AgentCoreDispatcher(
        settings, ledger, client=client, runtime_arns={"business": ARNS["business"]}, poll_s=0.01
    )
    with pytest.raises(ContainerFailed, match=re.escape(runtime_arn_env("developer"))):
        asyncio.run(d.build_child("S-1").invoke_async("x"))
    assert client.invocations == [], "refused before any session"
    run_dir = Path(ledger["run_dir"])
    assert not (run_dir / LAUNCHES_FILE).exists() and not (run_dir / AGENTS_DIR).exists()
    # The default table reads AA_AGENTCORE_RUNTIME_ARN_<RUNTIME> for the three role runtimes.
    for runtime in ("business", "architect", "developer", "arm", "orchestrator"):
        monkeypatch.delenv(runtime_arn_env(runtime), raising=False)
    monkeypatch.setenv(runtime_arn_env("business"), ARNS["business"])
    ledger2 = new_run(settings, "run-2")
    ledger2["invocation_id"] = "aa-20261025T1800-" + "e" * 32
    from_env = AgentCoreDispatcher(settings, ledger2, client=client, poll_s=0.01)
    assert from_env.runtime_arns == {"business": ARNS["business"]}
    assert from_env.invocation_id == ledger2["invocation_id"], "the ledger's invocation id"
    asyncio.run(from_env.role_agent("business").invoke_async("x"))
    assert len(client.runs()) == 1 and client.runs()[0][0] == ARNS["business"]
    with pytest.raises(ContainerFailed, match="AA_AGENTCORE_RUNTIME_ARN_DEVELOPER"):
        asyncio.run(from_env.integration_agent().invoke_async("x"))
    with pytest.raises(ContainerFailed, match="AA_AGENTCORE_RUNTIME_ARN_ARCHITECT"):
        asyncio.run(from_env.build_researcher("architect_design")(1, 1).invoke_async("x"))
    assert len(client.runs()) == 1
    # Without an invocation id anywhere, the run id stands in.
    assert AgentCoreDispatcher(
        settings, new_run(settings, "run-3"), client=client
    ).invocation_id == ("run-3")


def test_boto3_session_client_call_shape_over_a_fake_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`boto3` is imported inside `Boto3SessionClient` only (the host suite never pays for it), and the
    two data-plane calls carry the shapes the botocore model wants."""
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    for node in tree.body:
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        assert not any(n.split(".")[0] in {"boto3", "botocore"} for n in names), ast.dump(node)
    calls: list[dict[str, Any]] = []
    stops: list[dict[str, Any]] = []
    constructed: list[tuple[str, dict[str, Any]]] = []
    bodies = iter([b'{"accepted": true, "launch": "x"}', b"", b"[1, 2]"])

    class FakeClient:
        def invoke_agent_runtime(self, **kwargs: Any) -> dict[str, Any]:
            calls.append(kwargs)
            return {
                "statusCode": 200,
                "contentType": "application/json",
                "response": io.BytesIO(next(bodies)),
            }

        def stop_runtime_session(self, **kwargs: Any) -> dict[str, Any]:
            stops.append(kwargs)
            return {"statusCode": 200}

    fake_boto3 = types.ModuleType("boto3")

    def fake_client(service: str, **kwargs: Any) -> FakeClient:
        constructed.append((service, kwargs))
        return FakeClient()

    fake_boto3.client = fake_client  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "boto3", fake_boto3)

    client = Boto3SessionClient(region="eu-west-1")
    assert constructed == [], "built on first use, not at construction"
    sid = session_id_for("run-1", "role", "business", 1)
    payload = {"action": "run", "agent_dir": "/mnt/aa/runs/run-1/agents/role-business-1"}
    assert client.invoke(ARNS["business"], sid, payload) == {"accepted": True, "launch": "x"}
    assert constructed == [("bedrock-agentcore", {"region_name": "eu-west-1"})]
    assert calls == [
        {
            "agentRuntimeArn": ARNS["business"],
            "runtimeSessionId": sid,
            "qualifier": "live",
            "contentType": "application/json",
            "accept": "application/json",
            "payload": json.dumps(payload).encode("utf-8"),
        }
    ]
    assert client.invoke(ARNS["business"], sid, {"action": "status"}) == {}, "an empty body"
    assert "error" in client.invoke(ARNS["business"], sid, {"action": "status"}), "not an object"
    client.stop(ARNS["business"], sid)
    assert stops == [
        {"agentRuntimeArn": ARNS["business"], "runtimeSessionId": sid, "qualifier": "live"}
    ]
    assert len(constructed) == 1, "one client, reused"
    assert Boto3SessionClient().region is None, "boto3's own region resolution when none is given"
