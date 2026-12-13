"""The AgentCore servers: the
runtime app shim (`runtime_app`: the SDK's `BedrockAgentCoreApp` surface as a protocol, `FakeApp` for
the host suite, `build_app` naming the missing extra), the role runtimes' `agent_server` (one launch per
session, accepted at once, `HealthyBusy` while the worker runs, every path under `/mnt/aa/runs/`, the
settings merge before `run_agent`, memory wired only with `AA_AGENTCORE_MEMORY_ID`) and the arm
runtime's `arm_server` (the harness's argv from `arm-launch.json`, stdout into the stream file,
`arm-exit.json`, only the platform's credential-provider variables reach the child).

Everything runs on `FakeApp`, a fake `run_agent` and a fake memory client: no SDK, no network, no
docker. `arm_server.py`, `runtime_app.py`, `constants.py`, `efs.py` and the two package `__init__.py`
are pinned to Python 3.12 syntax and to the standard library (+ `bedrock_agentcore`), because the arm
image runs them on `/usr/bin/python3.12`.
"""

from __future__ import annotations

import ast
import itertools
import json
import os
import resource
import sys
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import context_hook
from autonomous_agent.agent_protocol import (
    INPUT_DIR,
    SETTINGS_FILE,
    SPEC_FILE,
    AgentOutput,
    settings_from_json,
    settings_to_json,
)
from autonomous_agent.config import RoleModel, Settings
from autonomous_agent.roles.factory import build_roles
from extensions.agentcore import agent_server, arm_server, runtime_app
from extensions.agentcore.constants import (
    ARM_EXIT_FILE,
    ARM_LAUNCH_FILE,
    LAUNCH_FILE,
    MEMORY_ID_ENV,
    OVERRIDES_FILE,
    REGION_ENV,
    SETTINGS_SOURCES_FILE,
)
from extensions.agentcore.runtime_app import FakeApp

ROOT = Path(__file__).resolve().parents[2]
INVOCATION_ID = "aa-25102026T1800-0123456789abcdef0123456789abcdef"
LAUNCH_ID = "smoketes-role-business-1-0123456789abcdef0123456789abcdef"
RUN_ID = "smoketest-contacts-limit-v2-25102026T1800"


def _spelled(*parts: str) -> str:
    """A fixture value put together from its parts: one fixed string per test run."""
    return "".join(parts)


#: AWS's documented example secret - the shape a real one takes, never a real one.
EXAMPLE_SECRET_KEY = _spelled("wJalrXUtnFEMI/", "K7MDENG/", "bPxRfiCYEXAMPLEKEY")
EXAMPLE_ACCESS_KEY_ID = "AKIAIOSFODNN7EXAMPLE"


# -- fixtures and helpers -----------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _no_memory_sink_leaks() -> Iterator[None]:
    """The agent server installs the bounder's default sink per launch and restores it; a failing
    test must not leave one behind for the next."""
    previous = context_hook.set_memory_sink(None)
    yield
    context_hook.set_memory_sink(previous)


def _base_settings() -> Settings:
    return Settings(
        lorekeeper_python=Path("/opt/lk/bin/python"),
        models={
            "business": RoleModel(id="b"),
            "architect_design": RoleModel(id="a", read_timeout=900),
            "developer": RoleModel(id="d", max_tokens=1000),
        },
    )


def _layout(tmp_path: Path, *, agent: str = "business-1") -> tuple[Path, Path, Path, Path]:
    """`<root>/runs/<run>/agents/<agent>/input/{settings.json, agent.json}`, the run's `workspace/`
    and `shared/`, and a `corpora/` directory nothing may be launched from."""
    root = tmp_path / "aa"
    run_dir = root / "runs" / RUN_ID
    agent_dir = run_dir / "agents" / agent
    (agent_dir / INPUT_DIR).mkdir(parents=True)
    (agent_dir / INPUT_DIR / SETTINGS_FILE).write_text(
        json.dumps(settings_to_json(_base_settings()), indent=2), encoding="utf-8"
    )
    (agent_dir / INPUT_DIR / SPEC_FILE).write_text(
        json.dumps({"kind": "role", "role": "business", "label": "business"}), encoding="utf-8"
    )
    workspace, shared = run_dir / "workspace", run_dir / "shared"
    workspace.mkdir()
    shared.mkdir()
    (root / "corpora" / "x").mkdir(parents=True)
    return root, agent_dir, workspace, shared


def _run_payload(agent_dir: Path, workspace: Path, shared: Path, **extra: Any) -> dict[str, Any]:
    return {
        "action": "run",
        "agent_dir": str(agent_dir),
        "workspace": str(workspace),
        "shared": str(shared),
        "invocation_id": INVOCATION_ID,
        "launch_id": LAUNCH_ID,
        "label": "business",
        "kind": "role",
        "role": "business",
        **extra,
    }


def _clock() -> Callable[[], float]:
    ticks = itertools.count(100)
    return lambda: float(next(ticks))


class BlockingRunAgent:
    """A `run_agent` stand-in that blocks on an event and records what it was handed."""

    def __init__(self, *, ok: bool = False) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self.calls: list[dict[str, Any]] = []
        self.sink_seen: Any = "unset"
        self.settings_seen: dict[str, Any] | None = None
        self.nofile_seen: tuple[int, int] | None = None
        self.ok = ok

    def __call__(self, agent_dir: Path, **kwargs: Any) -> AgentOutput:
        self.calls.append({"agent_dir": agent_dir, **kwargs})
        self.sink_seen = context_hook._default_sink
        self.nofile_seen = resource.getrlimit(resource.RLIMIT_NOFILE)
        settings_path = agent_dir / INPUT_DIR / SETTINGS_FILE
        if settings_path.is_file():
            self.settings_seen = json.loads(settings_path.read_text(encoding="utf-8"))
        self.entered.set()
        assert self.release.wait(20), "the test never released the worker"
        return AgentOutput(ok=self.ok, model="Requirements" if self.ok else "", failure="stand-in")


class FakeMemoryClient:
    """The four calls of `MemoryClientLike`, recorded; `create_event` answers an event id."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def create_event(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("create_event", kwargs))
        return {"event": {"eventId": f"{len(self.calls)}#abc"}}

    def get_event(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("get_event", kwargs))
        return {"event": {"eventId": kwargs.get("eventId", ""), "payload": []}}

    def list_events(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("list_events", kwargs))
        return {"events": []}

    def retrieve_memory_records(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("retrieve_memory_records", kwargs))
        return {"memoryRecordSummaries": []}


def _launch_json(agent_dir: Path) -> dict[str, Any]:
    return json.loads((agent_dir / LAUNCH_FILE).read_text(encoding="utf-8"))


def _join(state: agent_server.ServerState | arm_server.ServerState) -> None:
    launch = state.launch
    assert launch is not None and launch.thread is not None
    launch.thread.join(30)
    assert not launch.thread.is_alive(), "the worker did not end"


# -- the agent server ---------------------------------------------------------------------------------


def test_run_accepts_at_once_and_ping_is_busy_until_the_worker_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(MEMORY_ID_ENV, raising=False)
    root, agent_dir, workspace, shared = _layout(tmp_path)
    link, _ = _image_shaped_link(tmp_path / "image")  # the image's re-pointable /workspace
    fake = BlockingRunAgent(ok=False)
    app = FakeApp()
    state = agent_server.ServerState(app=app)
    clock = _clock()

    # Before any launch: nothing running, nothing to report, the session is healthy.
    assert agent_server.ping_status(state) == "Healthy"
    assert agent_server.handle_invocation(
        {"action": "status"}, None, state=state, root=root, container_workspace=link
    ) == {
        "state": "none",
        "exit_code": None,
        "launch": None,
    }
    assert agent_server.handle_invocation({"action": "frobnicate"}, None, state=state) == {
        "error": "unknown action"
    }
    assert agent_server.handle_invocation(None, None, state=state) == {"error": "unknown action"}

    answer = agent_server.handle_invocation(
        _run_payload(agent_dir, workspace, shared),
        None,
        state=state,
        run_agent=fake,
        root=root,
        container_workspace=link,
        clock=clock,
    )
    # Accepted at once, while the worker is still blocked inside run_agent.
    assert answer == {"accepted": True, "launch": LAUNCH_ID, "invocation_id": INVOCATION_ID}
    assert fake.entered.wait(20)
    assert agent_server.ping_status(state) == "HealthyBusy"
    assert agent_server.handle_invocation({"action": "status"}, None, state=state) == {
        "state": "running",
        "exit_code": None,
        "launch": LAUNCH_ID,
    }
    # The task is open on the app (what keeps the session from being recycled) and launch.json
    # carries the start but no end yet.
    assert app.active_tasks == [1]
    started = _launch_json(agent_dir)
    assert started["launch_id"] == LAUNCH_ID and started["invocation_id"] == INVOCATION_ID
    assert started["started_at"] == 100.0
    assert "exit_code" not in started and "finished_at" not in started
    # run_agent got the validated paths, the default roles builder and no memory sink.
    assert len(fake.calls) == 1
    call = fake.calls[0]
    assert call["agent_dir"] == agent_dir.resolve()
    assert call["workspace"] == workspace.resolve() and call["shared"] == shared.resolve()
    assert call["roles_builder"] is build_roles
    assert fake.sink_seen is None

    fake.release.set()
    _join(state)
    assert agent_server.ping_status(state) == "Healthy"
    assert agent_server.handle_invocation({"action": "status"}, None, state=state) == {
        "state": "finished",
        "exit_code": 1,
        "launch": LAUNCH_ID,
    }
    finished = _launch_json(agent_dir)
    assert finished["exit_code"] == 1 and finished["finished_at"] == 101.0
    assert finished["started_at"] == 100.0 and finished["launch_id"] == LAUNCH_ID
    assert app.completed == [1] and app.active_tasks == []
    assert state.launch is not None and state.launch.exit_code == 1

    # An `ok` output is exit 0, exactly as `agent_main.main` maps it.
    root2, agent_dir2, workspace2, shared2 = _layout(tmp_path / "second")
    fake2 = BlockingRunAgent(ok=True)
    fake2.release.set()
    state2 = agent_server.ServerState(app=FakeApp())
    assert agent_server.handle_invocation(
        _run_payload(agent_dir2, workspace2, shared2),
        None,
        state=state2,
        run_agent=fake2,
        root=root2,
        container_workspace=link,
        clock=_clock(),
    )["accepted"]
    _join(state2)
    assert _launch_json(agent_dir2)["exit_code"] == 0
    assert (
        agent_server.handle_invocation({"action": "status"}, None, state=state2)["exit_code"] == 0
    )


def test_refuses_paths_outside_runs_and_a_second_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(MEMORY_ID_ENV, raising=False)
    root, agent_dir, workspace, shared = _layout(tmp_path)
    link, _ = _image_shaped_link(tmp_path / "image")  # the image's re-pointable /workspace
    fake = BlockingRunAgent()
    state = agent_server.ServerState(app=FakeApp())

    def attempt(payload: dict[str, Any]) -> dict[str, Any]:
        return agent_server.handle_invocation(
            payload,
            None,
            state=state,
            run_agent=fake,
            root=root,
            container_workspace=link,
            clock=_clock(),
        )

    # Outside runs/, a `..` segment, a run-relative path, a missing agent_dir: refused by name, nothing
    # started, the session still free.
    outside = attempt(_run_payload(root / "corpora" / "x", workspace, shared))
    assert outside["accepted"] is False and outside["reason"] == "path"
    assert "corpora" in outside["detail"]
    dotted = attempt(
        _run_payload(agent_dir.parent / ".." / "agents" / "business-1", workspace, shared)
    )
    assert dotted["accepted"] is False and dotted["reason"] == "path"
    relative = attempt(
        _run_payload(Path("runs") / RUN_ID / "agents" / "business-1", workspace, shared)
    )
    assert relative["accepted"] is False and relative["reason"] == "path"
    workspace_out = attempt(_run_payload(agent_dir, root / "corpora" / "x", shared))
    assert workspace_out["accepted"] is False and workspace_out["reason"] == "path"
    shared_out = attempt(_run_payload(agent_dir, workspace, tmp_path / "elsewhere"))
    assert shared_out["accepted"] is False and shared_out["reason"] == "path"
    missing = attempt(_run_payload(agent_dir.with_name("never-written"), workspace, shared))
    assert missing["accepted"] is False and missing["reason"] == "path"
    no_dir = attempt({"action": "run", "invocation_id": INVOCATION_ID})
    assert no_dir["accepted"] is False and no_dir["reason"] == "path"
    assert fake.calls == [] and state.launch is None
    assert not (agent_dir / LAUNCH_FILE).exists()
    assert agent_server.ping_status(state) == "Healthy"

    # The first good launch is accepted; a second while it runs is refused as busy and names the
    # launch that holds the session; the one worker is untouched.
    first = attempt(_run_payload(agent_dir, workspace, shared))
    assert first["accepted"] is True
    assert fake.entered.wait(20)
    second = attempt(_run_payload(agent_dir, workspace, shared, launch_id="another-launch"))
    assert second == {"accepted": False, "reason": "busy", "launch": LAUNCH_ID}
    assert len(fake.calls) == 1
    assert (
        agent_server.handle_invocation({"action": "status"}, None, state=state)["state"]
        == "running"
    )

    # One session = one launch: after the worker ends the session still refuses a new launch.
    fake.release.set()
    _join(state)
    third = attempt(_run_payload(agent_dir, workspace, shared, launch_id="a-third-launch"))
    assert third["accepted"] is False and third["launch"] == LAUNCH_ID
    assert third["reason"] in {"busy", "finished"}
    assert len(fake.calls) == 1


def test_settings_merge_before_run_agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(MEMORY_ID_ENV, raising=False)
    root, agent_dir, workspace, shared = _layout(tmp_path)
    link, _ = _image_shaped_link(tmp_path / "image")  # the image's re-pointable /workspace
    config_root = tmp_path / "aa-config"
    (config_root / "business").mkdir(parents=True)
    (config_root / "business" / SETTINGS_FILE).write_text(
        json.dumps(
            {
                "segment_batch": 5,
                "max_concurrent_developers": 4,
                "models": {"business": {"id": "b-config", "max_tokens": 2000, "unset_reason": ""}},
            }
        ),
        encoding="utf-8",
    )
    # A type that is not this launch's must not leak in.
    (config_root / "developer").mkdir()
    (config_root / "developer" / SETTINGS_FILE).write_text(
        json.dumps({"segment_batch": 99}), encoding="utf-8"
    )
    (agent_dir / INPUT_DIR / OVERRIDES_FILE).write_text(
        json.dumps(
            {
                "settings": {"segment_batch": 7, "runs_dir": "/mnt/aa/runs"},
                "models": {"developer": {"max_tokens": 64000}},
                "env": {"AA_SEGMENT_WIDTH": "4"},
                "memory": {"cross_invocation": False},
            }
        ),
        encoding="utf-8",
    )
    fake = BlockingRunAgent()
    fake.release.set()
    state = agent_server.ServerState(app=FakeApp())
    answer = agent_server.handle_invocation(
        _run_payload(agent_dir, workspace, shared),
        None,
        state=state,
        run_agent=fake,
        root=root,
        container_workspace=link,
        config_root=config_root,
        clock=_clock(),
    )
    assert answer["accepted"] is True
    _join(state)

    # The rewritten input/settings.json: image -> config -> overrides.
    rewritten = settings_from_json(
        json.loads((agent_dir / INPUT_DIR / SETTINGS_FILE).read_text(encoding="utf-8"))
    )
    assert rewritten.segment_batch == 7  # overrides beat config (5) beat image
    assert rewritten.max_concurrent_developers == 4  # config beats image
    assert rewritten.runs_dir == Path("/mnt/aa/runs")
    assert rewritten.models["business"] == RoleModel(id="b-config", max_tokens=2000)
    assert rewritten.models["developer"] == RoleModel(id="d", max_tokens=64000)
    assert rewritten.models["architect_design"] == RoleModel(id="a", read_timeout=900)
    assert rewritten.lorekeeper_python == Path("/opt/lk/bin/python")  # image, untouched
    # settings_sources.json names the layer of every field, `models` expanded per role and field.
    sources = json.loads(
        (agent_dir / INPUT_DIR / SETTINGS_SOURCES_FILE).read_text(encoding="utf-8")
    )
    assert sources["segment_batch"] == "overrides"
    assert sources["max_concurrent_developers"] == "config"
    assert sources["runs_dir"] == "overrides"
    assert sources["lorekeeper_python"] == "image"
    assert sources["models.business.id"] == "config"
    assert sources["models.business.max_tokens"] == "config"
    assert sources["models.developer.max_tokens"] == "overrides"
    assert sources["models.developer.id"] == "image"
    assert set(sources.values()) <= {"image", "config", "overrides"}
    # The fake run_agent read the rewritten file, not the dispatcher's, and the overrides' `env`
    # reached the environment it was handed.
    assert fake.settings_seen is not None and fake.settings_seen["segment_batch"] == 7
    assert fake.calls[0]["env"]["AA_SEGMENT_WIDTH"] == "4"
    launch = _launch_json(agent_dir)
    assert launch["settings_layers"]["config"] == str(config_root / "business" / SETTINGS_FILE)
    assert launch["settings_layers"]["overrides"] == str(agent_dir / INPUT_DIR / OVERRIDES_FILE)

    # No config directory for the type and no overrides file: the file is rewritten unchanged, every
    # source `image`.
    root2, agent_dir2, workspace2, shared2 = _layout(tmp_path / "plain")
    before = (agent_dir2 / INPUT_DIR / SETTINGS_FILE).read_text(encoding="utf-8")
    fake2 = BlockingRunAgent()
    fake2.release.set()
    state2 = agent_server.ServerState(app=FakeApp())
    assert agent_server.handle_invocation(
        _run_payload(agent_dir2, workspace2, shared2),
        None,
        state=state2,
        run_agent=fake2,
        root=root2,
        container_workspace=link,
        config_root=tmp_path / "no-such-config-root",
        clock=_clock(),
    )["accepted"]
    _join(state2)
    assert settings_from_json(
        json.loads((agent_dir2 / INPUT_DIR / SETTINGS_FILE).read_text(encoding="utf-8"))
    ) == settings_from_json(json.loads(before))
    sources2 = json.loads(
        (agent_dir2 / INPUT_DIR / SETTINGS_SOURCES_FILE).read_text(encoding="utf-8")
    )
    assert set(sources2.values()) == {"image"}
    assert _launch_json(agent_dir2)["settings_layers"]["config"] is None

    # A malformed overrides document never starts a paid run: refused by name, run_agent not called.
    root3, agent_dir3, workspace3, shared3 = _layout(tmp_path / "bad")
    (agent_dir3 / INPUT_DIR / OVERRIDES_FILE).write_text(
        json.dumps({"settings": {"nope": 1}}), encoding="utf-8"
    )
    fake3 = BlockingRunAgent()
    state3 = agent_server.ServerState(app=FakeApp())
    refused = agent_server.handle_invocation(
        _run_payload(agent_dir3, workspace3, shared3),
        None,
        state=state3,
        run_agent=fake3,
        root=root3,
        container_workspace=link,
        config_root=config_root,
        clock=_clock(),
    )
    assert refused["accepted"] is False and refused["reason"] == "settings"
    assert "nope" in refused["detail"]
    assert fake3.calls == [] and state3.launch is None
    assert agent_server.ping_status(state3) == "Healthy"


def test_memory_recorder_is_wired_only_with_a_memory_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Without the id: build_roles itself, no sink, no memory block.
    monkeypatch.delenv(MEMORY_ID_ENV, raising=False)
    root, agent_dir, workspace, shared = _layout(tmp_path / "without")
    link, _ = _image_shaped_link(tmp_path / "image")  # the image's re-pointable /workspace
    fake = BlockingRunAgent()
    fake.release.set()
    client = FakeMemoryClient()
    factories: list[str | None] = []

    def client_factory(region: str | None) -> FakeMemoryClient:
        factories.append(region)
        return client

    state = agent_server.ServerState(app=FakeApp())
    assert agent_server.handle_invocation(
        _run_payload(agent_dir, workspace, shared),
        None,
        state=state,
        run_agent=fake,
        root=root,
        container_workspace=link,
        memory_client_factory=client_factory,
        clock=_clock(),
    )["accepted"]
    _join(state)
    assert fake.calls[0]["roles_builder"] is build_roles
    assert fake.sink_seen is None
    assert factories == [] and client.calls == []
    assert _launch_json(agent_dir)["memory"] is None

    # With the id (and the region): the memory builder wraps build_roles, the bounder's default sink
    # stores through the injected client under this invocation's actor and the launch's session, and
    # the sink is gone again when the launch ends.
    monkeypatch.setenv(MEMORY_ID_ENV, "mem-0123456789")
    monkeypatch.setenv(REGION_ENV, "eu-west-1")
    root2, agent_dir2, workspace2, shared2 = _layout(tmp_path / "with")
    fake2 = BlockingRunAgent()
    fake2.release.set()
    state2 = agent_server.ServerState(app=FakeApp())
    assert agent_server.handle_invocation(
        _run_payload(agent_dir2, workspace2, shared2),
        None,
        state=state2,
        run_agent=fake2,
        root=root2,
        container_workspace=link,
        memory_client_factory=client_factory,
        clock=_clock(),
    )["accepted"]
    _join(state2)
    builder = fake2.calls[0]["roles_builder"]
    assert builder is not build_roles
    assert getattr(builder, "__wrapped__", None) is build_roles  # roles_builder_with_memory(base)
    assert factories == ["eu-west-1"]
    sink = fake2.sink_seen
    assert callable(sink)
    handle = sink("search_code", "tooluse-1", "the full tool result")
    assert isinstance(handle, str) and handle.startswith("memory://")
    assert client.calls and client.calls[-1][0] == "create_event"
    stored = client.calls[-1][1]
    assert stored["memoryId"] == "mem-0123456789"
    assert stored["actorId"] == f"{INVOCATION_ID}/business"
    assert stored["sessionId"] == "".join(ch for ch in LAUNCH_ID if ch.isalnum())
    assert context_hook._default_sink is None  # restored after the launch
    memory_block = _launch_json(agent_dir2)["memory"]
    assert memory_block["memory_id"] == "mem-0123456789"
    assert memory_block["actor_id"] == f"{INVOCATION_ID}/business"
    assert memory_block["cross_invocation"] is False and memory_block["deviation"] is None
    trace2 = agent_dir2 / "trace.jsonl"
    deviation_events = (
        [json.loads(line) for line in trace2.read_text(encoding="utf-8").splitlines() if line]
        if trace2.exists()
        else []
    )
    assert not [e for e in deviation_events if e.get("phase") == "deviation"]

    # `memory.cross_invocation: true` in the overrides is a recorded deviation: in launch.json and as
    # a `memory`/`deviation` trace event in the agent directory, before run_agent.
    root3, agent_dir3, workspace3, shared3 = _layout(tmp_path / "wide")
    (agent_dir3 / INPUT_DIR / OVERRIDES_FILE).write_text(
        json.dumps({"memory": {"cross_invocation": True}}), encoding="utf-8"
    )
    fake3 = BlockingRunAgent()
    fake3.release.set()
    state3 = agent_server.ServerState(app=FakeApp())
    assert agent_server.handle_invocation(
        _run_payload(agent_dir3, workspace3, shared3),
        None,
        state=state3,
        run_agent=fake3,
        root=root3,
        container_workspace=link,
        memory_client_factory=client_factory,
        clock=_clock(),
    )["accepted"]
    _join(state3)
    wide = _launch_json(agent_dir3)["memory"]
    assert wide["cross_invocation"] is True
    assert wide["deviation"]["deviation"] == "memory_cross_invocation"
    assert wide["deviation"]["invocation_id"] == INVOCATION_ID
    events = [
        json.loads(line)
        for line in (agent_dir3 / "trace.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    deviations = [e for e in events if e.get("node") == "memory" and e.get("phase") == "deviation"]
    assert len(deviations) == 1
    assert deviations[0]["deviation"] == "memory_cross_invocation"
    assert deviations[0]["invocation_id"] == INVOCATION_ID and deviations[0]["role"] == "business"
    assert EXAMPLE_SECRET_KEY not in json.dumps(events)


# -- the arm server -----------------------------------------------------------------------------------


def _arm_layout(
    tmp_path: Path, argv: list[str], *, timeout_s: float | None = 60
) -> tuple[Path, Path]:
    root = tmp_path / "aa"
    run_dir = root / "runs" / RUN_ID
    cwd = run_dir / "wt-a-1"
    cwd.mkdir(parents=True)
    (root / "corpora").mkdir()
    launch_file = run_dir / ARM_LAUNCH_FILE
    launch_file.write_text(
        json.dumps(
            {
                "argv": argv,
                "cwd": str(cwd),
                "env": {
                    "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                    "HOME": str(run_dir / "home"),
                    "CLAUDE_CODE_USE_BEDROCK": "1",
                    "AWS_REGION": "us-east-1",
                    # A static key in the file is dropped too - the file is allow-listed upstream, the
                    # server does not trust that.
                    "AWS_ACCESS_KEY_ID": EXAMPLE_ACCESS_KEY_ID,
                },
                "stream_path": str(run_dir / "stream-a-1.jsonl"),
                "timeout_s": timeout_s,
                "invocation_id": INVOCATION_ID,
                "arm": "a",
                "trial": 1,
            }
        ),
        encoding="utf-8",
    )
    return root, launch_file


ECHO_SCRIPT = (
    "import json, os, sys\n"
    "print(json.dumps({'cwd': os.getcwd(), 'env': dict(os.environ)}))\n"
    "sys.stderr.write('a warning on stderr\\n')\n"
)


def test_arm_server_runs_the_argv_and_passes_only_provider_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AWS_CONTAINER_CREDENTIALS_FULL_URI", "http://localhost:9999/creds")
    monkeypatch.setenv("AWS_CONTAINER_AUTHORIZATION_TOKEN", "platform-token")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "eu-central-1")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", EXAMPLE_SECRET_KEY)
    monkeypatch.setenv("AWS_SESSION_TOKEN", "a-session-token")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", EXAMPLE_ACCESS_KEY_ID)
    monkeypatch.setenv("SOME_SERVER_ONLY_VARIABLE", "must-not-leak")
    monkeypatch.delenv("AWS_WEB_IDENTITY_TOKEN_FILE", raising=False)
    root, launch_file = _arm_layout(tmp_path, [sys.executable, "-c", ECHO_SCRIPT])
    app = FakeApp()
    state = arm_server.ServerState(app=app)
    clock = _clock()

    assert arm_server.ping_status(state) == "Healthy"
    assert arm_server.handle_invocation({"action": "status"}, None, state=state, root=root) == {
        "state": "none",
        "exit_code": None,
        "launch": None,
    }
    assert arm_server.handle_invocation({"action": "nope"}, None, state=state) == {
        "error": "unknown action"
    }
    answer = arm_server.handle_invocation(
        {"action": "run", "launch_file": str(launch_file)},
        None,
        state=state,
        root=root,
        clock=clock,
    )
    assert answer == {"accepted": True, "launch": "arm-a-1", "invocation_id": INVOCATION_ID}
    assert app.active_tasks == [1]
    _join(state)
    assert app.completed == [1]
    assert arm_server.ping_status(state) == "Healthy"
    assert arm_server.handle_invocation({"action": "status"}, None, state=state) == {
        "state": "finished",
        "exit_code": 0,
        "launch": "arm-a-1",
    }

    exit_record = json.loads(launch_file.with_name(ARM_EXIT_FILE).read_text(encoding="utf-8"))
    assert exit_record["returncode"] == 0 and exit_record["status"] == "exited"
    assert exit_record["stderr_tail"] == "a warning on stderr\n"
    assert exit_record["started_at"] == 100.0 and exit_record["finished_at"] == 101.0
    assert exit_record["invocation_id"] == INVOCATION_ID
    assert exit_record["arm"] == "a" and exit_record["trial"] == 1

    stream = (launch_file.parent / "stream-a-1.jsonl").read_text(encoding="utf-8")
    seen = json.loads(stream.strip().splitlines()[-1])
    assert seen["cwd"] == str((launch_file.parent / "wt-a-1").resolve())
    env = seen["env"]
    # The file's allow-listed environment reaches the child ...
    assert env["CLAUDE_CODE_USE_BEDROCK"] == "1" and env["AWS_REGION"] == "us-east-1"
    assert env["HOME"] == str(launch_file.parent / "home")
    # ... the platform's credential-provider variables pass through from the server's environment ...
    assert env["AWS_CONTAINER_CREDENTIALS_FULL_URI"] == "http://localhost:9999/creds"
    assert env["AWS_CONTAINER_AUTHORIZATION_TOKEN"] == "platform-token"
    assert env["AWS_DEFAULT_REGION"] == "eu-central-1"
    assert "AWS_WEB_IDENTITY_TOKEN_FILE" not in env
    # ... and no static key, from either side, nor anything else of the server's.
    assert "AWS_SECRET_ACCESS_KEY" not in env
    assert "AWS_SESSION_TOKEN" not in env
    assert "AWS_ACCESS_KEY_ID" not in env
    assert "SOME_SERVER_ONLY_VARIABLE" not in env
    assert EXAMPLE_SECRET_KEY not in stream

    # The pure function behind it, pinned on its own.
    child_env = arm_server.child_environment(
        {"A": "1", "AWS_SESSION_TOKEN": "x"},
        {
            "AWS_ROLE_ARN": "arn:aws:iam::123456789012:role/r",
            "AWS_SECRET_ACCESS_KEY": "s",
            "B": "2",
        },
    )
    assert child_env == {"A": "1", "AWS_ROLE_ARN": "arn:aws:iam::123456789012:role/r"}
    assert set(arm_server.CREDENTIAL_PASS_THROUGH) == {
        "AWS_CONTAINER_CREDENTIALS_FULL_URI",
        "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI",
        "AWS_CONTAINER_AUTHORIZATION_TOKEN",
        "AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE",
        "AWS_WEB_IDENTITY_TOKEN_FILE",
        "AWS_ROLE_ARN",
        "AWS_ROLE_SESSION_NAME",
        "AWS_DEFAULT_REGION",
    }
    assert not set(arm_server.CREDENTIAL_PASS_THROUGH) & set(arm_server.STATIC_CREDENTIAL_KEYS)

    # A `sleep` past `timeout_s` is killed and recorded as `timeout`; the session is busy meanwhile.
    root_t, launch_t = _arm_layout(
        tmp_path / "slow", [sys.executable, "-c", "import time; time.sleep(30)"], timeout_s=1
    )
    state_t = arm_server.ServerState(app=FakeApp())
    assert arm_server.handle_invocation(
        {"action": "run", "launch_file": str(launch_t)}, None, state=state_t, root=root_t
    )["accepted"]
    assert arm_server.ping_status(state_t) == "HealthyBusy"
    assert arm_server.handle_invocation({"action": "status"}, None, state=state_t)["state"] == (
        "running"
    )
    _join(state_t)
    timed_out = json.loads(launch_t.with_name(ARM_EXIT_FILE).read_text(encoding="utf-8"))
    assert timed_out["status"] == "timeout" and timed_out["returncode"] != 0
    assert timed_out["finished_at"] - timed_out["started_at"] < 20
    assert arm_server.handle_invocation({"action": "status"}, None, state=state_t) == {
        "state": "finished",
        "exit_code": timed_out["returncode"],
        "launch": "arm-a-1",
    }

    # Refusals: a launch file outside runs/, a cwd or stream outside, a second launch while busy.
    state_r = arm_server.ServerState(app=FakeApp())
    outside = tmp_path / "aa" / "corpora" / ARM_LAUNCH_FILE
    outside.write_text(launch_file.read_text(encoding="utf-8"), encoding="utf-8")
    refused = arm_server.handle_invocation(
        {"action": "run", "launch_file": str(outside)}, None, state=state_r, root=root
    )
    assert refused["accepted"] is False and refused["reason"] == "path"
    bad_cwd = json.loads(launch_file.read_text(encoding="utf-8"))
    bad_cwd["cwd"] = str(tmp_path / "aa" / "corpora")
    launch_file.write_text(json.dumps(bad_cwd), encoding="utf-8")
    refused = arm_server.handle_invocation(
        {"action": "run", "launch_file": str(launch_file)}, None, state=state_r, root=root
    )
    assert refused["accepted"] is False and refused["reason"] == "path"
    bad_stream = json.loads(outside.read_text(encoding="utf-8"))
    bad_stream["stream_path"] = str(tmp_path / "elsewhere.jsonl")
    launch_file.write_text(json.dumps(bad_stream), encoding="utf-8")
    refused = arm_server.handle_invocation(
        {"action": "run", "launch_file": str(launch_file)}, None, state=state_r, root=root
    )
    assert refused["accepted"] is False and refused["reason"] == "path"
    no_argv = json.loads(outside.read_text(encoding="utf-8"))
    no_argv["argv"] = []
    launch_file.write_text(json.dumps(no_argv), encoding="utf-8")
    refused = arm_server.handle_invocation(
        {"action": "run", "launch_file": str(launch_file)}, None, state=state_r, root=root
    )
    assert refused["accepted"] is False and refused["reason"] == "launch_file"
    assert arm_server.handle_invocation({"action": "run"}, None, state=state_r, root=root) == {
        "accepted": False,
        "reason": "launch_file",
        "detail": "the payload names no launch_file",
    }
    assert state_r.launch is None and arm_server.ping_status(state_r) == "Healthy"

    root_b, launch_b = _arm_layout(
        tmp_path / "busy", [sys.executable, "-c", "import time; time.sleep(30)"], timeout_s=2
    )
    state_b = arm_server.ServerState(app=FakeApp())
    assert arm_server.handle_invocation(
        {"action": "run", "launch_file": str(launch_b)}, None, state=state_b, root=root_b
    )["accepted"]
    second = arm_server.handle_invocation(
        {"action": "run", "launch_file": str(launch_b)}, None, state=state_b, root=root_b
    )
    assert second == {"accepted": False, "reason": "busy", "launch": "arm-a-1"}
    _join(state_b)


# -- the Python 3.12 pin and the runtime app ----------------------------------------------------------

ARM_SIDE_MODULES: tuple[str, ...] = (
    "extensions/__init__.py",
    "extensions/agentcore/__init__.py",
    "extensions/agentcore/constants.py",
    "extensions/agentcore/efs.py",
    "extensions/agentcore/runtime_app.py",
    "extensions/agentcore/arm_observability.py",
    "extensions/agentcore/nofile.py",
    "extensions/agentcore/local_tree.py",
    "extensions/agentcore/arm_server.py",
    # The project file's loader, copied into the arm image beside `extensions/`.
    "autonomous_agent/project_config.py",
    # The process launcher, copied the same way.
    "autonomous_agent/processes.py",
)
#: Beside the standard library, the SDK and `opentelemetry` (installed by the same `pip` line as the
#: ADOT distro the process starts under), the arm side may import only these of its own package.
ARM_SIDE_IMPORTS: frozenset[str] = frozenset(
    {
        "extensions.agentcore.constants",
        "extensions.agentcore.efs",
        "extensions.agentcore.runtime_app",
        "extensions.agentcore.arm_observability",
        "extensions.agentcore.nofile",
        "extensions.agentcore.local_tree",
        "autonomous_agent.project_config",
        "autonomous_agent.processes",
    }
)


def _imported_modules(tree: ast.AST) -> set[str]:
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "no relative imports on the arm side"
            assert node.module is not None
            if node.module in {"extensions", "extensions.agentcore", "autonomous_agent"}:
                # `from extensions.agentcore import efs` names a module per alias.
                modules.update(f"{node.module}.{alias.name}" for alias in node.names)
            else:
                modules.add(node.module)
    return modules


def _admitted(module: str) -> bool:
    root = module.split(".")[0]
    if root in sys.stdlib_module_names:
        return True
    if module == "bedrock_agentcore" or module.startswith("bedrock_agentcore."):
        return True
    if module == "opentelemetry" or module.startswith("opentelemetry."):
        return True  # the API the ADOT distro installs beside the SDK in the arm image
    return module in ARM_SIDE_IMPORTS


def test_arm_side_modules_parse_under_python_312_and_import_only_the_stdlib() -> None:
    for relative in ARM_SIDE_MODULES:
        source = (ROOT / relative).read_text(encoding="utf-8")
        tree = ast.parse(source, filename=relative, feature_version=(3, 12))
        for module in sorted(_imported_modules(tree)):
            assert _admitted(module), f"{relative} imports {module}, not admitted on the arm side"
    # The pin bites: what black may write for this repository's Python 3.14 target is refused.
    with pytest.raises(SyntaxError):
        ast.parse(
            "try:\n    pass\nexcept ValueError, OSError:\n    pass\n", feature_version=(3, 12)
        )
    # And the admitted set is closed: each admitted module imports only admitted modules.
    for module in sorted(ARM_SIDE_IMPORTS):
        relative = module.replace(".", "/") + ".py"
        assert relative in ARM_SIDE_MODULES


def test_both_servers_share_one_nofile_implementation() -> None:
    """The soft-to-hard `RLIMIT_NOFILE` raise has one body,
    `extensions.agentcore.nofile.raise_nofile_limit`, which both servers import (the agent server
    keeps the name importable); the module is on the arm side - Python 3.12 syntax, the standard
    library only, no tuple `except` clause black's py314 target could unparenthesise - and its
    docstring states the measured figures."""
    from extensions.agentcore import nofile

    assert agent_server.raise_nofile_limit is nofile.raise_nofile_limit
    assert arm_server.raise_nofile_limit is nofile.raise_nofile_limit
    for relative in ("extensions/agentcore/agent_server.py", "extensions/agentcore/arm_server.py"):
        tree = ast.parse((ROOT / relative).read_text(encoding="utf-8"), filename=relative)
        defined = [
            node.name
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "raise_nofile_limit"
        ]
        assert defined == [], f"{relative} defines its own raise_nofile_limit"
    # The 3.12 import rule: the module is pinned with the arm side and admitted there.
    assert "extensions/agentcore/nofile.py" in ARM_SIDE_MODULES
    assert "extensions.agentcore.nofile" in ARM_SIDE_IMPORTS
    relative = "extensions/agentcore/nofile.py"
    source = (ROOT / relative).read_text(encoding="utf-8")
    tree = ast.parse(source, filename=relative, feature_version=(3, 12))
    imported = _imported_modules(tree)
    assert "resource" in imported
    assert all(
        module.split(".")[0] in sys.stdlib_module_names for module in imported
    ), f"the standard library only, not {sorted(imported)}"
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler):
            assert not isinstance(
                node.type, ast.Tuple
            ), "a tuple except clause: black's py314 target may unparenthesise it"
    docstring = ast.get_docstring(tree) or ""
    for figure in ("1024", "CAP_SYS_RESOURCE"):
        assert figure in docstring, figure
    # The record on this process: the three keys, integers, soft left at hard; restored after.
    saved = resource.getrlimit(resource.RLIMIT_NOFILE)
    try:
        record = nofile.raise_nofile_limit()
        assert {"before", "after", "hard"} <= set(record), record
        assert all(isinstance(record[key], int) for key in ("before", "after", "hard"))
        if "error" not in record:
            assert (
                record["after"] == record["hard"] == resource.getrlimit(resource.RLIMIT_NOFILE)[0]
            )
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, saved)


def test_build_app_names_the_missing_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "bedrock_agentcore", None)
    monkeypatch.setitem(sys.modules, "bedrock_agentcore.runtime", None)
    with pytest.raises(RuntimeError, match=r"agentcore") as caught:
        runtime_app.build_app()
    message = str(caught.value)
    assert "bedrock_agentcore" in message and "[agentcore]" in message
    # Without the SDK the ping handler's answer stays the plain string the protocol spells.
    assert runtime_app.ping_result("HealthyBusy") == "HealthyBusy"
    assert runtime_app.ping_result("Healthy") == "Healthy"

    # The fake has the SDK's surface and records what a server does with it.
    app = FakeApp()
    calls: list[tuple[Any, Any]] = []

    @app.entrypoint
    def invoke(payload: Any, context: Any) -> dict[str, Any]:
        calls.append((payload, context))
        return {"echo": payload}

    @app.ping
    def ping() -> str:
        return "HealthyBusy"

    assert app.invoke({"action": "status"}, "ctx") == {"echo": {"action": "status"}}
    assert calls == [({"action": "status"}, "ctx")]
    assert app.ping_value() == "HealthyBusy"
    first = app.add_async_task("aa.run_agent", {"launch": "l1"})
    second = app.add_async_task("aa.run_agent")
    assert isinstance(first, int) and isinstance(second, int) and first != second
    assert app.active_tasks == [first, second]
    assert app.complete_async_task(first) is True
    assert app.complete_async_task(first) is False  # already completed
    assert app.complete_async_task(99) is False  # never added
    assert app.active_tasks == [second] and app.completed == [first]
    app.run()
    app.run(port=9000)
    assert app.run_calls == [8080, 9000]
    bare = FakeApp()
    assert bare.ping_value() == "Healthy"  # no handler registered: the SDK's default
    with pytest.raises(RuntimeError, match="entrypoint"):
        bare.invoke({})
    # The servers' `main` is reachable by import (acceptance: `import extensions.agentcore.agent_server`).
    assert callable(agent_server.main) and callable(arm_server.main)


# -- the session workspace ----------------------------------------------------------------------------


def _trace_rows(agent_dir: Path) -> list[dict[str, Any]]:
    """The agent directory's trace, `[]` when none was written."""
    trace = agent_dir / "trace.jsonl"
    if not trace.is_file():
        return []
    return [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines() if line]


def _container_events(agent_dir: Path, phase: str) -> list[dict[str, Any]]:
    """The `container`/`<phase>` rows of the agent directory's trace."""
    return [
        r
        for r in _trace_rows(agent_dir)
        if r.get("node") == "container" and r.get("phase") == phase
    ]


def _workspace_events(agent_dir: Path) -> list[dict[str, Any]]:
    """The `container`/`workspace_linked` rows of the agent directory's trace."""
    return _container_events(agent_dir, "workspace_linked")


def _image_shaped_link(base: Path) -> tuple[Path, Path]:
    """The image's shape on a temporary directory: `<base>/workspace` is a link to `<base>/home/agent/workspace`,
    an empty directory the test (uid 1000's stand-in) owns."""
    target = base / "home" / "agent" / "workspace"
    target.mkdir(parents=True)
    link = base / "workspace"
    link.symlink_to(target)
    return link, target


#: The link and its refusal belong to Developer-family launches; the workspace tests launch one
#: explicitly (the fixtures' default identity is the Business role, which is never linked).
PREFLIGHT_IDENTITY: dict[str, str] = {
    "kind": "preflight",
    "role": "developer",
    "label": "developer[test_preflight]",
}
NON_BUILDING_IDENTITIES: list[dict[str, str]] = [
    {"kind": "role", "role": "business", "label": "business"},
    {"kind": "role", "role": "architect_design", "label": "architect_design"},
    {"kind": "researcher", "role": "business", "label": "business[research-1.1]"},
]
BUILDING_IDENTITIES: list[dict[str, str]] = [
    PREFLIGHT_IDENTITY,
    {"kind": "child", "role": "developer", "label": "developer[S-1]"},
    {"kind": "role", "role": "developer", "label": "developer[integration]"},
    {"kind": "role", "role": "developer", "label": "developer"},
]


def _run_with_container_workspace(
    tmp_path: Path,
    container_workspace: Path,
    *,
    with_workspace: bool = True,
    ok: bool = True,
    identity: dict[str, str] | None = None,
) -> tuple[dict[str, Any], Path, Path, BlockingRunAgent, agent_server.ServerState]:
    root, agent_dir, workspace, shared = _layout(tmp_path)
    (workspace / "pom.xml").write_text("<project/>", encoding="utf-8")
    payload = _run_payload(agent_dir, workspace, shared, **(identity or PREFLIGHT_IDENTITY))
    if not with_workspace:
        payload["workspace"] = ""
    fake = BlockingRunAgent(ok=ok)
    state = agent_server.ServerState(app=FakeApp())
    answer = agent_server.handle_invocation(
        payload,
        None,
        state=state,
        run_agent=fake,
        root=root,
        clock=_clock(),
        container_workspace=container_workspace,
    )
    if answer.get("accepted"):
        assert fake.entered.wait(20), "the worker never started"
        fake.release.set()
        _join(state)
    return answer, agent_dir, workspace, fake, state


def test_run_links_the_session_workspace_to_the_payloads_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`/workspace` is a link to a directory the server owns -> its target is re-pointed to the
    payload's workspace before `run_agent`, verified by inode, and one event says so."""
    monkeypatch.delenv(MEMORY_ID_ENV, raising=False)
    link, target = _image_shaped_link(tmp_path / "image")
    answer, agent_dir, workspace, fake, _ = _run_with_container_workspace(tmp_path / "run", link)
    assert answer["accepted"] is True, answer
    assert os.path.samefile(link, workspace) and (link / "pom.xml").is_file()
    assert os.readlink(link) == str(target), "the link in `/` is never touched; its target is"
    assert target.is_symlink() and os.path.samefile(target, workspace)
    assert fake.calls[0]["workspace"] == workspace.resolve()
    (event,) = _workspace_events(agent_dir)
    assert event["how"] == "linked" and event["role"] == PREFLIGHT_IDENTITY["label"]
    assert event["container_workspace"] == str(link) and event["link_target"] == str(target)
    assert event["workspace"] == str(workspace.resolve())
    # A dangling target (a crash between the two steps) and a target that is already a link (an image
    # reused for a second session) are re-pointed as well.
    dangling, dangling_target = _image_shaped_link(tmp_path / "dangling")
    dangling_target.rmdir()
    dangling_target.symlink_to(tmp_path / "gone")
    answer2, _, workspace2, _, _ = _run_with_container_workspace(tmp_path / "run2", dangling)
    assert answer2["accepted"] is True and os.path.samefile(dangling, workspace2)
    relinked, relinked_target = _image_shaped_link(tmp_path / "relinked")
    answer3, _, workspace3, _, _ = _run_with_container_workspace(tmp_path / "run3", relinked)
    assert answer3["accepted"] is True and os.path.samefile(relinked, workspace3)
    assert relinked_target.is_symlink()


def test_run_refuses_when_the_session_workspace_cannot_be_the_payloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real directory, a link whose target holds files, or no `/workspace` at all -> refused
    with `reason: path` before the launch exists; nothing is deleted, no event, `run_agent` unseen.
    """
    monkeypatch.delenv(MEMORY_ID_ENV, raising=False)
    real = tmp_path / "image" / "workspace"
    real.mkdir(parents=True)
    answer, agent_dir, workspace, fake, state = _run_with_container_workspace(
        tmp_path / "run", real
    )
    assert answer["accepted"] is False and answer["reason"] == "path", answer
    assert str(real) in answer["detail"] and str(workspace.resolve()) in answer["detail"]
    assert fake.calls == [] and not (agent_dir / LAUNCH_FILE).exists() and state.launch is None
    assert _workspace_events(agent_dir) == [] and agent_server.ping_status(state) == "Healthy"
    assert real.is_dir() and not real.is_symlink()
    held, held_target = _image_shaped_link(tmp_path / "held")
    (held_target / "keep.txt").write_text("not ours to delete", encoding="utf-8")
    answer2, _, _, fake2, _ = _run_with_container_workspace(tmp_path / "run2", held)
    assert answer2["accepted"] is False and answer2["reason"] == "path"
    assert (held_target / "keep.txt").is_file() and fake2.calls == []
    answer3, _, _, fake3, _ = _run_with_container_workspace(
        tmp_path / "run3", tmp_path / "image" / "absent"
    )
    assert answer3["accepted"] is False and answer3["reason"] == "path" and fake3.calls == []
    # The payload path check still comes first: a workspace outside `runs/` is refused.
    root, agent_dir4, _, shared4 = _layout(tmp_path / "run4")
    link4, _ = _image_shaped_link(tmp_path / "image4")
    outside = agent_server.handle_invocation(
        _run_payload(agent_dir4, root / "corpora" / "x", shared4),
        None,
        state=agent_server.ServerState(app=FakeApp()),
        run_agent=BlockingRunAgent(),
        root=root,
        container_workspace=link4,
    )
    assert outside["accepted"] is False and outside["reason"] == "path"
    assert not Path(os.readlink(link4)).is_symlink(), "nothing was linked for a refused path"


def test_run_without_a_workspace_or_with_a_mounted_one_touches_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No `workspace` in the payload -> the link is left alone and no event is written; a
    `/workspace` that already is the workspace (a bind mount, or a correct link) -> `how: mounted`.
    """
    monkeypatch.delenv(MEMORY_ID_ENV, raising=False)
    link, target = _image_shaped_link(tmp_path / "image")
    answer, agent_dir, _, fake, _ = _run_with_container_workspace(
        tmp_path / "run", link, with_workspace=False
    )
    assert answer["accepted"] is True, answer
    assert os.path.samefile(link, target) and target.is_dir() and not target.is_symlink()
    assert _workspace_events(agent_dir) == [] and fake.calls[0]["workspace"] is None
    root, agent_dir2, workspace2, shared2 = _layout(tmp_path / "run2")
    fake2 = BlockingRunAgent(ok=True)
    state2 = agent_server.ServerState(app=FakeApp())
    answer2 = agent_server.handle_invocation(
        _run_payload(agent_dir2, workspace2, shared2, **PREFLIGHT_IDENTITY),
        None,
        state=state2,
        run_agent=fake2,
        root=root,
        container_workspace=workspace2,  # the same directory: nothing to re-point
    )
    assert answer2["accepted"] is True
    assert fake2.entered.wait(20)
    fake2.release.set()
    _join(state2)
    (event,) = _workspace_events(agent_dir2)
    assert event["how"] == "mounted" and event["link_target"] is None
    assert event["workspace"] == str(workspace2.resolve())
    # The default is the image's `/workspace`.
    import inspect

    assert (
        inspect.signature(agent_server.handle_invocation).parameters["container_workspace"].default
        == agent_server.CONTAINER_WORKSPACE
        == "/workspace"
    )


def test_exit_criteria_agentcore_session_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The session workspace, end to end on the server side."""
    monkeypatch.delenv(MEMORY_ID_ENV, raising=False)
    link, _ = _image_shaped_link(tmp_path / "linked")
    answer, agent_dir, workspace, _, _ = _run_with_container_workspace(tmp_path / "a", link)
    assert answer["accepted"] is True and os.path.samefile(link, workspace)
    assert [e["how"] for e in _workspace_events(agent_dir)] == ["linked"]
    real = tmp_path / "real" / "workspace"
    real.mkdir(parents=True)
    refused, agent_dir2, _, fake2, state2 = _run_with_container_workspace(tmp_path / "b", real)
    assert (
        refused["accepted"] is False
        and refused["reason"] == "path"
        and str(real) in refused["detail"]
    )
    assert fake2.calls == [] and not (agent_dir2 / LAUNCH_FILE).exists() and state2.launch is None
    link3, target3 = _image_shaped_link(tmp_path / "untouched")
    none_asked, agent_dir3, _, _, _ = _run_with_container_workspace(
        tmp_path / "c", link3, with_workspace=False
    )
    assert none_asked["accepted"] is True and os.path.samefile(link3, target3)
    assert _workspace_events(agent_dir3) == []
    root, agent_dir4, workspace4, shared4 = _layout(tmp_path / "d")
    fake4 = BlockingRunAgent(ok=True)
    state4 = agent_server.ServerState(app=FakeApp())
    assert agent_server.handle_invocation(
        _run_payload(agent_dir4, workspace4, shared4, **PREFLIGHT_IDENTITY),
        None,
        state=state4,
        run_agent=fake4,
        root=root,
        container_workspace=workspace4,
    )["accepted"]
    assert fake4.entered.wait(20)
    fake4.release.set()
    _join(state4)
    assert [e["how"] for e in _workspace_events(agent_dir4)] == ["mounted"]


def test_run_leaves_the_workspace_alone_for_non_building_kinds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Business, the Architect and a researcher receive a `workspace` too, but they
    never build in `/workspace` - a real directory there is no reason to refuse them, a link is left
    as it is, and the trace records the decision as `how: not_needed`."""
    monkeypatch.delenv(MEMORY_ID_ENV, raising=False)
    for i, identity in enumerate(NON_BUILDING_IDENTITIES):
        real = tmp_path / f"image{i}" / "workspace"
        real.mkdir(parents=True)
        answer, agent_dir, workspace, fake, _ = _run_with_container_workspace(
            tmp_path / f"run{i}", real, identity=identity
        )
        assert answer["accepted"] is True, (identity, answer)
        assert fake.calls and fake.calls[0]["workspace"] == workspace.resolve()
        assert real.is_dir() and not real.is_symlink() and not os.path.samefile(real, workspace)
        (event,) = _workspace_events(agent_dir)
        assert event["how"] == "not_needed" and event["role"] == identity["label"]
        assert event["container_workspace"] == str(real) and event["link_target"] is None
        assert event["workspace"] == str(workspace.resolve())
    # An image that does ship the link (a developer-shaped stand-in) is not re-pointed for them either.
    link, target = _image_shaped_link(tmp_path / "linked-image")
    answer, agent_dir, workspace, _, _ = _run_with_container_workspace(
        tmp_path / "run-linked", link, identity=NON_BUILDING_IDENTITIES[0]
    )
    assert answer["accepted"] is True
    assert os.path.samefile(link, target) and target.is_dir() and not target.is_symlink()
    assert not os.path.samefile(link, workspace)
    assert [e["how"] for e in _workspace_events(agent_dir)] == ["not_needed"]
    # No workspace requested -> nothing recorded, as for every kind.
    answer, agent_dir, _, _, _ = _run_with_container_workspace(
        tmp_path / "run-none",
        tmp_path / "image0" / "workspace",
        with_workspace=False,
        identity=NON_BUILDING_IDENTITIES[1],
    )
    assert answer["accepted"] is True and _workspace_events(agent_dir) == []


def test_run_links_or_refuses_only_building_kinds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The link-or-refuse applies to every Developer-family identity - the
    test preflight, a story child, the integration pass and the whole-run Developer."""
    monkeypatch.delenv(MEMORY_ID_ENV, raising=False)
    for i, identity in enumerate(BUILDING_IDENTITIES):
        real = tmp_path / f"real{i}" / "workspace"
        real.mkdir(parents=True)
        refused, agent_dir, _workspace, fake, state = _run_with_container_workspace(
            tmp_path / f"refused{i}", real, identity=identity
        )
        assert refused["accepted"] is False and refused["reason"] == "path", (identity, refused)
        assert str(real) in refused["detail"] and fake.calls == [] and state.launch is None
        assert _workspace_events(agent_dir) == []
        link, _ = _image_shaped_link(tmp_path / f"link{i}")
        linked, agent_dir2, workspace2, fake2, _ = _run_with_container_workspace(
            tmp_path / f"linked{i}", link, identity=identity
        )
        assert linked["accepted"] is True, (identity, linked)
        assert (
            os.path.samefile(link, workspace2)
            and fake2.calls[0]["workspace"] == workspace2.resolve()
        )
        (event,) = _workspace_events(agent_dir2)
        assert event["how"] == "linked" and event["role"] == identity["label"]


def test_exit_criteria_agentcore_session_workspace_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The session workspace by launch kind, end to end."""
    from autonomous_agent import agent_main
    from autonomous_agent.agent_protocol import AgentSpec

    monkeypatch.delenv(MEMORY_ID_ENV, raising=False)
    real = tmp_path / "image" / "workspace"
    real.mkdir(parents=True)
    for i, identity in enumerate(NON_BUILDING_IDENTITIES):
        answer, agent_dir, _, fake, _ = _run_with_container_workspace(
            tmp_path / f"nb{i}", real, identity=identity
        )
        assert answer["accepted"] is True and fake.calls, (identity, answer)
        assert [e["how"] for e in _workspace_events(agent_dir)] == ["not_needed"]
        assert real.is_dir() and not real.is_symlink()
    for i, identity in enumerate(BUILDING_IDENTITIES):
        refused, _, _, fake, _ = _run_with_container_workspace(
            tmp_path / f"b{i}", real, identity=identity
        )
        assert refused["accepted"] is False and refused["reason"] == "path" and fake.calls == []
        link, _ = _image_shaped_link(tmp_path / f"bl{i}")
        linked, agent_dir, workspace, _, _ = _run_with_container_workspace(
            tmp_path / f"bl-run{i}", link, identity=identity
        )
        assert linked["accepted"] is True and os.path.samefile(link, workspace)
        assert [e["how"] for e in _workspace_events(agent_dir)] == ["linked"]
    for identity in NON_BUILDING_IDENTITIES + BUILDING_IDENTITIES:
        extra: dict[str, Any] = {}
        if identity["kind"] == "child":
            extra["story"] = "S-1"
        if identity["kind"] == "researcher":
            extra["job"] = 1
        assert agent_main.builds_in_workspace(**identity) == agent_main._builds(
            AgentSpec(**identity, **extra)
        ), identity
    assert agent_server.HOW_NOT_NEEDED == "not_needed"


# -- the working directory through the re-point ------------------------------------------------------


def _reused_instance_link(base: Path, previous: Path) -> tuple[Path, Path]:
    """An image reused for a second session: the link target is already a link, to the previous
    launch's workspace."""
    link, target = _image_shaped_link(base)
    target.rmdir()
    target.symlink_to(previous)
    return link, target


def test_link_workspace_keeps_the_process_cwd_alive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The process leaves the directory `link_workspace` removes or replaces, enters `/workspace`
    through the fresh link afterwards and records `cwd`; a refusal leaves the cwd where it was."""
    workspace = tmp_path / "wt-x-1"
    workspace.mkdir()
    (workspace / "pom.xml").write_text("<project/>", encoding="utf-8")
    link, target = _image_shaped_link(tmp_path / "image")
    monkeypatch.chdir(target)  # the image's `WORKDIR /workspace`, resolved: the directory rmdir'ed
    record = agent_server.link_workspace(link, workspace)
    assert record is not None and record["how"] == "linked"
    cwd = os.getcwd()  # raises FileNotFoundError when the cwd was removed
    assert os.path.samefile(cwd, workspace) and record["cwd"] == cwd
    # A reused instance: the target already links to the previous launch's workspace and the process
    # sits in that directory - it must end up in the new one, not stay in the old.
    previous = tmp_path / "previous"
    previous.mkdir()
    link2, _ = _reused_instance_link(tmp_path / "reused", previous)
    monkeypatch.chdir(previous)
    record2 = agent_server.link_workspace(link2, workspace)
    assert record2 is not None and record2["how"] == "linked"
    assert os.path.samefile(os.getcwd(), workspace) and not os.path.samefile(os.getcwd(), previous)
    assert record2["cwd"] == os.getcwd()
    # `/workspace` already is the workspace (a bind mount, a correct link): entered as well.
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    record3 = agent_server.link_workspace(workspace, workspace)
    assert record3 is not None and record3["how"] == "mounted"
    assert os.path.samefile(os.getcwd(), workspace) and record3["cwd"] == os.getcwd()
    # A refusal restores the cwd; nothing requested enters nothing.
    real = tmp_path / "real" / "workspace"
    real.mkdir(parents=True)
    monkeypatch.chdir(elsewhere)
    with pytest.raises(agent_server.WorkspaceLinkError):
        agent_server.link_workspace(real, workspace)
    assert os.path.samefile(os.getcwd(), elsewhere)
    assert agent_server.link_workspace(link, None) is None
    assert os.path.samefile(os.getcwd(), elsewhere)
    # A cwd that is already gone (a previous launch removed it) is no obstacle.
    gone = tmp_path / "gone"
    gone.mkdir()
    monkeypatch.chdir(gone)
    gone.rmdir()
    link4, _ = _image_shaped_link(tmp_path / "image4")
    record4 = agent_server.link_workspace(link4, workspace)
    assert record4 is not None and os.path.samefile(os.getcwd(), workspace)


def test_exit_criteria_agentcore_session_workspace_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The working directory through the re-point, end to end through `run`."""
    monkeypatch.delenv(MEMORY_ID_ENV, raising=False)
    link, target = _image_shaped_link(tmp_path / "image")
    monkeypatch.chdir(target)
    answer, agent_dir, workspace, fake, _ = _run_with_container_workspace(tmp_path / "a", link)
    assert answer["accepted"] is True, answer
    cwd = os.getcwd()
    assert os.path.samefile(cwd, workspace) and fake.calls[0]["workspace"] == workspace.resolve()
    (event,) = _workspace_events(agent_dir)
    assert event["how"] == "linked" and event["cwd"] == cwd
    previous = tmp_path / "previous"
    previous.mkdir()
    link2, _ = _reused_instance_link(tmp_path / "reused", previous)
    monkeypatch.chdir(previous)
    answer2, agent_dir2, workspace2, _, _ = _run_with_container_workspace(tmp_path / "b", link2)
    assert answer2["accepted"] is True and os.path.samefile(os.getcwd(), workspace2)
    (event2,) = _workspace_events(agent_dir2)
    assert event2["cwd"] == os.getcwd()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    root, agent_dir3, workspace3, shared3 = _layout(tmp_path / "c")
    fake3 = BlockingRunAgent(ok=True)
    state3 = agent_server.ServerState(app=FakeApp())
    assert agent_server.handle_invocation(
        _run_payload(agent_dir3, workspace3, shared3, **PREFLIGHT_IDENTITY),
        None,
        state=state3,
        run_agent=fake3,
        root=root,
        container_workspace=workspace3,
    )["accepted"]
    assert fake3.entered.wait(20)
    fake3.release.set()
    _join(state3)
    (event3,) = _workspace_events(agent_dir3)
    assert event3["how"] == "mounted" and os.path.samefile(event3["cwd"], workspace3)
    assert os.path.samefile(os.getcwd(), workspace3)
    real = tmp_path / "real" / "workspace"
    real.mkdir(parents=True)
    monkeypatch.chdir(elsewhere)
    refused, _, _, fake4, _ = _run_with_container_workspace(tmp_path / "d", real)
    assert refused["accepted"] is False and refused["reason"] == "path" and fake4.calls == []
    assert os.path.samefile(os.getcwd(), elsewhere)
    # A launch that never builds there enters nothing and records no `cwd`.
    answer5, agent_dir5, _, _, _ = _run_with_container_workspace(
        tmp_path / "e", real, identity=NON_BUILDING_IDENTITIES[0]
    )
    assert answer5["accepted"] is True and os.path.samefile(os.getcwd(), elsewhere)
    (event5,) = _workspace_events(agent_dir5)
    assert event5["how"] == "not_needed" and "cwd" not in event5


def test_server_main_installs_no_bridge(monkeypatch: pytest.MonkeyPatch) -> None:
    """One owner of the sinks per process - `run_agent` - so the server's
    `main()` installs no bridge of its own; its launch span stays the parent `run_agent` reuses."""
    from autonomous_agent import activity
    from autonomous_agent import observability as obs

    app = FakeApp()
    monkeypatch.setattr(agent_server, "build_app", lambda: app)
    monkeypatch.setattr(
        agent_server.observability,
        "install_bridge",
        lambda *a, **k: pytest.fail("main() must not install a bridge"),
    )
    before = list(activity._TRACE_SINKS)
    assert agent_server.main() == 0
    assert (
        app.run_calls == [agent_server.DEFAULT_PORT]
        if hasattr(agent_server, "DEFAULT_PORT")
        else app.run_calls
    )
    assert activity._TRACE_SINKS == before and obs.installed_sinks() is None
    assert agent_server.ServerState(app=FakeApp()).bridge is None


# -- the open-files limit -----------------------------------------------------------------------------


def _limits_events(agent_dir: Path) -> list[dict[str, Any]]:
    """The `container`/`limits` rows of the agent directory's trace."""
    return _container_events(agent_dir, "limits")


def test_a_building_launch_raises_the_open_files_limit_and_records_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A whole-tree parallel test run can die of `Too many open files` under the session's default
    soft limit - so for a
    building kind the server raises the soft `RLIMIT_NOFILE` to the hard one right after the
    workspace link and before `run_agent` (every `sh -c` the sandbox spawns inherits it), and one
    `container`/`limits` event carries `before`, `after`, `hard`. A launch that never builds leaves
    the limit alone and records nothing; a `setrlimit` the kernel refuses is recorded as `error` and
    never refuses the launch. The process limit is restored in `finally`: the suite shares it."""
    monkeypatch.delenv(MEMORY_ID_ENV, raising=False)
    saved = resource.getrlimit(resource.RLIMIT_NOFILE)
    _soft, hard = saved
    assert hard != resource.RLIM_INFINITY and hard > 1, saved
    lowered = hard - 1
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (lowered, hard))
        link, _ = _image_shaped_link(tmp_path / "image")
        answer, agent_dir, _, fake, _ = _run_with_container_workspace(tmp_path / "run", link)
        assert answer["accepted"] is True, answer
        assert resource.getrlimit(resource.RLIMIT_NOFILE) == (hard, hard)
        assert fake.nofile_seen == (
            hard,
            hard,
        ), "raised before run_agent, so the sandbox inherits it"
        (event,) = _limits_events(agent_dir)
        assert event["role"] == PREFLIGHT_IDENTITY["label"]
        assert (event["before"], event["after"], event["hard"]) == (lowered, hard, hard)
        assert "error" not in event
        container_phases = [
            r["phase"] for r in _trace_rows(agent_dir) if r.get("node") == "container"
        ]
        assert container_phases == ["workspace_linked", "limits"], "right after the link"

        # A business launch builds nothing: the limit is left where it was, nothing is recorded.
        resource.setrlimit(resource.RLIMIT_NOFILE, (lowered, hard))
        real = tmp_path / "image-b" / "workspace"
        real.mkdir(parents=True)
        answer_b, agent_dir_b, _, fake_b, _ = _run_with_container_workspace(
            tmp_path / "run-b", real, identity=NON_BUILDING_IDENTITIES[0]
        )
        assert answer_b["accepted"] is True, answer_b
        assert resource.getrlimit(resource.RLIMIT_NOFILE) == (lowered, hard)
        assert fake_b.nofile_seen == (lowered, hard)
        assert _limits_events(agent_dir_b) == []
        assert [e["how"] for e in _workspace_events(agent_dir_b)] == ["not_needed"]

        # Already at the hard limit: the three numbers agree and nothing is set.
        resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))
        assert agent_server.raise_nofile_limit() == {"before": hard, "after": hard, "hard": hard}

        # A refused `setrlimit` (a seccomp profile, a container runtime's policy): recorded, not
        # raised, and the launch is still accepted with the event carrying `error`.
        resource.setrlimit(resource.RLIMIT_NOFILE, (lowered, hard))
        with monkeypatch.context() as patched:

            def refuse(*_args: Any) -> None:
                raise ValueError("not permitted by the runtime")

            patched.setattr(resource, "setrlimit", refuse)
            record = agent_server.raise_nofile_limit()
            assert (record["before"], record["after"], record["hard"]) == (lowered, lowered, hard)
            assert "ValueError" in record["error"] and "not permitted" in record["error"]
            link_c, _ = _image_shaped_link(tmp_path / "image-c")
            answer_c, agent_dir_c, _, fake_c, _ = _run_with_container_workspace(
                tmp_path / "run-c", link_c
            )
            assert answer_c["accepted"] is True, answer_c
            assert fake_c.nofile_seen == (lowered, hard)
            (event_c,) = _limits_events(agent_dir_c)
            assert event_c["before"] == event_c["after"] == lowered and event_c["hard"] == hard
            assert "not permitted" in event_c["error"]
        assert resource.setrlimit is not refuse, "the real setrlimit is back before finally"
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, saved)
    assert resource.getrlimit(resource.RLIMIT_NOFILE) == saved
