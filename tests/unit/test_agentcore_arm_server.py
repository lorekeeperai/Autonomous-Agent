"""The agent-arm runtime's observability: the launch document carries `observability_detail`
(missing = `detailed`), `_start`
runs the child under one `aa.launch` span and, at `detailed`, follows the stream file and writes one
record per `stream-json` line while the child runs; the exit record counts them.

`run_arm_launch`
raises the process's soft open-files limit to the hard one before `Popen` through the one shared
implementation (`extensions.agentcore.nofile`) and records `nofile: {before, after, hard}` (plus
`error` when refused) in `arm-exit.json`; `docs/gotchas.md` names the 1,024 limit as the AgentCore
platform's.
"""

from __future__ import annotations

import json
import logging
import os
import resource
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from extensions.agentcore import arm_server
from extensions.agentcore.constants import ARM_EXIT_FILE, ARM_LAUNCH_FILE
from extensions.agentcore.runtime_app import FakeApp

INVOCATION_ID = "aa-30102026T0950-0123456789abcdef0123456789abcdef"
RUN_ID = "smoketest-rewards-programme-v2-30102026T0950"
ROOT = Path(__file__).resolve().parents[2]
GOTCHAS = ROOT / "docs" / "gotchas.md"
#: Three `stream-json` lines with a pause between them, as the CLI writes them.
STREAM_SCRIPT = (
    "import json, sys, time\n"
    "print(json.dumps({'type': 'system', 'subtype': 'init', 'cwd': '/workspace'}), flush=True)\n"
    "time.sleep(0.05)\n"
    "print(json.dumps({'type': 'assistant', 'message': {'content': [{'type': 'tool_use', 'id': 't1',"
    " 'name': 'Bash', 'input': {'command': 'ls'}}]}}), flush=True)\n"
    "time.sleep(0.05)\n"
    "print(json.dumps({'type': 'result', 'subtype': 'success', 'is_error': False, 'num_turns': 2,"
    " 'total_cost_usd': 0.5, 'result': 'ok'}), flush=True)\n"
)


class _Records(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.fixture
def records() -> Iterator[_Records]:
    logger = logging.getLogger("aa.trace")
    handler = _Records()
    before = list(logger.handlers)
    logger.addHandler(handler)
    yield handler
    logger.handlers[:] = before


def _arm_layout(tmp_path: Path, argv: list[str], **extra: Any) -> tuple[Path, Path]:
    root = tmp_path / "aa"
    run_dir = root / "runs" / RUN_ID
    cwd = run_dir / "wt-a-1"
    cwd.mkdir(parents=True)
    launch_file = run_dir / ARM_LAUNCH_FILE
    document: dict[str, Any] = {
        "argv": argv,
        "cwd": str(cwd),
        "env": {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(run_dir / "home")},
        "stream_path": str(run_dir / "stream-a-1.jsonl"),
        "timeout_s": 60,
        "invocation_id": INVOCATION_ID,
        "arm": "a",
        "trial": 1,
        **extra,
    }
    launch_file.write_text(json.dumps(document), encoding="utf-8")
    return root, launch_file


def _join(state: arm_server.ServerState) -> arm_server.ArmState:
    launch = state.launch
    assert launch is not None and launch.thread is not None
    launch.thread.join(30)
    assert not launch.thread.is_alive(), "the worker did not end"
    return launch


def _in_memory_tracer(monkeypatch: pytest.MonkeyPatch) -> Any:
    pytest.importorskip("opentelemetry.sdk.trace")
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(
        trace, "get_tracer", lambda name, *args, **kwargs: provider.get_tracer(name)
    )
    return exporter


def _start(root: Path, launch_file: Path, environ: dict[str, str]) -> arm_server.ServerState:
    state = arm_server.ServerState(app=FakeApp())
    answer = arm_server._start(
        {"action": "run", "launch_file": str(launch_file)},
        state=state,
        root=root,
        environ=environ,
        clock=time.time,
    )
    assert answer["accepted"] is True
    return state


def test_launch_file_carries_and_defaults_observability_detail(tmp_path: Path) -> None:
    root, launch_file = _arm_layout(tmp_path, ["true"])
    launch = arm_server.read_launch_file(launch_file, root=root)
    assert (
        launch.observability_detail == "detailed"
    ), "a document from before the key reads as the default"
    root2, file2 = _arm_layout(tmp_path / "two", ["true"], observability_detail="summary")
    assert arm_server.read_launch_file(file2, root=root2).observability_detail == "summary"
    root3, file3 = _arm_layout(tmp_path / "three", ["true"], observability_detail="verbose")
    with pytest.raises(arm_server.LaunchFileError, match="observability_detail"):
        arm_server.read_launch_file(file3, root=root3)
    root4, file4 = _arm_layout(tmp_path / "four", ["true"], observability_detail=3)
    with pytest.raises(arm_server.LaunchFileError, match="observability_detail"):
        arm_server.read_launch_file(file4, root=root4)


def test_start_emits_stream_records_and_span_at_detailed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, records: _Records
) -> None:
    exporter = _in_memory_tracer(monkeypatch)
    # No `observability_detail` in the document: the default, `detailed`, applies.
    root, launch_file = _arm_layout(tmp_path, [sys.executable, "-c", STREAM_SCRIPT])
    env = {"AGENT_OBSERVABILITY_ENABLED": "true", "PATH": os.environ.get("PATH", "/usr/bin")}
    state = _start(root, launch_file, env)
    launch = _join(state)
    stream = [r for r in records.records if hasattr(r, "aa.stream_type")]
    assert [getattr(r, "aa.stream_type") for r in stream] == [
        "system/init",
        "assistant",
        "result/success",
    ]
    assert getattr(stream[1], "aa.tool") == "Bash"
    assert all(getattr(r, "aa.arm") == "a" and getattr(r, "aa.role") == "arm" for r in stream)
    assert all(getattr(r, "aa.invocation_id") == INVOCATION_ID for r in stream)
    assert (
        getattr(stream[2], "aa.num_turns") == 2 and getattr(stream[2], "aa.total_cost_usd") == 0.5
    )
    assert stream[1].getMessage() == "arm stream assistant Bash"
    exit_record = json.loads(launch_file.with_name(ARM_EXIT_FILE).read_text(encoding="utf-8"))
    assert exit_record["returncode"] == 0 and exit_record["stream_records"] == 3
    (span,) = [s for s in exporter.get_finished_spans() if s.name == "aa.launch"]
    assert span.attributes["aa.arm"] == "a" and span.attributes["aa.kind"] == "arm"
    assert span.attributes["aa.role"] == "arm" and span.attributes["aa.attempt"] == "1"
    assert span.attributes["aa.invocation_id"] == INVOCATION_ID
    assert span.attributes["aa.run_id"] == INVOCATION_ID
    assert span.attributes["session.id"] == INVOCATION_ID
    assert launch.tailer is not None and not launch.tailer.is_alive(), "stopped with the worker"
    assert launch.stream_records == 3
    # The stream file itself is untouched: the record of truth, as the CLI wrote it.
    lines = (launch_file.parent / "stream-a-1.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3 and json.loads(lines[0])["subtype"] == "init"


def test_start_emits_no_stream_records_at_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, records: _Records
) -> None:
    exporter = _in_memory_tracer(monkeypatch)
    root, launch_file = _arm_layout(
        tmp_path, [sys.executable, "-c", STREAM_SCRIPT], observability_detail="summary"
    )
    env = {"AGENT_OBSERVABILITY_ENABLED": "true", "PATH": os.environ.get("PATH", "/usr/bin")}
    launch = _join(_start(root, launch_file, env))
    assert [r for r in records.records if hasattr(r, "aa.stream_type")] == []
    assert launch.tailer is None and launch.stream_records == 0
    exit_record = json.loads(launch_file.with_name(ARM_EXIT_FILE).read_text(encoding="utf-8"))
    assert exit_record["stream_records"] == 0 and exit_record["returncode"] == 0
    assert len([s for s in exporter.get_finished_spans() if s.name == "aa.launch"]) == 1
    # `off`, or observability not enabled: no span either; the child runs all the same.
    exporter.clear()
    root2, file2 = _arm_layout(
        tmp_path / "off", [sys.executable, "-c", STREAM_SCRIPT], observability_detail="off"
    )
    launch2 = _join(_start(root2, file2, env))
    assert exporter.get_finished_spans() == () and launch2.stream_records == 0
    root3, file3 = _arm_layout(tmp_path / "unset", [sys.executable, "-c", STREAM_SCRIPT])
    launch3 = _join(_start(root3, file3, {"PATH": env["PATH"]}))
    assert exporter.get_finished_spans() == () and launch3.stream_records == 0
    assert json.loads(file3.with_name(ARM_EXIT_FILE).read_text())["returncode"] == 0


# -- the open-files limit -----------------------------------------------------------------------------


class _FakeRlimit:
    """`resource.getrlimit`/`setrlimit` over one deterministic `(soft, hard)` pair; `refuse` makes
    `setrlimit` raise the `ValueError` a runtime's policy raises, and `calls` orders what happened.
    """

    def __init__(self, soft: int, hard: int, *, refuse: str | None = None) -> None:
        self.soft = soft
        self.hard = hard
        self.refuse = refuse
        self.calls: list[str] = []

    def getrlimit(self, which: int) -> tuple[int, int]:
        assert which == resource.RLIMIT_NOFILE
        return (self.soft, self.hard)

    def setrlimit(self, which: int, limits: tuple[int, int]) -> None:
        assert which == resource.RLIMIT_NOFILE
        self.calls.append("setrlimit")
        if self.refuse is not None:
            raise ValueError(self.refuse)
        self.soft, self.hard = limits


def _run_with_rlimit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake: _FakeRlimit
) -> dict[str, Any]:
    root, launch_file = _arm_layout(tmp_path, [sys.executable, "-c", "pass"])
    launch = arm_server.read_launch_file(launch_file, root=root)
    real_popen = subprocess.Popen

    def popen(*args: Any, **kwargs: Any) -> subprocess.Popen[bytes]:
        fake.calls.append("popen")
        return real_popen(*args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(resource, "getrlimit", fake.getrlimit)
        patched.setattr(resource, "setrlimit", fake.setrlimit)
        patched.setattr(subprocess, "Popen", popen)
        record = arm_server.run_arm_launch(launch, environ={})
    on_disk = json.loads(launch.exit_file.read_text(encoding="utf-8"))
    assert on_disk["nofile"] == record["nofile"], "the record on disk is the one returned"
    assert record["returncode"] == 0 and record["status"] == "exited", record
    return record


def test_run_arm_launch_raises_and_records_the_open_files_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The soft limit becomes the hard one before the CLI starts and `arm-exit.json` says so with
    three integers; a refused `setrlimit` is recorded as `error` and never stops the launch; the
    AgentCore shape (soft == hard == 1024) sets nothing and records the ceiling."""
    # A soft limit below the hard one (docker's shape is soft 32768 / hard 65536) - here from 1024.
    raised = _FakeRlimit(1024, 65536)
    record = _run_with_rlimit(tmp_path / "raised", monkeypatch, raised)
    assert record["nofile"] == {"before": 1024, "after": 65536, "hard": 65536}
    assert raised.calls == ["setrlimit", "popen"], "raised once, before the CLI's Popen"
    assert all(isinstance(record["nofile"][k], int) for k in ("before", "after", "hard"))

    # Refused by the runtime: the limit stays, the error is in the record, the arm still ran.
    refused = _FakeRlimit(1024, 65536, refuse="not permitted by the runtime")
    record = _run_with_rlimit(tmp_path / "refused", monkeypatch, refused)
    assert (record["nofile"]["before"], record["nofile"]["after"], record["nofile"]["hard"]) == (
        1024,
        1024,
        65536,
    )
    assert record["nofile"]["error"] == "ValueError: not permitted by the runtime"
    assert refused.calls == ["setrlimit", "popen"]

    # The AgentCore session's shape (soft == hard):
    # nothing to set, no error - the record states the platform's ceiling.
    ceiling = _FakeRlimit(1024, 1024)
    record = _run_with_rlimit(tmp_path / "ceiling", monkeypatch, ceiling)
    assert record["nofile"] == {"before": 1024, "after": 1024, "hard": 1024}
    assert ceiling.calls == ["popen"], "soft == hard: setrlimit is not called"


def test_gotchas_record_the_platform_limit_establishment() -> None:
    """One bullet in the AgentCore section of `docs/gotchas.md`, after the two earlier bullets on
    the 1024 limit, names the docker figures, the two
    images, the AgentCore reading, `CAP_SYS_RESOURCE` (why the hard limit cannot be raised in a
    container), the `nofile` record in `arm-exit.json` and the agent-side workarounds
    (`npm ci --maxsockets 3`, serial installs). The gotchas file writes one bullet per line.
    """
    text = GOTCHAS.read_text(encoding="utf-8")
    candidates = [
        bullet.splitlines()[0]
        for bullet in text.split("\n- ")
        if "CAP_SYS_RESOURCE" in bullet.splitlines()[0] and "--maxsockets" in bullet.splitlines()[0]
    ]
    assert len(candidates) == 1, f"one bullet establishes the limit, found {len(candidates)}"
    (line,) = candidates
    for fact in (
        "aa-developer:2026-09",
        "aa-arm:2026-09",
        "uid 1000",
        "CAP_SYS_RESOURCE",
        "--maxsockets 3",
        "serial",
        "nofile",
        "arm-exit.json",
    ):
        assert fact in line, fact
    assert "32768" in line or "32,768" in line, "the docker soft limit"
    assert "65536" in line or "65,536" in line, "the docker hard limit"
    assert "1024" in line or "1,024" in line, "the AgentCore limit"
    predecessor = "The AgentCore session's open-files hard limit is 1024"
    assert text.index(predecessor) < text.index(line), "after the two 30/10/2026 bullets"
