"""The arm-side emitter: `extensions/agentcore/arm_observability.py` is a standard-library-
plus-`opentelemetry` copy of the generic emitter's launch, credential, span, stream-record and tailer
functions, because the arm image carries no `autonomous_agent`. These tests pin the copy to the original
on every record shape, so the two cannot drift apart unnoticed.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent import observability as generic
from extensions.agentcore import arm_observability as arm


def _joined(separator: str, *parts: str) -> str:
    """A fixture value assembled from parts, so that no literal has a credential's shape."""
    return separator.join(parts)


INVOCATION_ID = "aa-30102026T0950-0123456789abcdef0123456789abcdef"
LINES = [
    json.dumps(
        {
            "type": "assistant",
            "message": {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Reading. api_key=sk-live-123456 token: abc"},
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "Bash",
                        "input": {"command": "ls"},
                    },
                ],
            },
        }
    ),
    json.dumps(
        {
            "type": "user",
            "message": {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "is_error": True,
                        "content": "x",
                    }
                ],
            },
        }
    ),
    json.dumps({"type": "system", "subtype": "init", "cwd": "/workspace", "tools": ["Bash"]}),
    json.dumps({"type": "tool_progress", "tool_name": "Bash", "elapsed_time_seconds": 30}),
    json.dumps(
        {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "num_turns": 7,
            "total_cost_usd": 1.25,
            "result": "done",
        }
    ),
    json.dumps(
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "y" * 9000}]}}
    ),
    "not json at all",
    json.dumps([1, 2, 3]),
    "",
]


class _Records(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def _logger(name: str) -> tuple[logging.Logger, _Records]:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handler = _Records()
    logger.handlers[:] = [handler]
    return logger, handler


def _attributes(module: Any) -> dict[str, str]:
    return module.launch_attributes(
        invocation_id=INVOCATION_ID,
        run_id=INVOCATION_ID,
        role="arm",
        kind="arm",
        arm="b",
        attempt=1,
    )


def test_arm_emitter_matches_the_generic_one_on_stream_lines() -> None:
    arm_logger, arm_records = _logger("aa.test.arm")
    gen_logger, gen_records = _logger("aa.test.generic")
    for line in LINES:
        if not line:
            continue
        mine = arm.emit_stream_line(line, _attributes(arm), logger=arm_logger)
        theirs = generic.emit_stream_line(line, _attributes(generic), logger=gen_logger)
        assert mine == theirs, line[:60]
    assert len(arm_records.records) == len(gen_records.records) == len(LINES) - 1
    for a, g in zip(arm_records.records, gen_records.records, strict=True):
        assert a.getMessage() == g.getMessage()
        assert {k: v for k, v in vars(a).items() if k.startswith("aa.")} == {
            k: v for k, v in vars(g).items() if k.startswith("aa.")
        }
    # The same words, so an operator's query works on both backends.
    assert arm.ATTRIBUTE_PREFIX == generic.ATTRIBUTE_PREFIX == "aa."
    assert arm.STREAM_TYPE_RAW == generic.STREAM_TYPE_RAW
    assert arm.DEFAULT_LOGGER_NAME == generic.DEFAULT_LOGGER_NAME == "aa.trace"
    assert arm.TRACER_NAME == generic.TRACER_NAME
    assert arm.LAUNCH_SPAN_NAME == generic.LAUNCH_SPAN_NAME == "aa.launch"
    assert arm.SESSION_ID_BAGGAGE == generic.SESSION_ID_BAGGAGE == "session.id"
    assert tuple(arm.ATTRIBUTE_KEYS) == tuple(generic.ATTRIBUTE_KEYS)
    assert arm.OBSERVABILITY_ENABLED_ENV == generic.OBSERVABILITY_ENABLED_ENV
    assert tuple(arm.OTLP_ENDPOINT_KEYS) == tuple(generic.OTLP_ENDPOINT_KEYS)
    assert (arm.DETAIL_OFF, arm.DETAIL_SUMMARY, arm.DETAIL_DETAILED) == (
        generic.DETAIL_OFF,
        generic.DETAIL_SUMMARY,
        generic.DETAIL_DETAILED,
    )
    assert arm.DEFAULT_DETAIL == "detailed"


def test_arm_emitter_replays_a_file_like_the_generic_one(tmp_path: Path) -> None:
    path = tmp_path / "stream-b-1.jsonl"
    path.write_text("\n".join(LINES) + "\n", encoding="utf-8")
    arm_logger, arm_records = _logger("aa.test.arm.replay")
    gen_logger, gen_records = _logger("aa.test.generic.replay")
    assert arm.emit_stream_records(path, _attributes(arm), logger=arm_logger) == len(LINES) - 1
    assert (
        generic.emit_stream_records(path, _attributes(generic), logger=gen_logger) == len(LINES) - 1
    )
    assert [r.getMessage() for r in arm_records.records] == [
        r.getMessage() for r in gen_records.records
    ]
    assert arm.emit_stream_records(tmp_path / "missing", _attributes(arm), logger=arm_logger) == 0


def test_arm_launch_attributes_credential_rule_and_bounds_match() -> None:
    assert _attributes(arm) == _attributes(generic)
    full: dict[str, Any] = {
        "invocation_id": INVOCATION_ID,
        "run_id": "r",
        "role": "arm",
        "kind": "arm",
        "story": None,
        "job": 3,
        "attempt": "2",
    }
    assert arm.launch_attributes(**full) == generic.launch_attributes(**full)
    for bad in (
        {"aa.api_key": "x"},
        {"aa.note": "AKIAIOSFODNN7EXAMPLE"},
        {"aa.note": "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"},
        {"aa.note": _joined(".", "eyJhbGciOiJIUzI1NiJ9", "eyJzdWIiOiIxIn0", "c2lnbmF0dXJl")},
    ):
        with pytest.raises(ValueError):
            arm.credential_free(bad)
        with pytest.raises(ValueError):
            generic.credential_free(bad)
    ok = {"aa.sha": "0123456789abcdef0123456789abcdef01234567", "aa.n": 3}
    assert (
        arm.credential_free(ok)
        == generic.credential_free(ok)
        == {"aa.sha": ok["aa.sha"], "aa.n": "3"}
    )
    long = "z" * 2000
    assert arm.truncate(long) == generic.truncate(long)
    assert arm.truncate("short") == "short"
    text = "password=hunter2 and Authorization: Bearer abc.def and plain"
    assert arm.scrub_text(text) == generic.scrub_text(text)
    assert "hunter2" not in arm.scrub_text(text)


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


def test_arm_launch_span_matches_the_generic_one(monkeypatch: pytest.MonkeyPatch) -> None:
    exporter = _in_memory_tracer(monkeypatch)
    with arm.with_launch_span(
        arm.LAUNCH_SPAN_NAME, _attributes(arm), session_id=INVOCATION_ID
    ) as s:
        assert s is not None and s.is_recording()
    with generic.with_launch_span(
        generic.LAUNCH_SPAN_NAME, _attributes(generic), session_id=INVOCATION_ID
    ):
        pass
    mine, theirs = exporter.get_finished_spans()
    assert mine.name == theirs.name == "aa.launch"
    assert dict(mine.attributes) == dict(theirs.attributes)
    assert mine.attributes["session.id"] == INVOCATION_ID and mine.attributes["aa.arm"] == "b"
    with (
        pytest.raises(ValueError),
        arm.with_launch_span("aa.launch", {"aa.secret": "x"}, session_id="s"),
    ):
        pass


def test_arm_enabled_rule_and_exporters(monkeypatch: pytest.MonkeyPatch) -> None:
    from opentelemetry import trace

    assert arm.observability_enabled({}) is False
    assert arm.observability_enabled({"AGENT_OBSERVABILITY_ENABLED": "true"}) is True
    assert arm.observability_enabled({"AGENT_OBSERVABILITY_ENABLED": "false"}) is False
    assert arm.observability_enabled({"OTEL_EXPORTER_OTLP_ENDPOINT": "http://c:4318"}) is True
    for env in ({}, {"AGENT_OBSERVABILITY_ENABLED": "true"}, {"OTEL_EXPORTER_OTLP_ENDPOINT": "e"}):
        assert arm.observability_enabled(env) == generic.observability_enabled(env)
    # The arm runs under ADOT and installs no SDK of its own: a set provider is `adot`, else `none`.
    monkeypatch.setattr(trace, "get_tracer_provider", lambda: trace.ProxyTracerProvider())
    assert arm.configure_exporters({"AGENT_OBSERVABILITY_ENABLED": "true"}) == "none"
    monkeypatch.setattr(trace, "get_tracer_provider", lambda: SimpleNamespace(name="aws_distro"))
    assert arm.configure_exporters({"AGENT_OBSERVABILITY_ENABLED": "true"}) == "adot"
    assert arm.configure_exporters({}) == "none"
    assert arm.checked_detail("summary", "x") == "summary"
    assert arm.checked_detail("", "x") == arm.DEFAULT_DETAIL
    assert arm.checked_detail(None, "x") == arm.DEFAULT_DETAIL
    with pytest.raises(ValueError, match="arm-launch.json"):
        arm.checked_detail("verbose", "arm-launch.json")


def test_arm_stream_tailer_follows_and_flushes(tmp_path: Path) -> None:
    import time

    path = tmp_path / "stream-a-1.jsonl"
    seen: list[str] = []
    tailer = arm.StreamTailer(path, seen.append, interval_s=0.02)
    tailer.start()
    deadline = time.monotonic() + 2.0
    with path.open("a") as fh:
        fh.write('{"type":"system"}\n{"type":"assis')
    while tailer.emitted < 1 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert seen == ['{"type":"system"}']
    with path.open("a") as fh:
        fh.write('tant"}\n{"type":"result"}')
    while tailer.emitted < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    tailer.stop()
    assert seen == ['{"type":"system"}', '{"type":"assistant"}', '{"type":"result"}']
    assert tailer.emitted == 3 and not tailer.is_alive()
