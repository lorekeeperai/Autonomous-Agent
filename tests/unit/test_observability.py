"""Observability detail for every agent: the generic emitter in
`autonomous_agent/observability.py` — the detail words and their default,
the enabled rule that counts a named OTLP endpoint, the bridge's per-detail message, the idempotent
installer, the launch span that reuses a current span, and the AgentCore module's re-exports.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent import activity
from autonomous_agent import observability as obs
from autonomous_agent.activity import log_audit_event

INVOCATION_ID = "aa-30102026T0833-0123456789abcdef0123456789abcdef"
ENABLED = {obs.OBSERVABILITY_ENABLED_ENV: "true"}


@pytest.fixture(autouse=True)
def _clean_installation() -> Iterator[None]:
    """Every test starts and ends with nothing installed: the registry and the module's state."""
    before = list(activity._TRACE_SINKS)
    obs.uninstall_sinks()
    yield
    obs.uninstall_sinks()
    activity._TRACE_SINKS[:] = before


def _ledger(tmp_path: Path, name: str) -> dict[str, Any]:
    run_dir = tmp_path / name
    run_dir.mkdir()
    return {"run_dir": str(run_dir)}


def _attributes() -> dict[str, str]:
    return obs.launch_attributes(
        invocation_id=INVOCATION_ID, run_id="r1", role="developer[S-1]", kind="child", story="S-1"
    )


def test_resolve_detail_default_and_words() -> None:
    assert obs.OBSERVABILITY_DETAILS == ("off", "summary", "detailed")
    assert obs.DEFAULT_OBSERVABILITY_DETAIL == "detailed"
    assert obs.OBSERVABILITY_DETAIL_ENV == "AA_OBSERVABILITY_DETAIL"
    assert obs.resolve_detail({}) == "detailed", "unset means the default, detailed"
    assert obs.resolve_detail({obs.OBSERVABILITY_DETAIL_ENV: ""}) == "detailed"
    for word, expected in (("off", "off"), (" Summary ", "summary"), ("DETAILED", "detailed")):
        assert obs.resolve_detail({obs.OBSERVABILITY_DETAIL_ENV: word}) == expected
    with pytest.raises(ValueError, match=obs.OBSERVABILITY_DETAIL_ENV):
        obs.resolve_detail({obs.OBSERVABILITY_DETAIL_ENV: "verbose"})
    # A settings-like object wins: its word is the run's, whatever the environment says.
    settings = SimpleNamespace(observability_detail="summary")
    assert obs.resolve_detail(settings) == "summary"
    with pytest.raises(ValueError, match="observability_detail"):
        obs.resolve_detail(SimpleNamespace(observability_detail="loud"))
    # The strict parser both sources share: empty is unset, a bad word names its source.
    assert obs.parse_detail(None, "x") is None and obs.parse_detail("  ", "x") is None
    assert obs.parse_detail("Off", "x") == "off"
    with pytest.raises(ValueError, match="the config file"):
        obs.parse_detail("no", "observability_detail in the config file")
    with pytest.raises(ValueError, match="must be a string"):
        obs.parse_detail(3, "x")


def test_observability_enabled_counts_a_named_endpoint() -> None:
    assert obs.OTLP_ENDPOINT_KEYS == (
        "OTEL_EXPORTER_OTLP_ENDPOINT",
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
        "OTEL_EXPORTER_OTLP_LOGS_ENDPOINT",
    )
    assert obs.observability_enabled({}) is False
    assert obs.observability_enabled({obs.OBSERVABILITY_ENABLED_ENV: "false"}) is False
    assert obs.observability_enabled(ENABLED) is True
    for key in obs.OTLP_ENDPOINT_KEYS:
        assert obs.observability_enabled({key: "http://127.0.0.1:4318"}) is True, key
        assert obs.observability_enabled({key: "  "}) is False, "a blank endpoint names nothing"


def test_bridge_message_per_detail() -> None:
    result = {
        "node": "tool",
        "phase": "result",
        "role": "developer[S-1]",
        "seq": 7,
        "tool": "sandbox_shell",
        "ok": False,
        "elapsed_s": 12.3456,
        "error": "exit 1",
    }
    summary = obs.TraceLogBridge(detail="summary")
    assert summary.detail == "summary"
    assert summary.format_message(result) == "tool/result", "the 25/10/2026 message, unchanged"
    detailed = obs.TraceLogBridge(detail="detailed")
    assert (
        detailed.format_message(result) == "developer[S-1] tool/result sandbox_shell ok=False 12.3s"
    )
    assert detailed.format_message({"node": "model", "phase": "call", "role": "business"}) == (
        "business model/call"
    )
    assert (
        detailed.format_message(
            {"node": "model", "phase": "call", "role": "business", "stop_reason": "end_turn"}
        )
        == "business model/call stop=end_turn"
    )
    assert (
        detailed.format_message({"phase": "x"}) == "- -/x"
    ), "a missing field is a dash, never a raise"
    with pytest.raises(ValueError, match="detail"):
        obs.TraceLogBridge(detail="loud")


def test_bridge_records_carry_the_detailed_message(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    installed = obs.install_sinks(ENABLED, detail="detailed", attributes=_attributes())
    assert installed is not None
    ledger = _ledger(tmp_path, "d")
    with caplog.at_level(logging.INFO, logger=obs.DEFAULT_LOGGER_NAME):
        log_audit_event(
            ledger,
            {"node": "tool", "phase": "attempt", "role": "developer[S-1]", "seq": 1, "tool": "x"},
        )
        log_audit_event(
            ledger,
            {
                "node": "tool",
                "phase": "result",
                "role": "developer[S-1]",
                "seq": 1,
                "tool": "x",
                "ok": True,
                "elapsed_s": 0.5,
            },
        )
    records = [r for r in caplog.records if r.name == obs.DEFAULT_LOGGER_NAME]
    assert [r.getMessage() for r in records] == [
        "developer[S-1] tool/attempt x",
        "developer[S-1] tool/result x ok=True 0.5s",
    ]
    assert records[1].__dict__["aa.elapsed_s"] == 0.5 and records[1].__dict__["aa.story"] == "S-1"


def test_install_sinks_is_idempotent_and_off_installs_nothing() -> None:
    assert obs.install_sinks(ENABLED, detail="off") is None
    assert obs.install_sinks({}, detail="detailed") is None, "nothing enabled, nothing installed"
    assert activity._TRACE_SINKS == []
    with pytest.raises(ValueError, match="detail"):
        obs.install_sinks(ENABLED, detail="loud")

    first = obs.install_sinks(ENABLED, detail="summary", attributes=_attributes())
    assert first is not None and first.detail == "summary"
    assert isinstance(first.bridge, obs.TraceLogBridge)
    assert activity._TRACE_SINKS == [first.bridge], "one sink per process"
    assert first.attributes["aa.story"] == "S-1"

    again = obs.install_sinks(ENABLED, detail="summary", attributes=_attributes())
    assert again is first and activity._TRACE_SINKS == [first.bridge], "the same installation"

    other = dict(_attributes(), **{"aa.story": "S-2"})
    repointed = obs.install_sinks(ENABLED, detail="summary", attributes=other)
    assert repointed is first and first.attributes["aa.story"] == "S-2"
    assert first.bridge.attributes["aa.story"] == "S-2", "the bridge follows the launch"
    assert activity._TRACE_SINKS == [first.bridge]

    changed = obs.install_sinks(ENABLED, detail="detailed", attributes=other)
    assert changed is not first and changed is not None and changed.detail == "detailed"
    assert activity._TRACE_SINKS == [changed.bridge], "a new detail replaces the installation"

    # A registry emptied behind the installer's back (a test fixture, a caller's reset) is repaired:
    # the installed bridge is registered again rather than silently absent.
    activity._TRACE_SINKS[:] = []
    assert obs.install_sinks(ENABLED, detail="detailed", attributes=other) is changed
    assert activity._TRACE_SINKS == [changed.bridge]

    obs.uninstall_sinks()
    assert activity._TRACE_SINKS == [] and obs.installed_sinks() is None
    obs.uninstall_sinks()  # twice is fine

    with pytest.raises(ValueError, match="aa.api_key"):
        obs.install_sinks(ENABLED, detail="summary", attributes={"aa.api_key": "x"})


def test_launch_span_reuses_a_current_span(monkeypatch: pytest.MonkeyPatch) -> None:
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
    attributes = _attributes()
    assert obs.current_span_is_recording() is False
    with obs.with_launch_span("aa.launch", attributes, session_id=INVOCATION_ID) as outer:
        assert outer is not None and obs.current_span_is_recording() is True
        with obs.with_launch_span(
            "aa.launch", attributes, session_id=INVOCATION_ID, reuse_current=True
        ) as inner:
            assert inner is outer, "a current recording span is reused, not nested"
        with obs.with_launch_span("aa.child", attributes, session_id=INVOCATION_ID) as nested:
            assert nested is not outer, "without reuse_current a child span opens"
    names = [span.name for span in exporter.get_finished_spans()]
    assert names == ["aa.child", "aa.launch"]
    # Nothing current: reuse_current opens a span like the plain call.
    with obs.with_launch_span(
        "aa.launch", attributes, session_id=INVOCATION_ID, reuse_current=True
    ) as fresh:
        assert fresh is not None and fresh.is_recording()
    assert len(exporter.get_finished_spans()) == 3
    # `opentelemetry` hidden: still a no-op, including the reuse path.
    for module in ("opentelemetry", "opentelemetry.trace", "opentelemetry.baggage"):
        monkeypatch.setitem(sys.modules, module, None)
    monkeypatch.setitem(sys.modules, "opentelemetry.context", None)
    assert obs.current_span_is_recording() is False
    with obs.with_launch_span(
        "aa.launch", attributes, session_id=INVOCATION_ID, reuse_current=True
    ) as none:
        assert none is None


def test_agentcore_module_reexports_the_generic_names() -> None:
    from extensions.agentcore import observability as agentcore

    for name in (
        "ATTRIBUTE_KEYS",
        "ATTRIBUTE_PREFIX",
        "DEFAULT_LOGGER_NAME",
        "OBSERVABILITY_ENABLED_ENV",
        "SESSION_ID_BAGGAGE",
        "TRACER_NAME",
        "TraceLogBridge",
        "credential_free",
        "launch_attributes",
        "looks_like_credential",
        "observability_enabled",
        "with_launch_span",
    ):
        assert getattr(agentcore, name) is getattr(obs, name), name
        assert name in agentcore.__all__, name
    for name in ("OTEL_ENV", "LOG_GROUP_ROOT", "dashboard_url", "insights_query", "log_group_for"):
        assert name in agentcore.__all__, name
    assert "install_bridge" in agentcore.__all__
    # `install_bridge` installs at the detail the environment resolves - `detailed` by default - and
    # returns the bridge.
    bridge = agentcore.install_bridge(dict(agentcore.OTEL_ENV), attributes=_attributes())
    assert isinstance(bridge, obs.TraceLogBridge) and bridge.detail == "detailed"
    assert activity._TRACE_SINKS == [bridge]
    assert obs.installed_sinks() is not None and obs.installed_sinks().bridge is bridge
    assert agentcore.install_bridge({}) is None
    summary = agentcore.install_bridge(
        dict(agentcore.OTEL_ENV, **{obs.OBSERVABILITY_DETAIL_ENV: "summary"})
    )
    assert summary is not None and summary.detail == "summary" and summary is not bridge


# ---------------------------------------------------------------------------------------------------
# Per-call spans
# ---------------------------------------------------------------------------------------------------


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


def test_event_span_sink_pairs_tool_attempt_and_result(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    exporter = _in_memory_tracer(monkeypatch)
    installed = obs.install_sinks(ENABLED, detail="detailed", attributes=_attributes())
    assert installed is not None and isinstance(installed.spans, obs.EventSpanSink)
    assert activity._TRACE_SINKS == [installed.bridge], "the span sink rides inside the bridge"
    ledger = _ledger(tmp_path, "spans")
    log_audit_event(
        ledger,
        {
            "node": "tool",
            "phase": "attempt",
            "role": "developer[S-1]",
            "seq": 3,
            "tool": "x",
            "args": {"path": "a"},
        },
    )
    assert exporter.get_finished_spans() == (), "open until the result"
    log_audit_event(
        ledger,
        {
            "node": "tool",
            "phase": "result",
            "role": "developer[S-1]",
            "seq": 3,
            "tool": "x",
            "ok": False,
            "elapsed_s": 1.25,
            "error": "exit 1: authorization_token=ghp_secret",
        },
    )
    spans = exporter.get_finished_spans()
    assert [s.name for s in spans] == ["aa.tool"]
    attrs = dict(spans[0].attributes or {})
    assert attrs["aa.role"] == "developer[S-1]" and attrs["aa.seq"] == 3 and attrs["aa.tool"] == "x"
    assert attrs["aa.ok"] is False and attrs["aa.elapsed_s"] == 1.25
    assert attrs["aa.story"] == "S-1", "the launch attributes ride on every span"
    assert "ghp_secret" not in str(attrs["aa.error"]) and "aa.args" not in attrs
    assert spans[0].end_time - spans[0].start_time > 0
    assert installed.spans.open_count == 0


def test_event_span_sink_model_call_and_unmatched_attempt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    exporter = _in_memory_tracer(monkeypatch)
    installed = obs.install_sinks(ENABLED, detail="detailed", attributes=_attributes())
    assert installed is not None
    ledger = _ledger(tmp_path, "model")
    log_audit_event(
        ledger,
        {
            "node": "model",
            "phase": "call",
            "role": "business",
            "elapsed_s": 2.5,
            "stop_reason": "end_turn",
        },
    )
    (model,) = exporter.get_finished_spans()
    assert model.name == "aa.model"
    assert dict(model.attributes)["aa.stop_reason"] == "end_turn"
    assert abs((model.end_time - model.start_time) / 1e9 - 2.5) < 0.05, "start = end - elapsed"
    log_audit_event(ledger, {"node": "model", "phase": "call", "role": "business"})
    assert len(exporter.get_finished_spans()) == 2, "no elapsed: a zero-length span, still one"
    # Two attempts of one role without a result: the first is ended when the second opens.
    log_audit_event(
        ledger, {"node": "tool", "phase": "attempt", "role": "business", "seq": 1, "tool": "a"}
    )
    log_audit_event(
        ledger, {"node": "tool", "phase": "attempt", "role": "business", "seq": 2, "tool": "b"}
    )
    names = [s.name for s in exporter.get_finished_spans()]
    assert names.count("aa.tool") == 1 and installed.spans.open_count == 1
    # Uninstalling ends what is still open.
    obs.uninstall_sinks()
    assert [s.name for s in exporter.get_finished_spans()].count("aa.tool") == 2
    assert installed.spans.open_count == 0


def test_event_span_sink_never_raises_and_summary_opens_none(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    exporter = _in_memory_tracer(monkeypatch)
    sink = obs.EventSpanSink(attributes=_attributes())
    sink({"node": "tool", "phase": "attempt", "role": "r"})  # no seq
    sink({"node": "tool", "phase": "result", "role": "r", "seq": "x"})  # no matching attempt
    sink({"node": "guardrail", "phase": "refused"})  # not a span-bearing event
    sink({})  # nothing at all
    sink.close()
    assert [s.name for s in exporter.get_finished_spans()] == [
        "aa.tool"
    ], "the seq-less attempt was ended"
    with pytest.raises(ValueError, match="aa.api_key"):
        obs.EventSpanSink(attributes={"aa.api_key": "x"})
    # `summary` installs no span sink and opens no span per event.
    installed = obs.install_sinks(ENABLED, detail="summary", attributes=_attributes())
    assert installed is not None and installed.spans is None
    ledger = _ledger(tmp_path, "summary")
    log_audit_event(
        ledger, {"node": "model", "phase": "call", "role": "business", "elapsed_s": 1.0}
    )
    assert len(exporter.get_finished_spans()) == 1


# ---------------------------------------------------------------------------------------------------
# Exporters, stream records, the tailer
# ---------------------------------------------------------------------------------------------------

ENDPOINT = {
    obs.OBSERVABILITY_ENABLED_ENV: "true",
    "OTEL_EXPORTER_OTLP_ENDPOINT": "http://127.0.0.1:4318",
}


@pytest.fixture(autouse=True)
def _clean_exporters(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """`configure_exporters` is idempotent per process: every test starts unconfigured and leaves the
    `aa.trace` logger's handlers as it found them."""
    monkeypatch.setattr(obs, "_EXPORTER", None)
    logger = logging.getLogger(obs.DEFAULT_LOGGER_NAME)
    handlers = list(logger.handlers)
    yield
    logger.handlers[:] = handlers


def test_configure_exporters_none_otlp_adot_and_idempotent(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("opentelemetry.sdk.trace")
    from opentelemetry import _logs, trace

    logger = logging.getLogger(obs.DEFAULT_LOGGER_NAME)
    before = list(logger.handlers)
    # No endpoint named: nothing to export to, nothing installed, the proxy provider untouched.
    set_calls: list[Any] = []
    monkeypatch.setattr(trace, "set_tracer_provider", lambda p: set_calls.append(("trace", p)))
    monkeypatch.setattr(_logs, "set_logger_provider", lambda p: set_calls.append(("logs", p)))
    monkeypatch.setattr(trace, "get_tracer_provider", lambda: trace.ProxyTracerProvider())
    assert obs.configure_exporters(ENABLED) == obs.EXPORTER_NONE
    assert obs.configure_exporters({}) == obs.EXPORTER_NONE
    assert set_calls == [] and logger.handlers == before
    # An endpoint and a fresh proxy: one SDK TracerProvider, one LoggerProvider, one LoggingHandler.
    assert obs.configure_exporters(ENDPOINT) == obs.EXPORTER_OTLP
    assert [kind for kind, _ in set_calls] == ["trace", "logs"]
    tracer_provider, logger_provider = set_calls[0][1], set_calls[1][1]
    assert type(tracer_provider).__name__ == "TracerProvider"
    assert type(logger_provider).__name__ == "LoggerProvider"
    service = tracer_provider.resource.attributes["service.name"]
    assert service == obs.DEFAULT_SERVICE_NAME == "autonomous-agent"
    added = [h for h in logger.handlers if h not in before]
    assert len(added) == 1 and type(added[0]).__name__ == "LoggingHandler"
    # Idempotent: the same answer, no second provider, no second handler.
    assert obs.configure_exporters(ENDPOINT) == obs.EXPORTER_OTLP
    assert len(set_calls) == 2 and len(logger.handlers) == len(before) + 1
    tracer_provider.shutdown()
    logger_provider.shutdown()
    # A provider already set (ADOT under AgentCore, or Strands' own setup) is left alone.
    monkeypatch.setattr(obs, "_EXPORTER", None)
    monkeypatch.setattr(trace, "get_tracer_provider", lambda: SimpleNamespace(name="aws_distro"))
    assert obs.configure_exporters(ENDPOINT) == obs.EXPORTER_ADOT
    assert len(set_calls) == 2
    # The service name follows OTEL_SERVICE_NAME, then the caller's word.
    monkeypatch.setattr(obs, "_EXPORTER", None)
    monkeypatch.setattr(trace, "get_tracer_provider", lambda: trace.ProxyTracerProvider())
    assert (
        obs.configure_exporters({**ENDPOINT, "OTEL_SERVICE_NAME": "svc"}, service_name="aa.x")
        == "otlp"
    )
    assert set_calls[2][1].resource.attributes["service.name"] == "svc"
    set_calls[2][1].shutdown()
    set_calls[3][1].shutdown()
    monkeypatch.setattr(obs, "_EXPORTER", None)
    assert obs.configure_exporters(ENDPOINT, service_name="aa.developer") == "otlp"
    assert set_calls[4][1].resource.attributes["service.name"] == "aa.developer"
    set_calls[4][1].shutdown()
    set_calls[5][1].shutdown()


class _Records(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def _stream_logger(name: str) -> tuple[logging.Logger, _Records]:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handler = _Records()
    logger.handlers[:] = [handler]
    return logger, handler


def test_emit_stream_line_shapes_and_bounds() -> None:
    import json

    logger, handler = _stream_logger("aa.test.stream")
    attributes = obs.launch_attributes(
        invocation_id=INVOCATION_ID,
        run_id=INVOCATION_ID,
        role="arm",
        kind="arm",
        arm="b",
        attempt=1,
    )
    assistant = json.dumps(
        {
            "type": "assistant",
            "message": {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Let me look. api_key=sk-live-123456"},
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "mcp__lorekeeper__search_code",
                        "input": {"q": "x"},
                    },
                ],
            },
        }
    )
    fields = obs.emit_stream_line(assistant, attributes, logger=logger)
    assert fields["aa.stream_type"] == "assistant"
    assert fields["aa.tool"] == "mcp__lorekeeper__search_code"
    assert fields["aa.role"] == "arm" and fields["aa.arm"] == "b"
    assert "sk-live-123456" not in fields["aa.text"] and "api_key=" in fields["aa.text"]
    assert "aa.is_error" not in fields
    user = json.dumps(
        {
            "type": "user",
            "message": {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "is_error": True,
                        "content": "boom",
                    }
                ],
            },
        }
    )
    assert obs.emit_stream_line(user, attributes, logger=logger)["aa.is_error"] is True
    system = json.dumps(
        {"type": "system", "subtype": "init", "cwd": "/workspace", "tools": ["Bash"]}
    )
    assert (
        obs.emit_stream_line(system, attributes, logger=logger)["aa.stream_type"] == "system/init"
    )
    result = json.dumps(
        {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "num_turns": 104,
            "total_cost_usd": 11.5277,
            "result": "done",
        }
    )
    fields = obs.emit_stream_line(result, attributes, logger=logger)
    assert fields["aa.stream_type"] == "result/success"
    assert fields["aa.is_error"] is False and fields["aa.num_turns"] == 104
    assert fields["aa.total_cost_usd"] == 11.5277
    long = json.dumps(
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "x" * 10_000}]}}
    )
    assert len(obs.emit_stream_line(long, attributes, logger=logger)["aa.text"]) < 1_000
    raw = obs.emit_stream_line("not json at all", attributes, logger=logger)
    assert raw["aa.stream_type"] == "raw" and raw["aa.text"] == "not json at all"
    assert (
        obs.emit_stream_line(json.dumps([1, 2]), attributes, logger=logger)["aa.stream_type"]
        == "raw"
    )
    # One record per line, every attribute on the record, the message readable without them.
    assert len(handler.records) == 7
    first = handler.records[0]
    assert (
        getattr(first, "aa.tool") == "mcp__lorekeeper__search_code"
        and getattr(first, "aa.arm") == "b"
    )
    assert first.getMessage() == "arm stream assistant mcp__lorekeeper__search_code"
    assert handler.records[3].getMessage() == "arm stream result/success turns=104 cost=11.5277"
    assert handler.records[1].getMessage() == "arm stream user error"
    # Never raises on a credential-shaped attribute: the record is dropped, the fields still return.
    bad = obs.emit_stream_line(system, {**attributes, "aa.api_key": "x"}, logger=logger)
    assert bad["aa.stream_type"] == "system/init" and "aa.api_key" not in bad


def test_emit_stream_records_replays_a_finished_file(tmp_path: Path) -> None:
    logger, handler = _stream_logger("aa.test.replay")
    path = tmp_path / "stream-a-1.jsonl"
    path.write_text(
        '{"type":"system","subtype":"init"}\n{"type":"assistant","message":{"content":[]}}\n\n{"type":"result","subtype":"success"}\n'
    )
    assert obs.emit_stream_records(path, _attributes(), logger=logger) == 3
    assert [getattr(r, "aa.stream_type") for r in handler.records] == [
        "system/init",
        "assistant",
        "result/success",
    ]
    assert obs.emit_stream_records(tmp_path / "missing.jsonl", _attributes(), logger=logger) == 0


def test_stream_tailer_follows_and_flushes(tmp_path: Path) -> None:
    import time

    path = tmp_path / "stream-b-1.jsonl"
    seen: list[str] = []
    tailer = obs.StreamTailer(path, seen.append, interval_s=0.02)
    tailer.start()  # the file does not exist yet: the tailer waits for it
    deadline = time.monotonic() + 2.0
    with path.open("a") as fh:
        fh.write('{"type":"system"}\n{"type":"assis')
        fh.flush()
    while tailer.emitted < 1 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert seen == ['{"type":"system"}'], "a partial line is kept until its newline arrives"
    with path.open("a") as fh:
        fh.write('tant"}\n{"type":"result"}')
        fh.flush()
    while tailer.emitted < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert seen == ['{"type":"system"}', '{"type":"assistant"}']
    tailer.stop()
    assert seen[-1] == '{"type":"result"}' and tailer.emitted == 3, "stop flushes the remainder"
    assert not tailer.is_alive()
    # A tailer whose callback raises keeps going: the line is counted as seen, the error is its own.
    bad = obs.StreamTailer(path, lambda line: 1 / 0, interval_s=0.02)
    bad.start()
    bad.stop()
    assert bad.emitted == 3 and bad.errors == 3


# ---------------------------------------------------------------------------------------------------
# The whole feature in one test
# ---------------------------------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[2]
#: The names `extensions.agentcore.observability` exports; every one must stay.
NAMES_OF_25_10_2026 = (
    "ATTRIBUTE_KEYS",
    "ATTRIBUTE_PREFIX",
    "DEFAULT_LOGGER_NAME",
    "LAUNCH_SPAN_NAME",
    "LOG_GROUP_ROOT",
    "OBSERVABILITY_ENABLED_ENV",
    "OTEL_ENV",
    "SESSION_ID_BAGGAGE",
    "TRACER_NAME",
    "TraceLogBridge",
    "credential_free",
    "dashboard_url",
    "insights_query",
    "install_bridge",
    "launch_attributes",
    "log_group_for",
    "looks_like_credential",
    "observability_enabled",
    "with_launch_span",
)


def _credential_free_everywhere(spans: Any, records: list[logging.LogRecord]) -> None:
    """Clause (5): no attribute of any span or record names or carries a credential."""
    for span in spans:
        for key, value in dict(span.attributes).items():
            assert not activity._REDACT_KEY.search(key), key
            assert not obs.looks_like_credential(str(value)), key
    for record in records:
        for key, value in vars(record).items():
            if key.startswith(obs.ATTRIBUTE_PREFIX):
                assert not activity._REDACT_KEY.search(key), key
                assert not obs.looks_like_credential(str(value)), key


def test_exit_criteria_observability_detail_for_every_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The five clauses of the feature, plus the documentation that states it."""
    from autonomous_agent.agent_main import run_agent
    from autonomous_agent.agent_protocol import KIND_ROLE, AgentSpec
    from autonomous_agent.config import Settings
    from extensions.agentcore import arm_server
    from extensions.agentcore import observability as agentcore_obs
    from extensions.agentcore.constants import ARM_EXIT_FILE
    from extensions.agentcore.runtime_app import FakeApp
    from tests.unit.test_agent_main import (
        FakeAgent,
        FakeClient,
        _launch,
        _requirement_set,
        _settings,
    )
    from tests.unit.test_agentcore_arm_server import STREAM_SCRIPT
    from tests.unit.test_agentcore_arm_server import _arm_layout as arm_layout
    from tests.unit.test_agentcore_arm_server import _join as join_arm

    # (1) the setting: `detailed` by default, the three words from either source, anything else refused
    # naming its source (the config-file source is pinned in tests/unit/test_config.py).
    base = {"LOREKEEPER_PYTHON": "/tmp/py"}
    assert Settings.from_env(base).observability_detail == "detailed"
    for word in ("off", "summary", "detailed"):
        assert (
            Settings.from_env({**base, "AA_OBSERVABILITY_DETAIL": word}).observability_detail
            == word
        )
    with pytest.raises(ValueError, match="AA_OBSERVABILITY_DETAIL"):
        Settings.from_env({**base, "AA_OBSERVABILITY_DETAIL": "verbose"})

    # (2) a stubbed role launch at the three details.
    exporter = _in_memory_tracer(monkeypatch)
    logger = logging.getLogger(obs.DEFAULT_LOGGER_NAME)
    records: list[logging.LogRecord] = []

    class Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    handler = Capture()
    logger.addHandler(handler)
    configured: list[dict[str, str]] = []
    monkeypatch.setattr(
        obs, "configure_exporters", lambda env, **kw: (configured.append(dict(env)), "otlp")[1]
    )
    ledgers: list[dict[str, Any]] = []

    class TracingAgent(FakeAgent):
        """A role whose one turn calls one tool and the model once, on the ledger's trace."""

        async def invoke_async(
            self, task: Any, invocation_state: dict[str, Any] | None = None
        ) -> Any:
            ledger = ledgers[-1]
            role = "business"
            log_audit_event(
                ledger,
                {
                    "node": "tool",
                    "phase": "attempt",
                    "role": role,
                    "seq": 1,
                    "tool": "search_code",
                    "args": {"q": "x"},
                },
            )
            log_audit_event(
                ledger,
                {
                    "node": "tool",
                    "phase": "result",
                    "role": role,
                    "seq": 1,
                    "tool": "search_code",
                    "ok": True,
                    "elapsed_s": 0.5,
                },
            )
            log_audit_event(
                ledger,
                {
                    "node": "model",
                    "phase": "call",
                    "role": role,
                    "stop_reason": "end_turn",
                    "elapsed_s": 2.0,
                },
            )
            return await super().invoke_async(task, invocation_state)

    def roles_builder(s: Settings, **kwargs: Any) -> Any:
        ledgers.append(kwargs["ledger"])
        return SimpleNamespace(business=TracingAgent(_requirement_set()), developer_factory=None)

    store = {"LOREKEEPER_AWS_ACCESS_KEY_ID": "AKIASTORE", "LOREKEEPER_S3_KB_BUCKET": "b"}
    env = {
        **store,
        "OTEL_EXPORTER_OTLP_ENDPOINT": "http://collector:4318",
        "AA_INVOCATION_ID": "aa-exit-1",
    }

    def launch(detail: str) -> Any:
        settings = _settings(tmp_path, AA_OBSERVABILITY_DETAIL=detail)
        spec = AgentSpec(kind=KIND_ROLE, role="business", label="business")
        agent_dir = _launch(tmp_path / detail, spec, settings)
        return run_agent(
            agent_dir,
            env=env,
            roles_builder=roles_builder,
            client_factory=lambda s, e: FakeClient(),
        )

    try:
        assert launch("detailed").ok
        assert (
            configured and configured[-1]["OTEL_EXPORTER_OTLP_ENDPOINT"] == "http://collector:4318"
        )
        spans = exporter.get_finished_spans()
        # The model span is back-dated by its `elapsed_s`, so it sorts first by start time: names only.
        assert sorted(s.name for s in spans) == ["aa.launch", "aa.model", "aa.tool"]
        tool = next(s for s in spans if s.name == "aa.tool")
        assert tool.attributes["aa.ok"] is True and tool.attributes["aa.elapsed_s"] == 0.5
        assert (
            tool.attributes["aa.tool"] == "search_code" and tool.attributes["aa.role"] == "business"
        )
        model = next(s for s in spans if s.name == "aa.model")
        assert model.attributes["aa.stop_reason"] == "end_turn"
        assert model.end_time - model.start_time >= 1_900_000_000, "back-dated by elapsed_s"
        launch_span = next(s for s in spans if s.name == "aa.launch")
        assert launch_span.attributes["aa.invocation_id"] == "aa-exit-1"
        assert launch_span.attributes["session.id"] == "aa-exit-1"
        # `run_agent` also records the MCP status (`agent/mcp`); the clause is about tool and model events.
        calls = lambda: [  # a one-line view of the records
            r.getMessage() for r in records if getattr(r, "aa.node", None) in ("tool", "model")
        ]
        assert calls() == [
            "business tool/attempt search_code",
            "business tool/result search_code ok=True 0.5s",
            "business model/call stop=end_turn 2.0s",
        ]
        assert all(getattr(r, "aa.run_id") == "run-9" for r in records if hasattr(r, "aa.node"))
        _credential_free_everywhere(spans, records)
        # summary: the launch span and `node/phase` messages only.
        exporter.clear()
        records.clear()
        assert launch("summary").ok
        assert [s.name for s in exporter.get_finished_spans()] == ["aa.launch"]
        assert calls() == ["tool/attempt", "tool/result", "model/call"]
        # off: nothing.
        exporter.clear()
        records.clear()
        assert launch("off").ok
        assert (
            exporter.get_finished_spans() == ()
            and [r for r in records if hasattr(r, "aa.node")] == []
        )

        # (3) the arm runtime: a three-line child at `detailed` → three records naming the tool.
        exporter.clear()
        records.clear()
        root, launch_file = arm_layout(tmp_path / "arm", [sys.executable, "-c", STREAM_SCRIPT])
        state = arm_server.ServerState(app=FakeApp())
        answer = arm_server._start(
            {"action": "run", "launch_file": str(launch_file)},
            state=state,
            root=root,
            environ={
                "AGENT_OBSERVABILITY_ENABLED": "true",
                "PATH": os.environ.get("PATH", "/usr/bin"),
            },
            clock=time.time,
        )
        assert answer["accepted"] is True
        join_arm(state)
        stream = [r for r in records if hasattr(r, "aa.stream_type")]
        assert [getattr(r, "aa.stream_type") for r in stream] == [
            "system/init",
            "assistant",
            "result/success",
        ]
        assert getattr(stream[1], "aa.tool") == "Bash"
        exit_record = json.loads(launch_file.with_name(ARM_EXIT_FILE).read_text(encoding="utf-8"))
        assert exit_record["stream_records"] == 3
        assert [s.name for s in exporter.get_finished_spans()] == ["aa.launch"]
        _credential_free_everywhere(exporter.get_finished_spans(), records)
    finally:
        logger.removeHandler(handler)

    # (4) the AgentCore module exports every listed name; `install_bridge` defaults to `detailed`.
    for name in NAMES_OF_25_10_2026:
        assert hasattr(agentcore_obs, name) and name in agentcore_obs.__all__, name
    obs.uninstall_sinks()
    bridge = agentcore_obs.install_bridge({"AGENT_OBSERVABILITY_ENABLED": "true"})
    assert isinstance(bridge, obs.TraceLogBridge) and bridge.detail == "detailed"
    assert activity._TRACE_SINKS == [bridge]

    # The documentation states the feature.
    guide = (REPO_ROOT / "docs/operator-guide.md").read_text(encoding="utf-8")
    assert "observability_detail" in guide and "AA_OBSERVABILITY_DETAIL" in guide
    assert "OTEL_EXPORTER_OTLP_ENDPOINT" in guide and "AGENT_OBSERVABILITY_ENABLED" in guide
    architecture = (REPO_ROOT / "docs" / "architecture.md").read_text(encoding="utf-8")
    assert (
        "install_sinks" in architecture
        and "`summary`" in architecture
        and "`detailed`" in architecture
    )
    assert "EventSpanSink" in architecture and "configure_exporters" in architecture
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "observability: detail=" in readme and "AA_OBSERVABILITY_DETAIL" in readme
