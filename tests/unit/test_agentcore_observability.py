"""AgentCore observability -
the trace sink registry in `activity`, the launch attributes, the span + baggage context manager, the
trace -> `logging` bridge and the three operator strings.

`trace.jsonl` stays the record of truth and `append_trace` its one writer: the registry is consulted
*after* the write, every sink exception is swallowed, and with no sink registered the file is byte for
byte what `append_trace` alone writes. The bridge is gated on `AGENT_OBSERVABILITY_ENABLED` and
redacts a copy, so what reaches the OTel log record carries `«redacted»` where the event carried a
token while the line on disk is untouched. No credential reaches a span attribute: a credential-shaped
value is refused by name (the `_redact` key rule) and by shape (`AKIA…`, a 40-char base64 secret).
"""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import activity
from autonomous_agent.activity import (
    REDACTED,
    _fit_to_budget,
    log_audit_event,
    register_trace_sink,
    unregister_trace_sink,
)
from autonomous_agent.ledger import append_trace
from extensions.agentcore.constants import OTEL_ENV
from extensions.agentcore.observability import (
    ATTRIBUTE_KEYS,
    LOG_GROUP_ROOT,
    OBSERVABILITY_ENABLED_ENV,
    SESSION_ID_BAGGAGE,
    TraceLogBridge,
    credential_free,
    dashboard_url,
    insights_query,
    install_bridge,
    launch_attributes,
    log_group_for,
    observability_enabled,
    with_launch_span,
)


def _joined(separator: str, *parts: str) -> str:
    """A fixture value assembled from parts, so that no literal has a credential's shape."""
    return separator.join(parts)


#: AWS's documented example key pair - the shapes a real credential takes, never a real one.
EXAMPLE_ACCESS_KEY_ID = "AKIAIOSFODNN7EXAMPLE"
EXAMPLE_SECRET_KEY = _joined("/", "wJalrXUtnFEMI", "K7MDENG", "bPxRfiCYEXAMPLEKEY")
EXAMPLE_SESSION_KEY_ID = "ASIAIOSFODNN7EXAMPLE"
EXAMPLE_JWT = _joined(".", "eyJhbGciOiJIUzI1NiJ9", "eyJzdWIiOiJhYSJ9", "c2lnbmF0dXJl")

INVOCATION_ID = "aa-25102026T1700-0123456789abcdef0123456789abcdef"


@pytest.fixture(autouse=True)
def _registry_restored() -> Iterator[None]:
    """Leave `_TRACE_SINKS` as it was found: a failing test must not leak a sink into the suite."""
    before = list(activity._TRACE_SINKS)
    yield
    activity._TRACE_SINKS[:] = before


def _ledger(tmp_path: Path, name: str) -> dict[str, Any]:
    run_dir = tmp_path / name
    run_dir.mkdir()
    return {"run_dir": str(run_dir)}


def _trace_lines(ledger: dict[str, Any]) -> list[dict[str, Any]]:
    text = (Path(ledger["run_dir"]) / "trace.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


def _events() -> list[dict[str, Any]]:
    return [
        {
            "node": "tool",
            "phase": "attempt",
            "role": "developer",
            "seq": 1,
            "tool": "clone_repository",
            "args": {"url": "https://example.invalid/r.git", "authorization_token": "ghp_secret"},
        },
        {"node": "model", "phase": "call", "role": "developer", "turn": 1},
        # Over the 8 KB budget: `_fit_to_budget` drops `args` and marks it, and the sink must see
        # exactly what was written, not what the caller passed.
        {
            "node": "tool",
            "phase": "attempt",
            "role": "developer",
            "seq": 2,
            "args": {"x": "y" * 9000},
        },
    ]


def test_trace_sinks_receive_every_event_and_never_break_the_write(tmp_path: Path) -> None:
    assert activity._TRACE_SINKS == [], "the registry is inert by default"

    seen: list[dict[str, Any]] = []

    def boom(event: dict[str, Any]) -> None:
        raise RuntimeError("a sink that raises must not lose a line")

    register_trace_sink(seen.append)
    register_trace_sink(seen.append)  # idempotent: one registration, one call per event
    register_trace_sink(boom)
    assert activity._TRACE_SINKS == [seen.append, boom]

    ledger = _ledger(tmp_path, "a")
    for event in _events():
        log_audit_event(ledger, event)

    written = _trace_lines(ledger)
    assert len(written) == 3, "the raising sink lost no line"
    assert seen == written, "each sink sees the fitted event, exactly as written"
    assert "args" not in seen[2] and seen[2]["args_omitted"] == "oversize"

    log_audit_event(None, {"node": "tool", "phase": "attempt"})
    assert len(seen) == 3, "no ledger, no write, no sink call"

    unregister_trace_sink(boom)
    unregister_trace_sink(seen.append)
    unregister_trace_sink(seen.append)  # unknown sink: no error
    assert activity._TRACE_SINKS == []
    log_audit_event(ledger, {"node": "model", "phase": "call", "role": "developer"})
    assert len(seen) == 3 and len(_trace_lines(ledger)) == 4

    # Byte-identical to the plain writer: `append_trace(ledger, _fit_to_budget(event))`.
    today, before = _ledger(tmp_path, "today"), _ledger(tmp_path, "before")
    for event in _events():
        log_audit_event(today, dict(event))
        append_trace(before, _fit_to_budget(dict(event)))
    assert (Path(today["run_dir"]) / "trace.jsonl").read_bytes() == (
        Path(before["run_dir"]) / "trace.jsonl"
    ).read_bytes()


def test_launch_attributes() -> None:
    assert ATTRIBUTE_KEYS == (
        "aa.invocation_id",
        "aa.run_id",
        "aa.role",
        "aa.kind",
        "aa.story",
        "aa.job",
        "aa.attempt",
        "aa.arm",
        "aa.task",
    )
    full = launch_attributes(
        invocation_id=INVOCATION_ID,
        run_id="25102026T1700_r1",
        role="developer[S-3]",
        kind="developer",
        story="S-3",
        job=2,
        attempt=1,
        arm="X",
        task="contacts-limit-v2",
    )
    assert tuple(full) == ATTRIBUTE_KEYS
    assert all(isinstance(value, str) for value in full.values())
    assert full["aa.job"] == "2" and full["aa.attempt"] == "1"
    assert full["aa.role"] == "developer[S-3]" and full["aa.invocation_id"] == INVOCATION_ID

    minimal = launch_attributes(
        invocation_id=INVOCATION_ID, run_id="25102026T1700_r1", role="business", kind="business"
    )
    assert tuple(minimal) == ("aa.invocation_id", "aa.run_id", "aa.role", "aa.kind"), "None dropped"

    for secret in (EXAMPLE_ACCESS_KEY_ID, EXAMPLE_SESSION_KEY_ID, EXAMPLE_SECRET_KEY, EXAMPLE_JWT):
        with pytest.raises(ValueError, match="aa.task") as refused:
            launch_attributes(
                invocation_id=INVOCATION_ID,
                run_id="r",
                role="business",
                kind="business",
                task=secret,
            )
        assert secret not in str(refused.value), "the refusal never prints the value"

    # The key rule of `activity._redact`, applied to the names.
    with pytest.raises(ValueError, match="aa.api_key"):
        credential_free({"aa.api_key": "x"})
    # Ids this pipeline really carries are not refused: a 40-char git sha is hex, not a secret.
    assert credential_free({"aa.task": "4-repos-complex-task", "aa.sha": "a" * 40}) == {
        "aa.task": "4-repos-complex-task",
        "aa.sha": "a" * 40,
    }


def test_bridge_emits_redacted_log_records_only_when_enabled(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    assert OBSERVABILITY_ENABLED_ENV in OTEL_ENV, "the deploy sets the gate on every runtime"
    assert observability_enabled(OTEL_ENV) is True
    for env in ({}, {OBSERVABILITY_ENABLED_ENV: ""}, {OBSERVABILITY_ENABLED_ENV: "false"}):
        assert install_bridge(env) is None
        assert observability_enabled(env) is False
    assert activity._TRACE_SINKS == [], "a refused install registers nothing"

    bridge = install_bridge(dict(OTEL_ENV), attributes={"aa.invocation_id": INVOCATION_ID})
    assert isinstance(bridge, TraceLogBridge)
    assert bridge.logger.name == "aa.trace"
    assert activity._TRACE_SINKS == [bridge]

    ledger = _ledger(tmp_path, "bridged")
    with caplog.at_level(logging.INFO, logger="aa.trace"):
        for event in _events()[:2]:
            log_audit_event(ledger, event)

    records = [record for record in caplog.records if record.name == "aa.trace"]
    assert len(records) == 2, "one record per event"
    first = records[0].__dict__
    assert first["aa.node"] == "tool" and first["aa.phase"] == "attempt"
    assert first["aa.role"] == "developer" and first["aa.seq"] == 1
    assert first["aa.invocation_id"] == INVOCATION_ID, "the launch attributes ride on every record"
    # A nested field is shipped as JSON text: the OTel attribute validator drops a dict outright.
    assert isinstance(first["aa.args"], str)
    assert json.loads(first["aa.args"])["authorization_token"] == REDACTED
    assert "ghp_secret" not in first["aa.args"] and "ghp_secret" not in records[0].getMessage()
    assert records[1].__dict__["aa.node"] == "model" and "aa.args" not in records[1].__dict__
    assert bridge.emitted == 2

    written = _trace_lines(ledger)
    assert (
        written[0]["args"]["authorization_token"] == "ghp_secret"
    ), "the record of truth is unchanged"

    unregister_trace_sink(bridge)
    with caplog.at_level(logging.INFO, logger="aa.trace"):
        log_audit_event(ledger, _events()[1])
    assert len([record for record in caplog.records if record.name == "aa.trace"]) == 2


def test_span_and_baggage_when_otel_is_present_and_noop_otherwise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("opentelemetry.sdk.trace")
    from opentelemetry import baggage, trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    # The global provider can be set once per process; routing `get_tracer` to this one keeps the
    # test independent of whatever another test (or Strands) installed.
    monkeypatch.setattr(
        trace, "get_tracer", lambda name, *args, **kwargs: provider.get_tracer(name)
    )

    attributes = launch_attributes(
        invocation_id=INVOCATION_ID, run_id="r1", role="developer", kind="developer", story="S-1"
    )
    assert baggage.get_baggage(SESSION_ID_BAGGAGE) is None
    with with_launch_span("aa.launch", attributes, session_id=INVOCATION_ID) as span:
        assert span is not None and span.is_recording()
        assert trace.get_current_span() is span
        assert baggage.get_baggage(SESSION_ID_BAGGAGE) == INVOCATION_ID
    assert baggage.get_baggage(SESSION_ID_BAGGAGE) is None, "the baggage context is detached"

    finished = exporter.get_finished_spans()
    assert len(finished) == 1 and finished[0].name == "aa.launch"
    recorded = dict(finished[0].attributes or {})
    assert {key: recorded[key] for key in attributes} == attributes
    assert recorded[SESSION_ID_BAGGAGE] == INVOCATION_ID

    tainted = {**attributes, "aa.story": EXAMPLE_SECRET_KEY}
    with (
        pytest.raises(ValueError, match="aa.story"),
        with_launch_span("aa.launch", tainted, session_id=INVOCATION_ID),
    ):
        pytest.fail("a credential-shaped attribute opens no span")

    # `opentelemetry` hidden: the import inside the context manager fails and it is a no-op.
    for module in ("opentelemetry", "opentelemetry.trace", "opentelemetry.baggage"):
        monkeypatch.setitem(sys.modules, module, None)
    monkeypatch.setitem(sys.modules, "opentelemetry.context", None)
    with with_launch_span("aa.launch", attributes, session_id=INVOCATION_ID) as span:
        assert span is None
    assert len(exporter.get_finished_spans()) == 1, "no second span"


def test_log_group_dashboard_and_query() -> None:
    assert LOG_GROUP_ROOT == "/aws/bedrock-agentcore/runtimes"
    assert log_group_for("aa_developer-AbC123xyz") == (
        "/aws/bedrock-agentcore/runtimes/aa_developer-AbC123xyz"
    )
    with pytest.raises(ValueError):
        log_group_for("  ")

    url = dashboard_url("eu-west-1")
    assert url == (
        "https://eu-west-1.console.aws.amazon.com/cloudwatch/home"
        "?region=eu-west-1#gen-ai-observability/agent-core"
    )
    with pytest.raises(ValueError):
        dashboard_url("")

    query = insights_query(INVOCATION_ID)
    assert query.startswith("fields @timestamp")
    assert f'filter `aa.invocation_id` = "{INVOCATION_ID}"' in query
    assert "| sort @timestamp asc" in query
    assert insights_query('a"b').count('"a\\"b"') == 1, "the id is quoted, never spliced"
