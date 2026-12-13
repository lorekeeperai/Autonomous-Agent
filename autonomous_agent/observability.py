"""OpenTelemetry for every agent, on both backends. The generic emitter, with a **detail** — `off`,
`summary`, `detailed`, default `detailed` — that every agent process installs at.

**Who installs, and once.** One owner per process calls `install_sinks`: `agent_main.run_agent` for a
role, researcher, child, preflight or integration launch (a docker container or an AgentCore session
alike), `extensions.agentcore.arm_server._start` for an agent-arm session, the orchestrator server and
the harness for themselves. The installer is idempotent: a second call with the same detail returns the
installation and re-points its launch attributes (one server process launches many agents in turn); a
call with another detail replaces it. `trace.jsonl` stays the record of truth: the bridge is a trace sink
(`activity.register_trace_sink`), it reads a copy *after* the write and can neither change nor lose a line.

**What each detail emits.** `off`: nothing — no sink, no span, whatever the environment says. `summary`:
one span per launch (`with_launch_span`), one `logging` record per trace event
whose message is `node/phase` and whose `extra` is the `_redact`ed event under `aa.<field>` keys plus the
launch attributes. `detailed`: the message also names the role, the tool, `ok=` and the elapsed time, so
the plain log stream reads without the attributes, and the per-call spans (`EventSpanSink`) are
emitted.

**When anything is emitted at all.** `observability_enabled(env)`: `AGENT_OBSERVABILITY_ENABLED` is a
true word (the deploy sets it on every AgentCore runtime; the ADOT distro reads the same variable to
decide whether it exports), **or** an OTLP endpoint variable is set — an operator who names an exporter
wants it used. Without either, `install_sinks` returns `None`: a bridge with no exporter behind it would
only cost log records nobody receives.

**No credential in any attribute.** Two rules, both from `activity._redact`'s side of the house: a name
matching `_REDACT_KEY` is refused, and a value shaped like a credential — an AWS access key id, a
40-character base64 secret with mixed case, a JWT — is refused by name without printing the value.

`opentelemetry` is imported lazily and only inside the span helpers: the module is importable in the
`.venv` through Strands, but a process without it (or a test that hides it) gets a no-op context manager
rather than an import error at module load. `logging` needs nothing: without a handler on `aa.trace`
the records go where the root logger sends them, which by default is nowhere. `autonomous_agent/`
imports nothing from `extensions/`: the AgentCore-specific strings live in
`extensions.agentcore.observability`, which imports *this* module and re-exports it.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
import warnings
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from autonomous_agent import project_config
from autonomous_agent.activity import (
    _REDACT_KEY,
    _redact,
    register_trace_sink,
    truncate,
    unregister_trace_sink,
)
from autonomous_agent.config import (
    DEFAULT_OBSERVABILITY_DETAIL,
    OBSERVABILITY_DETAIL_ENV,
    OBSERVABILITY_DETAILS,
    parse_observability_detail,
)

# ---------------------------------------------------------------------------------------------------
# The detail
# ---------------------------------------------------------------------------------------------------

#: The words, their default and the environment variable are `config`'s (the home of every setting
#: word; `activity` imports `config`, this module imports `activity`, so the import points this way).
DETAIL_OFF, DETAIL_SUMMARY, DETAIL_DETAILED = OBSERVABILITY_DETAILS
#: The attribute a settings-like object carries.
SETTINGS_DETAIL_FIELD = "observability_detail"
#: `config.parse_observability_detail` under the name this module's callers use.
parse_detail = parse_observability_detail


def resolve_detail(source: Any) -> str:
    """The run's detail: a settings-like object's `observability_detail` when `source` has one, else
    `AA_OBSERVABILITY_DETAIL` in the mapping `source`, else the default. Strict either way."""
    if not isinstance(source, Mapping) and hasattr(source, SETTINGS_DETAIL_FIELD):
        word = parse_detail(getattr(source, SETTINGS_DETAIL_FIELD), SETTINGS_DETAIL_FIELD)
        return DEFAULT_OBSERVABILITY_DETAIL if word is None else word
    env: Mapping[str, str] = source if isinstance(source, Mapping) else {}
    word = parse_detail(env.get(OBSERVABILITY_DETAIL_ENV), OBSERVABILITY_DETAIL_ENV)
    return DEFAULT_OBSERVABILITY_DETAIL if word is None else word


def _checked_detail(detail: str) -> str:
    word = parse_detail(detail, "detail")
    if word is None:
        raise ValueError(
            f"detail must be one of {', '.join(OBSERVABILITY_DETAILS)}, got {detail!r}"
        )
    return word


# ---------------------------------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------------------------------

#: One of the AgentCore deploy's `OTEL_ENV` keys (pinned there): the deploy sets it `true` on every
#: runtime, and the ADOT distro reads the same variable to decide whether it exports at all.
OBSERVABILITY_ENABLED_ENV = "AGENT_OBSERVABILITY_ENABLED"
_TRUE_WORDS = frozenset({"1", "true", "yes", "on"})
#: The OTLP endpoint variables the SDK's exporters read; any of them set means an exporter is wanted.
OTLP_ENDPOINT_KEYS: tuple[str, ...] = (
    "OTEL_EXPORTER_OTLP_ENDPOINT",
    "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
    "OTEL_EXPORTER_OTLP_LOGS_ENDPOINT",
)


def observability_enabled(env: Mapping[str, str]) -> bool:
    """`True` when `AGENT_OBSERVABILITY_ENABLED` is a true word in `env` or an OTLP endpoint variable
    names an endpoint. Anything else - unset, empty, `false`, a typo - is `False`."""
    if env.get(OBSERVABILITY_ENABLED_ENV, "").strip().lower() in _TRUE_WORDS:
        return True
    return any(env.get(key, "").strip() for key in OTLP_ENDPOINT_KEYS)


# ---------------------------------------------------------------------------------------------------
# Attributes
# ---------------------------------------------------------------------------------------------------

#: Attribute namespace and the nine per-launch keys, in the order `launch_attributes` emits them.
ATTRIBUTE_PREFIX = "aa."
ATTRIBUTE_KEYS: tuple[str, ...] = (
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
#: The baggage key the GenAI dashboard groups spans by; also set as a span attribute so a span
#: exported without the baggage processor still carries it.
SESSION_ID_BAGGAGE = "session.id"
TRACER_NAME = "aa.agentcore"
DEFAULT_LOGGER_NAME = "aa.trace"
#: The launch span's name, the same on every backend.
LAUNCH_SPAN_NAME = "aa.launch"

#: Value shapes refused as credentials. The 40-character rule demands mixed case so a git sha (hex,
#: one case) and a uuid hex pass; an AWS secret key has upper, lower and digits in practice.
_TOKEN_SHAPES: tuple[re.Pattern[str], ...] = (
    re.compile(r"\A(?:AKIA|ASIA)[0-9A-Z]{16}\Z"),
    re.compile(r"\A(?=.*[a-z])(?=.*[A-Z])[A-Za-z0-9/+]{40}\Z"),
    re.compile(r"\AeyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\Z"),
)


def looks_like_credential(value: str) -> bool:
    """`True` when `value` has the shape of an AWS access key id, a 40-char base64 secret or a JWT."""
    return any(shape.search(value) for shape in _TOKEN_SHAPES)


def credential_free(attributes: Mapping[str, object]) -> dict[str, str]:
    """`attributes` with every value as `str`, or `ValueError` naming the first key that is a
    credential by name (`activity._REDACT_KEY`) or by value shape. The value is never in the message.
    """
    out: dict[str, str] = {}
    for name, value in attributes.items():
        if _REDACT_KEY.search(name):
            raise ValueError(f"attribute {name!r} names a credential; it is not recorded")
        text = str(value)
        if looks_like_credential(text):
            raise ValueError(
                f"attribute {name!r} carries a credential-shaped value ({len(text)} chars); "
                "it is not recorded"
            )
        out[name] = text
    return out


def launch_attributes(
    *,
    invocation_id: str,
    run_id: str,
    role: str,
    kind: str,
    story: str | None = None,
    job: int | str | None = None,
    attempt: int | str | None = None,
    arm: str | None = None,
    task: str | None = None,
) -> dict[str, str]:
    """The span attributes of one launch: the nine `ATTRIBUTE_KEYS`, `None`s dropped, values `str`,
    refused through `credential_free`. The orchestrator and the harness pass `arm`/`task`, a role
    launch passes `story`/`job`/`attempt`; the first four are always present.
    """
    given: dict[str, object | None] = {
        "aa.invocation_id": invocation_id,
        "aa.run_id": run_id,
        "aa.role": role,
        "aa.kind": kind,
        "aa.story": story,
        "aa.job": job,
        "aa.attempt": attempt,
        "aa.arm": arm,
        "aa.task": task,
    }
    return credential_free({key: value for key, value in given.items() if value is not None})


# ---------------------------------------------------------------------------------------------------
# Spans
# ---------------------------------------------------------------------------------------------------


def _otel() -> tuple[Any, Any, Any] | None:
    """`(baggage, context, trace)` from `opentelemetry`, or `None` when it is not importable."""
    try:
        from opentelemetry import baggage, context, trace
    except ImportError:
        return None
    return baggage, context, trace


def current_span_is_recording() -> bool:
    """`True` when a valid, recording span is current in this context; `False` without `opentelemetry`."""
    otel = _otel()
    if otel is None:
        return False
    span = otel[2].get_current_span()
    try:
        return bool(span.get_span_context().is_valid and span.is_recording())
    except Exception:  # noqa: BLE001 - a foreign span object; treat as nothing current
        return False


@contextmanager
def with_launch_span(
    name: str,
    attributes: Mapping[str, object],
    *,
    session_id: str,
    reuse_current: bool = False,
) -> Iterator[Any]:
    """Open a span `name` carrying `attributes` (and `session.id`) with the baggage
    `session.id = session_id` attached for its duration; yield the span, or `None` when
    `opentelemetry` is not importable (then the body runs exactly as it would have). The attributes
    and the session id go through `credential_free` first, so a credential-shaped value raises before
    anything is recorded - with or without OTel.

    `reuse_current=True`: when a valid recording span is already current - the AgentCore
    agent server's launch span around `run_agent` - the body runs under *that* span, which is yielded,
    and no second launch span is opened; the baggage is still attached for the duration.
    """
    safe = credential_free(attributes)
    credential_free({SESSION_ID_BAGGAGE: session_id})
    otel = _otel()
    if otel is None:
        yield None
        return
    baggage, context, trace = otel
    token = context.attach(baggage.set_baggage(SESSION_ID_BAGGAGE, session_id))
    try:
        if reuse_current and current_span_is_recording():
            yield trace.get_current_span()
            return
        tracer = trace.get_tracer(TRACER_NAME)
        with tracer.start_as_current_span(
            name, attributes={**safe, SESSION_ID_BAGGAGE: session_id}
        ) as span:
            yield span
    finally:
        context.detach(token)


# ---------------------------------------------------------------------------------------------------
# Per-call spans (detailed only)
# ---------------------------------------------------------------------------------------------------

TOOL_SPAN_NAME = "aa.tool"
MODEL_SPAN_NAME = "aa.model"
#: `key=value` / `key: value` pairs whose key names a credential (`activity._REDACT_KEY`'s words): the
#: value is replaced in free text such as a tool's error line before it becomes a span attribute.
_SCRUB_PAIR = re.compile(
    r"((?:token|secret|password|credential|authorization|api_key)\w*\s*[=:]\s*)(\S+)", re.IGNORECASE
)
SCRUBBED = "«redacted»"


def scrub_text(text: str) -> str:
    """`text` with the value of every `<credential-word>=value` pair replaced by `«redacted»`, bounded
    like every other audit string (`activity.truncate`, once - a second bound would cut the first
    one's own marker)."""
    return truncate(_SCRUB_PAIR.sub(lambda m: m.group(1) + SCRUBBED, text))


class EventSpanSink:
    """One span per tool call and per model call, from the trace events (`detailed` only).

    A `tool`/`attempt` opens `aa.tool` keyed by `(role, seq)`; the matching `tool`/`result` sets
    `aa.ok`, `aa.elapsed_s`, `aa.error` (scrubbed, bounded) and ends it; an attempt still open when the
    same role's next attempt arrives, or when the sink is closed, is ended with its status unset. A
    `model`/`call` emits one `aa.model` span whose start is `now - elapsed_s` (a zero-length span when
    the event carries no elapsed time). Spans are opened and ended by hand - never made current - so a
    sink callback cannot leak a context; every span carries the launch `attributes`. Never raises:
    a malformed event is dropped, and without `opentelemetry` every call is a no-op.
    """

    #: The event fields copied onto a span, `aa.`-prefixed, when present.
    _TOOL_FIELDS = ("role", "seq", "tool")
    _RESULT_FIELDS = ("ok", "elapsed_s")
    _MODEL_FIELDS = ("role", "stop_reason", "elapsed_s")

    def __init__(
        self, *, attributes: Mapping[str, object] | None = None, tracer_name: str = TRACER_NAME
    ) -> None:
        self.attributes = credential_free(attributes or {})
        self.tracer_name = tracer_name
        self._open: dict[tuple[Any, Any], Any] = {}

    @property
    def open_count(self) -> int:
        return len(self._open)

    def _tracer(self) -> Any | None:
        otel = _otel()
        return None if otel is None else otel[2].get_tracer(self.tracer_name)

    def _span_attributes(self, event: Mapping[str, Any], fields: tuple[str, ...]) -> dict[str, Any]:
        attributes: dict[str, Any] = dict(self.attributes)
        for key in fields:
            value = event.get(key)
            if value is None:
                continue
            attributes[ATTRIBUTE_PREFIX + key] = (
                value if _scalar(value) else json.dumps(value, separators=(",", ":"))
            )
        return attributes

    def __call__(self, event: Mapping[str, Any]) -> None:
        try:
            node, phase = event.get("node"), event.get("phase")
            if node == "tool" and phase == "attempt":
                self._open_tool(event)
            elif node == "tool" and phase == "result":
                self._end_tool(event)
            elif node == "model" and phase == "call":
                self._model(event)
        except Exception:  # noqa: BLE001 - an observer; its failure is its own, never the run's
            return

    def _open_tool(self, event: Mapping[str, Any]) -> None:
        tracer = self._tracer()
        if tracer is None:
            return
        role = event.get("role")
        for key in [key for key in self._open if key[0] == role]:
            self._open.pop(key).end()
        span = tracer.start_span(
            TOOL_SPAN_NAME, attributes=self._span_attributes(event, self._TOOL_FIELDS)
        )
        self._open[(role, event.get("seq"))] = span

    def _end_tool(self, event: Mapping[str, Any]) -> None:
        span = self._open.pop((event.get("role"), event.get("seq")), None)
        if span is None:
            return
        attributes = self._span_attributes(event, self._RESULT_FIELDS)
        error = event.get("error")
        if error is not None:
            attributes[ATTRIBUTE_PREFIX + "error"] = scrub_text(str(error))
        span.set_attributes(attributes)
        span.end()

    def _model(self, event: Mapping[str, Any]) -> None:
        tracer = self._tracer()
        if tracer is None:
            return
        elapsed = event.get("elapsed_s")
        now = time.time_ns()
        start = (
            now - int(elapsed * 1e9) if isinstance(elapsed, int | float) and elapsed > 0 else now
        )
        span = tracer.start_span(
            MODEL_SPAN_NAME,
            attributes=self._span_attributes(event, self._MODEL_FIELDS),
            start_time=start,
        )
        span.end()

    def close(self) -> None:
        """End every span still open, status unset."""
        for span in list(self._open.values()):
            with_suppress_end(span)
        self._open.clear()


def with_suppress_end(span: Any) -> None:
    try:
        span.end()
    except Exception:  # noqa: BLE001 - ending twice, or a foreign span object
        return


# ---------------------------------------------------------------------------------------------------
# The bridge
# ---------------------------------------------------------------------------------------------------


def _scalar(value: object) -> bool:
    return value is None or isinstance(value, str | bool | int | float)


class TraceLogBridge:
    """A trace sink: one `logging` record per `trace.jsonl` event, `extra` = the `_redact`ed event
    under `aa.<field>` keys plus the launch `attributes`, so an OTel logging instrumentation (the ADOT
    distro's, or the handler `configure_exporters` installs) ships it as a log record with those
    attributes.

    A nested field (`args`) is shipped as compact JSON text: the OTel attribute validator admits
    primitives and homogeneous sequences only and drops a dict with a warning, which would lose the
    one field the audit most wants. The event's own fields win over the launch attributes on a
    shared key - the event is the record of truth. The logger's level is set to `INFO` when it was
    unset, because the root logger's default `WARNING` would otherwise drop every record before any
    handler saw it; an operator's explicit level is respected.

    `detail` chooses the message (`format_message`): `summary` keeps `node/phase`; `detailed` names the
    role, the tool, `ok=` and the elapsed time, so the plain stream reads without the attributes.
    """

    def __init__(
        self,
        logger_name: str = DEFAULT_LOGGER_NAME,
        *,
        attributes: Mapping[str, object] | None = None,
        detail: str = DETAIL_SUMMARY,
        spans: EventSpanSink | None = None,
    ) -> None:
        self.logger = logging.getLogger(logger_name)
        if self.logger.level == logging.NOTSET:
            self.logger.setLevel(logging.INFO)
        self.detail = _checked_detail(detail)
        self.attributes = credential_free(attributes or {})
        #: The per-call span sink, called with every event after the record: it rides inside the
        #: bridge so the registry holds one sink per process.
        self.spans = spans
        self.emitted = 0

    def format_message(self, event: Mapping[str, Any]) -> str:
        """The record's message for `event` at this bridge's detail. Never raises: a missing field is
        a dash."""
        node = event.get("node", "-")
        phase = event.get("phase", "-")
        if self.detail != DETAIL_DETAILED:
            return f"{node}/{phase}"
        parts = [str(event.get("role", "-")), f"{node}/{phase}"]
        if event.get("tool") is not None:
            parts.append(str(event["tool"]))
        if "ok" in event:
            parts.append(f"ok={event['ok']}")
        if event.get("stop_reason") is not None:
            parts.append(f"stop={event['stop_reason']}")
        elapsed = event.get("elapsed_s")
        if isinstance(elapsed, int | float) and not isinstance(elapsed, bool):
            parts.append(f"{elapsed:.1f}s")
        return " ".join(parts)

    def __call__(self, event: Mapping[str, Any]) -> None:
        redacted = _redact(dict(event))
        extra: dict[str, Any] = dict(self.attributes)
        for key, value in redacted.items():
            extra[ATTRIBUTE_PREFIX + key] = (
                value if _scalar(value) else json.dumps(value, separators=(",", ":"))
            )
        self.logger.info(self.format_message(redacted), extra=extra)
        self.emitted += 1
        if self.spans is not None:
            self.spans(redacted)


# ---------------------------------------------------------------------------------------------------
# The installer - one per process
# ---------------------------------------------------------------------------------------------------


@dataclass
class InstalledSinks:
    """What `install_sinks` put in place: the bridge (the one registered sink), the detail and the
    launch attributes it carries."""

    bridge: TraceLogBridge
    detail: str
    attributes: dict[str, str] = field(default_factory=dict)
    #: The per-call span sink, `detailed` only (it is also `bridge.spans`).
    spans: EventSpanSink | None = None


_INSTALLED: InstalledSinks | None = None


def installed_sinks() -> InstalledSinks | None:
    """The process's installation, or `None`."""
    return _INSTALLED


def install_sinks(
    env: Mapping[str, str], *, detail: str, attributes: Mapping[str, object] | None = None
) -> InstalledSinks | None:
    """Install the process's sinks at `detail` carrying `attributes`, or return `None` and install
    nothing when `detail` is `off` or `observability_enabled(env)` is false.

    Idempotent per process: the same detail returns the existing installation with its attributes
    re-pointed (one server launches many agents in turn, each with its own attributes); another detail
    replaces the installation. A registry emptied behind the installer's back is repaired by
    registering the bridge again. `attributes` go through `credential_free` first, so a credential
    raises before anything is installed.
    """
    global _INSTALLED
    word = _checked_detail(detail)
    safe = credential_free(attributes or {})
    if word == DETAIL_OFF or not observability_enabled(env):
        return None
    current = _INSTALLED
    if current is not None and current.detail == word:
        current.attributes = safe
        current.bridge.attributes = dict(safe)
        if current.spans is not None:
            current.spans.attributes = dict(safe)
        register_trace_sink(current.bridge)
        return current
    if current is not None:
        uninstall_sinks()
    spans = EventSpanSink(attributes=safe) if word == DETAIL_DETAILED else None
    bridge = TraceLogBridge(attributes=safe, detail=word, spans=spans)
    register_trace_sink(bridge)
    _INSTALLED = InstalledSinks(bridge=bridge, detail=word, attributes=dict(safe), spans=spans)
    return _INSTALLED


def uninstall_sinks() -> None:
    """Remove the process's installation, if any. Twice is fine."""
    global _INSTALLED
    current = _INSTALLED
    _INSTALLED = None
    if current is not None:
        unregister_trace_sink(current.bridge)
        if current.spans is not None:
            current.spans.close()


# ---------------------------------------------------------------------------------------------------
# Exporters for a process no distro instruments
# ---------------------------------------------------------------------------------------------------

EXPORTER_ADOT = "adot"
EXPORTER_OTLP = "otlp"
EXPORTER_NONE = "none"
EXPORTERS: tuple[str, ...] = tuple(project_config.default("observability.exporters"))
#: `service.name` when neither `OTEL_SERVICE_NAME` nor the caller names one.
DEFAULT_SERVICE_NAME: str = project_config.default("observability.service_name")
SERVICE_NAME_ENV = "OTEL_SERVICE_NAME"
#: The API's placeholder provider: the one `trace.get_tracer_provider()` returns while nothing has set
#: a real one. Compared by class name so a test can install a fake (and so this module never imports
#: an SDK class at module import).
_PROXY_PROVIDER = "ProxyTracerProvider"
#: The answer `configure_exporters` gave this process, once it installed something (`otlp`); `None`
#: until then. A `none`/`adot` answer is recomputed every call - both are cheap and may change when the
#: environment does (a test, a later `opentelemetry-instrument`).
_EXPORTER: str | None = None


def _endpoint_named(env: Mapping[str, str]) -> bool:
    return any(str(env.get(key) or "").strip() for key in OTLP_ENDPOINT_KEYS)


def configure_exporters(env: Mapping[str, str], *, service_name: str | None = None) -> str:
    """Install OTLP exporters for a process that nothing else instruments, and say what exports.

    `adot` - a `TracerProvider` is already set (ADOT under `opentelemetry-instrument`, or Strands'
    own setup): left alone, the records and spans flow through it. `otlp` - the environment names an
    OTLP endpoint and the global provider is still the API's proxy: an SDK `TracerProvider` with a
    `BatchSpanProcessor(OTLPSpanExporter())` and a `LoggerProvider` with a
    `BatchLogRecordProcessor(OTLPLogExporter())` are set, and a `LoggingHandler` is put on the
    `aa.trace` logger so the bridge's records export too; the resource's `service.name` is
    `OTEL_SERVICE_NAME`, else `service_name`, else `autonomous-agent`. `none` - observability is off,
    or no endpoint is named, or `opentelemetry` (the SDK, the exporter) is not importable: nothing is
    installed and the records go nowhere, at no cost. Idempotent per process: once `otlp` is
    installed, every later call answers `otlp` without a second provider or handler. The exporter's
    endpoint, protocol and headers are the SDK's own reading of the environment - nothing here reads
    a header. Never raises.
    """
    global _EXPORTER
    if _EXPORTER is not None:
        return _EXPORTER
    if not observability_enabled(env):
        return EXPORTER_NONE
    otel = _otel()
    if otel is None:
        return EXPORTER_NONE
    trace = otel[2]
    try:
        if type(trace.get_tracer_provider()).__name__ != _PROXY_PROVIDER:
            return EXPORTER_ADOT
    except Exception:  # noqa: BLE001 - a foreign provider object; nothing to install over it
        return EXPORTER_ADOT
    if not _endpoint_named(env):
        return EXPORTER_NONE
    try:
        from opentelemetry import _logs
        from opentelemetry.exporter.otlp.proto.http._log_exporter import OTLPLogExporter
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk._logs import LoggerProvider, LoggingHandler
        from opentelemetry.sdk._logs.export import BatchLogRecordProcessor
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:
        return EXPORTER_NONE
    try:
        name = str(env.get(SERVICE_NAME_ENV) or "").strip() or service_name or DEFAULT_SERVICE_NAME
        resource = Resource.create({"service.name": name})
        tracer_provider = TracerProvider(resource=resource)
        tracer_provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
        trace.set_tracer_provider(tracer_provider)
        logger_provider = LoggerProvider(resource=resource)
        logger_provider.add_log_record_processor(BatchLogRecordProcessor(OTLPLogExporter()))
        _logs.set_logger_provider(logger_provider)
        with warnings.catch_warnings():
            # opentelemetry-sdk 1.44 deprecates its `LoggingHandler` in favour of one from
            # `opentelemetry-instrumentation-logging`, which at 0.65b0 ships no handler yet (only the
            # `LoggingInstrumentor` that stamps trace ids on records). The SDK's is the one that exports.
            warnings.simplefilter("ignore", DeprecationWarning)
            handler = LoggingHandler(level=logging.NOTSET, logger_provider=logger_provider)
        logging.getLogger(DEFAULT_LOGGER_NAME).addHandler(handler)
    except Exception:  # noqa: BLE001 - an observer's setup; its failure is its own, never the run's
        return EXPORTER_NONE
    _EXPORTER = EXPORTER_OTLP
    return _EXPORTER


# ---------------------------------------------------------------------------------------------------
# The agent arms' stream
# ---------------------------------------------------------------------------------------------------

STREAM_TYPE_RAW = "raw"
#: The one message shape per record: `<role> stream <type>[/<subtype>][ <tool>][ error][ turns=N cost=X]`.
_STREAM_MESSAGE = "{role} stream {kind}"


def _stream_fields(event: Mapping[str, Any]) -> dict[str, Any]:
    """The `aa.*` fields of one parsed `stream-json` line - names and verdicts, never bodies."""
    kind = str(event.get("type") or STREAM_TYPE_RAW)
    subtype = event.get("subtype")
    fields: dict[str, Any] = {
        ATTRIBUTE_PREFIX + "stream_type": f"{kind}/{subtype}" if subtype else kind
    }
    message = event.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    texts: list[str] = []
    is_error: bool | None = None
    tool: str | None = None
    for block in content if isinstance(content, list) else []:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "tool_use" and tool is None and block.get("name"):
            tool = str(block["name"])
        elif block.get("type") == "tool_result" and isinstance(block.get("is_error"), bool):
            is_error = bool(is_error) or block["is_error"]
        elif block.get("type") == "text" and isinstance(block.get("text"), str):
            texts.append(block["text"])
    if tool is None and isinstance(event.get("tool_name"), str):
        tool = event["tool_name"]  # `tool_progress` lines
    if isinstance(event.get("is_error"), bool):
        is_error = event["is_error"]  # the `result` line
    if isinstance(event.get("result"), str):
        texts.append(event["result"])
    # An `error_during_execution` result carries its cause in `errors`, not `result`.
    if isinstance(event.get("errors"), list):
        texts.extend(str(item) for item in event["errors"] if isinstance(item, str))
    if tool:
        fields[ATTRIBUTE_PREFIX + "tool"] = tool
    if is_error is not None:
        fields[ATTRIBUTE_PREFIX + "is_error"] = is_error
    for key in ("num_turns", "total_cost_usd"):
        value = event.get(key)
        if isinstance(value, int | float) and not isinstance(value, bool):
            fields[ATTRIBUTE_PREFIX + key] = value
    if texts:
        fields[ATTRIBUTE_PREFIX + "text"] = scrub_text(" ".join(texts))
    return fields


def _stream_message(role: str, fields: Mapping[str, Any]) -> str:
    parts = [_STREAM_MESSAGE.format(role=role, kind=fields[ATTRIBUTE_PREFIX + "stream_type"])]
    if fields.get(ATTRIBUTE_PREFIX + "tool"):
        parts.append(str(fields[ATTRIBUTE_PREFIX + "tool"]))
    if fields.get(ATTRIBUTE_PREFIX + "is_error") is True:
        parts.append("error")
    if ATTRIBUTE_PREFIX + "num_turns" in fields:
        parts.append(f"turns={fields[ATTRIBUTE_PREFIX + 'num_turns']}")
    if ATTRIBUTE_PREFIX + "total_cost_usd" in fields:
        parts.append(f"cost={fields[ATTRIBUTE_PREFIX + 'total_cost_usd']}")
    return " ".join(parts)


def emit_stream_line(
    line: str, attributes: Mapping[str, object], logger: logging.Logger | None = None
) -> dict[str, Any]:
    """One logging record for one line of an agent arm's `stream-json` transcript.

    The record carries the launch `attributes` (credential-free) plus `aa.stream_type`
    (`type`/`subtype`), `aa.tool` (the first `tool_use` block's name, or a `tool_progress` line's),
    `aa.is_error` (a `tool_result` block's, or the `result` line's), `aa.num_turns` and
    `aa.total_cost_usd` on the result line, and `aa.text` - the text blocks, credential pairs scrubbed,
    bounded by `activity.truncate`. A line that is not a JSON object is one record
    `aa.stream_type=raw` with the bounded line as its text. The message reads
    `<role> stream <type>[/<subtype>][ <tool>][ error][ turns=N cost=X]` so the plain stream is useful
    without the attributes. Returns the fields written. Never raises: a record the logger refuses
    (a credential-shaped attribute name, a closed handler) is dropped and the fields still return.
    """
    fields: dict[str, Any]
    try:
        event = json.loads(line)
    except TypeError, ValueError:
        event = None
    if isinstance(event, dict):
        fields = _stream_fields(event)
    else:
        fields = {
            ATTRIBUTE_PREFIX + "stream_type": STREAM_TYPE_RAW,
            ATTRIBUTE_PREFIX + "text": truncate(line),
        }
    safe = credential_free({k: v for k, v in attributes.items() if not _REDACT_KEY.search(str(k))})
    merged: dict[str, Any] = {**safe, **fields}
    role = safe.get(ATTRIBUTE_PREFIX + "role") or "arm"
    log = logger if logger is not None else logging.getLogger(DEFAULT_LOGGER_NAME)
    try:
        if log.level == logging.NOTSET:
            log.setLevel(logging.INFO)
        log.info(_stream_message(role, fields), extra=merged)
    except Exception:  # noqa: BLE001 - an observer; its failure is its own, never the arm's
        return merged
    return merged


def emit_stream_records(
    path: Path | str, attributes: Mapping[str, object], logger: logging.Logger | None = None
) -> int:
    """Replay a finished `stream-json` file through `emit_stream_line`; the number of lines
    emitted (blank lines skipped). A missing or unreadable file is 0. Never raises."""
    count = 0
    try:
        with Path(path).open(encoding="utf-8", errors="replace") as fh:
            for raw in fh:
                line = raw.rstrip("\n")
                if not line.strip():
                    continue
                emit_stream_line(line, attributes, logger=logger)
                count += 1
    except OSError:
        return count
    return count


class StreamTailer:
    """Follow a growing `stream-json` file on a thread and hand every complete line to `emit`.

    Polls every `interval_s`; a file that does not exist yet is waited for; a partial last line is
    kept until its newline arrives; `stop()` reads what is left, flushes a trailing partial line as
    the final line and joins the thread. `emit` raising costs that line's record only (`errors`
    counts them); `emitted` counts every line handed over. Never raises from the thread.
    """

    def __init__(
        self, path: Path | str, emit: Callable[[str], object], interval_s: float = 1.0
    ) -> None:
        self.path = Path(path)
        self.emit = emit
        self.interval_s = max(float(interval_s), 0.001)
        self.emitted = 0
        self.errors = 0
        self._offset = 0
        self._partial = ""
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="aa-stream-tailer", daemon=True)

    def start(self) -> None:
        if not self._thread.is_alive():
            self._thread.start()

    def is_alive(self) -> bool:
        return self._thread.is_alive()

    def stop(self) -> None:
        """Flush and finish: the remainder of the file, then the trailing partial line, if any."""
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join()
        else:
            self._drain(final=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            self._drain(final=False)
            self._stop.wait(self.interval_s)
        self._drain(final=True)

    def _drain(self, *, final: bool) -> None:
        try:
            with self.path.open(encoding="utf-8", errors="replace") as fh:
                fh.seek(self._offset)
                chunk = fh.read()
                self._offset = fh.tell()
        except OSError:
            chunk = ""
        buffer = self._partial + chunk
        lines = buffer.split("\n")
        self._partial = lines.pop()
        if final and self._partial.strip():
            lines.append(self._partial)
            self._partial = ""
        for line in lines:
            if not line.strip():
                continue
            self._hand_over(line)

    def _hand_over(self, line: str) -> None:
        self.emitted += 1
        try:
            self.emit(line)
        except Exception:  # noqa: BLE001 - the callback's failure is its own, never the arm's
            self.errors += 1


__all__ = [
    "ATTRIBUTE_KEYS",
    "ATTRIBUTE_PREFIX",
    "DEFAULT_LOGGER_NAME",
    "DEFAULT_OBSERVABILITY_DETAIL",
    "DEFAULT_SERVICE_NAME",
    "DETAIL_DETAILED",
    "DETAIL_OFF",
    "DETAIL_SUMMARY",
    "EXPORTERS",
    "EXPORTER_ADOT",
    "EXPORTER_NONE",
    "EXPORTER_OTLP",
    "LAUNCH_SPAN_NAME",
    "MODEL_SPAN_NAME",
    "OBSERVABILITY_DETAILS",
    "OBSERVABILITY_DETAIL_ENV",
    "OBSERVABILITY_ENABLED_ENV",
    "OTLP_ENDPOINT_KEYS",
    "SESSION_ID_BAGGAGE",
    "SETTINGS_DETAIL_FIELD",
    "TOOL_SPAN_NAME",
    "TRACER_NAME",
    "EventSpanSink",
    "InstalledSinks",
    "StreamTailer",
    "TraceLogBridge",
    "configure_exporters",
    "credential_free",
    "current_span_is_recording",
    "emit_stream_line",
    "emit_stream_records",
    "install_sinks",
    "installed_sinks",
    "launch_attributes",
    "looks_like_credential",
    "observability_enabled",
    "parse_detail",
    "resolve_detail",
    "scrub_text",
    "uninstall_sinks",
    "with_launch_span",
]
