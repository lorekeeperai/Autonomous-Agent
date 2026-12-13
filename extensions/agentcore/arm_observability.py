"""The agent-arm runtime's emitter.

A copy, on purpose, of the part of `autonomous_agent.observability` an arm session needs - the launch
attributes and their credential rule, the launch span, the enabled rule, the stream-json records and
the tailer that follows the CLI's stream file while it runs. The arm image (`images/arm.Dockerfile`)
carries `aa-arm:2026-09` plus `bedrock-agentcore aws-opentelemetry-distro` and `extensions/` only: no
`autonomous_agent`, none of its dependencies, Python 3.12 - and `tests/unit/test_agentcore_agent_server.py::
test_arm_side_modules_parse_under_python_312_and_import_only_the_stdlib` pins the arm side to the
standard library, the SDK, `opentelemetry` (installed by the same `pip` line as the distro) and its own
package. `tests/unit/test_agentcore_arm_observability.py` keeps this copy equal to the original on every
record shape; a change to one is a change to both.

An arm session writes no `trace.jsonl`, so there is no bridge here: its stream records are its sink.
`opentelemetry` is imported lazily, so a process without it degrades to no-ops. Nothing here reads an
`OTEL_EXPORTER_OTLP_HEADERS`; the exporters are ADOT's.
"""

from __future__ import annotations

import contextlib
import json
import logging
import re
import threading
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

# -- the words ------------------------------------------------------------------------------------------

DETAIL_OFF = "off"
DETAIL_SUMMARY = "summary"
DETAIL_DETAILED = "detailed"
DETAILS: tuple[str, ...] = (DETAIL_OFF, DETAIL_SUMMARY, DETAIL_DETAILED)
DEFAULT_DETAIL = DETAIL_DETAILED
OBSERVABILITY_ENABLED_ENV = "AGENT_OBSERVABILITY_ENABLED"
_TRUE_WORDS = frozenset({"1", "true", "yes", "on"})
OTLP_ENDPOINT_KEYS: tuple[str, ...] = (
    "OTEL_EXPORTER_OTLP_ENDPOINT",
    "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
    "OTEL_EXPORTER_OTLP_LOGS_ENDPOINT",
)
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
SESSION_ID_BAGGAGE = "session.id"
TRACER_NAME = "aa.agentcore"
DEFAULT_LOGGER_NAME = "aa.trace"
LAUNCH_SPAN_NAME = "aa.launch"
EXPORTER_ADOT = "adot"
EXPORTER_NONE = "none"
STREAM_TYPE_RAW = "raw"
#: `activity.MAX_STRING_CHARS` and `activity.truncate`'s marker, copied: the stream records' text is
#: bounded exactly as every other audit string.
MAX_STRING_CHARS = 512
_PROXY_PROVIDER = "ProxyTracerProvider"
#: `activity._REDACT_KEY`, copied.
_REDACT_KEY = re.compile(r"token|secret|password|credential|authorization|api_key", re.IGNORECASE)
_TOKEN_SHAPES: tuple[re.Pattern[str], ...] = (
    re.compile(r"\A(?:AKIA|ASIA)[0-9A-Z]{16}\Z"),
    re.compile(r"\A(?=.*[a-z])(?=.*[A-Z])[A-Za-z0-9/+]{40}\Z"),
    re.compile(r"\AeyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\Z"),
)
_SCRUB_PAIR = re.compile(
    r"((?:token|secret|password|credential|authorization|api_key)\w*\s*[=:]\s*)(\S+)", re.IGNORECASE
)
SCRUBBED = "«redacted»"


def checked_detail(value: object, source: str) -> str:
    """The detail word of `value`, or the default when it is unset (`None` or blank); any other value
    is a `ValueError` naming `source` - a launch document saying `verbose` must not run silent."""
    if value is None:
        return DEFAULT_DETAIL
    if not isinstance(value, str):
        raise ValueError(  # noqa: TRY004 - malformed launch data, not a bad argument
            f"{source} must be a string, got {value!r}"
        )
    word = value.strip().lower()
    if not word:
        return DEFAULT_DETAIL
    if word not in DETAILS:
        raise ValueError(f"{source} must be one of {', '.join(DETAILS)}; got {value!r}")
    return word


def observability_enabled(env: Mapping[str, str]) -> bool:
    """`True` when `AGENT_OBSERVABILITY_ENABLED` is a true word in `env` or an OTLP endpoint variable
    names an endpoint. Anything else - unset, empty, `false`, a typo - is `False`."""
    if env.get(OBSERVABILITY_ENABLED_ENV, "").strip().lower() in _TRUE_WORDS:
        return True
    return any(env.get(key, "").strip() for key in OTLP_ENDPOINT_KEYS)


# -- attributes -----------------------------------------------------------------------------------------


def truncate(value: str, limit: int = MAX_STRING_CHARS) -> str:
    """One string, bounded, carrying a count of what was dropped (`activity.truncate`)."""
    if len(value) <= limit:
        return value
    return value[:limit] + f"…(+{len(value) - limit} more chars)"


def scrub_text(text: str) -> str:
    """`text` with the value of every `<credential-word>=value` pair replaced by `«redacted»`, bounded."""
    return truncate(_SCRUB_PAIR.sub(lambda m: m.group(1) + SCRUBBED, text))


def looks_like_credential(value: str) -> bool:
    """`True` when `value` has the shape of an AWS access key id, a 40-char base64 secret or a JWT."""
    return any(shape.search(value) for shape in _TOKEN_SHAPES)


def credential_free(attributes: Mapping[str, object]) -> dict[str, str]:
    """`attributes` with every value as `str`, or `ValueError` naming the first key that is a
    credential by name or by value shape. The value is never in the message."""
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
    refused through `credential_free`."""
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


# -- spans ----------------------------------------------------------------------------------------------


def _otel() -> tuple[Any, Any, Any] | None:
    try:
        from opentelemetry import baggage, context, trace
    except ImportError:
        return None
    return baggage, context, trace


def current_span_is_recording() -> bool:
    otel = _otel()
    if otel is None:
        return False
    span = otel[2].get_current_span()
    try:
        return bool(span.get_span_context().is_valid) and bool(span.is_recording())
    except Exception:  # noqa: BLE001 - a foreign span object
        return False


@contextlib.contextmanager
def with_launch_span(
    name: str,
    attributes: Mapping[str, object],
    *,
    session_id: str,
    reuse_current: bool = False,
) -> Iterator[Any]:
    """Open a span `name` carrying `attributes` (and `session.id`) with the baggage
    `session.id = session_id` attached for its duration; yield the span, or `None` without
    `opentelemetry`. `reuse_current=True`: a valid recording span already current is yielded instead.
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


def configure_exporters(env: Mapping[str, str]) -> str:
    """`adot` when observability is enabled and a `TracerProvider` is already set (the arm runtime
    starts under `opentelemetry-instrument`), else `none`. The arm side installs no SDK of its own.
    """
    if not observability_enabled(env):
        return EXPORTER_NONE
    otel = _otel()
    if otel is None:
        return EXPORTER_NONE
    try:
        provider = otel[2].get_tracer_provider()
    except Exception:  # noqa: BLE001 - a foreign provider; nothing to say about it
        return EXPORTER_NONE
    return EXPORTER_NONE if type(provider).__name__ == _PROXY_PROVIDER else EXPORTER_ADOT


# -- the stream -----------------------------------------------------------------------------------------


def _scalar(value: object) -> bool:
    return value is None or isinstance(value, str | bool | int | float)


def _stream_fields(event: Mapping[str, Any]) -> dict[str, Any]:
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
        tool = event["tool_name"]
    if isinstance(event.get("is_error"), bool):
        is_error = event["is_error"]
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
    parts = [f"{role} stream {fields[ATTRIBUTE_PREFIX + 'stream_type']}"]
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
    """One logging record for one line of the arm's `stream-json` transcript; the fields written.
    The same record `autonomous_agent.observability.emit_stream_line` writes. Never raises."""
    fields: dict[str, Any]
    try:
        event = json.loads(line)
    except ValueError:  # json.loads on a str raises nothing else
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


#: The exit record's fields that become attributes: what the EFS exit file holds
#: beside the launch file, so a turn-0 death is readable from CloudWatch without the file.
EXIT_RECORD_FIELDS: tuple[str, ...] = (
    "launch_id",
    "arm",
    "trial",
    "returncode",
    "status",
    "stream_records",
)


def emit_exit_record(
    record: Mapping[str, Any],
    attributes: Mapping[str, object],
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """One logging record for an arm's exit: the exit file's `returncode`, `status`,
    `stderr_tail` (scrubbed, bounded) and ids as `aa.*` attributes, the message `arm exit <status>
    rc=<returncode>`; the fields written. Never raises."""
    fields: dict[str, Any] = {}
    for key in EXIT_RECORD_FIELDS:
        value = record.get(key)
        if _scalar(value) and value is not None:
            fields[ATTRIBUTE_PREFIX + key] = value
    tail = record.get("stderr_tail")
    if isinstance(tail, str) and tail:
        fields[ATTRIBUTE_PREFIX + "stderr_tail"] = scrub_text(tail)
    safe = credential_free({k: v for k, v in attributes.items() if not _REDACT_KEY.search(str(k))})
    merged: dict[str, Any] = {**safe, **fields}
    role = safe.get(ATTRIBUTE_PREFIX + "role") or "arm"
    message = f"{role} exit {record.get('status')} rc={record.get('returncode')}"
    log = logger if logger is not None else logging.getLogger(DEFAULT_LOGGER_NAME)
    try:
        if log.level == logging.NOTSET:
            log.setLevel(logging.INFO)
        log.info(message, extra=merged)
    except Exception:  # noqa: BLE001 - an observer; its failure is its own, never the arm's
        return merged
    return merged


def emit_stream_records(
    path: Path | str, attributes: Mapping[str, object], logger: logging.Logger | None = None
) -> int:
    """Replay a finished stream file through `emit_stream_line`; lines emitted (blank ones skipped);
    a missing file is 0. Never raises."""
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
    """Follow a growing stream file on a daemon thread and hand every complete line to `emit`; a
    partial last line waits for its newline; `stop()` flushes the remainder and joins. `emit` raising
    costs that line only (`errors`); `emitted` counts every line handed over. Never raises."""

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
    "DEFAULT_DETAIL",
    "DEFAULT_LOGGER_NAME",
    "DETAILS",
    "DETAIL_DETAILED",
    "DETAIL_OFF",
    "DETAIL_SUMMARY",
    "EXIT_RECORD_FIELDS",
    "EXPORTER_ADOT",
    "EXPORTER_NONE",
    "LAUNCH_SPAN_NAME",
    "MAX_STRING_CHARS",
    "OBSERVABILITY_ENABLED_ENV",
    "OTLP_ENDPOINT_KEYS",
    "SCRUBBED",
    "SESSION_ID_BAGGAGE",
    "STREAM_TYPE_RAW",
    "TRACER_NAME",
    "StreamTailer",
    "checked_detail",
    "configure_exporters",
    "credential_free",
    "current_span_is_recording",
    "emit_exit_record",
    "emit_stream_line",
    "emit_stream_records",
    "launch_attributes",
    "looks_like_credential",
    "observability_enabled",
    "scrub_text",
    "truncate",
    "with_launch_span",
]
