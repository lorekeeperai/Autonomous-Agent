"""Observability for the AgentCore backend: the AgentCore-specific strings — the deploy's `OTEL_ENV`,
the log group of a runtime, the GenAI dashboard URL, a Logs Insights query — and `install_bridge`, the
servers' one call.

**The emitter is generic**:
`autonomous_agent.observability` holds the detail words, `launch_attributes`, `with_launch_span`,
`TraceLogBridge`, `credential_free`, `observability_enabled` and the idempotent `install_sinks`, so the
docker backend emits the same records and spans. This module **re-exports** those names for its
callers (`agent_server`, `orchestrator_server`, `deploy`);
`install_bridge(env, attributes=)` is `install_sinks` at the detail `env` resolves
(`AA_OBSERVABILITY_DETAIL`, default `detailed`) and returns the bridge it installed, or `None`.

**What ships, and through which pipe.** Every image starts under `opentelemetry-instrument` with the
variables `constants.OTEL_ENV` names, so the ADOT distro exports spans and - through its `logging`
instrumentation - every `logging` record as an OTel log record. Nothing here adds to that pipe; the
bridge puts the pipeline's own facts into it, and `trace.jsonl` stays the record of truth.
"""

from __future__ import annotations

import json
from collections.abc import Mapping

from autonomous_agent.observability import (
    ATTRIBUTE_KEYS,
    ATTRIBUTE_PREFIX,
    DEFAULT_LOGGER_NAME,
    LAUNCH_SPAN_NAME,
    OBSERVABILITY_ENABLED_ENV,
    SESSION_ID_BAGGAGE,
    TRACER_NAME,
    InstalledSinks,
    TraceLogBridge,
    credential_free,
    current_span_is_recording,
    install_sinks,
    installed_sinks,
    launch_attributes,
    looks_like_credential,
    observability_enabled,
    resolve_detail,
    uninstall_sinks,
    with_launch_span,
)
from extensions.agentcore.constants import OTEL_ENV

#: Where AgentCore writes a runtime's logs (docs.aws.amazon.com/bedrock-agentcore): the
#: `runtime-logs` stream under `<root>/<agent-id>-<endpoint>` for the OTel records, `spans` for spans.
LOG_GROUP_ROOT = "/aws/bedrock-agentcore/runtimes"


def install_bridge(
    env: Mapping[str, str], *, attributes: Mapping[str, object] | None = None
) -> TraceLogBridge | None:
    """Install the process's sinks at the detail `env` resolves (`AA_OBSERVABILITY_DETAIL`, default
    `detailed`) carrying `attributes`, and return the bridge - or `None` when `observability_enabled(env)`
    is false or the detail is `off`, with nothing registered. Called once per server process;
    the returned bridge is what `activity.unregister_trace_sink` takes to remove it.
    """
    installed = install_sinks(env, detail=resolve_detail(env), attributes=attributes)
    return None if installed is None else installed.bridge


def log_group_for(agent_runtime_id: str) -> str:
    """The CloudWatch log group of one runtime: `/aws/bedrock-agentcore/runtimes/<id>`, where `<id>`
    is the `agentRuntimeId` (`deploy status` appends `-<endpoint>` for the stream prefix)."""
    if not agent_runtime_id.strip():
        raise ValueError("log_group_for needs the agentRuntimeId; got an empty id")
    return f"{LOG_GROUP_ROOT}/{agent_runtime_id.strip()}"


def dashboard_url(region: str) -> str:
    """The CloudWatch GenAI Observability page for AgentCore in `region`."""
    if not region.strip() or any(ch.isspace() for ch in region.strip()):
        raise ValueError(f"dashboard_url needs a region like eu-west-1; got {region!r}")
    region = region.strip()
    return (
        f"https://{region}.console.aws.amazon.com/cloudwatch/home"
        f"?region={region}#gen-ai-observability/agent-core"
    )


def insights_query(invocation_id: str) -> str:
    """A Logs Insights query over the bridge's records of one invocation, filtering on
    `aa.invocation_id`. The id is JSON-quoted, so a quote in it cannot splice the query."""
    quoted = json.dumps(invocation_id)
    return (
        "fields @timestamp, `aa.node`, `aa.phase`, `aa.role`, `aa.tool`, @message "
        f"| filter `aa.invocation_id` = {quoted} "
        "| sort @timestamp asc"
    )


__all__ = [
    "ATTRIBUTE_KEYS",
    "ATTRIBUTE_PREFIX",
    "DEFAULT_LOGGER_NAME",
    "LAUNCH_SPAN_NAME",
    "LOG_GROUP_ROOT",
    "OBSERVABILITY_ENABLED_ENV",
    "OTEL_ENV",
    "SESSION_ID_BAGGAGE",
    "TRACER_NAME",
    "InstalledSinks",
    "TraceLogBridge",
    "credential_free",
    "current_span_is_recording",
    "dashboard_url",
    "insights_query",
    "install_bridge",
    "install_sinks",
    "installed_sinks",
    "launch_attributes",
    "log_group_for",
    "looks_like_credential",
    "observability_enabled",
    "resolve_detail",
    "uninstall_sinks",
    "with_launch_span",
]
