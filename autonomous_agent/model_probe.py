"""The model-id preflight probe.

Every role's resolved model id must exist in the region before a cent is spent: a profile id (a
`us.`/`eu.`/`apac.`/`global.`/… prefix) must be an ACTIVE `SYSTEM_DEFINED` inference profile
(`ListInferenceProfiles`, every page, one logical call); a bare `anthropic.…` id an ACTIVE foundation
model (`ListFoundationModels`, asked only when such an id is configured). `probe_role_models` returns
a `ProbeResult`; `refusal` turns an unresolved one into the three-line launch refusal. An API the probe
cannot reach (no credentials, `AccessDenied`, a network error) is `ok: None` with the error recorded:
the probe cannot judge, so it never refuses on that.

The client is always injected (`boto3.client("bedrock", region)` at the launch sites, a fake in every
test): this module imports no AWS SDK and never builds a client.

`EFFORT_CAPABLE` is a table, not a measurement: the listing probe does not check that a model
accepts `output_config.effort`. The request probe does.

**The request probe, opt-in.** `probe_requests` sends
one `Converse` per distinct resolved role request (model id plus that role's exact
`additional_request_fields`) and its own `max_tokens` as `maxTokens` (a ceiling above the
model's limit is refused at request time), prompt `Reply: ok`, through an injected
`bedrock-runtime` client. A `ValidationException` is a refusal (`requests_refusal`, three lines like
`refusal`); any other error is not judged. Off unless asked: the harness flag `--probe-requests`, the
orchestrator override `harness.probe_requests`; recorded as `model_probe.requests`.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from autonomous_agent.config import RoleModel

#: The cross-region inference-profile prefixes Bedrock publishes.
PROFILE_PREFIXES: tuple[str, ...] = (
    "us.",
    "us-gov.",
    "eu.",
    "apac.",
    "jp.",
    "au.",
    "ca.",
    "global.",
)
ACTIVE = "ACTIVE"
SOURCE_PROFILES = "bedrock ListInferenceProfiles(SYSTEM_DEFINED)"
SOURCE_MODELS = "bedrock ListFoundationModels"
#: The IAM actions the probe's two listings need - what the AgentCore deploy
#: grants the orchestrator's execution role, on `*` (neither listing takes a resource).
MODEL_PROBE_ACTIONS: tuple[str, ...] = (
    "bedrock:ListInferenceProfiles",
    "bedrock:ListFoundationModels",
)
#: The error codes that mean *this identity may not ask* rather than *the API could not be reached*.
ACCESS_DENIED_CODES: frozenset[str] = frozenset(
    {"AccessDenied", "AccessDeniedException", "UnauthorizedOperation"}
)
NOT_PROFILE = "not an ACTIVE inference profile"
NOT_MODEL = "not an ACTIVE foundation model"


def is_profile_id(model_id: str) -> bool:
    """A geography-prefixed id or an inference-profile ARN; anything else is a foundation model."""
    return model_id.startswith(PROFILE_PREFIXES) or ":inference-profile/" in model_id


@dataclass(frozen=True)
class ProbeResult:
    """`ok`: True (every id resolved), False (`missing` is not empty), None (the API could not be
    asked; `error` says why). `resolved`/`missing` are `{role: id}`."""

    ok: bool | None
    region: str
    resolved: dict[str, str] = field(default_factory=dict)
    missing: dict[str, str] = field(default_factory=dict)
    source: str = SOURCE_PROFILES
    error: str = ""
    #: Why the probe does not apply to this identity - set when the listing
    #: was denied; `""` otherwise (an outage stays `ok: None` with its `error` alone).
    not_applicable: str = ""

    def as_record(self) -> dict[str, Any]:
        """The run record's `model_probe` value (run-meta, the AgentCore ledger); `not_applicable`
        only when the probe was denied."""
        record: dict[str, Any] = {
            "ok": self.ok,
            "region": self.region,
            "resolved": dict(self.resolved),
            "missing": dict(self.missing),
            "source": self.source,
            "error": self.error,
        }
        if self.not_applicable:
            record["not_applicable"] = self.not_applicable
        return record


def _error_text(exc: BaseException) -> str:
    """The class and the botocore error code - never the message, which may quote a request."""
    response = getattr(exc, "response", None)
    code = ""
    if isinstance(response, Mapping):
        code = str((response.get("Error") or {}).get("Code") or "")
    return f"{type(exc).__name__}: {code}" if code else type(exc).__name__


def _denied_reason(exc: BaseException, source: str) -> str:
    """The `not_applicable` reason of a denied listing, `""` for any other error."""
    response = getattr(exc, "response", None)
    code = ""
    if isinstance(response, Mapping):
        code = str((response.get("Error") or {}).get("Code") or "")
    if code not in ACCESS_DENIED_CODES:
        return ""
    return (
        f"{code} on {source}: this identity may not list, so the role model ids were not judged; "
        f"grant {' and '.join(MODEL_PROBE_ACTIONS)} (on AgentCore the orchestrator's policy carries "
        "them - `deploy apply` puts it, `deploy update` does not)"
    )


def _active_profiles(client: Any) -> set[str]:
    """Every ACTIVE SYSTEM_DEFINED profile, by id and by ARN, over every page."""
    out: set[str] = set()
    token: str | None = None
    while True:
        kwargs: dict[str, Any] = {"typeEquals": "SYSTEM_DEFINED"}
        if token:
            kwargs["nextToken"] = token
        page = client.list_inference_profiles(**kwargs)
        for summary in page.get("inferenceProfileSummaries") or []:
            if summary.get("status") == ACTIVE:
                out.update(
                    v
                    for v in (summary.get("inferenceProfileId"), summary.get("inferenceProfileArn"))
                    if v
                )
        token = page.get("nextToken")
        if not token:
            return out


def _active_models(client: Any) -> set[str]:
    out: set[str] = set()
    for summary in client.list_foundation_models().get("modelSummaries") or []:
        if (summary.get("modelLifecycle") or {}).get("status", ACTIVE) == ACTIVE:
            out.update(v for v in (summary.get("modelId"), summary.get("modelArn")) if v)
    return out


def probe_role_models(models: Mapping[str, RoleModel], region: str, client: Any) -> ProbeResult:
    """Judge every role's id against the region's listings. Never raises: a client error is
    `ok: None` with the error. A role with no id (`unset_reason`) is not judged here."""
    ids = {role: model.id for role, model in models.items() if model.id}
    profiles = {role: mid for role, mid in ids.items() if is_profile_id(mid)}
    bare = {role: mid for role, mid in ids.items() if role not in profiles}
    sources = ([SOURCE_PROFILES] if profiles else []) + ([SOURCE_MODELS] if bare else [])
    source = ", ".join(sources) or SOURCE_PROFILES
    try:
        listed = (_active_profiles(client) if profiles else set()) | (
            _active_models(client) if bare else set()
        )
    except Exception as exc:  # noqa: BLE001 - the probe cannot judge; recorded, never refused
        return ProbeResult(
            ok=None,
            region=region,
            source=source,
            error=_error_text(exc),
            not_applicable=_denied_reason(exc, source),
        )
    resolved = {role: mid for role, mid in ids.items() if mid in listed}
    missing = {role: mid for role, mid in ids.items() if mid not in listed}
    return ProbeResult(
        ok=not missing, region=region, resolved=resolved, missing=missing, source=source
    )


def probe_with_factory(models: Mapping[str, RoleModel], region: str, factory: Any) -> ProbeResult:
    """`probe_role_models` over `factory()`'s client; a factory that raises is `ok: None` too."""
    try:
        client = factory()
    except Exception as exc:  # noqa: BLE001 - no client, no judgement
        return ProbeResult(
            ok=None,
            region=region,
            error=_error_text(exc),
            not_applicable=_denied_reason(exc, "the bedrock client"),
        )
    return probe_role_models(models, region, client)


def refusal(result: ProbeResult) -> str | None:
    """Three lines when an id did not resolve, else `None` (an unjudged probe included)."""
    if result.ok is not False:
        return None
    entries = "; ".join(
        f"{role}: {mid} ({NOT_PROFILE if is_profile_id(mid) else NOT_MODEL})"
        for role, mid in result.missing.items()
    )
    return "\n".join(
        [
            f"model probe: {len(result.missing)} role model id(s) do not resolve in {result.region}",
            f"  {entries}",
            (
                "  set AA_MODEL_<ROLE> to an id listed by ListInferenceProfiles, "
                "or fix ROLE_MODEL_DEFAULTS"
            ),
        ]
    )


#: The request probe's prompt: one line.
PROBE_PROMPT = "Reply: ok"
#: The smallest useful ceiling. Not sent by `probe_requests`, which sends each role's own
#: `max_tokens`.
PROBE_MAX_TOKENS = 16
SOURCE_REQUESTS = "bedrock-runtime Converse"
VALIDATION_EXCEPTION = "ValidationException"
#: How much of a `ValidationException` message the refusal quotes - the probe's own request, so safe.
_MESSAGE_MAX = 200


@dataclass(frozen=True)
class RequestProbeResult:
    """`ok`: True (every request accepted), False (`refused` is not empty), None (a call could not be
    judged; `error` says why). `sent` is `{role: id}`, `refused` `{role: "<id> (<error>)"}`."""

    ok: bool | None
    region: str
    sent: dict[str, str] = field(default_factory=dict)
    refused: dict[str, str] = field(default_factory=dict)
    calls: int = 0
    source: str = SOURCE_REQUESTS
    error: str = ""

    def as_record(self) -> dict[str, Any]:
        """`model_probe.requests` in run-meta and the AgentCore ledger."""
        return {
            "ok": self.ok,
            "region": self.region,
            "sent": dict(self.sent),
            "refused": dict(self.refused),
            "calls": self.calls,
            "source": self.source,
            "error": self.error,
        }


def _validation_text(exc: BaseException) -> str | None:
    """`ValidationException: <message>` when `exc` is one, else None."""
    response = getattr(exc, "response", None)
    if not isinstance(response, Mapping):
        return None
    error = response.get("Error") or {}
    if str(error.get("Code") or "") != VALIDATION_EXCEPTION:
        return None
    message = " ".join(str(error.get("Message") or "").split())[:_MESSAGE_MAX]
    return f"{VALIDATION_EXCEPTION}: {message}" if message else VALIDATION_EXCEPTION


def probe_requests(
    models: Mapping[str, RoleModel], region: str, runtime_client: Any
) -> RequestProbeResult:
    """One `converse` per distinct (id, `additional_request_fields`) among the resolved roles, exactly
    as each role would send them. Never raises."""
    groups: dict[tuple[str, str, int], tuple[dict[str, Any] | None, list[str]]] = {}
    for role, model in models.items():
        if not model.id:
            continue
        kwargs = model.kwargs(region)
        fields = kwargs.get("additional_request_fields")
        # The role's own `max_tokens` too - a ceiling above the model's limit is
        # refused at request time, and a small `maxTokens` could not see it.
        key = (model.id, json.dumps(fields, sort_keys=True), int(kwargs["max_tokens"]))
        groups.setdefault(key, (fields, []))[1].append(role)
    sent: dict[str, str] = {}
    refused: dict[str, str] = {}
    errors: list[str] = []
    for (model_id, _, max_tokens), (fields, roles) in groups.items():
        request: dict[str, Any] = {
            "modelId": model_id,
            "messages": [{"role": "user", "content": [{"text": PROBE_PROMPT}]}],
            "inferenceConfig": {"maxTokens": max_tokens},
        }
        if fields:
            request["additionalModelRequestFields"] = fields
        sent.update(dict.fromkeys(roles, model_id))
        try:
            runtime_client.converse(**request)
        except Exception as exc:  # noqa: BLE001 - judged below; never raised
            text = _validation_text(exc)
            if text is None:
                errors.append(f"{model_id}: {_error_text(exc)}")
            else:
                refused.update(dict.fromkeys(roles, f"{model_id} ({text})"))
    ok: bool | None = False if refused else (None if errors else True)
    return RequestProbeResult(
        ok=ok,
        region=region,
        sent=sent,
        refused=refused,
        calls=len(groups),
        error="; ".join(errors),
    )


def probe_requests_with_factory(
    models: Mapping[str, RoleModel], region: str, factory: Any
) -> RequestProbeResult:
    """`probe_requests` over `factory()`'s client; a factory that raises is `ok: None`."""
    try:
        client = factory()
    except Exception as exc:  # noqa: BLE001 - no client, no judgement
        return RequestProbeResult(ok=None, region=region, error=_error_text(exc))
    return probe_requests(models, region, client)


def requests_refusal(result: RequestProbeResult) -> str | None:
    """Three lines when a request was refused, else `None` (an unjudged probe included)."""
    if result.ok is not False:
        return None
    entries = "; ".join(f"{role}: {text}" for role, text in result.refused.items())
    return "\n".join(
        [
            f"model probe: {len(result.refused)} role request(s) refused in {result.region}",
            f"  {entries}",
            (
                "  fix ADAPTIVE_THINKING_CAPABLE / EFFORT_CAPABLE for that model, "
                "or set AA_MODEL_<ROLE> to a model that takes the request"
            ),
        ]
    )
