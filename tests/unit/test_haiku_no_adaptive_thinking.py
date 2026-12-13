"""Haiku 4.5 refuses `thinking: {"type": "adaptive", ...}` (`ValidationException: adaptive
thinking is not supported on this model`).
`ADAPTIVE_THINKING_CAPABLE` gates the `thinking` entry like `EFFORT_CAPABLE` gates
`output_config`; a per-role display on such a model is refused, a global one dropped with
`thinking_unsupported: haiku`; `probe_requests` sends each role's exact request once, opt-in.

Business defaults to another model; these tests set Haiku on Business
explicitly (`AA_MODEL_BUSINESS`) - the gate serves an operator who chooses it.
"""

from __future__ import annotations

from typing import Any

import pytest

from autonomous_agent.config import (
    ADAPTIVE_THINKING_CAPABLE,
    EFFORT_CAPABLE,
    EFFORT_ENV,
    ROLE_MODEL_DEFAULTS,
    THINKING_DISPLAY_ENV,
    RoleModel,
    Settings,
    adaptive_thinking_capable,
    resolve_models,
)
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.model_probe import (
    PROBE_PROMPT,
    probe_requests,
    requests_refusal,
)
from autonomous_agent.role_settings import role_settings_event
from extensions.agentcore import orchestrator_server
from extensions.agentcore.overrides import RESOLVER_FIELDS, ROLE_MODEL_FIELDS, parse_overrides

HAIKU = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
OPUS = "us.anthropic.claude-opus-5-5"
SONNET = "us.anthropic.claude-sonnet-5"
REGION = "us-east-1"
NOTE = "thinking_unsupported: haiku"
HAIKU_BUSINESS = {"AA_MODEL_BUSINESS": HAIKU}


class ClientError(Exception):
    """botocore's shape: `response["Error"]["Code"]` and a message."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(
            f"An error occurred ({code}) when calling the Converse operation: {message}"
        )
        self.response = {"Error": {"Code": code, "Message": message}}


class FakeRuntime:
    """`converse(**kwargs)` that answers as Bedrock does: Haiku refuses `thinking` and
    `output_config`; every other model ends the turn."""

    def __init__(self, error: Exception | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.error = error

    def converse(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        fields = kwargs.get("additionalModelRequestFields") or {}
        if "haiku" in kwargs["modelId"] and "thinking" in fields:
            raise ClientError(
                "ValidationException", "adaptive thinking is not supported on this model"
            )
        if "haiku" in kwargs["modelId"] and "output_config" in fields:
            raise ClientError(
                "ValidationException", "This model does not support the effort parameter"
            )
        return {"stopReason": "end_turn", "output": {"message": {"content": [{"text": "ok"}]}}}


def _kwargs(model: RoleModel) -> dict[str, Any]:
    return model.kwargs(REGION)


def test_haiku_sends_no_additional_request_fields_at_any_rung() -> None:
    assert set(ADAPTIVE_THINKING_CAPABLE) == set(EFFORT_CAPABLE)
    assert ADAPTIVE_THINKING_CAPABLE["claude-haiku-4-5"] is False
    assert adaptive_thinking_capable(HAIKU) is False
    assert adaptive_thinking_capable(OPUS) and adaptive_thinking_capable(SONNET)
    assert adaptive_thinking_capable("us.anthropic.claude-unknown-9") is True

    default = resolve_models(HAIKU_BUSINESS, {})["business"]
    assert default.id == HAIKU
    assert (default.thinking_display, default.thinking_note) == ("", NOTE)
    assert "additional_request_fields" not in _kwargs(default)

    for display in ("summarized", "omitted", "none"):
        for effort in ("", "low", "medium", "high", "max"):
            env = {**HAIKU_BUSINESS, THINKING_DISPLAY_ENV: display}
            if effort:
                env[EFFORT_ENV] = effort
            business = resolve_models(env, {})["business"]
            assert "additional_request_fields" not in _kwargs(business), (display, effort)
            assert business.thinking_display == ""
            assert business.thinking_note == ("" if display == "none" else NOTE)
            table: dict[str, Any] = {"thinking_display": display}
            if effort:
                table["effort"] = effort
            from_file = resolve_models(HAIKU_BUSINESS, {"models": table})["business"]
            assert "additional_request_fields" not in _kwargs(from_file), (display, effort)

    # Belt and braces: a `RoleModel` built by hand with a display still sends nothing on Haiku.
    by_hand = RoleModel(id=HAIKU, thinking_display="summarized", effort="high")
    assert "additional_request_fields" not in _kwargs(by_hand)

    # The other two roles are untouched.
    models = resolve_models({}, {})
    for role in ("architect_design", "developer"):
        fields = _kwargs(models[role])["additional_request_fields"]
        assert fields["thinking"] == {"type": "adaptive", "display": "summarized"}, role
        assert models[role].thinking_note == "", role


def test_per_role_display_on_haiku_is_refused() -> None:
    with pytest.raises(ValueError, match=r"AA_THINKING_DISPLAY_BUSINESS.*claude-haiku-4-5"):
        resolve_models({**HAIKU_BUSINESS, f"{THINKING_DISPLAY_ENV}_BUSINESS": "summarized"}, {})
    with pytest.raises(ValueError, match=r"\[models.business\] thinking_display.*claude-haiku-4-5"):
        resolve_models(HAIKU_BUSINESS, {"models": {"business": {"thinking_display": "omitted"}}})
    # Off is not a display: a per-role `none` on Haiku is accepted, and carries no note.
    off = resolve_models({**HAIKU_BUSINESS, f"{THINKING_DISPLAY_ENV}_BUSINESS": "none"}, {})[
        "business"
    ]
    assert (off.thinking_display, off.thinking_note) == ("", "")
    # A per-role display on a capable model for the same role is accepted.
    opus = resolve_models(
        {"AA_MODEL_BUSINESS": OPUS, f"{THINKING_DISPLAY_ENV}_BUSINESS": "omitted"}, {}
    )["business"]
    assert (opus.thinking_display, opus.thinking_note) == ("omitted", "")


def test_role_settings_event_carries_thinking_note() -> None:
    settings = Settings.from_env({"LOREKEEPER_PYTHON": "/usr/bin/python3"})
    business = resolve_models(HAIKU_BUSINESS, {})["business"]
    event = role_settings_event("business", business, settings)
    keys = list(event)
    assert keys[keys.index("thinking_display") + 1] == "thinking_note"
    assert (event["thinking_display"], event["thinking_note"]) == ("", NOTE)
    architect = role_settings_event(
        "architect_design", resolve_models({}, {})["architect_design"], settings
    )
    assert architect["thinking_note"] == ""
    # The resolver carries it; an operator does not set it.
    assert "thinking_note" in RESOLVER_FIELDS
    assert "thinking_note" not in ROLE_MODEL_FIELDS


def test_probe_requests_refuses_a_validation_exception_in_three_lines() -> None:
    # A family the table does not list is assumed capable, so it sends `thinking`; the fake refuses it
    # as Bedrock refuses Haiku 4.5 - the class of table error the probe exists to catch at launch.
    new_haiku = "us.anthropic.claude-haiku-5"
    assert adaptive_thinking_capable(new_haiku)
    old = {
        "business": RoleModel(id=new_haiku),
        "architect_design": RoleModel(id=OPUS, effort="medium"),
        "developer": RoleModel(id=SONNET, effort="high"),
        "developer_child": RoleModel(id=SONNET, effort="high"),  # same request: one call
    }
    runtime = FakeRuntime()
    result = probe_requests(old, REGION, runtime)
    assert len(runtime.calls) == 3
    for call in runtime.calls:
        # Each role's own `max_tokens`.
        assert call["inferenceConfig"] == {"maxTokens": RoleModel(id="x").max_tokens}
        assert call["messages"] == [{"role": "user", "content": [{"text": PROBE_PROMPT}]}]
    by_model = {call["modelId"]: call for call in runtime.calls}
    assert by_model[new_haiku]["additionalModelRequestFields"] == (
        old["business"].kwargs(REGION)["additional_request_fields"]
    )
    assert by_model[OPUS]["additionalModelRequestFields"]["output_config"] == {"effort": "medium"}
    assert result.ok is False
    assert set(result.refused) == {"business"}
    assert set(result.sent) == set(old)
    text = requests_refusal(result)
    assert text is not None
    lines = text.split("\n")
    assert len(lines) == 3
    assert lines[0].startswith("model probe: 1 role request(s) refused in us-east-1")
    assert "business" in lines[1] and new_haiku in lines[1]
    assert "adaptive thinking is not supported" in lines[1]
    assert lines[2].startswith("  ")
    assert result.as_record()["ok"] is False

    # A role with no `additional_request_fields` sends no such key.
    bare = FakeRuntime()
    probe_requests({"business": RoleModel(id=HAIKU, thinking_display="")}, REGION, bare)
    assert "additionalModelRequestFields" not in bare.calls[0]

    # An unreachable API is not judged: recorded, never refused.
    denied = probe_requests(
        old, REGION, FakeRuntime(error=ClientError("AccessDeniedException", "no"))
    )
    assert denied.ok is None
    assert "AccessDeniedException" in denied.error
    assert requests_refusal(denied) is None


def test_exit_criteria_haiku_no_adaptive_thinking() -> None:
    models = resolve_models({}, {})
    assert {role: m.id for role, m in models.items()} == ROLE_MODEL_DEFAULTS
    # Every resolved default request is accepted by the fake that answers like Bedrock.
    runtime = FakeRuntime()
    result = probe_requests(models, REGION, runtime)
    assert (result.ok, requests_refusal(result)) == (True, None)
    # The default Business (Sonnet 5) thinks and takes effort; Haiku chosen
    # explicitly sends no additional request fields, and the fake accepts it.
    business_fields = models["business"].kwargs(REGION)["additional_request_fields"]
    assert business_fields["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert business_fields["output_config"] == {"effort": "medium"}
    haiku_models = resolve_models(HAIKU_BUSINESS, {})
    assert "additional_request_fields" not in haiku_models["business"].kwargs(REGION)
    assert probe_requests(haiku_models, REGION, FakeRuntime()).ok is True

    # The harness: `--probe-requests` is opt-in, default off, and records `model_probe.requests`.
    assert abx_benchmark.build_parser().get_default("probe_requests") is False

    class Control:
        def list_inference_profiles(self, **_: Any) -> dict[str, Any]:
            return {
                "inferenceProfileSummaries": [
                    {"inferenceProfileId": mid, "status": "ACTIVE"}
                    for mid in ROLE_MODEL_DEFAULTS.values()
                ]
            }

    record, refused = abx_benchmark.model_probe_preflight(
        {}, Control, runtime_factory=FakeRuntime, probe_requests=True
    )
    assert refused is None
    assert isinstance(record, dict)
    assert record["requests"]["ok"] is True
    off, _ = abx_benchmark.model_probe_preflight({}, Control, runtime_factory=FakeRuntime)
    assert isinstance(off, dict)
    assert "requests" not in off

    # The orchestrator: `harness.probe_requests` is a valid override (default off), and the request
    # probe's client is a seam of its own.
    assert parse_overrides({"harness": {"probe_requests": True}}).harness["probe_requests"] is True
    assert parse_overrides({}).harness.get("probe_requests") is None
    deps = orchestrator_server.Dependencies()
    assert deps.bedrock_runtime_client_factory is orchestrator_server.default_bedrock_runtime_client
