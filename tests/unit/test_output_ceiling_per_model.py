"""Every rung's `max_tokens` is clamped to the model family's output ceiling.

A request above the ceiling is refused -
`ValidationException: The maximum tokens you requested exceeds the model limit of 64000` is Haiku 4.5's
answer to the 80,000 `DEFAULT_MAX_TOKENS_BY_ROLE` gives Business. The request probe
sends each role's real ceiling, so it sees the refusal.

Business defaults to another model, so these tests set Haiku on Business explicitly
(`AA_MODEL_BUSINESS`); the clamp serves an operator who chooses it.
"""

from __future__ import annotations

from typing import Any

from autonomous_agent.config import (
    MAX_OUTPUT_TOKENS,
    max_output_tokens,
    resolve_models,
    thinking_read_timeout_floor,
)
from autonomous_agent.model_probe import probe_requests
from autonomous_agent.role_settings import role_settings_event

HAIKU = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
HAIKU_BUSINESS = {"AA_MODEL_BUSINESS": HAIKU}


def test_haiku_business_is_clamped_to_64000_with_a_note() -> None:
    business = resolve_models(HAIKU_BUSINESS, {})["business"]
    assert business.id == HAIKU
    assert business.max_tokens == 64_000
    assert business.max_tokens_note == "clamped: haiku output ceiling 64000"
    assert business.read_timeout == thinking_read_timeout_floor(64_000)
    assert business.kwargs("us-east-1")["max_tokens"] == 64_000


def test_an_operator_rung_above_the_ceiling_is_clamped_too() -> None:
    for env, file_config in (
        ({**HAIKU_BUSINESS, "AA_MAX_TOKENS_BUSINESS": "128000"}, {}),
        ({**HAIKU_BUSINESS, "AA_MAX_TOKENS": "100000"}, {}),
        (HAIKU_BUSINESS, {"models": {"business": {"max_tokens": 90000}}}),
        ({"AA_MODEL_DEVELOPER": HAIKU}, {}),
    ):
        models = resolve_models(env, file_config)
        haiku_roles = [m for m in models.values() if m.id == HAIKU]
        assert haiku_roles
        for model in haiku_roles:
            assert model.max_tokens == 64_000
            assert model.max_tokens_note.startswith("clamped:")
    below = resolve_models({**HAIKU_BUSINESS, "AA_MAX_TOKENS_BUSINESS": "32000"}, {})["business"]
    assert below.max_tokens == 32_000
    assert below.max_tokens_note == ""


def test_opus_and_sonnet_are_not_clamped() -> None:
    models = resolve_models({"AA_MAX_TOKENS": "128000"}, {})
    for role in ("architect_design", "developer"):
        assert models[role].max_tokens == 128_000
        assert models[role].max_tokens_note == ""
    assert max_output_tokens("us.anthropic.claude-opus-5-5") is None
    assert max_output_tokens("us.anthropic.claude-sonnet-5") is None
    assert max_output_tokens(HAIKU) == MAX_OUTPUT_TOKENS["claude-haiku-4-5"] == 64_000


class _Runtime:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []

    def converse(self, **request: Any) -> dict[str, Any]:
        self.requests.append(request)
        return {"stopReason": "end_turn"}


def test_request_probe_sends_the_roles_max_tokens() -> None:
    models = resolve_models(HAIKU_BUSINESS, {})
    runtime = _Runtime()
    result = probe_requests(models, "us-east-1", runtime)
    assert result.ok is True
    sent = {r["modelId"]: r["inferenceConfig"]["maxTokens"] for r in runtime.requests}
    assert sent == {m.id: m.max_tokens for m in models.values()}
    assert sent[HAIKU] == 64_000


def test_exit_criteria_output_ceiling_per_model() -> None:
    models = resolve_models(HAIKU_BUSINESS, {})
    business = models["business"]
    assert business.max_tokens <= 64_000
    event = role_settings_event("business", business, _settings_stub())
    assert event["max_tokens"] == 64_000
    assert event["max_tokens_note"] == "clamped: haiku output ceiling 64000"
    assert list(event).index("max_tokens_note") == list(event).index("max_tokens") + 1
    assert models["architect_design"].max_tokens == 80_000
    assert models["developer"].max_tokens == 80_000


def _settings_stub() -> Any:
    class _S:
        child_context_clear_at = 0
        child_context_keep_turns = 8

    return _S()
