"""Sonnet 5 chosen on Business explicitly (`AA_MODEL_BUSINESS`): the role-default effort `medium`
reaches it, it is effort-capable, thinks adaptively, carries no notes and keeps its 80,000 output
tokens (no clamp); the Haiku support code stays for an operator who chooses it. Every role's default
model is the one `tests/unit/test_every_role_fable_medium.py` pins; the config docstring and the
operator guide name the Business model note.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autonomous_agent.config import (
    DEFAULT_MAX_TOKENS_BY_ROLE,
    MAX_OUTPUT_TOKENS,
    ROLE_EFFORT_DEFAULTS,
    ROLE_MODEL_DEFAULTS,
    RoleModel,
    Settings,
    adaptive_thinking_capable,
    effort_capable,
    max_output_tokens,
    resolve_models,
    thinking_read_timeout_floor,
)
from autonomous_agent.role_settings import role_settings_event

ROOT = Path(__file__).resolve().parents[2]
SONNET = "us.anthropic.claude-sonnet-5"
HAIKU = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
FABLE = "us.anthropic.claude-fable-5-2"  # the default model of every role
#: Sonnet 5 on Business is an operator's choice, not the default.
SONNET_BUSINESS = {"AA_MODEL_BUSINESS": SONNET}


def _settings(tmp_path: Path) -> Settings:
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            **SONNET_BUSINESS,
        }
    )


def _fields(model: RoleModel) -> dict[str, Any]:
    return dict(model.kwargs("us-east-1").get("additional_request_fields") or {})


def test_business_defaults_to_sonnet_5_medium() -> None:
    # The default is the Fable model; the role-default effort is `medium`.
    assert ROLE_MODEL_DEFAULTS["business"] == FABLE
    assert ROLE_EFFORT_DEFAULTS["business"] == "medium"
    business = resolve_models(SONNET_BUSINESS, {})["business"]
    assert business.id == SONNET
    assert business.effort == "medium"
    assert _fields(business)["output_config"] == {"effort": "medium"}
    # The session model does not reach Business, and the operator's rung wins.
    session = {**SONNET_BUSINESS, "ANTHROPIC_DEFAULT_OPUS_MODEL": "x"}
    assert resolve_models(session, {})["business"].id == SONNET
    assert resolve_models({"ANTHROPIC_DEFAULT_OPUS_MODEL": "x"}, {})["business"].id == FABLE
    assert resolve_models({"AA_MODEL_BUSINESS": HAIKU}, {})["business"].id == HAIKU


def test_business_settings_have_no_notes(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    business = settings.model_for("business")
    assert business.effort_note == ""
    assert business.thinking_note == ""
    assert business.max_tokens_note == ""
    assert business.max_tokens == 80000 == DEFAULT_MAX_TOKENS_BY_ROLE["business"]
    assert business.read_timeout == thinking_read_timeout_floor(80000)
    event = role_settings_event("business", business, settings)
    assert event["model_id"] == SONNET
    assert event["effort"] == "medium"
    assert event["effort_note"] == event["thinking_note"] == event["max_tokens_note"] == ""
    assert event["max_tokens"] == 80000


def test_exit_criteria_business_default_sonnet() -> None:
    # Sonnet 5 takes effort and adaptive thinking and is not clamped.
    assert effort_capable(SONNET)
    assert adaptive_thinking_capable(SONNET)
    assert max_output_tokens(SONNET) is None
    # The Haiku support code is kept for an operator who chooses it.
    assert not effort_capable(HAIKU)
    assert not adaptive_thinking_capable(HAIKU)
    assert MAX_OUTPUT_TOKENS["claude-haiku-4-5"] == 64_000
    haiku = resolve_models({"AA_MODEL_BUSINESS": HAIKU}, {})["business"]
    assert haiku.effort == ""
    assert haiku.effort_note == "effort_unsupported: haiku"
    assert haiku.max_tokens == 64000
