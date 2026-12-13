"""Every arm-X role defaults to Fable at `medium`. A project that sets nothing runs Business, the
Architect and the Developer family on `FABLE`, effort-capable, thinking adaptively, at 80,000 output
tokens with no clamp and no notes. The Haiku/Sonnet/Opus support code stays for an operator who chooses
one of them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autonomous_agent.config import (
    DEFAULT_MAX_TOKENS_BY_ROLE,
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
FABLE = "us.anthropic.claude-fable-5-2"  # the default model of every role
ROLES = ("business", "architect_design", "developer")


def _settings(tmp_path: Path) -> Settings:
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
        }
    )


def _fields(model: RoleModel) -> dict[str, Any]:
    return dict(model.kwargs("us-east-1").get("additional_request_fields") or {})


def test_every_role_defaults_to_fable_medium() -> None:
    """`FABLE` is the model and `medium` the effort of every role's default."""
    assert ROLE_MODEL_DEFAULTS == {role: FABLE for role in ROLES}
    assert ROLE_EFFORT_DEFAULTS == {role: "medium" for role in ROLES}
    models = resolve_models({}, {})
    for role in ROLES:
        assert models[role].id == FABLE, role
        assert models[role].effort == "medium", role
        assert _fields(models[role])["output_config"] == {"effort": "medium"}, role
    # The session model reaches none of them, and an operator rung still wins.
    session = resolve_models({"ANTHROPIC_DEFAULT_OPUS_MODEL": "x"}, {})
    assert all(session[role].id == FABLE for role in ROLES)
    assert resolve_models({"AA_MODEL_DEVELOPER": "y"}, {})["developer"].id == "y"


def test_built_roles_carry_no_notes(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    for role in ROLES:
        model = settings.model_for(role)
        assert model.id == FABLE, role
        assert model.effort == "medium", role
        assert model.effort_note == "", role
        assert model.thinking_note == "", role
        assert model.max_tokens_note == "", role
        assert model.max_tokens == 80000 == DEFAULT_MAX_TOKENS_BY_ROLE[role], role
        assert model.read_timeout == thinking_read_timeout_floor(80000), role
        event = role_settings_event(role, model, settings)
        assert event["model_id"] == FABLE
        assert event["effort"] == "medium"
        assert event["effort_note"] == event["thinking_note"] == event["max_tokens_note"] == ""
        assert event["max_tokens"] == 80000


def test_exit_criteria_every_role_fable_medium() -> None:
    assert effort_capable(FABLE)
    assert adaptive_thinking_capable(FABLE)
    assert max_output_tokens(FABLE) is None
