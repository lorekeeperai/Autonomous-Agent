"""Per-role model defaults.

With nothing configured every role runs the default model at `medium`, each at 80,000 output tokens
on every backend; a test that needs another model on a role sets it through `AA_MODEL_<ROLE>`.
Haiku takes no `output_config.effort`: a global effort is dropped with a note, a per-role one is
refused.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.config import (
    AGENT_BACKENDS,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MAX_TOKENS_BY_ROLE,
    EFFORT_CAPABLE,
    EFFORT_LEVELS,
    ROLE_EFFORT_DEFAULTS,
    ROLE_MODEL_DEFAULTS,
    ROLE_TIERS,
    RoleModel,
    Settings,
    effort_capable,
    resolve_models,
    thinking_read_timeout_floor,
)
from autonomous_agent.role_settings import role_settings_event

HAIKU = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
OPUS = "us.anthropic.claude-opus-5-5"
SONNET = "us.anthropic.claude-sonnet-5"
FABLE = "us.anthropic.claude-fable-5-2"  # the default model
HAIKU_BUSINESS = {"AA_MODEL_BUSINESS": HAIKU}


def _settings(tmp_path: Path, **extra: str) -> Settings:
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            **extra,
        }
    )


def _fields(model: RoleModel) -> dict[str, Any]:
    return dict(model.kwargs("us-east-1").get("additional_request_fields") or {})


def test_every_rung_unset_resolves_the_role_defaults() -> None:
    # Every role is the default model at `medium`.
    assert ROLE_MODEL_DEFAULTS == {
        "business": FABLE,
        "architect_design": FABLE,
        "developer": FABLE,
    }
    assert ROLE_EFFORT_DEFAULTS == {
        "business": "medium",
        "architect_design": "medium",
        "developer": "medium",
    }
    models = resolve_models({}, {})
    assert {role: m.id for role, m in models.items()} == ROLE_MODEL_DEFAULTS
    assert models["business"].effort == "medium"
    assert models["architect_design"].effort == "medium"
    assert models["developer"].effort == "medium"
    for role in ROLE_TIERS:
        # The default model is not clamped below the role ceiling (Haiku 4.5 is, to 64,000).
        assert models[role].max_tokens == 80000, role
        assert models[role].read_timeout == thinking_read_timeout_floor(80000), role
        assert models[role].unset_reason == "", role
    assert models["architect_design"].effort_note == ""
    assert models["developer"].effort_note == ""
    assert models["business"].effort_note == ""
    # The session model does not reach a role in the table.
    session = resolve_models({"ANTHROPIC_DEFAULT_OPUS_MODEL": OPUS}, {})
    assert {role: m.id for role, m in session.items()} == ROLE_MODEL_DEFAULTS
    # On the wire: every role carries its effort; Haiku chosen for Business carries none.
    assert _fields(models["architect_design"])["output_config"] == {"effort": "medium"}
    assert _fields(models["developer"])["output_config"] == {"effort": "medium"}
    assert _fields(models["business"])["output_config"] == {"effort": "medium"}
    haiku = resolve_models(HAIKU_BUSINESS, {})["business"]
    # The role default `medium` is dropped on Haiku, noted.
    assert (haiku.effort, haiku.effort_note) == ("", "effort_unsupported: haiku")
    assert "output_config" not in _fields(haiku)


def test_an_operator_rung_keeps_its_precedence(tmp_path: Path) -> None:
    # Each rung of the id ladder beats the role default, highest first (the
    # operator's id is Opus 5.5, distinct from the default).
    assert resolve_models({"AA_MODEL_BUSINESS": OPUS}, {})["business"].id == OPUS
    assert resolve_models({}, {"models": {"business": {"id": OPUS}}})["business"].id == OPUS
    tier = resolve_models({"AA_AUTHORITY_MODEL": OPUS}, {})
    assert tier["business"].id == tier["architect_design"].id == OPUS
    assert tier["developer"].id == FABLE
    default = resolve_models({}, {"models": {"default": OPUS}})
    assert all(m.id == OPUS for m in default.values())
    ladder = resolve_models(
        {"AA_MODEL_DEVELOPER": "env-dev", "AA_AUTHORITY_MODEL": "tier-auth"},
        {"models": {"default": "file-default", "business": {"id": "file-business"}}},
    )
    assert ladder["developer"].id == "env-dev"
    assert ladder["business"].id == "file-business"
    assert ladder["architect_design"].id == "tier-auth"
    # Effort: every operator rung beats the role default.
    assert resolve_models({"AA_EFFORT_DEVELOPER": "low"}, {})["developer"].effort == "low"
    assert resolve_models({"AA_EFFORT": "max"}, {})["architect_design"].effort == "max"
    assert resolve_models({}, {"models": {"effort": "xhigh"}})["developer"].effort == "xhigh"
    # Max tokens: every operator rung beats the per-role default.
    assert resolve_models({"AA_MAX_TOKENS": "40000"}, {})["developer"].max_tokens == 40000
    assert resolve_models({}, {"models": {"max_tokens": 50000}})["business"].max_tokens == 50000
    assert resolve_models({"AA_MAX_TOKENS_BUSINESS": "12000"}, {})["business"].max_tokens == 12000
    # A role outside the table keeps the module-wide ceiling.
    assert DEFAULT_MAX_TOKENS == 32000
    assert RoleModel(id="m").max_tokens == DEFAULT_MAX_TOKENS
    # Through `Settings.from_env` the same.
    settings = _settings(tmp_path, AA_MODEL_ARCHITECT_DESIGN=OPUS)
    assert settings.model_for("architect_design").id == OPUS
    assert settings.model_for("architect_design").effort == "medium"


def test_haiku_sends_no_output_config_at_any_level_or_rung() -> None:
    for level in EFFORT_LEVELS:
        for env, file_config in (
            ({**HAIKU_BUSINESS, "AA_EFFORT": level}, {}),
            (HAIKU_BUSINESS, {"models": {"effort": level}}),
        ):
            business = resolve_models(env, file_config)["business"]
            assert business.id == HAIKU
            assert business.effort == "", (level, env, file_config)
            assert business.effort_note == "effort_unsupported: haiku"
            assert "output_config" not in _fields(business)
            # The other roles keep the global level.
            assert resolve_models(env, file_config)["developer"].effort == level
        # Belt and braces: a hand-built Haiku RoleModel with an effort sends none either.
        built = RoleModel(id=HAIKU, effort=level)
        assert "output_config" not in _fields(built)
        # Nor `thinking` - Haiku 4.5 refuses adaptive thinking.
        assert "thinking" not in _fields(built)
    # A Haiku id reached on the developer: its default effort is dropped, noted.
    dev = resolve_models({"AA_MODEL_DEVELOPER": HAIKU}, {})["developer"]
    assert (dev.effort, dev.effort_note) == ("", "effort_unsupported: haiku")


def test_a_per_role_effort_on_haiku_is_refused() -> None:
    with pytest.raises(
        ValueError, match=r"AA_EFFORT_BUSINESS.*claude-haiku.*output_config\.effort"
    ):
        resolve_models({**HAIKU_BUSINESS, "AA_EFFORT_BUSINESS": "low"}, {})
    with pytest.raises(
        ValueError, match=r"\[models\.business\] effort.*claude-haiku.*output_config\.effort"
    ):
        resolve_models(HAIKU_BUSINESS, {"models": {"business": {"effort": "medium"}}})
    with pytest.raises(ValueError, match="does not take output_config.effort"):
        resolve_models({"AA_MODEL_DEVELOPER": HAIKU, "AA_EFFORT_DEVELOPER": "high"}, {})
    # A per-role effort on a capable model is fine.
    assert resolve_models({"AA_EFFORT_ARCHITECT_DESIGN": "low"}, {})["architect_design"].effort == (
        "low"
    )


def test_effort_capable_table_and_normalisation() -> None:
    assert EFFORT_CAPABLE == {
        "claude-fable-5-2": True,
        "claude-fable-5-1": True,
        "claude-fable-5": True,
        "claude-opus-5-5": True,
        "claude-opus-5": True,
        "claude-sonnet-5": True,
        "claude-sonnet-5-5": True,
        "claude-haiku-4-5": False,
    }
    for capable in (FABLE, OPUS, SONNET, "claude-sonnet-5-5", "eu.anthropic.claude-opus-5[1m]"):
        assert effort_capable(capable), capable
    for incapable in (
        HAIKU,
        "claude-haiku-4-5",
        "anthropic.claude-haiku-4-5-20251001-v1:0",
        " US.Anthropic.Claude-Haiku-4-5 ",
        "global.anthropic.claude-haiku-4-5-20251001-v1:0",
        "apac.anthropic.claude-haiku-4-5[1m]",
    ):
        assert not effort_capable(incapable), incapable
    # An unknown family: effort is sent.
    assert effort_capable("m")
    assert effort_capable("us.anthropic.claude-future-9")
    assert _fields(RoleModel(id="m", effort="low"))["output_config"] == {"effort": "low"}


def test_whole_artifact_roles_default_to_80000_on_every_backend(tmp_path: Path) -> None:
    assert DEFAULT_MAX_TOKENS_BY_ROLE == {
        "business": 80000,
        "architect_design": 80000,
        "developer": 80000,
    }
    for backend in AGENT_BACKENDS:
        settings = _settings(tmp_path / backend, AA_AGENT_BACKEND=backend)
        for role in ROLE_TIERS:
            model = settings.model_for(role)
            # The default model is not clamped (Haiku 4.5 is, to 64,000).
            assert model.max_tokens == 80000, (backend, role)
        assert settings.model_for("business").read_timeout == thinking_read_timeout_floor(80000)
        assert settings.model_for("developer").read_timeout == 1454
        # Family labels share the role's model.
        assert settings.model_for("developer").id == FABLE


def test_role_settings_event_carries_effort_note(tmp_path: Path) -> None:
    settings = _settings(tmp_path, AA_EFFORT="high", AA_MODEL_BUSINESS=HAIKU)
    business = role_settings_event("business", settings.model_for("business"), settings)
    keys = list(business)
    assert keys.index("effort_note") == keys.index("effort") + 1
    assert business["model_id"] == HAIKU
    assert business["effort"] == ""
    assert business["effort_note"] == "effort_unsupported: haiku"
    architect = role_settings_event(
        "architect_design", settings.model_for("architect_design"), settings
    )
    assert architect["effort"] == "high"
    assert architect["effort_note"] == ""
