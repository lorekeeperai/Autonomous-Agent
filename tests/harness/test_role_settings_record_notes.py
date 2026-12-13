"""`run-meta.json` → `role_settings` carries every note of `config.RoleModel`.

Every dataclass field of `RoleModel` whose name ends in `_note` (`effort_note`, `thinking_note`,
`max_tokens_note`) is copied into each role's record, as the `role/settings` trace events carry
them, so a note added to the dataclass is recorded without another edit.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

from autonomous_agent.config import ROLE_TIERS, RoleModel
from autonomous_agent.harness.arm_run import ROLE_SETTINGS_KEYS, role_settings_record

HAIKU = "us.anthropic.claude-haiku-4-5-20251001-v1:0"


def _env(tmp_path: Path, **extra: str) -> dict[str, str]:
    # `AA_CONFIG` pointed at an absent file so the operator's `autonomous_agent.toml` is not read.
    return {"LOREKEEPER_PYTHON": "/x", "AA_CONFIG": str(tmp_path / "absent.toml"), **extra}


def _note_fields() -> set[str]:
    return {f.name for f in dataclasses.fields(RoleModel) if f.name.endswith("_note")}


def test_every_note_field_is_recorded(tmp_path: Path) -> None:
    notes = _note_fields()
    assert {"effort_note", "thinking_note", "max_tokens_note"} <= notes
    record = role_settings_record(_env(tmp_path))
    assert record is not None
    for role in ROLE_TIERS:
        assert set(record[role]) == {*ROLE_SETTINGS_KEYS, "model_id", *notes}, role
        for note in notes:
            assert isinstance(record[role][note], str), (role, note)


def test_haiku_business_records_thinking_and_max_tokens_notes(tmp_path: Path) -> None:
    # Haiku set explicitly (not the Business default, which may move): the global/default thinking
    # display is dropped and 80,000 tokens clamped to Haiku's 64,000 ceiling.
    env = _env(tmp_path, AA_MODEL_BUSINESS=HAIKU, AA_MAX_TOKENS_BUSINESS="80000")
    record = role_settings_record(env)
    assert record is not None
    business = record["business"]
    assert business["model_id"] == HAIKU
    assert business["thinking_note"].startswith("thinking_unsupported"), business
    assert business["max_tokens_note"].startswith("clamped"), business
    assert business["max_tokens"] == 64_000


def test_exit_criteria_role_settings_record_notes(tmp_path: Path) -> None:
    """Checks that each role's record holds the three budget keys, the model id and every `_note`
    field with the value `Settings.built_model(role)` holds; the source loops over the dataclass fields
    rather than naming one note."""
    import inspect

    from autonomous_agent.config import Settings
    from autonomous_agent.harness import arm_run as abx_benchmark

    env = _env(tmp_path, AA_MODEL_BUSINESS=HAIKU, AA_MAX_TOKENS_BUSINESS="80000")
    record = role_settings_record(env)
    settings = Settings.from_env(env)
    assert record is not None and settings is not None
    for role in ROLE_TIERS:
        model = settings.built_model(role)
        for note in _note_fields():
            assert record[role][note] == getattr(model, note), (role, note)
    source = inspect.getsource(abx_benchmark.role_settings_record)
    assert "dataclasses.fields(" in source and '"_note"' in source
    assert 'record[role]["effort_note"]' not in source
