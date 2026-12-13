"""Arm X's model export.

`export_role_models` writes `AA_MODEL_<ROLE>` for arm X only when the operator typed `--model`; by
default arm X runs the product's `ROLE_MODEL_DEFAULTS`, and the Price List step prices those ids.
"""

from __future__ import annotations

import os

import pytest

from autonomous_agent.config import ROLE_MODEL_DEFAULTS
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.abx_harness import (
    _ARM_X_MODEL_ROLES,
    DEFAULT_MODEL_ID,
    export_role_models,
)
from autonomous_agent.harness.accounting import rate_card_for

_KEYS = [f"AA_MODEL_{role}" for role in _ARM_X_MODEL_ROLES]


@pytest.fixture(autouse=True)
def _no_role_models(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in _KEYS:
        monkeypatch.delenv(key, raising=False)


def test_no_explicit_model_exports_nothing_to_arm_x(capsys: pytest.CaptureFixture[str]) -> None:
    export_role_models(DEFAULT_MODEL_ID, explicit=False)
    assert not any(key in os.environ for key in _KEYS)
    err = capsys.readouterr().err
    assert "arm X: product role defaults (" in err
    for role, model_id in ROLE_MODEL_DEFAULTS.items():
        assert f"{role} {model_id}" in err


def test_explicit_model_exports_every_role(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for key in _KEYS:
        monkeypatch.setenv(key, "placeholder")  # so monkeypatch restores the absence afterwards
    export_role_models("us.anthropic.claude-opus-5-5", explicit=True)
    assert {key: os.environ[key] for key in _KEYS} == dict.fromkeys(
        _KEYS, "us.anthropic.claude-opus-5-5"
    )
    assert "model for every role: us.anthropic.claude-opus-5-5" in capsys.readouterr().err


def test_arm_x_pricing_reads_the_role_defaults() -> None:
    """With nothing exported the Price List step still prices the three defaults, each pinned."""
    ids = abx_benchmark.configured_model_ids(DEFAULT_MODEL_ID, {}, role_defaults=True)
    assert ids[0] == DEFAULT_MODEL_ID
    assert set(ids) == {DEFAULT_MODEL_ID, *ROLE_MODEL_DEFAULTS.values()}
    assert len(ids) == len(set(ids))
    for model_id in ids:
        assert rate_card_for(model_id) is not None, model_id
    # An explicit per-role export still wins over the default for its role.
    pinned = abx_benchmark.configured_model_ids(
        "m-1", dict.fromkeys(_KEYS, "us.anthropic.claude-opus-5-5"), role_defaults=True
    )
    assert pinned == ["m-1", "us.anthropic.claude-opus-5-5"]
