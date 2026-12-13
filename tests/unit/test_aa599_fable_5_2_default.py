"""Every role and both agent arms default to Fable 5.2.

The last rung of the model-id ladder (`config.ROLE_MODEL_DEFAULTS`) and the agent arms' default
(`arm_provider.DEFAULT_MODEL_ID`) name `us.anthropic.claude-fable-5-2`; the deploy's Bedrock policy
grants the arms' default beside the role defaults, with nothing in the operator's `model_ids`; the
5.1 card stays for the runs recorded on it.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent import arm_provider
from autonomous_agent.config import ROLE_MODEL_DEFAULTS, resolve_models
from autonomous_agent.harness import abx_harness
from autonomous_agent.pricing import CARDS, Card, card_for, cost_usd
from extensions.agentcore.builders_runtime import model_arns
from tests.unit.test_agentcore_builders_runtime import ACCOUNT, REGION, _config

FABLE_5_2 = "us.anthropic.claude-fable-5-2"
FABLE_5_1 = "us.anthropic.claude-fable-5-1"
PROJECT = Path(__file__).resolve().parents[2]

#: An operator's `model_ids` entry that is neither default (a synthetic id).
OPERATOR_ID = "us.anthropic.claude-synthetic-9"


def test_every_role_resolves_to_fable_5_2_with_nothing_configured() -> None:
    assert set(ROLE_MODEL_DEFAULTS.values()) == {FABLE_5_2}
    resolved = resolve_models({}, {})
    assert set(ROLE_MODEL_DEFAULTS) <= set(resolved)
    for role, model in resolved.items():
        assert model.id == FABLE_5_2, role
        assert model.effort == "medium", role
        assert model.max_tokens == 80_000, role


def test_the_agent_arms_default_is_fable_5_2() -> None:
    assert arm_provider.DEFAULT_MODEL_ID == FABLE_5_2
    assert arm_provider.ARM_PROVIDER_ENV["ANTHROPIC_DEFAULT_FABLE_MODEL"] == FABLE_5_2
    assert abx_harness.DEFAULT_MODEL_ID == FABLE_5_2


def test_the_defaults_find_the_5_2_card_and_a_recorded_5_1_usage_keeps_its_own() -> None:
    usage = {"inputTokens": 2_000_000, "outputTokens": 100_000, "cacheReadInputTokens": 4_000_000}
    for model_id in (*ROLE_MODEL_DEFAULTS.values(), arm_provider.DEFAULT_MODEL_ID):
        assert card_for(model_id) is CARDS["claude-fable-5-2"]
    new = card_for(FABLE_5_2)
    assert new == Card(8.80, 44.00, 0.22, 11.00)
    assert cost_usd(usage, new) == pytest.approx(17.6 + 4.4 + 0.88)
    old = card_for(FABLE_5_1)
    assert old == Card(11.00, 55.00, 0.275, 13.75)
    assert cost_usd(usage, old) == pytest.approx(22.0 + 5.5 + 1.1)


def test_model_arns_cover_the_arm_default_without_the_operators_model_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = f"arn:aws:bedrock:{REGION}:{ACCOUNT}:inference-profile/"
    arns = model_arns(_config(model_ids=[OPERATOR_ID]))
    assert "arn:aws:bedrock:*::foundation-model/anthropic.claude-fable-5-2" in arns
    assert profile + FABLE_5_2 in arns
    assert len(arns) == len(set(arns))
    # The operator's ids still lead.
    assert arns[0] == "arn:aws:bedrock:*::foundation-model/anthropic.claude-synthetic-9"

    # The arms' default is its own source: granted when it differs from every role default.
    from extensions.agentcore import builders_runtime

    monkeypatch.setattr(builders_runtime, "DEFAULT_MODEL_ID", "us.anthropic.claude-arm-only-1")
    arns = model_arns(_config(model_ids=[OPERATOR_ID]))
    assert "arn:aws:bedrock:*::foundation-model/anthropic.claude-arm-only-1" in arns
    assert profile + "us.anthropic.claude-arm-only-1" in arns
    assert profile + FABLE_5_2 in arns


def test_the_examples_and_the_trailer_name_fable_5_2() -> None:
    example = (PROJECT / "autonomous_agent.example.toml").read_text()
    assert f'# default = "{FABLE_5_2}"' in example
    assert f'# default = "{FABLE_5_1}"' not in example
    # The deploy example is the `[agentcore.deploy]` section of the same file.
    assert f'model_ids = ["{FABLE_5_2}"]' in example
    rules = (PROJECT / "CLAUDE.md").read_text()
    assert "`Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>`" in rules
    assert "Claude Fable 5.1 <noreply" not in rules
