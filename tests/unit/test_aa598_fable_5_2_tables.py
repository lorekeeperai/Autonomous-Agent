"""The capability tables and the price cards carry `claude-fable-5-2`.

The 5.2 entries sit beside the 5.1 ones: recorded runs are re-rendered with the 5.1 cards, so those
stay. The 5.2 figures, in USD per million tokens (us-east-1): in-region 8.80 / 44.00, cache read
0.22, cache write 11.00, 1-hour write 17.60; "Standard, Global" 8.00 / 40.00, 0.20, 10.00, 16.00.
They are not the 5.1 card (11.00 / 55.00 / 0.275 / 13.75; Global 10.00 / 50.00).
"""

from __future__ import annotations

import pytest

from autonomous_agent import config, pricing
from autonomous_agent.harness import bedrock_pricing
from autonomous_agent.harness.accounting import (
    BEDROCK_GLOBAL_RATES,
    BEDROCK_US_EAST_1_RATES,
    rate_card_for,
)
from autonomous_agent.pricing import Card, card_for, cost_usd

FABLE_5_2 = "us.anthropic.claude-fable-5-2"
FABLE_5_1 = "us.anthropic.claude-fable-5-1"


def test_the_capability_tables_list_fable_5_2_beside_5_1() -> None:
    for table in (config.EFFORT_CAPABLE, config.ADAPTIVE_THINKING_CAPABLE):
        assert table["claude-fable-5-2"] is True
        assert table["claude-fable-5-1"] is True
    assert config.model_family(FABLE_5_2) == "claude-fable-5-2"
    assert config.effort_capable(FABLE_5_2)
    assert config.adaptive_thinking_capable(FABLE_5_2)
    # No output ceiling is listed for either Fable: neither is clamped below the role's 80,000.
    assert config.max_output_tokens(FABLE_5_2) is None
    assert config.max_output_tokens(FABLE_5_1) is None


def test_the_product_card_of_fable_5_2_is_the_published_one() -> None:
    card = card_for(FABLE_5_2)
    assert card is pricing.CARDS["claude-fable-5-2"]
    assert card is pricing.FABLE_5_2_BEDROCK_CARD
    assert card == Card(8.80, 44.00, 0.22, 11.00)
    assert card_for("claude-fable-5-2") is card
    # The cross-region rate is a card the product does not carry.
    assert card_for("global.anthropic.claude-fable-5-2") is None


def test_the_harness_cards_of_fable_5_2_are_the_published_ones() -> None:
    card = rate_card_for(FABLE_5_2)
    assert card is BEDROCK_US_EAST_1_RATES["claude-fable-5-2"]
    assert (card.input_usd_per_mtok, card.output_usd_per_mtok) == (8.80, 44.00)
    assert card.cache_read_usd_per_mtok == pytest.approx(0.22)
    assert card.cache_write_5m_usd_per_mtok == pytest.approx(11.00)
    assert card.cache_write_1h_usd_per_mtok == pytest.approx(17.60)

    cross = rate_card_for("global.anthropic.claude-fable-5-2")
    assert cross is BEDROCK_GLOBAL_RATES["claude-fable-5-2"]
    assert (cross.input_usd_per_mtok, cross.output_usd_per_mtok) == (8.00, 40.00)
    assert cross.cache_read_usd_per_mtok == pytest.approx(0.20)
    assert cross.cache_write_5m_usd_per_mtok == pytest.approx(10.00)
    assert cross.cache_write_1h_usd_per_mtok == pytest.approx(16.00)


def test_the_product_card_equals_the_harness_card() -> None:
    product, harness = (
        pricing.CARDS["claude-fable-5-2"],
        BEDROCK_US_EAST_1_RATES["claude-fable-5-2"],
    )
    assert product.input_usd_per_mtok == harness.input_usd_per_mtok
    assert product.output_usd_per_mtok == harness.output_usd_per_mtok
    assert product.cache_read_usd_per_mtok == pytest.approx(harness.cache_read_usd_per_mtok)
    assert product.cache_write_usd_per_mtok == pytest.approx(harness.cache_write_5m_usd_per_mtok)


def test_the_price_list_product_name_of_fable_5_2() -> None:
    assert (
        bedrock_pricing.SERVICE_NAMES["claude-fable-5-2"]
        == "Claude Fable 5.2 (Amazon Bedrock Edition)"
    )
    assert (
        bedrock_pricing.SERVICE_NAMES["claude-fable-5-1"]
        == "Claude Fable 5.1 (Amazon Bedrock Edition)"
    )
    assert bedrock_pricing.family_words("claude-fable-5-2") == ("Claude", "Fable", "5.2")


def test_the_5_1_cards_are_kept_and_a_recorded_usage_prices_as_before() -> None:
    """A recorded 5.1 run is re-rendered with the 5.1 card: same figures, and not the 5.2 ones."""
    usage = {
        "inputTokens": 1_000_000,
        "outputTokens": 1_000_000,
        "cacheReadInputTokens": 1_000_000,
        "cacheWriteInputTokens": 1_000_000,
    }
    old = card_for(FABLE_5_1)
    assert old is pricing.FABLE_5_1_BEDROCK_CARD == Card(11.00, 55.00, 0.275, 13.75)
    assert cost_usd(usage, old) == pytest.approx(80.025)
    new = card_for(FABLE_5_2)
    assert new is not None
    assert cost_usd(usage, new) == pytest.approx(64.02)

    harness_old = rate_card_for(FABLE_5_1)
    assert harness_old is BEDROCK_US_EAST_1_RATES["claude-fable-5-1"]
    assert (harness_old.input_usd_per_mtok, harness_old.output_usd_per_mtok) == (11.00, 55.00)
    assert harness_old.cache_read_usd_per_mtok == pytest.approx(0.275)
    cross_old = rate_card_for("global.anthropic.claude-fable-5-1")
    assert cross_old is BEDROCK_GLOBAL_RATES["claude-fable-5-1"]
    assert (cross_old.input_usd_per_mtok, cross_old.output_usd_per_mtok) == (10.00, 50.00)
