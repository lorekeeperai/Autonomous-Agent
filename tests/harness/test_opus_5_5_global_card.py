"""Opus 5.5 Global card.

The published Global column (Price List API, us-east-1): input 4.00, output 20.00,
cache read 0.20 (0.05x input), 5-minute write 5.00, 1-hour write 8.00 per million. Offline: no
AWS call; the structural rule `test_bedrock_pricing.py` applies against the live price list is
restated here over the static tables.
"""

from __future__ import annotations

import math

from autonomous_agent.harness.accounting import (
    BEDROCK_GLOBAL_RATES,
    BEDROCK_US_EAST_1_RATES,
    CACHE_READ_MULTIPLIER,
    RateCard,
    rate_card_for,
)


def _read_ratio(card: RateCard) -> float:
    return card.cache_read_usd_per_mtok / card.input_usd_per_mtok


def test_global_opus_5_5_prices_at_the_global_card() -> None:
    card = rate_card_for("global.anthropic.claude-opus-5-5")
    assert card is not None
    assert card is BEDROCK_GLOBAL_RATES["claude-opus-5-5"]
    assert card.input_usd_per_mtok == 4.00
    assert card.output_usd_per_mtok == 20.00
    assert math.isclose(card.cache_read_usd_per_mtok, 0.20)
    assert math.isclose(card.cache_write_5m_usd_per_mtok, 5.00)
    assert math.isclose(card.cache_write_1h_usd_per_mtok, 8.00)
    assert math.isclose(_read_ratio(card), 0.05)
    # the in-region id still prices in-region
    assert (
        rate_card_for("us.anthropic.claude-opus-5-5") is BEDROCK_US_EAST_1_RATES["claude-opus-5-5"]
    )


def test_exit_criteria_opus_5_5_global_card() -> None:
    """Every in-region card whose read is not the shared 0.1x has a Global card at the same ratio."""
    problems: list[str] = []
    for name, card in BEDROCK_US_EAST_1_RATES.items():
        ratio = _read_ratio(card)
        if math.isclose(ratio, CACHE_READ_MULTIPLIER):
            continue
        global_card = BEDROCK_GLOBAL_RATES.get(name)
        if global_card is None:
            problems.append(f"{name}: in-region read {ratio:.6f}x, no Global card")
        elif not math.isclose(_read_ratio(global_card), ratio):
            problems.append(
                f"{name}: Global read {_read_ratio(global_card):.6f}x, in-region {ratio:.6f}x"
            )
    assert problems == []
