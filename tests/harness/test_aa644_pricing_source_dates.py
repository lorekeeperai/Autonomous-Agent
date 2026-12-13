"""The static table's source label carries each card's own date.

A card carries the date it was read on - from the static tables or from the Price List API - and
`rate_source_for` names it.
"""

from __future__ import annotations

from autonomous_agent.harness.abx_harness import _bedrock_priced
from autonomous_agent.harness.accounting import (
    BEDROCK_GLOBAL_RATES,
    BEDROCK_US_EAST_1_RATES,
    STATIC_TABLE_SOURCE,
    RateCard,
    Usage,
    install_rate_cards,
    rate_card_for,
    rate_source_for,
    static_table_source,
)


def test_a_card_read_later_names_its_own_date() -> None:
    assert rate_source_for("us.anthropic.claude-fable-5-2") == (
        "static table (price list of 2026-11-10)"
    )
    assert rate_source_for("global.anthropic.claude-fable-5-2") == (
        "static table (price list of 2026-11-10)"
    )
    assert rate_source_for("us.anthropic.claude-opus-5-5") == (
        "static table (price list of 2026-11-07)"
    )


def test_a_card_without_a_date_and_an_unknown_model_keep_the_tables_label() -> None:
    assert STATIC_TABLE_SOURCE == "static table (price list of 2026-09-11)"
    assert rate_source_for("us.anthropic.claude-fable-5-1") == STATIC_TABLE_SOURCE
    assert rate_source_for("claude-haiku-4-5-20251001-v1:0") == STATIC_TABLE_SOURCE
    assert rate_source_for("made-up-model") == STATIC_TABLE_SOURCE
    assert static_table_source(None) == STATIC_TABLE_SOURCE
    assert static_table_source(RateCard(1.0, 2.0)) == STATIC_TABLE_SOURCE
    assert static_table_source(RateCard(1.0, 2.0, price_list_date="2027-01-02")) == (
        "static table (price list of 2027-01-02)"
    )


def test_the_date_is_not_part_of_a_cards_rates() -> None:
    """Two cards with the same rates are the same card whatever day they were read."""
    assert RateCard(1.0, 2.0, price_list_date="2027-01-02") == RateCard(1.0, 2.0)
    for table in (BEDROCK_US_EAST_1_RATES, BEDROCK_GLOBAL_RATES):
        assert table["claude-fable-5-2"].price_list_date == "2026-11-10"
        assert table["claude-fable-5-1"].price_list_date is None


def test_an_installed_card_still_names_its_own_source() -> None:
    install_rate_cards(
        {"us.anthropic.claude-fable-5-2": RateCard(8.8, 44.0)}, source="price-list-api 2026-11-10"
    )
    assert rate_source_for("us.anthropic.claude-fable-5-2") == "price-list-api 2026-11-10"
    assert rate_card_for("us.anthropic.claude-fable-5-2") == RateCard(8.8, 44.0)


def test_a_trial_priced_at_a_named_model_carries_that_cards_date() -> None:
    usage = Usage(
        input_tokens=1000,
        output_tokens=100,
        models_configured=["us.anthropic.claude-fable-5-2"],
    )
    usd, source = _bedrock_priced(usage, None, at_named_model=True)
    assert usd is not None and source == "static table (price list of 2026-11-10)"
