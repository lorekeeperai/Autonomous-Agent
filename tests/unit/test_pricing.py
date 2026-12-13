"""`autonomous_agent/pricing.py`.

The product carries one rate card so `status.md` can price each role's tokens without importing the
harness (layering: the images carry the product alone). The harness keeps its own `RateCard`; this
file pins the two equal. The test may import the harness; the pricing module may not import the
benchmark package (`test_the_product_never_imports_the_benchmark`).
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from autonomous_agent import pricing
from autonomous_agent.config import ROLE_MODEL_DEFAULTS
from autonomous_agent.harness.accounting import BEDROCK_US_EAST_1_RATES
from autonomous_agent.pricing import CARDS, FABLE_5_1_BEDROCK_CARD, Card, card_for, cost_usd

#: The cards the product carries: Price List API, us-east-1 in-region.
FOUR_CARDS = {
    "claude-fable-5-2": Card(8.80, 44.00, 0.22, 11.00),
    "claude-fable-5-1": Card(11.00, 55.00, 0.275, 13.75),
    "claude-opus-5-5": Card(4.40, 22.00, 0.22, 5.50),
    "claude-sonnet-5": Card(2.20, 11.00, 0.22, 2.75),
    "claude-haiku-4-5": Card(1.10, 5.50, 0.11, 1.375),
}


def test_the_product_card_equals_the_harness_card() -> None:
    """Field by field, each figure the way the harness derives it: the harness card carries input and
    output, pins cache read through its override and derives the 5-minute cache write at 1.25x input.
    """
    harness = BEDROCK_US_EAST_1_RATES["claude-fable-5-1"]
    assert FABLE_5_1_BEDROCK_CARD.input_usd_per_mtok == harness.input_usd_per_mtok
    assert FABLE_5_1_BEDROCK_CARD.output_usd_per_mtok == harness.output_usd_per_mtok
    assert FABLE_5_1_BEDROCK_CARD.cache_read_usd_per_mtok == harness.cache_read_usd_per_mtok
    assert FABLE_5_1_BEDROCK_CARD.cache_write_usd_per_mtok == harness.cache_write_5m_usd_per_mtok
    assert FABLE_5_1_BEDROCK_CARD == Card(11.00, 55.00, 0.275, 13.75)
    assert CARDS["claude-fable-5-1"] is FABLE_5_1_BEDROCK_CARD


@pytest.mark.parametrize("name", sorted(FOUR_CARDS))
def test_every_product_card_equals_the_harness_card(name: str) -> None:
    """The pin covers every card, each figure as the harness derives it."""
    product, harness = CARDS[name], BEDROCK_US_EAST_1_RATES[name]
    assert product == FOUR_CARDS[name]
    assert product.input_usd_per_mtok == harness.input_usd_per_mtok
    assert product.output_usd_per_mtok == harness.output_usd_per_mtok
    assert product.cache_read_usd_per_mtok == pytest.approx(harness.cache_read_usd_per_mtok)
    assert product.cache_write_usd_per_mtok == pytest.approx(harness.cache_write_5m_usd_per_mtok)
    assert set(CARDS) == set(FOUR_CARDS)


def test_every_role_default_has_a_card() -> None:
    """Each `ROLE_MODEL_DEFAULTS` id finds its card; the Haiku id - it carries a dated version stamp -
    finds its own, and the Sonnet 5, Opus 5.5 and Fable 5.1 ids find theirs."""
    for role, model_id in ROLE_MODEL_DEFAULTS.items():
        assert card_for(model_id) is CARDS["claude-fable-5-2"], role
    assert card_for("us.anthropic.claude-fable-5-1") is FABLE_5_1_BEDROCK_CARD
    assert card_for("us.anthropic.claude-haiku-4-5-20251001-v1:0") is CARDS["claude-haiku-4-5"]
    assert card_for("us.anthropic.claude-sonnet-5") is CARDS["claude-sonnet-5"]
    assert card_for("us.anthropic.claude-opus-5-5") is CARDS["claude-opus-5-5"]


def test_mixed_model_run_prices_every_role() -> None:
    """A run on a mixed set of role models prices each role at its own card; no role reads `n/a`.
    The mix is named here (Sonnet 5 / Opus 5.5 / Sonnet 5); the defaults price at Fable's card."""
    usage = {
        "inputTokens": 1_000_000,
        "outputTokens": 1_000_000,
        "cacheReadInputTokens": 1_000_000,
        "cacheWriteInputTokens": 1_000_000,
    }
    by_role = {}
    mix = {
        "business": "us.anthropic.claude-sonnet-5",
        "architect_design": "us.anthropic.claude-opus-5-5",
        "developer": "us.anthropic.claude-sonnet-5",
    }
    for role, model_id in mix.items():
        card = card_for(model_id)
        assert card is not None, role
        by_role[role] = cost_usd(usage, card)
    # Business is on Sonnet 5's card.
    assert by_role["business"] == pytest.approx(2.20 + 11.00 + 0.22 + 2.75)
    assert by_role["architect_design"] == pytest.approx(4.40 + 22.00 + 0.22 + 5.50)
    assert by_role["developer"] == pytest.approx(2.20 + 11.00 + 0.22 + 2.75)
    assert sum(by_role.values()) == pytest.approx(16.17 + 32.12 + 16.17)
    # The Haiku card still prices a Haiku run.
    haiku = card_for("us.anthropic.claude-haiku-4-5-20251001-v1:0")
    assert haiku is not None
    assert cost_usd(usage, haiku) == pytest.approx(1.10 + 5.50 + 0.11 + 1.375)
    # The defaults: every role at Fable 5.2's card.
    for role, model_id in ROLE_MODEL_DEFAULTS.items():
        card = card_for(model_id)
        assert card is not None, role
        assert cost_usd(usage, card) == pytest.approx(8.80 + 44.00 + 0.22 + 11.00), role
    # A run recorded on Fable 5.1 still prices at Fable 5.1's card.
    recorded = card_for("us.anthropic.claude-fable-5-1")
    assert recorded is not None
    assert cost_usd(usage, recorded) == pytest.approx(11.00 + 55.00 + 0.275 + 13.75)


@pytest.mark.parametrize(
    "model_id",
    [
        "claude-fable-5-1",
        "us.anthropic.claude-fable-5-1",
        "US.Anthropic.Claude-Fable-5-1 ",
        "anthropic.claude-fable-5-1-20260901-v1:0",
        "us.anthropic.claude-fable-5-1-20260901-v1:0",
        "claude-fable-5-1[1m]",
    ],
)
def test_card_for_strips_the_bedrock_prefixes_and_version_stamp(model_id: str) -> None:
    assert card_for(model_id) is FABLE_5_1_BEDROCK_CARD


@pytest.mark.parametrize(
    "model_id",
    [
        "",
        "claude-opus-5",
        # Sonnet 5 has a card; Sonnet 4.6 is one the product lacks.
        "us.anthropic.claude-sonnet-4-6-20260301-v1:0",
        # The in-region card is the only one the product carries; a Global id is priced differently
        # (10.00 / 50.00 / 0.25 in the harness) and `None` is the honest answer rather than a wrong figure.
        "global.anthropic.claude-fable-5-1",
        "claude-fable-5-1-v2",
    ],
)
def test_card_for_returns_none_for_an_unknown_or_global_id(model_id: str) -> None:
    assert card_for(model_id) is None


def test_cost_usd_prices_the_four_counters() -> None:
    """One million of each Strands counter costs the four card figures summed."""
    usage = {
        "inputTokens": 1_000_000,
        "outputTokens": 1_000_000,
        "cacheReadInputTokens": 1_000_000,
        "cacheWriteInputTokens": 1_000_000,
    }
    assert cost_usd(usage, FABLE_5_1_BEDROCK_CARD) == pytest.approx(11 + 55 + 0.275 + 13.75)
    assert cost_usd({"inputTokens": 500_000}, FABLE_5_1_BEDROCK_CARD) == pytest.approx(5.5)
    assert cost_usd({}, FABLE_5_1_BEDROCK_CARD) == 0.0
    # Strands' `totalTokens` is a sum of the others and must not be priced a second time.
    assert cost_usd({"totalTokens": 1_000_000}, FABLE_5_1_BEDROCK_CARD) == 0.0


def test_the_product_never_imports_the_benchmark() -> None:
    package = "bench" + "marks"
    tree = ast.parse(Path(pricing.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert not any(a.name.split(".")[0] == package for a in node.names)
        if isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] != package
