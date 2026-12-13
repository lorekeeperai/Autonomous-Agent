"""The product's rate cards, so `status.md` can price each role's tokens.

The harness has its own `autonomous_agent.harness.accounting.RateCard` and the richer registry behind it
(per-region tables, fetched cards, 1-hour writes); this module holds the cards the **product**
needs - Bedrock `us-east-1` in-region - and nothing more, because the product never imports the
harness (the arm and role images carry the product alone) and the product writes the dollars of
`status.md`. The two homes carry equal figures.

Figures per million tokens, as input / output / cache read / cache write: Claude Fable 5.1
$11.00 / $55.00 / $0.275 / $13.75; Claude Fable 5.2 $8.80 / $44.00 / $0.22 / $11.00; Opus 5.5
$4.40 / $22.00 / $0.22 / $5.50; Sonnet 5 $2.20 / $11.00 / $0.22 / $2.75; Haiku 4.5 $1.10 / $5.50 /
$0.11 / $1.375. The cards are read from `[pricing.<name>]` of the project file. A recorded run is
re-rendered with the card of the model it ran on, so every card stays.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

from autonomous_agent import project_config


@dataclass(frozen=True)
class Card:
    """One model's rates in USD per million tokens, the four dimensions Strands reports."""

    input_usd_per_mtok: float
    output_usd_per_mtok: float
    cache_read_usd_per_mtok: float
    cache_write_usd_per_mtok: float


def _card(name: str) -> Card:
    """The card the project file carries under `[pricing.<name>]` (USD per million tokens)."""
    rates = project_config.default(("pricing", name))
    return Card(
        float(rates["input"]),
        float(rates["output"]),
        float(rates["cache_read"]),
        float(rates["cache_write"]),
    )


#: Claude Fable 5.1, Bedrock `us-east-1` in-region. Equal to the harness card by test.
FABLE_5_1_BEDROCK_CARD = _card("claude-fable-5-1")

#: Claude Fable 5.2, Bedrock `us-east-1` in-region: 8.80 / 44.00 / cache read 0.22 (0.025x input,
#: as 5.1) / cache write 11.00.
FABLE_5_2_BEDROCK_CARD = _card("claude-fable-5-2")

#: The role defaults' cards, Bedrock `us-east-1` in-region.
OPUS_5_5_BEDROCK_CARD = _card("claude-opus-5-5")
SONNET_5_BEDROCK_CARD = _card("claude-sonnet-5")
HAIKU_4_5_BEDROCK_CARD = _card("claude-haiku-4-5")

#: Cards by canonical model name (`card_for` normalises an id to this key).
_NAMED_CARDS: Mapping[str, Card] = {
    "claude-fable-5-2": FABLE_5_2_BEDROCK_CARD,
    "claude-fable-5-1": FABLE_5_1_BEDROCK_CARD,
    "claude-opus-5-5": OPUS_5_5_BEDROCK_CARD,
    "claude-sonnet-5": SONNET_5_BEDROCK_CARD,
    "claude-haiku-4-5": HAIKU_4_5_BEDROCK_CARD,
}
CARDS: Mapping[str, Card] = {
    name: _NAMED_CARDS.get(name) or _card(name) for name in project_config.default("pricing")
}

#: Strands usage key -> the card figure that prices it. `totalTokens` is a sum of the others and is
#: deliberately absent, so it is never priced a second time.
_PRICED_KEYS: tuple[tuple[str, str], ...] = (
    ("inputTokens", "input_usd_per_mtok"),
    ("outputTokens", "output_usd_per_mtok"),
    ("cacheReadInputTokens", "cache_read_usd_per_mtok"),
    ("cacheWriteInputTokens", "cache_write_usd_per_mtok"),
)

_GEO_PREFIXES = ("us.", "eu.", "apac.", "us-gov.")
_VERSION_STAMP = re.compile(r"-\d{8}-v\d+(?::\d+)?$")
_CONTEXT_TIERS = frozenset({"1m"})


def card_for(model_id: str) -> Card | None:
    """The card for a Bedrock model id, or `None` when no card is carried for it.

    The same small normalisation `autonomous_agent.harness.accounting.canonical_model_name` applies, reimplemented
    because the product does not import the harness: lower-cased, a geo prefix (`us.`, `eu.`, `apac.`,
    `us-gov.`) and the `anthropic.` vendor segment stripped, a trailing `[1m]` context tier dropped,
    and a trailing dated version stamp (`-20260901-v1:0`) removed - so `us.anthropic.claude-fable-5-1`
    and `claude-fable-5-1` find the same card. A `global.` id returns `None`: the cross-region rate is
    a different card the product does not carry, and `None` renders `n/a` where a wrong figure would
    read as a measurement. A bare `-v2` is not a version stamp and is not stripped, for the same reason.
    """
    name = model_id.strip().lower()
    if not name or name.startswith("global."):
        return None
    for prefix in _GEO_PREFIXES:
        if name.startswith(prefix):
            name = name[len(prefix) :]
            break
    name = name.removeprefix("anthropic.")
    if name.endswith("]"):
        head, _, tier = name[:-1].rpartition("[")
        if head and tier in _CONTEXT_TIERS:
            name = head
    name = _VERSION_STAMP.sub("", name)
    return CARDS.get(name)


def cost_usd(usage: Mapping[str, int], card: Card) -> float:
    """Price a Strands usage map (`inputTokens`, `outputTokens`, `cacheReadInputTokens`,
    `cacheWriteInputTokens`) at `card`. A key that is absent costs nothing; a key the card does not
    price (`totalTokens`, or one Strands has not added yet) is ignored rather than guessed at."""
    total = 0.0
    for key, figure in _PRICED_KEYS:
        count = usage.get(key, 0)
        if count:
            rate: float = getattr(card, figure)
            total += count / 1_000_000 * rate
    return total
