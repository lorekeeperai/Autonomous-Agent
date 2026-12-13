"""Re-derive `accounting.py`'s Bedrock rates from AWS's published price list.

    ./.venv/bin/python -m tests.harness.test_bedrock_pricing [--region us-east-1]
                                                                [--show-extras]

Exits 0 when every pinned constant still matches what AWS publishes, 1 otherwise,
printing a table either way.

**Why this is a runnable probe and not a pytest test.** The `test_` filename is layout
only: the module defines no test
functions, so collection imports it and runs nothing. It needs the network and fetches
~6 MB, and the harness suite has to stay offline and deterministic - a rate that AWS
changes overnight must not turn `pytest tests/harness` red on a machine with no route to
the internet. So the constants are *pinned* in `accounting.py` and *checkable* here,
which is the same split `corpus.py` uses for the pinned corpus SHA.

**Why it exists at all.** Arm X has no provider-computed cost, so every arm-X dollar in
`ABX_REPORT.md` is arithmetic over token counts. Anthropic's first-party list price
($5.00/$25.00 per MTok) is not what an arm that runs on Amazon Bedrock pays: Bedrock
prices Claude Opus 5 **10% higher in-region** ($5.50/$27.50). Pricing at list would
understate the pipeline's cost - an error in the direction that favours
the thing being measured, which is the kind worth a script.

**Why it checks a table of models and not just Opus 5.** `config.py` resolves a model
per role, so a deployment can legitimately run on `us.anthropic.claude-opus-4-8` or a
Sonnet, and `accounting.BEDROCK_US_EAST_1_RATES` pins a card per model. Every entry
in that dict is checked here, and a pinned model this script cannot locate in the
document is itself a failure - otherwise adding a rate would quietly opt it out of
verification, which is the shape of unverified number this file exists to prevent.
Models with no pinned card are still fetched and *reported*, so the numbers needed to
pin them are one command away.

What it checks, per model, in order:

1. The document is reachable and names the model at all. A region that does not carry a
   model is reported as such rather than silently yielding zero rows, because "no rows
   matched" and "the price is unchanged" must not look alike. That principle is why the
   per-model dimension-name scheme below exists at all: Opus-5-shaped names
   report ABSENT for three of the eight models below, and an
   ABSENT that means "wrong key" reads exactly like an ABSENT that means "AWS withdrew
   the dimension".
2. All ten on-demand token dimensions its scheme names are present. In `us-east-1`,
   absent is a FAILURE, distinct from MISMATCH in the output. Dimensions *outside* the
   scheme - batch, reserved throughput - are model-dependent (Opus 5 publishes batch,
   Sonnet 5 does not) and are deliberately not required, so their absence is never
   reported as one; `--show-extras` lists what was published and not checked. Outside
   `us-east-1` an absence is a note rather than a failure, because it is legitimate
   there: `us-gov-west-1` carries Opus 5 at 6.00/30.00 with **no Global column at all**.
3. Every dimension with a pinned constant equals it, to 1e-9.
4. The derived multipliers still hold (read = 0.1x input, 5-minute write = 1.25x,
   1-hour write = 2x), on the in-region *and* Global columns, for every model - pinned
   or not. A future price that breaks these ratios is a change to the *pricing model*,
   not to a price, and wants a human rather than a constant bump. **One measured
   exception, pinned rather than derived:** Claude Fable 5.1 publishes its
   cache read at 0.025x input (0.275 / 0.25), so its `RateCard` carries the rate
   explicitly and the read ratio is checked against the card's own value - the override
   is a checkable statement that the shared multiplier does not describe this model, not
   an exemption from the check.
5. In-region = 1.10x Global, which holds for all eight models measured. Note what this
   is *not*: the premium over **Anthropic's first-party list** is not uniform (Opus 5,
   Sonnet 4.6 and Haiku 4.5 are 1.10x their list price, Sonnet 5 is 0.733x of its
   $3.00/$15.00 list because AWS publishes 1.10x Anthropic's *introductory* $2.00/$10.00
   instead). `accounting.BEDROCK_IN_REGION_PREMIUM` is therefore an Opus-5 fact and must
   not be generalised across models; the AWS-internal 1.10x checked here can be.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any

from autonomous_agent.harness.accounting import (
    BEDROCK_GLOBAL_CACHE_READ_USD_PER_MTOK,
    BEDROCK_GLOBAL_CACHE_WRITE_1H_USD_PER_MTOK,
    BEDROCK_GLOBAL_CACHE_WRITE_5M_USD_PER_MTOK,
    BEDROCK_GLOBAL_INPUT_USD_PER_MTOK,
    BEDROCK_GLOBAL_OUTPUT_USD_PER_MTOK,
    BEDROCK_GLOBAL_RATES,
    BEDROCK_US_EAST_1_RATES,
    CACHE_READ_MULTIPLIER,
    CACHE_READ_USD_PER_MTOK,
    CACHE_WRITE_1H_MULTIPLIER,
    CACHE_WRITE_1H_USD_PER_MTOK,
    CACHE_WRITE_5M_MULTIPLIER,
    CACHE_WRITE_5M_USD_PER_MTOK,
    INPUT_USD_PER_MTOK,
    OUTPUT_USD_PER_MTOK,
    RateCard,
)

PRICE_LIST_URL = (
    "https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/"
    "AmazonBedrockFoundationModels/current/index.json"
)

#: The publicationDate the constants in `accounting.py` were read from. Printed rather
#: than asserted: AWS republishes this document constantly and the date moving is normal,
#: while a *rate* moving is not.
PINNED_PUBLICATION_DATE = "2026-08-14T09:45:46Z"

#: The only region `accounting.py` pins rates for. `--region` elsewhere still fetches and
#: still checks the *structure* (the multipliers), but the pinned comparisons are skipped
#: rather than run against the wrong region's numbers - a us-east-1 constant compared
#: against eu-west-1 would report MISMATCH, i.e. "AWS changed a price", for a question
#: nobody asked.
PINNED_REGION = "us-east-1"

#: Sonnet 5's pinned 2.20/11.00 is AWS republishing Anthropic's **introductory**
#: $2.00/$10.00 at 1.10x, not its $3.00/$15.00 list, and the intro window closes on this
#: date. Past it the pinned card is expected to become 3.30/16.50 - a 50% rise, and
#: until then Sonnet 5 is *cheaper* in-region than Sonnet 4.6, which inverts the usual
#: newer-is-dearer assumption. Warned about rather than asserted: the published document
#: is authoritative, so a lapsed window shows up as a MISMATCH on its own.
SONNET_5_INTRO_EXPIRY = date(2026, 8, 31)

#: Equal to 1e-9 in both directions. Rates are published to 6 decimal places at most.
TOLERANCE = 1e-9


@dataclass(frozen=True)
class Scheme:
    """The dimension names one model's rates are published under.

    **AWS files Claude models under three mutually incompatible naming schemes**, which is
    the trap this class exists to close (as published at
    `PINNED_PUBLICATION_DATE`):

    * ``Standard`` / ``Standard, Global`` - Opus 4.7, Opus 4.8, Opus 5, Sonnet 5,
      Fable 5, and Mythos 5 - which is **not** in `MODELS` because it publishes the
      in-region five and no Global column at all in us-east-1, so adding it would need a
      Global-less variant of this scheme rather than a row.
    * ``Regional`` / ``Global`` - Opus 4.5, Opus 4.6, Sonnet 4.5, Haiku 4.5.
    * ``Regional CRIS`` / ``Global`` - Sonnet 4.6, alone among current models.

    They are not related by a suffix swap. The ``Standard`` scheme spells the token
    dimensions ``"Million Input Tokens Standard"`` but ``"Cache Read Tokens -
    Standard"``, and its Global column drops the ``Million`` prefix entirely
    (``"Input Tokens - Standard, Global"``) - so even within one scheme the names are
    inconsistent, and every one of the ten is written out rather than derived.

    **A dimension's name is also a fact about the region, not only the model**, which is
    why each entry is a tuple of accepted spellings with us-east-1's first. Measured
    across all 35 regions: ``"Million Input Tokens Standard"`` occurs in **us-east-1 and
    nowhere else** - 19 other regions spell the identical dimension ``"Input Tokens -
    Standard"`` - and the ``Regional`` family has a third spelling again
    (``"Input Token Count"``, ``"Cache Write 1h Input Token Count"``,
    ``"... (Global)"``) that never appears in us-east-1. No (model, region) pair
    publishes two spellings of one dimension, so first-match-wins is unambiguous.
    """

    label: str
    names: dict[str, tuple[str, ...]]

    def resolve(self, key: str, published: dict[str, float]) -> tuple[str, float | None]:
        """`(name it was published under, rate)`, or `(us-east-1 spelling, None)` if absent.

        Returning the us-east-1 spelling on a miss is deliberate: that is the name the
        pinned constants were read under, so it is the name an ABSENT line should show.
        """
        candidates = self.names[key]
        for name in candidates:
            if name in published:
                return name, published[name]
        return candidates[0], None


#: Every key a `Scheme` must name. In-region first, then the cross-region Global column.
DIMENSIONS = (
    "input",
    "output",
    "cache_read",
    "cache_write_5m",
    "cache_write_1h",
    "global_input",
    "global_output",
    "global_cache_read",
    "global_cache_write_5m",
    "global_cache_write_1h",
)

STANDARD = Scheme(
    "Standard",
    {
        # The second spelling of input/output is what the other 19 regions use; the cache
        # dimensions are spelled identically everywhere and so carry no alias.
        "input": ("Million Input Tokens Standard", "Input Tokens - Standard"),
        "output": ("Million Response Tokens Standard", "Output Tokens - Standard"),
        "cache_read": ("Cache Read Tokens - Standard",),
        "cache_write_5m": ("Cache Write Tokens - Standard",),
        "cache_write_1h": ("Cache Write Tokens (1h TTL) - Standard",),
        "global_input": ("Input Tokens - Standard, Global",),
        "global_output": ("Output Tokens - Standard, Global",),
        "global_cache_read": ("Cache Read Tokens - Standard, Global",),
        "global_cache_write_5m": ("Cache Write Tokens - Standard, Global",),
        "global_cache_write_1h": ("Cache Write Tokens (1h TTL) - Standard, Global",),
    },
)


def _regional_scheme(qualifier: str) -> Scheme:
    """The `Regional` family, whose only variation is the in-region qualifier.

    `Regional` and `Regional CRIS` are otherwise identical, including a Global column
    that is spelled the same for both, so they share a builder. `Standard` does not -
    see `Scheme`.

    The `... Token Count` aliases are the spelling used in regions that do not publish the
    `Million ...` names (e.g. `ap-southeast-6`). They carry no `Regional`/`CRIS`
    qualifier at all, so the two schemes' aliases collide - harmless, because a given
    model belongs to exactly one of them.
    """
    return Scheme(
        qualifier,
        {
            "input": (f"Million Input Tokens {qualifier}", "Input Token Count"),
            "output": (f"Million Response Tokens {qualifier}", "Output Token Count"),
            "cache_read": (
                f"Million Cache Read Input Tokens {qualifier}",
                "Cache Read Input Token Count",
            ),
            "cache_write_5m": (
                f"Million Cache Write Input Tokens {qualifier}",
                "Cache Write Input Token Count",
            ),
            "cache_write_1h": (
                f"Million 1 hour Cache Write Input Tokens {qualifier}",
                "Cache Write 1h Input Token Count",
            ),
            "global_input": ("Million Input Tokens Global", "Input Token Count (Global)"),
            "global_output": ("Million Response Tokens Global", "Output Token Count (Global)"),
            "global_cache_read": (
                "Million Cache Read Input Tokens Global",
                "Cache Read Input Token Count (Global)",
            ),
            "global_cache_write_5m": (
                "Million Cache Write Input Tokens Global",
                "Cache Write Input Token Count (Global)",
            ),
            "global_cache_write_1h": (
                "Million 1 hour Cache Write Input Tokens Global",
                "Cache Write 1h Input Token Count (Global)",
            ),
        },
    )


REGIONAL = _regional_scheme("Regional")
REGIONAL_CRIS = _regional_scheme("Regional CRIS")


@dataclass(frozen=True)
class ModelCheck:
    """One row of the model table: what to look for, and under which names."""

    #: The key `accounting.rate_card_for` normalises a Bedrock model id down to. Used to
    #: look the pinned card up, so a typo here reads as "unpinned" rather than as a match.
    canonical: str
    #: `products[*].attributes.servicename`, matched as a prefix rather than in full so
    #: "Claude Opus 5 (Amazon Bedrock Edition)" matches while a future "Claude Opus 5.1"
    #: does not - a silent match on the wrong model is the failure mode this whole script
    #: exists to prevent. Compared with `str.startswith`, so `.` is literal: a regex `.`
    #: would let "Claude Opus 4.8" match a hypothetical "Claude Opus 428".
    servicename_prefix: str
    scheme: Scheme


#: Checked in this order. The four unpinned entries are the models this pipeline can be
#: configured onto but has no rate card for yet (present in us-east-1);
#: they are reported so that pinning them needs no second tool.
MODELS: tuple[ModelCheck, ...] = (
    ModelCheck("claude-opus-5", "Claude Opus 5 (", STANDARD),
    # Its cache read is 0.05x input - the card's override, see
    # `_read_multipliers_for`. "Claude Opus 5 (" above does not match it: the prefix ends in " (".
    ModelCheck("claude-opus-5-5", "Claude Opus 5.5 (", STANDARD),
    ModelCheck("claude-opus-4-8", "Claude Opus 4.8 (", STANDARD),
    ModelCheck("claude-opus-4-7", "Claude Opus 4.7 (", STANDARD),
    ModelCheck("claude-opus-4-6", "Claude Opus 4.6 (", REGIONAL),
    ModelCheck("claude-fable-5", "Claude Fable 5 (", STANDARD),
    # Published under the dash spelling only ("Input Tokens - Standard"), which `STANDARD`
    # already lists as the second alias of input/output; the cache names are identical. Its
    # cache read is 0.025x input - see `_read_multipliers_for`.
    ModelCheck("claude-fable-5-1", "Claude Fable 5.1 (", STANDARD),
    # Published under the same dash spelling as 5.1, cache read 0.025x input as well (the card's
    # override).
    ModelCheck("claude-fable-5-2", "Claude Fable 5.2 (", STANDARD),
    ModelCheck("claude-sonnet-5", "Claude Sonnet 5 (", STANDARD),
    ModelCheck("claude-sonnet-4-6", "Claude Sonnet 4.6 (", REGIONAL_CRIS),
    ModelCheck("claude-haiku-4-5", "Claude Haiku 4.5 (", REGIONAL),
)

#: Claude Opus 5's dimensions against the **named module constants**, which is a stronger
#: check than its `RateCard`: `accounting.py` states these as ten independent literals and
#: derives nothing, so this is the one model whose every dimension - including both Global
#: cache-write rates, which nothing else pins - is compared against a constant some other
#: code path actually prices with. `_pinned_for` additionally cross-checks the card
#: against them, because `RateCard(5.50, 27.50)` re-states two of these literals and a
#: half-finished edit to one of the two is otherwise invisible.
OPUS_5_CONSTANTS: dict[str, tuple[str, float]] = {
    "input": ("INPUT_USD_PER_MTOK", INPUT_USD_PER_MTOK),
    "output": ("OUTPUT_USD_PER_MTOK", OUTPUT_USD_PER_MTOK),
    "cache_read": ("CACHE_READ_USD_PER_MTOK", CACHE_READ_USD_PER_MTOK),
    "cache_write_5m": ("CACHE_WRITE_5M_USD_PER_MTOK", CACHE_WRITE_5M_USD_PER_MTOK),
    "cache_write_1h": ("CACHE_WRITE_1H_USD_PER_MTOK", CACHE_WRITE_1H_USD_PER_MTOK),
    "global_input": ("BEDROCK_GLOBAL_INPUT_USD_PER_MTOK", BEDROCK_GLOBAL_INPUT_USD_PER_MTOK),
    "global_output": ("BEDROCK_GLOBAL_OUTPUT_USD_PER_MTOK", BEDROCK_GLOBAL_OUTPUT_USD_PER_MTOK),
    "global_cache_read": (
        "BEDROCK_GLOBAL_CACHE_READ_USD_PER_MTOK",
        BEDROCK_GLOBAL_CACHE_READ_USD_PER_MTOK,
    ),
    "global_cache_write_5m": (
        "BEDROCK_GLOBAL_CACHE_WRITE_5M_USD_PER_MTOK",
        BEDROCK_GLOBAL_CACHE_WRITE_5M_USD_PER_MTOK,
    ),
    "global_cache_write_1h": (
        "BEDROCK_GLOBAL_CACHE_WRITE_1H_USD_PER_MTOK",
        BEDROCK_GLOBAL_CACHE_WRITE_1H_USD_PER_MTOK,
    ),
}


def _card_expectations(canonical: str, card: RateCard) -> dict[str, tuple[str, float]]:
    """The five in-region dimensions a `RateCard` pins.

    The cache three are `RateCard` *properties*, i.e. input x the shared multipliers, so
    comparing them against the published document tests two things at once: the anchor
    rate, and the claim in `RateCard`'s docstring that AWS derives cache from each
    model's own input rate at the same three ratios for every model. Nothing pins a
    Global column except Opus 5.
    """
    key = f"RATES[{canonical}]"
    return {
        "input": (f"{key}.input", card.input_usd_per_mtok),
        "output": (f"{key}.output", card.output_usd_per_mtok),
        "cache_read": (f"{key}.cache_read", card.cache_read_usd_per_mtok),
        "cache_write_5m": (f"{key}.cache_write_5m", card.cache_write_5m_usd_per_mtok),
        "cache_write_1h": (f"{key}.cache_write_1h", card.cache_write_1h_usd_per_mtok),
    }


def _pinned_for(canonical: str) -> tuple[dict[str, tuple[str, float]], list[str]]:
    """`({dimension key: (source, expected USD)}, [internal inconsistencies])`.

    The second element reports `accounting.py` disagreeing with *itself* - a `RateCard`
    whose literals have drifted from the named constants for the same model - which is a
    repair to make before any AWS number is consulted.
    """
    card = BEDROCK_US_EAST_1_RATES.get(canonical)
    if canonical == "claude-opus-5":
        problems = []
        if card is None:
            problems.append(f"BEDROCK_US_EAST_1_RATES has no {canonical!r} entry")
        else:
            for label, pinned, from_card in (
                ("INPUT_USD_PER_MTOK", INPUT_USD_PER_MTOK, card.input_usd_per_mtok),
                ("OUTPUT_USD_PER_MTOK", OUTPUT_USD_PER_MTOK, card.output_usd_per_mtok),
                ("CACHE_READ_USD_PER_MTOK", CACHE_READ_USD_PER_MTOK, card.cache_read_usd_per_mtok),
                (
                    "CACHE_WRITE_5M_USD_PER_MTOK",
                    CACHE_WRITE_5M_USD_PER_MTOK,
                    card.cache_write_5m_usd_per_mtok,
                ),
                (
                    "CACHE_WRITE_1H_USD_PER_MTOK",
                    CACHE_WRITE_1H_USD_PER_MTOK,
                    card.cache_write_1h_usd_per_mtok,
                ),
            ):
                if abs(pinned - from_card) > TOLERANCE:
                    problems.append(
                        f"RATES[{canonical}] gives {from_card:.6f} where {label} is {pinned:.6f}"
                    )
        return dict(OPUS_5_CONSTANTS), problems
    if card is not None:
        return _card_expectations(canonical, card), []
    return {}, []


def published_rates(
    region: str, document: dict[str, Any], servicename_prefix: str
) -> dict[str, float]:
    """`{dimension description: USD per 1M tokens}` for one model in `region`.

    The model name lives in `attributes.servicename`, not in `usagetype` - the usagetypes
    are opaque marketplace strings like `USE1-MP:USE1_cache_write_tokens_1h_standard-Units`
    that identify the *dimension* but not the model, so filtering on them finds nothing.

    A later SKU overwriting an earlier one would hide a conflict, so it is worth recording
    that there are none to hide: measured across all eight models in `MODELS`, us-east-1
    publishes exactly one price per dimension name (14/10/10/22/10/10/22/22 SKUs, and the
    same count of distinct dimension names in each case).
    """
    products: dict[str, Any] = document["products"]
    terms: dict[str, Any] = document["terms"]["OnDemand"]
    out: dict[str, float] = {}
    for sku, product in products.items():
        attributes = product["attributes"]
        if attributes.get("regionCode") != region:
            continue
        if not attributes.get("servicename", "").startswith(servicename_prefix):
            continue
        for offer in terms.get(sku, {}).values():
            for dimension in offer["priceDimensions"].values():
                # "AWS Marketplace software usage|us-east-1|Cache Read Tokens - Standard"
                name = dimension["description"].split("|")[-1].strip()
                out[name] = float(dimension["pricePerUnit"]["USD"])
    return out


@dataclass
class Tally:
    """What the run is going to exit on, and the counts the summary prints."""

    matched: int = 0
    mismatched: int = 0
    absent: int = 0
    reported: int = 0
    structure_failed: int = 0
    models_checked: int = 0
    models_absent: int = 0
    #: Absences and uncheckable ratios seen outside `PINNED_REGION`, where they are legal.
    notes: int = 0
    #: One human-readable line per failure, printed at the end. The counters say how many;
    #: this says which, so a run that exits 1 does not need re-reading from the top.
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def _read_multipliers_for(canonical: str) -> dict[str, float]:
    """The cache-read ratio each column is expected to show for `canonical`.

    `CACHE_READ_MULTIPLIER` (0.1x) unless the model's pinned card carries an explicit read
    rate, in which case the card's own ratio - Fable 5.1 publishes 0.025x on both columns.
    An unpinned model is held to the shared multiplier, so a new model with a
    different ratio is reported as a structural MISMATCH until someone pins it deliberately.
    """
    out: dict[str, float] = {}
    for prefix, table in (("", BEDROCK_US_EAST_1_RATES), ("global_", BEDROCK_GLOBAL_RATES)):
        card = table.get(canonical)
        if card is not None and card.cache_read_usd_per_mtok_override is not None:
            out[prefix] = card.cache_read_usd_per_mtok / card.input_usd_per_mtok
        else:
            out[prefix] = CACHE_READ_MULTIPLIER
    return out


def _check_multipliers(
    published: dict[str, float],
    scheme: Scheme,
    tally: Tally,
    model: str,
    strict: bool,
    read_multipliers: dict[str, float] | None = None,
) -> None:
    """The pricing *structure*: cache rates as ratios of the same column's input rate.

    Checked separately from the rates, and for unpinned models too, because a broken ratio
    means the multipliers in `accounting.py` have stopped describing reality - and since
    `RateCard` *derives* its cache rates from them, that silently misprices every model in
    the table at once. It is a different repair from bumping a number. `read_multipliers`
    (per column prefix, from `_read_multipliers_for`) lets a card with an explicit read rate
    be checked against its own ratio.

    The in-region/Global ratio goes here as well. It is 1.10x for all eight models
    measured, which is what makes `RateCard`'s single in-region anchor sufficient - and it
    is emphatically not the same 1.10x as the premium over Anthropic's first-party list,
    which Sonnet 5 breaks. See the module docstring.
    """
    reads = read_multipliers or {"": CACHE_READ_MULTIPLIER, "global_": CACHE_READ_MULTIPLIER}
    for column, prefix in (("in-region", ""), ("Global", "global_")):
        base = scheme.resolve(f"{prefix}input", published)[1]
        line = f"    {column:9s} cache ratios:"
        for key, expected, label in (
            ("cache_read", reads.get(prefix, CACHE_READ_MULTIPLIER), "read"),
            ("cache_write_5m", CACHE_WRITE_5M_MULTIPLIER, "write 5m"),
            ("cache_write_1h", CACHE_WRITE_1H_MULTIPLIER, "write 1h"),
        ):
            value = scheme.resolve(f"{prefix}{key}", published)[1]
            if not base or value is None:
                line += f"  {label} UNCHECKABLE"
                if strict:
                    tally.structure_failed += 1
                    tally.problems.append(f"{model}: cannot derive {column} {label} multiplier")
                else:
                    tally.notes += 1
                continue
            actual = value / base
            agrees = abs(actual - expected) < TOLERANCE
            line += f"  {label} {actual:.4f}x" + ("" if agrees else f" != {expected:.4f}x MISMATCH")
            if not agrees:
                tally.structure_failed += 1
                tally.problems.append(
                    f"{model}: {column} {label} is {actual:.6f}x input, pinned {expected:.6f}x"
                )
        print(line)

    in_region = scheme.resolve("input", published)[1]
    cross = scheme.resolve("global_input", published)[1]
    if in_region and cross:
        ratio = in_region / cross
        agrees = abs(ratio - 1.10) < TOLERANCE
        print(
            f"    in-region / Global input: {ratio:.4f}x"
            + ("" if agrees else "  != 1.1000x MISMATCH")
        )
        if not agrees:
            tally.structure_failed += 1
            tally.problems.append(f"{model}: in-region is {ratio:.6f}x Global, expected 1.10x")
    else:
        # us-gov-west-1 publishes Opus 5 with no Global column at all (and at 6.00/30.00,
        # not 5.50/27.50), so there is nothing to divide rather than something wrong.
        print("    in-region / Global input: not comparable (one column is absent)")


def check_model(
    check: ModelCheck, region: str, document: dict[str, Any], tally: Tally, show_extras: bool
) -> None:
    """Print one model's table and fold the result into `tally`."""
    published = published_rates(region, document, check.servicename_prefix)
    pinned, internal = _pinned_for(check.canonical)
    tally.problems.extend(internal)

    card = BEDROCK_US_EAST_1_RATES.get(check.canonical)
    anchor = (
        f"pinned {card.input_usd_per_mtok:.2f}/{card.output_usd_per_mtok:.2f}"
        if card
        else "UNPINNED (report only)"
    )
    print(f"\n{check.canonical}  [{check.scheme.label}]  {anchor}")

    if not published:
        # "no rows matched" must never look like "the price is unchanged". A pinned model
        # missing from its pinned region is a failure; an unpinned one missing from some
        # other region is just a model AWS does not offer there.
        pinned_here = bool(pinned) and region == PINNED_REGION
        verdict = "FAIL" if pinned_here else "note"
        print(f"  {verdict}: no {check.servicename_prefix}...) products in {region}")
        tally.models_absent += 1
        if pinned_here:
            tally.problems.append(f"{check.canonical}: pinned but absent from {region}")
        return

    tally.models_checked += 1
    strict = region == PINNED_REGION
    print(f"  {'dimension':54s} {'published':>11s} {'expected':>11s}  source")
    for key in DIMENSIONS:
        name, actual = check.scheme.resolve(key, published)
        source, expected = pinned.get(key, ("", None)) if strict else ("", None)
        if actual is None:
            # ABSENT means the scheme says this dimension exists under one of its accepted
            # names and the document has none of them - a real change, not a lookup miss,
            # because the scheme is per model. Only a failure in the pinned region: another
            # region may legitimately not sell the dimension (`us-gov-west-1` has no
            # Global column), and no constant here claims otherwise.
            verdict = "scheme says it exists: FAIL" if strict else f"not sold in {region}"
            print(f"  {name:54s} {'ABSENT':>11s} {'':>11s}  <- {verdict}")
            if strict:
                tally.absent += 1
                tally.problems.append(f"{check.canonical}: {name} absent from {region}")
            else:
                tally.notes += 1
            continue
        if expected is None:
            note = "unpinned" if strict else f"not pinned for {region}"
            print(f"  {name:54s} {actual:>11.4f} {'-':>11s}  {note}")
            tally.reported += 1
            continue
        agrees = abs(actual - expected) < TOLERANCE
        flag = "" if agrees else "  MISMATCH"
        print(f"  {name:54s} {actual:>11.4f} {expected:>11.4f}  {source}{flag}")
        if agrees:
            tally.matched += 1
        else:
            tally.mismatched += 1
            tally.problems.append(
                f"{check.canonical}: {name} published {actual:.6f}, {source} pins {expected:.6f}"
            )

    _check_multipliers(
        published,
        check.scheme,
        tally,
        check.canonical,
        strict,
        read_multipliers=_read_multipliers_for(check.canonical),
    )

    # Batch and reserved-throughput dimensions live here. They are model-dependent -
    # Opus 5 publishes four batch dimensions, Sonnet 5 none, and Opus 4.6/Sonnet 4.6/
    # Haiku 4.5 publish batch *and* eight reserved-TPM dimensions - so requiring them
    # would manufacture a FAILURE out of a product AWS simply does not sell for that
    # model. Counted, never asserted; the count moving is a hint to go look.
    checked_names = {name for names in check.scheme.names.values() for name in names}
    extras = sorted(set(published) - checked_names)
    if extras:
        print(f"    {len(extras)} further published dimension(s), not required (batch, reserved)")
        if show_extras:
            for name in extras:
                print(f"      {name:54s} {published[name]:>11.4f}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", default=PINNED_REGION, help="AWS regionCode to check")
    parser.add_argument(
        "--show-extras",
        action="store_true",
        help="list the published dimensions outside each model's checked scheme",
    )
    args = parser.parse_args()

    print(f"fetching {PRICE_LIST_URL}")
    # The URL is a module constant with the https scheme.
    with urllib.request.urlopen(PRICE_LIST_URL, timeout=240) as response:  # nosec B310
        document = json.load(response)
    print(f"  publicationDate {document['publicationDate']} (pinned {PINNED_PUBLICATION_DATE})")
    if args.region != PINNED_REGION:
        print(f"  NOTE: rates are pinned for {PINNED_REGION}; {args.region} is reported only")

    tally = Tally()
    for check in MODELS:
        check_model(check, args.region, document, tally, args.show_extras)

    # Every pinned card must be reachable from `MODELS`, or adding a rate to
    # `accounting.py` would silently opt it out of verification - the one failure this
    # script cannot afford, since a card nobody checks is indistinguishable from a
    # checked one right up to the invoice.
    unverifiable = sorted(set(BEDROCK_US_EAST_1_RATES) - {m.canonical for m in MODELS})
    if unverifiable:
        print(f"\nFAIL: pinned in BEDROCK_US_EAST_1_RATES but not in MODELS: {unverifiable}")
        tally.problems.append(f"no servicename/scheme for pinned model(s) {unverifiable}")

    # Reading the clock is fine here: this is an operator-run script whose output is read
    # live, not a workflow script that has to be reproducible from its inputs. UTC rather
    # than local time because the date it is compared against is AWS's, and the document's
    # own `publicationDate` is a `Z` timestamp - a machine in UTC+13 must not decide the
    # intro window closed a day early. (`ruff`'s DTZ005 requires the tz either way.)
    if datetime.now(tz=UTC).date() > SONNET_5_INTRO_EXPIRY:
        print(
            f"\nWARNING: Sonnet 5's introductory window closed {SONNET_5_INTRO_EXPIRY.isoformat()}."
            "\n  The pinned 2.20/11.00 is 1.10x Anthropic's intro $2.00/$10.00; the post-intro"
            "\n  rate is expected to be 3.30/16.50. Not counted as a mismatch - the published"
            "\n  document above is authoritative and will say so itself."
        )

    print(
        f"\n{tally.models_checked} model(s) checked, {tally.models_absent} absent from "
        f"{args.region}: {tally.matched} pinned dimension(s) match, {tally.mismatched} "
        f"mismatched, {tally.absent} absent, {tally.reported} reported unpinned, "
        f"{tally.structure_failed} structural check(s) failed"
        + (f", {tally.notes} note(s) outside {PINNED_REGION}" if tally.notes else "")
    )
    if tally.ok:
        print("OK: every pinned rate matches AWS")
        return 0
    print("FAIL:")
    for problem in tally.problems:
        print(f"  - {problem}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
